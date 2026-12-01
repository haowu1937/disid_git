"""Inspect known NineRec data layouts without modifying data or loading checkpoints."""
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def scan(out, roots, projects):
    embeddings, maps, splits, artifacts, evidence, errors = [], [], [], [], [], []
    domain_names = {"qb": "QB", "tn": "TN", "bili": "Bili", "bili_10k": "Bili",
                    "bili10kv3": "Bili", "bili_50k": "Bili", "bili_500k": "Bili"}
    seen = set()
    ids = {}
    layouts = []
    for root in roots:
        if root.is_dir():
            for p in sorted(root.iterdir()):
                if p.is_dir() and p.name.lower() in domain_names and p.resolve() not in seen:
                    seen.add(p.resolve())
                    layouts.append((domain_names[p.name.lower()], p))
    for domain, p in layouts:
        for arr in sorted(p.glob("*emb*/shard_*_fused.npy")):
            rec = {"domain": domain, "path": str(arr), "variant":p.name, "encoder":arr.parent.name}
            embeddings.append(rec)
            try:
                x = np.load(arr, mmap_mode="r", allow_pickle=False)
                rec.update(shape=list(x.shape), dtype=str(x.dtype), bytes=arr.stat().st_size)
                for role, suffix in [("raw", "ids"), ("candidate", "ids_incremental")]:
                    mpath = arr.with_name(arr.name.replace("_fused.npy", "_" + suffix + ".npy"))
                    if not mpath.is_file():
                        continue
                    m = {"domain":domain, "path":str(mpath), "kind":role, "sha256":sha(mpath)}
                    maps.append(m)
                    try:
                        a = np.load(mpath, allow_pickle=False).reshape(-1)
                        u = np.unique(a)
                        m.update(rows=len(a), unique=len(u), aligned=len(a)==len(x), dtype=str(a.dtype))
                        if role=="candidate" and a.dtype.kind in "iu":
                            m.update(min_id=int(u.min()), max_id=int(u.max()),
                                     item_set_sha256=hashlib.sha256(u.astype("<i8").tobytes()).hexdigest())
                            ids[str(mpath)] = set(map(int,u))
                    except Exception as exc:
                        m["error"] = str(exc)
            except Exception as exc:
                rec["error"] = str(exc)

    for domain,p in layouts:
        for parent in [p, p/"incremental_sid_data"]:
            for folder in ["train","valid","test","training","evaluation","testing"]:
                files=sorted((parent/folder).glob("*.tfrecord*"))
                files=[f for f in files if f.is_file() and f.name.endswith((".gz",".tfrecord"))]
                if not files:
                    continue
                s={"domain":domain,"path":str(parent/folder),"shards":len(files),
                   "bytes":sum(f.stat().st_size for f in files),
                   "files":[[f.name,f.stat().st_size] for f in files]}
                splits.append(s)
                if folder not in ("test","testing","valid","evaluation"):
                    continue
                try:
                    from tfrecord import tfrecord_loader
                    targets=Counter()
                    for f in files:
                        for record in tfrecord_loader(str(f),None,{"sequence_data":"int"},
                                                     compression_type="gzip" if f.suffix==".gz" else None):
                            seq=record["sequence_data"]
                            if len(seq):
                                targets[int(seq[-1])]+=1
                    s.update(nonempty_sequences=sum(targets.values()), distinct_targets=len(targets))
                    s["candidate_checks"]=[{"map":m["path"],
                        "uncovered_sequences":sum(n for t,n in targets.items() if t not in ids[m["path"]])}
                        for m in maps if m["domain"]==domain and m["path"] in ids]
                except Exception as exc:
                    s["target_check_error"]=str(exc)

    visited=set()
    for root in list(projects)+[r/"sids" for r in roots]:
        if not root.is_dir():
            continue
        for directory,dirs,files in os.walk(root):
            here=Path(directory)
            dirs[:]=[n for n in sorted(dirs) if not n.startswith(".") and n not in
                     {"data","datasets","wandb","__pycache__","node_modules","venv","envs"}]
            if len(here.relative_to(root).parts)>=8:
                dirs.clear()
            for name in sorted(files):
                f=here/name
                if f.resolve() in visited:
                    continue
                visited.add(f.resolve())
                try:
                    if f.suffix.lower() in (".ckpt",".pt",".pth",".index") or name in ("opq_sem_ids.npy","opq_tokens.npy"):
                        artifacts.append({"path":str(f),"bytes":f.stat().st_size})
                    elif name in ("metadata.yaml","restart_metadata.json","overrides.yaml","config.yaml","hparams.yaml") or (root.name.lower()=="logs" or "logs" in here.parts) and f.suffix in (".log",".txt",""):
                        with f.open("rb") as fp:
                            snippet=fp.read(65536).decode(errors="replace")
                        keys=[k for k in ("eval_t5_test.py","train_t5.py","tiger_train_flat","src/train.py","Bili_50K","Bili_500K","semantic_ids_all.pt") if k.lower() in snippet.lower()]
                        if keys:
                            evidence.append({"path":str(f),"markers":keys})
                except OSError as exc:
                    errors.append(str(exc))
    full=out/"inventory-full.json"
    write(full,dict(roots=list(map(str,roots)),projects=list(map(str,projects)),embeddings=embeddings,
                    id_maps=maps,splits=splits,artifacts=artifacts,entrypoint_evidence=evidence,errors=errors))
    domains=["Bili","QB","TN"]
    status={d:{"embedding_files":sum(e["domain"]==d and "shape" in e for e in embeddings),
               "aligned_unique_candidate_maps":sum(m["domain"]==d and m["path"] in ids and m.get("aligned") and m["unique"]==m["rows"] for m in maps),
               "splits":sum(s["domain"]==d for s in splits)} for d in domains}
    def sample(rows,n,fields=None):
        return [{k:v for k,v in r.items() if fields is None or k in fields} for r in rows[:n]]
    summary=dict(domain_status=status,embedding_versions=sample(embeddings,24),
        candidate_maps=sample([m for m in maps if m["kind"]=="candidate"],24),
        splits=sample(splits,32,{"domain","path","shards","bytes","nonempty_sequences","target_check_error","candidate_checks"}),
        artifact_count=len(artifacts), artifact_examples=sample(artifacts,24),
        entrypoint_evidence_count=len(evidence),entrypoint_examples=sample(evidence,16),
        historical_joint_entrypoint="requires matching the run to its config/checkpoint and score",
        full_report=str(full.resolve()), full_sha256=sha(full))
    write(out/"inventory.json",summary)
    while (out/"inventory.json").stat().st_size>48*1024:
        longest=max(("splits","artifact_examples","entrypoint_examples","candidate_maps","embedding_versions"),
                    key=lambda k:len(json.dumps(summary[k])))
        if not summary[longest]:
            raise ValueError("inventory summary exceeds budget")
        summary[longest].pop()
        write(out/"inventory.json",summary)
    print("Inventory complete:",status,flush=True)


if __name__=="__main__":
    out=Path(os.environ["LAB_OUTPUT"])
    home=Path.home()/"FRec"
    roots=[Path("/home/shared/ninerec"),home/"DisenID/data",Path("/mnt/data_2/data_hao/DisenID/data"),
           Path("/mnt/data_2/data_oleg/recsys/ninerec/Downstream_datasets")]
    projects=[home/"GRID/logs",home/"DisenID/logs",home/"DisenID/codebook",home/"DisenID/checkpoints",
              home/"DisenID/sid_checkpoints/ninerec",Path("/mnt/data_2/data_hao/DisenID/sid_checkpoints/ninerec"),
              Path("/mnt/data_2/data_hao/DisenID/checkpoints"),Path("/mnt/data_2/data_hao/DisenID/codebook")]
    roots.extend(Path(p) for p in os.environ.get("NINEREC_ROOTS","").split(":") if p)
    projects.extend(Path(p) for p in os.environ.get("NINEREC_ARTIFACT_ROOTS","").split(":") if p)
    scan(out,roots,projects)
