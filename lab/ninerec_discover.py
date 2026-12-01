"""Locate NineRec files visible to this worker, then inventory compatible layouts."""
import os
import re
import time
from collections import Counter, deque
from pathlib import Path

from ninerec_inventory import scan, sha, write


DOMAINS = {"qb", "tn", "bili", "bili_10k", "bili10kv3", "bili_50k", "bili_500k"}
PROJECT = re.compile(r"nine.?rec|disen.?id|disid|downstream.?datasets|bili", re.I)
SKIP = {"envs", "pkgs", "node_modules", "__pycache__", "site-packages",
        "miniconda3", "anaconda3", "wandb", "disid-lab", "venv", "snap", "go"}
ARTIFACT = {".pt", ".pth", ".ckpt", ".index"}


def base_paths():
    home = Path.home()
    user = home.name
    roots = [home, Path("/home/shared/ninerec"),
             Path("/mnt/data_2/data_oleg/recsys/ninerec/Downstream_datasets")]
    for key in ("NINEREC_ROOTS", "NINEREC_ARTIFACT_ROOTS"):
        roots.extend(Path(s) for s in os.environ.get(key, "").split(":") if s)
    mounts = {Path("/home/shared"), Path("/mnt"), Path("/data"), Path("/scratch")}
    # Include data volumes on hosts whose mount numbering differs from server0.
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        target = Path(line.split()[4].replace(r"\040", " "))
        if len(target.parts) <= 4 and re.match(r"^/(mnt|data[^/]*|scratch|shared|storage)(/|$)", str(target)):
            mounts.add(target)
    for root in (Path("/mnt"), Path("/")):
        try:
            mounts.update(p for p in root.glob("data*") if p.is_dir())
        except OSError:
            pass
    for mount in sorted(mounts):
        roots.extend(mount / name for name in
                     (user, "data_" + user, "ninerec", "NineRec", "DisenID", "FRec", "Downstream_datasets", "recsys/ninerec", "datasets/ninerec"))
        if mount.name in {user, "data_" + user} or PROJECT.search(mount.name):
            roots.append(mount)
    return list(dict.fromkeys(roots))


def discover(roots):
    queue = deque((p, 0) for p in roots if p.is_dir())
    visited, data, projects = set(), set(), set()
    matches = []
    counts, limits = Counter(), Counter()
    start = time.monotonic()
    while queue:
        if len(visited) >= 40000 or time.monotonic() - start > 300:
            limits["remaining_directories"] = len(queue)
            break
        here, depth = queue.popleft()
        try:
            identity = here.stat()
            inode = (identity.st_dev, identity.st_ino)
            if inode in visited:
                continue
            visited.add(inode)
            related = any(PROJECT.search(p) or p.lower() in DOMAINS for p in here.parts)
            if here.name.lower() in DOMAINS:
                data.add(here.parent)
            children = []
            with os.scandir(here) as entries:
                for index, entry in enumerate(entries):
                    if index >= 12000:
                        limits["directory_entry_cap"] += 1
                        break
                    name = entry.name
                    if name.startswith(".") or name in SKIP:
                        continue
                    p = here / name
                    if entry.is_dir(follow_symlinks=False) or (
                        entry.is_symlink() and (PROJECT.search(name) or name.lower() in DOMAINS or
                        related and name.lower() in {"data", "datasets", "checkpoints", "logs"})
                        and entry.is_dir()
                    ):
                        if depth < 11:
                            children.append(p)
                        else:
                            limits["depth_cap"] += 1
                        continue
                    lower = name.lower()
                    if lower.endswith(("_fused.npy", "_ids_incremental.npy")) and (related or lower.startswith("shard_")):
                        kind = "embedding_or_item_map"
                    elif related and (".tfrecord" in lower or lower.endswith((".inter", ".parquet", ".tsv", ".csv", ".jsonl"))):
                        kind = "possible_dataset"
                    elif (related or "semantic_ids" in lower) and p.suffix.lower() in ARTIFACT:
                        kind = "sid_or_checkpoint"
                        projects.add(here)
                    elif related and lower in {"opq_sem_ids.npy", "opq_tokens.npy"}:
                        kind = "sid_array"
                        projects.add(here)
                    elif related and lower in {"config.yaml", "hparams.yaml", "overrides.yaml", "metadata.yaml"}:
                        kind = "run_configuration"
                        projects.add(here)
                    else:
                        continue
                    counts[kind] += 1
                    if counts[kind] <= 20:
                        matches.append({"kind": kind, "path": str(p)})
            queue.extend((p, depth + 1) for p in sorted(children, key=lambda p: (not bool(PROJECT.search(p.name)), p.name)))
        except (OSError, RuntimeError) as exc:
            limits[type(exc).__name__] += 1
    return data, projects, dict(scanned_directories=len(visited), limits=limits,
                                matches=counts, examples=matches)


if __name__ == "__main__":
    out = Path(os.environ["LAB_OUTPUT"])
    roots = base_paths()
    data, projects, report = discover(roots)
    report["existing_search_roots"] = [str(p) for p in roots if p.is_dir()]
    missing = [str(p) for p in roots if not p.is_dir()]
    report["unavailable_search_root_count"] = len(missing)
    report["unavailable_search_root_examples"] = missing[:12]
    report["data_roots"] = sorted(map(str, data))
    report["artifact_directories"] = sorted(map(str, projects))
    full = out / "discovery-full.json"
    write(full, report)
    brief = dict(report, full_report=str(full), full_sha256=sha(full))
    for key in ("artifact_directories", "existing_search_roots", "data_roots", "examples"):
        brief[key] = brief[key][:32]
    write(out / "discovery.json", brief)
    print("Located", len(data), "candidate data roots and", len(projects), "artifact directories", flush=True)
    # A domain hint may point to a layout the historical reader does not support.
    # Keep those hints and any inventory error visible independently.
    scan(out, sorted(data), sorted(projects))
