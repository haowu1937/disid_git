"""Audit the discovered SID exports with the same mapping builder as train_t5."""
import hashlib
import json
import os
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.downstream.eval_utils import build_sid_mappings


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rows_digest(rows):
    # Sort while preserving multiplicities for exact comparison of item bindings.
    return digest(json.dumps(sorted(rows), separators=(",", ":")).encode())


def inspect(path):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    mapping, trie, width, vocab_size = build_sid_mappings(str(path))
    items = obj["item_id"].reshape(-1).tolist()
    sids = [tuple(sid) for sid in obj["semantic_id"].long().tolist()]
    domain_ids = torch.as_tensor(obj["domain_id"]).reshape(-1).tolist()
    if len(domain_ids) == 1:
        domain_ids *= len(items)
    if not len(domain_ids) == len(items) == len(sids):
        raise ValueError("Inconsistent tensor lengths")
    catalog = set(mapping)
    assert catalog == set(sids) and all(trie.contains(list(sid)) for sid in catalog)
    assert sum(map(len, mapping.values())) == len(items)
    by_domain = {}
    for dom in sorted(set(domain_ids)):
        bindings = [(item, sid) for d, item, sid in zip(domain_ids, items, sids) if d == dom]
        by_domain[str(dom)] = {"rows": len(bindings), "binding_sha256": rows_digest(bindings),
                               "unique_sids": len({sid for _, sid in bindings})}
    return dict(rows=len(items), unique_raw_item_ids=len(set(items)), unique_sids=len(catalog),
                sid_width=width, vocab_size=vocab_size, domain_counts=by_domain,
                domain_item_pairs=len(set(zip(domain_ids, items))),
                sid_set_sha256=rows_digest(catalog), file_sha256=digest(path.read_bytes()),
                keys=sorted(obj), model_type=str(obj.get("model_type")), ckpt_path=str(obj.get("ckpt_path"))), catalog


def main():
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    torch.set_num_threads(1)
    relative = Path("src/generation/~/FRec/DisenID/sid")
    server = Path.home() / "disid_git" / relative
    historical = Path("/home/hao/FRec/DisenID/codebook/ninerec")
    names = ["semantic_ids_all.pt", "semantic_ids_domain_0.pt", "semantic_ids_domain_1.pt"]
    report = {"builder": "src.downstream.eval_utils.build_sid_mappings",
              "discovered_directory": str(server), "historical_directory": str(historical),
              "files": {}, "historical_files": {}}
    catalogs = []
    for name in names:
        pinned = REPO / relative / name
        path = server / name
        stats, catalog = inspect(path)
        catalogs.append(catalog)
        stats["matches_pinned_copy"] = stats["file_sha256"] == digest(pinned.read_bytes())
        report["files"][name] = stats
        expected = historical / name
        if expected.is_file():
            counts, _ = inspect(expected)
            report["historical_files"][name] = counts
        else:
            report["historical_files"][name] = None
    joint, first, second = catalogs
    report["relationships"] = dict(all_equals_union=(joint == first | second),
                                   domain_sid_overlap=len(first & second),
                                   binding_matches_in_all=[
                                       report["files"][names[0]]["domain_counts"].get(str(d)) ==
                                       report["files"][names[d+1]]["domain_counts"].get(str(d))
                                       for d in (0, 1)])
    out = Path(os.environ["LAB_OUTPUT"]) / "audit.json"
    out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
