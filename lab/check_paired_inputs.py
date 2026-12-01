"""Verify dependencies, input coverage and visible GPU identifiers before paired TN decoding."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from collections import Counter

import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
report = {"imports": {}, "raw_inputs": {}}
for name in ("transformers", "tfrecord", "yaml", "src.downstream.train_t5"):
    try:
        module = importlib.import_module(name)
        report["imports"][name] = getattr(module, "__version__", "ok")
    except Exception as exc:
        report["imports"][name] = repr(exc)
try:
    report["hardware"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu",
         "--format=csv,noheader"], text=True, timeout=15).splitlines()
except (OSError, subprocess.SubprocessError) as exc:
    report["hardware_error"] = str(exc)
report["slurm_job_id"] = os.getenv("SLURM_JOB_ID")
sid_dir = root / "src/generation/~/FRec/DisenID/sid"
for dom, filename, archive in [
    ("TN", "TN_behaviour.tsv", "semantic_ids_domain_1.pt"),
    ("QB", "QB_behaviour.tsv", "semantic_ids_domain_0.pt")]:
    p = Path.home() / "graphstructuredcodes/cache/NineRec" / dom / filename
    entry = {"path": str(p), "exists": p.is_file()}
    report["raw_inputs"][dom] = entry
    if not p.is_file():
        continue
    vocab = set(torch.load(sid_dir / archive, map_location="cpu", weights_only=True)["item_id"].tolist())
    counts = Counter()
    users = set()
    digest = hashlib.sha256()
    with p.open("rb") as fh:
        for row in fh:
            digest.update(row)
            tokens = row.decode().split()
            if len(tokens) < 2:
                continue
            try:
                seq = [int(v.lstrip("vV")) for v in tokens[1:]]
            except ValueError:
                counts["invalid_rows"] += 1
                continue
            users.add(tokens[0])
            counts["rows"] += 1
            counts["eligible_rows"] += len(seq) >= 3
            counts["fully_covered_rows"] += len(seq) >= 3 and all(i in vocab for i in seq)
            counts["events"] += len(seq)
            counts["covered_events"] += sum(i in vocab for i in seq)
    entry.update(counts=counts, unique_users=len(users), sha256=digest.hexdigest())
(Path(os.environ["LAB_OUTPUT"]) / "inputs.json").write_text(json.dumps(report, indent=2) + "\n")
