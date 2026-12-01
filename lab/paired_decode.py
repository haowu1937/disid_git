"""Train on TN once, then measure a paired change in candidate and trie scope."""
import argparse
from collections import defaultdict
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data_loading.preprocess_ninerec import parse_behavior_line, split_leave_one_out
from src.data_loading.semantic_dataset import SlidingWindowNextItemSemanticDataset
from src.data_loading.semantic_eval_dataset import collate_next_item_eval_t5_batch
from src.downstream.eval_utils import (
    build_sid_mappings, constrained_beam_search_batch, ndcg_at_k, recall_at_k,
)
from src.downstream.semantic_t5 import SemanticT5ForNextItem, build_t5_config_from_dict
from src.downstream.train_t5 import build_train_dataloader, run_one_epoch, set_seed

SEED = 42
MEASURES = ("recall@5", "recall@10", "ndcg@5", "ndcg@10")
ARMS = ("all_trie_all_items", "all_trie_tn_items", "tn_trie_tn_items")
CATALOG = REPO / "src/generation/~/FRec/DisenID/sid"
TN = CATALOG / "semantic_ids_domain_1.pt"
ALL = CATALOG / "semantic_ids_all.pt"
TSV = Path.home() / "graphstructuredcodes/cache/NineRec/TN/TN_behaviour.tsv"
OUT = Path(os.environ["LAB_OUTPUT"])


class Progress:
    """Publish aggregate training status without blocking result delivery on a Git outage."""
    def __init__(self):
        self.job = OUT.parent.name
        self.path = OUT.parent / "progress-worktree"

    def update(self, **fields):
        branch = "refs/heads/progress/" + self.job
        try:
            if not self.path.exists():
                subprocess.run(["git", "worktree", "add", "--detach", str(self.path), "origin/lab-results"],
                               cwd=REPO, check=True, capture_output=True, timeout=20)
            folder = self.path / "progress"
            folder.mkdir(exist_ok=True)
            status = dict(job=self.job, gpu=torch.cuda.get_device_name(), **fields)
            name = folder / (self.job + ".json")
            name.write_text(json.dumps(status, indent=2) + "\n")
            for args in (["add", str(name.relative_to(self.path))],
                         ["-c", "user.name=DisID Runner", "-c", "user.email=runner@localhost",
                          "commit", "-m", "Report paired decoding progress"],
                         ["push", "origin", "HEAD:" + branch]):
                subprocess.run(["git", *args], cwd=self.path, check=True, capture_output=True, timeout=25)
        except (OSError, subprocess.SubprocessError) as exc:
            print("Progress publication deferred:", type(exc).__name__, flush=True)


def file_hash(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def datasets():
    tn = torch.load(TN, map_location="cpu", weights_only=True)
    lookup = {int(i): s for i, s in zip(tn["item_id"], tn["semantic_id"])}
    users, train, valid, test = set(), [], [], []
    sample_hash = hashlib.sha256()
    with TSV.open() as stream:
        for line in stream:
            rec = parse_behavior_line(line)
            if not rec:
                continue
            splits = split_leave_one_out(rec["sequence_data"])
            if splits is None:
                continue
            user = rec["user_id"]
            if user in users:
                raise ValueError("Multiple test targets for one user")
            users.add(user)
            for split, dest in (("train", train), ("valid", valid), ("test", test)):
                raw = splits[split][-50:]
                mapped = torch.stack([lookup[i] for i in raw])
                if split == "train":
                    dest.append(mapped)
                else:
                    dest.append({"history_semantic_ids": mapped[:-1], "target_semantic_ids": mapped[-1],
                                 "target_item_id": torch.tensor(raw[-1])})
                if split == "test":
                    sample_hash.update(json.dumps([user, raw], separators=(",", ":")).encode() + b"\n")
    return SlidingWindowNextItemSemanticDataset(train, max_history_len=50), valid, test, sample_hash.hexdigest()


def catalogs():
    obj = torch.load(ALL, map_location="cpu", weights_only=True)
    tn_obj = torch.load(TN, map_location="cpu", weights_only=True)
    tn_records = {(int(item), tuple(sid)) for item, sid in zip(tn_obj["item_id"].tolist(), tn_obj["semantic_id"].tolist())}
    full_buckets, tn_buckets = defaultdict(list), defaultdict(list)
    for dom, item, values in zip(obj["domain_id"].tolist(), obj["item_id"].tolist(), obj["semantic_id"].tolist()):
        sid = tuple(values)
        full_buckets[sid].append((dom, item))
        if dom == 1:
            tn_buckets[sid].append((dom, item))
    if tn_records != {(item, sid) for sid, items in tn_buckets.items() for _, item in items}:
        raise ValueError("TN file disagrees with the TN bindings in the joint file")
    # Assign fixed random priorities to domain-qualified items within a SID.
    # Restricting a bucket keeps the relative priorities of its surviving items.
    winners = []
    for buckets in (full_buckets, tn_buckets):
        winners.append({sid: min(items, key=lambda item: hashlib.sha256(
            repr((SEED, sid, item)).encode()).digest()) for sid, items in buckets.items()})
    _, all_trie, width, vocab = build_sid_mappings(str(ALL))
    _, tn_trie, tn_width, tn_vocab = build_sid_mappings(str(TN))
    assert (width, vocab) == (tn_width, tn_vocab)
    return (all_trie, tn_trie), winners, width, vocab


def eval_loader(samples, pad):
    return DataLoader(samples, batch_size=64, shuffle=False, num_workers=0,
                      collate_fn=partial(collate_next_item_eval_t5_batch, pad_token_id=pad))


@torch.inference_mode()
def score(model, samples, tries, winners, width, paired):
    model.eval()
    arms = ARMS if paired else (ARMS[-1],)
    rows = {arm: [] for arm in arms}
    for batch in eval_loader(samples, model.pad_token_id):
        ids = batch["input_ids"].cuda()
        mask = batch["attention_mask"].cuda()
        for index in ((0, 1) if paired else (1,)):
            beams = constrained_beam_search_batch(model, ids, mask, width, tries[index], 10, 10)
            branches = ((ARMS[0], winners[0]), (ARMS[1], winners[1])) if index == 0 else ((ARMS[2], winners[1]),)
            for candidates, target in zip(beams, batch["target_item_ids"].tolist()):
                sids = [tuple(b.tokens) for b in candidates]
                for arm, mapping in branches:
                    ranked = [mapping[s] for s in sids if s in mapping]
                    truth = (1, target)
                    rows[arm].append([recall_at_k(ranked, truth, 5), recall_at_k(ranked, truth, 10),
                                      ndcg_at_k(ranked, truth, 5), ndcg_at_k(ranked, truth, 10)])
    return {arm: np.asarray(v, dtype=np.float64) for arm, v in rows.items()}


def summarize(rows):
    metrics = {arm: dict(zip(MEASURES, array.mean(axis=0).tolist())) for arm, array in rows.items()}
    diffs = {}
    for ref in ARMS[:2]:
        delta = rows[ARMS[2]] - rows[ref]
        rng = np.random.default_rng(SEED)
        means = [delta[rng.integers(len(delta), size=len(delta))].mean(axis=0) for _ in range(2000)]
        cis = np.quantile(means, [0.025, 0.975], axis=0).T
        diffs["tn_minus_" + ref] = {m: {"delta": float(val), "paired_ci95": ci.tolist()}
                                     for m, val, ci in zip(MEASURES, delta.mean(axis=0), cis)}
    return metrics, diffs


def main(smoke):
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected a single assigned CUDA device")
    set_seed(SEED)
    torch.set_num_threads(2)
    cfg = yaml.safe_load((REPO / "configs/train_t5_TN.yaml").read_text())
    actual_hash = file_hash(TSV)
    if actual_hash != "306eac596a69506f701c509a951f505711bb726e3db1c9afc20fac51f6be1505":
        raise ValueError("TN input changed after the coverage audit")
    train, valid, test, test_hash = datasets()
    tries, winners, width, vocab = catalogs()
    if len(test) != 20211 or len(train) != 61943:
        raise ValueError(f"Unexpected split sizes: train_windows={len(train)}, test={len(test)}")
    t5_cfg = build_t5_config_from_dict(cfg["model"], vocab + 2, vocab, vocab + 1)
    model = SemanticT5ForNextItem(t5_cfg, sid_num_layers=width, sid_vocab_size=vocab + 2,
                                   pad_token_id=vocab, bos_token_id=vocab + 1).cuda()
    optim_cfg = cfg["optimizer"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(optim_cfg["lr"]), eps=float(optim_cfg["eps"]),
                                  betas=tuple(optim_cfg["betas"]), weight_decay=float(optim_cfg["weight_decay"]))
    tc = cfg["training"]
    data = Subset(train, range(256)) if smoke else train
    loader = build_train_dataloader(data, tc["batch_size"], True, 0, vocab)
    n_epochs = 1 if smoke else tc["num_epochs"]
    every = 1 if smoke else cfg["evaluation"]["eval_every_n"]
    best_score, stale = -1.0, 0
    checkpoint = OUT / "best.pt"
    progress = Progress()
    for epoch in range(1, n_epochs + 1):
        loss, _ = run_one_epoch(model, loader, optimizer, torch.device("cuda"), width, True,
                                tc["grad_clip_norm"], tc["log_every_steps"], epoch, "train")
        print(f"epoch={epoch} train_loss={loss:.6f}", flush=True)
        if not smoke and (epoch == 1 or epoch % 10 == 0):
            progress.update(stage="training", epoch=epoch, train_loss=loss, training_windows=len(train), test_users=len(test))
        if epoch % every:
            continue
        val_scores = score(model, valid[:32 if smoke else 2048], tries, winners, width, False)
        val_ndcg = float(val_scores[ARMS[-1]][:, 3].mean())
        print(f"validation epoch={epoch} ndcg10={val_ndcg:.6f}", flush=True)
        if val_ndcg > best_score:
            best_score, best_epoch, stale = val_ndcg, epoch, 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch}, checkpoint)
        else:
            stale += 1
            if stale >= tc["early_stopping_patience"]:
                break
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state_dict"])
    if not smoke:
        progress.update(stage="paired_test", best_epoch=best_epoch, epochs_run=epoch, best_val_ndcg10=best_score)
    samples = valid[:32] if smoke else test
    rows = score(model, samples, tries, winners, width, True)
    metrics, comparisons = summarize(rows)
    report = dict(protocol="TN trained from scratch; QB+TN SID export; one item per SID by fixed hash priority",
                  smoke=smoke, split="valid" if smoke else "test", samples=len(samples), seed=SEED,
                  train_windows=len(data), validation_samples=32 if smoke else 2048, best_epoch=best_epoch,
                  best_val_ndcg10=best_score, epochs_run=epoch, beam=10, measures=MEASURES,
                  sid_counts=[len(w) for w in winners], raw_sha256=actual_hash, full_test_sha256=test_hash,
                  tn_file_sha256=file_hash(TN), all_file_sha256=file_hash(ALL), checkpoint_sha256=file_hash(checkpoint),
                  gpu=torch.cuda.get_device_name(), visible_device=os.environ["CUDA_VISIBLE_DEVICES"],
                  metrics=metrics, paired_comparisons=comparisons)
    (OUT / "paired.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args().smoke)
