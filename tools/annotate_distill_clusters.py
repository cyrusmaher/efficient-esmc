#!/usr/bin/env python
"""Attach UniRef cluster metadata sidecars to an existing distillation cache.

The distillation cache stores student batches and teacher logits, but not the global source
cluster ids used by the clustered loader. This tool replays the original clustered loader config
from a manifest, verifies every reconstructed batch hash against the cache manifest, and writes
compact per-segment sidecar shards:

  - segment_count: int16 [batches_in_shard, batch_size]
  - segment_cluster_id: int32 [batches_in_shard, batch_size, max_segments_in_shard]
  - segment_row_id: int64 [batches_in_shard, batch_size, max_segments_in_shard]

The sidecar mirrors the original shard_path layout so DistillCacheReader can load it without
touching the teacher logits.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data_numpy import PAD, PAD_SEG, PackedConfig, PackedCorpus, mask_tokens  # noqa: E402
from distill import batch_sha256_np  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True, help="distillation manifest.jsonl")
    p.add_argument("--out_dir", required=True, help="output sidecar root")
    p.add_argument("--limit_batches", type=int, default=0,
                   help="only annotate this many manifest rows; 0 means all rows")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--check_only", action="store_true",
                   help="verify replay against the manifest but do not write sidecars")
    return p.parse_args()


def read_manifest(path: Path) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"{path} has no rows")
    return rows


def build_row_to_cluster(prefix: str, cluster_offsets: np.ndarray, cluster_members: np.ndarray) -> np.ndarray:
    corpus = PackedCorpus(prefix)
    row_to_cluster = np.full((corpus.n_seqs,), -1, dtype=np.int64)
    for cluster_id in range(len(cluster_offsets) - 1):
        lo, hi = int(cluster_offsets[cluster_id]), int(cluster_offsets[cluster_id + 1])
        members = np.asarray(cluster_members[lo:hi], dtype=np.int64)
        if members.size == 0:
            continue
        prior = row_to_cluster[members]
        dup = prior >= 0
        if bool(dup.any()):
            bad = members[dup][:5].tolist()
            raise SystemExit(f"sequence rows appear in multiple clusters, first duplicates: {bad}")
        row_to_cluster[members] = cluster_id
    missing = int((row_to_cluster < 0).sum())
    if missing:
        print(f"[warn] {missing} sequence rows have no cluster assignment", flush=True)
    return row_to_cluster


def emit_item(
    *,
    packed: list[int],
    seg: list[int],
    row_ids: list[int],
    cluster_ids: list[int],
    cfg: PackedConfig,
    py_rng: random.Random,
) -> dict:
    L = cfg.max_len
    input_ids = [PAD] * L
    labels = [-100] * L
    seq_id = [PAD_SEG] * L
    token_cluster = [-1] * L
    token_row = [-1] * L

    n = len(packed)
    i = 0
    while i < n:
        j = i
        while j < n and seg[j] == seg[i]:
            j += 1
        sub = packed[i:j]
        m_in, m_lab = mask_tokens(sub, cfg.mask_rate, py_rng, strategy=cfg.mask_strategy)
        input_ids[i:j] = m_in
        labels[i:j] = m_lab
        seq_id[i:j] = seg[i:j]
        token_cluster[i:j] = cluster_ids[i:j]
        token_row[i:j] = row_ids[i:j]
        i = j

    seg_count = max(seg) + 1 if seg else 0
    segment_cluster_id = np.full((seg_count,), -1, dtype=np.int64)
    segment_row_id = np.full((seg_count,), -1, dtype=np.int64)
    for sid, cluster_id, row_id in zip(seg, cluster_ids, row_ids):
        if segment_cluster_id[sid] < 0:
            segment_cluster_id[sid] = cluster_id
            segment_row_id[sid] = row_id
        elif segment_cluster_id[sid] != cluster_id or segment_row_id[sid] != row_id:
            raise RuntimeError(f"segment {sid} metadata changed within one packed item")

    for pos in range(L):
        sid = seq_id[pos]
        if pos < n:
            if sid < 0:
                raise RuntimeError("real token has negative seq_id")
        else:
            if sid != PAD_SEG or labels[pos] != -100 or input_ids[pos] != PAD:
                raise RuntimeError("padding invariant failed")
            if token_cluster[pos] != -1 or token_row[pos] != -1:
                raise RuntimeError("padding metadata invariant failed")

    return {
        "input_ids": input_ids,
        "labels": labels,
        "seq_id": seq_id,
        "segment_cluster_id": segment_cluster_id,
        "segment_row_id": segment_row_id,
    }


def clustered_item_stream(loader_cfg: dict):
    prefix = loader_cfg["data"]
    batch_size = int(loader_cfg["batch_size"])
    max_len = int(loader_cfg["max_len"])
    cfg = PackedConfig(
        prefix=prefix,
        max_len=max_len,
        mask_rate=float(loader_cfg["mask_rate"]),
        mask_strategy=str(loader_cfg["mask_strategy"]),
        seed=int(loader_cfg["seed"]),
        steps=None,
    )
    members_per_cluster = int(loader_cfg.get("members_per_cluster") or 8)
    min_members_raw = loader_cfg.get("min_members")
    min_members = None if min_members_raw is None else int(min_members_raw)
    cluster_offsets = np.load(prefix + ".cluster_offsets.npy")
    cluster_members = np.load(prefix + ".cluster_members.npy")
    corpus = PackedCorpus(prefix)

    floor = members_per_cluster if min_members is None else max(members_per_cluster, min_members)
    sizes = np.diff(cluster_offsets)
    eligible = np.nonzero(sizes >= floor)[0].astype(np.int64)
    if eligible.size == 0:
        raise SystemExit(f"no clusters with >= {floor} members")

    np_rng = np.random.default_rng(cfg.seed)
    py_rng = random.Random(cfg.seed)

    def index_stream():
        while True:
            cluster_id = int(eligible[np_rng.integers(0, eligible.size)])
            lo, hi = int(cluster_offsets[cluster_id]), int(cluster_offsets[cluster_id + 1])
            members = cluster_members[lo:hi]
            selected = (
                np_rng.choice(members, size=members_per_cluster, replace=False)
                if (hi - lo) >= members_per_cluster else members
            )
            for row_id in selected:
                yield int(row_id), cluster_id

    stream = index_stream()
    packed: list[int] = []
    seg: list[int] = []
    row_ids: list[int] = []
    cluster_ids: list[int] = []
    next_seg = 0
    while True:
        row_id, cluster_id = next(stream)
        ids = corpus.get(row_id)
        if len(packed) + len(ids) > max_len:
            if packed:
                yield emit_item(
                    packed=packed,
                    seg=seg,
                    row_ids=row_ids,
                    cluster_ids=cluster_ids,
                    cfg=cfg,
                    py_rng=py_rng,
                )
            packed, seg, row_ids, cluster_ids, next_seg = [], [], [], [], 0
        packed.extend(ids)
        seg.extend([next_seg] * len(ids))
        row_ids.extend([row_id] * len(ids))
        cluster_ids.extend([cluster_id] * len(ids))
        next_seg += 1


def collate_items(items: list[dict]) -> dict:
    input_ids = np.asarray([x["input_ids"] for x in items], dtype=np.int64)
    labels = np.asarray([x["labels"] for x in items], dtype=np.int64)
    seq_id = np.asarray([x["seq_id"] for x in items], dtype=np.int64)
    key_padding_mask = seq_id != PAD_SEG
    max_segments = max(int(x["segment_cluster_id"].shape[0]) for x in items)
    segment_cluster_id = np.full((len(items), max_segments), -1, dtype=np.int64)
    segment_row_id = np.full((len(items), max_segments), -1, dtype=np.int64)
    segment_count = np.zeros((len(items),), dtype=np.int64)
    for i, item in enumerate(items):
        n = int(item["segment_cluster_id"].shape[0])
        segment_count[i] = n
        segment_cluster_id[i, :n] = item["segment_cluster_id"]
        segment_row_id[i, :n] = item["segment_row_id"]
    return {
        "input_ids": input_ids,
        "labels": labels,
        "seq_id": seq_id,
        "key_padding_mask": key_padding_mask,
        "segment_count": segment_count,
        "segment_cluster_id": segment_cluster_id,
        "segment_row_id": segment_row_id,
    }


def batch_stream(loader_cfg: dict):
    batch_size = int(loader_cfg["batch_size"])
    items = []
    for item in clustered_item_stream(loader_cfg):
        items.append(item)
        if len(items) == batch_size:
            yield collate_items(items)
            items = []


def write_sidecar_shard(path: Path, batches: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    max_segments = max(int(b["segment_cluster_id"].shape[1]) for b in batches)
    n = len(batches)
    batch_size = int(batches[0]["segment_cluster_id"].shape[0])
    segment_count = np.stack([b["segment_count"] for b in batches]).astype(np.int16, copy=False)
    segment_cluster_id = np.full((n, batch_size, max_segments), -1, dtype=np.int32)
    segment_row_id = np.full((n, batch_size, max_segments), -1, dtype=np.int64)
    for i, batch in enumerate(batches):
        width = int(batch["segment_cluster_id"].shape[1])
        segment_cluster_id[i, :, :width] = batch["segment_cluster_id"].astype(np.int32)
        segment_row_id[i, :, :width] = batch["segment_row_id"].astype(np.int64)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(
            f,
            segment_count=segment_count,
            segment_cluster_id=segment_cluster_id,
            segment_row_id=segment_row_id,
        )
    os.replace(tmp, path)


def main():
    args = parse_args()
    manifest = Path(args.manifest)
    out_dir = Path(args.out_dir)
    rows = read_manifest(manifest)
    if args.limit_batches:
        rows = rows[:args.limit_batches]

    loader_cfg = rows[0].get("loader_config") or {}
    if loader_cfg.get("loader") != "clustered":
        raise SystemExit(f"manifest loader_config.loader is not clustered: {loader_cfg.get('loader')}")
    for row in rows:
        if (row.get("loader_config") or {}) != loader_cfg:
            raise SystemExit(f"loader_config changes at batch_idx={row.get('batch_idx')}")

    current_shard = None
    pending = []
    written = 0
    stream = batch_stream(loader_cfg)
    shard_counts = defaultdict(int)
    for expected_index, row in enumerate(rows):
        batch = next(stream)
        observed = batch_sha256_np(batch)
        if observed != row.get("batch_sha256"):
            raise SystemExit(
                f"batch hash mismatch at manifest row {expected_index} "
                f"batch_idx={row.get('batch_idx')}: manifest={row.get('batch_sha256')} "
                f"observed={observed}"
            )
        shard_path = Path(row["shard_path"])
        if current_shard is None:
            current_shard = shard_path
        if shard_path != current_shard:
            if not args.check_only:
                out_path = out_dir / current_shard
                if out_path.exists() and not args.overwrite:
                    raise SystemExit(f"{out_path} exists; pass --overwrite")
                write_sidecar_shard(out_path, pending)
            written += len(pending)
            shard_counts[str(current_shard)] = len(pending)
            pending = []
            current_shard = shard_path
        pending.append(batch)
        if expected_index == 0 or (expected_index + 1) % 1000 == 0:
            print(f"[annotate] verified {expected_index + 1}/{len(rows)}", flush=True)

    if pending and current_shard is not None:
        if not args.check_only:
            out_path = out_dir / current_shard
            if out_path.exists() and not args.overwrite:
                raise SystemExit(f"{out_path} exists; pass --overwrite")
            write_sidecar_shard(out_path, pending)
        written += len(pending)
        shard_counts[str(current_shard)] = len(pending)

    meta = {
        "manifest": str(manifest),
        "rows": len(rows),
        "loader_config": loader_cfg,
        "format": "protein-lm-cluster-sidecar-v1",
        "shards": dict(shard_counts),
    }
    if not args.check_only:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[done] verified={len(rows)} written={0 if args.check_only else written} out={out_dir}")


if __name__ == "__main__":
    main()
