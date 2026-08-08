#!/usr/bin/env python
"""Collect one representative sequence row per distillation sidecar cluster."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
TOOLS = REPO / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from build_kmer_cluster_expert_map import collect_cluster_stats, read_loader_prefix  # noqa: E402
from data_numpy import PackedCorpus  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True,
                   help="distillation manifest; used to find loader_config.data")
    p.add_argument("--sidecar_dir", action="append", required=True,
                   help="cluster sidecar root. Pass one or more roots for this split.")
    p.add_argument("--split", default="train",
                   help="human-readable split label stored in metadata")
    p.add_argument("--out_npz", required=True)
    p.add_argument("--limit_clusters", type=int, default=0,
                   help="debug only: keep the first N sorted clusters")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    out_path = Path(args.out_npz)
    if out_path.exists() and not args.overwrite:
        raise SystemExit(f"{out_path} exists; pass --overwrite")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prefix = read_loader_prefix(Path(args.manifest))
    corpus = PackedCorpus(prefix)
    lengths = np.asarray(corpus.lengths, dtype=np.int64)
    t0 = time.time()
    rep_rows, token_weights, segment_counts, segment_total, shard_count = collect_cluster_stats(
        [Path(p) for p in args.sidecar_dir],
        lengths,
    )
    cluster_ids = np.asarray(sorted(rep_rows), dtype=np.int64)
    if args.limit_clusters:
        cluster_ids = cluster_ids[:args.limit_clusters]
    representative_row_ids = np.asarray([rep_rows[int(c)] for c in cluster_ids], dtype=np.int64)
    cluster_weights = np.asarray([token_weights[int(c)] for c in cluster_ids], dtype=np.int64)
    cluster_segment_counts = np.asarray([segment_counts[int(c)] for c in cluster_ids],
                                        dtype=np.int64)
    metadata = {
        "format": "protein-lm-cluster-representatives-v1",
        "split": args.split,
        "manifest": str(Path(args.manifest).resolve()),
        "sidecar_dirs": [str(Path(p).resolve()) for p in args.sidecar_dir],
        "data_prefix": prefix,
        "clusters": int(cluster_ids.size),
        "sidecar_segments": int(segment_total),
        "sidecar_shards": int(shard_count),
        "total_token_weight": int(cluster_weights.sum()),
        "total_segment_count": int(cluster_segment_counts.sum()),
        "limit_clusters": int(args.limit_clusters or 0),
        "elapsed_s": time.time() - t0,
    }
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(
            f,
            cluster_ids=cluster_ids,
            representative_row_ids=representative_row_ids,
            cluster_token_weights=cluster_weights,
            cluster_segment_counts=cluster_segment_counts,
            metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
        )
    tmp.replace(out_path)
    print(f"[done] wrote {out_path}", flush=True)
    print(json.dumps(metadata, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
