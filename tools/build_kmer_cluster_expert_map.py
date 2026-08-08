#!/usr/bin/env python
"""Build a cheap k-mer LSH cluster-to-expert map for cluster-guided MoE routing.

This is the no-neural-inference path: collect cluster ids from distillation sidecars, choose one
representative sequence row per cluster, map that representative to a k-mer minimizer bucket, then
assign buckets to experts with a greedy load-balancer.
"""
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

from data_numpy import CLS, EOS, MASK, PAD, PackedCorpus  # noqa: E402


UINT64_MASK = np.uint64(0xFFFFFFFFFFFFFFFF)
SPLITMIX_INC = np.uint64(0x9E3779B97F4A7C15)
SPLITMIX_M1 = np.uint64(0xBF58476D1CE4E5B9)
SPLITMIX_M2 = np.uint64(0x94D049BB133111EB)
SPECIAL = {CLS, EOS, PAD, MASK}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True,
                   help="distillation manifest; used to find loader_config.data")
    p.add_argument("--sidecar_dir", action="append", required=True,
                   help="cluster sidecar root. Pass train and val roots to cover both.")
    p.add_argument("--out_npz", required=True)
    p.add_argument("--num_experts", type=int, required=True)
    p.add_argument("--num_microclusters", type=int, default=4096)
    p.add_argument("--kmer", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit_clusters", type=int, default=0,
                   help="debug only: keep the first N sorted clusters")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def read_loader_prefix(manifest: Path) -> str:
    with open(manifest) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            cfg = row.get("loader_config") or {}
            prefix = cfg.get("data")
            if not prefix:
                raise SystemExit(f"{manifest}: first row missing loader_config.data")
            return str(prefix)
    raise SystemExit(f"{manifest}: empty manifest")


def splitmix64(x):
    x = np.asarray(x, dtype=np.uint64) + SPLITMIX_INC
    x = (x ^ (x >> np.uint64(30))) * SPLITMIX_M1
    x = (x ^ (x >> np.uint64(27))) * SPLITMIX_M2
    return x ^ (x >> np.uint64(31))


def iter_sidecar_shards(sidecar_dirs: list[Path]):
    for sidecar_dir in sidecar_dirs:
        shard_dir = sidecar_dir / "shards"
        if not shard_dir.is_dir():
            raise SystemExit(f"sidecar shard directory missing: {shard_dir}")
        for path in sorted(shard_dir.glob("*.npz")):
            yield path


def collect_cluster_stats(sidecar_dirs: list[Path], lengths: np.ndarray):
    rep_rows: dict[int, int] = {}
    token_weights: dict[int, int] = {}
    segment_counts: dict[int, int] = {}
    shard_count = 0
    segment_total = 0
    t0 = time.time()
    for shard_path in iter_sidecar_shards(sidecar_dirs):
        shard_count += 1
        with np.load(shard_path, allow_pickle=False) as z:
            cluster_arr = np.asarray(z["segment_cluster_id"], dtype=np.int64)
            row_arr = np.asarray(z["segment_row_id"], dtype=np.int64)
        valid = (cluster_arr >= 0) & (row_arr >= 0)
        if not bool(valid.any()):
            continue
        clusters = cluster_arr[valid].astype(np.int64, copy=False)
        rows = row_arr[valid].astype(np.int64, copy=False)
        weights = lengths[rows].astype(np.int64, copy=False)
        segment_total += int(clusters.size)

        unique, inverse = np.unique(clusters, return_inverse=True)
        weight_sums = np.bincount(inverse, weights=weights).astype(np.int64, copy=False)
        count_sums = np.bincount(inverse).astype(np.int64, copy=False)

        order = np.argsort(clusters, kind="stable")
        sorted_clusters = clusters[order]
        first = np.empty(sorted_clusters.shape, dtype=np.bool_)
        first[0] = True
        first[1:] = sorted_clusters[1:] != sorted_clusters[:-1]
        first_clusters = sorted_clusters[first]
        first_rows = rows[order][first]
        first_row_by_cluster = {
            int(cluster): int(row)
            for cluster, row in zip(first_clusters, first_rows)
        }

        for cluster, weight, count in zip(unique, weight_sums, count_sums):
            cid = int(cluster)
            token_weights[cid] = token_weights.get(cid, 0) + int(weight)
            segment_counts[cid] = segment_counts.get(cid, 0) + int(count)
            if cid not in rep_rows:
                rep_rows[cid] = first_row_by_cluster[cid]

        if shard_count == 1 or shard_count % 250 == 0:
            print(
                f"[collect] shards={shard_count} unique_clusters={len(rep_rows)} "
                f"segments={segment_total} elapsed_s={time.time() - t0:.1f}",
                flush=True,
            )

    if not rep_rows:
        raise SystemExit("no cluster ids found in sidecars")
    return rep_rows, token_weights, segment_counts, segment_total, shard_count


def kmer_values(token_ids: list[int], k: int) -> np.ndarray:
    toks = [int(x) for x in token_ids if int(x) not in SPECIAL]
    if len(toks) < k:
        if not toks:
            toks = [0]
        return np.asarray([sum((i + 1) * (tok + 1) for i, tok in enumerate(toks))],
                          dtype=np.uint64)
    arr = np.asarray(toks, dtype=np.uint64)
    n = arr.size - k + 1
    vals = np.zeros((n,), dtype=np.uint64)
    for i in range(k):
        vals = vals * np.uint64(64) + arr[i:i + n]
    return vals


def representative_bucket(corpus: PackedCorpus, row_id: int, *, k: int, seed: int,
                          num_microclusters: int) -> int:
    kmers = kmer_values(corpus.get(row_id), k)
    hashes = splitmix64(kmers ^ np.uint64(seed))
    minimizer = int(hashes.min())
    return minimizer % num_microclusters


def assign_microclusters_to_experts(micro_ids: np.ndarray, weights: np.ndarray,
                                    num_microclusters: int, num_experts: int):
    micro_weight = np.bincount(micro_ids, weights=weights, minlength=num_microclusters)
    micro_counts = np.bincount(micro_ids, minlength=num_microclusters)
    micro_to_expert = np.full((num_microclusters,), -1, dtype=np.int32)
    expert_load = np.zeros((num_experts,), dtype=np.float64)
    for micro_id in np.argsort(-micro_weight):
        if micro_weight[micro_id] <= 0:
            continue
        expert = int(np.argmin(expert_load))
        micro_to_expert[micro_id] = expert
        expert_load[expert] += micro_weight[micro_id]
    micro_to_expert[micro_to_expert < 0] = 0
    expert_ids = micro_to_expert[micro_ids]
    return expert_ids.astype(np.int32), micro_to_expert, micro_weight, micro_counts, expert_load


def main():
    args = parse_args()
    if args.num_experts < 1:
        raise SystemExit("--num_experts must be >= 1")
    if args.num_microclusters < args.num_experts:
        raise SystemExit("--num_microclusters must be >= --num_experts")
    if args.kmer < 1:
        raise SystemExit("--kmer must be >= 1")

    out_path = Path(args.out_npz)
    if out_path.exists() and not args.overwrite:
        raise SystemExit(f"{out_path} exists; pass --overwrite")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prefix = read_loader_prefix(Path(args.manifest))
    corpus = PackedCorpus(prefix)
    lengths = np.asarray(corpus.lengths, dtype=np.int64)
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

    micro_ids = np.empty((cluster_ids.size,), dtype=np.int32)
    t0 = time.time()
    for i, row_id in enumerate(representative_row_ids):
        micro_ids[i] = representative_bucket(
            corpus,
            int(row_id),
            k=args.kmer,
            seed=args.seed,
            num_microclusters=args.num_microclusters,
        )
        if i == 0 or (i + 1) % 50000 == 0:
            print(
                f"[sketch] clusters={i + 1}/{cluster_ids.size} "
                f"elapsed_s={time.time() - t0:.1f}",
                flush=True,
            )

    expert_ids, micro_to_expert, micro_weight, micro_counts, expert_load = (
        assign_microclusters_to_experts(
            micro_ids,
            cluster_weights.astype(np.float64),
            args.num_microclusters,
            args.num_experts,
        )
    )
    expert_segment_counts = np.bincount(
        expert_ids,
        weights=cluster_segment_counts,
        minlength=args.num_experts,
    ).astype(np.int64)
    expert_cluster_counts = np.bincount(expert_ids, minlength=args.num_experts).astype(np.int64)
    expert_token_weights = np.bincount(
        expert_ids,
        weights=cluster_weights,
        minlength=args.num_experts,
    ).astype(np.int64)
    metadata = {
        "format": "protein-lm-cluster-expert-map-v1",
        "method": "kmer_minimizer_lsh_balanced_microclusters",
        "manifest": str(Path(args.manifest).resolve()),
        "sidecar_dirs": [str(Path(p).resolve()) for p in args.sidecar_dir],
        "data_prefix": prefix,
        "num_experts": args.num_experts,
        "num_microclusters": args.num_microclusters,
        "kmer": args.kmer,
        "seed": args.seed,
        "clusters": int(cluster_ids.size),
        "sidecar_segments": int(segment_total),
        "sidecar_shards": int(shard_count),
        "expert_token_weights": expert_token_weights.tolist(),
        "expert_segment_counts": expert_segment_counts.tolist(),
        "expert_cluster_counts": expert_cluster_counts.tolist(),
        "used_microclusters": int((micro_weight > 0).sum()),
    }
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(
            f,
            cluster_ids=cluster_ids,
            expert_ids=expert_ids,
            microcluster_ids=micro_ids,
            cluster_token_weights=cluster_weights,
            cluster_segment_counts=cluster_segment_counts,
            representative_row_ids=representative_row_ids,
            microcluster_to_expert=micro_to_expert,
            microcluster_token_weights=micro_weight.astype(np.float64),
            microcluster_cluster_counts=micro_counts.astype(np.int64),
            metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
        )
    tmp.replace(out_path)

    print(f"[done] wrote {out_path}", flush=True)
    print(json.dumps(metadata, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
