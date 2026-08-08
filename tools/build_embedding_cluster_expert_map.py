#!/usr/bin/env python
"""Fit train-only embedding clusters and assign train/val sidecar clusters to experts."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train_embeddings", required=True,
                   help="representative embedding .npz for train clusters")
    p.add_argument("--val_embeddings", default="",
                   help="optional representative embedding .npz for validation clusters")
    p.add_argument("--out_npz", required=True)
    p.add_argument("--num_experts", type=int, required=True)
    p.add_argument("--num_centroids", type=int, default=128,
                   help="train-only spherical k-means centroids; greedily balanced into experts")
    p.add_argument("--batch_size", type=int, default=8192)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--init_sample", type=int, default=50000,
                   help="weighted sample size for centroid initialization")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def load_embeddings(path: str):
    with np.load(path, allow_pickle=False) as z:
        required = ("cluster_ids", "representative_row_ids", "cluster_token_weights",
                    "cluster_segment_counts", "embeddings")
        missing = [key for key in required if key not in z]
        if missing:
            raise SystemExit(f"{path}: missing arrays {missing}")
        out = {
            "cluster_ids": np.asarray(z["cluster_ids"], dtype=np.int64),
            "representative_row_ids": np.asarray(z["representative_row_ids"], dtype=np.int64),
            "cluster_token_weights": np.asarray(z["cluster_token_weights"], dtype=np.float64),
            "cluster_segment_counts": np.asarray(z["cluster_segment_counts"], dtype=np.int64),
            "embeddings": np.asarray(z["embeddings"]),
        }
        metadata = {}
        if "metadata_json" in z:
            try:
                metadata = json.loads(str(np.asarray(z["metadata_json"]).item()))
            except Exception:
                metadata = {}
        out["metadata"] = metadata
    ids = out["cluster_ids"]
    if ids.ndim != 1 or bool((ids[1:] <= ids[:-1]).any()):
        raise SystemExit(f"{path}: cluster_ids must be strictly increasing 1D array")
    n = ids.shape[0]
    for key in ("representative_row_ids", "cluster_token_weights", "cluster_segment_counts"):
        if out[key].shape[0] != n:
            raise SystemExit(f"{path}: {key} length differs from cluster_ids")
    if out["embeddings"].shape[0] != n:
        raise SystemExit(f"{path}: embeddings rows differ from cluster_ids")
    return out


def normalized_rows(x):
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1.0e-12)


def probability_vector(values):
    probs = np.asarray(values, dtype=np.float64)
    total = float(probs.sum())
    if not np.isfinite(total) or total <= 0.0:
        return np.full(probs.shape, 1.0 / probs.size, dtype=np.float64)
    probs = probs / total
    # Generator.choice is strict about the sum; repair the final element after rounding.
    probs[-1] += 1.0 - float(probs.sum())
    return probs


def choose_initial_centroids(x, weights, k, sample_size, rng):
    n = x.shape[0]
    sample_size = min(max(k, sample_size), n)
    probs = probability_vector(weights)
    sample_idx = rng.choice(n, size=sample_size, replace=False, p=probs)
    sample = x[sample_idx]
    sample_w = probability_vector(probs[sample_idx])
    first = int(rng.choice(sample_size, p=sample_w))
    centroids = [sample[first]]
    closest = 1.0 - np.clip(sample @ centroids[0], -1.0, 1.0)
    for _ in range(1, k):
        score = np.maximum(closest, 1.0e-12) * sample_w
        score = probability_vector(score)
        nxt = int(rng.choice(sample_size, p=score))
        centroids.append(sample[nxt])
        dist = 1.0 - np.clip(sample @ sample[nxt], -1.0, 1.0)
        closest = np.minimum(closest, dist)
    return normalized_rows(np.asarray(centroids, dtype=np.float32))


def assign_centroids(x, centroids, batch_size):
    labels = np.empty((x.shape[0],), dtype=np.int32)
    for start in range(0, x.shape[0], batch_size):
        end = min(start + batch_size, x.shape[0])
        sims = x[start:end] @ centroids.T
        labels[start:end] = np.argmax(sims, axis=1).astype(np.int32)
    return labels


def spherical_minibatch_kmeans(x, weights, *, k, batch_size, epochs, init_sample, seed):
    if k < 1:
        raise SystemExit("--num_centroids must be >= 1")
    if k > x.shape[0]:
        raise SystemExit("--num_centroids cannot exceed number of train embeddings")
    rng = np.random.default_rng(seed)
    centroids = choose_initial_centroids(x, weights, k, init_sample, rng)
    counts = np.zeros((k,), dtype=np.float64)
    t0 = time.time()
    for epoch in range(epochs):
        order = rng.permutation(x.shape[0])
        for start in range(0, order.shape[0], batch_size):
            idx = order[start:start + batch_size]
            xb = x[idx]
            wb = weights[idx].astype(np.float64, copy=False)
            labels = np.argmax(xb @ centroids.T, axis=1)
            present = np.unique(labels)
            for centroid_id in present:
                mask = labels == centroid_id
                total_w = float(wb[mask].sum())
                if total_w <= 0.0:
                    continue
                mean = (xb[mask].T @ wb[mask]).astype(np.float32) / total_w
                counts[centroid_id] += total_w
                eta = total_w / max(counts[centroid_id], total_w)
                centroids[centroid_id] = (
                    (1.0 - eta) * centroids[centroid_id] + eta * mean
                )
                norm = float(np.linalg.norm(centroids[centroid_id]))
                if norm > 0.0:
                    centroids[centroid_id] /= norm
        labels_probe = assign_centroids(x[:min(20000, x.shape[0])], centroids, batch_size)
        sims = np.sum(x[:labels_probe.shape[0]] * centroids[labels_probe], axis=1)
        print(
            f"[kmeans] epoch={epoch + 1}/{epochs} "
            f"probe_mean_cos={float(np.mean(sims)):.5f} "
            f"elapsed_s={time.time() - t0:.1f}",
            flush=True,
        )
    return centroids


def greedy_centroids_to_experts(centroid_ids, token_weights, num_centroids, num_experts):
    centroid_weight = np.bincount(
        centroid_ids, weights=token_weights, minlength=num_centroids
    ).astype(np.float64)
    centroid_to_expert = np.zeros((num_centroids,), dtype=np.int32)
    expert_load = np.zeros((num_experts,), dtype=np.float64)
    for centroid_id in np.argsort(-centroid_weight):
        if centroid_weight[centroid_id] <= 0:
            continue
        expert = int(np.argmin(expert_load))
        centroid_to_expert[centroid_id] = expert
        expert_load[expert] += centroid_weight[centroid_id]
    return centroid_to_expert, centroid_weight, expert_load


def main():
    args = parse_args()
    if args.num_experts < 1:
        raise SystemExit("--num_experts must be >= 1")
    if args.num_centroids < args.num_experts:
        raise SystemExit("--num_centroids must be >= --num_experts")
    if args.batch_size < 1:
        raise SystemExit("--batch_size must be >= 1")
    if args.epochs < 1:
        raise SystemExit("--epochs must be >= 1")
    out_path = Path(args.out_npz)
    if out_path.exists() and not args.overwrite:
        raise SystemExit(f"{out_path} exists; pass --overwrite")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    train = load_embeddings(args.train_embeddings)
    val = load_embeddings(args.val_embeddings) if args.val_embeddings else None
    train_x = normalized_rows(train["embeddings"])
    train_w = np.maximum(train["cluster_token_weights"].astype(np.float64), 1.0)
    t0 = time.time()
    centroids = spherical_minibatch_kmeans(
        train_x,
        train_w,
        k=args.num_centroids,
        batch_size=args.batch_size,
        epochs=args.epochs,
        init_sample=args.init_sample,
        seed=args.seed,
    )
    train_centroid_ids = assign_centroids(train_x, centroids, args.batch_size)
    centroid_to_expert, centroid_weight, expert_load_train = greedy_centroids_to_experts(
        train_centroid_ids,
        train_w,
        args.num_centroids,
        args.num_experts,
    )
    train_expert_ids = centroid_to_expert[train_centroid_ids]

    arrays_by_cluster: dict[int, dict] = {}
    for i, cid in enumerate(train["cluster_ids"]):
        arrays_by_cluster[int(cid)] = {
            "expert": int(train_expert_ids[i]),
            "centroid": int(train_centroid_ids[i]),
            "row": int(train["representative_row_ids"][i]),
            "weight": int(train["cluster_token_weights"][i]),
            "segments": int(train["cluster_segment_counts"][i]),
            "split": 0,
        }

    val_centroid_ids = np.zeros((0,), dtype=np.int32)
    val_expert_ids = np.zeros((0,), dtype=np.int32)
    if val is not None:
        val_x = normalized_rows(val["embeddings"])
        val_centroid_ids = assign_centroids(val_x, centroids, args.batch_size)
        val_expert_ids = centroid_to_expert[val_centroid_ids]
        for i, cid in enumerate(val["cluster_ids"]):
            key = int(cid)
            if key in arrays_by_cluster:
                arrays_by_cluster[key]["split"] = 2
                arrays_by_cluster[key]["weight"] += int(val["cluster_token_weights"][i])
                arrays_by_cluster[key]["segments"] += int(val["cluster_segment_counts"][i])
                continue
            arrays_by_cluster[key] = {
                "expert": int(val_expert_ids[i]),
                "centroid": int(val_centroid_ids[i]),
                "row": int(val["representative_row_ids"][i]),
                "weight": int(val["cluster_token_weights"][i]),
                "segments": int(val["cluster_segment_counts"][i]),
                "split": 1,
            }

    cluster_ids = np.asarray(sorted(arrays_by_cluster), dtype=np.int64)
    expert_ids = np.asarray([arrays_by_cluster[int(c)]["expert"] for c in cluster_ids],
                            dtype=np.int32)
    centroid_ids = np.asarray([arrays_by_cluster[int(c)]["centroid"] for c in cluster_ids],
                              dtype=np.int32)
    representative_row_ids = np.asarray([arrays_by_cluster[int(c)]["row"] for c in cluster_ids],
                                        dtype=np.int64)
    cluster_token_weights = np.asarray([arrays_by_cluster[int(c)]["weight"] for c in cluster_ids],
                                       dtype=np.int64)
    cluster_segment_counts = np.asarray(
        [arrays_by_cluster[int(c)]["segments"] for c in cluster_ids],
        dtype=np.int64,
    )
    split_codes = np.asarray([arrays_by_cluster[int(c)]["split"] for c in cluster_ids],
                             dtype=np.int8)

    train_expert_token_weights = np.bincount(
        train_expert_ids, weights=train["cluster_token_weights"], minlength=args.num_experts
    ).astype(np.int64)
    train_expert_cluster_counts = np.bincount(
        train_expert_ids, minlength=args.num_experts
    ).astype(np.int64)
    metadata = {
        "format": "protein-lm-cluster-expert-map-v1",
        "method": "train_fit_spherical_minibatch_kmeans_embeddings_balanced_centroids",
        "train_embeddings": str(Path(args.train_embeddings).resolve()),
        "val_embeddings": str(Path(args.val_embeddings).resolve()) if args.val_embeddings else None,
        "train_embedding_metadata": train["metadata"],
        "val_embedding_metadata": val["metadata"] if val is not None else None,
        "num_experts": args.num_experts,
        "num_centroids": args.num_centroids,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "init_sample": args.init_sample,
        "seed": args.seed,
        "train_clusters": int(train["cluster_ids"].shape[0]),
        "val_clusters": int(val["cluster_ids"].shape[0]) if val is not None else 0,
        "union_clusters": int(cluster_ids.shape[0]),
        "train_expert_token_weights": train_expert_token_weights.tolist(),
        "train_expert_cluster_counts": train_expert_cluster_counts.tolist(),
        "train_centroid_token_weights": centroid_weight.astype(np.int64).tolist(),
        "train_centroid_to_expert": centroid_to_expert.tolist(),
        "val_expert_token_weights": (
            np.bincount(
                val_expert_ids,
                weights=val["cluster_token_weights"],
                minlength=args.num_experts,
            ).astype(np.int64).tolist()
            if val is not None else None
        ),
        "val_expert_cluster_counts": (
            np.bincount(val_expert_ids, minlength=args.num_experts).astype(np.int64).tolist()
            if val is not None else None
        ),
        "created_unix": int(time.time()),
        "elapsed_s": time.time() - t0,
    }
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(
            f,
            cluster_ids=cluster_ids,
            expert_ids=expert_ids,
            centroid_ids=centroid_ids,
            representative_row_ids=representative_row_ids,
            cluster_token_weights=cluster_token_weights,
            cluster_segment_counts=cluster_segment_counts,
            split_codes=split_codes,
            train_centroids=centroids.astype(np.float32),
            centroid_to_expert=centroid_to_expert,
            centroid_token_weights=centroid_weight.astype(np.float64),
            metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
        )
    tmp.replace(out_path)
    print(f"[done] wrote {out_path}", flush=True)
    print(json.dumps(metadata, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
