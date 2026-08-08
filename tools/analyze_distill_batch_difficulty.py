#!/usr/bin/env python
"""Analyze repeated hard/easy distillation cache batches across runs.

This is intentionally file-based and cheap: it reads metrics.jsonl files plus an optional
cluster sidecar, then reports whether the same cache_batch_idx values are consistently hard.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run", action="append", default=[], help="run directory or metrics.jsonl")
    p.add_argument("--sidecar_dir", default="", help="optional cluster sidecar root")
    p.add_argument("--out_json", required=True)
    p.add_argument("--out_md", required=True)
    p.add_argument("--top_k", type=int, default=25)
    return p.parse_args()


def metrics_path(path: str) -> Path:
    p = Path(path)
    return p if p.name == "metrics.jsonl" else p / "metrics.jsonl"


def read_metrics(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if "cache_batch_idx" not in row:
                continue
            if not isinstance(row.get("loss"), (int, float)) or not math.isfinite(float(row["loss"])):
                continue
            rows.append(row)
    return rows


def read_sidecar_batch_features(sidecar_dir: str) -> dict[int, dict]:
    if not sidecar_dir:
        return {}
    root = Path(sidecar_dir)
    meta = json.loads((root / "meta.json").read_text())
    out: dict[int, dict] = {}
    offset = 0
    for shard, count in meta["shards"].items():
        with np.load(root / shard) as z:
            segment_count = np.asarray(z["segment_count"])
            segment_cluster_id = np.asarray(z["segment_cluster_id"])
        for local in range(int(count)):
            clusters = []
            per_item_counts = segment_count[local]
            for item, nseg in enumerate(per_item_counts):
                vals = segment_cluster_id[local, item, : int(nseg)]
                clusters.extend(int(x) for x in vals if int(x) >= 0)
            unique = len(set(clusters))
            total = len(clusters)
            out[offset + local] = {
                "segments": total,
                "unique_clusters": unique,
                "cluster_reuse": (total / unique) if unique else None,
            }
        offset += int(count)
    return out


def corr(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3:
        return None
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if float(x.std()) == 0.0 or float(y.std()) == 0.0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def summarize_runs(run_paths: list[str], sidecar_features: dict[int, dict], top_k: int) -> dict:
    runs = []
    by_batch: dict[int, list[dict]] = defaultdict(list)
    for raw in run_paths:
        mp = metrics_path(raw)
        rows = read_metrics(mp)
        run_id = mp.parent.name
        for row in rows:
            idx = int(row["cache_batch_idx"])
            entry = {
                "run_id": run_id,
                "step": int(row.get("step", -1)),
                "loss": float(row["loss"]),
                "mlm_loss": float(row.get("mlm_loss", float("nan"))),
                "distill_kl": float(row.get("distill_kl", float("nan"))),
                "teacher_entropy": float(row.get("teacher_entropy", float("nan"))),
                "masked_tokens": float(row.get("masked_tokens", float("nan"))),
                "moe_cluster_oracle_frac": float(row.get("moe_cluster_oracle_frac", float("nan"))),
            }
            by_batch[idx].append(entry)
        runs.append({"run_id": run_id, "metrics": str(mp), "train_points": len(rows)})

    batch_rows = []
    for idx, vals in by_batch.items():
        losses = [v["loss"] for v in vals]
        kls = [v["distill_kl"] for v in vals if math.isfinite(v["distill_kl"])]
        mlms = [v["mlm_loss"] for v in vals if math.isfinite(v["mlm_loss"])]
        ents = [v["teacher_entropy"] for v in vals if math.isfinite(v["teacher_entropy"])]
        masked = [v["masked_tokens"] for v in vals if math.isfinite(v["masked_tokens"])]
        oracle = [v["moe_cluster_oracle_frac"] for v in vals if math.isfinite(v["moe_cluster_oracle_frac"])]
        row = {
            "cache_batch_idx": idx,
            "n_observations": len(vals),
            "n_runs": len({v["run_id"] for v in vals}),
            "mean_loss": float(np.mean(losses)),
            "std_loss": float(np.std(losses)),
            "mean_mlm_loss": float(np.mean(mlms)) if mlms else None,
            "mean_distill_kl": float(np.mean(kls)) if kls else None,
            "mean_teacher_entropy": float(np.mean(ents)) if ents else None,
            "mean_masked_tokens": float(np.mean(masked)) if masked else None,
            "mean_moe_cluster_oracle_frac": float(np.mean(oracle)) if oracle else None,
        }
        row.update(sidecar_features.get(idx, {}))
        batch_rows.append(row)

    shared = [r for r in batch_rows if r["n_runs"] >= 2]
    shared.sort(key=lambda r: r["mean_loss"], reverse=True)
    all_rows = sorted(batch_rows, key=lambda r: r["mean_loss"], reverse=True)

    def feature_corr(name: str):
        xs, ys = [], []
        for r in batch_rows:
            val = r.get(name)
            if isinstance(val, (int, float)) and val is not None and math.isfinite(float(val)):
                xs.append(float(val))
                ys.append(float(r["mean_loss"]))
        return corr(xs, ys)

    return {
        "runs": runs,
        "batches": len(batch_rows),
        "shared_batches": len(shared),
        "top_hard_shared": shared[:top_k],
        "top_hard_all": all_rows[:top_k],
        "correlations_with_mean_loss": {
            "mean_distill_kl": feature_corr("mean_distill_kl"),
            "mean_teacher_entropy": feature_corr("mean_teacher_entropy"),
            "mean_masked_tokens": feature_corr("mean_masked_tokens"),
            "mean_moe_cluster_oracle_frac": feature_corr("mean_moe_cluster_oracle_frac"),
            "unique_clusters": feature_corr("unique_clusters"),
            "cluster_reuse": feature_corr("cluster_reuse"),
        },
    }


def write_markdown(summary: dict, path: Path):
    lines = [
        "# Distillation Batch Difficulty Diagnostic",
        "",
        f"- Runs analyzed: {len(summary['runs'])}",
        f"- Cache batches observed: {summary['batches']}",
        f"- Cache batches repeated in at least two runs: {summary['shared_batches']}",
        "",
        "## Correlations With Mean Train Loss",
        "",
    ]
    for key, val in summary["correlations_with_mean_loss"].items():
        shown = "n/a" if val is None else f"{val:.4f}"
        lines.append(f"- `{key}`: {shown}")
    lines.extend(["", "## Hardest Repeated Batches", ""])
    cols = [
        "cache_batch_idx",
        "n_runs",
        "mean_loss",
        "mean_mlm_loss",
        "mean_distill_kl",
        "mean_teacher_entropy",
        "unique_clusters",
        "cluster_reuse",
    ]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
    for row in summary["top_hard_shared"]:
        vals = []
        for col in cols:
            val = row.get(col)
            if isinstance(val, float):
                vals.append(f"{val:.4f}")
            elif val is None:
                vals.append("")
            else:
                vals.append(str(val))
        lines.append("| " + " | ".join(vals) + " |")
    path.write_text("\n".join(lines) + "\n")


def main():
    args = parse_args()
    if not args.run:
        raise SystemExit("--run is required at least once")
    sidecar = read_sidecar_batch_features(args.sidecar_dir)
    summary = summarize_runs(args.run, sidecar, args.top_k)
    Path(args.out_json).write_text(json.dumps(summary, indent=2) + "\n")
    write_markdown(summary, Path(args.out_md))
    print(f"[done] wrote {args.out_md} and {args.out_json}")


if __name__ == "__main__":
    main()
