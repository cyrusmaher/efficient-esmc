#!/usr/bin/env python3
"""Compare two distillation runs on a common wall-clock grid.

This is intentionally lightweight: it reads dashboard-compatible metrics.jsonl files,
interpolates both runs over the same wall-clock interval, and reports throughput plus
lower-is-better AUC/mean deltas for the core distillation metrics.
"""

from __future__ import annotations

import argparse
import json
import math
from bisect import bisect_left
from pathlib import Path
from statistics import mean


METRICS = ("loss", "mlm_loss", "distill_kl", "distill_loss")


def load_rows(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if isinstance(rec.get("wall_s"), (int, float)) and rec["wall_s"] >= 0:
                rows.append(rec)
    rows.sort(key=lambda r: float(r["wall_s"]))
    return rows


def interp(rows: list[dict], key: str, x: float) -> float:
    pts = [
        (float(r["wall_s"]), float(r[key]))
        for r in rows
        if key in r and isinstance(r[key], (int, float)) and math.isfinite(float(r[key]))
    ]
    if not pts:
        return float("nan")
    xs = [p[0] for p in pts]
    i = bisect_left(xs, x)
    if i <= 0:
        return pts[0][1]
    if i >= len(pts):
        return pts[-1][1]
    x0, y0 = pts[i - 1]
    x1, y1 = pts[i]
    if x1 == x0:
        return y1
    return y0 + (y1 - y0) * ((x - x0) / (x1 - x0))


def grid_values(rows: list[dict], key: str, lo: float, hi: float, points: int) -> list[float]:
    if points <= 1:
        return [interp(rows, key, lo)]
    step = (hi - lo) / (points - 1)
    return [interp(rows, key, lo + i * step) for i in range(points)]


def final_at(rows: list[dict], key: str, hi: float) -> float:
    return interp(rows, key, hi)


def throughput(rows: list[dict], lo: float, hi: float) -> float:
    tok0 = interp(rows, "tokens", lo)
    tok1 = interp(rows, "tokens", hi)
    return (tok1 - tok0) / max(hi - lo, 1e-9)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline", help="baseline metrics.jsonl, usually PyTorch")
    ap.add_argument("candidate", help="candidate metrics.jsonl, usually JAX")
    ap.add_argument("--warmup_wall_s", type=float, default=300.0)
    ap.add_argument("--points", type=int, default=301)
    args = ap.parse_args()

    base_rows = load_rows(Path(args.baseline))
    cand_rows = load_rows(Path(args.candidate))
    if not base_rows or not cand_rows:
        raise SystemExit("both metrics files must contain rows")
    lo = max(args.warmup_wall_s, float(base_rows[0]["wall_s"]), float(cand_rows[0]["wall_s"]))
    hi = min(float(base_rows[-1]["wall_s"]), float(cand_rows[-1]["wall_s"]))
    if hi <= lo:
        raise SystemExit(f"no common wall-clock interval after warmup: lo={lo} hi={hi}")

    out = {
        "baseline": str(args.baseline),
        "candidate": str(args.candidate),
        "wall_interval_s": [lo, hi],
        "baseline_tok_s": throughput(base_rows, lo, hi),
        "candidate_tok_s": throughput(cand_rows, lo, hi),
    }
    out["candidate_tok_s_speedup"] = out["candidate_tok_s"] / max(out["baseline_tok_s"], 1e-9)

    comparisons = {}
    for key in METRICS:
        base_vals = grid_values(base_rows, key, lo, hi, args.points)
        cand_vals = grid_values(cand_rows, key, lo, hi, args.points)
        pairs = [
            (b, c) for b, c in zip(base_vals, cand_vals)
            if math.isfinite(b) and math.isfinite(c)
        ]
        if not pairs:
            continue
        base_mean = mean(b for b, _ in pairs)
        cand_mean = mean(c for _, c in pairs)
        comparisons[key] = {
            "baseline_mean": base_mean,
            "candidate_mean": cand_mean,
            "candidate_minus_baseline_mean": cand_mean - base_mean,
            "candidate_mean_ratio": cand_mean / max(base_mean, 1e-9),
            "baseline_final": final_at(base_rows, key, hi),
            "candidate_final": final_at(cand_rows, key, hi),
            "candidate_minus_baseline_final": (
                final_at(cand_rows, key, hi) - final_at(base_rows, key, hi)
            ),
            "candidate_lower_fraction": (
                sum(1 for b, c in pairs if c < b) / len(pairs)
            ),
        }
    out["metrics"] = comparisons
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
