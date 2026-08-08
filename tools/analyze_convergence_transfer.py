#!/usr/bin/env python3
"""Analyze whether throughput gain transfers into wall-clock convergence gain.

The question is not just "is JAX faster?"  It is:

1. At the same wall-clock time, is the faster run lower on loss/KL?
2. At the same number of consumed tokens, are the runs comparable?
3. Is the wall-clock gain explainable by the token throughput gain, or is the faster
   implementation losing quality per token?

This script reads dashboard-compatible metrics.jsonl files and reports all three views.
It intentionally refuses to extrapolate a baseline loss-vs-token curve beyond the tokens
actually observed in the baseline run.
"""
from __future__ import annotations

import argparse
import json
import math
from bisect import bisect_left
from pathlib import Path


METRICS = ("loss", "mlm_loss", "distill_kl", "distill_loss")


def load_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row.get("wall_s"), (int, float)):
                continue
            if not isinstance(row.get("tokens"), (int, float)):
                continue
            if not math.isfinite(float(row["wall_s"])) or not math.isfinite(float(row["tokens"])):
                continue
            rows.append(row)
    rows.sort(key=lambda r: (float(r["wall_s"]), float(r["tokens"])))
    return rows


def series(rows: list[dict], x_key: str, y_key: str) -> tuple[list[float], list[float]]:
    pairs = []
    for row in rows:
        if y_key not in row:
            continue
        x = float(row[x_key])
        y = float(row[y_key])
        if math.isfinite(x) and math.isfinite(y):
            pairs.append((x, y))
    if not pairs:
        return [], []

    # np.interp needs strictly increasing x. Keep the last value for duplicate x.
    compact: list[tuple[float, float]] = []
    for x, y in pairs:
        if compact and x == compact[-1][0]:
            compact[-1] = (x, y)
        elif not compact or x > compact[-1][0]:
            compact.append((x, y))
    return [p[0] for p in compact], [p[1] for p in compact]


def linspace(lo: float, hi: float, points: int) -> list[float]:
    if points <= 1:
        return [lo]
    step = (hi - lo) / float(points - 1)
    return [lo + i * step for i in range(points)]


def interp_points(xs: list[float], ys: list[float], grid: list[float]) -> list[float]:
    if not xs:
        return [float("nan")] * len(grid)
    out = []
    for x in grid:
        i = bisect_left(xs, x)
        if i <= 0:
            out.append(ys[0])
        elif i >= len(xs):
            out.append(ys[-1])
        else:
            x0, y0 = xs[i - 1], ys[i - 1]
            x1, y1 = xs[i], ys[i]
            if x1 == x0:
                out.append(y1)
            else:
                out.append(y0 + (y1 - y0) * ((x - x0) / (x1 - x0)))
    return out


def interp(rows: list[dict], x_key: str, y_key: str, grid: list[float]) -> list[float]:
    xs, ys = series(rows, x_key, y_key)
    return interp_points(xs, ys, grid)


def smooth(values: list[float], window: int) -> list[float]:
    if window <= 1:
        return values
    window = min(window, len(values))
    if window <= 1:
        return values
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    padded = [values[0]] * pad_left + values + [values[-1]] * pad_right
    out = []
    running = sum(padded[:window])
    out.append(running / float(window))
    for i in range(window, len(padded)):
        running += padded[i] - padded[i - window]
        out.append(running / float(window))
    return out


def mean_finite(values: list[float]) -> float:
    vals = [v for v in values if math.isfinite(v)]
    if not vals:
        return float("nan")
    return float(sum(vals) / len(vals))


def fraction_negative(values: list[float]) -> float:
    vals = [v for v in values if math.isfinite(v)]
    if not vals:
        return float("nan")
    return float(sum(1 for v in vals if v < 0.0) / len(vals))


def slope_per_billion_tokens(rows: list[dict], metric: str, lo_tok: float, hi_tok: float) -> float:
    xs, ys = series(rows, "tokens", metric)
    pairs = [(x, y) for x, y in zip(xs, ys) if lo_tok <= x <= hi_tok]
    if len(pairs) < 3:
        return float("nan")
    x0 = pairs[0][0]
    x = [(p[0] - x0) / 1e9 for p in pairs]
    y = [p[1] for p in pairs]
    if max(x) - min(x) <= 0:
        return float("nan")
    mx = sum(x) / len(x)
    my = sum(y) / len(y)
    den = sum((v - mx) ** 2 for v in x)
    if den <= 0:
        return float("nan")
    num = sum((vx - mx) * (vy - my) for vx, vy in zip(x, y))
    return float(num / den)


def summarize_metric(
    baseline: list[dict],
    candidate: list[dict],
    metric: str,
    wall_grid: list[float],
    token_grid: list[float],
    smooth_window: int,
) -> dict:
    base_wall = smooth(interp(baseline, "wall_s", metric, wall_grid), smooth_window)
    cand_wall = smooth(interp(candidate, "wall_s", metric, wall_grid), smooth_window)
    wall_diff = [c - b for b, c in zip(base_wall, cand_wall)]

    base_tok = smooth(interp(baseline, "tokens", metric, token_grid), smooth_window)
    cand_tok = smooth(interp(candidate, "tokens", metric, token_grid), smooth_window)
    token_diff = [c - b for b, c in zip(base_tok, cand_tok)]

    return {
        "same_wall_candidate_minus_baseline_mean": mean_finite(wall_diff),
        "same_wall_candidate_lower_fraction": fraction_negative(wall_diff),
        "same_wall_candidate_minus_baseline_final": float(wall_diff[-1]),
        "same_token_candidate_minus_baseline_mean": mean_finite(token_diff),
        "same_token_candidate_lower_fraction": fraction_negative(token_diff),
        "same_token_candidate_minus_baseline_final": float(token_diff[-1]),
        "baseline_slope_per_1b_tokens": slope_per_billion_tokens(
            baseline, metric, float(token_grid[0]), float(token_grid[-1])),
        "candidate_slope_per_1b_tokens": slope_per_billion_tokens(
            candidate, metric, float(token_grid[0]), float(token_grid[-1])),
    }


def converted_gain(
    baseline: list[dict],
    candidate: list[dict],
    metric: str,
    lo_wall: float,
    hi_wall: float,
    points: int,
    smooth_window: int,
) -> dict:
    """Estimate baseline-curve gain from candidate's higher tokens/sec.

    For each wall time t, compare the baseline metric at baseline_tokens(t) with the
    baseline metric at candidate_tokens(t). This is the gain expected if the candidate
    matched baseline quality per token exactly and only differed by token throughput.
    We restrict to times where candidate_tokens(t) is inside the observed baseline token
    range; otherwise the estimate would be extrapolation.
    """
    wall = linspace(lo_wall, hi_wall, points)
    base_tokens = interp(baseline, "wall_s", "tokens", wall)
    cand_tokens = interp(candidate, "wall_s", "tokens", wall)

    base_tok_x, _ = series(baseline, "tokens", metric)
    if not base_tok_x:
        return {"status": "missing_metric"}
    observed_hi = float(base_tok_x[-1])
    kept = [
        (w, bt, ct)
        for w, bt, ct in zip(wall, base_tokens, cand_tokens)
        if ct <= observed_hi
    ]
    if len(kept) < 3:
        return {
            "status": "insufficient_baseline_token_horizon",
            "baseline_max_tokens": observed_hi,
            "candidate_tokens_at_lo": float(cand_tokens[0]),
        }

    wall = [p[0] for p in kept]
    base_tokens = [p[1] for p in kept]
    cand_tokens = [p[2] for p in kept]
    base_at_base_tokens = smooth(interp(baseline, "tokens", metric, base_tokens), smooth_window)
    base_at_cand_tokens = smooth(interp(baseline, "tokens", metric, cand_tokens), smooth_window)
    expected = [c - b for b, c in zip(base_at_base_tokens, base_at_cand_tokens)]

    cand_at_wall = smooth(interp(candidate, "wall_s", metric, wall), smooth_window)
    base_at_wall = smooth(interp(baseline, "wall_s", metric, wall), smooth_window)
    actual = [c - b for b, c in zip(base_at_wall, cand_at_wall)]

    expected_mean = mean_finite(expected)
    actual_mean = mean_finite(actual)
    return {
        "status": "ok",
        "wall_interval_s": [float(wall[0]), float(wall[-1])],
        "baseline_max_tokens": observed_hi,
        "candidate_tokens_at_interval_end": float(cand_tokens[-1]),
        "expected_candidate_minus_baseline_mean_from_baseline_token_curve": expected_mean,
        "actual_candidate_minus_baseline_mean": actual_mean,
        "actual_over_expected_ratio": (
            actual_mean / expected_mean
            if math.isfinite(actual_mean) and math.isfinite(expected_mean) and abs(expected_mean) > 1e-12
            else float("nan")
        ),
    }


def throughput(rows: list[dict], lo_wall: float, hi_wall: float) -> float:
    grid = [lo_wall, hi_wall]
    tok = interp(rows, "wall_s", "tokens", grid)
    return float((tok[-1] - tok[0]) / max(hi_wall - lo_wall, 1e-9))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline", help="baseline metrics.jsonl, usually PyTorch")
    ap.add_argument("candidate", help="candidate metrics.jsonl, usually JAX")
    ap.add_argument("--warmup_wall_s", type=float, default=300.0)
    ap.add_argument("--points", type=int, default=601)
    ap.add_argument("--smooth_points", type=int, default=21)
    args = ap.parse_args()

    baseline = load_rows(Path(args.baseline))
    candidate = load_rows(Path(args.candidate))
    if not baseline or not candidate:
        raise SystemExit("both metrics files must contain usable rows")

    lo_wall = max(args.warmup_wall_s, float(baseline[0]["wall_s"]), float(candidate[0]["wall_s"]))
    hi_wall = min(float(baseline[-1]["wall_s"]), float(candidate[-1]["wall_s"]))
    if hi_wall <= lo_wall:
        raise SystemExit(f"no common wall interval after warmup: lo={lo_wall} hi={hi_wall}")
    wall_grid = linspace(lo_wall, hi_wall, args.points)

    base_tokens_at_lo = float(interp(baseline, "wall_s", "tokens", [lo_wall])[0])
    cand_tokens_at_lo = float(interp(candidate, "wall_s", "tokens", [lo_wall])[0])
    base_tokens_at_hi = float(interp(baseline, "wall_s", "tokens", [hi_wall])[0])
    cand_tokens_at_hi = float(interp(candidate, "wall_s", "tokens", [hi_wall])[0])
    lo_tok = max(base_tokens_at_lo, cand_tokens_at_lo)
    hi_tok = min(base_tokens_at_hi, cand_tokens_at_hi)
    if hi_tok <= lo_tok:
        raise SystemExit(f"no common token interval after warmup: lo={lo_tok} hi={hi_tok}")
    token_grid = linspace(lo_tok, hi_tok, args.points)

    result = {
        "baseline": args.baseline,
        "candidate": args.candidate,
        "wall_interval_s": [lo_wall, hi_wall],
        "common_token_interval": [lo_tok, hi_tok],
        "baseline_tok_s": throughput(baseline, lo_wall, hi_wall),
        "candidate_tok_s": throughput(candidate, lo_wall, hi_wall),
        "smooth_points": args.smooth_points,
        "metrics": {},
    }
    result["candidate_tok_s_speedup"] = (
        result["candidate_tok_s"] / max(result["baseline_tok_s"], 1e-9)
    )

    for metric in METRICS:
        result["metrics"][metric] = summarize_metric(
            baseline, candidate, metric, wall_grid, token_grid, args.smooth_points)
        result["metrics"][metric]["throughput_converted_gain"] = converted_gain(
            baseline,
            candidate,
            metric,
            lo_wall,
            hi_wall,
            args.points,
            args.smooth_points,
        )

    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
