#!/usr/bin/env python
"""Summarize 150M ESMC diagnostic runs from dashboard metadata.

The investigation depends on comparing runs across optimizer, precision, framework, and
masking while keeping the evidence tied to the actual run directories. This script reads
``meta.json`` and ``metrics.jsonl`` and reports the same post-warmup trend fields used by the
queues.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
BASE_CONFIG = {
    "framework": "pytorch",
    "precision": "bf16",
    "optimizer": "adamw",
    "mask_rate": 0.15,
    "mask_strategy": "bert",
    "batch_size": 12,
    "warmup": 2000,
    "lr_total_steps": 80_000,
}

# A signed trend alone is too weak for this investigation: the failed old setup can show a
# tiny negative slope while still being effectively flat near the unigram baseline. Treat a
# run as converging only when the post-warmup tail is meaningfully below the head and the
# log-step slope is not just numerical noise.
MIN_MEAN_LOSS_DROP = 0.02
MAX_SLOPE_LOG10_STEP = -0.01

DEFAULT_RUNS = [
    "runs_smoke/debug-150m-adamw-bert-uniref90-clustered-20260618",
    "runs/esmc-adamw-bs12-uniref90-m15bert-bf16-3h-adamw-bert-base-20260618-2341",
    "runs/esmc-adamw-bs12-uniref90-m15bert-fp8te-3h-adamw-bert-base-20260618-2341",
    "runs/esmc-jax-adamw-bs12-uniref90-m15bert-bf16-3h-adamw-bert-base-20260618-2341",
    "runs/esmc-jax-adamw-bs12-uniref90-m15bert-fp8te-3h-adamw-bert-base-20260618-2341",
    "runs/isolate-adamw-bs12-uniref90-m15mask-bf16-30m-mask-isolate-20260619-0725",
    "runs/isolate-adamw-bs12-uniref90-m30mask-bf16-30m-mask-isolate-20260619-0725",
    "runs/isolate-oldsetup-adamw-bs32-uniref90-m30mask-fp16-30m-20260619",
    "runs_smoke/debug-150m-adamw-uniref90-m30-fp16-lr3e4-20260618",
    "runs_smoke/debug-150m-muon-uniref90-m30-fp16-lr0p001-20260618",
    "runs_smoke/debug-150m-muon-uniref90-bert-lr0p001-20260618",
]

DEFAULT_RUN_GLOBS = [
    "runs/isolate-oldfactor-*-m30mask-*",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="*", help="run directories; defaults to the active 150M diagnostics")
    p.add_argument("--json", action="store_true", help="emit JSON instead of a tab-separated table")
    p.add_argument("--diagnosis", action="store_true",
                   help="also print root-cause interpretation from the current evidence")
    return p.parse_args()


def default_paths():
    paths = list(DEFAULT_RUNS)
    seen = set(paths)
    for pattern in DEFAULT_RUN_GLOBS:
        for path in sorted(REPO.glob(pattern)):
            rel = str(path.relative_to(REPO))
            if rel not in seen:
                paths.append(rel)
                seen.add(rel)
    return paths


def _load_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def read_metrics(run_dir: Path):
    rows = []
    path = run_dir / "metrics.jsonl"
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return rows
    for line in lines:
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        step = rec.get("step")
        loss = rec.get("loss")
        if (
            isinstance(step, (int, float))
            and isinstance(loss, (int, float))
            and math.isfinite(float(step))
            and math.isfinite(float(loss))
        ):
            rows.append(rec)
    return rows


def trend_summary(rows, warmup):
    post = [r for r in rows if r["step"] > max(warmup, 0)]
    if not post:
        return {"post_n": 0, "ok": None}
    window = max(1, min(50, len(post) // 4))
    head = sum(r["loss"] for r in post[:window]) / window
    tail = sum(r["loss"] for r in post[-window:]) / window
    slope = None
    if len(post) >= 3:
        xs = [math.log10(r["step"]) for r in post if r["step"] > 0]
        ys = [r["loss"] for r in post if r["step"] > 0]
        if len(xs) >= 3:
            xm = sum(xs) / len(xs)
            ym = sum(ys) / len(ys)
            den = sum((x - xm) ** 2 for x in xs)
            slope = sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / den if den else 0.0
    delta = tail - head
    sign_ok = tail < head and (slope is None or slope < 0)
    clear_drop = delta <= -MIN_MEAN_LOSS_DROP
    clear_slope = slope is None or slope <= MAX_SLOPE_LOG10_STEP
    return {
        "post_n": len(post),
        "trend_window": window,
        "head_loss": head,
        "tail_loss": tail,
        "delta_tail_head": delta,
        "slope_log10_step": slope,
        "trend_sign_ok": sign_ok,
        "ok": sign_ok and clear_drop and clear_slope,
    }


def config_deltas(cfg):
    deltas = []
    for key, base in BASE_CONFIG.items():
        actual = cfg.get(key, "pytorch" if key == "framework" else None)
        if actual != base:
            deltas.append(f"{key}={actual}!={base}")
    return deltas


def summarize_run(path):
    run_dir = Path(path)
    if not run_dir.is_absolute():
        run_dir = REPO / run_dir
    meta = _load_json(run_dir / "meta.json")
    cfg = meta.get("config") or {}
    rows = read_metrics(run_dir)
    latest = rows[-1] if rows else {}
    warmup = cfg.get("warmup") or cfg.get("lr_warmup_steps") or 0
    tr = trend_summary(rows, warmup)
    losses = [r["loss"] for r in rows]
    return {
        "run_id": meta.get("run_id") or run_dir.name,
        "path": str(run_dir.relative_to(REPO) if run_dir.is_relative_to(REPO) else run_dir),
        "status": meta.get("status", "missing" if not meta else "unknown"),
        "framework": cfg.get("framework", "pytorch"),
        "precision": cfg.get("precision"),
        "optimizer": cfg.get("optimizer"),
        "mask_rate": cfg.get("mask_rate"),
        "mask_strategy": cfg.get("mask_strategy"),
        "batch_size": cfg.get("batch_size"),
        "warmup": warmup,
        "lr_total_steps": cfg.get("lr_total_steps"),
        "lr": cfg.get("lr") or cfg.get("adamw_lr") or cfg.get("muon_lr"),
        "first_batch_sha256": cfg.get("first_batch_sha256"),
        "isolation_axis": cfg.get("isolation_axis"),
        "base_deltas": config_deltas(cfg),
        "latest_step": latest.get("step"),
        "latest_loss": latest.get("loss"),
        "tokens": latest.get("tokens"),
        "wall_s": latest.get("wall_s"),
        "best_loss": min(losses) if losses else None,
        **tr,
    }


def _fmt(value):
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, list):
        return ",".join(str(v) for v in value) if value else "base"
    return str(value)


def print_table(rows):
    fields = [
        "run_id", "status", "framework", "precision", "optimizer", "mask_rate",
        "mask_strategy", "batch_size", "latest_step", "tokens", "best_loss",
        "delta_tail_head", "slope_log10_step", "ok", "first_batch_sha256",
        "base_deltas",
    ]
    print("\t".join(fields))
    for row in rows:
        print("\t".join(_fmt(row.get(f)) for f in fields))


def _is_ok(row):
    return row.get("ok") is True and row.get("latest_step") is not None


def _is_terminal(row):
    return row.get("status") in {"done", "failed", "stopped"}


def _has_terminal_trend(row):
    return _is_terminal(row) and row.get("latest_step") is not None and row.get("ok") is not None


def _find_isolation(rows, mask_rate):
    for row in rows:
        if (
            "isolate-" in str(row.get("run_id", ""))
            and "oldsetup" not in str(row.get("run_id", ""))
            and row.get("mask_strategy") == "mask"
            and row.get("mask_rate") == mask_rate
        ):
            return row
    return None


def _find_old_setup_repro(rows):
    for row in rows:
        if "oldsetup" in str(row.get("run_id", "")):
            return row
    return None


def _old_factor_rows(rows):
    return [row for row in rows if str(row.get("run_id", "")).startswith("isolate-oldfactor-")]


def diagnosis(rows):
    """Convert the diagnostic table into explicit root-cause statements."""
    lines = []
    base_rows = [
        row for row in rows
        if row.get("framework") == "pytorch"
        and row.get("precision") == "bf16"
        and row.get("optimizer") == "adamw"
        and row.get("mask_rate") == 0.15
        and row.get("mask_strategy") == "bert"
        and row.get("batch_size") == 12
    ]
    if any(_is_ok(row) for row in base_rows):
        lines.append("ruled_out: 150M ESMC + AdamW + BF16 + batch12 trains under 15% BERT masking")
    else:
        lines.append("missing: no converging apples-to-apples PyTorch BF16/BERT base run found")

    if any(_is_ok(row) for row in rows if row.get("precision") == "fp8-te"):
        lines.append("ruled_out: PyTorch TE FP8 is not the convergence blocker for the BERT base")

    jax_bf16 = [
        row for row in rows
        if row.get("framework") == "jax" and row.get("precision") == "bf16"
    ]
    if any(_is_ok(row) for row in jax_bf16):
        lines.append("ruled_out: JAX BF16 follows a decreasing trend on the same BERT batches")

    old_failed = [
        row for row in rows
        if row.get("status") == "failed" and row.get("mask_strategy") == "mask"
    ]
    if old_failed:
        lines.append(
            "context: old failed pure-mask probes are confounded by "
            + "; ".join(f"{row.get('run_id')}[{_fmt(row.get('base_deltas'))}]" for row in old_failed)
        )

    m15 = _find_isolation(rows, 0.15)
    m30 = _find_isolation(rows, 0.3)
    if not m15 or not m30:
        lines.append("pending: same-base pure-mask isolation runs are not both present")
        return lines
    if m15.get("latest_step") is None or m30.get("latest_step") is None:
        lines.append("pending: same-base pure-mask isolation runs have not produced metrics yet")
        return lines
    if not (_has_terminal_trend(m15) and _has_terminal_trend(m30)):
        lines.append("pending: same-base pure-mask isolation runs are still running or lack terminal trend evidence")
        return lines
    if _is_ok(m15) and not _is_ok(m30):
        lines.append("likely_cause: 30% pure-mask objective/rate, because 15% pure-mask works but 30% does not")
    elif not _is_ok(m15) and not _is_ok(m30):
        lines.append("likely_cause: pure-mask corruption strategy, because both same-base pure-mask rates fail")
    elif _is_ok(m15) and _is_ok(m30):
        old_repro = _find_old_setup_repro(rows)
        if old_repro is None:
            lines.append(
                "likely_cause: old fp16/batch32/warmup100 setup, because same-base pure-mask runs converge"
            )
        elif not _has_terminal_trend(old_repro):
            lines.append(
                "pending: exact old fp16/batch32/warmup100 reproduction is still running or lacks terminal trend evidence"
            )
        elif _is_ok(old_repro):
            lines.append(
                "likely_cause: premature plateau gate, because the exact old setup eventually shows a decreasing trend"
            )
        else:
            lines.append(
                "likely_cause: old fp16/batch32/warmup100 setup, because same-base pure-mask runs converge but the exact old setup reproduces the plateau"
            )
        factor_rows = _old_factor_rows(rows)
        if factor_rows:
            pending = [row for row in factor_rows if not _has_terminal_trend(row)]
            if pending:
                lines.append(
                    "pending: old-setup single-factor isolation runs still running or missing metrics: "
                    + ", ".join(str(row.get("run_id")) for row in pending)
                )
            else:
                failed = [row for row in factor_rows if not _is_ok(row)]
                if not failed:
                    lines.append(
                        "likely_subcause: interaction among old setup factors, because all single-factor isolations converge"
                    )
                elif len(failed) == 1:
                    row = failed[0]
                    axis = row.get("isolation_axis") or row.get("run_id")
                    lines.append(
                        f"likely_subcause: {axis}, because that single-factor isolation fails while the other single-factor isolations converge"
                    )
                else:
                    lines.append(
                        "likely_subcauses: multiple old setup factors fail alone: "
                        + ", ".join(str(row.get("isolation_axis") or row.get("run_id")) for row in failed)
                    )
    else:
        lines.append("inconclusive: 15% pure-mask failed while 30% pure-mask did not; inspect run logs")
    return lines


def main():
    args = parse_args()
    paths = args.paths or default_paths()
    rows = [summarize_run(path) for path in paths]
    if args.json:
        print(json.dumps(rows, indent=2, sort_keys=True))
    else:
        print_table(rows)
        if args.diagnosis:
            print()
            print("diagnosis")
            for line in diagnosis(rows):
                print(f"- {line}")


if __name__ == "__main__":
    main()
