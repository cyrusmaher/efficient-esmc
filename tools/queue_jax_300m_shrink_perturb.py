#!/usr/bin/env python3
"""Queue 300M ESMC-6B distillation shrink-and-perturb probes.

The checkpoint is intentionally the exported upstream ESMC 300M model, not a local
distillation checkpoint. Runs are short validation-gated probes written to runs_lrfinder.
Perturbation uses the upstream PyTorch module default initialization distribution,
scaled by --perturb_factor, rather than parameter-std noise.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import time
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
TRAIN_MANIFEST = "/home/cyrus/data/protein/distill/esmc6b/train-b12x250000-bert15-20260620/manifest.jsonl"
VAL_MANIFEST = "/home/cyrus/data/protein/distill/esmc6b/val-b12x4096-bert15-seed123-20260620/manifest.jsonl"
INIT_NPZ = "/home/cyrus/data/protein/checkpoints/esmc-300m-2024-12-jax.npz"


def _default_jax_python() -> str:
    env_override = os.environ.get("PROTEIN_LM_JAX_PYTHON")
    if env_override:
        return env_override
    for candidate in (
        "/home/cyrus/projects/protein-lm/.venv/jax-bench/bin/python",
        "/home/cyrus/miniconda3/envs/jax-bench/bin/python",
        "/tmp/jax-bench-env/bin/python",
    ):
        if os.path.exists(candidate):
            return candidate
    return "/home/cyrus/miniconda3/envs/jax-bench/bin/python"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stamp", default=time.strftime("%Y%m%d-%H%M%S"))
    p.add_argument("--runs-dir", default=str(REPO / "runs_lrfinder"))
    p.add_argument("--jax-python", default=_default_jax_python())
    p.add_argument("--init-npz", default=INIT_NPZ)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--val-every", type=int, default=100)
    p.add_argument("--val-batches", type=int, default=64)
    p.add_argument("--time-limit-s", type=float, default=7200.0)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--combine", type=int, default=16)
    p.add_argument("--warmup-tokens", type=int, default=2_500_000)
    p.add_argument("--total-tokens", type=int, default=1_249_083_846)
    p.add_argument("--poll-s", type=float, default=20.0)
    p.add_argument("--plateau-patience", type=int, default=3)
    p.add_argument("--plateau-min-delta", type=float, default=0.003)
    p.add_argument("--diverge-patience", type=int, default=2)
    p.add_argument("--diverge-delta", type=float, default=0.08)
    p.add_argument("--require-power-limit-w", type=float, default=300.0)
    p.add_argument("--skip-power-check", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def configs():
    return [
        ("control-s1p0", 1.00, 0.000),
        ("noise0p05", 1.00, 0.050),
        ("noise0p10", 1.00, 0.100),
        ("noise0p15", 1.00, 0.150),
        ("noise0p20", 1.00, 0.200),
        ("shrink0p6", 0.60, 0.000),
        ("shrink0p3", 0.30, 0.000),
        ("shrink0p6-noise0p1", 0.60, 0.100),
        ("shrink0p3-noise0p1", 0.30, 0.100),
    ]


def float_tag(x: float) -> str:
    return f"{x:.4g}".replace(".", "p").replace("-", "m")


def check_gpu_power_limit(max_w: float):
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=power.limit",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip().splitlines()
    if not out:
        raise SystemExit("could not read GPU power limit with nvidia-smi")
    limit = float(out[0].strip())
    if limit > max_w + 1e-3:
        raise SystemExit(
            f"GPU power limit is {limit:g} W, above required {max_w:g} W. "
            f"Run: sudo nvidia-smi -pl {int(max_w)}"
        )


def read_metrics(path: Path):
    rows = []
    try:
        for line in path.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    except OSError:
        pass
    return rows


def val_rows(rows):
    return [
        r for r in rows
        if isinstance(r.get("val_loss"), (int, float)) and math.isfinite(float(r["val_loss"]))
    ]


def should_stop_for_divergence(vals, patience: int, delta: float):
    if len(vals) < max(3, patience + 1):
        return False, ""
    best = min(float(r["val_loss"]) for r in vals[:-patience])
    recent = vals[-patience:]
    bad = all(float(r["val_loss"]) > best + delta for r in recent)
    worsening = all(
        float(recent[i]["val_loss"]) >= float(recent[i - 1]["val_loss"])
        for i in range(1, len(recent))
    )
    if bad and worsening:
        losses = [float(r["val_loss"]) for r in recent]
        return True, f"val_loss diverged: best={best:.4f} recent={losses}"
    return False, ""


def should_stop_for_plateau(vals, patience: int, min_delta: float):
    if len(vals) < patience + 2:
        return False, ""
    best = float("inf")
    best_i = -1
    for i, row in enumerate(vals):
        val = float(row["val_loss"])
        if val < best - min_delta:
            best = val
            best_i = i
    checks_since_improvement = len(vals) - 1 - best_i
    if checks_since_improvement >= patience:
        recent = [float(r["val_loss"]) for r in vals[-patience:]]
        return (
            True,
            f"val_loss plateau: best={best:.4f} checks_since_improvement="
            f"{checks_since_improvement} recent={recent}",
        )
    return False, ""


def command(run_id: str, shrink: float, perturb: float, args):
    return [
        args.jax_python, "tools/bench_jax_esmc.py",
        "--size", "esmc-300m",
        "--distill_manifest", TRAIN_MANIFEST,
        "--distill_val_manifest", VAL_MANIFEST,
        "--val_every", str(args.val_every),
        "--val_batches", str(args.val_batches),
        "--distill_combine_batches", str(args.combine),
        "--distill_split_batch_size", "12",
        "--distill_temperature", "2.0",
        "--distill_weight", "1.0",
        "--hard_ce_weight", "0.5",
        "--init_checkpoint", str(Path(args.init_npz).resolve()),
        "--init_checkpoint_source", "esmc-300m-2024-12-upstream",
        "--init_scheme", "torch_default",
        "--shrink_factor", str(shrink),
        "--perturb_factor", str(perturb),
        "--perturb_mode", "fresh_init",
        "--batch_size", "12",
        "--seq_len", "512",
        "--dtype", "bf16",
        "--attention", "cudnn",
        "--remat",
        "--optimizer", "adamw",
        "--lr", str(args.lr),
        "--weight_decay", "0.1",
        "--no_weight_decay_embeddings",
        "--grad_clip", "1.0",
        "--lr_schedule", "wsd",
        "--lr_decay_frac", "0.1",
        "--lr_min_frac", "0.1",
        "--lr_warmup_steps", "1000",
        "--lr_total_steps", "100000000",
        "--lr_warmup_tokens", str(args.warmup_tokens),
        "--lr_total_tokens", str(args.total_tokens),
        "--steps", str(args.steps),
        "--warmup_steps", "1",
        "--time_limit_s", str(args.time_limit_s),
        "--log_every", "50",
        "--mask_strategy", "bert",
        "--seed", "0",
        "--run_id", run_id,
        "--runs_dir", str(Path(args.runs_dir).resolve()),
        "--profile_steps", "0",
        "--ckpt_every", str(args.val_every),
        "--json_out", str(REPO / "logs" / f"{run_id}.summary.json"),
    ]


def run_one(name: str, shrink: float, perturb: float, args, queue_log):
    run_id = (
        f"sp-300m-esmc6b-{name}-lr{float_tag(args.lr)}-"
        f"c{args.combine}-{args.stamp}"
    )
    run_dir = Path(args.runs_dir).resolve() / run_id
    metrics_path = run_dir / "metrics.jsonl"
    log_path = REPO / "logs" / f"{run_id}.log"
    cmd = command(run_id, shrink, perturb, args)
    print(
        f"[queue] start run_id={run_id} shrink={shrink:g} perturb={perturb:g} "
        f"lr={args.lr:g} combine={args.combine}",
        file=queue_log,
        flush=True,
    )
    print("[queue] cmd=" + " ".join(cmd), file=queue_log, flush=True)
    if args.dry_run:
        return {"run_id": run_id, "status": "dry_run", "cmd": cmd}
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        proc = subprocess.Popen(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
        stopped_reason = ""
        last_status_step = None
        while True:
            rc = proc.poll()
            rows = read_metrics(metrics_path)
            vals = val_rows(rows)
            if vals:
                last = vals[-1]
                step = last.get("step")
                if step != last_status_step:
                    last_status_step = step
                    print(
                        f"[queue] status run_id={run_id} step={step} "
                        f"val_loss={last.get('val_loss'):.4f} "
                        f"val_mlm={last.get('val_mlm_loss'):.4f} "
                        f"val_kl={last.get('val_distill_kl'):.4f}",
                        file=queue_log,
                        flush=True,
                    )
            stop, reason = should_stop_for_divergence(
                vals, args.diverge_patience, args.diverge_delta
            )
            if not stop:
                stop, reason = should_stop_for_plateau(
                    vals, args.plateau_patience, args.plateau_min_delta
                )
            if rc is not None:
                break
            if stop:
                stopped_reason = reason
                print(f"[queue] stopping run_id={run_id}: {reason}", file=queue_log, flush=True)
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                break
            time.sleep(args.poll_s)
    rows = read_metrics(metrics_path)
    vals = val_rows(rows)
    status = "stopped_early" if stopped_reason else ("done" if proc.returncode == 0 else "failed")
    summary = {
        "run_id": run_id,
        "status": status,
        "returncode": proc.returncode,
        "stopped_reason": stopped_reason,
        "metrics": str(metrics_path),
        "log": str(log_path),
        "checkpoint": str(run_dir / "latest.npz"),
        "shrink_factor": shrink,
        "perturb_factor": perturb,
        "perturb_mode": "fresh_init",
        "n_metrics": len(rows),
        "n_val": len(vals),
        "last_val": vals[-1] if vals else None,
        "best_val_loss": min((float(r["val_loss"]) for r in vals), default=None),
        "best_val_mlm_loss": min((float(r["val_mlm_loss"]) for r in vals), default=None),
        "best_val_distill_kl": min((float(r["val_distill_kl"]) for r in vals), default=None),
    }
    print("[queue] finish " + json.dumps(summary, sort_keys=True), file=queue_log, flush=True)
    return summary


def main():
    args = parse_args()
    if not Path(args.jax_python).exists():
        raise SystemExit(f"missing JAX python: {args.jax_python}")
    if not Path(args.init_npz).exists():
        raise SystemExit(f"missing upstream ESMC 300M checkpoint: {args.init_npz}")
    if not args.skip_power_check and not args.dry_run:
        check_gpu_power_limit(args.require_power_limit_w)
    Path(args.runs_dir).mkdir(parents=True, exist_ok=True)
    (REPO / "logs").mkdir(exist_ok=True)
    summaries = []
    queue_log_path = REPO / "logs" / f"sp-300m-esmc6b-{args.stamp}.log"
    with queue_log_path.open("w") as queue_log:
        for name, shrink, perturb in configs():
            summaries.append(run_one(name, shrink, perturb, args, queue_log))
        print("[queue] all_done", file=queue_log, flush=True)
    summary_path = REPO / "logs" / f"sp-300m-esmc6b-{args.stamp}.summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2))
    print(f"[queue] summary={summary_path}")


if __name__ == "__main__":
    main()
