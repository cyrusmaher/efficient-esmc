#!/usr/bin/env python
"""Queue PyTorch-only ablations for the old 150M failure setup.

The nearest working control for the failed 30% pure-mask run is the same objective/data/model
under the good training setup:

  isolate-adamw-bs12-uniref90-m30mask-bf16-30m-mask-isolate-20260619-0725

This queue changes one old-setup factor at a time from that control:

  * precision: bf16 -> fp16
  * batch size: 12 -> 32
  * schedule: warmup 2000 / total 80000 -> warmup 100 / total 100000

If all three single-factor ablations converge while the exact old setup stays flat, the next
step is pairwise interactions. Keeping that out of the default queue avoids spending GPU time
before the single-factor evidence says it is needed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO / "runs"
LOGS_DIR = REPO / "logs"
PYTORCH = os.environ.get("PROTEIN_LM_PYTORCH_PYTHON", "/home/cyrus/miniconda3/envs/protein-esm/bin/python")
DATA = "/home/cyrus/data/protein/packed/uniref90_clustered"
N_PARAMS = 152_078_144
N_PARAMS_BODY = 151_490_240

BASE_RUN_ID = "isolate-adamw-bs12-uniref90-m30mask-bf16-30m-mask-isolate-20260619-0725"
BASE_CONFIG = "adamw-150m-m30mask-uniref90-clustered-bf16-bs12"
BASE_FIRST_BATCH_SHA256 = "c6d8567955877250"
OLD_FAILED_RUN_ID = "debug-150m-adamw-uniref90-m30-fp16-lr3e4-20260618"

BASE = {
    "precision": "bf16",
    "batch_size": 12,
    "warmup": 2000,
    "lr_total_steps": 80_000,
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stamp", default=str(int(time.time())))
    p.add_argument("--runs-dir", default=str(RUNS_DIR))
    p.add_argument("--pytorch-python", default=PYTORCH)
    p.add_argument("--time-limit-s", type=float, default=1800.0)
    p.add_argument("--steps", type=int, default=100_000_000)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def duration_tag(seconds: float) -> str:
    if seconds >= 3600 and abs(seconds / 3600 - round(seconds / 3600)) < 1e-9:
        return f"{int(round(seconds / 3600))}h"
    if seconds >= 60 and abs(seconds / 60 - round(seconds / 60)) < 1e-9:
        return f"{int(round(seconds / 60))}m"
    return f"{int(seconds)}s"


def base_deltas(precision: str, batch_size: int, warmup: int, lr_total_steps: int) -> list[str]:
    checks = [
        ("precision", precision, BASE["precision"]),
        ("batch_size", batch_size, BASE["batch_size"]),
        ("warmup", warmup, BASE["warmup"]),
        ("lr_total_steps", lr_total_steps, BASE["lr_total_steps"]),
    ]
    return [f"{name}={actual}!={expected}" for name, actual, expected in checks if actual != expected]


def variants():
    return [
        {
            "tag": "precision-fp16",
            "precision": "fp16",
            "batch_size": 12,
            "warmup": 2000,
            "lr_total_steps": 80_000,
            "isolation_axis": "precision",
        },
        {
            "tag": "batch32-bf16",
            "precision": "bf16",
            "batch_size": 32,
            "warmup": 2000,
            "lr_total_steps": 80_000,
            "isolation_axis": "batch_size",
        },
        {
            "tag": "schedule100-bf16",
            "precision": "bf16",
            "batch_size": 12,
            "warmup": 100,
            "lr_total_steps": 100_000,
            "isolation_axis": "lr_schedule",
        },
    ]


def build_runs(args):
    dur = duration_tag(args.time_limit_s)
    runs = []
    for spec in variants():
        deltas = base_deltas(
            spec["precision"],
            spec["batch_size"],
            spec["warmup"],
            spec["lr_total_steps"],
        )
        run_id = f"isolate-oldfactor-{spec['tag']}-m30mask-{dur}-{args.stamp}"
        expected_sha = BASE_FIRST_BATCH_SHA256 if spec["batch_size"] == BASE["batch_size"] else ""
        cmd = [
            args.pytorch_python,
            "src/train.py",
            "--arm", "esmc",
            "--size", "esmc-150m",
            "--loader", "clustered",
            "--data", DATA,
            "--batch_size", str(spec["batch_size"]),
            "--members_per_cluster", "8",
            "--max_len", "512",
            "--optimizer", "adamw",
            "--lr", "0.0003",
            "--precision", spec["precision"],
            "--mask_rate", "0.3",
            "--mask_strategy", "mask",
            "--steps", str(args.steps),
            "--warmup", str(spec["warmup"]),
            "--lr_total_steps", str(spec["lr_total_steps"]),
            "--time_limit_s", str(args.time_limit_s),
            "--log_every", str(args.log_every),
            "--num_workers", "6",
            "--seed", "0",
            "--ckpt_every", "0",
            "--runs_dir", str(RUNS_DIR),
            "--base_run_id", BASE_RUN_ID,
            "--base_config", BASE_CONFIG,
            "--base_deltas_json", json.dumps(deltas),
            "--isolation_axis", spec["isolation_axis"],
            "--queued_by", "tools/queue_oldsetup_factor_isolations.py",
            "--run_id", run_id,
        ]
        if expected_sha:
            cmd += ["--expected_first_batch_sha256", expected_sha]
        meta = {
            "run_id": run_id,
            "arm": "esmc",
            "model": "ESMC",
            "n_params": N_PARAMS,
            "n_params_body": N_PARAMS_BODY,
            "config": {
                "framework": "pytorch",
                "size": "esmc-150m",
                "architecture": "esmc",
                "batch_size": spec["batch_size"],
                "effective_batch": spec["batch_size"],
                "max_len": 512,
                "steps": args.steps,
                "time_limit_s": args.time_limit_s,
                "warmup": spec["warmup"],
                "lr_total_steps": spec["lr_total_steps"],
                "optimizer": "adamw",
                "lr": 3e-4,
                "adamw_lr": 3e-4,
                "precision": spec["precision"],
                "loader": "clustered",
                "seed": 0,
                "mask_rate": 0.3,
                "mask_strategy": "mask",
                "num_workers": 6,
                "members_per_cluster": 8,
                "min_members": None,
                "base_run_id": BASE_RUN_ID,
                "base_config": BASE_CONFIG,
                "base_deltas": deltas,
                "expected_first_batch_sha256": expected_sha or None,
                "nearest_working_run_id": BASE_RUN_ID,
                "old_failed_run_id": OLD_FAILED_RUN_ID,
                "isolation_axis": spec["isolation_axis"],
                "queued_by": "tools/queue_oldsetup_factor_isolations.py",
            },
            "data": DATA,
            "status": "queued",
            "start_unix": int(time.time()),
        }
        runs.append((run_id, cmd, meta))
    return runs


def write_meta(run_id: str, meta: dict):
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    (run_dir / "metrics.jsonl").touch()


def read_rows(run_id: str):
    path = RUNS_DIR / run_id / "metrics.jsonl"
    rows = []
    try:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if isinstance(rec.get("step"), (int, float)) and isinstance(rec.get("loss"), (int, float)):
                rows.append(rec)
    except (OSError, json.JSONDecodeError):
        pass
    return rows


def trend_summary(run_id: str, warmup: int):
    rows = [r for r in read_rows(run_id) if r["step"] > warmup]
    if not rows:
        return {"n": 0, "ok": None}
    window = max(1, min(20, len(rows) // 4))
    head = sum(r["loss"] for r in rows[:window]) / window
    tail = sum(r["loss"] for r in rows[-window:]) / window
    slope = None
    if len(rows) >= 3:
        xs = [math.log10(r["step"]) for r in rows]
        ys = [r["loss"] for r in rows]
        xm = sum(xs) / len(xs)
        ym = sum(ys) / len(ys)
        den = sum((x - xm) ** 2 for x in xs)
        slope = sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / den if den else 0.0
    return {
        "n": len(rows),
        "first_step": rows[0]["step"],
        "last_step": rows[-1]["step"],
        "head_loss": head,
        "tail_loss": tail,
        "delta_tail_head": tail - head,
        "slope_log10_step": slope,
        "best_loss": min(r["loss"] for r in rows),
        "ok": tail < head and (slope is None or slope < 0) and (tail - head) <= -0.02,
    }


def write_diagnosis(stamp: str, log):
    out_path = LOGS_DIR / f"150m-diagnosis-after-oldfactor-isolations-{stamp}.txt"
    cmd = [sys.executable, "tools/analyze_150m_runs.py", "--diagnosis"]
    with out_path.open("w") as out:
        proc = subprocess.run(cmd, cwd=REPO, stdout=out, stderr=subprocess.STDOUT)
    print(f"[oldfactor] DIAGNOSIS {out_path} rc={proc.returncode}", file=log)
    return out_path


def main():
    global RUNS_DIR
    args = parse_args()
    runs_dir = Path(args.runs_dir)
    if not runs_dir.is_absolute():
        runs_dir = REPO / runs_dir
    RUNS_DIR = runs_dir
    RUNS_DIR.mkdir(exist_ok=True)
    LOGS_DIR.mkdir(exist_ok=True)
    runs = build_runs(args)
    log_path = LOGS_DIR / f"oldsetup-factor-isolations-{args.stamp}.log"
    with log_path.open("a", buffering=1) as log:
        if args.dry_run:
            for run_id, cmd, meta in runs:
                print(json.dumps({"run_id": run_id, "cmd": cmd, "meta": meta}, indent=2))
            print(log_path)
            return
        if not Path(args.pytorch_python).exists():
            raise SystemExit(f"missing PyTorch Python interpreter: {args.pytorch_python}")
        for run_id, _cmd, meta in runs:
            write_meta(run_id, meta)

        env = os.environ.copy()
        env.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
        for run_id, cmd, meta in runs:
            warmup = int(meta["config"]["warmup"])
            print(f"[oldfactor] START {run_id} {time.strftime('%F %T')}", file=log)
            print("[oldfactor] CMD " + " ".join(cmd), file=log)
            proc = subprocess.run(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
            trend = trend_summary(run_id, warmup)
            print(f"[oldfactor] TREND {run_id} {json.dumps(trend, sort_keys=True)}", file=log)
            if proc.returncode:
                print(f"[oldfactor] FAILED {run_id} rc={proc.returncode}", file=log)
                write_diagnosis(args.stamp, log)
                raise SystemExit(proc.returncode)
            print(f"[oldfactor] DONE {run_id} {time.strftime('%F %T')}", file=log)
        write_diagnosis(args.stamp, log)
        print(f"[oldfactor] EXIT {time.strftime('%F %T')}", file=log)
    print(log_path)


if __name__ == "__main__":
    main()
