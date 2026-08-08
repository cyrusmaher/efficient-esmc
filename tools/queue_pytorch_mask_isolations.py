#!/usr/bin/env python
"""Queue PyTorch-only mask ablations from the working 150M AdamW/BERT base.

This intentionally changes only the MLM corruption setting from the current nearest-working
run family:

  * AdamW, lr=3e-4, bf16
  * ESMC 150M, batch 12, max_len 512
  * UniRef90 clustered, members_per_cluster=8, seed 0
  * warmup=2000, lr_total_steps=80000

The point is to isolate whether the non-converging 150M runs are explained by pure-mask /
30%-masking, rather than optimizer, model size, data, or FP8/JAX.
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
BASE_RUN_ID = "debug-150m-adamw-bert-uniref90-clustered-20260618"
BASE_CONFIG = "adamw-150m-bert-uniref90-clustered"


def base_deltas(mask_rate: float, mask_strategy: str) -> list[str]:
    deltas = []
    if abs(float(mask_rate) - 0.15) > 1e-12:
        deltas.append(f"mask_rate={mask_rate}!=0.15")
    if mask_strategy != "bert":
        deltas.append(f"mask_strategy={mask_strategy}!=bert")
    return deltas


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stamp", default=str(int(time.time())))
    p.add_argument("--runs-dir", default=str(RUNS_DIR))
    p.add_argument("--pytorch-python", default=PYTORCH)
    p.add_argument("--time-limit-s", type=float, default=1800.0)
    p.add_argument("--steps", type=int, default=100_000_000)
    p.add_argument("--warmup", type=int, default=2000)
    p.add_argument("--lr-total-steps", type=int, default=80_000)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--wait-screen", default="",
                   help="optional host screen session name to wait for before launching")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def duration_tag(seconds: float) -> str:
    if seconds >= 3600 and abs(seconds / 3600 - round(seconds / 3600)) < 1e-9:
        return f"{int(round(seconds / 3600))}h"
    if seconds >= 60 and abs(seconds / 60 - round(seconds / 60)) < 1e-9:
        return f"{int(round(seconds / 60))}m"
    return f"{int(seconds)}s"


def screen_exists(name: str) -> bool:
    if not name:
        return False
    proc = subprocess.run(["screen", "-ls"], capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        if name in line and "Dead" not in line:
            return True
    return False


def wait_for_screen(name: str, log):
    while screen_exists(name):
        print(f"[isolate] waiting for screen {name} {time.strftime('%F %T')}", file=log)
        time.sleep(60)


def build_runs(args):
    dur = duration_tag(args.time_limit_s)
    variants = [
        ("m15mask", 0.15, "mask"),
        ("m30mask", 0.30, "mask"),
    ]
    runs = []
    for tag, mask_rate, mask_strategy in variants:
        run_id = f"isolate-adamw-bs12-uniref90-{tag}-bf16-{dur}-{args.stamp}"
        deltas = base_deltas(mask_rate, mask_strategy)
        cmd = [
            args.pytorch_python,
            "src/train.py",
            "--arm", "esmc",
            "--size", "esmc-150m",
            "--loader", "clustered",
            "--data", DATA,
            "--batch_size", "12",
            "--members_per_cluster", "8",
            "--max_len", "512",
            "--optimizer", "adamw",
            "--lr", "0.0003",
            "--precision", "bf16",
            "--mask_rate", str(mask_rate),
            "--mask_strategy", mask_strategy,
            "--steps", str(args.steps),
            "--warmup", str(args.warmup),
            "--lr_total_steps", str(args.lr_total_steps),
            "--time_limit_s", str(args.time_limit_s),
            "--log_every", str(args.log_every),
            "--num_workers", "6",
            "--seed", "0",
            "--ckpt_every", "0",
            "--runs_dir", str(RUNS_DIR),
            "--base_run_id", BASE_RUN_ID,
            "--base_config", BASE_CONFIG,
            "--base_deltas_json", json.dumps(deltas),
            "--isolation_axis", "mask_strategy_and_rate",
            "--queued_by", "tools/queue_pytorch_mask_isolations.py",
            "--run_id", run_id,
        ]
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
                "batch_size": 12,
                "effective_batch": 12,
                "max_len": 512,
                "steps": args.steps,
                "time_limit_s": args.time_limit_s,
                "warmup": args.warmup,
                "lr_total_steps": args.lr_total_steps,
                "optimizer": "adamw",
                "lr": 3e-4,
                "adamw_lr": 3e-4,
                "precision": "bf16",
                "loader": "clustered",
                "seed": 0,
                "mask_rate": mask_rate,
                "mask_strategy": mask_strategy,
                "num_workers": 6,
                "members_per_cluster": 8,
                "min_members": None,
                "base_run_id": BASE_RUN_ID,
                "base_config": BASE_CONFIG,
                "base_deltas": deltas,
                "isolation_axis": "mask_strategy_and_rate",
                "queued_by": "tools/queue_pytorch_mask_isolations.py",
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
        "ok": (tail < head and (slope is None or slope < 0)),
    }


def write_diagnosis(stamp: str, log):
    out_path = LOGS_DIR / f"150m-diagnosis-after-mask-isolations-{stamp}.txt"
    cmd = [sys.executable, "tools/analyze_150m_runs.py", "--diagnosis"]
    with out_path.open("w") as out:
        proc = subprocess.run(cmd, cwd=REPO, stdout=out, stderr=subprocess.STDOUT)
    print(f"[isolate] DIAGNOSIS {out_path} rc={proc.returncode}", file=log)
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
    log_path = LOGS_DIR / f"pytorch-mask-isolations-{args.stamp}.log"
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
        wait_for_screen(args.wait_screen, log)

        env = os.environ.copy()
        env.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
        for run_id, cmd, _meta in runs:
            print(f"[isolate] START {run_id} {time.strftime('%F %T')}", file=log)
            print("[isolate] CMD " + " ".join(cmd), file=log)
            proc = subprocess.run(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
            trend = trend_summary(run_id, args.warmup)
            print(f"[isolate] TREND {run_id} {json.dumps(trend, sort_keys=True)}", file=log)
            if proc.returncode:
                print(f"[isolate] FAILED {run_id} rc={proc.returncode}", file=log)
                write_diagnosis(args.stamp, log)
                raise SystemExit(proc.returncode)
            print(f"[isolate] DONE {run_id} {time.strftime('%F %T')}", file=log)
        write_diagnosis(args.stamp, log)
        print(f"[isolate] EXIT {time.strftime('%F %T')}", file=log)
    print(log_path)


if __name__ == "__main__":
    main()
