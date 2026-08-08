#!/usr/bin/env python
"""Queue four long ESMC training/probe runs.

This is intentionally a single-GPU queue, not parallel launch. It pre-creates dashboard run
metadata with status=queued, then runs one benchmark process at a time. Each benchmark process
overwrites its own run metadata with status=running/done when it starts and finishes. The queue
also performs a one-time early trend check and stops a run if the dashboard metrics do not show a
downward post-warmup trend.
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
    return "/tmp/jax-bench-env/bin/python"


JAX = _default_jax_python()
N_PARAMS = 152_078_144
N_PARAMS_BODY = 151_490_240
BASE_RUN_ID = "debug-150m-adamw-bert-uniref90-clustered-20260618"
BASE_FIRST_BATCH_SHA256 = "e0c633942ef0da3d"
UNIREF90_CLUSTERED = "/home/cyrus/data/protein/packed/uniref90_clustered"
BASELINE_CONFIG = {
    "framework": "pytorch",
    "size": "esmc-150m",
    "architecture": "esmc",
    "optimizer": "adamw",
    "precision": "bf16",
    "batch_size": 12,
    "effective_batch": 12,
    "max_len": 512,
    "mask_rate": 0.15,
    "mask_strategy": "bert",
    "warmup": 2000,
    "lr_total_steps": 80_000,
    "lr": 3e-4,
    "seed": 0,
    "loader": "clustered",
    "members_per_cluster": 8,
    "min_members": None,
    "data": UNIREF90_CLUSTERED,
    "first_batch_sha256": BASE_FIRST_BATCH_SHA256,
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stamp", default=str(int(time.time())))
    p.add_argument("--runs-dir", default=str(RUNS_DIR))
    p.add_argument("--pytorch-python", default=PYTORCH)
    p.add_argument("--jax-python", default=JAX)
    p.add_argument("--time-limit-s", type=float, default=10_800.0)
    p.add_argument("--steps", type=int, default=100_000_000)
    p.add_argument("--lr-total-steps", type=int, default=80_000,
                   help="cosine LR schedule horizon for time-limited runs; --steps remains "
                        "a high safety ceiling.")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--trend-check-s", type=float, default=1800.0,
                   help="after this many seconds, require a negative post-warmup log-step loss "
                        "trend; 0 disables the gate.")
    p.add_argument("--trend-check-min-logs", type=int, default=8)
    p.add_argument("--optimizer", choices=["adamw", "muon"], default="adamw",
                   help="optimizer used for all four runs. Default matches the converging "
                        f"baseline {BASE_RUN_ID}.")
    p.add_argument("--batch-size", type=int, default=12,
                   help="per-step batch size. Default matches the AdamW/BERT baseline.")
    p.add_argument("--members-per-cluster", type=int, default=8,
                   help="UniRef90 clustered loader members per sampled UniRef50 cluster.")
    p.add_argument("--min-members", type=int, default=None,
                   help="clustered-loader eligibility threshold. Default matches train.py: M.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=3e-4,
                   help="peak LR for AdamW runs. Default matches the AdamW/BERT baseline.")
    p.add_argument("--sixteen-precision", choices=["bf16", "fp16"], default="bf16",
                   help="16-bit compute precision for the non-FP8 PyTorch/JAX legs. The "
                        "successful baseline used bf16.")
    p.add_argument("--muon-lr", type=float, default=None,
                   help="manual Muon LR override for all four runs; disables LR-finder selection")
    p.add_argument("--adamw-lr", type=float, default=3e-4,
                   help="AdamW subgroup LR for Muon runs. Ignored for single-AdamW runs.")
    p.add_argument("--lr-warmup-steps", type=int, default=2000)
    p.add_argument("--mask-rate", type=float, default=0.15,
                   help="fraction of residue positions selected as MLM targets")
    p.add_argument("--mask-strategy", choices=["mask", "bert"], default="bert",
                   help="MLM corruption objective. Default matches the AdamW/BERT baseline.")
    p.add_argument("--skip-lr-find", action="store_true",
                   help="skip LR finder and use --muon-lr, or 0.005 if no override is provided")
    p.add_argument("--lr-find-lrs", default="0.005,0.01,0.02,0.04")
    p.add_argument("--lr-find-steps", type=int, default=250)
    p.add_argument("--lr-find-warmup", type=int, default=100)
    p.add_argument("--lr-find-log-every", type=int, default=25)
    p.add_argument("--lr-find-time-limit-s", type=float, default=300.0)
    p.add_argument("--lr-find-runs-dir", default="runs_lrfinder")
    p.add_argument("--lr-find-summary", default=None,
                   help="reuse an existing LR-finder summary JSON instead of launching LR finder")
    p.add_argument("--dry-run", action="store_true",
                   help="resolve LRs and print commands without creating dashboard runs or launching")
    return p.parse_args()


def write_meta(run_id: str, meta: dict):
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    (run_dir / "metrics.jsonl").touch()


def update_status(run_id: str, status: str, **extra):
    meta_path = RUNS_DIR / run_id / "meta.json"
    try:
        meta = json.loads(meta_path.read_text())
    except OSError:
        meta = {"run_id": run_id}
    meta["status"] = status
    meta.update(extra)
    meta_path.write_text(json.dumps(meta, indent=2))


def read_metric_rows(run_id: str):
    rows = []
    metrics_path = RUNS_DIR / run_id / "metrics.jsonl"
    try:
        for line in metrics_path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            loss = rec.get("loss")
            step = rec.get("step")
            if (
                isinstance(loss, (int, float))
                and isinstance(step, (int, float))
                and math.isfinite(float(loss))
                and math.isfinite(float(step))
                and step > 0
            ):
                rows.append(rec)
    except (OSError, json.JSONDecodeError):
        pass
    return rows


def _same_float(a, b, *, tol=1e-12):
    return abs(float(a) - float(b)) <= tol


def base_deltas(args):
    """Return deliberate divergences from the known-good 150M AdamW/BERT baseline."""
    actual_min_members = args.min_members
    if actual_min_members == BASELINE_CONFIG["members_per_cluster"]:
        actual_min_members = None
    checks = [
        ("optimizer", args.optimizer, BASELINE_CONFIG["optimizer"]),
        ("batch_size", args.batch_size, BASELINE_CONFIG["batch_size"]),
        ("members_per_cluster", args.members_per_cluster, BASELINE_CONFIG["members_per_cluster"]),
        ("min_members", actual_min_members, BASELINE_CONFIG["min_members"]),
        ("seed", args.seed, BASELINE_CONFIG["seed"]),
        ("lr", args.lr, BASELINE_CONFIG["lr"]),
        ("mask_rate", args.mask_rate, BASELINE_CONFIG["mask_rate"]),
        ("mask_strategy", args.mask_strategy, BASELINE_CONFIG["mask_strategy"]),
        ("warmup", args.lr_warmup_steps, BASELINE_CONFIG["warmup"]),
        ("lr_total_steps", args.lr_total_steps, BASELINE_CONFIG["lr_total_steps"]),
    ]
    deltas = []
    for name, actual, expected in checks:
        if isinstance(expected, float):
            same = _same_float(actual, expected)
        else:
            same = actual == expected
        if not same:
            deltas.append(f"{name}={actual}!={expected}")
    return deltas


def trend_summary(run_id: str, warmup: int, min_logs: int):
    rows = [r for r in read_metric_rows(run_id) if float(r["step"]) > max(warmup, 0)]
    if len(rows) < min_logs:
        return {"ok": None, "reason": "too_few_logs", "n": len(rows)}

    xs = [math.log10(float(r["step"])) for r in rows]
    ys = [float(r["loss"]) for r in rows]
    xm = sum(xs) / len(xs)
    ym = sum(ys) / len(ys)
    den = sum((x - xm) ** 2 for x in xs)
    slope = sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / den if den else 0.0
    window = max(1, min(5, len(ys) // 3))
    head = sum(ys[:window]) / window
    tail = sum(ys[-window:]) / window
    ok = slope < 0.0 and tail < head
    return {
        "ok": ok,
        "n": len(rows),
        "first_step": rows[0].get("step"),
        "last_step": rows[-1].get("step"),
        "slope_log10_step": slope,
        "head_loss": head,
        "tail_loss": tail,
        "delta_tail_head": tail - head,
        "last_loss": ys[-1],
    }


def duration_tag(seconds: float) -> str:
    if seconds >= 3600 and abs(seconds / 3600 - round(seconds / 3600)) < 1e-9:
        return f"{int(round(seconds / 3600))}h"
    if seconds >= 60 and abs(seconds / 60 - round(seconds / 60)) < 1e-9:
        return f"{int(round(seconds / 60))}m"
    return f"{int(seconds)}s"


def jax_library_path(jax_python: str) -> str:
    env_dir = Path(jax_python).expanduser().absolute().parents[1]
    lib_dirs = sorted(env_dir.glob("lib/python*/site-packages/nvidia/*/lib"))
    return ":".join(str(path) for path in lib_dirs if path.is_dir())


def ensure_jax_cuda_symlinks(jax_python: str):
    env_dir = Path(jax_python).expanduser().absolute().parents[1]
    nvidia = next(iter(env_dir.glob("lib/python*/site-packages/nvidia")), None)
    if nvidia is None:
        return
    links = [
        ("cuda_runtime/lib", "libcudart.so", "libcudart.so.12"),
        ("curand/lib", "libcurand.so", "libcurand.so.10"),
        ("cublas/lib", "libcublas.so", "libcublas.so.12"),
        ("cublas/lib", "libcublasLt.so", "libcublasLt.so.12"),
        ("cudnn/lib", "libcudnn.so", "libcudnn.so.9"),
        ("nccl/lib", "libnccl.so", "libnccl.so.2"),
    ]
    for rel_dir, link_name, target_name in links:
        lib_dir = nvidia / rel_dir
        link = lib_dir / link_name
        target = lib_dir / target_name
        if target.exists() and not link.exists():
            try:
                link.symlink_to(target_name)
            except OSError:
                pass
    cudnn_lib = nvidia / "cudnn" / "lib"
    for target in cudnn_lib.glob("libcudnn*.so.9"):
        for suffix in (".23", ".23.2"):
            link = target.with_name(target.name + suffix)
            if not link.exists():
                try:
                    link.symlink_to(target.name)
                except OSError:
                    pass


KINDS = ("pt-fp16", "pt-fp8te", "jax-fp16", "jax-fp8te")


def _finite_number(value):
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def select_lrs(summary_path: Path):
    try:
        rows = json.loads(summary_path.read_text())
    except OSError as exc:
        raise SystemExit(f"LR finder did not write summary: {summary_path}") from exc
    if not isinstance(rows, list):
        raise SystemExit(f"LR finder summary is not a list: {summary_path}")

    selected = {}
    selected_rows = {}
    for kind in KINDS:
        candidates = [
            row for row in rows
            if row.get("kind") == kind
            and row.get("ok") is True
            and _finite_number(row.get("tail_mean"))
            and _finite_number(row.get("muon_lr"))
        ]
        if not candidates:
            raise SystemExit(f"LR finder found no clean decreasing-loss candidate for {kind}")
        best = min(candidates, key=lambda row: (
            float(row["tail_mean"]),
            float(row.get("last_loss", row["tail_mean"])),
            float(row["muon_lr"]),
        ))
        selected[kind] = float(best["muon_lr"])
        selected_rows[kind] = best
    return selected, selected_rows


def run_lr_finder(args, log):
    if args.optimizer == "adamw":
        lr_by_kind = {kind: args.lr for kind in KINDS}
        return lr_by_kind, {
            "mode": "adamw-fixed",
            "selected": {},
            "summary_path": None,
            "base_run_id": BASE_RUN_ID,
        }

    if args.muon_lr is not None:
        lr_by_kind = {kind: args.muon_lr for kind in KINDS}
        return lr_by_kind, {"mode": "manual", "selected": {}, "summary_path": None}

    if args.lr_find_summary:
        summary_path = Path(args.lr_find_summary)
        if not summary_path.is_absolute():
            summary_path = REPO / summary_path
        lr_by_kind, selected_rows = select_lrs(summary_path)
        return lr_by_kind, {
            "mode": "preflight-summary",
            "summary_path": str(summary_path),
            "selected": selected_rows,
        }

    if args.skip_lr_find:
        lr = 0.005
        lr_by_kind = {kind: lr for kind in KINDS}
        return lr_by_kind, {"mode": "skipped", "fallback_muon_lr": lr, "selected": {}, "summary_path": None}

    mask_lr_tag = f"m{int(round(args.mask_rate * 100))}{args.mask_strategy}"
    lr_stamp = f"preflight-{mask_lr_tag}-{args.stamp}"
    cmd = [
        sys.executable,
        "tools/lr_find_esmc.py",
        "--stamp", lr_stamp,
        "--lrs", args.lr_find_lrs,
        "--steps", str(args.lr_find_steps),
        "--warmup", str(args.lr_find_warmup),
        "--log-every", str(args.lr_find_log_every),
        "--time-limit-s", str(args.lr_find_time_limit_s),
        "--runs-dir", args.lr_find_runs_dir,
        "--mask-rate", str(args.mask_rate),
        "--mask-strategy", args.mask_strategy,
        "--pytorch-python", args.pytorch_python,
        "--jax-python", args.jax_python,
    ]
    env = os.environ.copy()
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    env.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    ensure_jax_cuda_symlinks(args.jax_python)
    jax_libs = jax_library_path(args.jax_python)
    if jax_libs:
        env["LD_LIBRARY_PATH"] = (
            f"{jax_libs}:{env['LD_LIBRARY_PATH']}"
            if env.get("LD_LIBRARY_PATH") else jax_libs
        )
    env["PROTEIN_LM_PYTORCH_PYTHON"] = args.pytorch_python
    env["PROTEIN_LM_JAX_PYTHON"] = args.jax_python
    print("[queue] LR_FIND_CMD " + " ".join(cmd), file=log)
    proc = subprocess.run(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise SystemExit(f"LR finder failed with rc={proc.returncode}")

    summary_path = REPO / "logs" / "lr_finder" / f"esmc-lr-find-{lr_stamp}.json"
    lr_by_kind, selected_rows = select_lrs(summary_path)
    return lr_by_kind, {
        "mode": "preflight",
        "stamp": lr_stamp,
        "summary_path": str(summary_path),
        "selected": selected_rows,
    }


def run_configs(args, lr_by_kind, lr_finder):
    stamp = args.stamp
    dur = duration_tag(args.time_limit_s)
    opt_tag = args.optimizer
    bs_tag = f"bs{args.batch_size}"
    deltas = base_deltas(args)
    expected_first_batch_sha = BASE_FIRST_BATCH_SHA256 if not deltas else ""
    baseline_args = [
        "--base_run_id", BASE_RUN_ID,
        "--base_config", "adamw-150m-bert-uniref90-clustered",
        "--base_deltas_json", json.dumps(deltas),
    ]
    if expected_first_batch_sha:
        baseline_args += ["--expected_first_batch_sha256", expected_first_batch_sha]
    common_pt = [
        args.pytorch_python,
        "src/train.py",
        "--arm", "esmc",
        "--size", "esmc-150m",
        "--loader", "clustered",
        "--data", UNIREF90_CLUSTERED,
        "--batch_size", str(args.batch_size),
        "--members_per_cluster", str(args.members_per_cluster),
        "--max_len", "512",
        "--optimizer", args.optimizer,
        "--mask_rate", str(args.mask_rate),
        "--mask_strategy", args.mask_strategy,
        "--steps", str(args.steps),
        "--warmup", str(args.lr_warmup_steps),
        "--lr_total_steps", str(args.lr_total_steps),
        "--time_limit_s", str(args.time_limit_s),
        "--log_every", str(args.log_every),
        "--num_workers", "6",
        "--seed", str(args.seed),
        "--ckpt_every", "0",
        "--runs_dir", str(RUNS_DIR),
    ] + baseline_args
    if args.min_members is not None:
        common_pt += ["--min_members", str(args.min_members)]
    if args.optimizer == "adamw":
        common_pt += ["--lr", str(args.lr)]
    else:
        common_pt += ["--adamw_lr", str(args.adamw_lr)]
    common_jax = [
        args.jax_python,
        "tools/bench_jax_esmc.py",
        "--loader", "clustered",
        "--data", UNIREF90_CLUSTERED,
        "--prefetch_batches", "0",
        "--batch_size", str(args.batch_size),
        "--members_per_cluster", str(args.members_per_cluster),
        "--min_members", str(args.min_members or args.members_per_cluster),
        "--seq_len", "512",
        "--d_model", "704",
        "--n_heads", "11",
        "--n_layers", "24",
        "--optimizer", args.optimizer,
        "--mask_rate", str(args.mask_rate),
        "--mask_strategy", args.mask_strategy,
        "--lr_warmup_steps", str(args.lr_warmup_steps),
        "--lr_total_steps", str(args.lr_total_steps),
        "--steps", str(args.steps),
        "--warmup_steps", "10",
        "--time_limit_s", str(args.time_limit_s),
        "--log_every", str(args.log_every),
        "--seed", str(args.seed),
        "--runs_dir", str(RUNS_DIR),
    ] + baseline_args
    if args.optimizer == "adamw":
        common_jax += ["--lr", str(args.lr)]
    else:
        common_jax += ["--adamw_lr", str(args.adamw_lr)]

    def meta(run_id, kind, framework, precision, loader, data, **extra_config):
        lr = lr_by_kind[kind]
        selected_lr = lr_finder.get("selected", {}).get(kind, {})
        return {
            "run_id": run_id,
            "arm": "esmc",
            "model": "ESMC-JAX" if framework == "jax" else "ESMC",
            "n_params": N_PARAMS,
            "n_params_body": N_PARAMS_BODY,
            "config": {
                "framework": framework,
                "size": "esmc-150m",
                "architecture": "esmc",
                "batch_size": args.batch_size,
                "effective_batch": args.batch_size,
                "max_len": 512,
                "steps": args.steps,
                "time_limit_s": args.time_limit_s,
                "warmup": args.lr_warmup_steps,
                "lr_total_steps": args.lr_total_steps,
                "trend_check_s": args.trend_check_s,
                "trend_check_min_logs": args.trend_check_min_logs,
                "optimizer": args.optimizer,
                "lr": lr if args.optimizer == "adamw" else None,
                "muon_lr": lr if args.optimizer == "muon" else None,
                "adamw_lr": lr if args.optimizer == "adamw" else args.adamw_lr,
                "precision": precision,
                "loader": loader,
                "prefetch_batches": 0,
                "seed": args.seed,
                "queued_by": "tools/queue_overnight_fp8_runs.py",
                "base_run_id": BASE_RUN_ID,
                "base_config": "adamw-150m-bert-uniref90-clustered",
                "base_deltas": deltas,
                "expected_first_batch_sha256": expected_first_batch_sha or None,
                "lr_finder_mode": lr_finder.get("mode"),
                "lr_finder_summary": lr_finder.get("summary_path"),
                "lr_finder_tail_mean": selected_lr.get("tail_mean"),
                "lr_finder_best_loss": selected_lr.get("best_loss"),
                **extra_config,
            },
            "data": data,
            "status": "queued",
            "start_unix": int(time.time()),
        }

    mask_tag = f"-m{int(round(args.mask_rate * 100))}"
    if args.mask_strategy == "bert":
        mask_tag += "bert"
    runs = []
    run_id = f"esmc-{opt_tag}-{bs_tag}-uniref90{mask_tag}-{args.sixteen_precision}-{dur}-{stamp}"
    pt_16_cmd = common_pt + [
        "--precision", args.sixteen_precision,
        "--run_id", run_id,
    ]
    if args.optimizer == "muon":
        pt_16_cmd += ["--muon_lr", str(lr_by_kind["pt-fp16"])]
    runs.append((run_id, pt_16_cmd,
                 meta(run_id, "pt-fp16", "pytorch", args.sixteen_precision, "clustered",
                      UNIREF90_CLUSTERED,
                      mask_rate=args.mask_rate, mask_strategy=args.mask_strategy, num_workers=6,
                      members_per_cluster=args.members_per_cluster, min_members=args.min_members)))
    run_id = f"esmc-{opt_tag}-{bs_tag}-uniref90{mask_tag}-fp8te-{dur}-{stamp}"
    pt_fp8_cmd = common_pt + [
        "--precision", "fp8-te",
        "--run_id", run_id,
    ]
    if args.optimizer == "muon":
        pt_fp8_cmd += ["--muon_lr", str(lr_by_kind["pt-fp8te"])]
    runs.append((run_id, pt_fp8_cmd,
                 meta(run_id, "pt-fp8te", "pytorch", "fp8-te", "clustered",
                      UNIREF90_CLUSTERED,
                      mask_rate=args.mask_rate, mask_strategy=args.mask_strategy, num_workers=6,
                      members_per_cluster=args.members_per_cluster, min_members=args.min_members)))
    run_id = f"esmc-jax-{opt_tag}-{bs_tag}-uniref90{mask_tag}-{args.sixteen_precision}-{dur}-{stamp}"
    jax_16_cmd = common_jax + [
        "--dtype", args.sixteen_precision,
        "--run_id", run_id,
    ]
    if args.optimizer == "muon":
        jax_16_cmd += ["--muon_lr", str(lr_by_kind["jax-fp16"])]
    runs.append((run_id, jax_16_cmd,
                 meta(run_id, "jax-fp16", "jax", args.sixteen_precision, "clustered",
                      UNIREF90_CLUSTERED,
                      mask_rate=args.mask_rate, mask_strategy=args.mask_strategy, num_workers=0,
                      members_per_cluster=args.members_per_cluster,
                      min_members=args.min_members or args.members_per_cluster)))
    run_id = f"esmc-jax-{opt_tag}-{bs_tag}-uniref90{mask_tag}-fp8te-{dur}-{stamp}"
    jax_fp8_cmd = common_jax + [
        "--dtype", "fp8",
        "--fp8_compute_dtype", "bf16",
        "--fp8_matmul", "te",
        "--fp8_te_scaling", "current",
        "--run_id", run_id,
    ]
    if args.optimizer == "muon":
        jax_fp8_cmd += ["--muon_lr", str(lr_by_kind["jax-fp8te"])]
    runs.append((run_id, jax_fp8_cmd,
                 meta(run_id, "jax-fp8te", "jax", "fp8", "clustered",
                      UNIREF90_CLUSTERED,
                      mask_rate=args.mask_rate, mask_strategy=args.mask_strategy, num_workers=0,
                      members_per_cluster=args.members_per_cluster,
                      min_members=args.min_members or args.members_per_cluster,
                      compute_dtype="bfloat16",
                      fp8_compute_dtype="bf16",
                      fp8_matmul="te",
                      fp8_te_scaling="Float8CurrentScaling",
                      fp8_scope="transformer_body_linears_only",
                      fp8_skip_roots=["sequence_head"])))
    return runs


def main():
    global RUNS_DIR
    args = parse_args()
    runs_dir = Path(args.runs_dir)
    if not runs_dir.is_absolute():
        runs_dir = REPO / runs_dir
    RUNS_DIR = runs_dir
    RUNS_DIR.mkdir(exist_ok=True)
    LOGS_DIR.mkdir(exist_ok=True)
    log_path = LOGS_DIR / f"overnight-fp8-runs-{args.stamp}.log"
    with log_path.open("a", buffering=1) as log:
        if not Path(args.pytorch_python).exists():
            raise SystemExit(f"missing PyTorch Python interpreter: {args.pytorch_python}")
        if not Path(args.jax_python).exists() and not args.dry_run:
            raise SystemExit(f"missing JAX Python interpreter: {args.jax_python}")
        lr_by_kind, lr_finder = run_lr_finder(args, log)
        print(f"[queue] selected_lrs={lr_by_kind}", file=log)
        runs = run_configs(args, lr_by_kind, lr_finder)
        if args.dry_run:
            for run_id, cmd, meta in runs:
                print(json.dumps({"run_id": run_id, "cmd": cmd, "meta": meta}, indent=2))
            print(log_path)
            return

        for run_id, _cmd, meta in runs:
            write_meta(run_id, meta)

        env = os.environ.copy()
        env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        env.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
        ensure_jax_cuda_symlinks(args.jax_python)
        jax_libs = jax_library_path(args.jax_python)
        if jax_libs:
            env["LD_LIBRARY_PATH"] = (
                f"{jax_libs}:{env['LD_LIBRARY_PATH']}"
                if env.get("LD_LIBRARY_PATH") else jax_libs
            )
        print(
            f"[queue] stamp={args.stamp} time_limit_s={args.time_limit_s} "
            f"selected_lrs={lr_by_kind}",
            file=log,
        )
        for run_id, cmd, _meta in runs:
            print(f"[queue] START {run_id} {time.strftime('%F %T')}", file=log)
            print("[queue] CMD " + " ".join(cmd), file=log)
            started = time.time()
            checked_trend = False
            proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
            while True:
                rc = proc.poll()
                if rc is not None:
                    break
                if (
                    args.trend_check_s
                    and not checked_trend
                    and time.time() - started >= args.trend_check_s
                ):
                    trend = trend_summary(
                        run_id,
                        warmup=args.lr_warmup_steps,
                        min_logs=args.trend_check_min_logs,
                    )
                    print(f"[queue] TREND {run_id} {json.dumps(trend, sort_keys=True)}", file=log)
                    if trend.get("ok") is False:
                        update_status(run_id, "failed", trend_check=trend,
                                      failed_unix=int(time.time()),
                                      failed_reason="non_decreasing_loss")
                        proc.terminate()
                        try:
                            proc.wait(timeout=60)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                        print(f"[queue] FAILED {run_id} trend_check", file=log)
                        print(f"[queue] EXIT {time.strftime('%F %T')}", file=log)
                        print(log_path)
                        return
                    if trend.get("ok") is True:
                        update_status(run_id, "running", trend_check=trend,
                                      trend_checked_unix=int(time.time()))
                        checked_trend = True
                time.sleep(30)
            proc.returncode = rc
            if proc.returncode:
                update_status(run_id, "failed", returncode=proc.returncode,
                              failed_unix=int(time.time()))
                print(f"[queue] FAILED {run_id} rc={proc.returncode}", file=log)
                break
            print(f"[queue] DONE {run_id} {time.strftime('%F %T')}", file=log)
        print(f"[queue] EXIT {time.strftime('%F %T')}", file=log)
    print(log_path)


if __name__ == "__main__":
    main()
