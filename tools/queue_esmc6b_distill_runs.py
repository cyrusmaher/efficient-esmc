#!/usr/bin/env python
"""Queue ESMC-6B distillation smoke and pilot runs after cache generation.

This is a single-GPU queue. It pre-creates dashboard metadata with status=queued, waits for the
pilot cache manifest to finish, then runs smoke jobs followed by the 3h pilot jobs serially.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO / "runs"
LOGS_DIR = REPO / "logs"

PYTORCH = os.environ.get(
    "PROTEIN_LM_PYTORCH_PYTHON",
    "/home/cyrus/miniconda3/envs/protein-esm/bin/python",
)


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
SMOKE_MANIFEST = (
    "/home/cyrus/data/protein/distill/esmc6b/"
    "smoke-b4x128-bert15-20260619/manifest.jsonl"
)
PILOT_MANIFEST = (
    "/home/cyrus/data/protein/distill/esmc6b/"
    "pilot-b12x20000-bert15-20260619-211157/manifest.jsonl"
)
N_PARAMS = 152_078_144
N_PARAMS_BODY = 151_490_240


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stamp", default=time.strftime("%Y%m%d-%H%M%S"))
    p.add_argument("--runs-dir", default=str(RUNS_DIR))
    p.add_argument("--smoke-manifest", default=SMOKE_MANIFEST)
    p.add_argument("--pilot-manifest", default=PILOT_MANIFEST)
    p.add_argument("--expected-pilot-batches", type=int, default=20_000)
    p.add_argument("--wait-interval-s", type=float, default=30.0)
    p.add_argument("--pytorch-python", default=PYTORCH)
    p.add_argument("--jax-python", default=JAX)
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--distill-weight", type=float, default=1.0)
    p.add_argument("--hard-ce-weight", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-total-steps", type=int, default=80_000)
    p.add_argument("--smoke-steps", type=int, default=200)
    p.add_argument("--pilot-steps", type=int, default=100_000_000)
    p.add_argument("--pilot-time-limit-s", type=float, default=10_800.0)
    p.add_argument("--skip-smoke", action="store_true",
                   help="queue only the pilot runs; useful for follow-on overnight top-offs")
    p.add_argument("--wait-for-pid", type=int, default=0,
                   help="write queued metadata now, then wait for this PID to exit before launch")
    p.add_argument("--force", action="store_true",
                   help="replace existing non-running queued metadata for the same run ids")
    p.add_argument("--resume", action="store_true",
                   help="skip runs already marked done and retry failed/queued runs")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def _manifest_rows(path: Path):
    rows = []
    if not path.exists():
        return rows
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def manifest_summary(path: Path) -> dict:
    rows = _manifest_rows(path)
    if not rows:
        return {
            "path": str(path),
            "cache_batches": 0,
            "cache_tokens": 0,
            "cache_masked_tokens": 0,
            "cache_max_masked": 0,
            "first_batch_sha256": None,
            "last_batch_idx": None,
            "teacher_model": None,
            "teacher_precision": None,
        }
    return {
        "path": str(path),
        "cache_batches": len(rows),
        "cache_tokens": sum(int(row.get("real_tokens", 0)) for row in rows),
        "cache_masked_tokens": sum(int(row.get("masked_tokens", 0)) for row in rows),
        "cache_max_masked": max(int(row.get("masked_tokens", 0)) for row in rows),
        "first_batch_sha256": rows[0].get("batch_sha256"),
        "last_batch_idx": rows[-1].get("batch_idx"),
        "teacher_model": rows[0].get("teacher_model", "esmc_6b"),
        "teacher_precision": rows[0].get("teacher_precision", "bf16"),
    }


def wait_for_manifest(path: Path, expected_batches: int, interval_s: float, log) -> dict:
    while True:
        summary = manifest_summary(path)
        complete = (
            summary["cache_batches"] >= expected_batches
            and summary["last_batch_idx"] == expected_batches - 1
        )
        print(
            "[queue] cache_status "
            f"path={path} batches={summary['cache_batches']}/{expected_batches} "
            f"last_batch_idx={summary['last_batch_idx']} complete={complete}",
            file=log,
            flush=True,
        )
        if complete:
            return summary
        time.sleep(interval_s)


def wait_for_pid(pid: int, interval_s: float, log):
    if pid <= 0:
        return
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            print(f"[queue] wait_for_pid={pid} exited", file=log, flush=True)
            return
        except PermissionError:
            print(f"[queue] wait_for_pid={pid} still present (permission-limited check)",
                  file=log, flush=True)
        else:
            print(f"[queue] wait_for_pid={pid} still running", file=log, flush=True)
        time.sleep(interval_s)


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


def write_meta(runs_dir: Path, run_id: str, meta: dict, *, force: bool):
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    meta_path = run_dir / "meta.json"
    if meta_path.exists() and not force:
        try:
            existing = json.loads(meta_path.read_text())
        except json.JSONDecodeError:
            existing = {}
        if existing.get("status") not in (None, "queued"):
            raise SystemExit(f"{run_id} already exists with status={existing.get('status')}")
    meta_path.write_text(json.dumps(meta, indent=2))
    (run_dir / "metrics.jsonl").touch()


def read_status(runs_dir: Path, run_id: str) -> str | None:
    meta_path = runs_dir / run_id / "meta.json"
    try:
        meta = json.loads(meta_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    status = meta.get("status")
    return str(status) if status is not None else None


def update_meta(runs_dir: Path, run_id: str, **fields):
    meta_path = runs_dir / run_id / "meta.json"
    try:
        meta = json.loads(meta_path.read_text())
    except (OSError, json.JSONDecodeError):
        meta = {"run_id": run_id}
    config_updates = fields.pop("config", None)
    if config_updates:
        meta.setdefault("config", {}).update(config_updates)
    meta.update(fields)
    meta_path.write_text(json.dumps(meta, indent=2))


def base_meta(run_id: str, framework: str, manifest: Path, cache_summary: dict,
              args, *, batch_size: int, steps: int, time_limit_s: float,
              smoke: bool) -> dict:
    precision = "bf16"
    expected_sha = cache_summary.get("first_batch_sha256")
    teacher_model = cache_summary.get("teacher_model") or "esmc_6b"
    teacher_precision = cache_summary.get("teacher_precision") or "bf16"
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
            "objective": "distill_esmc6b",
            "teacher_model": teacher_model,
            "teacher_precision": teacher_precision,
            "distill_temperature": args.temperature,
            "distill_weight": args.distill_weight,
            "hard_ce_weight": args.hard_ce_weight,
            "distill_manifest": str(manifest),
            "cache_tokens": cache_summary.get("cache_tokens", 0),
            "cache_batches": cache_summary.get("cache_batches", 0),
            "cache_masked_tokens": cache_summary.get("cache_masked_tokens", 0),
            "cache_max_masked": cache_summary.get("cache_max_masked", 0),
            "batch_size": batch_size,
            "effective_batch": batch_size,
            "max_len": 512,
            "steps": steps,
            "time_limit_s": time_limit_s,
            "warmup": 20 if smoke else 2000,
            "lr_total_steps": args.lr_total_steps,
            "optimizer": "adamw",
            "lr": args.lr,
            "precision": precision,
            "loader": "distill-cache",
            "mask_rate": 0.15,
            "mask_strategy": "bert",
            "seed": 0,
            "queued_by": "tools/queue_esmc6b_distill_runs.py",
            "expected_first_batch_sha256": expected_sha,
            "queue_gate": "smoke-first" if smoke else "after-smoke",
        },
        "data": str(manifest),
        "status": "queued",
        "start_unix": int(time.time()),
    }


def run_configs(args, runs_dir: Path):
    smoke_manifest = Path(args.smoke_manifest).expanduser().absolute()
    pilot_manifest = Path(args.pilot_manifest).expanduser().absolute()
    smoke_summary = manifest_summary(smoke_manifest)
    pilot_summary = manifest_summary(pilot_manifest)
    if smoke_summary["cache_batches"] <= 0:
        raise SystemExit(f"smoke manifest is missing or empty: {smoke_manifest}")

    common_distill = [
        "--distill_temperature", str(args.temperature),
        "--distill_weight", str(args.distill_weight),
        "--hard_ce_weight", str(args.hard_ce_weight),
    ]
    pt_common = [
        args.pytorch_python,
        "src/train.py",
        "--arm", "esmc",
        "--size", "esmc-150m",
        "--precision", "bf16",
        "--optimizer", "adamw",
        "--lr", str(args.lr),
        "--max_len", "512",
        "--lr_total_steps", str(args.lr_total_steps),
        "--num_workers", "0",
        "--seed", "0",
        "--ckpt_every", "0",
        "--runs_dir", str(runs_dir),
        "--queued_by", "tools/queue_esmc6b_distill_runs.py",
    ] + common_distill
    jax_common = [
        args.jax_python,
        "tools/bench_jax_esmc.py",
        "--dtype", "bf16",
        "--seq_len", "512",
        "--d_model", "704",
        "--n_heads", "11",
        "--n_layers", "24",
        "--optimizer", "adamw",
        "--lr", str(args.lr),
        "--lr_total_steps", str(args.lr_total_steps),
        "--warmup_steps", "10",
        "--seed", "0",
        "--runs_dir", str(runs_dir),
    ] + common_distill

    runs = []

    if not args.skip_smoke:
        run_id = f"distill-esmc-lib-bf16-150m-smoke-{args.stamp}"
        cmd = pt_common + [
            "--distill_manifest", str(smoke_manifest),
            "--batch_size", "4",
            "--steps", str(args.smoke_steps),
            "--warmup", "20",
            "--log_every", "25",
            "--run_id", run_id,
        ]
        first_sha = smoke_summary.get("first_batch_sha256")
        if first_sha:
            cmd += ["--expected_first_batch_sha256", first_sha]
        runs.append((run_id, cmd, base_meta(
            run_id, "pytorch", smoke_manifest, smoke_summary, args,
            batch_size=4, steps=args.smoke_steps, time_limit_s=0.0, smoke=True)))

        run_id = f"distill-jax-bf16-150m-smoke-{args.stamp}"
        cmd = jax_common + [
            "--distill_manifest", str(smoke_manifest),
            "--batch_size", "4",
            "--steps", str(args.smoke_steps),
            "--lr_warmup_steps", "20",
            "--log_every", "25",
            "--run_id", run_id,
        ]
        if first_sha:
            cmd += ["--expected_first_batch_sha256", first_sha]
        runs.append((run_id, cmd, base_meta(
            run_id, "jax", smoke_manifest, smoke_summary, args,
            batch_size=4, steps=args.smoke_steps, time_limit_s=0.0, smoke=True)))

    run_id = f"distill-esmc-lib-bf16-150m-3h-{args.stamp}"
    cmd = pt_common + [
        "--distill_manifest", str(pilot_manifest),
        "--batch_size", "12",
        "--steps", str(args.pilot_steps),
        "--time_limit_s", str(args.pilot_time_limit_s),
        "--warmup", "2000",
        "--log_every", "50",
        "--run_id", run_id,
    ]
    pilot_sha = pilot_summary.get("first_batch_sha256")
    if pilot_sha:
        cmd += ["--expected_first_batch_sha256", pilot_sha]
    runs.append((run_id, cmd, base_meta(
        run_id, "pytorch", pilot_manifest, pilot_summary, args,
        batch_size=12, steps=args.pilot_steps,
        time_limit_s=args.pilot_time_limit_s, smoke=False)))

    run_id = f"distill-jax-bf16-150m-3h-{args.stamp}"
    cmd = jax_common + [
        "--distill_manifest", str(pilot_manifest),
        "--batch_size", "12",
        "--steps", str(args.pilot_steps),
        "--time_limit_s", str(args.pilot_time_limit_s),
        "--lr_warmup_steps", "2000",
        "--log_every", "50",
        "--run_id", run_id,
    ]
    if pilot_sha:
        cmd += ["--expected_first_batch_sha256", pilot_sha]
    runs.append((run_id, cmd, base_meta(
        run_id, "jax", pilot_manifest, pilot_summary, args,
        batch_size=12, steps=args.pilot_steps,
        time_limit_s=args.pilot_time_limit_s, smoke=False)))

    return runs


def refresh_pilot_run_metadata(runs_dir: Path, runs: list[tuple[str, list[str], dict]],
                               pilot_manifest: Path, pilot_summary: dict):
    first_sha = pilot_summary.get("first_batch_sha256")
    for idx, (run_id, cmd, meta) in enumerate(runs):
        if str(pilot_manifest) not in cmd:
            continue
        cfg = {
            "cache_tokens": pilot_summary["cache_tokens"],
            "cache_batches": pilot_summary["cache_batches"],
            "cache_masked_tokens": pilot_summary["cache_masked_tokens"],
            "cache_max_masked": pilot_summary["cache_max_masked"],
            "expected_first_batch_sha256": first_sha,
        }
        update_meta(runs_dir, run_id, config=cfg)
        meta.setdefault("config", {}).update(cfg)
        if first_sha and "--expected_first_batch_sha256" not in cmd:
            cmd.extend(["--expected_first_batch_sha256", first_sha])
        runs[idx] = (run_id, cmd, meta)


def main():
    args = parse_args()
    runs_dir = Path(args.runs_dir)
    if not runs_dir.is_absolute():
        runs_dir = REPO / runs_dir
    runs_dir.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / f"esmc6b-distill-queue-{args.stamp}.log"

    with log_path.open("a", buffering=1) as log:
        try:
            if not args.dry_run:
                sys.stdout = log
                sys.stderr = log
            if not Path(args.pytorch_python).exists():
                raise SystemExit(f"missing PyTorch Python interpreter: {args.pytorch_python}")
            if not Path(args.jax_python).exists() and not args.dry_run:
                raise SystemExit(f"missing JAX Python interpreter: {args.jax_python}")

            runs = run_configs(args, runs_dir)
            if args.dry_run:
                for run_id, cmd, meta in runs:
                    print(json.dumps({"run_id": run_id, "cmd": cmd, "meta": meta}, indent=2))
                print(log_path)
                return

            for run_id, _cmd, meta in runs:
                status = read_status(runs_dir, run_id)
                if args.resume and status == "done":
                    print(f"[queue] keeping completed meta for {run_id}", file=log, flush=True)
                    continue
                write_meta(runs_dir, run_id, meta, force=args.force or args.resume)
            print(f"[queue] wrote {len(runs)} queued run metas", file=log, flush=True)

            wait_for_pid(args.wait_for_pid, args.wait_interval_s, log)

            pilot_manifest = Path(args.pilot_manifest).expanduser().absolute()
            pilot_summary = wait_for_manifest(
                pilot_manifest,
                expected_batches=args.expected_pilot_batches,
                interval_s=args.wait_interval_s,
                log=log,
            )
            refresh_pilot_run_metadata(runs_dir, runs, pilot_manifest, pilot_summary)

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

            for run_id, cmd, _meta in runs:
                if args.resume and read_status(runs_dir, run_id) == "done":
                    print(f"[queue] SKIP done {run_id}", file=log, flush=True)
                    continue
                print(f"[queue] START {run_id} {time.strftime('%F %T')}", file=log, flush=True)
                print("[queue] CMD " + " ".join(cmd), file=log, flush=True)
                rc = subprocess.run(
                    cmd,
                    cwd=REPO,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                ).returncode
                if rc:
                    update_meta(
                        runs_dir,
                        run_id,
                        status="failed",
                        returncode=rc,
                        failed_unix=int(time.time()),
                    )
                    print(f"[queue] FAILED {run_id} rc={rc}", file=log, flush=True)
                    break
                print(f"[queue] DONE {run_id} {time.strftime('%F %T')}", file=log, flush=True)
            print(f"[queue] EXIT {time.strftime('%F %T')}", file=log, flush=True)
        except BaseException:
            traceback.print_exc(file=log)
            raise

    print(log_path)


if __name__ == "__main__":
    main()
