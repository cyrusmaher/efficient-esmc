#!/usr/bin/env python
"""Short LR finder for ESMC-150M FP16/FP8-TE PyTorch and JAX probes.

This intentionally writes to runs_lrfinder/ instead of runs/. The pass/fail signal is whether a
candidate LR gives finite loss and a clear short-run decrease on the same UniRef90 clustered
loader used by the target 3-hour runs.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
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
DATA = "/home/cyrus/data/protein/packed/uniref90_clustered"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stamp", default=str(int(time.time())))
    p.add_argument("--lrs", default="0.005,0.01,0.02,0.04")
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--lr-total-steps", type=int, default=100000,
                   help="cosine LR schedule horizon. Keep this at the target run horizon for "
                        "short smoke/LR-finder probes; do not default to --steps.")
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--mask-rate", type=float, default=0.30,
                   help="fraction of residue positions selected as MLM targets")
    p.add_argument("--mask-strategy", choices=["mask", "bert"], default="mask",
                   help="MLM corruption objective. Default is straight 30% pure-[MASK].")
    p.add_argument("--runs-dir", default="runs_lrfinder")
    p.add_argument("--pytorch-python", default=PYTORCH)
    p.add_argument("--jax-python", default=JAX)
    p.add_argument("--only", default="pt-fp16,pt-fp8te,jax-fp16,jax-fp8te",
                   help="comma-separated subset of pt-fp16, pt-fp8te, jax-fp16, jax-fp8te")
    p.add_argument("--time-limit-s", type=float, default=300.0)
    p.add_argument("--summarize-existing", action="store_true",
                   help="summarize existing run directories for this stamp without launching jobs")
    return p.parse_args()


def lr_tag(lr: float) -> str:
    return f"{lr:g}".replace(".", "p").replace("-", "m")


def read_rows(run_dir: Path):
    rows = []
    try:
        for line in (run_dir / "metrics.jsonl").read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                loss = rec.get("loss")
                if isinstance(loss, (int, float)) and math.isfinite(loss):
                    rows.append(rec)
    except OSError:
        pass
    return rows


def summarize(run_id: str, runs_dir: Path, returncode: int):
    run_dir = runs_dir / run_id
    metrics_path = run_dir / "metrics.jsonl"
    meta_path = run_dir / "meta.json"
    rows = read_rows(run_dir)
    if not rows:
        return {
            "run_id": run_id,
            "metrics_path": str(metrics_path),
            "meta_path": str(meta_path),
            "returncode": returncode,
            "ok": False,
            "reason": "no finite metrics",
            "rows": 0,
            "n_logs": 0,
        }

    losses = [float(r["loss"]) for r in rows]
    tail = losses[-min(3, len(losses)):]
    head = losses[1:min(4, len(losses))] or losses[:min(3, len(losses))]
    tail_mean = sum(tail) / len(tail)
    head_mean = sum(head) / len(head)
    improvement = head_mean - tail_mean
    clear_decrease = improvement >= 0.05
    non_increasing = improvement > 0.0
    if returncode != 0:
        reason = "nonzero returncode"
    elif not math.isfinite(losses[-1]):
        reason = "non-finite final loss"
    elif clear_decrease:
        reason = "clear short-run decrease"
    elif non_increasing:
        reason = "weak/flat decrease"
    else:
        reason = "tail loss not below head"
    tokens = rows[-1].get("tokens")
    wall_s = rows[-1].get("wall_s")
    tokens_per_s = (
        float(tokens) / float(wall_s)
        if isinstance(tokens, (int, float)) and isinstance(wall_s, (int, float)) and wall_s > 0
        else None
    )
    steady_tokens_per_s = None
    first_tokens = rows[0].get("tokens")
    first_wall_s = rows[0].get("wall_s")
    if (
        isinstance(tokens, (int, float))
        and isinstance(wall_s, (int, float))
        and isinstance(first_tokens, (int, float))
        and isinstance(first_wall_s, (int, float))
        and wall_s > first_wall_s
    ):
        steady_tokens_per_s = (float(tokens) - float(first_tokens)) / (
            float(wall_s) - float(first_wall_s)
        )

    return {
        "run_id": run_id,
        "metrics_path": str(metrics_path),
        "meta_path": str(meta_path),
        "returncode": returncode,
        "ok": returncode == 0 and math.isfinite(losses[-1]) and clear_decrease,
        "weak_ok": returncode == 0 and math.isfinite(losses[-1]) and non_increasing,
        "reason": reason,
        "first_loss": losses[0],
        "head_mean": head_mean,
        "tail_mean": tail_mean,
        "improvement": improvement,
        "last_loss": losses[-1],
        "best_loss": min(losses),
        "rows": len(rows),
        "n_logs": len(rows),
        "first_step": rows[0].get("step"),
        "last_step": rows[-1].get("step"),
        "tokens": tokens,
        "wall_s": wall_s,
        "tokens_per_s": tokens_per_s,
        "steady_tokens_per_s": steady_tokens_per_s,
    }


def command_for(kind: str, lr: float, run_id: str, args):
    runs_dir = str((REPO / args.runs_dir).resolve())
    if kind.startswith("pt-"):
        precision = "fp16" if kind == "pt-fp16" else "fp8-te"
        return [
            args.pytorch_python, "src/train.py",
            "--arm", "esmc",
            "--size", "esmc-150m",
            "--loader", "clustered",
            "--data", DATA,
            "--batch_size", "32",
            "--max_len", "512",
            "--optimizer", "muon",
            "--mask_rate", str(args.mask_rate),
            "--mask_strategy", args.mask_strategy,
            "--muon_lr", str(lr),
            "--steps", str(args.steps),
            "--warmup", str(args.warmup),
            "--lr_total_steps", str(args.lr_total_steps),
            "--time_limit_s", str(args.time_limit_s),
            "--log_every", str(args.log_every),
            "--num_workers", "6",
            "--ckpt_every", "0",
            "--precision", precision,
            "--run_id", run_id,
            "--runs_dir", runs_dir,
        ]

    dtype = "fp16" if kind == "jax-fp16" else "fp8"
    cmd = [
        args.jax_python, "tools/bench_jax_esmc.py",
        "--loader", "clustered",
        "--data", DATA,
        "--prefetch_batches", "0",
        "--batch_size", "32",
        "--seq_len", "512",
        "--d_model", "704",
        "--n_heads", "11",
        "--n_layers", "24",
        "--optimizer", "muon",
        "--mask_rate", str(args.mask_rate),
        "--mask_strategy", args.mask_strategy,
        "--muon_lr", str(lr),
        "--lr_warmup_steps", str(args.warmup),
        "--lr_total_steps", str(args.lr_total_steps),
        "--steps", str(args.steps),
        "--warmup_steps", "10",
        "--time_limit_s", str(args.time_limit_s),
        "--log_every", str(args.log_every),
        "--dtype", dtype,
        "--run_id", run_id,
        "--runs_dir", runs_dir,
    ]
    if kind == "jax-fp8te":
        cmd += ["--fp8_matmul", "te", "--fp8_te_scaling", "current"]
    return cmd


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


def main():
    args = parse_args()
    lrs = [float(x.strip()) for x in args.lrs.split(",") if x.strip()]
    kinds = [x.strip() for x in args.only.split(",") if x.strip()]
    valid = {"pt-fp16", "pt-fp8te", "jax-fp16", "jax-fp8te"}
    unknown = sorted(set(kinds) - valid)
    if unknown:
        raise SystemExit(f"unknown --only entries: {unknown}")

    runs_dir = REPO / args.runs_dir
    runs_dir.mkdir(parents=True, exist_ok=True)
    out_dir = REPO / "logs" / "lr_finder"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / f"esmc-lr-find-{args.stamp}.json"
    log_path = out_dir / f"esmc-lr-find-{args.stamp}.log"

    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    ensure_jax_cuda_symlinks(args.jax_python)
    jax_libs = jax_library_path(args.jax_python)
    if jax_libs:
        env["LD_LIBRARY_PATH"] = (
            f"{jax_libs}:{env['LD_LIBRARY_PATH']}"
            if env.get("LD_LIBRARY_PATH") else jax_libs
        )

    results = []
    mask_tag = f"m{int(round(args.mask_rate * 100))}{args.mask_strategy}"
    sched_tag = f"t{args.lr_total_steps}"
    with log_path.open("a", buffering=1) as log:
        print(f"[lrfind] stamp={args.stamp} kinds={kinds} lrs={lrs}", flush=True)
        print(f"[lrfind] stamp={args.stamp} kinds={kinds} lrs={lrs}", file=log)
        for kind in kinds:
            for lr in lrs:
                run_id = f"lrf-{kind}-{mask_tag}-{sched_tag}-muon{lr_tag(lr)}-{args.stamp}"
                if args.summarize_existing:
                    row = summarize(run_id, runs_dir, 0)
                    row.update({"kind": kind, "muon_lr": lr,
                                "mask_rate": args.mask_rate,
                                "mask_strategy": args.mask_strategy,
                                "lr_total_steps": args.lr_total_steps})
                    results.append(row)
                    print(
                        f"[lrfind] SUM {run_id} ok={row.get('ok')} "
                        f"rows={row.get('rows')} tail={row.get('tail_mean')} "
                        f"last={row.get('last_loss')}",
                        flush=True,
                    )
                    continue

                python_path = args.pytorch_python if kind.startswith("pt-") else args.jax_python
                if not Path(python_path).exists():
                    raise SystemExit(f"missing Python interpreter for {kind}: {python_path}")
                cmd = command_for(kind, lr, run_id, args)
                print(f"[lrfind] START {run_id}", flush=True)
                print("[lrfind] CMD " + " ".join(cmd), file=log)
                proc = subprocess.run(
                    cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
                row = summarize(run_id, runs_dir, proc.returncode)
                row.update({"kind": kind, "muon_lr": lr,
                            "mask_rate": args.mask_rate,
                            "mask_strategy": args.mask_strategy,
                            "lr_total_steps": args.lr_total_steps})
                results.append(row)
                print(
                    f"[lrfind] DONE {run_id} rc={proc.returncode} "
                    f"ok={row.get('ok')} first={row.get('first_loss')} "
                    f"tail={row.get('tail_mean')} last={row.get('last_loss')}",
                    flush=True,
                )
                summary_path.write_text(json.dumps(results, indent=2))

    summary_path.write_text(json.dumps(results, indent=2))

    print("\nkind       muon_lr  ok   first    head     tail     last     best    ktok/s  steady")
    for r in results:
        ktok_s = (
            r["tokens_per_s"] / 1000.0 if isinstance(r.get("tokens_per_s"), (int, float)) else float("nan")
        )
        steady_ktok_s = (
            r["steady_tokens_per_s"] / 1000.0
            if isinstance(r.get("steady_tokens_per_s"), (int, float))
            else float("nan")
        )
        print(
            f"{r['kind']:<10} {r['muon_lr']:<7g} {str(r.get('ok')):<5} "
            f"{r.get('first_loss', float('nan')):>7.4f} "
            f"{r.get('head_mean', float('nan')):>7.4f} "
            f"{r.get('tail_mean', float('nan')):>7.4f} "
            f"{r.get('last_loss', float('nan')):>7.4f} "
            f"{r.get('best_loss', float('nan')):>7.4f} "
            f"{ktok_s:>7.1f} {steady_ktok_s:>7.1f}"
        )
    print(summary_path)


if __name__ == "__main__":
    main()
