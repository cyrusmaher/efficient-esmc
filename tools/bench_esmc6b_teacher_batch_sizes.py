#!/usr/bin/env python
"""Benchmark ESMC-6B teacher-cache throughput for several inference batch sizes."""
from __future__ import annotations

import argparse
import json
import time
from types import SimpleNamespace

import numpy as np
import torch

from cache_esmc6b_teacher_logits import (  # noqa: E402
    _teacher_sequence_id,
    _torch_batch_to_numpy,
    canonical_mask_positions,
    load_teacher,
    make_loader,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--batch_sizes", default="12,24,48,72,96")
    p.add_argument("--data", default="/home/cyrus/data/protein/packed/uniref90_clustered")
    p.add_argument("--loader", choices=["packed", "clustered", "streaming"], default="clustered")
    p.add_argument("--max_len", type=int, default=512)
    p.add_argument("--mask_rate", type=float, default=0.15)
    p.add_argument("--mask_strategy", choices=["mask", "bert"], default="bert")
    p.add_argument("--members_per_cluster", type=int, default=8)
    p.add_argument("--min_members", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warmup_batches", type=int, default=4)
    p.add_argument("--measure_batches", type=int, default=24)
    p.add_argument("--teacher_model", default="esmc_6b")
    p.add_argument("--teacher_precision", default="bf16")
    p.add_argument("--use_flash_attn", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--json_out", default="")
    return p.parse_args()


def _batch_sizes(raw: str) -> list[int]:
    sizes = [int(part.strip()) for part in raw.split(",") if part.strip()]
    if not sizes:
        raise SystemExit("--batch_sizes must contain at least one integer")
    if any(size < 1 for size in sizes):
        raise SystemExit("--batch_sizes must be positive")
    return sizes


def _loader_args(args, batch_size: int):
    return SimpleNamespace(
        data=args.data,
        loader=args.loader,
        batch_size=batch_size,
        max_len=args.max_len,
        mask_rate=args.mask_rate,
        mask_strategy=args.mask_strategy,
        members_per_cluster=args.members_per_cluster,
        min_members=args.min_members,
        num_workers=args.num_workers,
        seed=args.seed,
        batches=max(1, args.warmup_batches + args.measure_batches),
    )


def _next_batch(iterator, loader):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def benchmark_size(teacher, args, batch_size: int) -> dict:
    loader_args = _loader_args(args, batch_size)
    loader = make_loader(loader_args)
    iterator = iter(loader)
    total_batches = args.warmup_batches + args.measure_batches
    total_real = 0
    total_masked = 0
    timings = {
        "loader_s": 0.0,
        "cpu_prepare_s": 0.0,
        "h2d_s": 0.0,
        "forward_gather_s": 0.0,
        "d2h_s": 0.0,
        "total_s": 0.0,
    }
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

    for batch_idx in range(total_batches):
        measured = batch_idx >= args.warmup_batches
        t_total = time.perf_counter()

        t0 = time.perf_counter()
        batch, iterator = _next_batch(iterator, loader)
        t1 = time.perf_counter()

        batch_np = _torch_batch_to_numpy(batch)
        mask_positions = canonical_mask_positions(batch_np["labels"])
        if mask_positions.shape[0] == 0:
            raise RuntimeError(f"batch_size={batch_size} produced a zero-mask batch")
        t2 = time.perf_counter()

        batch_gpu = {
            k: v.to(args.device, non_blocking=True)
            for k, v in batch.items()
            if isinstance(v, torch.Tensor)
        }
        if args.device == "cuda":
            torch.cuda.synchronize()
        t3 = time.perf_counter()

        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = teacher(
                sequence_tokens=batch_gpu["input_ids"],
                sequence_id=_teacher_sequence_id(batch_gpu),
            )
            logits = out.sequence_logits
            mp = torch.as_tensor(mask_positions, dtype=torch.long, device=args.device)
            teacher_logits = logits[mp[:, 0], mp[:, 1], :].float()
        if args.device == "cuda":
            torch.cuda.synchronize()
        t4 = time.perf_counter()

        teacher_np = teacher_logits.to(torch.float16).cpu().numpy()
        if args.device == "cuda":
            torch.cuda.synchronize()
        t5 = time.perf_counter()
        if teacher_np.shape[0] != mask_positions.shape[0]:
            raise RuntimeError("teacher logits and mask positions are misaligned")

        if measured:
            real_tokens = int(batch_np["key_padding_mask"].sum())
            masked_tokens = int(mask_positions.shape[0])
            total_real += real_tokens
            total_masked += masked_tokens
            timings["loader_s"] += t1 - t0
            timings["cpu_prepare_s"] += t2 - t1
            timings["h2d_s"] += t3 - t2
            timings["forward_gather_s"] += t4 - t3
            timings["d2h_s"] += t5 - t4
            timings["total_s"] += t5 - t_total

    elapsed = max(timings["total_s"], 1e-9)
    result = {
        "batch_size": batch_size,
        "measure_batches": args.measure_batches,
        "real_tokens": total_real,
        "masked_tokens": total_masked,
        "batch_per_s": args.measure_batches / elapsed,
        "real_tokens_per_s": total_real / elapsed,
        "masked_tokens_per_s": total_masked / elapsed,
        "peak_mem_mib": (
            torch.cuda.max_memory_allocated() / (1024 * 1024)
            if args.device == "cuda" else 0.0
        ),
    }
    result.update(timings)
    return result


def main():
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is required for ESMC-6B teacher benchmarking")
    teacher = load_teacher(args)

    results = []
    for batch_size in _batch_sizes(args.batch_sizes):
        try:
            result = benchmark_size(teacher, args, batch_size)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            if args.device == "cuda":
                torch.cuda.empty_cache()
            result = {
                "batch_size": batch_size,
                "error": "cuda_out_of_memory",
                "message": str(exc).splitlines()[0],
            }
        results.append(result)
        print(json.dumps(result, sort_keys=True), flush=True)

    ok = [r for r in results if "error" not in r]
    if ok:
        best = max(ok, key=lambda r: r["real_tokens_per_s"])
        print(
            "[best] batch_size={batch_size} real_tokens_per_s={real_tokens_per_s:.1f} "
            "batch_per_s={batch_per_s:.3f} peak_mem_mib={peak_mem_mib:.0f}".format(**best),
            flush=True,
        )
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"results": results}, f, indent=2, sort_keys=True)
            f.write("\n")


if __name__ == "__main__":
    main()
