#!/usr/bin/env python
"""Benchmark training tokens/s for the protein-LM training step.

Default target is the current proposed benchmark run:
  ESMC 150M, Muon, fresh random MLM batches, max_len 512.

Runs a real training step (forward + CE loss + backward + grad clip + optimizer step) for
each requested precision and reports step time, tokens/s, and peak memory.

FP16 uses normal autocast(fp16). Native FP8 is self-contained: eligible nn.Linear layers are replaced
with FP8Linear wrappers that use torch._scaled_mm on per-tensor dynamically-scaled FP8 inputs
for the forward GEMM. By default the manual backward uses FP16 GEMMs because the naive all-FP8
backward path is a stress test and can go non-finite with Muon; enable it with --fp8_backward.
`fp8-te` uses NVIDIA Transformer Engine modules and FP8 autocast when that optional dependency
is installed in a CUDA-compatible environment.
This is a benchmark/probe path, not a checkpoint-compatible training format.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import itertools
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from types import SimpleNamespace
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
sys.path.insert(0, SRC)
RUNS_DIR = os.environ.get("PROTEIN_LM_RUNS_DIR", os.path.join(REPO, "runs"))

# ESM imports matplotlib in this env; keep its cache in a writable place.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")


FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8_DTYPE).max


def _fp8_quantize(x: torch.Tensor, dtype: torch.dtype = FP8_DTYPE):
    """Return (q, scale) where x ~= q.float() * scale.

    Per-tensor dynamic scaling is intentionally simple for benchmarking. The scale is detached:
    FP8 quantization is a straight-through approximation, not a learned operation.
    """
    amax = x.detach().abs().amax().to(torch.float32)
    scale = (amax / torch.finfo(dtype).max).clamp_min(1.0e-12)
    scale = torch.where(torch.isfinite(scale), scale, torch.ones_like(scale))
    q = torch.clamp(x / scale.to(device=x.device), -torch.finfo(dtype).max,
                    torch.finfo(dtype).max).to(dtype).contiguous()
    return q, scale.to(device=x.device, dtype=torch.float32)


def _fp8_quantize_col_major(x: torch.Tensor, dtype: torch.dtype = FP8_DTYPE):
    """Quantize x and return a logical x-shaped FP8 tensor with column-major strides.

    CUDA torch._scaled_mm / cuBLASLt accepts the RHS matrix in this layout. Construct it by
    quantizing a contiguous transpose, then transposing the quantized tensor back.
    """
    qt, scale = _fp8_quantize(x.t().contiguous(), dtype=dtype)
    return qt.t(), scale


class _FP8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, weight_fp8, weight_scale, out_dtype, backward_fp8: bool):
        in_features = weight.shape[1]
        x2 = x.reshape(-1, in_features).contiguous()
        xq, sx = _fp8_quantize(x2)
        if weight_fp8 is None:
            wq, sw = _fp8_quantize(weight)
        else:
            wq = weight_fp8
            sw = weight_scale
        # RHS must stay column-major (non-contiguous transpose) for CUDA cuBLASLt FP8 kernels.
        y = torch._scaled_mm(xq, wq.t(), sx, sw, out_dtype=out_dtype)
        if bias is not None:
            y = y + bias.to(dtype=y.dtype)
        ctx.save_for_backward(x, weight, bias if bias is not None else torch.empty(0, device=x.device))
        ctx.has_bias = bias is not None
        ctx.out_dtype = out_dtype
        ctx.backward_fp8 = backward_fp8
        return y.reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_output):
        x, weight, bias = ctx.saved_tensors
        dy = grad_output.reshape(-1, weight.shape[0]).contiguous()
        x2 = x.reshape(-1, weight.shape[1]).contiguous()
        out_dtype = ctx.out_dtype

        grad_x = grad_w = grad_b = None
        if ctx.backward_fp8:
            dyq, sdy = _fp8_quantize(dy)
            if ctx.needs_input_grad[0]:
                wq_rhs, sw = _fp8_quantize_col_major(weight)
                gx = torch._scaled_mm(dyq, wq_rhs, sdy, sw, out_dtype=out_dtype)
                grad_x = gx.reshape_as(x).to(dtype=x.dtype)
            if ctx.needs_input_grad[1]:
                dyq_t, sdy_t = _fp8_quantize(dy.t().contiguous())
                xq_rhs, sx = _fp8_quantize_col_major(x2)
                gw = torch._scaled_mm(dyq_t, xq_rhs, sdy_t, sx, out_dtype=torch.float32)
                grad_w = gw.to(dtype=weight.dtype)
        else:
            dyc = dy.to(dtype=out_dtype)
            wc = weight.to(dtype=out_dtype)
            if ctx.needs_input_grad[0]:
                grad_x = (dyc @ wc).reshape_as(x).to(dtype=x.dtype)
            if ctx.needs_input_grad[1]:
                grad_w = (dyc.t() @ x2.to(dtype=out_dtype)).to(dtype=weight.dtype)

        if ctx.has_bias and ctx.needs_input_grad[2]:
            grad_b = dy.sum(dim=0).to(dtype=bias.dtype)
        return grad_x, grad_w, grad_b, None, None, None, None


class FP8Linear(nn.Module):
    """Drop-in nn.Linear replacement for benchmark-only FP8 GEMMs."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True,
                 out_dtype: torch.dtype = torch.float16, backward_fp8: bool = True,
                 cache_weight: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.out_dtype = out_dtype
        self.backward_fp8 = backward_fp8
        self.cache_weight = cache_weight
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None
        self.register_buffer("_weight_fp8", None, persistent=False)
        self.register_buffer("_weight_scale", None, persistent=False)

    @classmethod
    def from_linear(cls, mod: nn.Linear, *, out_dtype: torch.dtype,
                    backward_fp8: bool, cache_weight: bool):
        new = cls(mod.in_features, mod.out_features, mod.bias is not None,
                  out_dtype=out_dtype, backward_fp8=backward_fp8,
                  cache_weight=cache_weight)
        new.weight.data.copy_(mod.weight.detach())
        if mod.bias is not None:
            new.bias.data.copy_(mod.bias.detach())
        new = new.to(device=mod.weight.device, dtype=mod.weight.dtype)
        if cache_weight:
            new.refresh_weight_cache()
        return new

    @torch.no_grad()
    def refresh_weight_cache(self):
        if not self.cache_weight:
            self._weight_fp8 = None
            self._weight_scale = None
            return
        wq, sw = _fp8_quantize(self.weight.detach())
        self._weight_fp8 = wq
        self._weight_scale = sw

    def forward(self, x):
        return _FP8LinearFn.apply(
            x, self.weight, self.bias,
            self._weight_fp8 if self.cache_weight else None,
            self._weight_scale if self.cache_weight else None,
            self.out_dtype, self.backward_fp8)


@dataclass
class FP8Conversion:
    modules: int = 0
    params: int = 0


class RunLogger:
    def __init__(self, run_id: str, meta: dict):
        self.run_id = run_id
        self.dir = os.path.join(RUNS_DIR, run_id)
        os.makedirs(self.dir, exist_ok=True)
        self.meta_path = os.path.join(self.dir, "meta.json")
        self.metrics_path = os.path.join(self.dir, "metrics.jsonl")
        self.meta = meta
        self._write_meta()
        open(self.metrics_path, "w").close()

    def _write_meta(self):
        with open(self.meta_path, "w") as f:
            json.dump(self.meta, f, indent=2)

    def set_status(self, status: str):
        self.meta["status"] = status
        self._write_meta()

    def update_config(self, **fields):
        self.meta.setdefault("config", {}).update(fields)
        self._write_meta()

    def log(self, step: int, loss: float, lr: float, tokens: int, wall_s: float):
        rec = {"step": step, "loss": loss, "lr": lr, "tokens": tokens, "wall_s": wall_s}
        with open(self.metrics_path, "a") as f:
            f.write(json.dumps(rec) + "\n")


def _batch_stream_signature(batch: dict) -> dict:
    h = hashlib.sha256()
    tensor_keys = []
    for key in sorted(batch):
        val = batch[key]
        if not isinstance(val, torch.Tensor):
            continue
        tensor_keys.append(key)
        t = val.detach().cpu().contiguous()
        h.update(key.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.numpy().tobytes())

    count_mask = batch.get("attention_mask")
    if count_mask is None:
        count_mask = batch.get("key_padding_mask")
    real_tokens = int(count_mask.sum().item()) if isinstance(count_mask, torch.Tensor) else None
    labels = batch.get("labels")
    masked_tokens = int((labels != -100).sum().item()) if isinstance(labels, torch.Tensor) else None
    return {
        "first_batch_sha256": h.hexdigest()[:16],
        "first_batch_keys": tensor_keys,
        "first_batch_real_tokens": real_tokens,
        "first_batch_masked_tokens": masked_tokens,
    }


def convert_linears_to_fp8(module: nn.Module, *, skip_roots: Iterable[str],
                           min_features: int, out_dtype: torch.dtype,
                           backward_fp8: bool, cache_weight: bool) -> FP8Conversion:
    """Replace eligible nn.Linear children in-place and return conversion stats."""
    skip_roots = tuple(skip_roots)
    stats = FP8Conversion()

    def skipped(path: str) -> bool:
        return any(path == root or path.startswith(root + ".") for root in skip_roots)

    def visit(parent: nn.Module, prefix: str = ""):
        for name, child in list(parent.named_children()):
            path = f"{prefix}.{name}" if prefix else name
            if skipped(path):
                continue
            if isinstance(child, nn.Linear):
                big_enough = min(child.in_features, child.out_features) >= min_features
                if big_enough:
                    setattr(parent, name, FP8Linear.from_linear(
                        child, out_dtype=out_dtype, backward_fp8=backward_fp8,
                        cache_weight=cache_weight))
                    stats.modules += 1
                    stats.params += child.weight.numel() + (child.bias.numel() if child.bias is not None else 0)
                continue
            visit(child, path)

    visit(module)
    return stats


def refresh_fp8_weight_caches(module: nn.Module):
    for child in module.modules():
        if isinstance(child, FP8Linear):
            child.refresh_weight_cache()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", default="esmc")
    p.add_argument("--size", default="esmc-150m")
    p.add_argument("--data", default="/home/cyrus/data/protein/packed/uniref90_clustered")
    p.add_argument("--loader", default="random",
                   choices=["random", "packed", "clustered", "synthetic"],
                   help="random is the default fresh NumPy MLM stream; synthetic is an alias.")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--max_len", type=int, default=512)
    p.add_argument("--mask_rate", type=float, default=0.15)
    p.add_argument("--mask_strategy", default="mask", choices=["mask", "bert"])
    p.add_argument("--members_per_cluster", type=int, default=8)
    p.add_argument("--min_members", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--prefetch_batches", type=int, default=0,
                   help="CPU batches to prefetch and cycle through. Set 0 to use the live loader.")
    p.add_argument("--warmup_steps", type=int, default=5)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--time_limit_s", type=float, default=0.0,
                   help="optional wall-clock limit in seconds for each precision, including warmup.")
    p.add_argument("--log_every", type=int, default=50,
                   help="dashboard metrics logging interval in measured optimizer steps.")
    p.add_argument("--run_id", default="",
                   help="optional dashboard run id. With multiple precisions, precision is suffixed.")
    p.add_argument("--runs_dir", default=RUNS_DIR,
                   help="directory for run metadata; use runs_smoke/ for smoke/test runs.")
    p.add_argument("--precisions", default="fp16,fp8",
                   help="comma-separated: fp16, fp8, fp8-te")
    p.add_argument("--optimizer", default="muon", choices=["muon", "adamw"])
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--muon_lr", type=float, default=0.02)
    p.add_argument("--adamw_lr", type=float, default=3e-4)
    p.add_argument("--muon_momentum", type=float, default=0.95)
    p.add_argument("--muon_ns_steps", type=int, default=5)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--fp8_min_features", type=int, default=128)
    p.add_argument("--fp8_backward", action=argparse.BooleanOptionalAction, default=False,
                   help="Use FP8 GEMMs in the manual backward pass too. This is a stress mode; "
                        "the stable default is FP8 forward + FP16 backward.")
    p.add_argument("--fp8_weight_cache", action=argparse.BooleanOptionalAction, default=True,
                   help="Cache FP8 copies of native-FP8 Linear weights and refresh after optimizer steps.")
    p.add_argument("--fp8_skip_roots", default="sequence_head,mlm_head",
                   help="comma-separated module roots to leave in normal precision.")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json_out", default="")
    return p.parse_args()


def make_optimizer_cfg(args):
    return SimpleNamespace(
        optimizer=args.optimizer,
        lr=args.lr,
        weight_decay=args.weight_decay,
        muon_lr=args.muon_lr,
        adamw_lr=args.adamw_lr,
        muon_momentum=args.muon_momentum,
        muon_ns_steps=args.muon_ns_steps,
    )


def make_loader(args, batches_needed: int):
    if args.loader == "random":
        import data_numpy

        def torch_batches():
            for batch in data_numpy.make_random_loader(
                    batch_size=args.batch_size,
                    max_len=args.max_len,
                    mask_rate=args.mask_rate,
                    mask_strategy=args.mask_strategy,
                    seed=args.seed,
                    steps=max(1, batches_needed)):
                yield {key: torch.from_numpy(value) for key, value in batch.items()}

        return torch_batches()

    dataset_steps = max(1, batches_needed * args.batch_size)
    if args.loader == "packed":
        from data_packed import make_packed_loader
        return make_packed_loader(
            args.data, batch_size=args.batch_size, max_len=args.max_len,
            mask_rate=args.mask_rate, mask_strategy=args.mask_strategy,
            seed=args.seed, steps=dataset_steps, num_workers=args.num_workers)
    if args.loader == "clustered":
        import numpy as np
        from data_clustered import make_clustered_loader
        return make_clustered_loader(
            args.data,
            np.load(args.data + ".cluster_offsets.npy"),
            np.load(args.data + ".cluster_members.npy"),
            batch_size=args.batch_size,
            members_per_cluster=args.members_per_cluster,
            min_members=args.min_members,
            max_len=args.max_len,
            mask_rate=args.mask_rate,
            mask_strategy=args.mask_strategy,
            seed=args.seed,
            steps=dataset_steps,
            num_workers=args.num_workers)
    raise ValueError(f"unknown loader {args.loader}")


def prepare_batches(args, batches_needed: int):
    loader = make_loader(args, batches_needed)
    if args.prefetch_batches <= 0:
        return loader
    it = iter(loader)
    return [next(it) for _ in range(args.prefetch_batches)]


def batch_source(prepared):
    if isinstance(prepared, list):
        i = 0
        while True:
            yield prepared[i % len(prepared)]
            i += 1
    else:
        while True:
            for batch in prepared:
                yield batch


def move_batch(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()
            if isinstance(v, torch.Tensor)}


def count_tokens(batch):
    mask = batch.get("attention_mask")
    if mask is None:
        mask = batch["key_padding_mask"]
    return int(mask.sum().item())


def run_one_step(model, forward_fn, optimizers, source, args, device, autocast_dtype,
                 fp8_context_factory=contextlib.nullcontext, refresh_weight_cache: bool = False):
    for opt in optimizers:
        opt.zero_grad(set_to_none=True)

    total_tokens = 0
    loss_val = 0.0
    for _ in range(args.grad_accum):
        batch = move_batch(next(source), device)
        total_tokens += count_tokens(batch)
        labels = batch["labels"]
        with torch.autocast(device_type="cuda", dtype=autocast_dtype), fp8_context_factory():
            logits = forward_fn(batch)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   labels.reshape(-1), ignore_index=-100)
        (loss / args.grad_accum).backward()
        loss_val += float(loss.detach().item())

    if args.grad_clip:
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
    for opt in optimizers:
        opt.step()
    if refresh_weight_cache:
        refresh_fp8_weight_caches(model)
    return total_tokens, loss_val / args.grad_accum


def benchmark_precision(args, precision: str):
    from models import build_model
    from optim import build_optimizers

    run_wall0 = time.time()
    data_name = "random" if args.loader == "random" else args.data
    torch.manual_seed(args.seed)
    torch.cuda.empty_cache()
    device = "cuda"
    model, forward_fn, meta = build_model(args.arm, args.size, device)
    model.train()

    fp8_stats = None
    fp8_context_factory = contextlib.nullcontext
    refresh_weight_cache = False
    autocast_dtype = torch.float16
    if precision == "fp8":
        if not hasattr(torch, "_scaled_mm"):
            raise RuntimeError("torch._scaled_mm is required for the native FP8 benchmark path")
        skip_roots = [x.strip() for x in args.fp8_skip_roots.split(",") if x.strip()]
        fp8_stats = convert_linears_to_fp8(
            model,
            skip_roots=skip_roots,
            min_features=args.fp8_min_features,
            out_dtype=torch.float16,
            backward_fp8=args.fp8_backward,
            cache_weight=args.fp8_weight_cache,
        )
        if fp8_stats.modules == 0:
            raise RuntimeError("FP8 conversion replaced 0 Linear modules; check --fp8_skip_roots")
        refresh_weight_cache = args.fp8_weight_cache
    elif precision == "fp8-te":
        from fp8_te import convert_linears_to_te, make_fp8_context_factory, skip_roots_from_csv
        skip_roots = skip_roots_from_csv(args.fp8_skip_roots)
        fp8_stats = convert_linears_to_te(
            model,
            skip_roots=skip_roots,
            min_features=args.fp8_min_features,
        )
        if fp8_stats.modules == 0:
            raise RuntimeError("Transformer Engine conversion replaced 0 Linear modules")
        fp8_context_factory = make_fp8_context_factory(
            margin=0,
            amax_history_len=16,
            amax_compute_algo="max",
        )
    elif precision == "fp16":
        pass
    else:
        raise ValueError(f"unknown precision '{precision}'")

    logger = None
    run_id = args.run_id
    if run_id and "," in args.precisions:
        run_id = f"{run_id}-{precision}"
    if not run_id and args.time_limit_s:
        run_id = (
            f"{args.arm}-{args.optimizer}-bs{args.batch_size}-{precision}-"
            f"{int(run_wall0)}"
        )
    if run_id:
        logger = RunLogger(run_id, {
            "run_id": run_id,
            "arm": args.arm,
            "model": meta.get("model", args.arm),
            "n_params": meta.get("n_params"),
            "n_params_body": meta.get("n_params_body"),
            "config": {
                "framework": "pytorch",
                "size": args.size,
                "architecture": args.arm,
                "batch_size": args.batch_size,
                "grad_accum": args.grad_accum,
                "effective_batch": args.batch_size * args.grad_accum,
                "max_len": args.max_len,
                "steps": args.steps,
                "time_limit_s": args.time_limit_s,
                "warmup": args.warmup_steps,
                "optimizer": args.optimizer,
                "muon_lr": args.muon_lr if args.optimizer == "muon" else None,
                "precision": precision,
                "loader": args.loader,
                "prefetch_batches": args.prefetch_batches,
                "mask_rate": args.mask_rate,
                "mask_strategy": args.mask_strategy,
                "members_per_cluster": args.members_per_cluster if args.loader == "clustered" else None,
                "min_members": args.min_members if args.loader == "clustered" else None,
                "num_workers": args.num_workers,
                "seed": args.seed,
                "fp8": fp8_stats.to_dict() if hasattr(fp8_stats, "to_dict") else (
                    asdict(fp8_stats) if fp8_stats else None),
            },
            "data": data_name,
            "status": "running",
            "start_unix": int(run_wall0),
        })
        print(f"[bench] run_id={run_id} log_dir={logger.dir}", flush=True)

    if args.compile:
        forward_fn = torch.compile(forward_fn)

    optimizers, _set_lr_mult = build_optimizers(model, make_optimizer_cfg(args))
    prepared = prepare_batches(args, (args.warmup_steps + args.steps + 2) * args.grad_accum)
    source = batch_source(prepared)
    first_batch = next(source)
    first_batch_sig = _batch_stream_signature(first_batch)
    if logger:
        logger.update_config(
            first_batch_step=0,
            first_batch_micro=0,
            **first_batch_sig,
        )
    source = itertools.chain([first_batch], source)

    for _ in range(args.warmup_steps):
        run_one_step(model, forward_fn, optimizers, source, args, device, autocast_dtype,
                     fp8_context_factory, refresh_weight_cache)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    total_tokens = 0
    losses = []
    t0 = time.perf_counter()
    completed = 0
    for i in range(args.steps):
        toks, loss = run_one_step(model, forward_fn, optimizers, source, args, device, autocast_dtype,
                                  fp8_context_factory, refresh_weight_cache)
        completed = i + 1
        total_tokens += toks
        losses.append(loss)
        wall_s = time.time() - run_wall0
        if logger and (completed == 1 or completed % max(args.log_every, 1) == 0 or completed == args.steps):
            lr = args.muon_lr if args.optimizer == "muon" else args.lr
            logger.log(completed, loss, lr, total_tokens, wall_s)
        if args.time_limit_s and wall_s >= args.time_limit_s:
            print(f"[bench] reached --time_limit_s={args.time_limit_s:.1f}; "
                  f"stopping {precision} after step {completed}", flush=True)
            break
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    if logger:
        if completed and completed % max(args.log_every, 1) != 0:
            lr = args.muon_lr if args.optimizer == "muon" else args.lr
            logger.log(completed, losses[-1], lr, total_tokens, time.time() - run_wall0)
        logger.set_status("done")

    del model, optimizers
    torch.cuda.empty_cache()
    return {
        "precision": precision,
        "arm": args.arm,
        "size": args.size,
        "model": meta.get("model"),
        "n_params": meta.get("n_params"),
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "max_len": args.max_len,
        "loader": args.loader,
        "data": data_name,
        "prefetch_batches": args.prefetch_batches,
        "first_batch": first_batch_sig,
        "steps": completed,
        "tokens": total_tokens,
        "elapsed_s": elapsed,
        "tokens_per_s": total_tokens / elapsed if elapsed and completed else 0.0,
        "ms_per_step": 1000.0 * elapsed / completed if completed else 0.0,
        "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
        "last_loss": losses[-1] if losses else None,
        "run_id": run_id or None,
        "fp8": fp8_stats.to_dict() if hasattr(fp8_stats, "to_dict") else (
            asdict(fp8_stats) if fp8_stats else None),
    }


def print_result(row):
    fp8 = row.get("fp8")
    extra = ""
    if fp8:
        extra = f" fp8_linear={fp8['modules']} ({fp8['params']/1e6:.1f}M params)"
    print(
        f"{row['precision']:>7}  {row['tokens_per_s']:>10,.0f} tok/s  "
        f"{row['ms_per_step']:>8.1f} ms/step  peak={row['peak_mem_gb']:>5.1f} GB  "
        f"loss={row['last_loss']:.4f}{extra}",
        flush=True,
    )


def main():
    global RUNS_DIR
    args = parse_args()
    RUNS_DIR = os.path.abspath(args.runs_dir)
    if args.loader == "synthetic":
        args.loader = "random"
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this benchmark")
    precisions = [p.strip() for p in args.precisions.split(",") if p.strip()]
    print(
        f"[bench] arm={args.arm} size={args.size} loader={args.loader} "
        f"data={'random' if args.loader == 'random' else args.data} "
        f"batch={args.batch_size} accum={args.grad_accum} max_len={args.max_len} "
        f"steps={args.steps} warmup={args.warmup_steps}",
        flush=True,
    )
    rows = []
    for precision in precisions:
        try:
            row = benchmark_precision(args, precision)
        except RuntimeError as exc:
            raise SystemExit(f"{precision} failed: {exc}") from None
        rows.append(row)
        print_result(row)
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
