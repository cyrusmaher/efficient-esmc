#!/usr/bin/env python
"""Probe Gemma attention backend dispatch and torch.compile speed.

Designed to be small enough to run while a large training job is live. It uses the same
Gemma wrapper/attention-mask paths as train.py, but defaults to matched-small.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from contextlib import nullcontext

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

import data
from models import build_model


def make_batch(kind: str, batch_size: int, seq_len: int, segments: int, device: str):
    ids = torch.randint(data.AA_MIN, data.AA_MAX, (batch_size, seq_len), device=device)
    ids[:, 0] = data.CLS
    ids[:, -1] = data.EOS
    labels = torch.randint(data.AA_MIN, data.AA_MAX, (batch_size, seq_len), device=device)
    labels[:, 0] = -100
    labels[:, -1] = -100
    batch = {"input_ids": ids, "labels": labels}
    if kind == "packed":
        seg = torch.arange(seq_len, device=device) * segments // seq_len
        batch["seq_id"] = seg.unsqueeze(0).expand(batch_size, seq_len).contiguous()
    else:
        batch["attention_mask"] = torch.ones((batch_size, seq_len), dtype=torch.bool, device=device)
    return batch


def find_inner(model):
    for cand in (model, getattr(model, "body", None), getattr(model, "model", None),
                 getattr(model, "backbone", None), getattr(model, "gemma", None),
                 getattr(model, "transformer", None)):
        if cand is not None and hasattr(cand, "gradient_checkpointing_enable"):
            return cand
    for module in model.modules():
        if hasattr(module, "gradient_checkpointing_enable") and hasattr(module, "config"):
            return module
    return None


def enable_checkpointing(model):
    inner = find_inner(model)
    if inner is None:
        raise RuntimeError("no checkpointable submodule found")
    try:
        inner.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        inner.gradient_checkpointing_enable()
    if hasattr(inner, "config"):
        inner.config.use_cache = False
    return type(inner).__name__


def sdpa_context(name: str):
    if name == "default":
        return nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel
    mapping = {
        "flash": SDPBackend.FLASH_ATTENTION,
        "efficient": SDPBackend.EFFICIENT_ATTENTION,
        "math": SDPBackend.MATH,
    }
    return sdpa_kernel(mapping[name])


def make_step(model, kind: str, batch: dict, sdpa_backend: str):
    if kind == "packed":
        def forward():
            return model(batch["input_ids"], seq_id=batch["seq_id"])
    else:
        def forward():
            return model(batch["input_ids"], attention_mask=batch["attention_mask"])

    def step(opt):
        opt.zero_grad(set_to_none=True)
        with sdpa_context(sdpa_backend), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = forward()
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                batch["labels"].reshape(-1),
                ignore_index=-100,
            )
        loss.backward()
        opt.step()
        return float(loss.detach().cpu())

    return step


def bench(label: str, model, kind: str, batch: dict, iters: int, profile_once: bool):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.1)
    step = make_step(model, kind, batch, bench.sdpa_backend)
    times = []

    # One unmeasured warmup. For compiled models, this includes compile time.
    loss = step(opt)
    torch.cuda.synchronize()

    prof = None
    if profile_once:
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            loss = step(opt)
            torch.cuda.synchronize()
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        loss = step(opt)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)

    med = sorted(times)[len(times) // 2]
    print(f"{label:>14} {kind:>9}: {med * 1000:8.1f} ms/step  "
          f"{batch['input_ids'].numel() / med:9,.0f} tok/s  loss={loss:.4f}", flush=True)
    if prof is not None:
        print(f"\n--- profiler attention-ish ops: {label} / {kind} ---", flush=True)
        def self_dev_ms(evt):
            return (getattr(evt, "self_cuda_time_total", None)
                    or getattr(evt, "self_device_time_total", 0)) / 1000

        def dev_ms(evt):
            return (getattr(evt, "cuda_time_total", None)
                    or getattr(evt, "device_time_total", 0)) / 1000

        rows = []
        for evt in prof.key_averages():
            name = evt.key.lower()
            if any(s in name for s in ("flash", "scaled_dot", "attention", "sdpa", "efficient")):
                rows.append(evt)
        rows.sort(key=self_dev_ms, reverse=True)
        if not rows:
            print("  no attention-specific op names found; top CUDA ops follow", flush=True)
            rows = sorted(
                prof.key_averages(),
                key=self_dev_ms,
                reverse=True,
            )[:20]
        for evt in rows[:30]:
            print(f"  {evt.key:70s} self_cuda={self_dev_ms(evt):9.3f} ms "
                  f"cuda_total={dev_ms(evt):9.3f} ms calls={evt.count}",
                  flush=True)
        print("", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", default="gemma-letterinit")
    p.add_argument("--size", default="matched-small")
    p.add_argument("--kind", choices=["streaming", "packed", "both"], default="both")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--segments", type=int, default=8)
    p.add_argument("--iters", type=int, default=3)
    p.add_argument("--attn-impl", default="sdpa", choices=["eager", "sdpa", "flash_attention_2"])
    p.add_argument("--sdpa-backend", default="default",
                   choices=["default", "flash", "efficient", "math"],
                   help="force a PyTorch SDPA backend inside the model forward")
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--profile", action="store_true")
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    torch.manual_seed(0)
    device = "cuda"
    print(f"torch={torch.__version__} cuda={torch.version.cuda} "
          f"cap={torch.cuda.get_device_capability(0)} device={torch.cuda.get_device_name(0)}",
          flush=True)
    print(f"arm={args.arm} size={args.size} attn_impl={args.attn_impl}", flush=True)

    kinds = ["streaming", "packed"] if args.kind == "both" else [args.kind]
    for kind in kinds:
        model, _, meta = build_model(args.arm, args.size, device, attn_impl=args.attn_impl)
        model.train()
        if args.grad_checkpoint:
            handle = enable_checkpointing(model)
            print(f"gradient checkpointing enabled on {handle}", flush=True)
        batch = make_batch(kind, args.batch_size, args.seq_len, args.segments, device)
        label = "eager"
        if args.compile:
            model = torch.compile(model)
            label = "compile"
        print(f"params={meta.get('n_params_body') or meta.get('n_params')} "
              f"batch={args.batch_size} seq_len={args.seq_len} kind={kind}", flush=True)
        bench.sdpa_backend = args.sdpa_backend
        bench(label, model, kind, batch, args.iters, args.profile)
        del model, batch
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
