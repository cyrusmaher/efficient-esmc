"""Gradient-checkpointing batch-size + throughput probe (gemma-letterinit / matched-e2b).

Answers two things the napkin math can't:
  1) MAX single-forward batch with gradient checkpointing (memory).
  2) Whether a bigger batch's better GPU utilization PAYS BACK the ~30% recompute cost
     (tokens/s vs batch). We're ~118 TFLOP/s at micro-16 (~25-50% util) so there is headroom.

Configs: (16,no-ckpt) reference, (16,ckpt) = pure recompute tax at equal batch, then
ckpt at 64/128/256/384/512 until OOM. Reports peak mem + median fwd+bwd+step time + tokens/s.
"""
from __future__ import annotations
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import torch
import torch.nn.functional as F
from models import build_model
import data

DEV = "cuda"
T = 512
total_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
torch.manual_seed(0)

model, forward_fn, meta = build_model("gemma-letterinit", "matched-e2b", DEV, attn_impl="sdpa")
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
model.train()
print(f"device {total_mem:.0f}GB  body params {meta.get('n_params_body')}", flush=True)

# Locate the HF inner model that exposes gradient_checkpointing_enable/disable.
def _inner():
    for cand in (model, getattr(model, "model", None), getattr(model, "backbone", None),
                 getattr(model, "gemma", None), getattr(model, "transformer", None)):
        if cand is not None and hasattr(cand, "gradient_checkpointing_enable"):
            return cand
    # last resort: search submodules
    for m in model.modules():
        if hasattr(m, "gradient_checkpointing_enable") and hasattr(m, "config"):
            return m
    return None

INNER = _inner()
print(f"checkpointing handle: {type(INNER).__name__ if INNER else 'NOT FOUND'}", flush=True)

def set_ckpt(on):
    if INNER is None:
        return False
    if on:
        try:
            INNER.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            INNER.gradient_checkpointing_enable()
        if hasattr(INNER, "config"):
            INNER.config.use_cache = False
    else:
        INNER.gradient_checkpointing_disable()
    return True

def make_batch(B):
    ids = torch.randint(data.AA_MIN, data.AA_MAX, (B, T), device=DEV)
    ids[:, 0] = data.CLS; ids[:, -1] = data.EOS
    return {"input_ids": ids,
            "attention_mask": torch.ones((B, T), dtype=torch.bool, device=DEV),
            "labels": torch.randint(data.AA_MIN, data.AA_MAX, (B, T), device=DEV)}

def run(B, use_ckpt, iters=4):
    ok = set_ckpt(use_ckpt)
    tag = ("ckpt" if use_ckpt else "no-ckpt") + ("" if ok or not use_ckpt else "(FAILED-enable)")
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    try:
        batch = make_batch(B); ts = []
        for i in range(iters):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = forward_fn(batch)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                       batch["labels"].reshape(-1), ignore_index=-100)
            loss.backward(); opt.step()
            torch.cuda.synchronize()
            if i > 0: ts.append(time.perf_counter() - t0)   # drop iter 0 (warmup)
        med = sorted(ts)[len(ts)//2]
        peak = torch.cuda.max_memory_reserved() / 1e9
        toks = B * T
        print(f"  B={B:>4} {tag:8}  peak={peak:6.1f}GB ({100*peak/total_mem:4.0f}%)  "
              f"{med*1000:7.0f}ms/step  {toks/med:8,.0f} tok/s", flush=True)
        return True
    except torch.cuda.OutOfMemoryError:
        print(f"  B={B:>4} {tag:8}  OOM", flush=True); return False
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(f"  B={B:>4} {tag:8}  OOM", flush=True); return False
        raise

print("\n-- reference + recompute tax --", flush=True)
run(16, False)        # current config, no checkpointing
run(16, True)         # same batch, checkpointed -> pure recompute overhead
print("\n-- checkpointed batch sweep (max batch + throughput scaling) --", flush=True)
for B in (64, 128, 256, 384, 512):
    if not run(B, True):
        break
print("\ndone", flush=True)
