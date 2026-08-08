"""Micro-batch memory ceiling probe for the AdamW base on gemma-letterinit / matched-e2b.

Builds the real 1.9B model + a single AdamW optimizer (the new base), then for each
candidate micro-batch runs a real autocast-bf16 forward + backward + optimizer step at
max_len 512 and records peak reserved memory. Stops at the first OOM. This answers
"how large can the micro-batch be on the 96GB card" with a measured number, not a guess.
"""
from __future__ import annotations
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import torch
from models import build_model
import data

DEV = "cuda"
T = 512
CANDIDATES = [12, 16, 20, 24, 28]

torch.manual_seed(0)
total_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
print(f"device total memory: {total_mem:.1f} GB", flush=True)

model, forward_fn, meta = build_model("gemma-letterinit", "matched-e2b", DEV, attn_impl="sdpa")
print(f"built model: n_params_body={meta.get('n_params_body', meta.get('n_params'))}", flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
model.train()

def make_batch(B):
    # streaming-format batch: every position a real residue, all attended (worst case for mem)
    ids = torch.randint(data.AA_MIN, data.AA_MAX, (B, T), device=DEV)
    ids[:, 0] = data.CLS
    ids[:, -1] = data.EOS
    attn = torch.ones((B, T), dtype=torch.bool, device=DEV)
    labels = torch.randint(data.AA_MIN, data.AA_MAX, (B, T), device=DEV)
    return {"input_ids": ids, "attention_mask": attn, "labels": labels}

ok = []
for B in CANDIDATES:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        batch = make_batch(B)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = forward_fn(batch)
            loss = torch.nn.functional.cross_entropy(
                logits.float().view(-1, logits.size(-1)), batch["labels"].view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        peak = torch.cuda.max_memory_reserved() / 1e9
        toks = B * T
        print(f"  micro_batch={B:>3}  tokens/microstep={toks:>6}  peak_reserved={peak:6.1f} GB  "
              f"({100*peak/total_mem:4.1f}% of {total_mem:.0f})", flush=True)
        ok.append((B, peak))
    except torch.cuda.OutOfMemoryError:
        print(f"  micro_batch={B:>3}  OOM", flush=True)
        break
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(f"  micro_batch={B:>3}  OOM (RuntimeError)", flush=True)
            break
        raise

if ok:
    bmax, pmax = ok[-1]
    print(f"\nMAX FITTING micro_batch = {bmax} (peak {pmax:.1f} GB / {total_mem:.0f} GB)", flush=True)
