"""A/B timing: packed seq_id (block-diagonal mask) vs streaming mask, same model.

The base run sat at 100% GPU for ~17 min with no logged step. The mem_probe (streaming-style
mask) did fwd+bwd at micro-batch 16 fast, so the suspect is the packed-loader seq_id ->
4D block-diagonal attention mask path through Gemma4. This times both, per-iter, so we can
tell a one-time compile (first iter slow, rest fast) from a per-step pathology (every iter slow).
"""
from __future__ import annotations
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import torch
import torch.nn.functional as F
from models import build_model
from data_packed import make_packed_loader
import data

DEV = "cuda"
B, T = 16, 512
ITERS = 5

model, forward_fn, meta = build_model("gemma-letterinit", "matched-e2b", DEV, attn_impl="sdpa")
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
model.train()
print(f"model built: {meta.get('n_params_body', meta.get('n_params'))} body params", flush=True)

# --- one REAL packed batch (exactly what the stuck run fed the model) ---
loader = make_packed_loader("/home/cyrus/data/protein/packed/uniref50_full",
                            batch_size=B, max_len=T, mask_rate=0.15, seed=0, num_workers=0)
packed = next(iter(loader))
packed = {k: v.to(DEV) for k, v in packed.items() if isinstance(v, torch.Tensor)}
n_seg = int(packed["seq_id"].max().item()) + 1 if "seq_id" in packed else -1
print(f"packed batch keys={sorted(packed.keys())}  shape={tuple(packed['input_ids'].shape)}  "
      f"~segments/row≈{n_seg}", flush=True)

# --- matched streaming batch: same ids, all-attended (the fast mem_probe path) ---
stream = {
    "input_ids": packed["input_ids"].clone(),
    "attention_mask": torch.ones((B, T), dtype=torch.bool, device=DEV),
    "labels": packed["labels"].clone(),
}


def time_path(name, batch):
    print(f"\n--- {name} ---", flush=True)
    for i in range(ITERS):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = forward_fn(batch)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   batch["labels"].reshape(-1), ignore_index=-100)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        print(f"  iter {i}: {dt*1000:8.1f} ms   loss={loss.item():.3f}", flush=True)


# streaming first (known-fast), then packed (suspect)
time_path("STREAMING mask (all-attended)", stream)
time_path("PACKED seq_id (block-diagonal mask)", packed)
print("\ndone", flush=True)
