"""Minimal, model-agnostic MLM training loop (nanoGPT-style) for the protein-LM arms.

Smoke test target: ESMC-arch small config (d_model=512, n_heads=8, n_layers=16, ~50M params,
the muP proxy size). Runs alongside another GPU job at small batch / modest memory.

Model contract (model-agnostic): a callable taking (input_ids, attention_mask) and returning
logits of shape (B, T, vocab). ESMC is wrapped (see ESMCWrapper) because its forward signature
is `model(sequence_tokens, sequence_id=...).sequence_logits`.

Run from repo root:
    /home/cyrus/miniconda3/envs/protein-esm/bin/python src/train.py
"""
from __future__ import annotations
import argparse, math, os, sys, time

import torch
import torch.nn as nn
import torch.nn.functional as F

# data.py lives in src/; make it importable whether run from repo root or src/.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import MLMConfig, make_loader, VOCAB, PAD  # noqa: E402

V = len(VOCAB)  # 33 real tokens; ESMC logits are width-64 (padded), cross-entropy ignores >=33.


# --------------------------------------------------------------------------------------
# Model-agnostic wrapper: forward(input_ids, attention_mask) -> logits (B, T, vocab)
# --------------------------------------------------------------------------------------
class ESMCWrapper(nn.Module):
    """Adapts esm.models.esmc.ESMC to the (input_ids, attention_mask) -> logits contract.

    ESMC uses `sequence_id` (a boolean mask, True = real token) in place of an attention mask,
    and returns an ESMCOutput whose `.sequence_logits` is (B, T, 64)."""

    def __init__(self, d_model: int, n_heads: int, n_layers: int, use_flash_attn: bool = False):
        super().__init__()
        from esm.models.esmc import ESMC
        from esm.tokenization import EsmSequenceTokenizer
        self.net = ESMC(d_model, n_heads, n_layers, EsmSequenceTokenizer(),
                        use_flash_attn=use_flash_attn)

    def forward(self, input_ids, attention_mask):
        return self.net(sequence_tokens=input_ids, sequence_id=attention_mask).sequence_logits


def build_model(name: str, cfg) -> nn.Module:
    if name == "esmc":
        return ESMCWrapper(cfg.d_model, cfg.n_heads, cfg.n_layers,
                           use_flash_attn=cfg.use_flash_attn)
    raise ValueError(f"unknown model '{name}'")


# --------------------------------------------------------------------------------------
# LR schedule: short linear warmup, then cosine decay to 10% of peak (WSD-ish, smoke scale).
# --------------------------------------------------------------------------------------
def lr_at(step: int, peak_lr: float, warmup: int, total: int, min_frac: float = 0.1) -> float:
    if step < warmup:
        return peak_lr * (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    cos = 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
    return peak_lr * (min_frac + (1 - min_frac) * cos)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="esmc")
    p.add_argument("--data", default="/home/cyrus/data/protein/uniref/uniref50.fasta.gz")
    p.add_argument("--d_model", type=int, default=512)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--n_layers", type=int, default=16)
    p.add_argument("--use_flash_attn", action="store_true")  # default False (not installed)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_len", type=int, default=512)
    p.add_argument("--mask_rate", type=float, default=0.15)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--num_workers", type=int, default=6)
    p.add_argument("--log_every", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    cfg = p.parse_args()

    torch.manual_seed(cfg.seed)
    assert torch.cuda.is_available(), "CUDA required for this smoke test"
    device = "cuda"

    model = build_model(cfg.model, cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[setup] model={cfg.model} d_model={cfg.d_model} heads={cfg.n_heads} "
          f"layers={cfg.n_layers} params={n_params/1e6:.1f}M flash={cfg.use_flash_attn}")

    # AdamW per METHODS.md planned optimization (beta2=0.95).
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(0.9, 0.95),
                            weight_decay=cfg.weight_decay)

    data_cfg = MLMConfig(fasta_path=cfg.data, max_len=cfg.max_len, mask_rate=cfg.mask_rate,
                         seed=cfg.seed)
    loader = make_loader(data_cfg, batch_size=cfg.batch_size, num_workers=cfg.num_workers)

    print(f"[setup] data={cfg.data} batch={cfg.batch_size} max_len={cfg.max_len} "
          f"steps={cfg.steps} lr={cfg.lr} baseline ln(20)={math.log(20):.3f} nats")

    model.train()
    it = iter(loader)
    t0 = time.time()
    losses = []
    for step in range(cfg.steps):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        attn = batch["attention_mask"].to(device, non_blocking=True)

        lr = lr_at(step, cfg.lr, cfg.warmup, cfg.steps)
        for g in opt.param_groups:
            g["lr"] = lr

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(input_ids, attn)          # (B, T, 64)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   labels.reshape(-1), ignore_index=-100)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()

        losses.append(loss.item())
        if step % cfg.log_every == 0 or step == cfg.steps - 1:
            mem = torch.cuda.max_memory_allocated() / 1e9
            avg = sum(losses[-cfg.log_every:]) / len(losses[-cfg.log_every:])
            print(f"[step {step:4d}] loss={loss.item():.4f} avg={avg:.4f} lr={lr:.2e} "
                  f"mem={mem:.1f}GB t={time.time()-t0:.0f}s")

    print(f"[done] first_loss={losses[0]:.4f} last_loss={losses[-1]:.4f} "
          f"baseline=ln(20)={math.log(20):.3f}  -> {'DECREASED' if losses[-1] < losses[0] else 'NO DROP'}")


if __name__ == "__main__":
    main()
