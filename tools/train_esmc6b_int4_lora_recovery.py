#!/usr/bin/env python
"""QLoRA-style recovery distillation for the ESMC-6B int4 teacher.

The 4-bit base stays frozen.  Only low-rank adapters on selected linear modules train
against the bf16 ESMC-6B teacher at masked positions.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(REPO, "tools")
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

from cache_esmc6b_teacher_logits import (  # noqa: E402
    _teacher_sequence_id,
    _torch_batch_to_numpy,
    canonical_mask_positions,
    load_teacher,
    make_loader,
)
from train_esmc6b_int4_calibrator import DEFAULT_ARTIFACT  # noqa: E402
from validate_esmc6b_int4 import _artifact_model_id, _bf16_args, _int4_args, _loader_args  # noqa: E402
from quantize_esmc6b_int4 import _set_child, load_manual_esmc_4bit  # noqa: E402


DEFAULT_OUT = "quant_artifacts/esmc-6b/esmc-6b-bnb-nf4-dq-bf16-lora-r8-20260630-smoke"
DEFAULT_TARGETS = "layernorm_qkv.1,out_proj,ffn.1,ffn.3"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--artifact_dir", default=DEFAULT_ARTIFACT)
    p.add_argument("--model_id", default="")
    p.add_argument("--out_dir", default=DEFAULT_OUT)
    p.add_argument("--targets", default=DEFAULT_TARGETS)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=16.0)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--data", default="/home/cyrus/data/protein/packed/uniref90_clustered")
    p.add_argument("--loader", choices=["packed", "clustered"], default="clustered")
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--train_batches", type=int, default=4)
    p.add_argument("--val_batches", type=int, default=2)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max_len", type=int, default=512)
    p.add_argument("--mask_rate", type=float, default=0.15)
    p.add_argument("--mask_strategy", choices=["mask", "bert"], default="bert")
    p.add_argument("--members_per_cluster", type=int, default=8)
    p.add_argument("--min_members", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--val_seed", type=int, default=456)
    p.add_argument("--fixed_train_seed", action="store_true",
                   help="reuse the same training loader seed each epoch for overfit/debug probes")
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--hard_ce_weight", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--quant_type", choices=["nf4", "fp4"], default="nf4")
    p.add_argument("--no_double_quant", action="store_true")
    p.add_argument("--compute_dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Module, rank: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)
        in_features = int(base.in_features)
        out_features = int(base.out_features)
        self.dropout = nn.Dropout(float(dropout)) if dropout > 0 else nn.Identity()
        self.lora_a = nn.Linear(in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)
        for p in self.base.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        adapter = self.lora_b(self.lora_a(self.dropout(x.float()))) * self.scaling
        return out + adapter.to(dtype=out.dtype)


def add_lora_adapters(model: nn.Module, targets: list[str], rank: int, alpha: float, dropout: float) -> int:
    count = 0
    for name, module in list(model.named_modules()):
        if not any(name.endswith(target) for target in targets):
            continue
        if not hasattr(module, "in_features") or not hasattr(module, "out_features"):
            continue
        _set_child(model, name, LoRALinear(module, rank, alpha, dropout))
        count += 1
    return count


def forward_logits(model, sequence_tokens, sequence_id):
    x = model.embed(sequence_tokens)
    batch_dims = x.shape[:-1]
    chain_id = torch.ones(size=batch_dims, dtype=torch.int64, device=x.device)
    for block in model.transformer.blocks:
        x, _ = block(x, sequence_id, None, None, chain_id, output_attentions=False)
    x = model.transformer.norm(x)
    return model.sequence_head(x)


def masked_logits(model, batch, mask_positions, device, *, grad: bool):
    batch_gpu = {k: v.to(device, non_blocking=True) for k, v in batch.items() if isinstance(v, torch.Tensor)}
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx, torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = forward_logits(model, batch_gpu["input_ids"], _teacher_sequence_id(batch_gpu))
        mp = torch.as_tensor(mask_positions, dtype=torch.long, device=device)
        return logits[mp[:, 0], mp[:, 1], :].float()


def distill_loss(student, teacher, labels, mask_positions, temperature: float, hard_ce_weight: float):
    t = float(temperature)
    teacher_lp = F.log_softmax(teacher / t, dim=-1)
    student_lp = F.log_softmax(student / t, dim=-1)
    kl = (teacher_lp.exp() * (teacher_lp - student_lp)).sum(dim=-1).mean()
    target = labels[mask_positions[:, 0], mask_positions[:, 1]].to(student.device).long()
    ce = F.cross_entropy(student, target)
    loss = (t * t) * kl + float(hard_ce_weight) * ce
    return loss, kl.detach(), ce.detach()


def make_local_loader(args, seed: int, batches: int):
    local = argparse.Namespace(**vars(args))
    local.seed = seed
    local.batches = batches
    return make_loader(_loader_args(local))


def evaluate(model, teacher, args):
    model.eval()
    kls, ces, top1s, masked_total = [], [], [], 0
    for batch in make_local_loader(args, args.val_seed, args.val_batches):
        batch_np = _torch_batch_to_numpy(batch)
        mp = canonical_mask_positions(batch_np["labels"])
        ref = masked_logits(teacher, batch, mp, args.device, grad=False)
        cand = masked_logits(model, batch, mp, args.device, grad=False)
        _, kl, ce = distill_loss(cand, ref, torch.as_tensor(batch_np["labels"], device=args.device), mp, args.temperature, 0.0)
        kls.append(float(kl.item()) * int(mp.shape[0]))
        ces.append(float(ce.item()) * int(mp.shape[0]))
        top1s.append(float((cand.argmax(dim=-1) == ref.argmax(dim=-1)).float().mean().item()) * int(mp.shape[0]))
        masked_total += int(mp.shape[0])
    return {
        "val_distill_kl": sum(kls) / max(masked_total, 1),
        "val_ce": sum(ces) / max(masked_total, 1),
        "val_top1_agreement": sum(top1s) / max(masked_total, 1),
        "val_masked_tokens": masked_total,
    }


def main():
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    out_dir = Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"{out_dir} exists and is non-empty; pass --overwrite")
    out_dir.mkdir(parents=True, exist_ok=True)

    model_id = _artifact_model_id(args)
    model, qmeta = load_manual_esmc_4bit(_int4_args(args, model_id))
    for p in model.parameters():
        p.requires_grad_(False)
    targets = [x.strip() for x in args.targets.split(",") if x.strip()]
    lora_count = add_lora_adapters(model, targets, args.rank, args.alpha, args.dropout)
    model.to(args.device)
    teacher = load_teacher(_bf16_args(args))
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    print(f"[lora] adapters={lora_count} trainable_params={sum(p.numel() for p in trainable)}", flush=True)

    metrics_path = out_dir / "metrics.jsonl"
    best = None
    t0 = time.time()
    with metrics_path.open("w") as mf:
        initial = {
            "epoch": 0,
            "train_loss": None,
            "train_distill_kl": None,
            "train_ce": None,
            **evaluate(model, teacher, args),
            "elapsed_s": time.time() - t0,
        }
        mf.write(json.dumps(initial, sort_keys=True) + "\n")
        mf.flush()
        best = initial
        print(
            f"[lora] epoch=0 val_kl={initial['val_distill_kl']:.6f} "
            f"top1={initial['val_top1_agreement']:.4f}",
            flush=True,
        )
        for epoch in range(args.epochs):
            model.train()
            total_loss = total_kl = total_ce = masked_total = 0.0
            train_seed = args.seed if args.fixed_train_seed else args.seed + epoch
            for step, batch in enumerate(make_local_loader(args, train_seed, args.train_batches), start=1):
                batch_np = _torch_batch_to_numpy(batch)
                mp = canonical_mask_positions(batch_np["labels"])
                with torch.no_grad():
                    ref = masked_logits(teacher, batch, mp, args.device, grad=False)
                cand = masked_logits(model, batch, mp, args.device, grad=True)
                loss, kl, ce = distill_loss(cand, ref, torch.as_tensor(batch_np["labels"], device=args.device), mp, args.temperature, args.hard_ce_weight)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
                opt.step()
                n = int(mp.shape[0])
                total_loss += float(loss.item()) * n
                total_kl += float(kl.item()) * n
                total_ce += float(ce.item()) * n
                masked_total += n
                print(f"[lora] epoch={epoch+1} step={step} loss={float(loss.item()):.6f} kl={float(kl.item()):.6f} ce={float(ce.item()):.4f}", flush=True)
            val = evaluate(model, teacher, args)
            row = {
                "epoch": epoch + 1,
                "train_loss": total_loss / max(masked_total, 1),
                "train_distill_kl": total_kl / max(masked_total, 1),
                "train_ce": total_ce / max(masked_total, 1),
                **val,
                "elapsed_s": time.time() - t0,
            }
            mf.write(json.dumps(row, sort_keys=True) + "\n")
            mf.flush()
            if row["val_distill_kl"] < best["val_distill_kl"]:
                best = row
                torch.save({k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}, out_dir / "lora_adapters.pt")
            print(f"[lora] epoch={epoch+1} val_kl={row['val_distill_kl']:.6f} top1={row['val_top1_agreement']:.4f}", flush=True)

    summary = {
        "artifact_kind": "esmc6b-int4-lora-recovery",
        "source_artifact": str(Path(args.artifact_dir)),
        "model_id": model_id,
        "args": vars(args),
        "quantization": qmeta,
        "lora_modules": lora_count,
        "trainable_params": sum(p.numel() for p in trainable),
        "best": best,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"[lora] wrote {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
