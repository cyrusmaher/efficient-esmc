#!/usr/bin/env python
"""Train a tiny logit calibrator from int4 ESMC-6B logits to bf16 ESMC-6B logits.

This is the first recovery-distillation probe. It does not update the 6B quantized weights;
it learns a 64x64 affine map over masked-token logits and reports whether that is enough
before moving to heavier QLoRA-style adapter training.
"""
from __future__ import annotations

import argparse
import json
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

from validate_esmc6b_int4 import (  # noqa: E402
    DEFAULT_ARTIFACT,
    _artifact_model_id,
    _batch_metrics,
    _bf16_args,
    _int4_args,
    _loader_args,
    _masked_logits,
    _summarize,
)
from cache_esmc6b_teacher_logits import (  # noqa: E402
    _torch_batch_to_numpy,
    canonical_mask_positions,
    load_teacher,
    make_loader,
)
from quantize_esmc6b_int4 import load_manual_esmc_4bit  # noqa: E402


DEFAULT_OUT = "quant_artifacts/esmc-6b/esmc-6b-bnb-nf4-dq-bf16-logit-calibrator-20260630"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--artifact_dir", default=DEFAULT_ARTIFACT)
    p.add_argument("--model_id", default="")
    p.add_argument("--out_dir", default=DEFAULT_OUT)
    p.add_argument("--data", default="/home/cyrus/data/protein/packed/uniref90_clustered")
    p.add_argument("--loader", choices=["packed", "clustered"], default="clustered")
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--train_batches", type=int, default=16)
    p.add_argument("--val_batches", type=int, default=4)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max_len", type=int, default=512)
    p.add_argument("--mask_rate", type=float, default=0.15)
    p.add_argument("--mask_strategy", choices=["mask", "bert"], default="bert")
    p.add_argument("--members_per_cluster", type=int, default=8)
    p.add_argument("--min_members", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--val_seed", type=int, default=456)
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--quant_type", choices=["nf4", "fp4"], default="nf4")
    p.add_argument("--no_double_quant", action="store_true")
    p.add_argument("--compute_dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


class LogitCalibrator(nn.Module):
    def __init__(self, vocab_size: int = 64):
        super().__init__()
        self.linear = nn.Linear(vocab_size, vocab_size)
        with torch.no_grad():
            self.linear.weight.copy_(torch.eye(vocab_size))
            self.linear.bias.zero_()

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return self.linear(logits.float())


def _make_loader(args, seed: int, batches: int):
    local = argparse.Namespace(**vars(args))
    local.seed = seed
    local.batches = batches
    return make_loader(_loader_args(local))


def _kl_loss(ref: torch.Tensor, cand: torch.Tensor, temperature: float) -> torch.Tensor:
    t = float(temperature)
    ref_logp = F.log_softmax(ref.float() / t, dim=-1)
    cand_logp = F.log_softmax(cand.float() / t, dim=-1)
    return (t * t) * F.kl_div(cand_logp, ref_logp.exp(), reduction="batchmean")


def _run_eval(calibrator, bf16, int4, args, batches: int, seed: int) -> dict:
    arrays: dict[str, list] = {
        "kl_ref_int4_t": [],
        "kl_int4_ref_t": [],
        "js_t": [],
        "ce_delta": [],
        "entropy_delta": [],
        "top1_match": [],
        "top5_match": [],
        "centered_abs": [],
    }
    masked = 0
    loader = _make_loader(args, seed, batches)
    for batch in loader:
        batch_np = _torch_batch_to_numpy(batch)
        mask_positions = canonical_mask_positions(batch_np["labels"])
        ref = _masked_logits(bf16, batch, mask_positions, args.device)
        raw = _masked_logits(int4, batch, mask_positions, args.device)
        cand = calibrator(raw)
        metrics = _batch_metrics(
            ref,
            cand,
            torch.as_tensor(batch_np["labels"], device=args.device),
            mask_positions,
            args.temperature,
        )
        for key, value in metrics.items():
            arrays[key].append(value)
        masked += int(mask_positions.shape[0])
    merged = {key: torch.as_tensor(__import__("numpy").concatenate(value)) for key, value in arrays.items()}
    return {
        "masked_tokens": masked,
        "kl_ref_int4_t": _summarize(merged["kl_ref_int4_t"].numpy()),
        "js_t": _summarize(merged["js_t"].numpy()),
        "ce_delta": _summarize(merged["ce_delta"].numpy()),
        "entropy_delta_abs": _summarize(merged["entropy_delta"].abs().numpy()),
        "top1_agreement": float(merged["top1_match"].float().mean().item()),
        "top5_overlap": float(merged["top5_match"].float().mean().item()),
    }


def main():
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is required for ESMC-6B calibrator training")
    out_dir = Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"{out_dir} exists and is non-empty; pass --overwrite or choose a new --out_dir")
    out_dir.mkdir(parents=True, exist_ok=True)

    model_id = _artifact_model_id(args)
    int4, int4_meta = load_manual_esmc_4bit(_int4_args(args, model_id))
    bf16 = load_teacher(_bf16_args(args))
    calibrator = LogitCalibrator().to(args.device)
    opt = torch.optim.AdamW(calibrator.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    metrics_path = out_dir / "metrics.jsonl"
    best = None
    t0 = time.time()
    with metrics_path.open("w") as mf:
        for epoch in range(args.epochs):
            loader = _make_loader(args, args.seed + epoch, args.train_batches)
            total_loss = 0.0
            total_masked = 0
            for step, batch in enumerate(loader, start=1):
                batch_np = _torch_batch_to_numpy(batch)
                mask_positions = canonical_mask_positions(batch_np["labels"])
                with torch.no_grad():
                    ref = _masked_logits(bf16, batch, mask_positions, args.device)
                    raw = _masked_logits(int4, batch, mask_positions, args.device)
                cand = calibrator(raw)
                loss = _kl_loss(ref, cand, args.temperature)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total_loss += float(loss.item()) * int(mask_positions.shape[0])
                total_masked += int(mask_positions.shape[0])
                if step == 1 or step % 8 == 0:
                    print(f"[calib] epoch={epoch + 1} step={step} loss={float(loss.item()):.6f}", flush=True)

            val = _run_eval(calibrator, bf16, int4, args, args.val_batches, args.val_seed)
            row = {
                "epoch": epoch + 1,
                "train_loss": total_loss / max(total_masked, 1),
                "train_masked_tokens": total_masked,
                "val": val,
                "elapsed_s": time.time() - t0,
            }
            mf.write(json.dumps(row, sort_keys=True) + "\n")
            mf.flush()
            print(
                f"[calib] epoch={epoch + 1} val_kl={val['kl_ref_int4_t']['mean']:.6f} "
                f"top1={val['top1_agreement']:.4f} ce_delta={val['ce_delta']['mean']:.6f}",
                flush=True,
            )
            if best is None or val["kl_ref_int4_t"]["mean"] < best["val"]["kl_ref_int4_t"]["mean"]:
                best = row
                torch.save(calibrator.state_dict(), out_dir / "calibrator.pt")

    summary = {
        "artifact_kind": "esmc6b-int4-logit-calibrator",
        "source_artifact": str(Path(args.artifact_dir)),
        "model_id": model_id,
        "created_unix": time.time(),
        "args": vars(args),
        "quantization": int4_meta,
        "best": best,
        "payload": "calibrator.pt",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"[calib] wrote {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
