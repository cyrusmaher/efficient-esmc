#!/usr/bin/env python
"""Paired bf16-vs-int4 ESMC-6B masked-logit validation.

This is the gate before using the int4 teacher for cache generation or deciding whether
quantization-recovery training is needed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
TOOLS = os.path.join(REPO, "tools")
for path in (SRC, TOOLS):
    if path not in sys.path:
        sys.path.insert(0, path)

from distill import batch_sha256_np, canonical_mask_positions  # noqa: E402
from cache_esmc6b_teacher_logits import (  # noqa: E402
    _teacher_sequence_id,
    _torch_batch_to_numpy,
    load_teacher,
    make_loader,
)
from quantize_esmc6b_int4 import load_manual_esmc_4bit  # noqa: E402


DEFAULT_ARTIFACT = "quant_artifacts/esmc-6b/esmc-6b-bnb-nf4-dq-bf16-20260630-manual"
DEFAULT_REPORT = "quant_artifacts/esmc-6b/validation-bf16-vs-int4-20260630.json"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--artifact_dir", default=DEFAULT_ARTIFACT)
    p.add_argument("--model_id", default="")
    p.add_argument("--report", default=DEFAULT_REPORT)
    p.add_argument("--data", default="/home/cyrus/data/protein/packed/uniref90_clustered")
    p.add_argument("--loader", choices=["packed", "clustered"], default="clustered")
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--batches", type=int, default=8)
    p.add_argument("--max_len", type=int, default=512)
    p.add_argument("--mask_rate", type=float, default=0.15)
    p.add_argument("--mask_strategy", choices=["mask", "bert"], default="bert")
    p.add_argument("--members_per_cluster", type=int, default=8)
    p.add_argument("--min_members", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--quant_type", choices=["nf4", "fp4"], default="nf4")
    p.add_argument("--skip_modules", default="")
    p.add_argument("--skip_suffixes", default="")
    p.add_argument("--no_double_quant", action="store_true")
    p.add_argument("--compute_dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    return p.parse_args()


def _artifact_model_id(args) -> str:
    if args.model_id:
        return args.model_id
    meta_path = Path(args.artifact_dir) / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"{meta_path} missing; pass --model_id explicitly")
    meta = json.loads(meta_path.read_text())
    return str(meta["quantization"].get("snapshot") or meta["model_id"])


def _artifact_skip_modules(args) -> str:
    if getattr(args, "skip_modules", ""):
        return args.skip_modules
    meta_path = Path(args.artifact_dir) / "metadata.json"
    if not meta_path.exists():
        return ""
    meta = json.loads(meta_path.read_text())
    return str((meta.get("args") or {}).get("skip_modules") or "")


def _artifact_skip_suffixes(args) -> str:
    if getattr(args, "skip_suffixes", ""):
        return args.skip_suffixes
    meta_path = Path(args.artifact_dir) / "metadata.json"
    if not meta_path.exists():
        return ""
    meta = json.loads(meta_path.read_text())
    return str((meta.get("args") or {}).get("skip_suffixes") or "")


def _artifact_arg(args, name: str, default):
    value = getattr(args, name, default)
    if value != default:
        return value
    meta_path = Path(args.artifact_dir) / "metadata.json"
    if not meta_path.exists():
        return value
    meta = json.loads(meta_path.read_text())
    return (meta.get("args") or {}).get(name, value)


def _loader_args(args):
    return SimpleNamespace(
        data=args.data,
        loader=args.loader,
        batch_size=args.batch_size,
        max_len=args.max_len,
        mask_rate=args.mask_rate,
        mask_strategy=args.mask_strategy,
        members_per_cluster=args.members_per_cluster,
        min_members=args.min_members,
        num_workers=args.num_workers,
        seed=args.seed,
        batches=args.batches,
    )


def _bf16_args(args):
    return SimpleNamespace(
        teacher_model="esmc_6b",
        teacher_precision="bf16",
        use_flash_attn=False,
        device=args.device,
    )


def _int4_args(args, model_id: str):
    return SimpleNamespace(
        model_id=model_id,
        compute_dtype=_artifact_arg(args, "compute_dtype", "bf16"),
        quant_type=_artifact_arg(args, "quant_type", "nf4"),
        no_double_quant=bool(_artifact_arg(args, "no_double_quant", False)),
        skip_modules=_artifact_skip_modules(args),
        skip_suffixes=_artifact_skip_suffixes(args),
        device_map=args.device,
    )


def _masked_logits(model, batch, mask_positions, device: str):
    batch_gpu = {
        k: v.to(device, non_blocking=True)
        for k, v in batch.items()
        if isinstance(v, torch.Tensor)
    }
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = model(
            sequence_tokens=batch_gpu["input_ids"],
            sequence_id=_teacher_sequence_id(batch_gpu),
        )
        logits = out.sequence_logits
        mp = torch.as_tensor(mask_positions, dtype=torch.long, device=device)
        return logits[mp[:, 0], mp[:, 1], :].float()


def _batch_metrics(ref, cand, labels, mask_positions, temperature: float):
    target = labels[mask_positions[:, 0], mask_positions[:, 1]].to(ref.device).long()
    t = float(temperature)
    ref_lp_t = F.log_softmax(ref / t, dim=-1)
    cand_lp_t = F.log_softmax(cand / t, dim=-1)
    ref_p_t = ref_lp_t.exp()
    cand_p_t = cand_lp_t.exp()
    kl_ref_cand = (ref_p_t * (ref_lp_t - cand_lp_t)).sum(dim=-1)
    kl_cand_ref = (cand_p_t * (cand_lp_t - ref_lp_t)).sum(dim=-1)
    mix_p = 0.5 * (ref_p_t + cand_p_t)
    mix_lp = torch.log(mix_p.clamp_min(1e-30))
    js = 0.5 * (
        (ref_p_t * (ref_lp_t - mix_lp)).sum(dim=-1)
        + (cand_p_t * (cand_lp_t - mix_lp)).sum(dim=-1)
    )
    ref_ce = F.cross_entropy(ref, target, reduction="none")
    cand_ce = F.cross_entropy(cand, target, reduction="none")
    ref_lp = F.log_softmax(ref, dim=-1)
    cand_lp = F.log_softmax(cand, dim=-1)
    entropy_delta = (-(cand_lp.exp() * cand_lp).sum(dim=-1)) - (-(ref_lp.exp() * ref_lp).sum(dim=-1))
    centered_abs = ((ref - ref.mean(dim=-1, keepdim=True)) - (cand - cand.mean(dim=-1, keepdim=True))).abs()
    return {
        "kl_ref_int4_t": kl_ref_cand.detach().cpu().numpy(),
        "kl_int4_ref_t": kl_cand_ref.detach().cpu().numpy(),
        "js_t": js.detach().cpu().numpy(),
        "ref_ce": ref_ce.detach().cpu().numpy(),
        "cand_ce": cand_ce.detach().cpu().numpy(),
        "ce_delta": (cand_ce - ref_ce).detach().cpu().numpy(),
        "entropy_delta": entropy_delta.detach().cpu().numpy(),
        "top1_match": (ref.argmax(dim=-1) == cand.argmax(dim=-1)).float().detach().cpu().numpy(),
        "top5_match": torch.tensor(
            [bool(set(r.tolist()) & set(c.tolist())) for r, c in zip(ref.topk(5, dim=-1).indices, cand.topk(5, dim=-1).indices)],
            dtype=torch.float32,
        ).numpy(),
        "centered_abs": centered_abs.detach().flatten().cpu().numpy(),
    }


def _summarize(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {"mean": math.nan, "p50": math.nan, "p95": math.nan, "p99": math.nan, "max": math.nan}
    return {
        "mean": float(values.mean()),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(values.max()),
    }


def main():
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is required for paired ESMC-6B validation")
    if args.batches < 1:
        raise SystemExit("--batches must be >= 1")

    model_id = _artifact_model_id(args)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    loader = make_loader(_loader_args(args))
    int4, int4_meta = load_manual_esmc_4bit(_int4_args(args, model_id))
    bf16 = load_teacher(_bf16_args(args))

    arrays: dict[str, list[np.ndarray]] = {
        "kl_ref_int4_t": [],
        "kl_int4_ref_t": [],
        "js_t": [],
        "ce_delta": [],
        "ref_ce": [],
        "cand_ce": [],
        "entropy_delta": [],
        "top1_match": [],
        "top5_match": [],
        "centered_abs": [],
    }
    batch_rows = []
    t0 = time.time()
    for batch_idx, batch in zip(range(args.batches), loader):
        batch_np = _torch_batch_to_numpy(batch)
        mask_positions = canonical_mask_positions(batch_np["labels"])
        if mask_positions.shape[0] == 0:
            raise RuntimeError(f"batch {batch_idx} has zero masked positions")
        ref = _masked_logits(bf16, batch, mask_positions, args.device)
        cand = _masked_logits(int4, batch, mask_positions, args.device)
        if ref.shape != cand.shape or ref.shape[-1] != 64:
            raise RuntimeError(f"logit shape mismatch: bf16={tuple(ref.shape)} int4={tuple(cand.shape)}")
        if not bool(torch.isfinite(ref).all() and torch.isfinite(cand).all()):
            raise RuntimeError(f"non-finite logits at batch {batch_idx}")
        metrics = _batch_metrics(
            ref,
            cand,
            torch.as_tensor(batch_np["labels"], device=args.device),
            mask_positions,
            args.temperature,
        )
        for key, value in metrics.items():
            arrays[key].append(value)
        batch_rows.append({
            "batch_idx": batch_idx,
            "batch_sha256": batch_sha256_np(batch_np),
            "masked_tokens": int(mask_positions.shape[0]),
            "real_tokens": int(batch_np["key_padding_mask"].sum()),
            "kl_ref_int4_t_mean": float(metrics["kl_ref_int4_t"].mean()),
            "top1_match_mean": float(metrics["top1_match"].mean()),
        })
        print(
            f"[validate] batch={batch_idx + 1}/{args.batches} "
            f"masked={mask_positions.shape[0]} "
            f"kl_t{args.temperature:g}={metrics['kl_ref_int4_t'].mean():.6f} "
            f"top1={metrics['top1_match'].mean():.4f}",
            flush=True,
        )

    merged = {key: np.concatenate(value) for key, value in arrays.items()}
    summary = {
        "artifact_dir": str(Path(args.artifact_dir)),
        "model_id": model_id,
        "created_unix": time.time(),
        "elapsed_s": time.time() - t0,
        "batches": args.batches,
        "masked_tokens": int(sum(row["masked_tokens"] for row in batch_rows)),
        "loader_config": {
            "loader": args.loader,
            "data": args.data,
            "batch_size": args.batch_size,
            "max_len": args.max_len,
            "mask_rate": args.mask_rate,
            "mask_strategy": args.mask_strategy,
            "members_per_cluster": args.members_per_cluster,
            "seed": args.seed,
        },
        "quantization": {
            "backend": "bitsandbytes",
            "loader": int4_meta["loader"],
            "quant_type": args.quant_type,
            "double_quant": not args.no_double_quant,
            "compute_dtype": args.compute_dtype,
            "linear4bit_modules": int4_meta["linear4bit_modules"],
        },
        "metrics": {
            "kl_ref_int4_t": _summarize(merged["kl_ref_int4_t"]),
            "kl_int4_ref_t": _summarize(merged["kl_int4_ref_t"]),
            "js_t": _summarize(merged["js_t"]),
            "ce_delta": _summarize(merged["ce_delta"]),
            "ref_ce": _summarize(merged["ref_ce"]),
            "cand_ce": _summarize(merged["cand_ce"]),
            "entropy_delta": _summarize(np.abs(merged["entropy_delta"])),
            "centered_abs_logit": _summarize(merged["centered_abs"]),
            "top1_agreement": float(merged["top1_match"].mean()),
            "top5_overlap": float(merged["top5_match"].mean()),
        },
        "thresholds": {
            "kl_ref_int4_t_mean_max": 0.01,
            "kl_ref_int4_t_p95_max": 0.05,
            "kl_ref_int4_t_p99_max": 0.10,
            "js_t_mean_max": 0.003,
            "top1_agreement_min": 0.97,
            "top5_overlap_min": 0.995,
            "ce_delta_mean_abs_max": 0.01,
            "entropy_delta_abs_mean_max": 0.02,
        },
        "batches_detail": batch_rows,
    }
    m = summary["metrics"]
    th = summary["thresholds"]
    summary["passed"] = bool(
        m["kl_ref_int4_t"]["mean"] <= th["kl_ref_int4_t_mean_max"]
        and m["kl_ref_int4_t"]["p95"] <= th["kl_ref_int4_t_p95_max"]
        and m["kl_ref_int4_t"]["p99"] <= th["kl_ref_int4_t_p99_max"]
        and m["js_t"]["mean"] <= th["js_t_mean_max"]
        and m["top1_agreement"] >= th["top1_agreement_min"]
        and m["top5_overlap"] >= th["top5_overlap_min"]
        and abs(m["ce_delta"]["mean"]) <= th["ce_delta_mean_abs_max"]
        and m["entropy_delta"]["mean"] <= th["entropy_delta_abs_mean_max"]
    )
    report_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary["metrics"], indent=2, sort_keys=True), flush=True)
    print(f"[validate] passed={summary['passed']} report={report_path}", flush=True)


if __name__ == "__main__":
    main()
