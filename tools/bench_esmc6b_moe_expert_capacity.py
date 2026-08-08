#!/usr/bin/env python3
"""Benchmark how many perturbed ESMC-6B experts can run simultaneously.

This utility builds multiple independent expert copies from the same pretrained
checkpoint and measures memory/throughput at a fixed inference setup.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch

VOCAB_SIZE_CANDIDATES = (
    "embed",
    "embed.weight",
    "sequence_embedding",
    "token_embedding",
    "embedding",
    "word_embedding",
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--expert_counts", default="1,2,4,6,8")
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--mask-rate", type=float, default=0.15)
    p.add_argument("--perturb-factor", type=float, default=0.0)
    p.add_argument("--perturb-mode", choices=["none", "fresh_init", "param_std_normal", "param_std_uniform"],
                   default="param_std_normal")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--teacher-precision", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--device", default="cuda")
    p.add_argument("--use-flash-attn", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--json-out", default="")
    p.add_argument("--stop-on-fail", action="store_true")
    p.add_argument("--vocab-size", type=int, default=None,
                   help="override token range for synthetic input generation")
    return p.parse_args()


def _parse_int_list(raw: str) -> list[int]:
    vals = [int(v.strip()) for v in raw.split(",") if v.strip()]
    if not vals:
        raise SystemExit("--expert_counts must include at least one integer")
    if any(v < 1 for v in vals):
        raise SystemExit("--expert_counts values must be >= 1")
    return vals


def _load_base_state(precision: str, use_flash_attn: bool, device: str):
    from cache_esmc6b_teacher_logits import load_teacher

    args = SimpleNamespace(
        teacher_model="esmc_6b",
        teacher_precision=precision,
        use_flash_attn=use_flash_attn,
        device=device,
    )
    teacher = load_teacher(args).to("cpu")
    return {
        k: v.detach().cpu().contiguous()
        for k, v in teacher.state_dict().items()
    }

def _infer_vocab_size(base_state: dict[str, torch.Tensor], override: int | None) -> int:
    if override is not None and override > 0:
        return int(override)
    for key in VOCAB_SIZE_CANDIDATES:
        if key in base_state and base_state[key].ndim >= 2:
            return int(base_state[key].shape[0])
    for name, tensor in base_state.items():
        short = name.split(".")[-1]
        if short in {"weight", "embed", "embed.weight", "sequence_head.3.weight"}:
            if tensor.ndim >= 2:
                return int(tensor.shape[0])
        if name.endswith("_w") and tensor.ndim >= 2:
            return int(tensor.shape[0])
    raise SystemExit("could not infer a vocabulary size for synthetic input generation")


def _make_empty_model(device: str, use_flash_attn: bool):
    from accelerate import init_empty_weights
    from esm.models.esmc import ESMC
    from esm.tokenization import get_esmc_model_tokenizers

    with init_empty_weights():
        model = ESMC(
            d_model=2560,
            n_heads=40,
            n_layers=80,
            tokenizer=get_esmc_model_tokenizers(),
            use_flash_attn=use_flash_attn,
        ).eval()
    return model.to_empty(device=device)


def _weight_param(name: str) -> bool:
    return name == "embed" or name.endswith("_w") or name in {"embed.weight", "head.weight", "sequence_head.3.weight"}


def _fresh_init_state(seed: int, use_flash_attn: bool) -> dict[str, torch.Tensor]:
    from esm.models.esmc import ESMC
    from esm.tokenization import get_esmc_model_tokenizers

    torch.manual_seed(seed)
    model = ESMC(
        d_model=2560,
        n_heads=40,
        n_layers=80,
        tokenizer=get_esmc_model_tokenizers(),
        use_flash_attn=use_flash_attn,
    ).eval()
    return {
        k: v.detach().cpu().contiguous().to(dtype=torch.float32)
        for k, v in model.state_dict().items()
    }


def _build_expert(base_state: dict[str, torch.Tensor], idx: int, args) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(args.seed + idx * 101 + 7)
    fresh_state = (
        _fresh_init_state(args.seed + idx * 101 + 997, args.use_flash_attn)
        if args.perturb_mode == "fresh_init"
        else None
    )
    out = {}
    for name, tensor in base_state.items():
        if not _weight_param(name) or not torch.is_floating_point(tensor):
            out[name] = tensor
            continue
        if args.perturb_factor <= 0 or args.perturb_mode == "none":
            out[name] = tensor
            continue
        if args.perturb_mode == "fresh_init":
            if fresh_state is None:
                raise RuntimeError("fresh_state unavailable")
            delta = (fresh_state[name].to(dtype=tensor.dtype) - tensor) * args.perturb_factor
        elif args.perturb_mode == "param_std_normal":
            scale = float(tensor.float().std(unbiased=False).item())
            delta = torch.empty_like(tensor, dtype=torch.float32).normal_(0.0, scale, generator=gen)
            delta = (delta * args.perturb_factor).to(dtype=tensor.dtype)
        else:  # param_std_uniform
            scale = float(tensor.float().std(unbiased=False).item())
            delta = torch.empty_like(tensor, dtype=torch.float32).uniform_(
                -scale, scale, generator=gen
            )
            delta = (delta * args.perturb_factor).to(dtype=tensor.dtype)
        out[name] = tensor + delta
    return out


def _make_batch(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    mask_rate: float,
    seed: int,
    device: str,
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    input_ids = torch.randint(0, max(vocab_size, 2), (batch_size, seq_len), generator=gen, dtype=torch.long)
    labels = torch.full((batch_size, seq_len), -100, dtype=torch.long)

    n_tokens = batch_size * seq_len
    n_mask = max(1, int(n_tokens * mask_rate))
    positions = torch.randperm(n_tokens, generator=gen)[:n_mask]
    rows = (positions // seq_len).long()
    cols = (positions % seq_len).long()
    labels[rows, cols] = input_ids[rows, cols]

    return {
        "input_ids": input_ids.to(device),
        "labels": labels.to(device),
        "key_padding_mask": torch.zeros_like(input_ids, dtype=torch.bool, device=device),
        "sequence_id": torch.zeros_like(input_ids, dtype=torch.long, device=device),
    }


def _measure_count(count: int, base_state: dict[str, torch.Tensor], args) -> dict:
    is_cuda = args.device.startswith("cuda")
    if is_cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

    experts: list[torch.nn.Module] = []
    created = time.time()
    try:
        for i in range(count):
            expert = _make_empty_model(args.device, args.use_flash_attn)
            state = _build_expert(base_state, i, args)
            expert.load_state_dict(state, strict=True, assign=True)
            experts.append(expert.to(args.device))
            del state
            if is_cuda:
                torch.cuda.synchronize()
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            for e in experts:
                del e
            if is_cuda:
                torch.cuda.empty_cache()
            return {
                "expert_count": count,
                "status": "oom",
                "phase": "build",
                "error": str(exc).splitlines()[0],
                "create_seconds": time.time() - created,
                "build_mem_mib": None,
                "peak_mem_mib": None,
            }
        raise
    build_mem = None if not is_cuda else torch.cuda.max_memory_allocated() / 1024 / 1024

    device_type = "cuda" if is_cuda else "cpu"
    total_steps = 0
    elapsed = 0.0
    total_real = 0
    total_masked = 0
    step_times = []
    try:
        with torch.no_grad(), torch.autocast(device_type=device_type, dtype=torch.bfloat16):
            batch = _make_batch(
                args.batch_size,
                args.seq_len,
                args.vocab_size_in,
                args.mask_rate,
                args.seed,
                args.device,
            )
            mask_positions = torch.nonzero(batch["labels"] != -100)
            if mask_positions.numel() == 0:
                for e in experts:
                    del e
                if is_cuda:
                    torch.cuda.empty_cache()
                return {
                    "expert_count": count,
                    "status": "error",
                    "phase": "input",
                    "error": "empty mask",
                    "create_seconds": time.time() - created,
                    "build_mem_mib": build_mem,
                    "peak_mem_mib": None,
                }
            for step in range(max(args.warmup + args.steps, 0)):
                t0 = time.time()
                accum = None
                for model in experts:
                    out = model(
                        sequence_tokens=batch["input_ids"],
                        sequence_id=batch["sequence_id"],
                    )
                    masked_logits = out.sequence_logits[mask_positions[:, 0], mask_positions[:, 1], :]
                    accum = masked_logits.float() if accum is None else accum + masked_logits.float()
                _ = accum
                if is_cuda:
                    torch.cuda.synchronize()
                dt = time.time() - t0
                if step >= args.warmup:
                    step_times.append(dt)
                    total_real += int(batch["key_padding_mask"].numel())
                    total_masked += int(mask_positions.shape[0])
        total_steps = len(step_times)
        elapsed = sum(step_times)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            for e in experts:
                del e
            if is_cuda:
                torch.cuda.empty_cache()
            return {
                "expert_count": count,
                "status": "oom",
                "phase": "inference",
                "error": str(exc).splitlines()[0],
                "create_seconds": time.time() - created,
                "build_mem_mib": build_mem,
                "peak_mem_mib": None,
            }
        raise

    results = {
        "expert_count": count,
        "status": "ok",
        "steps_measured": total_steps,
        "create_seconds": time.time() - created,
        "step_ms_median": sorted(step_times)[len(step_times) // 2] * 1000.0,
        "step_ms_mean": (elapsed / len(step_times)) * 1000.0 if step_times else 0.0,
        "step_ms_p95": sorted(step_times)[int(0.95 * (len(step_times) - 1))] * 1000.0 if step_times else 0.0,
        "real_tokens": total_real,
        "masked_tokens": total_masked,
        "real_tokens_per_s": (total_real / elapsed) if elapsed > 0 else 0.0,
        "masked_tokens_per_s": (total_masked / elapsed) if elapsed > 0 else 0.0,
        "build_mem_mib": None if not is_cuda else build_mem,
        "peak_mem_mib": None if not is_cuda else torch.cuda.max_memory_allocated() / 1024 / 1024,
    }

    for e in experts:
        del e
    if is_cuda:
        torch.cuda.empty_cache()
    return results


def main():
    args = parse_args()
    if args.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is required with --device cuda")
        torch.backends.cuda.matmul.allow_tf32 = True

    counts = _parse_int_list(args.expert_counts)
    base_state = _load_base_state(args.teacher_precision, args.use_flash_attn, "cpu")
    args.vocab_size_in = _infer_vocab_size(base_state, args.vocab_size)
    outputs = []

    for count in sorted(set(counts)):
        row = _measure_count(count, base_state, args)
        outputs.append(row)
        print(json.dumps(row))
        if row["status"] in {"oom", "error"} and args.stop_on_fail:
            break

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump({"args": vars(args), "results": outputs}, f, indent=2, sort_keys=True)
            f.write("\n")


if __name__ == "__main__":
    main()
