#!/usr/bin/env python
"""Smoke-load and optionally save a 4-bit Hugging Face ESMC-6B teacher.

This script intentionally writes only under quant_artifacts/ by default. It is a fit/load
smoke, not a production approval gate; run paired bf16-vs-int4 validation before using any
quantized teacher to generate distillation caches.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from distill import canonical_mask_positions, normalize_cache_batch  # noqa: E402


DEFAULT_OUT = "quant_artifacts/esmc-6b/esmc-6b-bnb-nf4-dq-bf16-smoke-20260630"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["manual-esm", "hf"], default="manual-esm",
                   help="manual-esm uses the repo/esm loader; hf uses AutoModelForMaskedLM")
    p.add_argument("--model_id", default="biohub/esmc-6b-2024-12")
    p.add_argument("--out_dir", default=DEFAULT_OUT)
    p.add_argument("--data", default="/home/cyrus/data/protein/packed/uniref90_clustered")
    p.add_argument("--loader", choices=["packed", "clustered"], default="clustered")
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--max_len", type=int, default=512)
    p.add_argument("--mask_rate", type=float, default=0.15)
    p.add_argument("--mask_strategy", choices=["mask", "bert"], default="bert")
    p.add_argument("--members_per_cluster", type=int, default=8)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--quant_type", choices=["nf4", "fp4"], default="nf4")
    p.add_argument("--skip_modules", default="sequence_head",
                   help="comma-separated module-name prefixes to leave unquantized")
    p.add_argument("--skip_suffixes", default="",
                   help="comma-separated module-name suffixes to leave unquantized")
    p.add_argument("--no_double_quant", action="store_true")
    p.add_argument("--compute_dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--attn_implementation", default="sdpa",
                   help="passed to from_pretrained when supported; use sdpa or flash_attention_2")
    p.add_argument("--device_map", default="auto")
    p.add_argument("--save", action="store_true",
                   help="save the quantized model with save_pretrained after smoke passes")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def git_status():
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO, text=True).strip())
        return {"commit": sha, "dirty": dirty}
    except Exception as exc:  # pragma: no cover - metadata best effort
        return {"error": str(exc)}


def package_versions():
    mods = ["torch", "transformers", "bitsandbytes", "accelerate", "huggingface_hub"]
    out = {}
    for name in mods:
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "unknown")
        except Exception as exc:
            out[name] = f"missing: {exc}"
    return out


def dtype_from_arg(raw: str):
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[raw]


def make_loader(args):
    if args.loader == "packed":
        from data_packed import make_packed_loader  # noqa: E402

        return make_packed_loader(
            args.data,
            batch_size=args.batch_size,
            max_len=args.max_len,
            mask_rate=args.mask_rate,
            mask_strategy=args.mask_strategy,
            seed=args.seed,
            steps=max(args.batch_size, 1),
            num_workers=0,
        )

    from data_clustered import make_clustered_loader  # noqa: E402

    coff = np.load(args.data + ".cluster_offsets.npy")
    cmem = np.load(args.data + ".cluster_members.npy")
    return make_clustered_loader(
        args.data,
        coff,
        cmem,
        batch_size=args.batch_size,
        members_per_cluster=args.members_per_cluster,
        max_len=args.max_len,
        mask_rate=args.mask_rate,
        mask_strategy=args.mask_strategy,
        seed=args.seed,
        steps=max(args.batch_size, 1),
        num_workers=0,
    )


def batch_to_model_inputs(batch: dict):
    batch_np = normalize_cache_batch({
        k: v.detach().cpu().numpy()
        for k, v in batch.items()
        if isinstance(v, torch.Tensor)
    })
    mask_positions = canonical_mask_positions(batch_np["labels"])
    if mask_positions.shape[0] == 0:
        raise RuntimeError("smoke batch has zero masked positions")

    # HF ESMC accepts token ids and an attention mask. Packed seq_id support differs across
    # library versions, so this smoke only verifies model load/logit shape. A production cache
    # path must confirm packed sequence-boundary semantics before use.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    inputs = {
        "input_ids": batch["input_ids"].to(device),
        "attention_mask": batch_np["key_padding_mask"].astype(np.int64),
    }
    inputs["attention_mask"] = torch.as_tensor(inputs["attention_mask"], device=device)
    return batch_np, mask_positions, inputs


def _resolve_snapshot(model_id: str) -> Path:
    path = Path(model_id)
    if path.exists():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=model_id))


def _set_child(module: nn.Module, name: str, child: nn.Module):
    parts = name.split(".")
    parent = module
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
    leaf = parts[-1]
    if leaf.isdigit():
        parent[int(leaf)] = child
    else:
        setattr(parent, leaf, child)


def _replace_linears_with_4bit(module: nn.Module, args) -> int:
    import bitsandbytes as bnb

    dtype = dtype_from_arg(args.compute_dtype)
    skip_prefixes = tuple(part.strip() for part in args.skip_modules.split(",") if part.strip())
    skip_suffixes = tuple(part.strip() for part in args.skip_suffixes.split(",") if part.strip())
    replacements = [
        (name, child)
        for name, child in module.named_modules()
        if isinstance(child, nn.Linear)
        and not any(name == prefix or name.startswith(prefix + ".") for prefix in skip_prefixes)
        and not any(name == suffix or name.endswith("." + suffix) for suffix in skip_suffixes)
    ]
    for name, child in replacements:
        qlinear = bnb.nn.Linear4bit(
            child.in_features,
            child.out_features,
            bias=child.bias is not None,
            compute_dtype=dtype,
            compress_statistics=not args.no_double_quant,
            quant_type=args.quant_type,
        ).to(dtype=dtype)
        _set_child(module, name, qlinear)
    return len(replacements)


def load_manual_esmc_4bit(args):
    from esm.models.esmc import ESMC
    from esm.tokenization import get_esmc_model_tokenizers
    from safetensors.torch import load_file

    target_dtype = dtype_from_arg(args.compute_dtype)
    snapshot = _resolve_snapshot(args.model_id)
    shard_paths = sorted(snapshot.glob("model-*-of-*.safetensors"))
    if not shard_paths:
        raise FileNotFoundError(f"no ESMC-6B safetensor shards under {snapshot}")

    teacher = ESMC(
        d_model=2560,
        n_heads=40,
        n_layers=80,
        tokenizer=get_esmc_model_tokenizers(),
        use_flash_attn=False,
    ).eval().to(dtype=target_dtype)
    replaced = _replace_linears_with_4bit(teacher, args)

    loaded_keys = set()
    for shard_path in shard_paths:
        raw = load_file(shard_path, device="cpu")
        state = {}
        for key, value in raw.items():
            if key.startswith("esmc."):
                key = key[len("esmc."):]
            if key.startswith("lm_head."):
                key = "sequence_head." + key[len("lm_head."):]
            if value.is_floating_point() and value.dtype != target_dtype:
                value = value.to(dtype=target_dtype)
            state[key] = value
            loaded_keys.add(key)
        teacher.load_state_dict(state, strict=False, assign=False)
        del raw, state

    expected_keys = set(teacher.state_dict().keys())
    missing = sorted(k for k in expected_keys - loaded_keys if "quant_state" not in k)
    if missing:
        preview = ", ".join(missing[:10])
        raise RuntimeError(f"ESMC-6B checkpoint did not fill {len(missing)} tensors: {preview}")

    device = "cuda" if args.device_map == "auto" else args.device_map
    teacher = teacher.to(device)
    teacher.eval()
    return teacher, {"loader": "manual-esm", "linear4bit_modules": replaced, "snapshot": str(snapshot)}


def load_hf_4bit(args):
    from transformers import AutoModelForMaskedLM, BitsAndBytesConfig

    qcfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=args.quant_type,
        bnb_4bit_compute_dtype=dtype_from_arg(args.compute_dtype),
        bnb_4bit_use_double_quant=not args.no_double_quant,
    )

    model_kwargs = {
        "device_map": args.device_map,
        "torch_dtype": dtype_from_arg(args.compute_dtype),
        "quantization_config": qcfg,
    }
    if args.attn_implementation:
        model_kwargs["attn_implementation"] = args.attn_implementation
    try:
        model = AutoModelForMaskedLM.from_pretrained(args.model_id, **model_kwargs).eval()
    except TypeError:
        model_kwargs.pop("attn_implementation", None)
        model = AutoModelForMaskedLM.from_pretrained(args.model_id, **model_kwargs).eval()
    return model, {"loader": "hf"}


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for ESMC-6B int4 smoke loading")

    out_dir = Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"{out_dir} exists and is non-empty; pass --overwrite or choose a new --out_dir")
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if args.backend == "manual-esm":
        model, backend_meta = load_manual_esmc_4bit(args)
    else:
        model, backend_meta = load_hf_4bit(args)
    load_s = time.time() - t0

    loader = make_loader(args)
    batch = next(iter(loader))
    batch_np, mask_positions, inputs = batch_to_model_inputs(batch)
    if args.backend == "manual-esm":
        seq_id = batch["seq_id"] if "seq_id" in batch else batch["key_padding_mask"]
        inputs = {
            "sequence_tokens": batch["input_ids"].to("cuda"),
            "sequence_id": seq_id.to("cuda"),
        }
    with torch.no_grad():
        out = model(**inputs)
        logits = getattr(out, "logits", None)
        if logits is None and hasattr(out, "sequence_logits"):
            logits = out.sequence_logits
        if logits is None:
            raise RuntimeError(f"model output has no logits field: {type(out)}")
        mp = torch.as_tensor(mask_positions, dtype=torch.long, device=logits.device)
        masked_logits = logits[mp[:, 0], mp[:, 1], :].float()
    if masked_logits.ndim != 2 or int(masked_logits.shape[1]) != 64:
        raise RuntimeError(f"expected masked logits shape (N,64), got {tuple(masked_logits.shape)}")
    if not bool(torch.isfinite(masked_logits).all()):
        raise RuntimeError("non-finite masked logits from int4 model")

    if torch.cuda.is_available():
        peak_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)
    else:
        peak_mib = 0.0

    metadata = {
        "artifact_kind": "esmc6b-int4-smoke",
        "model_id": args.model_id,
        "created_unix": time.time(),
        "load_s": load_s,
        "quantization": {
            "backend": "bitsandbytes",
            "loader_backend": args.backend,
            "bits": 4,
            "quant_type": args.quant_type,
            "double_quant": not args.no_double_quant,
            "compute_dtype": args.compute_dtype,
            **backend_meta,
        },
        "smoke": {
            "batch_sha256": None,
            "input_shape": list(batch_np["input_ids"].shape),
            "masked_tokens": int(mask_positions.shape[0]),
            "masked_logits_shape": list(masked_logits.shape),
            "masked_logits_mean": float(masked_logits.mean().item()),
            "masked_logits_std": float(masked_logits.std().item()),
            "peak_mem_mib": peak_mib,
        },
        "git": git_status(),
        "packages": package_versions(),
        "args": vars(args),
    }
    with open(out_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)
        f.write("\n")

    if args.save:
        if args.backend == "hf":
            model.save_pretrained(out_dir, safe_serialization=True)
        else:
            torch.save(model.state_dict(), out_dir / "model_state.pt")

    print(json.dumps(metadata, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
