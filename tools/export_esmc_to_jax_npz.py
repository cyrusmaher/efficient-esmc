#!/usr/bin/env python
"""Export ESMC pretrained PyTorch weights to the JAX ESMC parameter npz format."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


ESMC_PRESETS = {
    "esmc-300m-2024-12": {
        "repo_id": "biohub/esmc-300m-2024-12",
        "weight_globs": (
            "data/weights/*.pth",
            "*.pth",
            "*.safetensors",
        ),
        "d_model": 960,
        "n_heads": 15,
        "n_layers": 30,
    },
    "esmc-600m-2024-12": {
        "repo_id": "biohub/esmc-600m-2024-12",
        "weight_globs": (
            "data/weights/*.pth",
            "*.pth",
            "*.safetensors",
        ),
        "d_model": 1152,
        "n_heads": 18,
        "n_layers": 36,
    },
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=sorted(ESMC_PRESETS), default="esmc-300m-2024-12")
    p.add_argument("--out", required=True, help="output .npz path")
    p.add_argument("--device", default="cpu")
    return p.parse_args()


def _tensor(state: dict, key: str, *, transpose: bool = False) -> np.ndarray:
    value = state[key].detach().cpu().float().numpy()
    if transpose:
        value = value.T
    return np.ascontiguousarray(value.astype(np.float32, copy=False))


def export_state(model_name: str, device: str) -> tuple[dict[str, np.ndarray], dict]:
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file

    preset = ESMC_PRESETS[model_name]
    snapshot = Path(snapshot_download(repo_id=preset["repo_id"]))
    weight_paths = []
    for pattern in preset["weight_globs"]:
        weight_paths.extend(sorted(snapshot.glob(pattern)))
    if not weight_paths:
        raise FileNotFoundError(f"no checkpoint weights found under {snapshot}")
    if len(weight_paths) != 1:
        raise RuntimeError(f"expected exactly one checkpoint file under {snapshot}, got {weight_paths}")
    weight_path = weight_paths[0]
    if weight_path.suffix == ".safetensors":
        state = load_file(str(weight_path), device=device)
    else:
        state = torch.load(weight_path, map_location=device)
    if "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    state = {
        (key[len("esmc."):] if key.startswith("esmc.") else key): value
        for key, value in state.items()
    }
    arrays: dict[str, np.ndarray] = {
        "embed": _tensor(state, "embed.weight"),
        "final_g": _tensor(state, "transformer.norm.weight"),
        "head_dense_w": _tensor(state, "sequence_head.0.weight", transpose=True),
        "head_dense_b": _tensor(state, "sequence_head.0.bias"),
        "head_norm_g": _tensor(state, "sequence_head.2.weight"),
        "head_norm_b": _tensor(state, "sequence_head.2.bias"),
        "head_out_w": _tensor(state, "sequence_head.3.weight", transpose=True),
        "head_out_b": _tensor(state, "sequence_head.3.bias"),
    }
    for i in range(preset["n_layers"]):
        prefix = f"transformer.blocks.{i}"
        out_prefix = f"layers.{i}"
        arrays[f"{out_prefix}.ln1_g"] = _tensor(state, f"{prefix}.attn.layernorm_qkv.0.weight")
        arrays[f"{out_prefix}.ln1_b"] = _tensor(state, f"{prefix}.attn.layernorm_qkv.0.bias")
        arrays[f"{out_prefix}.qkv_w"] = _tensor(
            state, f"{prefix}.attn.layernorm_qkv.1.weight", transpose=True)
        arrays[f"{out_prefix}.q_ln_g"] = _tensor(state, f"{prefix}.attn.q_ln.weight")
        arrays[f"{out_prefix}.k_ln_g"] = _tensor(state, f"{prefix}.attn.k_ln.weight")
        arrays[f"{out_prefix}.out_w"] = _tensor(
            state, f"{prefix}.attn.out_proj.weight", transpose=True)
        arrays[f"{out_prefix}.ln2_g"] = _tensor(state, f"{prefix}.ffn.0.weight")
        arrays[f"{out_prefix}.ln2_b"] = _tensor(state, f"{prefix}.ffn.0.bias")
        arrays[f"{out_prefix}.ffn1_w"] = _tensor(state, f"{prefix}.ffn.1.weight", transpose=True)
        arrays[f"{out_prefix}.ffn2_w"] = _tensor(state, f"{prefix}.ffn.3.weight", transpose=True)

    meta = {
        "source_model": model_name,
        "repo_id": preset["repo_id"],
        "weight_path": str(weight_path),
        "d_model": preset["d_model"],
        "n_heads": preset["n_heads"],
        "n_layers": preset["n_layers"],
        "format": "protein-lm-jax-esmc-flat-npz-v1",
        "tensor_count": len(arrays),
    }
    return arrays, meta


def main():
    args = parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays, meta = export_state(args.model, args.device)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, out)
    meta_path = out.with_suffix(out.suffix + ".json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[export] wrote {out} tensors={len(arrays)}")
    print(f"[export] wrote {meta_path}")


if __name__ == "__main__":
    main()
