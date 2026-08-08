"""Optional NVIDIA Transformer Engine FP8 helpers.

This module is intentionally import-safe: importing it does not require Transformer Engine.
The dependency is loaded only when a caller requests TE conversion or an FP8 context.
"""
from __future__ import annotations

import contextlib
import os
import sysconfig
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable

import torch
import torch.nn as nn


@dataclass
class TEConversionStats:
    modules: int = 0
    params: int = 0
    backend: str = "transformer_engine"

    def to_dict(self) -> dict:
        return asdict(self)


def load_transformer_engine():
    """Return (te_pytorch, DelayedScaling, Format) or raise a concise install error."""
    purelib = Path(sysconfig.get_paths().get("purelib", ""))
    cuda_root = purelib / "nvidia" / "cu13"
    cuda_include = cuda_root / "include"
    if (cuda_include / "cuda_runtime.h").exists():
        os.environ.setdefault("CUDA_HOME", str(cuda_root))
        os.environ.setdefault("NVTE_CUDA_INCLUDE_DIR", str(cuda_include))
    try:
        import transformer_engine.pytorch as te
        from transformer_engine.common.recipe import DelayedScaling, Format
    except Exception as exc:
        raise RuntimeError(
            "NVIDIA Transformer Engine with its PyTorch extension is required for "
            "precision='fp8-te'. Install a CUDA/PyTorch-compatible build, for example "
            "`pip install 'transformer_engine[pytorch]'`, or use an NGC PyTorch container. "
            f"Import failed with: {type(exc).__name__}: {exc}"
        ) from exc
    return te, DelayedScaling, Format


def make_fp8_context_factory(*, margin: int = 0, amax_history_len: int = 16,
                             amax_compute_algo: str = "max") -> Callable[[], contextlib.AbstractContextManager]:
    """Build a context factory that enables TE FP8 for converted TE modules."""
    te, DelayedScaling, Format = load_transformer_engine()
    recipe = DelayedScaling(
        margin=margin,
        fp8_format=Format.HYBRID,
        amax_history_len=amax_history_len,
        amax_compute_algo=amax_compute_algo,
    )

    def factory():
        if hasattr(te, "autocast"):
            return te.autocast(enabled=True, recipe=recipe)
        if hasattr(te, "fp8_autocast"):
            return te.fp8_autocast(enabled=True, fp8_recipe=recipe)
        raise RuntimeError("Transformer Engine exposes neither fp8_autocast nor autocast")

    return factory


def convert_linears_to_te(module: nn.Module, *, skip_roots: Iterable[str],
                          min_features: int) -> TEConversionStats:
    """Replace eligible nn.Linear children with Transformer Engine Linear modules.

    The replacement is name-preserving, so optimizer grouping and state_dict paths continue to
    refer to the same module slots. Output heads are usually skipped because their tiny vocab
    dimensions do not benefit from FP8 GEMMs and are more sensitive numerically.
    """
    te, _DelayedScaling, _Format = load_transformer_engine()
    skip_roots = tuple(skip_roots)
    stats = TEConversionStats()

    def skipped(path: str) -> bool:
        return any(path == root or path.startswith(root + ".") for root in skip_roots)

    def visit(parent: nn.Module, prefix: str = ""):
        for name, child in list(parent.named_children()):
            path = f"{prefix}.{name}" if prefix else name
            if skipped(path):
                continue
            if isinstance(child, nn.Linear):
                big_enough = min(child.in_features, child.out_features) >= min_features
                if big_enough:
                    new = te.Linear(
                        child.in_features,
                        child.out_features,
                        bias=child.bias is not None,
                        params_dtype=child.weight.dtype,
                        device=child.weight.device,
                    )
                    new.weight.data.copy_(child.weight.detach())
                    if child.bias is not None:
                        new.bias.data.copy_(child.bias.detach())
                    setattr(parent, name, new)
                    stats.modules += 1
                    stats.params += child.weight.numel()
                    if child.bias is not None:
                        stats.params += child.bias.numel()
                continue
            visit(child, path)

    visit(module)
    return stats


def skip_roots_from_csv(value: str) -> list[str]:
    return [x.strip() for x in value.split(",") if x.strip()]
