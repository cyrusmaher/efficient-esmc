"""Model factory for the protein-MLM arch comparison.

One entry point, `build_model(arm, size, device)`, returns `(model, forward_fn)` where
`forward_fn(batch) -> logits (B, T, vocab)`. This lets a single training loop drive any arm
without knowing each model's idiosyncratic forward signature.

Arms:
  - "esmc"             : ESM Cambrian encoder (env `protein-esm`; `esm` is lazily imported here
                         ONLY in this branch so the factory imports cleanly in `ml`, which lacks esm).
  - "gemma-scratch"    : Gemma4-E4B architecture, random init, bidirectional MLM (Arm 2).
  - "gemma-pretrained" : Gemma4-E4B pretrained text backbone -> bidirectional MLM (Arm 3, LLM2Vec-style).

`size` selects a config:
  - "smoke" (default) : small, fast, modest GPU memory -- for tests / CI.
  - "full"            : the matched full-scale configs (ESMC 2176/34/68; Gemma4-E4B).

Config sizes (METHODS.md sec. 2):
  ESMC-arch full : d_model 2176, n_heads 34, n_layers 68  (3.91B non-emb).
  Gemma full     : E4B text backbone (hidden 2560, 42 layers, 8 heads / 2 KV, head_dim 256).
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass

import torch
import torch.nn as nn

# Make sibling src modules importable regardless of CWD.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ----------------------------------------------------------------------------------------
# Size configs
# ----------------------------------------------------------------------------------------
@dataclass
class ESMCSize:
    d_model: int
    n_heads: int
    n_layers: int
    use_flash_attn: bool = False


# ESMC configs. "smoke" = the muP-proxy d512/h8/L16 (~50M) used in METHODS sec. 6 validation;
# "full" = the matched 2176/34/68 (3.91B) on the ESMC scaling curve.
ESMC_CONFIGS = {
    "smoke": ESMCSize(d_model=512, n_heads=8, n_layers=16),
    "full": ESMCSize(d_model=2176, n_heads=34, n_layers=68),
}


def _meta_for(arm: str, size: str, model: nn.Module, extra: dict | None = None) -> dict:
    """Lightweight, JSON-serialisable description of the built model for run logs."""
    n_params = sum(p.numel() for p in model.parameters())
    meta = {"arm": arm, "size": size, "n_params": n_params}
    if extra:
        meta.update(extra)
    return meta


# ----------------------------------------------------------------------------------------
# Factory
# ----------------------------------------------------------------------------------------
def build_model(arm: str, size: str = "smoke", device: str = "cuda"):
    """Build an arm and return `(model, forward_fn, meta)`.

    forward_fn(batch) -> logits (B, T, vocab); `batch` is a dataloader dict with
    `input_ids` and `attention_mask` already moved to `device`.
    meta is a JSON-serialisable dict: {"arm","size","n_params", ...config fields...}.
    """
    if size not in ("smoke", "full"):
        raise ValueError(f"unknown size '{size}' (expected 'smoke' or 'full')")

    if arm == "esmc":
        return _build_esmc(size, device)
    if arm == "gemma-scratch":
        return _build_gemma_scratch(size, device)
    if arm == "gemma-pretrained":
        return _build_gemma_pretrained(size, device)
    raise ValueError(
        f"unknown arm '{arm}' (expected 'esmc', 'gemma-scratch', or 'gemma-pretrained')"
    )


def _build_esmc(size: str, device: str):
    # Lazy import: `esm` only exists in the protein-esm env. Importing it inside this branch
    # keeps `build_model` importable in the `ml` env (Gemma arms) which has no `esm`.
    from esm.models.esmc import ESMC
    from esm.tokenization import EsmSequenceTokenizer

    sz = ESMC_CONFIGS[size]
    net = ESMC(sz.d_model, sz.n_heads, sz.n_layers, EsmSequenceTokenizer(),
               use_flash_attn=sz.use_flash_attn).to(device)

    def forward_fn(batch):
        # ESMC uses `sequence_id` (True = real token) instead of an attention mask, and
        # returns ESMCOutput.sequence_logits of shape (B, T, 64).
        return net(sequence_tokens=batch["input_ids"],
                   sequence_id=batch["attention_mask"]).sequence_logits

    meta = _meta_for("esmc", size, net, {
        "model": "ESMC",
        "d_model": sz.d_model, "n_heads": sz.n_heads, "n_layers": sz.n_layers,
    })
    return net, forward_fn, meta


def _gemma_config(size: str):
    # Reuse models_gemma's config helpers (keeps the Gemma4 structural quirks).
    from models_gemma import gemma4_e4b_text_config, small_test_config
    return small_test_config() if size == "smoke" else gemma4_e4b_text_config()


def _build_gemma_scratch(size: str, device: str):
    from models_gemma import GemmaProteinMLM
    config = _gemma_config(size)
    model = GemmaProteinMLM.from_scratch(config).to(device)

    def forward_fn(batch):
        return model(batch["input_ids"], batch["attention_mask"])

    meta = _meta_for("gemma-scratch", size, model, {
        "model": "Gemma4TextModel (scratch)",
        "hidden_size": config.hidden_size,
        "num_hidden_layers": config.num_hidden_layers,
        "num_attention_heads": config.num_attention_heads,
        "num_key_value_heads": config.num_key_value_heads,
        "head_dim": config.head_dim,
        "is_causal": config.is_causal,
    })
    return model, forward_fn, meta


def _build_gemma_pretrained(size: str, device: str):
    from models_gemma import (GemmaProteinMLM, gemma4_e4b_text_config,
                              HF_E4B_REPO)
    if size == "smoke":
        # Validate the converted-encoder path WITHOUT the ~8GB E4B download: build a small
        # body through the same constructor + I/O-swap (`_init_io`) used by from_pretrained.
        # The body weights are random here (no real E4B), but the conversion plumbing
        # (bidirectional masks, protein embedding + MLM head swap) is identical.
        from models_gemma import small_test_config
        config = small_test_config()
        model = GemmaProteinMLM.from_scratch(config).to(device)
        model_name = "Gemma4TextModel (pretrained-path, smoke: random body)"
        cfg = config
    else:
        # Full scale: load the real released E4B text backbone and convert it.
        model = GemmaProteinMLM.from_pretrained(HF_E4B_REPO).to(device)
        model_name = f"Gemma4TextModel (pretrained {HF_E4B_REPO})"
        cfg = model.config

    def forward_fn(batch):
        return model(batch["input_ids"], batch["attention_mask"])

    meta = _meta_for("gemma-pretrained", size, model, {
        "model": model_name,
        "hidden_size": cfg.hidden_size,
        "num_hidden_layers": cfg.num_hidden_layers,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "head_dim": cfg.head_dim,
        "is_causal": cfg.is_causal,
    })
    return model, forward_fn, meta
