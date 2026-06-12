"""Model factory for the protein-MLM arch comparison.

One entry point, `build_model(arm, size, device)`, returns `(model, forward_fn)` where
`forward_fn(batch) -> logits (B, T, vocab)`. This lets a single training loop drive any arm
without knowing each model's idiosyncratic forward signature.

Arms (design locked 2026-06-12; base = Gemma 4, anchored at E2B ~2B):
  - "esmc"             : ESM Cambrian encoder (env `protein-esm`; `esm` is lazily imported here
                         ONLY in this branch so the factory imports cleanly in `ml`, which lacks esm).
  - "gemma-scratch"    : Gemma4-E2B architecture, random init, bidirectional MLM (Arm 2).
  - "gemma-pretrained" : Gemma4-E2B pretrained text backbone -> bidirectional MLM (Arm 3, LLM2Vec-style,
                         body-transfer from `google/gemma-4-E2B`).

`size` selects a PARAMETER-MATCHED config tier (matched on NON-embedding params; see below):
  - "matched-small" (default) : fast harness check. ESMC d512/h8/L16 = 54.872M non-emb (muP proxy);
                                Gemma-scratch param-matched to it (+0.01%).
  - "matched-e2b"             : the real scale. ESMC d1728/h27/L54 = 1.94B; Gemma uses the real
                                E2B text config; Arm 3 = from_pretrained("google/gemma-4-E2B").

Non-embedding = total params minus (token embedding `body.embed_tokens`, per-layer/PLE embedding
`body.embed_tokens_per_layer`, and the MLM head `mlm_head`). The 64-token protein vocab makes
ESMC's embedding negligible (total ~= non-emb), so matching is on the Gemma BODY.

PARAMETER-MATCHED small configs ("matched-small"):
  Anchor = ESMC small (d_model 512, n_heads 8, n_layers 16) -> 54.872M NON-EMBEDDING params
  (total 54.905M; ESMC's vocab-64 embedding is 0.033M, negligible). This is ESMC's muP proxy.

  Matched Gemma-scratch = a small Gemma4 text backbone KEEPING the E2B structural quirks
  (GQA 8 heads / 1 KV = MQA, head_dim 256, sliding+full interleave, PLE):
      hidden_size=576, intermediate_size=2304, num_hidden_layers=7,
      num_attention_heads=8, num_key_value_heads=1, head_dim=256, sliding_window=512.
  NON-EMBEDDING params = 54.879M, where non-emb = total(55.068M) minus the token embedding
  (0.037M), the Per-Layer-Embeddings `embed_tokens_per_layer` (0.115M), and the MLM head
  (0.037M). That is 54.879M vs ESMC's 54.872M -> +0.01% (essentially exact; well within +-5%).
  Chosen by a grid search over (hidden, intermediate, layers) instantiating
  GemmaProteinMLM.from_scratch and counting non-emb params (this config was the closest match).

PARAMETER-MATCHED real-scale configs ("matched-e2b", set up but NOT run in the harness check):
  ESMC-arch : d_model 1728, n_heads 27, n_layers 54 -> 1.94B (METHODS.md sec. 2 scaling curve:
              head_dim 64, d_model/n_layers = 32). Matches Gemma4-E2B's ~1.877B body.
  Gemma     : the real released E2B text config -- 35 layers, hidden 1536, intermediate 6144,
              8 attention heads, 1 KV head (MQA), head_dim 256, sliding_window 512. Arm 2 random
              init; Arm 3 `from_pretrained("google/gemma-4-E2B")` (body-transfer; PLE re-init).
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


# ESMC configs (the ESMC arm is the anchor for both matched tiers; METHODS sec. 2):
#   "matched-small" = the muP-proxy d512/h8/L16 = 54.872M non-emb (fast harness check).
#   "matched-e2b"   = d1728/h27/L54 = 1.94B on the ESMC scaling curve (head_dim 64,
#                     d_model/n_layers = 32), matching Gemma4-E2B's ~1.877B body. Real scale.
ESMC_CONFIGS = {
    "matched-small": ESMCSize(d_model=512, n_heads=8, n_layers=16),
    "matched-e2b": ESMCSize(d_model=1728, n_heads=27, n_layers=54),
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
SIZES = ("matched-small", "matched-e2b")


def build_model(arm: str, size: str = "matched-small", device: str = "cuda"):
    """Build an arm and return `(model, forward_fn, meta)`.

    forward_fn(batch) -> logits (B, T, vocab); `batch` is a dataloader dict with
    `input_ids` and `attention_mask` already moved to `device`.
    meta is a JSON-serialisable dict: {"arm","size","n_params", ...config fields...}.
    """
    if size not in SIZES:
        raise ValueError(f"unknown size '{size}' (expected one of {SIZES})")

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
    # Reuse models_gemma's config builder (it takes **overrides and keeps all the Gemma4
    # structural quirks -- GQA, sliding+full interleave, head_dim, PLE -- so we drive it to
    # the E2B-anchored shapes here without touching models_gemma.py).
    from models_gemma import gemma4_e4b_text_config
    if size == "matched-small":
        # Param-matched to ESMC small (54.872M non-emb). E2B structural quirks (MQA 8h/1KV,
        # head_dim 256, sliding+full interleave, PLE), scaled to 54.879M non-emb (+0.01% vs
        # the ESMC anchor). See models.py module docstring for the grid-search derivation.
        return gemma4_e4b_text_config(
            hidden_size=576,
            intermediate_size=2304,
            num_hidden_layers=7,
            num_attention_heads=8,
            num_key_value_heads=1,
            head_dim=256,
            sliding_window=512,
        )
    # "matched-e2b": the real released Gemma4-E2B text config (35L/1536/inter6144/8h/1KV/
    # head_dim256), protein-vocab + bidirectional. ~1.877B body, matching ESMC-arch's 1.94B.
    return gemma4_e4b_text_config(
        hidden_size=1536,
        intermediate_size=6144,
        num_hidden_layers=35,
        num_attention_heads=8,
        num_key_value_heads=1,
        head_dim=256,
        sliding_window=512,
    )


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


# Arm 3 (gemma-pretrained) loads the released E2B backbone. models_gemma.HF_E4B_REPO points
# at E4B; the design is now E2B-anchored, so we pass the E2B repo explicitly here (from_pretrained
# takes a `repo` arg) without editing models_gemma.py.
HF_E2B_REPO = "google/gemma-4-E2B"


def _build_gemma_pretrained(size: str, device: str):
    from models_gemma import GemmaProteinMLM
    if size == "matched-small":
        # Validate the converted-encoder path WITHOUT a multi-GB download: build the matched
        # small body through the same constructor + I/O-swap (`_init_io`) used by from_pretrained.
        # The body weights are random here (no real E2B), but the conversion plumbing
        # (bidirectional masks, protein embedding + MLM head swap) is identical. Param-matched.
        config = _gemma_config("matched-small")
        model = GemmaProteinMLM.from_scratch(config).to(device)
        model_name = "Gemma4TextModel (pretrained-path, matched-small: random body)"
        cfg = config
    else:
        # Real scale ("matched-e2b"): load the released E2B text backbone and body-transfer it
        # (re-init protein token embedding + PLE + MLM head). Downloads weights on first call.
        model = GemmaProteinMLM.from_pretrained(HF_E2B_REPO).to(device)
        model_name = f"Gemma4TextModel (pretrained {HF_E2B_REPO})"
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
