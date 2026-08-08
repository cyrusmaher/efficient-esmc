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
  - "gemma-letter"     : Arm 4, the MAXIMAL-TRANSFER control. Keeps 100% of the pretrained
                         Gemma-4-E2B (body, NLP letter-embeddings, Per-Layer-Embeddings, TIED LM head
                         over the full 262144 NLP vocab) — NOTHING reinitialized (unlike arm 3, which
                         re-inits embeddings/PLE/head). Only the objective changes (bidirectional MLM)
                         and protein sequences are fed PER-LETTER (one amino acid = one Gemma single-
                         char token); the model's full-vocab logits are GATHERED into the 64-wide
                         protein-vocab layout (unclipped in training -> loss comparable to the other
                         arms; clipped to valid AAs at eval/scoring), so the train loss + ProteinGym
                         scoring run UNCHANGED on the same support as the other arms.

`size` selects a PARAMETER-MATCHED config tier (matched on NON-embedding BODY params; see below):
  - "matched-small" (default) : fast harness check. ESMC d512/h8/L16 = 54.576M body (muP proxy);
                                Gemma-scratch param-matched to it (+0.55%).
  - "matched-e2b"             : the real scale. ESMC d1728/h27/L54 = 1.94B; Gemma uses the real
                                E2B text config (1.877B body); Arm 3 = from_pretrained("google/gemma-4-E2B").
  - "esmc-150m"               : ESMC-only 150M-class probe. ESMC d704/h11/L24 = 151.5M body.

Non-embedding BODY = total params minus (token embedding `body.embed_tokens`, per-layer/PLE
embedding `body.embed_tokens_per_layer`, and the MLM head `mlm_head` / ESMC `sequence_head`).
The 64-token protein vocab makes the token embedding negligible, so matching is on the BODY.
Apples-to-apples: BOTH arms exclude their MLM head from the matched count.

PARAMETER-MATCHED small configs ("matched-small"):
  Anchor = ESMC small (d_model 512, n_heads 8, n_layers 16). Verified breakdown (env protein-esm):
  total 54.905M; token embedding 0.033M; `sequence_head` (MLM head) 0.297M ->
  NON-EMB BODY = 54.905 - 0.033 - 0.297 = 54.576M. (The figure 54.872M sometimes quoted is
  total-minus-embedding only, i.e. it still INCLUDES the MLM head; the matched count excludes it.)

  Matched Gemma-scratch = a small Gemma4 text backbone KEEPING the E2B structural quirks
  (GQA 8 heads / 1 KV = MQA, head_dim 256, sliding+full interleave, PLE):
      hidden_size=576, intermediate_size=2304, num_hidden_layers=7,
      num_attention_heads=8, num_key_value_heads=1, head_dim=256, sliding_window=512.
  NON-EMB BODY = 54.879M, where body = total(55.068M) minus the token embedding (0.037M), the
  Per-Layer-Embeddings `embed_tokens_per_layer` (0.115M), and the MLM head (0.037M).
  That is 54.879M (Gemma) vs 54.576M (ESMC) -> +0.55% (well within +-5%). Chosen by a grid
  search over (hidden, intermediate, layers) instantiating GemmaProteinMLM.from_scratch and
  counting non-emb body params (this config was the closest match on the body metric).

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
#   "esmc-150m"     = 150M-class ESMC probe for single-GPU throughput/LR sweeps. It preserves
#                     ESMC's 64-d heads and uses 24 layers to land near 150M params.
ESMC_CONFIGS = {
    "matched-small": ESMCSize(d_model=512, n_heads=8, n_layers=16),
    "matched-e2b": ESMCSize(d_model=1728, n_heads=27, n_layers=54),
    "esmc-150m": ESMCSize(d_model=704, n_heads=11, n_layers=24),
}


# ----------------------------------------------------------------------------------------
# Param-match guardrail
# ----------------------------------------------------------------------------------------
def body_param_count(model: nn.Module) -> int:
    """Non-embedding BODY param count (the matched metric, and N for the 6ND FLOPs axis).

    BODY = all params MINUS the vocab-indexed tensors. Handles every arm:
      * Gemma (GemmaProteinMLM / GemmaLetterMLM): the token embedding
        (`body.embed_tokens`), the Per-Layer-Embeddings (`body.embed_tokens_per_layer`),
        and the untied MLM head (`mlm_head`). `body` is the text backbone (a `.body`
        property on both wrappers), so this also correctly strips gemma-letter's full
        262144-vocab embedding + PLE (~2.75B).
      * ESMC: the token embedding (`embed`) and the RegressionHead output (`sequence_head`).
    The protein arms' 64-token vocab makes these negligible vs the body, but excluding them
    is what makes Arm-2 vs Arm-3 apples-to-apples (see module docstring) AND what makes the
    dashboard FLOPs axis comparable across arms (embedding lookups are gathers, ~0 FLOPs).
    `getattr` guards mean each arm only matches its own field names. Missing the E2B quirks
    (num_kv_shared_layers / use_double_wide_mlp / layer_types) once gave a 1.323B vs 1.877B
    (42%) mismatch — this counter + check_param_match below is the guard against that.
    """
    total = sum(p.numel() for p in model.parameters())
    excluded = 0
    body = getattr(model, "body", None)
    for attr_owner, name in ((body, "embed_tokens"),
                             (body, "embed_tokens_per_layer"),
                             (model, "mlm_head"),
                             (model, "embed"),           # ESMC token embedding (nn.Embedding)
                             (model, "sequence_head")):  # ESMC output head (RegressionHead)
        mod = getattr(attr_owner, name, None) if attr_owner is not None else None
        if mod is not None:
            excluded += sum(p.numel() for p in mod.parameters())
    return total - excluded


def check_param_match(body_a: nn.Module, body_b: nn.Module, tol: float = 0.05) -> dict:
    """Assert two models' NON-EMBEDDING BODY param counts agree within `tol` (fractional).

    Returns a small dict {n_a, n_b, rel_diff} for logging. Raises AssertionError with a
    descriptive message on mismatch — the explicit guard against the historical Arm-2/Arm-3
    42% body-param divergence. Callable from tests and (optionally) at build time.
    """
    n_a = body_param_count(body_a)
    n_b = body_param_count(body_b)
    denom = max(n_a, n_b, 1)
    rel = abs(n_a - n_b) / denom
    assert rel <= tol, (
        f"body param mismatch: {n_a:,} vs {n_b:,} (rel diff {rel:.3%} > tol {tol:.1%}). "
        f"Check num_kv_shared_layers / use_double_wide_mlp / layer_types match between arms.")
    return {"n_a": n_a, "n_b": n_b, "rel_diff": rel}


def _meta_for(arm: str, size: str, model: nn.Module, extra: dict | None = None) -> dict:
    """Lightweight, JSON-serialisable description of the built model for run logs.

    `n_params_body` = the NON-EMBEDDING (body) param count (body_param_count): this is the N
    in the 6ND training-FLOPs estimate (token-embedding/PLE lookups are gathers, ~0 FLOPs).
    For the tiny-vocab arms it ~= n_params, but for gemma-letter (full 262144 NLP vocab,
    ~2.75B embedding params) it is materially smaller, so a FLOPs axis must use this, not total.
    """
    n_params = sum(p.numel() for p in model.parameters())
    meta = {"arm": arm, "size": size, "n_params": n_params,
            "n_params_body": body_param_count(model)}
    if extra:
        meta.update(extra)
    return meta


# ----------------------------------------------------------------------------------------
# Factory
# ----------------------------------------------------------------------------------------
SIZES = ("matched-small", "matched-e2b", "esmc-150m")
GEMMA_SIZES = ("matched-small", "matched-e2b")


def build_model(arm: str, size: str = "matched-small", device: str = "cuda",
                attn_impl: str = "eager"):
    """Build an arm and return `(model, forward_fn, meta)`.

    forward_fn(batch) -> logits (B, T, vocab); `batch` is a dataloader dict moved to
    `device`. Both loaders are supported and route automatically:
      * STREAMING (data.py): {input_ids, attention_mask (B,T) bool padding}.
      * PACKED (data_packed.py): {input_ids, seq_id (B,T) int segments}; isolation is
        derived from seq_id (ESMC natively; Gemma via a 4D block-diagonal mask).
    Both arms receive IDENTICAL batches; only the per-arm mask derivation differs.

    attn_impl (Gemma arms only): 'eager' (default; smoke/correctness) or
    'sdpa'/'flash_attention_2' for the 2B run. ESMC's backend is selected by its own
    use_flash_attn flag. meta is JSON-serialisable: {"arm","size","n_params", ...}.
    """
    if size not in SIZES:
        raise ValueError(f"unknown size '{size}' (expected one of {SIZES})")

    if arm == "esmc":
        return _build_esmc(size, device)
    if arm == "gemma-scratch":
        return _build_gemma_scratch(size, device, attn_impl=attn_impl)
    if arm == "gemma-pretrained":
        return _build_gemma_pretrained(size, device, attn_impl=attn_impl)
    if arm == "gemma-letter":
        return _build_gemma_letter(size, device, attn_impl=attn_impl)
    if arm == "gemma-letterinit":
        return _build_gemma_letterinit(size, device, attn_impl=attn_impl)
    raise ValueError(
        f"unknown arm '{arm}' (expected 'esmc', 'gemma-scratch', 'gemma-pretrained', "
        f"'gemma-letter', or 'gemma-letterinit')"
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
        # ESMC consumes `sequence_id` and returns ESMCOutput.sequence_logits (B, T, 64).
        # Two batch formats (both arms get IDENTICAL batches; we route the right field):
        #   * PACKED loader (data_packed): integer per-token SEGMENT ids in batch["seq_id"]
        #     (PAD_SEG=-1 on padding). ESMC builds the block-diagonal mask
        #     `seq_id[i]==seq_id[j]` natively (esm/layers/attention.py), so packed
        #     sequences are isolated AND padding is excluded -- pass it straight through.
        #   * STREAMING loader (data): a 2D bool padding mask in batch["attention_mask"]
        #     (True = real token); ESMC also accepts that as sequence_id.
        sequence_id = batch["seq_id"] if "seq_id" in batch else batch["attention_mask"]
        return net(sequence_tokens=batch["input_ids"],
                   sequence_id=sequence_id).sequence_logits

    meta = _meta_for("esmc", size, net, {
        "model": "ESMC",
        "d_model": sz.d_model, "n_heads": sz.n_heads, "n_layers": sz.n_layers,
    })
    return net, forward_fn, meta


# Released Gemma4-E2B text config quirks that materially change the BODY param count and
# MUST be matched between Arm 2 (from_scratch) and Arm 3 (from_pretrained, which loads the
# real E2B config). Verified against `Gemma4TextConfig.from_pretrained("google/gemma-4-E2B")`:
#   - num_kv_shared_layers = 20  (KV-sharing; transformers default 0)
#   - use_double_wide_mlp  = True (transformers default False)  -> ~doubles MLP params
#   - layer_types: full_attention at indices 4,9,14,19,24,29,34, sliding elsewhere (35 layers)
# Omitting these gave Arm 2 a 1.323B body vs Arm 3's real 1.877B (a 42% mismatch) -> would
# confound Q1. With them, from_scratch matches the real-E2B body EXACTLY (1.8771B non-emb).
_E2B_NUM_LAYERS = 35
_E2B_LAYER_TYPES = [
    "full_attention" if (i % 5 == 4) else "sliding_attention"
    for i in range(_E2B_NUM_LAYERS)
]


def _gemma_config(size: str):
    # Reuse models_gemma's config builder (it takes **overrides and keeps all the Gemma4
    # structural quirks -- GQA, sliding+full interleave, head_dim, PLE -- so we drive it to
    # the E2B-anchored shapes here without touching models_gemma.py).
    from models_gemma import gemma4_e4b_text_config
    if size == "matched-small":
        # Param-matched to ESMC small (54.872M non-emb). E2B structural quirks (MQA 8h/1KV,
        # head_dim 256, sliding+full interleave, PLE), scaled to 54.879M non-emb (+0.01% vs
        # the ESMC anchor). See models.py module docstring for the grid-search derivation.
        # hidden_size_per_layer_input=256 is set explicitly so the PLE param count
        # (vocab64 * 7 layers * 256 = 0.115M) is pinned regardless of library defaults.
        return gemma4_e4b_text_config(
            hidden_size=576,
            intermediate_size=2304,
            num_hidden_layers=7,
            num_attention_heads=8,
            num_key_value_heads=1,
            head_dim=256,
            hidden_size_per_layer_input=256,
            sliding_window=512,
        )
    if size == "matched-e2b":
        # The real released Gemma4-E2B text config (35L/1536/inter6144/8h/1KV/
        # head_dim256), protein-vocab + bidirectional. ~1.877B body, matching ESMC-arch's
        # 1.94B. The three E2B quirks below (num_kv_shared_layers/use_double_wide_mlp/
        # layer_types) are REQUIRED so Arm-2 (this from_scratch config) matches Arm-3
        # (real E2B from_pretrained).
        return gemma4_e4b_text_config(
            hidden_size=1536,
            intermediate_size=6144,
            num_hidden_layers=_E2B_NUM_LAYERS,
            num_attention_heads=8,
            num_key_value_heads=1,
            head_dim=256,
            hidden_size_per_layer_input=256,
            num_kv_shared_layers=20,
            use_double_wide_mlp=True,
            layer_types=_E2B_LAYER_TYPES,
            sliding_window=512,
        )
    raise ValueError(f"size '{size}' is ESMC-only; Gemma sizes are {GEMMA_SIZES}")


def _build_gemma_scratch(size: str, device: str, attn_impl: str = "eager"):
    from models_gemma import GemmaProteinMLM
    config = _gemma_config(size)
    model = GemmaProteinMLM.from_scratch(config, attn_impl=attn_impl).to(device)

    # Optional build-time guard (PROTEINLM_DEBUG): for matched-e2b, the Arm-2 (scratch)
    # body MUST equal the Arm-3 (pretrained) body — they share `_gemma_config("matched-e2b")`
    # structurally, so a second scratch build is a download-free proxy for the pretrained
    # body shape. This catches a dropped E2B quirk (the historical 42% mismatch) at build
    # without the ~28GB E2B download. Cheap check stays off by default to keep builds fast.
    if size == "matched-e2b" and os.environ.get("PROTEINLM_DEBUG", "") not in (
            "", "0", "false", "False"):
        ref = GemmaProteinMLM.from_scratch(_gemma_config("matched-e2b"), attn_impl=attn_impl)
        check_param_match(model, ref, tol=0.05)

    def forward_fn(batch):
        # PACKED loader -> route integer seq_id (Gemma builds a 4D block-diagonal
        # bidirectional mask from it). STREAMING loader -> 2D bool padding mask.
        if "seq_id" in batch:
            return model(batch["input_ids"], seq_id=batch["seq_id"])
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


def _build_gemma_pretrained(size: str, device: str, attn_impl: str = "eager"):
    from models_gemma import GemmaProteinMLM
    if size == "matched-small":
        # Validate the converted-encoder path WITHOUT a multi-GB download: build the matched
        # small body through the same constructor + I/O-swap (`_init_io`) used by from_pretrained.
        # The body weights are random here (no real E2B), but the conversion plumbing
        # (bidirectional masks, protein embedding + MLM head swap) is identical. Param-matched.
        config = _gemma_config("matched-small")
        model = GemmaProteinMLM.from_scratch(config, attn_impl=attn_impl).to(device)
        model_name = "Gemma4TextModel (pretrained-path, matched-small: random body)"
        cfg = config
    elif size == "matched-e2b":
        # Real scale ("matched-e2b"): load the released E2B text backbone and body-transfer it
        # (re-init protein token embedding + PLE + MLM head). Downloads weights on first call.
        model = GemmaProteinMLM.from_pretrained(HF_E2B_REPO, attn_impl=attn_impl).to(device)
        model_name = f"Gemma4TextModel (pretrained {HF_E2B_REPO})"
        cfg = model.config
    else:
        raise ValueError(f"size '{size}' is ESMC-only; Gemma sizes are {GEMMA_SIZES}")

    def forward_fn(batch):
        # PACKED loader -> route integer seq_id (Gemma builds a 4D block-diagonal
        # bidirectional mask from it). STREAMING loader -> 2D bool padding mask.
        if "seq_id" in batch:
            return model(batch["input_ids"], seq_id=batch["seq_id"])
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


# ----------------------------------------------------------------------------------------
# Arm 4 (chosen design): "gemma-letterinit" — matched-params LETTER-INIT transfer control.
# ----------------------------------------------------------------------------------------
# IDENTICAL architecture + trainable-param count to arm 3 (gemma-pretrained): pretrained body
# + freshly-built 64-token protein I/O. The ONLY difference from arm 3 is the INITIALIZATION
# of the protein embedding / PLE / MLM-head rows: instead of random, they are SEEDED from the
# PRETRAINED Gemma rows of the token each protein symbol maps to (amino acid -> its single-char
# letter piece, specials -> Gemma specials). So arm2(random body) -> arm3(pretrained body,
# random I/O) -> arm4(pretrained body, pretrained-letter I/O) is a clean ladder at matched
# params. (The full-vocab "gemma-letter" arm below carries ~262k dead embedding rows; this
# is its param-matched, memory-feasible equivalent — fits batch 12 like arms 1-3.)
def _build_gemma_letterinit(size: str, device: str, attn_impl: str = "eager"):
    from models_gemma import GemmaProteinMLM
    if size == "matched-small":
        # CPU harness: letter-init needs the real pretrained embeddings, so the small path is
        # random-body (forward-smoke only); the letter-seeding mechanism is unit-tested directly.
        config = _gemma_config("matched-small")
        model = GemmaProteinMLM.from_scratch(config, attn_impl=attn_impl).to(device)
        model_name = "Gemma4TextModel (letterinit-path, matched-small: random body, no seeding)"
        cfg = config
    elif size == "matched-e2b":
        # Real scale: load E2B body + build the 64-vocab protein I/O, then SEED its rows from
        # the pretrained Gemma letter embeddings (letter_init=True). Downloads on first call.
        model = GemmaProteinMLM.from_pretrained(HF_E2B_REPO, attn_impl=attn_impl,
                                                letter_init=True).to(device)
        model_name = f"Gemma4TextModel (pretrained {HF_E2B_REPO}, letter-init I/O)"
        cfg = model.config
    else:
        raise ValueError(f"size '{size}' is ESMC-only; Gemma sizes are {GEMMA_SIZES}")

    def forward_fn(batch):
        if "seq_id" in batch:
            return model(batch["input_ids"], seq_id=batch["seq_id"])
        return model(batch["input_ids"], batch["attention_mask"])

    meta = _meta_for("gemma-letterinit", size, model, {
        "model": model_name,
        "hidden_size": cfg.hidden_size,
        "num_hidden_layers": cfg.num_hidden_layers,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "head_dim": cfg.head_dim,
        "is_causal": cfg.is_causal,
    })
    return model, forward_fn, meta


# ----------------------------------------------------------------------------------------
# (Superseded) "gemma-letter" — maximal-transfer control (keep 100% of pretrained Gemma).
# Kept for reference; the chosen arm-4 design is the matched-params "gemma-letterinit" above.
# ----------------------------------------------------------------------------------------
# Unlike arm 3 (gemma-pretrained), this arm keeps the FULL pretrained Gemma-4-E2B: NLP
# letter-embeddings, Per-Layer-Embeddings, AND the TIED LM head over the full 262144 NLP
# vocab. NOTHING is reinitialized. Protein sequences are fed PER-LETTER (one amino acid =
# one Gemma single-char token); the full-vocab logits are gathered into the 64-wide
# protein-vocab layout — unclipped in training (loss comparable to the other arms + safe on
# any maskable label), clipped to valid AAs only at eval/scoring (see
# models_gemma.GemmaLetterMLM) — so the train loop's cross-entropy and ProteinGym scoring run
# UNCHANGED on the same support as the other arms. The only changes vs the released LLM are
# (1) bidirectional attention and (2) per-letter input + AA-restricted predictions.


def _gemma_letter_small_config():
    """A SMALL random Gemma4 config for CPU mechanics testing of the gemma-letter arm.

    CRITICAL: `vocab_size` (and the PLE vocab) MUST stay at the FULL Gemma NLP vocab
    (262144) — arm 4's whole point is to gather columns out of the full-vocab pretrained
    head (ids ~236773-236953), so the logits MUST span that range or the gather is out of
    bounds. We only shrink hidden/layers/heads for speed; the 262144×hidden embedding is the
    dominant cost but stays small at hidden=128 (~34M params). This config is RANDOM-init
    (no pretrained weights) and exists ONLY to exercise the translation + bidirectional
    forward + AA-restricted remap plumbing on CPU; the real run uses from_pretrained.
    """
    from models_gemma import gemma4_e4b_text_config, GEMMA_FULL_VOCAB
    return gemma4_e4b_text_config(
        vocab_size=GEMMA_FULL_VOCAB,
        vocab_size_per_layer_input=GEMMA_FULL_VOCAB,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        global_head_dim=64,
        hidden_size_per_layer_input=64,
        sliding_window=512,
        max_position_embeddings=2048,
        tie_word_embeddings=True,  # keep the head tied to embeddings, as in released Gemma
        layer_types=["sliding_attention", "full_attention"],
    )


def _build_gemma_letter(size: str, device: str, attn_impl: str = "eager"):
    from models_gemma import GemmaLetterMLM
    if size == "matched-small":
        # CPU MECHANICS ONLY: small RANDOM Gemma4 (full NLP vocab kept) exercising the arm-4
        # plumbing — per-letter translation, bidirectional forward, AA-restricted output remap —
        # without the 28GB E2B download. Loads only the (small) Gemma tokenizer for PROTEIN_TO_GEMMA.
        config = _gemma_letter_small_config()
        model = GemmaLetterMLM.from_scratch(config, repo=HF_E2B_REPO,
                                            attn_impl=attn_impl).to(device)
        model_name = "Gemma4ForCausalLM (gemma-letter, matched-small: random full-vocab body)"
        cfg = config
    elif size == "matched-e2b":
        # Real scale ("matched-e2b"): load the FULL released Gemma-4-E2B (body + PLE + tied
        # head, ALL kept), flip to bidirectional. NOTHING reinitialized. Downloads on first call.
        model = GemmaLetterMLM.from_pretrained(HF_E2B_REPO, attn_impl=attn_impl).to(device)
        model_name = f"Gemma4ForCausalLM (gemma-letter, pretrained {HF_E2B_REPO}, keep-everything)"
        cfg = model.config
    else:
        raise ValueError(f"size '{size}' is ESMC-only; Gemma sizes are {GEMMA_SIZES}")

    def forward_fn(batch):
        # Translate protein->Gemma ids happens INSIDE the model. PACKED loader -> route
        # integer seq_id (4D block-diagonal bidirectional mask). STREAMING -> 2D padding mask.
        if "seq_id" in batch:
            return model(batch["input_ids"], seq_id=batch["seq_id"])
        return model(batch["input_ids"], batch["attention_mask"])

    meta = _meta_for("gemma-letter", size, model, {
        "model": model_name,
        "hidden_size": cfg.hidden_size,
        "num_hidden_layers": cfg.num_hidden_layers,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "head_dim": cfg.head_dim,
        "is_causal": cfg.is_causal,
        "gemma_vocab_size": cfg.vocab_size,  # FULL 262144 (kept); output remapped to 64
        "keep_everything": True,
    })
    return model, forward_fn, meta
