"""Gemma4 bidirectional protein-MLM wrapper (arms 2 & 3 of the arch comparison).

Wraps the HF `transformers` Gemma4 TEXT backbone (`Gemma4TextModel`, model_type
`gemma4_text`) as a BIDIRECTIONAL masked-language-model encoder over the 33-token
ESMC protein vocabulary (embedding width padded to 64).

Two init modes (identical code, differ only in initialization -> isolates Q2):
  - `GemmaProteinMLM.from_scratch(config)`  -> Arm 2 (random init).
  - `GemmaProteinMLM.from_pretrained(repo)` -> Arm 3 (load Gemma4-E4B text weights
    into the body, fresh-init the protein embedding + MLM head; LLM2Vec-style).

Bidirectional attention mechanism (the crucial part)
----------------------------------------------------
Gemma4 is causal by default. transformers 5.11's `create_causal_mask` /
`create_sliding_window_causal_mask` (used inside `Gemma4TextModel.forward`) have a
built-in "power feature": when `config.is_causal is False`, they fall back to
`create_bidirectional_mask` / `create_bidirectional_sliding_window_mask`. So setting
`config.is_causal = False` turns EVERY layer bidirectional -- the full-attention
layers become fully bidirectional and the sliding-window layers become SYMMETRIC
(+/-512) rather than left-only, exactly the design in METHODS.md sec. 2. We also set
`config.use_bidirectional_attention = "all"` so the per-layer attention modules set
their own `is_causal=False` (matters for flash/sdpa fast paths that ignore the 4D
mask). Because the 4D mask produced by the model fully encodes bidirectionality, the
result is robust across attention backends; we additionally force the `eager`
implementation for determinism/safety at small scale. Verified empirically -- see the
bidirectionality test at the bottom of this file.

Shared interface contract: `logits = model(input_ids, attention_mask)` with logits
shape (B, T, vocab). `attention_mask` may be bool or 0/1 (B, T) for padding; it is
converted to the model's internal representation. Matches the sibling ESMC arm.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers import Gemma4TextConfig, Gemma4TextModel

# Protein vocab: 33 ESMC tokens, embedding width padded to 64 (METHODS sec. 3).
PROTEIN_VOCAB_SIZE = 64
HF_E4B_REPO = "google/gemma-4-E4B"


def gemma4_e4b_text_config(**overrides) -> Gemma4TextConfig:
    """Gemma4-E4B TEXT backbone config (arms 2/3 full-scale), reconfigured for the
    protein vocab and bidirectional attention. Values per docs/METHODS.md sec. 2.

    NOTE on heads: the E4B card lists "8 heads / 2 KV". transformers' Gemma4TextConfig
    default uses 4 KV heads; we follow the METHODS doc (2 KV, GQA). Pass overrides to
    track the exact released config.json once E4B is downloaded.

    hidden_size_per_layer_input is set EXPLICITLY (not left to the transformers default)
    so the Per-Layer-Embeddings (PLE) size — and therefore the non-embedding/body param
    count the experiment matches on — can never silently change if the library default
    drifts. The released E2B/E4B configs use 256; we mirror that here. (small_test_config
    likewise sets it explicitly.)
    """
    cfg = dict(
        vocab_size=PROTEIN_VOCAB_SIZE,
        vocab_size_per_layer_input=PROTEIN_VOCAB_SIZE,  # PLE embedding shares the protein vocab
        hidden_size=2560,
        intermediate_size=10240,
        num_hidden_layers=42,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=256,
        hidden_size_per_layer_input=256,  # PLE dim; explicit so PLE/body param count is pinned
        sliding_window=512,
        max_position_embeddings=8192,
        tie_word_embeddings=False,  # untie (ESMC unties; lets MLM head differ from embedding)
    )
    cfg.update(overrides)
    return Gemma4TextConfig(**cfg)


def small_test_config(**overrides) -> Gemma4TextConfig:
    """Small random-init Gemma4 text config for fast forward/backward + bidir tests.

    Keeps the Gemma4 structural quirks (GQA, sliding+full interleave, head_dim,
    PLE) so the test exercises the real code paths, just tiny.
    """
    cfg = dict(
        vocab_size=PROTEIN_VOCAB_SIZE,
        vocab_size_per_layer_input=PROTEIN_VOCAB_SIZE,
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=128,
        global_head_dim=128,        # full-attn layers use this; keep == head_dim small
        hidden_size_per_layer_input=64,
        sliding_window=512,
        max_position_embeddings=2048,
        tie_word_embeddings=False,
        # layer_types must match num_hidden_layers; mix sliding + one full-attention
        layer_types=["sliding_attention", "sliding_attention",
                     "full_attention", "sliding_attention"],
    )
    cfg.update(overrides)
    return Gemma4TextConfig(**cfg)


def _make_bidirectional(config: Gemma4TextConfig,
                        attn_impl: str = "eager") -> Gemma4TextConfig:
    """Flip a Gemma4 text config from causal to bidirectional (in place).

    `attn_impl` selects the attention backend and is CONFIGURABLE on purpose:
      * 'eager'  (default) — always honors the explicit 4D mask; safest for the
        bidirectionality/packing guarantee, used for smoke + correctness tests.
      * 'sdpa' / 'flash_attention_2' — fast paths for the 2B run. Because we set
        use_bidirectional_attention='all' (per-layer is_causal=False) AND pass the
        full 4D additive mask (bidirectional + block-diagonal for packed seq_id),
        the bidirectional/packing semantics are still honored on the fast paths.
    The big run must NOT be silently forced to 'eager' — pass attn_impl explicitly.
    """
    if attn_impl not in ("eager", "sdpa", "flash_attention_2"):
        raise ValueError(f"unknown attn_impl '{attn_impl}'")
    # Power feature in transformers 5.11 masking_utils: create_causal_mask /
    # create_sliding_window_causal_mask return the *bidirectional* mask when
    # config.is_causal is False.
    config.is_causal = False
    # Per-layer attention modules read this to set their own is_causal flag (matters
    # for the sdpa/flash fast paths, which otherwise default to causal).
    config.use_bidirectional_attention = "all"
    config._attn_implementation = attn_impl
    return config


def packed_mask_mapping(config: Gemma4TextConfig, input_ids: torch.Tensor,
                        seq_id: torch.Tensor, proxy_dtype: torch.dtype) -> dict:
    """Build the per-layer-type 4D additive mask dict for a PACKED batch.

    Uses transformers' own bidirectional mask builders with an `and_mask_function`
    that enforces same-(non-padding-)segment attention (`seq_id[i] == seq_id[j]`),
    i.e. block-diagonal isolation. Returns {'full_attention': mask,
    'sliding_attention': mask}; `Gemma4TextModel.forward` accepts this dict directly
    (it then skips its own causal-mask creation), and `Gemma4ForCausalLM.forward`
    passes `attention_mask` straight through to it. Works on eager AND sdpa/flash:
    the 4D mask fully encodes both bidirectionality and the packing constraint.

    Shared by `GemmaProteinMLM` (arms 2/3) and `GemmaLetterMLM` (arm 4) so the
    packing semantics can never drift between the I/O-swapped and keep-everything paths.
    """
    from transformers import masking_utils as mu
    B, T = input_ids.shape
    # The mask builders only read inputs_embeds' (B, T, *) shape + device + dtype, so pass a
    # zero-strided proxy instead of recomputing the (large) token embedding here — the body's
    # own forward computes the real embeddings. dtype mirrors the body's compute dtype.
    inputs_embeds = torch.empty(
        (B, T, 1), device=input_ids.device, dtype=proxy_dtype
    ).expand(B, T, config.hidden_size)
    position_ids = torch.arange(T, device=input_ids.device).unsqueeze(0).expand(B, T)
    mask_kwargs = dict(config=config, inputs_embeds=inputs_embeds,
                       attention_mask=None, past_key_values=None,
                       position_ids=position_ids)
    # seq_id equality => block-diagonal; PAD_SEG (-1) positions only match other
    # PAD_SEG positions, isolating leftover/padding (those are -100 in labels).
    and_fn = mu.packed_sequence_mask_function(seq_id)
    return {
        "full_attention": mu.create_bidirectional_mask(
            **mask_kwargs, and_mask_function=and_fn),
        "sliding_attention": mu.create_bidirectional_sliding_window_mask(
            **mask_kwargs, and_mask_function=and_fn),
    }


class GemmaProteinMLM(nn.Module):
    """Bidirectional Gemma4 MLM encoder for proteins.

    forward(input_ids, attention_mask=None, seq_id=None) -> logits (B, T, vocab=64).
      * attention_mask: (B, T) bool/0-1 PADDING mask (unpacked loader).
      * seq_id: (B, T) int per-token SEGMENT id for PACKED batches (PAD_SEG=-1 on
        padding); when present, a 4D block-diagonal bidirectional mask is built from it
        so packed sequences never attend across boundaries. Mutually exclusive in
        practice (packed loader emits seq_id; streaming loader emits attention_mask).
    """

    def __init__(self, config: Gemma4TextConfig, _build_body: bool = True,
                 attn_impl: str = "eager"):
        super().__init__()
        _make_bidirectional(config, attn_impl=attn_impl)
        self.config = config
        self.vocab_size = config.vocab_size
        if _build_body:
            self.body = Gemma4TextModel(config)
            self._init_io()

    def _init_io(self):
        """Install fresh protein I/O (token embedding + Per-Layer Embeddings + MLM
        head), overwriting whatever the body was built/loaded with. Everything else
        (RoPE, norms, attention/MLP body weights, the PLE projection) is kept.

        This is the SINGLE source of truth for the vocab-indexed parameters, so the
        from_scratch (Arm 2) and from_pretrained (Arm 3) paths produce IDENTICAL I/O
        structure -> the converted model stays param-matched to the from-scratch model.
        Critically, Gemma4's Per-Layer Embeddings (`embed_tokens_per_layer`) is also
        NLP-token-indexed: at the released config it is a ~262k-vocab table (~2.75B
        params). It cannot transfer to proteins and must be rebuilt for the 64-token
        vocab, or Arm 3 would keep the huge NLP PLE -> breaking body-transfer AND the
        param match (see docs/METHODS.md sec. 2: "body-transfer", PLE re-init)."""
        hidden = self.config.hidden_size
        # Fresh 64-token embedding. Gemma4 uses a *scaled* word embedding internally
        # (multiplies by sqrt(hidden)); reuse the body's embedding class so scaling
        # is preserved, just with the protein vocab size.
        emb = self.body.embed_tokens.__class__(
            self.vocab_size, hidden, self.config.pad_token_id,
            embed_scale=hidden**0.5,
        )
        self.body.set_input_embeddings(emb)
        self.body.config.vocab_size = self.vocab_size
        self.config.vocab_size = self.vocab_size
        # Fresh Per-Layer Embeddings for the protein vocab. Mirror exactly how
        # Gemma4TextModel.__init__ builds it (packed dim = num_layers * per_layer_dim,
        # embed_scale = sqrt(per_layer_dim)), but with vocab_size_per_layer_input = 64.
        per_layer_dim = self.config.hidden_size_per_layer_input
        # Defensive: every Gemma4-E2B/E4B config in this experiment HAS a PLE
        # (hidden_size_per_layer_input = 256). If it were 0/None the rebuild below
        # would be skipped, leaving the huge NLP-vocab PLE table in place -> breaks
        # body-transfer (Arm 3) AND the param match between Arms 2 and 3. We REQUIRE
        # it rather than silently skipping (see docs/METHODS.md sec. 2: PLE re-init).
        assert per_layer_dim, (
            f"hidden_size_per_layer_input={per_layer_dim!r}: Gemma4 PLE is missing, so the "
            f"protein PLE cannot be (re)built. This breaks body-transfer and the Arm2/Arm3 "
            f"param match. Set config.hidden_size_per_layer_input (E2B/E4B use 256)."
        )
        self.config.vocab_size_per_layer_input = self.vocab_size
        self.body.config.vocab_size_per_layer_input = self.vocab_size
        ple = self.body.embed_tokens_per_layer.__class__(
            self.vocab_size,
            self.config.num_hidden_layers * per_layer_dim,
            self.config.pad_token_id,
            embed_scale=per_layer_dim**0.5,
        )
        # Match the device/dtype of the (possibly pretrained) body.
        ref = self.body.embed_tokens_per_layer.weight
        self.body.embed_tokens_per_layer = ple.to(device=ref.device, dtype=ref.dtype)
        # MLM head: hidden -> vocab (untied from embedding).
        self.mlm_head = nn.Linear(hidden, self.vocab_size, bias=False)
        nn.init.normal_(self.mlm_head.weight, std=self.config.initializer_range)

    def _packed_mask_mapping(self, input_ids: torch.Tensor, seq_id: torch.Tensor) -> dict:
        """Per-layer-type 4D additive mask dict for a PACKED batch (delegates to the
        shared module-level `packed_mask_mapping`)."""
        return packed_mask_mapping(
            self.config, input_ids, seq_id,
            proxy_dtype=self.body.embed_tokens.weight.dtype)

    def forward(self, input_ids: torch.Tensor,
                attention_mask: torch.Tensor | None = None,
                seq_id: torch.Tensor | None = None) -> torch.Tensor:
        if seq_id is not None:
            # PACKED path: build the 4D block-diagonal bidirectional mask from seq_id and
            # pass it as the dict Gemma4 expects (per layer type). attention_mask is
            # ignored here — seq_id already encodes which positions are real (PAD_SEG=-1).
            mask_arg = self._packed_mask_mapping(input_ids, seq_id)
        else:
            # UNPACKED path: (B,T) padding mask. Gemma4 wants 0/1 long/float, not bool.
            mask_arg = attention_mask
            if mask_arg is not None and mask_arg.dtype == torch.bool:
                mask_arg = mask_arg.to(input_ids.dtype if input_ids.dtype
                                       in (torch.long, torch.int) else torch.long)
        out = self.body(
            input_ids=input_ids,
            attention_mask=mask_arg,
            use_cache=False,
        )
        hidden = out.last_hidden_state
        return self.mlm_head(hidden)  # (B, T, vocab)

    # ---- init modes -------------------------------------------------------

    @classmethod
    def from_scratch(cls, config: Gemma4TextConfig,
                     attn_impl: str = "eager") -> "GemmaProteinMLM":
        """Arm 2: random-init Gemma4 architecture as a bidirectional protein MLM.

        attn_impl: 'eager' (default; smoke/correctness) or 'sdpa'/'flash_attention_2'
        (2B run throughput). The 4D bidirectional/packed mask is honored on all paths.
        """
        return cls(config, attn_impl=attn_impl)

    @classmethod
    def from_pretrained(cls, repo: str = HF_E4B_REPO,
                        config: Gemma4TextConfig | None = None,
                        attn_impl: str = "eager",
                        letter_init: bool = False,
                        **hf_kwargs) -> "GemmaProteinMLM":
        """Arm 3: load the released Gemma4-E4B TEXT backbone, then swap in fresh
        protein I/O (token embedding + Per-Layer Embeddings + MLM head), LLM2Vec-style.
        The body weights (attention, MLP, norms, RoPE, PLE projection) are pretrained;
        only the vocab-indexed tensors are random -> **body-transfer** (METHODS sec. 2).

        `letter_init=True` is ARM 4 (matched-params, letter-init): SAME 64-token-vocab
        architecture and trainable-param count as arm 3, but instead of randomly initing the
        protein embedding/PLE/head rows, SEED each from the PRETRAINED Gemma row of the token
        that protein symbol maps to (amino acid -> its single-char letter piece, specials ->
        Gemma specials; see PROTEIN_TO_GEMMA). This isolates 'pretrained-letter init vs random
        init' (arm 3) at identical params — the ~262k unused NLP rows are simply dropped, not
        carried as dead weight. Functionally equivalent on the used rows to keeping the full
        262k embedding, but param-matched to arms 1-3 (and it fits at batch 12).

        This downloads ~8GB on first call. The config path is validated cheaply via
        `from_pretrained_config_only` for tests.
        """
        import glob, os
        import torch as _torch
        from transformers import AutoConfig
        from safetensors.torch import load_file
        from huggingface_hub import snapshot_download

        self = cls.__new__(cls)
        nn.Module.__init__(self)
        # The released Gemma4 checkpoints are MULTIMODAL: the text-backbone weights live under
        # the "model.language_model." prefix. Gemma4TextModel.from_pretrained(repo) does NOT
        # remap them, so it silently leaves the entire body newly-initialized (random) -> Arm 3
        # would be identical to Arm 2 and Q2 would be meaningless. So we (1) build the text
        # backbone with the BIDIRECTIONAL config (attention modules constructed correctly, the
        # is_causal/attn-impl bug fixed) and (2) load the remapped text weights ourselves.
        _auto = AutoConfig.from_pretrained(repo)
        cfg = getattr(_auto, "text_config", _auto)
        _make_bidirectional(cfg, attn_impl=attn_impl)
        body = Gemma4TextModel(cfg)  # NLP vocab; _init_io() swaps to the protein vocab below
        snap = snapshot_download(repo, allow_patterns=["*.safetensors"])
        full_sd = {}
        for f in sorted(glob.glob(os.path.join(snap, "*.safetensors"))):
            full_sd.update(load_file(f))
        PREFIX = "model.language_model."
        text_sd = {k[len(PREFIX):]: v for k, v in full_sd.items() if k.startswith(PREFIX)}
        if not text_sd:
            raise RuntimeError(f"no '{PREFIX}*' tensors found in {repo}; checkpoint layout changed")
        missing, unexpected = body.load_state_dict(text_sd, strict=False)
        # Guard against a silent all-random body (the exact bug this method exists to prevent):
        real_missing = [m for m in missing if "rotary" not in m and "inv_freq" not in m]
        assert not real_missing, (
            f"pretrained body weights did not load from {repo}: {real_missing[:8]} "
            f"(of {len(real_missing)}). Arm 3 would be random -> Q2 invalid.")
        # Keep fp32 master weights (consistent with the from-scratch arms 1/2); train.py's
        # bf16 autocast handles the low-precision matmuls. Hand-casting to bf16 here made
        # arm 3 inconsistent AND broke no-autocast forwards (e.g. eval) with a dtype mismatch.
        cfg = body.config
        self.config = cfg
        self.vocab_size = PROTEIN_VOCAB_SIZE
        self.config.vocab_size = PROTEIN_VOCAB_SIZE
        # The released E2B/E4B configs have hidden_size_per_layer_input = 256, so the
        # ~262k-vocab NLP PLE (~2.75B params) MUST be rebuilt for the 64-token protein
        # vocab in _init_io(). Validate it up front: if it were 0/None, _init_io()'s
        # assert would fire there, but we surface the load-time invariant explicitly so
        # the failure points at the loaded checkpoint, not at I/O construction.
        assert getattr(cfg, "hidden_size_per_layer_input", 0), (
            f"pretrained {repo} has hidden_size_per_layer_input="
            f"{getattr(cfg, 'hidden_size_per_layer_input', None)!r}; expected the E2B/E4B "
            f"value (256). Without it the NLP PLE table cannot be rebuilt -> body-transfer "
            f"and the Arm2/Arm3 param match would silently break."
        )
        self.body = body
        # Arm 4 (letter_init): gather ONLY the ~33 pretrained rows we'll seed from, BEFORE
        # _init_io() replaces the embedding/PLE. Cloning the full ~2.75B-row tables here would
        # spike host RAM ~11GB at E2B scale for no reason — we need one row per protein symbol.
        letter_rows = None
        if letter_init:
            from transformers import AutoTokenizer
            letter_rows = self._gather_letter_rows(AutoTokenizer.from_pretrained(repo))
        # _init_io() rebuilds BOTH the 262k token embedding AND the 262k-vocab
        # Per-Layer Embeddings (~2.75B params) for the 64-token protein vocab, and
        # sets config.vocab_size_per_layer_input = 64. Without the PLE rebuild Arm 3
        # would keep the huge NLP PLE table -> breaks body-transfer + the param match.
        self._init_io()
        if letter_init:
            self._apply_letter_rows(letter_rows)
        return self

    def _gather_letter_rows(self, tokenizer) -> dict:
        """Arm 4: gather one pretrained row per protein-vocab symbol from the (still-full)
        NLP embedding + PLE tables, keyed by protein id, via PROTEIN_TO_GEMMA (AA -> its
        single-char letter piece, specials -> Gemma specials). Called BEFORE _init_io rebuilds
        the protein I/O, so it reads the pretrained tables; gathers only ~33 small rows (no
        full-table clone). Returns {protein_id: (embed_row, ple_row)} as detached clones.
        """
        import os as _os, sys as _sys
        _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
        import data
        p2g, _is_aa = build_protein_to_gemma(tokenizer=tokenizer)
        e = self.body.embed_tokens.weight
        p = self.body.embed_tokens_per_layer.weight
        V = e.shape[0]
        rows = {}
        with torch.no_grad():
            for pid in range(len(data.VOCAB)):             # 33 real tokens; 33..63 stay as-is
                gid = p2g[pid]
                if gid is None or not (0 <= gid < V):
                    continue
                rows[pid] = (e[gid].detach().clone(), p[gid].detach().clone())
        assert len(rows) >= 25, (
            f"letter-init gathered only {len(rows)} rows (<25 amino acids); PROTEIN_TO_GEMMA "
            f"or the pretrained vocab range is wrong.")
        return rows

    def _apply_letter_rows(self, rows: dict):
        """Seed the freshly-built protein I/O from the gathered pretrained letter rows: input
        embedding, Per-Layer-Embeddings, AND MLM head (tied-style: a token's output projection
        = its input embedding). Only seeded rows change; unused padded rows keep their init."""
        ie = self.body.embed_tokens.weight                 # (64, hidden)
        ip = self.body.embed_tokens_per_layer.weight        # (64, num_layers * ple_dim)
        ih = self.mlm_head.weight                           # (64, hidden)
        with torch.no_grad():
            for pid, (er, pr) in rows.items():
                e = er.to(device=ie.device, dtype=ie.dtype)
                ie[pid].copy_(e)
                ih[pid].copy_(e)
                ip[pid].copy_(pr.to(device=ip.device, dtype=ip.dtype))

    @classmethod
    def from_pretrained_config_only(cls, repo: str = HF_E4B_REPO,
                                    **hf_kwargs) -> Gemma4TextConfig:
        """Cheap validation of the Arm-3 code path: fetch ONLY the config (no weights),
        apply the protein-vocab + bidirectional edits, and return it. Confirms the repo
        name / class wiring without downloading 8GB."""
        cfg = Gemma4TextConfig.from_pretrained(repo, **hf_kwargs)
        cfg.vocab_size = PROTEIN_VOCAB_SIZE
        cfg.vocab_size_per_layer_input = PROTEIN_VOCAB_SIZE
        cfg.tie_word_embeddings = False
        _make_bidirectional(cfg)
        return cfg


# =====================================================================
# Arm 4 — "gemma-letter": maximal-transfer control (keep 100% of pretrained Gemma)
# =====================================================================
# Unlike arm 3 (which re-inits the token embedding + Per-Layer-Embeddings + adds a
# fresh MLM head for the 64-token protein vocab — body-transfer only), arm 4 keeps the
# FULL pretrained Gemma-4-E2B: its NLP letter-embeddings, its Per-Layer-Embeddings, and
# its tied LM head over the whole 262144 NLP vocab. NOTHING is reinitialized. Only TWO
# things change vs the released LLM:
#   (1) objective: bidirectional MLM (`config.is_causal=False`, same as arms 2/3), and
#   (2) protein sequences are fed PER-LETTER — each amino acid is one Gemma single-char
#       token — and predictions are RESTRICTED to amino acids.
# This isolates "keep the pretrained NLP letter-embeddings" vs arm-3's "re-init them",
# and stays directly loss-comparable to the other arms because the loss runs over the
# SAME 64-wide protein-vocab softmax (see the output remap below).

# Gemma special-token ids (released gemma-4 tokenizer): <pad>=0, <eos>=1, <bos>=2,
# <unk>=3, <mask>=4. These are constant across gemma-4 checkpoints; hard-coded so the
# protein->Gemma map for the FIVE ESMC specials needs no tokenizer round-trip and the
# CPU mechanics test (small random config) never has to hit the network.
GEMMA_PAD, GEMMA_EOS, GEMMA_BOS, GEMMA_UNK, GEMMA_MASK = 0, 1, 2, 3, 4
GEMMA_FULL_VOCAB = 262144  # released gemma-4 NLP vocab; the pretrained LM head spans this.

# Map the FIVE ESMC special tokens to Gemma specials (per the arm-4 spec):
#   <cls> -> Gemma <bos>(2), <pad> -> <pad>(0), <eos> -> <eos>(1),
#   <unk> -> <unk>(3), <mask> -> <mask>(4).
_SPECIAL_TO_GEMMA = {
    "<cls>": GEMMA_BOS, "<pad>": GEMMA_PAD, "<eos>": GEMMA_EOS,
    "<unk>": GEMMA_UNK, "<mask>": GEMMA_MASK,
}


def build_protein_to_gemma(tokenizer=None, repo: str = "google/gemma-4-E2B"):
    """Build PROTEIN_TO_GEMMA: a length-`PROTEIN_VOCAB_SIZE` (64) int list mapping every
    PROTEIN-vocab id (the 33-token ESMC vocab from data.py, padded to 64) to a Gemma
    token id, plus the boolean `is_aa` column mask used by the output remap.

    Layout (column j = protein-vocab id j):
      * The five ESMC specials (<cls>/<pad>/<eos>/<unk>/<mask>) -> Gemma specials
        (<bos>/<pad>/<eos>/<unk>/<mask>); these are NOT amino-acid columns.
      * Every amino-acid / ambiguity LETTER (L,A,G,...,X,B,U,Z,O) and the three
        separators (. - |) -> its Gemma SINGLE-CHAR piece id via
        `tokenizer.convert_tokens_to_ids(letter)`. All 20 AAs + ambiguity codes are
        single Gemma tokens (ids ~236773-236953). Any char with no single token falls
        back to Gemma <unk> (convert_tokens_to_ids already returns unk_token_id there).
      * Unused/padded protein columns (33..63) point at Gemma <pad> as a harmless
        placeholder and are NOT amino-acid columns.

    `is_aa[j]` is True only for the 20 standard AAs + 5 ambiguity codes (protein ids in
    [AA_MIN, 29) i.e. [4, 29)) — i.e. the columns whose logits the model is allowed to
    use. The output remap forces every non-`is_aa` column to a large negative so the
    64-wide softmax (and the cross-entropy / ProteinGym scoring built on it) is RESTRICTED
    to amino acids, exactly matching the other arms' valid-AA support.

    Returns (protein_to_gemma: list[int] len 64, is_aa: list[bool] len 64). `tokenizer`
    may be passed in (avoids a reload); otherwise loaded from `repo`.
    """
    import sys as _sys
    import os as _os
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
    import data  # ESMC VOCAB / TOK2ID / id ranges (single source of truth)

    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(repo)

    protein_to_gemma = [GEMMA_PAD] * PROTEIN_VOCAB_SIZE
    is_aa = [False] * PROTEIN_VOCAB_SIZE
    # data.VOCAB lists the 33 ESMC tokens in protein-id order (index == protein id).
    for pid, tok in enumerate(data.VOCAB):
        if tok in _SPECIAL_TO_GEMMA:
            protein_to_gemma[pid] = _SPECIAL_TO_GEMMA[tok]
        else:
            # An amino-acid / ambiguity letter or a separator: per-LETTER single-char id.
            gid = tokenizer.convert_tokens_to_ids(tok)
            protein_to_gemma[pid] = int(gid if gid is not None else GEMMA_UNK)
    # AA columns = the 20 standard AAs + 5 ambiguity codes (X B U Z O); the separators
    # (. - |) and all specials are excluded from the softmax support, matching the other
    # arms which only ever predict over real residues. STD AAs are [AA_MIN, AA_MAX)=[4,24);
    # the five ambiguity codes immediately follow (ids 24..28). data.VOCAB encodes this order.
    AMBIG = ("X", "B", "U", "Z", "O")
    for pid, tok in enumerate(data.VOCAB):
        if (data.AA_MIN <= pid < data.AA_MAX) or tok in AMBIG:
            is_aa[pid] = True
    return protein_to_gemma, is_aa


class GemmaLetterMLM(nn.Module):
    """Arm 4: bidirectional MLM on top of the FULL pretrained Gemma-4-E2B, kept 100%
    intact (NLP letter-embeddings, Per-Layer-Embeddings, tied LM head over the 262144
    NLP vocab). Only the objective (bidirectional) + per-letter protein input + AA-
    restricted output change.

    Interface (identical to GemmaProteinMLM so it is drop-in for the training loop):
        logits = model(input_ids, attention_mask=None, seq_id=None) -> (B, T, 64)
    where `input_ids` arrive in the 33-token PROTEIN vocab (from the SAME packed/streaming
    loaders, unchanged). Internally:
      1. translate protein ids -> Gemma ids on-device (PROTEIN_TO_GEMMA gather),
      2. run Gemma4ForCausalLM bidirectionally (packed seq_id -> 4D block mask), giving
         (B,T,262144) logits from the pretrained tied head,
      3. GATHER the 64 protein-layout columns out of those logits, returning (B,T,64) on the
         SAME 64-wide support as the other arms during TRAINING (so the loss is directly
         comparable and well-behaved on every label the masker can produce), and RESTRICTED
         to the 25 valid AAs at EVAL/scoring time (predictions clipped to amino acids).
    """

    NEG = -1e4  # large negative for masked-out (non-AA / padded) protein-vocab columns

    def __init__(self, config: Gemma4TextConfig, protein_to_gemma, is_aa,
                 _build_body: bool = True, attn_impl: str = "eager"):
        super().__init__()
        from transformers import Gemma4ForCausalLM
        _make_bidirectional(config, attn_impl=attn_impl)
        self.config = config
        self.vocab_size = PROTEIN_VOCAB_SIZE
        if _build_body:
            # Full causal-LM wrapper: pretrained body (.model) + tied LM head (.lm_head)
            # over the FULL NLP vocab. NOTHING swapped — keep-everything by construction.
            self.lm = Gemma4ForCausalLM(config)
        # Register the translation tables as buffers so they move with .to(device) and
        # are saved/restored with the model, but are NOT trainable parameters.
        self.register_buffer(
            "protein_to_gemma",
            torch.tensor(protein_to_gemma, dtype=torch.long), persistent=False)
        # Column mask over the 64 protein-vocab slots: True = keep the gathered logit,
        # False = force to NEG (non-AA letters, separators, specials, padded 33..63).
        self.register_buffer(
            "aa_col_mask",
            torch.tensor(is_aa, dtype=torch.bool), persistent=False)

    @property
    def body(self):
        # Expose the text backbone under `.body` so body_param_count / debug helpers that
        # look for `.body.embed_tokens` / `.body.embed_tokens_per_layer` still work.
        return self.lm.model

    def _remap_logits(self, gemma_logits: torch.Tensor, restrict: bool) -> torch.Tensor:
        """(B,T,262144) Gemma logits -> (B,T,64) protein-layout logits.

        Column j of the output is the Gemma logit at id PROTEIN_TO_GEMMA[j] (gather along
        the vocab dim). The AA restriction is applied ONLY when `restrict` is True (eval /
        scoring), where every non-AA column is forced to NEG so predictions live on the 25
        valid residues — exactly what the user asked for ("clip predictions to valid AAs").

        When `restrict` is False (TRAINING), the gathered 64-wide logits are returned
        UNCLIPPED. Two reasons, both responses to the review of commit aa47d3a:
          1. Comparability: the other arms train over their full 64-column MLM head, so the
             cross-entropy must see the same-width support — clipping to 25 would make arm
             4's loss artificially lower and not directly comparable.
          2. Stability: the dataloaders CAN emit a non-AA MLM target (`data.SPECIAL_IDS`
             excludes only CLS/PAD/EOS/MASK, so a `<unk>` residue — or a separator — may be
             masked). With the clip on, that target column would be NEG and the CE would
             spike to ~1e4; leaving training unclipped gives it a finite gathered logit, so
             the loss is well-behaved on every label the masker can produce.
        The 33..63 padding columns are never labels (data emits ids 0..32 only); they gather
        Gemma <pad>, whose logit is ~-inf for a real LM, so they carry ~0 mass — analogous to
        the other arms' inert 33..63 head columns.
        """
        B, T, _ = gemma_logits.shape
        idx = self.protein_to_gemma.view(1, 1, -1).expand(B, T, PROTEIN_VOCAB_SIZE)
        gathered = torch.gather(gemma_logits, 2, idx)              # (B, T, 64)
        if not restrict:
            return gathered
        neg = gathered.new_full((), self.NEG)
        return torch.where(self.aa_col_mask.view(1, 1, -1), gathered, neg)

    def forward(self, input_ids: torch.Tensor,
                attention_mask: torch.Tensor | None = None,
                seq_id: torch.Tensor | None = None) -> torch.Tensor:
        # 1) protein-vocab ids -> Gemma ids (on-device gather; preserves shape).
        gemma_ids = self.protein_to_gemma[input_ids]
        # 2) bidirectional Gemma forward. Packed -> 4D block-diagonal mask from seq_id;
        #    streaming -> 2D padding mask (0/1). Mirrors GemmaProteinMLM exactly.
        if seq_id is not None:
            mask_arg = packed_mask_mapping(
                self.config, gemma_ids, seq_id,
                proxy_dtype=self.lm.model.embed_tokens.weight.dtype)
        else:
            mask_arg = attention_mask
            if mask_arg is not None and mask_arg.dtype == torch.bool:
                mask_arg = mask_arg.to(input_ids.dtype if input_ids.dtype
                                       in (torch.long, torch.int) else torch.long)
        out = self.lm(input_ids=gemma_ids, attention_mask=mask_arg, use_cache=False)
        # 3) remap to (B, T, 64) protein layout. RESTRICT to valid AAs only at eval/scoring
        #    time (self.training is False) so predictions are AA-only; during training return
        #    the unclipped 64-wide logits (comparable to the other arms + spike-free on any
        #    label the masker can produce). See _remap_logits for the full rationale.
        return self._remap_logits(out.logits, restrict=not self.training)

    # ---- init modes -------------------------------------------------------

    @classmethod
    def from_scratch(cls, config: Gemma4TextConfig, *, tokenizer=None,
                     repo: str = "google/gemma-4-E2B",
                     attn_impl: str = "eager") -> "GemmaLetterMLM":
        """CPU MECHANICS ONLY: a small RANDOM Gemma4 config exercising the full arm-4 plumbing
        (per-letter translation, bidirectional forward, AA-restricted output remap) without the
        28GB E2B download. Used by `models.build_model('gemma-letter','matched-small',...)`.
        Real runs use `from_pretrained` (matched-e2b)."""
        p2g, is_aa = build_protein_to_gemma(tokenizer=tokenizer, repo=repo)
        return cls(config, p2g, is_aa, attn_impl=attn_impl)

    @classmethod
    def from_pretrained(cls, repo: str = "google/gemma-4-E2B",
                        attn_impl: str = "eager", **hf_kwargs) -> "GemmaLetterMLM":
        """Arm 4 real scale: load the FULL released Gemma-4-E2B as a Gemma4ForCausalLM —
        pretrained body + Per-Layer-Embeddings + tied LM head, all kept. The ONLY change is
        `config.is_causal=False` (bidirectional). NOTHING is reinitialized and the vocab is
        NOT shrunk (output restriction happens at the logit-remap step, not by surgery on the
        head). The released gemma-4 checkpoints are multimodal: the text-backbone weights live
        under `model.language_model.`, so we build the bidirectional CausalLM and load the
        remapped text weights into `.model` (same remap approach as GemmaProteinMLM.from_pretrained),
        plus the tied LM head. Downloads ~weights on first call.
        """
        import glob, os
        from transformers import AutoConfig, Gemma4ForCausalLM, AutoTokenizer
        from safetensors.torch import load_file
        from huggingface_hub import snapshot_download

        tokenizer = AutoTokenizer.from_pretrained(repo)
        p2g, is_aa = build_protein_to_gemma(tokenizer=tokenizer, repo=repo)

        _auto = AutoConfig.from_pretrained(repo)
        cfg = getattr(_auto, "text_config", _auto)
        # Keep-everything: do NOT touch vocab_size / PLE vocab; only flip to bidirectional.
        _make_bidirectional(cfg, attn_impl=attn_impl)

        self = cls.__new__(cls)
        nn.Module.__init__(self)
        self.config = cfg
        self.vocab_size = PROTEIN_VOCAB_SIZE
        lm = Gemma4ForCausalLM(cfg)  # full NLP-vocab body + tied head
        snap = snapshot_download(repo, allow_patterns=["*.safetensors"])
        full_sd = {}
        for f in sorted(glob.glob(os.path.join(snap, "*.safetensors"))):
            full_sd.update(load_file(f))
        # Text-backbone weights live under model.language_model.* in the multimodal ckpt.
        # Remap that prefix to the Gemma4ForCausalLM layout: body -> "model.", and the tied
        # LM head ("...lm_head" if present; otherwise it ties to model.embed_tokens).
        PREFIX = "model.language_model."
        remapped = {}
        for k, v in full_sd.items():
            if k.startswith(PREFIX):
                remapped["model." + k[len(PREFIX):]] = v
            elif k.startswith("lm_head."):
                remapped[k] = v
        if not remapped:
            raise RuntimeError(
                f"no '{PREFIX}*' tensors found in {repo}; checkpoint layout changed")
        missing, unexpected = lm.load_state_dict(remapped, strict=False)
        # Guard against a silent all-random body (Arm 4 must keep the pretrained weights).
        # lm_head may be legitimately missing from the ckpt when it is TIED to embed_tokens —
        # transformers re-ties it in post_init/from the config, so don't treat it as missing.
        real_missing = [m for m in missing
                        if "rotary" not in m and "inv_freq" not in m
                        and not m.startswith("lm_head.")]
        assert not real_missing, (
            f"pretrained Gemma weights did not load from {repo}: {real_missing[:8]} "
            f"(of {len(real_missing)}). Arm 4 must keep 100% pretrained -> would be invalid.")
        # Ensure the LM head is tied to the (pretrained) input embeddings if the ckpt didn't
        # carry a separate head — this is the released gemma-4 default (tie_word_embeddings).
        lm.tie_weights()
        self.lm = lm
        self.register_buffer(
            "protein_to_gemma",
            torch.tensor(p2g, dtype=torch.long), persistent=False)
        self.register_buffer(
            "aa_col_mask",
            torch.tensor(is_aa, dtype=torch.bool), persistent=False)
        return self


# =====================================================================
# Validation / self-test:  python src/models_gemma.py
# =====================================================================
if __name__ == "__main__":
    import sys
    sys.path.insert(0, "src")
    import data  # noqa: E402  (MLMConfig, make_loader, VOCAB, PAD, MASK)

    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={dev}  torch={torch.__version__}  vocab={len(data.VOCAB)}")

    # --- build small random-init model (Arm 2 path) ---
    model = GemmaProteinMLM.from_scratch(small_test_config()).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"small GemmaProteinMLM built: {n_params/1e6:.1f}M params, "
          f"is_causal={model.config.is_causal}, "
          f"attn={model.config._attn_implementation}, "
          f"layer_types={model.config.layer_types}")

    # --- pull one real batch from the UniRef dataloader ---
    fasta = "/home/cyrus/data/protein/uniref/uniref50.fasta.gz"
    cfg = data.MLMConfig(fasta_path=fasta, max_len=256)
    loader = data.make_loader(cfg, batch_size=4, num_workers=2)
    batch = next(iter(loader))
    input_ids = batch["input_ids"].to(dev)
    labels = batch["labels"].to(dev)
    attn = batch["attention_mask"].to(dev)
    B, T = input_ids.shape
    print(f"batch: input_ids={tuple(input_ids.shape)}  "
          f"masked={(labels != -100).sum().item()}  pad={(~attn).sum().item()}")

    # --- forward + backward ---
    logits = model(input_ids, attn)
    assert logits.shape == (B, T, PROTEIN_VOCAB_SIZE), logits.shape
    loss = nn.functional.cross_entropy(
        logits.reshape(-1, PROTEIN_VOCAB_SIZE), labels.reshape(-1), ignore_index=-100)
    loss.backward()
    g = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
    print(f"FORWARD/BACKWARD: logits={tuple(logits.shape)}  "
          f"loss={loss.item():.4f}  grad_sum={g:.3e}  "
          f"{'PASS' if (logits.shape == (B, T, PROTEIN_VOCAB_SIZE) and g > 0) else 'FAIL'}")

    # --- bidirectionality test ---------------------------------------
    # Change a LATE token j and check whether logits at an EARLY position i<j move.
    # Causal -> no change at i; bidirectional -> change at i. Use eval() to drop
    # dropout noise, and a single clean (unmasked, unpadded) sequence.
    model.eval()
    with torch.no_grad():
        seq_len = int(attn[0].sum().item())
        i, j = 1, seq_len - 2          # early position i, later position j (j > i)
        x0 = input_ids[:1].clone()
        a0 = attn[:1].clone()
        base = model(x0, a0)
        x1 = x0.clone()
        # flip token j to a different valid amino-acid id
        orig = x1[0, j].item()
        new = data.AA_MIN + ((orig - data.AA_MIN + 1) % (data.AA_MAX - data.AA_MIN))
        x1[0, j] = new
        pert = model(x1, a0)
        delta_i = (base[0, i] - pert[0, i]).abs().max().item()
        delta_j = (base[0, j] - pert[0, j]).abs().max().item()
    bidir = delta_i > 1e-6
    print(f"BIDIRECTIONALITY: changed token at j={j}; "
          f"|delta logits at early i={i}|={delta_i:.3e} (should be >0 if bidirectional), "
          f"|delta at j|={delta_j:.3e}")
    print(f"BIDIRECTIONALITY: {'PASS' if bidir else 'FAIL'}")

    # --- Arm-3 config path (no 8GB download) -------------------------
    try:
        c3 = GemmaProteinMLM.from_pretrained_config_only(HF_E4B_REPO)
        print(f"ARM3 config load: PASS  hidden={c3.hidden_size} "
              f"layers={c3.num_hidden_layers} is_causal={c3.is_causal} "
              f"vocab={c3.vocab_size}")
    except Exception as e:
        print(f"ARM3 config load: SKIP/FAIL ({type(e).__name__}: {e})")
