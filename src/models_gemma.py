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
        """Build the per-layer-type 4D additive mask dict for a PACKED batch.

        Uses transformers' own bidirectional mask builders with an `and_mask_function`
        that enforces same-(non-padding-)segment attention (`seq_id[i] == seq_id[j]`),
        i.e. block-diagonal isolation. Returns {'full_attention': mask,
        'sliding_attention': mask}; Gemma4TextModel.forward accepts this dict directly
        (it then skips its own causal-mask creation). Works on eager AND sdpa/flash:
        the 4D mask fully encodes both bidirectionality and the packing constraint.
        """
        from transformers import masking_utils as mu
        B, T = input_ids.shape
        # The mask builders only read inputs_embeds' (B, T, *) shape + device + dtype, so pass a
        # zero-strided proxy instead of recomputing the (large) token embedding here — the body's
        # own forward computes the real embeddings. dtype mirrors the body's compute dtype.
        proxy_dtype = self.body.embed_tokens.weight.dtype
        inputs_embeds = torch.empty(
            (B, T, 1), device=input_ids.device, dtype=proxy_dtype
        ).expand(B, T, self.config.hidden_size)
        position_ids = torch.arange(T, device=input_ids.device).unsqueeze(0).expand(B, T)
        mask_kwargs = dict(config=self.config, inputs_embeds=inputs_embeds,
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
                        **hf_kwargs) -> "GemmaProteinMLM":
        """Arm 3: load the released Gemma4-E4B TEXT backbone, then swap in fresh
        protein I/O (token embedding + Per-Layer Embeddings + MLM head), LLM2Vec-style.
        The body weights (attention, MLP, norms, RoPE, PLE projection) are pretrained;
        only the vocab-indexed tensors are random -> **body-transfer** (METHODS sec. 2).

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
        # _init_io() rebuilds BOTH the 262k token embedding AND the 262k-vocab
        # Per-Layer Embeddings (~2.75B params) for the 64-token protein vocab, and
        # sets config.vocab_size_per_layer_input = 64. Without the PLE rebuild Arm 3
        # would keep the huge NLP PLE table -> breaks body-transfer + the param match.
        self._init_io()
        return self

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
