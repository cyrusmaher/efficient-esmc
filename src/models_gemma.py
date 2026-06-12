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


def _make_bidirectional(config: Gemma4TextConfig) -> Gemma4TextConfig:
    """Flip a Gemma4 text config from causal to bidirectional (in place)."""
    # Power feature in transformers 5.11 masking_utils: create_causal_mask /
    # create_sliding_window_causal_mask return the *bidirectional* mask when
    # config.is_causal is False.
    config.is_causal = False
    # Per-layer attention modules read this to set their own is_causal flag.
    config.use_bidirectional_attention = "all"
    # Eager attention always honors the explicit 4D mask -> safest for the
    # bidirectionality guarantee at small scale. (Swap to 'sdpa'/'flash_attention_2'
    # for throughput at full scale; the 4D bidirectional mask still applies.)
    config._attn_implementation = "eager"
    return config


class GemmaProteinMLM(nn.Module):
    """Bidirectional Gemma4 MLM encoder for proteins.

    forward(input_ids, attention_mask) -> logits (B, T, vocab=64).
    """

    def __init__(self, config: Gemma4TextConfig, _build_body: bool = True):
        super().__init__()
        _make_bidirectional(config)
        self.config = config
        self.vocab_size = config.vocab_size
        if _build_body:
            self.body = Gemma4TextModel(config)
            self._init_io()

    def _init_io(self):
        """Install a fresh protein token embedding + MLM head (overwrites whatever
        the body was built/loaded with). Keeps everything else (RoPE, norms, body)."""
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
        # MLM head: hidden -> vocab (untied from embedding).
        self.mlm_head = nn.Linear(hidden, self.vocab_size, bias=False)
        nn.init.normal_(self.mlm_head.weight, std=self.config.initializer_range)

    def forward(self, input_ids: torch.Tensor,
                attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        # Dataloader gives a bool (B,T) padding mask; Gemma4 wants 0/1 long/float.
        if attention_mask is not None and attention_mask.dtype == torch.bool:
            attention_mask = attention_mask.to(input_ids.dtype if input_ids.dtype
                                               in (torch.long, torch.int) else torch.long)
        out = self.body(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        hidden = out.last_hidden_state
        return self.mlm_head(hidden)  # (B, T, vocab)

    # ---- init modes -------------------------------------------------------

    @classmethod
    def from_scratch(cls, config: Gemma4TextConfig) -> "GemmaProteinMLM":
        """Arm 2: random-init Gemma4 architecture as a bidirectional protein MLM."""
        return cls(config)

    @classmethod
    def from_pretrained(cls, repo: str = HF_E4B_REPO,
                        config: Gemma4TextConfig | None = None,
                        **hf_kwargs) -> "GemmaProteinMLM":
        """Arm 3: load the released Gemma4-E4B TEXT backbone, then swap in a fresh
        protein embedding + MLM head (LLM2Vec-style). The body weights (attention,
        MLP, norms, RoPE) are pretrained; only the I/O is random.

        This downloads ~8GB on first call. The config path is validated cheaply via
        `from_pretrained_config_only` for tests.
        """
        self = cls.__new__(cls)
        nn.Module.__init__(self)
        # Load the text backbone with its pretrained weights at the NLP vocab.
        body = Gemma4TextModel.from_pretrained(repo, **hf_kwargs)
        cfg = body.config
        _make_bidirectional(cfg)
        self.config = cfg
        self.vocab_size = PROTEIN_VOCAB_SIZE
        self.config.vocab_size = PROTEIN_VOCAB_SIZE
        self.body = body
        self._init_io()  # overwrites the 262k embedding with the 64-token protein one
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
