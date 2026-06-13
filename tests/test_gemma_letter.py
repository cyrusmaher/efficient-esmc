"""Focused CPU tests for Arm 4 ("gemma-letter") — the keep-everything transfer control.

Covers the pieces unique to this arm (added per the review of commit aa47d3a):
  * `build_protein_to_gemma` — the 33-token protein vocab -> Gemma-id map + `is_aa` mask
    (specials -> Gemma specials; each AA/ambiguity letter -> its single-char piece id).
  * The output remap's TRAIN-vs-EVAL gating: training returns the full 64-wide gather
    UNCLIPPED (comparable to the other arms); eval clips non-AA columns to -1e4 (predictions
    restricted to valid AAs).
  * Regression for the UNK-target loss spike: the masker CAN select a non-AA target (a
    `<unk>` residue, since `data.SPECIAL_IDS` excludes UNK), and the OLD always-clip behavior
    would push the cross-entropy on such a target to ~1e4. Training must stay finite + sane.

OFFLINE + CPU-only: a tiny stub tokenizer stands in for the real Gemma tokenizer (no 28GB
download, no network), and the model is a small random full-NLP-vocab-shaped Gemma. Gated on
`gemma4_available` so it SKIPS cleanly under the `protein-esm` env (Gemma arms run under `ml`).

NOTE: `models_gemma` pulls in Gemma4 symbols that DON'T exist in the `protein-esm` env, so it
is imported LAZILY inside each test (after the `gemma4_available` skip) — never at module top —
so collection doesn't blow up under that env. `data` is pure (safe to import at top).
"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import data

# Gemma special-token ids (mirror models_gemma.GEMMA_* constants; hard-coded here so the stub
# classes / module body never import models_gemma at collection time — see module docstring).
_GEMMA_PAD, _GEMMA_EOS, _GEMMA_BOS, _GEMMA_UNK, _GEMMA_MASK = 0, 1, 2, 3, 4

# Verified real Gemma-4 single-char piece ids for the 20 AAs + 5 ambiguity codes (+ the
# three separators). Used to assert the REAL map; the model tests use a small remap instead
# so the config vocab can stay tiny.
_REAL_AA_IDS = {
    "A": 236776, "C": 236780, "D": 236796, "E": 236788, "F": 236811, "G": 236823,
    "H": 236814, "I": 236777, "K": 236855, "L": 236798, "M": 236792, "N": 236797,
    "P": 236791, "Q": 236935, "R": 236794, "S": 236773, "T": 236774, "V": 236847,
    "W": 236824, "Y": 236874, "X": 236917, "B": 236799, "U": 236836, "Z": 236953,
    "O": 236806, ".": 236761, "-": 236772, "|": 236909,
}


class _RealStub:
    """Returns the verified real Gemma ids for AA/ambiguity letters; UNK otherwise."""
    unk_token_id = _GEMMA_UNK

    def convert_tokens_to_ids(self, tok):
        return _REAL_AA_IDS.get(tok, self.unk_token_id)


class _SmallStub:
    """Maps each non-special VOCAB token to a distinct SMALL Gemma id (>=5) so a tiny config
    vocab suffices and the test model stays fast. UNK (id 3) for anything unmapped."""
    unk_token_id = _GEMMA_UNK

    def __init__(self):
        self._m, nxt = {}, 5
        for tok in data.VOCAB:
            if tok in ("<cls>", "<pad>", "<eos>", "<unk>", "<mask>"):
                continue
            self._m[tok] = nxt
            nxt += 1
        self.max_id = nxt - 1

    def convert_tokens_to_ids(self, tok):
        return self._m.get(tok, self.unk_token_id)


def _small_letter_model(vocab: int):
    """A tiny random GemmaLetterMLM whose logit width is `vocab` (>= the stub's max id).
    Imports models_gemma lazily (callers are already past the gemma4_available skip)."""
    import models_gemma as mg
    cfg = mg.gemma4_e4b_text_config(
        vocab_size=vocab, vocab_size_per_layer_input=vocab,
        hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=32, global_head_dim=32,
        hidden_size_per_layer_input=32, sliding_window=512, max_position_embeddings=512,
        tie_word_embeddings=True,
        layer_types=["sliding_attention", "full_attention"],
    )
    return mg.GemmaLetterMLM.from_scratch(cfg, tokenizer=_SmallStub(), attn_impl="eager")


# --------------------------------------------------------------------------- #
# 1. The protein -> Gemma id map + is_aa mask.
# --------------------------------------------------------------------------- #
def test_protein_to_gemma_map_and_is_aa(gemma4_available):
    if not gemma4_available:
        pytest.skip("Gemma arms run under `ml`")
    import models_gemma as mg
    p2g, is_aa = mg.build_protein_to_gemma(tokenizer=_RealStub())
    assert len(p2g) == mg.PROTEIN_VOCAB_SIZE == 64 and len(is_aa) == 64

    # specials -> Gemma specials (NOT amino-acid columns)
    assert p2g[data.CLS] == mg.GEMMA_BOS == _GEMMA_BOS and not is_aa[data.CLS]
    assert p2g[data.PAD] == mg.GEMMA_PAD == _GEMMA_PAD and not is_aa[data.PAD]
    assert p2g[data.EOS] == mg.GEMMA_EOS == _GEMMA_EOS and not is_aa[data.EOS]
    assert p2g[data.UNK] == mg.GEMMA_UNK == _GEMMA_UNK and not is_aa[data.UNK]
    assert p2g[data.MASK] == mg.GEMMA_MASK == _GEMMA_MASK and not is_aa[data.MASK]

    # per-letter mapping for "MAGV" -> the verified single-char piece ids
    for letter, gid in (("M", 236792), ("A", 236776), ("G", 236823), ("V", 236847)):
        assert p2g[data.TOK2ID[letter]] == gid

    # is_aa: True for exactly the 20 standard AAs + 5 ambiguity codes (25), False elsewhere
    assert sum(is_aa) == 25
    for pid in range(data.AA_MIN, data.AA_MAX):           # 20 standard
        assert is_aa[pid]
    for amb in ("X", "B", "U", "Z", "O"):                 # 5 ambiguity codes
        assert is_aa[data.TOK2ID[amb]]
    for sep in (".", "-", "|"):                           # separators NOT in the AA support
        assert not is_aa[data.TOK2ID[sep]]
    assert not any(is_aa[33:])                            # padded columns never AA


# --------------------------------------------------------------------------- #
# 2. Output remap: TRAIN returns full 64-wide unclipped; EVAL restricts to AAs.
# --------------------------------------------------------------------------- #
def test_remap_train_unclipped_eval_restricted(gemma4_available):
    if not gemma4_available:
        pytest.skip("Gemma arms run under `ml`")
    import models_gemma as mg
    torch.manual_seed(0)
    stub = _SmallStub()
    model = _small_letter_model(vocab=stub.max_id + 4)
    ids = torch.randint(data.AA_MIN, data.AA_MAX, (2, 12))
    aa = model.aa_col_mask
    neg = mg.GemmaLetterMLM.NEG

    model.train()
    tr = model(ids)
    assert tr.shape == (2, 12, 64)
    # nothing is clipped in train mode: every column (incl. non-AA) is finite & not -1e4
    assert torch.isfinite(tr).all()
    assert (tr[..., ~aa] > neg / 2).all(), "non-AA columns clipped in TRAIN"

    model.eval()
    ev = model(ids)
    assert torch.isfinite(ev[..., aa]).all()              # AA columns finite
    assert (ev[..., ~aa] <= neg + 1).all(), "non-AA not clipped in EVAL"


# --------------------------------------------------------------------------- #
# 3. Regression: a masked UNK target must NOT spike the training loss.
# --------------------------------------------------------------------------- #
def test_unk_target_does_not_spike_train_loss(gemma4_available):
    if not gemma4_available:
        pytest.skip("Gemma arms run under `ml`")
    torch.manual_seed(0)
    stub = _SmallStub()
    model = _small_letter_model(vocab=stub.max_id + 4).train()

    # a sequence with one masked position whose ORIGINAL residue was unknown -> label = UNK.
    # data.SPECIAL_IDS excludes UNK, so the masker can legitimately produce this target.
    ids = torch.full((1, 8), data.TOK2ID["A"])
    ids[0, 3] = data.MASK
    labels = torch.full((1, 8), -100)
    labels[0, 3] = data.UNK

    logits = model(ids)                                   # train mode -> unclipped
    loss = F.cross_entropy(logits.reshape(-1, 64), labels.reshape(-1), ignore_index=-100)
    assert torch.isfinite(loss), "UNK-target loss is non-finite"
    # with the OLD always-clip behavior this would be ~1e4 (UNK column forced to -1e4);
    # unclipped training keeps it on the normal ~ln(vocab) scale.
    assert loss.item() < 50.0, f"UNK-target loss spiked to {loss.item():.1f} (clip regression)"


# --------------------------------------------------------------------------- #
# 4. Factory path + packing isolation (uses the real tokenizer; skips only if it is
#    genuinely unavailable — a pre-check, so real build/forward regressions still FAIL).
# --------------------------------------------------------------------------- #
def test_factory_forward_shape_and_packing(gemma4_available, cpu_device):
    if not gemma4_available:
        pytest.skip("Gemma arms run under `ml`")
    import models_gemma as mg
    import models

    # Pre-check ONLY the tokenizer dependency: if the Gemma tokenizer cannot be loaded
    # (offline / not cached), skip; otherwise any build_model failure below is a REAL bug.
    from transformers import AutoTokenizer
    try:
        AutoTokenizer.from_pretrained("google/gemma-4-E2B")
    except Exception as e:                                # noqa: BLE001 - tokenizer fetch only
        pytest.skip(f"Gemma tokenizer unavailable offline: {type(e).__name__}: {e}")

    model, forward_fn, meta = models.build_model(
        "gemma-letter", "matched-small", device=cpu_device, attn_impl="eager")
    assert meta["arm"] == "gemma-letter" and meta["is_causal"] is False
    assert meta["keep_everything"] is True and meta["gemma_vocab_size"] == mg.GEMMA_FULL_VOCAB
    assert all(p.device.type == "cpu" for p in model.parameters())

    # two packed segments in each row; a change in segment 1 must not touch segment 0.
    torch.manual_seed(0)
    B, T = 2, 16
    ids = torch.randint(data.AA_MIN, data.AA_MAX, (B, T))
    seq_id = torch.zeros(B, T, dtype=torch.long)
    seq_id[:, 8:] = 1
    a = forward_fn({"input_ids": ids, "seq_id": seq_id})
    assert a.shape == (B, T, 64)

    ids2 = ids.clone()
    ids2[:, 12] = data.TOK2ID["W"]
    b = forward_fn({"input_ids": ids2, "seq_id": seq_id})
    assert (a[:, :8] - b[:, :8]).abs().max().item() == 0.0, "packing leak across segments"
    assert (a[:, 8:] - b[:, 8:]).abs().max().item() > 0.0, "segment 1 did not respond"
