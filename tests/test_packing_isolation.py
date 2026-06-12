"""Packing-isolation tests: sequences packed into one row must NOT leak across
segment boundaries, yet must stay fully bidirectional *within* a segment.

This guards bug history (c): packed sequences could attend across a segment
boundary (a leak) if the per-token ``seq_id`` routing were wrong. The contract
(see ``data_packed`` module docstring): ``seq_id`` is the SINGLE source of truth
for isolation, and each arm derives its own native mask from it:
  * ESMC takes ``seq_id`` directly as ``sequence_id`` and builds the block-diagonal
    mask ``seq_id[i] == seq_id[j]`` internally (esm/layers/attention.py).
  * The Gemma wrapper builds a 4D block-diagonal *bidirectional* mask from the same
    ``seq_id`` (``GemmaProteinMLM.forward(seq_id=...)``).

The behavioural probe is the same for both arms and is the strongest possible:
build a packed row [segment A | segment B | padding], run a forward, then perturb
ONE residue inside segment B and re-run. Then assert:
  * EVERY logit in segment A is UNCHANGED (cross-segment leak == 0, atol ~1e-5) —
    if A could see B at all, perturbing B would move A's logits.
  * An EARLY position in segment B (before the perturbed one) DOES change — proving
    attention is bidirectional *within* the segment (a late token influences an
    earlier one), not merely causal.
Padding (``seq_id = PAD_SEG = -1``) forms its own isolated block and never shares a
segment id with a real token, so it cannot contaminate either real segment.

CONSTRAINTS (a 2B job owns the GPU): everything here is CPU-only and tiny. Nothing
allocates CUDA. The Gemma tests run under the ``ml`` env (transformers 5.11 w/
Gemma4); the ESMC test runs under the ``protein-esm`` env and ``importorskip``s
``esm`` so it no-ops (skips) under ``ml``. No ``slow``/``gpu`` markers are needed —
both models are built at tiny dims on CPU, no download, no CUDA.
"""
from __future__ import annotations

import random

import pytest
import torch

# conftest puts repo src/ on sys.path; these are pure-torch (no esm/transformers).
import data
from data_packed import PAD_SEG, block_diagonal_mask

# Leak tolerance: segment A logits must be byte-for-byte unchanged in principle, but
# we allow a tiny atol for non-determinism in fused kernels (eager CPU is exact, so
# this is comfortably slack). A real leak moves logits by O(1e-1) (see prototypes).
LEAK_ATOL = 1e-5
# A genuine within-segment bidirectional effect is O(1e-2..1e0); require clearly >0.
BIDIR_MIN = 1e-4


# --------------------------------------------------------------------------- #
# Shared helpers: build a deterministic packed batch and run the leak probe.
# These are model-agnostic; only the per-arm forward differs.
# --------------------------------------------------------------------------- #
def _segment(n_res: int, rng: random.Random) -> list[int]:
    """One encoded sequence: <cls> + n_res random standard AAs + <eos>."""
    return [data.CLS] + [rng.choice(data.STD_AA_IDS) for _ in range(n_res)] + [data.EOS]


def _packed_two_segments(max_len: int = 16, n_res_a: int = 6, n_res_b: int = 4,
                         seed: int = 0):
    """Build a single packed row: [segment A | segment B | padding].

    Returns (input_ids (1,L) long, seq_id (1,L) long, nA, nB) where segment A
    occupies [0, nA), segment B occupies [nA, nA+nB), and [nA+nB, L) is padding
    (PAD token, seq_id = PAD_SEG). Mirrors exactly what PackedMLM emits, but built
    directly so the test controls the boundaries (and so it needs no corpus/RNG of
    the loader). No masking is applied: we probe the *attention* isolation, not the
    masking, so clean inputs make the perturbation effect unambiguous.
    """
    rng = random.Random(seed)
    seg_a = _segment(n_res_a, rng)
    seg_b = _segment(n_res_b, rng)
    nA, nB = len(seg_a), len(seg_b)
    assert nA + nB < max_len, "leave at least one padding slot so PAD_SEG is exercised"
    n_pad = max_len - nA - nB
    ids = seg_a + seg_b + [data.PAD] * n_pad
    sid = [0] * nA + [1] * nB + [PAD_SEG] * n_pad
    input_ids = torch.tensor([ids], dtype=torch.long)
    seq_id = torch.tensor([sid], dtype=torch.long)
    return input_ids, seq_id, nA, nB


def _perturb_residue(input_ids: torch.Tensor, pos: int) -> torch.Tensor:
    """Return a copy of input_ids with the residue at `pos` swapped to a DIFFERENT
    valid standard amino-acid id (kept in [AA_MIN, AA_MAX) so it stays a real residue,
    never a special token)."""
    x = input_ids.clone()
    orig = int(x[0, pos].item())
    span = data.AA_MAX - data.AA_MIN
    x[0, pos] = data.AA_MIN + ((orig - data.AA_MIN + 1) % span)
    return x


def _assert_isolation(forward, input_ids, seq_id, nA, nB):
    """Run the leak probe against a `forward(input_ids, seq_id) -> logits (1,L,V)`.

    Perturb a residue in the MIDDLE of segment B, then assert:
      * segment A logits are unchanged within LEAK_ATOL (no cross-segment leak);
      * an EARLY segment-B position (before the perturbed one) changes by > BIDIR_MIN
        (bidirectional within the segment).
    Also sanity-checks the perturbed position itself moved (the input really changed).
    """
    with torch.no_grad():
        base = forward(input_ids, seq_id)
        # Perturb a residue strictly inside segment B (skip its <cls> at nA and <eos>
        # at nA+nB-1). pos is the 3rd token of B -> there is an earlier B residue at nA+1.
        pos_b = nA + 2
        assert nA + 1 < pos_b < nA + nB - 1, "perturbed pos must be an interior B residue"
        x_pert = _perturb_residue(input_ids, pos_b)
        pert = forward(x_pert, seq_id)

    assert base.shape == pert.shape and base.shape[1] == input_ids.shape[1]

    # (1) No cross-segment leak: every segment-A logit is unchanged.
    delta_a = (base[0, :nA] - pert[0, :nA]).abs().max().item()
    assert delta_a <= LEAK_ATOL, (
        f"CROSS-SEGMENT LEAK: perturbing segment B moved segment A logits by "
        f"{delta_a:.3e} (> atol {LEAK_ATOL:.0e}). seq_id isolation is broken.")

    # (2) Within-segment bidirectionality: an EARLY B position (before pos_b) moves.
    early_b = nA + 1
    delta_b_early = (base[0, early_b] - pert[0, early_b]).abs().max().item()
    assert delta_b_early > BIDIR_MIN, (
        f"segment B is not bidirectional: perturbing a later B residue did not move an "
        f"earlier B position (delta {delta_b_early:.3e} <= {BIDIR_MIN:.0e}). A late->early "
        f"effect is the bidirectional signature; ~0 would mean causal/leaky masking.")

    # (sanity) the perturbed position itself moved — the input edit took effect.
    delta_b_at = (base[0, pos_b] - pert[0, pos_b]).abs().max().item()
    assert delta_b_at > BIDIR_MIN, (
        f"perturbed position {pos_b} did not change ({delta_b_at:.3e}); the input edit "
        f"had no effect — the probe is not exercising attention.")


# --------------------------------------------------------------------------- #
# Pure-data check (runs in BOTH envs): the oracle block-diagonal mask derived
# from seq_id is itself isolated. Cheap guard that PAD_SEG never bridges segments.
# --------------------------------------------------------------------------- #
def test_block_diagonal_mask_isolates_segments():
    """`block_diagonal_mask` (the seq_id->{may attend} oracle) must be block-diagonal:
    no True entry ever crosses a segment boundary, and padding attends to nothing
    real. This is the reference the per-arm masks must agree with — a pure-torch
    sanity check with no model, so it runs under both `ml` and `protein-esm`."""
    _ids, seq_id, nA, nB = _packed_two_segments(max_len=16, n_res_a=6, n_res_b=4)
    allowed = block_diagonal_mask(seq_id)  # (1, L, L) bool, True = may attend
    a = slice(0, nA)
    b = slice(nA, nA + nB)
    pad = slice(nA + nB, seq_id.shape[1])
    # No A<->B attention either direction.
    assert not bool(allowed[0, a, b].any()), "segment A may attend into segment B"
    assert not bool(allowed[0, b, a].any()), "segment B may attend into segment A"
    # Real tokens may not attend to padding, and padding may not attend to real tokens.
    assert not bool(allowed[0, a, pad].any()), "segment A may attend into padding"
    assert not bool(allowed[0, pad, a].any()), "padding may attend into segment A"
    # Within a segment, attention is fully connected (bidirectional, dense block).
    assert bool(allowed[0, a, a].all()), "segment A is not fully self-connected"
    assert bool(allowed[0, b, b].all()), "segment B is not fully self-connected"


# --------------------------------------------------------------------------- #
# Arm 2/3 — Gemma (ml env). Uses the tiny_gemma_config fixture, which SKIPS under
# protein-esm (no Gemma4 in esm's transformers fork). CPU-only, no download.
# --------------------------------------------------------------------------- #
def test_gemma_packing_isolation_no_leak(tiny_gemma_config, cpu_device):
    """Gemma bidirectional MLM: packed segment A must not see segment B, but a late
    B residue must influence an earlier B position. Built at tiny dims on CPU
    (device='cpu'), eager attention, eval() to drop dropout — exact and reproducible.
    """
    import models_gemma as mg

    torch.manual_seed(0)
    model = mg.GemmaProteinMLM.from_scratch(tiny_gemma_config, attn_impl="eager")
    model = model.to(cpu_device)
    model.eval()
    assert model.config.is_causal is False, "Gemma arm must be bidirectional (is_causal=False)"

    input_ids, seq_id, nA, nB = _packed_two_segments(max_len=16, n_res_a=6, n_res_b=4)
    input_ids = input_ids.to(cpu_device)
    seq_id = seq_id.to(cpu_device)

    def forward(x, sid):
        return model(x, seq_id=sid)

    _assert_isolation(forward, input_ids, seq_id, nA, nB)


def test_gemma_packing_isolation_batched(tiny_gemma_config, cpu_device):
    """Same isolation guarantee in a B>1 batch where rows have DIFFERENT segment
    layouts — catches a leak that only manifests when several packed rows are
    batched (mask must be built per-row from seq_id, not shared). CPU-only.
    """
    import models_gemma as mg

    torch.manual_seed(0)
    model = mg.GemmaProteinMLM.from_scratch(tiny_gemma_config, attn_impl="eager")
    model = model.to(cpu_device).eval()

    # Row 0: A(6)+B(4)+pad ; Row 1: A(4)+B(6)+pad  -> different boundaries per row.
    r0_ids, r0_sid, nA0, nB0 = _packed_two_segments(max_len=16, n_res_a=6, n_res_b=4, seed=0)
    r1_ids, r1_sid, nA1, nB1 = _packed_two_segments(max_len=16, n_res_a=4, n_res_b=6, seed=1)
    input_ids = torch.cat([r0_ids, r1_ids], dim=0).to(cpu_device)
    seq_id = torch.cat([r0_sid, r1_sid], dim=0).to(cpu_device)

    with torch.no_grad():
        base = model(input_ids, seq_id=seq_id)
        # Perturb an interior B residue in row 1 ONLY; row 0 must be untouched, and
        # row 1's segment A must not see row 1's segment B.
        pos_b1 = nA1 + 2
        x = input_ids.clone()
        x[1] = _perturb_residue(input_ids[1:2], pos_b1)[0]
        pert = model(x, seq_id=seq_id)

    # Row 0 entirely unchanged (independent batch row).
    d_row0 = (base[0] - pert[0]).abs().max().item()
    assert d_row0 <= LEAK_ATOL, f"perturbing row 1 changed row 0 by {d_row0:.3e} (batch leak)"
    # Row 1 segment A unchanged (no cross-segment leak within the row).
    d_r1_a = (base[1, :nA1] - pert[1, :nA1]).abs().max().item()
    assert d_r1_a <= LEAK_ATOL, f"row1 segment A leaked from segment B by {d_r1_a:.3e}"
    # Row 1 early segment-B position moved (bidirectional within segment).
    d_r1_b_early = (base[1, nA1 + 1] - pert[1, nA1 + 1]).abs().max().item()
    assert d_r1_b_early > BIDIR_MIN, (
        f"row1 segment B not bidirectional (early-pos delta {d_r1_b_early:.3e})")


# --------------------------------------------------------------------------- #
# Arm 1 — ESMC (protein-esm env). importorskip('esm') -> SKIPS under ml. seq_id is
# routed straight to ESMC's `sequence_id`; ESMC builds seq_id[i]==seq_id[j] itself.
# CPU-only (device='cpu'), tiny dims, no flash attention.
# --------------------------------------------------------------------------- #
def test_esmc_packing_isolation_no_leak(cpu_device):
    """ESMC-arch bidirectional encoder: routing the packed `seq_id` to ESMC's
    `sequence_id` must isolate segment A from segment B while staying bidirectional
    within a segment. ESMC builds the block-diagonal mask `seq_id[i]==seq_id[j]`
    internally, so this verifies the data_packed->ESMC contract end-to-end.

    Runs ONLY under the protein-esm env (importorskip('esm') skips it under ml).
    Tiny ESMC (d_model 128 / 2 heads / 2 layers), CPU-only, use_flash_attn=False
    (flash needs a bool mask + CUDA; we want the eager seq_id-equality path on CPU).
    """
    pytest.importorskip("esm")  # ESMC arm only exists in the protein-esm env.
    from esm.models.esmc import ESMC
    from esm.tokenization import EsmSequenceTokenizer

    torch.manual_seed(0)
    net = ESMC(d_model=128, n_heads=2, n_layers=2,
               tokenizer=EsmSequenceTokenizer(), use_flash_attn=False).to(cpu_device)
    net.eval()

    input_ids, seq_id, nA, nB = _packed_two_segments(max_len=16, n_res_a=6, n_res_b=4)
    input_ids = input_ids.to(cpu_device)
    seq_id = seq_id.to(cpu_device)

    def forward(x, sid):
        # seq_id IS the sequence_id ESMC consumes (data_packed/models.py contract).
        return net(sequence_tokens=x, sequence_id=sid).sequence_logits

    _assert_isolation(forward, input_ids, seq_id, nA, nB)
