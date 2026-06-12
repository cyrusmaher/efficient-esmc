"""ProteinGym variant-effect eval tests — pure CPU, deterministic stub model.

Covers `src/eval_proteingym.py` (Methods §7: ESM masked-marginal scoring,
`logP(mut|ctx) − logP(wt|ctx)`, consistent across the bidirectional-MLM arms). These
tests do NOT touch the GPU, do NOT download anything, and do NOT depend on the real
ProteinGym data on disk — they build tiny in-memory assays / CSVs and a deterministic
stub `forward_fn`. So they all run by default under `ml`.

Env routing (see conftest / pytest.ini):
  * Pure-eval logic (parse_mutant, load_variants drop rules, the masked-marginal math,
    spearman, the forward_fn contract) imports only `torch` + the repo `data` vocab, so
    it runs in BOTH envs — but is collected by default under
    `/home/cyrus/miniconda3/envs/ml/bin/python` (transformers env). Nothing here needs
    `esm`; there is no ESMC-only test in this file (the scorer is model-agnostic at the
    function boundary and is exercised via a stub, not a real arm).
  * `test_esmc_forward_fn_contract_smoke` is the ONLY test that touches a real arm. It is
    marked `slow` (instantiates an ESMC model => multi-GB / heavy) AND guards with
    `pytest.importorskip("esm")`, so it is skipped by default everywhere and only runs
    under `/home/cyrus/miniconda3/envs/protein-esm/bin/python -m pytest -m slow`.

Bug-prevention intent: the scorer's whole correctness rests on (1) the 1-based ProteinGym
position mapping to token index `pos+1` (after `<cls>`), (2) dropping variants whose WT
residue disagrees with `target_seq` or that fall past truncation (else we'd silently index
the wrong residue), and (3) the exact masked-marginal sum. Each is asserted below.
"""
from __future__ import annotations

import csv
import math
import os

import pytest
import torch

# conftest puts repo src/ on sys.path; project convention is also `sys.path.insert(0, "src")`.
import sys  # noqa: E402

sys.path.insert(0, "src")

import eval_proteingym as E  # noqa: E402
from data import VOCAB, TOK2ID, encode, MASK  # noqa: E402

VOCAB_SIZE = len(VOCAB)


# --------------------------------------------------------------------------- #
# Deterministic stub forward_fn.
#
# Contract the scorer calls (eval_proteingym §docstring + _logits_at_positions):
#     forward_fn(input_ids: LongTensor (B, T), attention_mask: BoolTensor (B, T))
#       -> logits  (B, T, vocab)
# The stub returns logits that depend ONLY on the token-position index t (NOT on the
# masked token), so the expected log_softmax at any position is computable by hand and
# every call is reproducible. We also record each call so a test can assert the exact
# (shape, dtype) contract the scorer relies on.
# --------------------------------------------------------------------------- #
def _position_logits(T: int) -> torch.Tensor:
    """Fixed (T, vocab) logits: row t, vocab v -> (t+1)*(v+1)*0.001. Distinct per (t, v)."""
    t = torch.arange(1, T + 1, dtype=torch.float32).unsqueeze(1)   # (T, 1)
    v = torch.arange(1, VOCAB_SIZE + 1, dtype=torch.float32).unsqueeze(0)  # (1, vocab)
    return t * v * 0.001


class RecordingStub:
    """A deterministic forward_fn that records every (shape, dtypes, masked-slots) call."""

    def __init__(self):
        self.calls: list[dict] = []

    def __call__(self, input_ids, attention_mask):
        B, T = input_ids.shape
        masked_slots = [
            (input_ids[r] == MASK).nonzero().flatten().tolist() for r in range(B)
        ]
        self.calls.append(
            {
                "shape": (B, T),
                "ids_dtype": input_ids.dtype,
                "attn_dtype": attention_mask.dtype,
                "attn_shape": tuple(attention_mask.shape),
                "masked_slots": masked_slots,
            }
        )
        logits = _position_logits(T)            # (T, vocab)
        return logits.unsqueeze(0).expand(B, T, VOCAB_SIZE).contiguous()


def _expected_lsm(token_index: int, T: int) -> torch.Tensor:
    """Hand-computed log_softmax of the stub's logits row at a given token index."""
    return torch.log_softmax(_position_logits(T)[token_index], dim=-1)


# --------------------------------------------------------------------------- #
# parse_mutant: single and :-joined multi-mutants, 1-based -> 0-based.
# --------------------------------------------------------------------------- #
def test_parse_mutant_single():
    assert E.parse_mutant("A30Q") == [("A", 29, "Q")]


def test_parse_mutant_multi_colon_joined():
    # ':'-joined double mutant; each token is wt/1-based-pos/mut.
    assert E.parse_mutant("D672V:V710G") == [("D", 671, "V"), ("V", 709, "G")]


def test_parse_mutant_is_one_based_off_by_one():
    # The whole eval hinges on 1-based ProteinGym positions; pos 1 -> index 0.
    (wt, pos, mut), = E.parse_mutant("M1V")
    assert (wt, pos, mut) == ("M", 0, "V")


def test_parse_mutant_multidigit_position():
    (wt, pos, mut), = E.parse_mutant("G1234A")
    assert pos == 1233  # 1234 - 1


def test_parse_mutant_empty_token_raises():
    # A trailing ':' -> empty sub -> ValueError, so load_variants filters that row out.
    with pytest.raises(ValueError):
        E.parse_mutant("A30Q:")


# --------------------------------------------------------------------------- #
# 1-based position -> token index pos+1 (AFTER <cls>). Asserted two ways:
#   (a) directly: encode() puts <cls> at index 0, so residue pos -> token pos+1;
#   (b) operationally: masked mode masks token slot pos+1 (observed via the stub).
# --------------------------------------------------------------------------- #
def test_position_maps_to_token_index_pos_plus_one_in_encoding():
    seq = "ACDEF"
    ids = encode(seq)  # <cls> + residues + <eos>
    # 1-based ProteinGym pos p -> 0-based residue pos p-1 -> token index (p-1)+1 = p.
    for p_one_based, residue in enumerate(seq, start=1):
        (_wt, pos0, _mut), = E.parse_mutant(f"{residue}{p_one_based}{residue}")
        token_index = pos0 + 1
        assert token_index == p_one_based
        assert ids[token_index] == TOK2ID[residue]  # the residue really sits there


def test_masked_mode_masks_token_slot_pos_plus_one():
    seq = "ACDEF"
    base_ids = encode(seq)
    stub = RecordingStub()
    # residue positions 0,2,4 -> token slots 1,3,5
    E._logits_at_positions(stub, base_ids, [0, 2, 4], device="cpu", batch_size=32, mode="masked")
    masked = sorted(s for call in stub.calls for slots in call["masked_slots"] for s in slots)
    assert masked == [1, 3, 5]


def test_logits_at_positions_uses_token_index_pos_plus_one():
    # The returned log-prob vector at residue pos must be the log_softmax of the stub's
    # logits row at token index pos+1 (not pos), in BOTH modes.
    seq = "ACDEF"
    base_ids = encode(seq)
    T = len(base_ids)
    stub = RecordingStub()
    for mode in ("masked", "wt"):
        out = E._logits_at_positions(stub, base_ids, [0, 2, 4], "cpu", 32, mode)
        for p in (0, 2, 4):
            assert torch.allclose(out[p], _expected_lsm(p + 1, T)), (mode, p)


# --------------------------------------------------------------------------- #
# load_variants drops: malformed rows, WT-residue mismatch vs target_seq,
# and out-of-range positions. (Truncation-window drop is tested separately.)
# --------------------------------------------------------------------------- #
def _write_assay_csv(tmp_path, rows) -> str:
    path = os.path.join(str(tmp_path), "assay.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["mutant", "DMS_score"])
        for r in rows:
            w.writerow(r)
    return path


def test_load_variants_drops_wt_mismatch_and_out_of_range(tmp_path):
    seq = "MKL"
    rows = [
        ("M1A", "0.5"),   # WT M == seq[0] -> KEEP
        ("K1A", "0.2"),   # claims WT K at pos 1 but seq[0]=M -> DROP (mismatch)
        ("L3V", "0.9"),   # WT L == seq[2] -> KEEP
        ("A9V", "0.1"),   # pos 8 >= len(seq)=3 -> DROP (out of range)
        ("Z1A", "0.0"),   # claims WT Z at pos 0 but seq[0]=M -> DROP (mismatch)
    ]
    assay = E.Assay("X", seq, _write_assay_csv(tmp_path, rows))
    subs_list, scores = E.load_variants(assay)
    assert subs_list == [[("M", 0, "A")], [("L", 2, "V")]]
    assert scores == [0.5, 0.9]


def test_load_variants_drops_unparseable_rows(tmp_path):
    seq = "MKL"
    rows = [
        ("M1A", "0.5"),     # ok
        ("garbage", "0.3"),  # int() fails -> ValueError -> DROP
        ("L3V", "not_a_float"),  # float(score) fails -> ValueError -> DROP
    ]
    assay = E.Assay("X", seq, _write_assay_csv(tmp_path, rows))
    subs_list, scores = E.load_variants(assay)
    assert subs_list == [[("M", 0, "A")]]
    assert scores == [0.5]


def test_load_variants_multi_mutant_dropped_if_any_sub_mismatches(tmp_path):
    seq = "MKLP"
    rows = [
        ("M1A:L3V", "0.7"),   # both WT match (M@0, L@2) -> KEEP
        ("M1A:K3V", "0.4"),   # second sub claims K@2 but seq[2]=L -> DROP whole variant
    ]
    assay = E.Assay("X", seq, _write_assay_csv(tmp_path, rows))
    subs_list, scores = E.load_variants(assay)
    assert subs_list == [[("M", 0, "A"), ("L", 2, "V")]]
    assert scores == [0.7]


# --------------------------------------------------------------------------- #
# Truncation: variants whose mutated position falls past (max_len - 2) are dropped.
# --------------------------------------------------------------------------- #
def test_truncate_drops_variants_past_window():
    seq = "A" * 30
    subs_list = [E.parse_mutant("A1G"), E.parse_mutant("A25G"), E.parse_mutant("A30G")]
    # max_len=12 -> keep 10 residues (indices 0..9). pos 0 in; pos 24, 29 out.
    kept_seq, keep_mask = E._truncate_seq(seq, subs_list, max_len=12)
    assert len(kept_seq) == 10
    assert keep_mask == [True, False, False]


def test_truncate_keeps_all_when_seq_fits():
    seq = "ACDEFGHIKL"  # 10 residues
    subs_list = [E.parse_mutant("A1G"), E.parse_mutant("L10G")]
    kept_seq, keep_mask = E._truncate_seq(seq, subs_list, max_len=1022)
    assert kept_seq == seq
    assert keep_mask == [True, True]


# --------------------------------------------------------------------------- #
# Masked-marginal scoring math: score = Σ_p [ logP(mut_p) − logP(wt_p) ], computed
# at the masked position, and multi-mutants accumulate over their positions.
# Verified end-to-end through score_assay against a hand computation off the stub.
# --------------------------------------------------------------------------- #
def _masked_marginal_by_hand(seq, subs, T):
    s = 0.0
    for wt, pos, mut in subs:
        lsm = _expected_lsm(pos + 1, T)  # masked mode -> logits row at token pos+1
        s += float(lsm[TOK2ID[mut]] - lsm[TOK2ID[wt]])
    return s


def test_masked_marginal_single_and_multi_accumulate(tmp_path):
    seq = "ACDEF"
    rows = [
        ("A1G", "10.0"),         # single
        ("A1G:D3K", "20.0"),     # double -> sum of the two per-position deltas
        ("E4W", "30.0"),         # single, different position
    ]
    assay = E.Assay("TOY", seq, _write_assay_csv(tmp_path, rows))
    stub = RecordingStub()
    T = len(encode(seq))  # 7

    # Hand-computed predictions in load order.
    subs_all = [E.parse_mutant("A1G"), E.parse_mutant("A1G:D3K"), E.parse_mutant("E4W")]
    expected = [_masked_marginal_by_hand(seq, s, T) for s in subs_all]

    # The double-mutant must equal the sum of its two singles' per-position deltas.
    d_a1g = _masked_marginal_by_hand(seq, E.parse_mutant("A1G"), T)
    d_d3k = _masked_marginal_by_hand(seq, E.parse_mutant("D3K"), T)
    assert math.isclose(expected[1], d_a1g + d_d3k, rel_tol=0, abs_tol=1e-9)

    # Reproduce score_assay's prediction vector exactly (it Spearman-correlates this
    # against DMS_score; we re-derive `pred` the same way the function builds it).
    subs_list, dms_scores = E.load_variants(assay)
    kept_seq, keep_mask = E._truncate_seq(seq, subs_list, 1022)
    subs_list = [s for s, k in zip(subs_list, keep_mask) if k]
    dms_scores = [d for d, k in zip(dms_scores, keep_mask) if k]
    base_ids = encode(kept_seq)
    all_pos = sorted({pos for subs in subs_list for _, pos, _ in subs})
    pos_logits = E._logits_at_positions(stub, base_ids, all_pos, "cpu", 32, "masked")
    pred = []
    for subs in subs_list:
        pred.append(sum(float(pos_logits[pos][TOK2ID[mut]] - pos_logits[pos][TOK2ID[wt]])
                        for wt, pos, mut in subs))
    assert dms_scores == [10.0, 20.0, 30.0]
    for got, exp in zip(pred, expected):
        assert math.isclose(got, exp, rel_tol=0, abs_tol=1e-6)


def test_score_assay_end_to_end_spearman(tmp_path):
    # Full score_assay path: load -> truncate -> masked-marginal -> spearman vs DMS_score.
    seq = "ACDEFGHIKL"
    rows = [("A1G", "1.0"), ("C2K", "2.0"), ("E4W", "3.0"), ("G6P", "4.0")]
    assay = E.Assay("TOY", seq, _write_assay_csv(tmp_path, rows))
    stub = RecordingStub()
    res = E.score_assay(stub, assay, mode="masked", device="cpu", batch_size=2, max_len=1022)
    assert res["dms_id"] == "TOY"
    assert res["mode"] == "masked"
    assert res["n_variants"] == 4

    # Independently recompute pred + spearman and compare.
    T = len(encode(seq))
    subs_all = [E.parse_mutant(m) for m, _ in rows]
    pred = [_masked_marginal_by_hand(seq, s, T) for s in subs_all]
    dms = [1.0, 2.0, 3.0, 4.0]
    assert math.isclose(res["spearman"], E.spearman(pred, dms), rel_tol=0, abs_tol=1e-12)


def test_score_assay_no_scorable_variants_returns_nan(tmp_path):
    seq = "MKL"
    rows = [("K1A", "0.5"), ("A9V", "0.2")]  # both dropped (mismatch / out of range)
    assay = E.Assay("EMPTY", seq, _write_assay_csv(tmp_path, rows))
    stub = RecordingStub()
    res = E.score_assay(stub, assay, mode="masked", device="cpu", batch_size=4, max_len=1022)
    assert res["n_variants"] == 0
    assert math.isnan(res["spearman"])
    assert stub.calls == []  # never even ran a forward


# --------------------------------------------------------------------------- #
# spearman helper matches known values (and scipy where available).
# --------------------------------------------------------------------------- #
def test_spearman_monotonic_is_one():
    assert E.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)


def test_spearman_antitonic_is_minus_one():
    assert E.spearman([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)


def test_spearman_known_tied_value():
    # Classic example with a tie in b; scipy.stats.spearmanr gives 0.8207826816681233.
    a = [1, 2, 3, 4, 5]
    b = [5, 6, 7, 8, 7]
    assert E.spearman(a, b) == pytest.approx(0.8207826816681233, abs=1e-12)


def test_spearman_degenerate_returns_nan():
    assert math.isnan(E.spearman([1.0], [2.0]))          # n < 2
    assert math.isnan(E.spearman([1, 1, 1], [1, 2, 3]))  # zero variance in a


def test_spearman_matches_scipy_if_available():
    pytest.importorskip("scipy")
    from scipy.stats import spearmanr

    a = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0]
    b = [2.0, 7.0, 1.0, 8.0, 2.0, 8.0, 1.0, 8.0]
    assert E.spearman(a, b) == pytest.approx(spearmanr(a, b).correlation, abs=1e-12)


# --------------------------------------------------------------------------- #
# forward_fn(input_ids, attention_mask) -> logits CONTRACT.
# This is exactly what the scorer calls; assert the shapes/dtypes it relies on.
# --------------------------------------------------------------------------- #
def test_forward_fn_contract_masked_mode(tmp_path):
    # masked mode: input_ids is (B, T) Long, attention_mask is (B, T) Bool, B = #distinct
    # positions in a batch; logits indexed as logits[r, p+1].
    seq = "ACDEF"
    base_ids = encode(seq)
    T = len(base_ids)
    stub = RecordingStub()
    E._logits_at_positions(stub, base_ids, [0, 1, 2, 3], "cpu", batch_size=2, mode="masked")
    assert stub.calls, "scorer never invoked forward_fn"
    for call in stub.calls:
        B, t = call["shape"]
        assert t == T
        assert 1 <= B <= 2                      # batched by batch_size=2
        assert call["ids_dtype"] == torch.long
        assert call["attn_dtype"] == torch.bool
        assert call["attn_shape"] == call["shape"]  # attention_mask matches input_ids shape


def test_forward_fn_contract_wt_mode():
    # wt mode: a SINGLE forward of the unmasked WT (B=1), no MASK token inserted.
    seq = "ACDEF"
    base_ids = encode(seq)
    stub = RecordingStub()
    E._logits_at_positions(stub, base_ids, [0, 2, 4], "cpu", batch_size=32, mode="wt")
    assert len(stub.calls) == 1
    call = stub.calls[0]
    assert call["shape"][0] == 1                       # exactly one forward
    assert call["ids_dtype"] == torch.long
    assert call["attn_dtype"] == torch.bool
    assert call["masked_slots"] == [[]]                # WT mode masks nothing


def test_forward_fn_only_needs_two_positional_args():
    # The adapter the arms wrap to is `(input_ids, attention_mask) -> logits`. A plain
    # 2-arg callable (no kwargs, no model object) must suffice for the scorer.
    seq = "ACDE"
    base_ids = encode(seq)
    received = {}

    def bare_forward(input_ids, attention_mask):
        received["ok"] = True
        B, T = input_ids.shape
        return torch.zeros(B, T, VOCAB_SIZE)

    E._logits_at_positions(bare_forward, base_ids, [0, 1], "cpu", 32, "masked")
    assert received.get("ok") is True


# --------------------------------------------------------------------------- #
# CPU-only / no-CUDA intent (the 2B job owns the GPU).
# --------------------------------------------------------------------------- #
def test_cpu_only_no_cuda_allocated(cpu_device):
    assert cpu_device == "cpu"
    seq = "ACDEF"
    base_ids = encode(seq)
    stub = RecordingStub()
    out = E._logits_at_positions(stub, base_ids, [0, 1], cpu_device, 32, "masked")
    for v in out.values():
        assert v.device.type == "cpu"


# --------------------------------------------------------------------------- #
# ESMC arm forward_fn contract smoke (env protein-esm only). Marked `slow`
# (instantiates a real ESMC model) + importorskip("esm"): skipped by default
# everywhere; runs only under
#   /home/cyrus/miniconda3/envs/protein-esm/bin/python -m pytest \
#       tests/test_eval_proteingym.py -m slow
# --------------------------------------------------------------------------- #
@pytest.mark.slow
def test_esmc_forward_fn_contract_smoke(cpu_device):
    pytest.importorskip("esm")  # only the protein-esm env; no-op skip under `ml`
    # Build the ESMC adapter the CLI uses and assert it honors the
    # (input_ids, attention_mask) -> logits (B, T, vocab) contract on CPU.
    forward_fn = E._build_esmc_forward_fn(checkpoint=None, device=cpu_device, size="matched-small")
    seq = "ACDEFGHIKL"
    ids = torch.tensor([encode(seq)], dtype=torch.long, device=cpu_device)
    attn = torch.ones_like(ids, dtype=torch.bool)
    logits = forward_fn(ids, attn)
    assert logits.shape[0] == 1
    assert logits.shape[1] == ids.shape[1]
    assert logits.shape[2] == VOCAB_SIZE
    assert logits.device.type == "cpu"
