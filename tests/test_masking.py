"""MLM masking tests — the 15% masking contract for BOTH strategies, on both loaders.

Two corruption strategies are exercised:
  * ``mask``  (DEFAULT, = ESMC): every selected residue -> <mask> (pure-[MASK], no corruption).
  * ``bert``  (= ESM-1b/ESM-2/BERT): of the selected, 80% -> <mask>, 10% -> a random std AA,
    10% left unchanged.

Pure CPU, no CUDA, tiny synthetic inputs (the GPU is busy with the 2B run). Nothing here
allocates a tensor on a non-CPU device, instantiates a model, or downloads anything, so it is
collected and run by a bare ``pytest`` under either env.

Env routing: every test here is PURE (torch + numpy + ``src/data.py`` / ``src/data_packed.py``,
which import neither ``esm`` nor ``transformers``), so they run identically under BOTH
``/home/cyrus/miniconda3/envs/ml/bin/python`` and
``/home/cyrus/miniconda3/envs/protein-esm/bin/python``.

What is asserted, over a LARGE sample of masked positions, for EACH strategy:
  * masked fraction of residue positions ~= 15% (within tolerance over the sample);
  * STRATEGY SPLIT: ``mask`` -> 100% <mask>; ``bert`` -> ~80/10/10 (<mask> / random std-AA / unchanged);
  * labels are -100 everywhere except selected positions, where label == original id;
  * <cls>/<pad>/<eos>/<mask> are NEVER labeled and never *chosen* as a target;
  * any non-mask target input is a standard AA in [4, 24) (never a special / out-of-range id);
  * no trivial leak: a non-target position is byte-identical to the original; for ``mask`` the
    answer is NEVER visible at a target, for ``bert`` it is visible only on the intended ~10% slice.

The bug guarded here (history item (d)): masking that leaks / uses the wrong rate / masks
special tokens / silently ignores the strategy flag. Sample sizes are sized so the statistical
bands are tight but flake-free under a fixed seed.
"""
from __future__ import annotations

import random
import sys
from collections import Counter

import pytest

# Project convention: put repo src/ on sys.path. conftest already does this once for
# every test; we repeat the documented idiom so this file is self-contained/explicit.
sys.path.insert(0, "src")

import data  # noqa: E402  (after sys.path tweak)
import data_packed  # noqa: E402


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
# data_packed reuses data.mask_tokens verbatim (imported at module load), so the two
# loaders share ONE masking implementation. We assert that here (so a future fork that
# silently diverges the two masking paths trips a test) and then sample heavily from
# both the direct function and each loader, under both strategies.
RESIDUE_SPECIALS = data.SPECIAL_IDS  # {CLS, PAD, EOS, MASK}


def _residue_positions(ids):
    """Indices of maskable positions: everything except <cls> (0) and <eos> (last)."""
    return range(1, len(ids) - 1)


def _accumulate(input_ids, labels, ids, stats):
    """Fold one (input_ids, labels, original ids) triple into the running stats Counter.

    Records, per maskable residue position: whether it was selected (label != -100), and
    if so which outcome it took (mask / unchanged / random-AA). Also bookkeeps non-target
    leakage and special-token violations. ``ids`` is the ORIGINAL (pre-mask) token list.
    Strategy-agnostic: under ``mask`` everything lands in the ``mask80`` bucket.
    """
    assert len(input_ids) == len(labels) == len(ids)
    last = len(ids) - 1
    for i in range(len(ids)):
        lab = labels[i]
        is_residue = i not in (0, last)
        if is_residue:
            stats["n_residue"] += 1
        if lab == -100:
            # Non-target: input must be byte-identical to the original (no silent leak of
            # <mask>/random token into a position that contributes nothing to the loss).
            if input_ids[i] != ids[i]:
                stats["nontarget_modified"] += 1
            continue

        # --- this is a target (label != -100) ---
        stats["n_target"] += 1
        # Targets may only land on residue positions, never <cls>/<eos>.
        if not is_residue:
            stats["target_on_special_pos"] += 1
        # Label must equal the original token and must not be a special id.
        if lab != ids[i]:
            stats["label_ne_orig"] += 1
        if lab in RESIDUE_SPECIALS:
            stats["label_is_special"] += 1

        # Classify the outcome from (input vs original).
        inp = input_ids[i]
        if inp == data.MASK:
            stats["mask80"] += 1
        elif inp == ids[i]:
            # input unchanged. Because the original token is itself a std AA in our
            # synthetic corpus, "unchanged" is the intended ~10% leave-alone slice (bert only).
            stats["same10"] += 1
            if inp in data.STD_AA_IDS:
                stats["same10_std"] += 1
        elif inp in data.STD_AA_IDS:
            # replaced with a DIFFERENT standard amino acid (bert only).
            stats["rand10"] += 1
        else:
            # Neither <mask>, original, nor a std AA -> illegal corruption at a target.
            stats["target_illegal_input"] += 1

        # Random-replacement ids must always be standard AAs in [4, 24); record any
        # input that is a special token at a target position (would be a leak/illegal).
        if inp in RESIDUE_SPECIALS and inp != data.MASK:
            stats["target_input_special"] += 1


def _fresh_stats():
    return Counter()


# --------------------------------------------------------------------------- #
# Shared-implementation sanity: both loaders mask through the SAME function.
# --------------------------------------------------------------------------- #
def test_packed_reuses_data_mask_tokens():
    """data_packed must reuse data.mask_tokens (one masking impl, can't drift)."""
    assert data_packed.mask_tokens is data.mask_tokens
    # The canonical id constants must also agree across the two modules.
    assert (data_packed.CLS, data_packed.EOS, data_packed.PAD, data_packed.MASK) == (
        data.CLS, data.EOS, data.PAD, data.MASK)
    assert data_packed.STD_AA_IDS == data.STD_AA_IDS


def test_mask_tokens_rejects_unknown_strategy():
    """An unknown strategy must fail loudly, not silently fall back to a default."""
    rng = random.Random(0)
    ids = data.encode("LAGVSERTIDPKQNFYMHWC" * 2)
    with pytest.raises(ValueError):
        data.mask_tokens(ids, mask_rate=0.15, rng=rng, strategy="banana")


# --------------------------------------------------------------------------- #
# Core statistical contract, sampled directly from data.mask_tokens, per strategy.
# Large sample -> tight, flake-free bands under a fixed seed.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("strategy", ["mask", "bert"])
def test_mask_tokens_rate_and_split_and_labels(strategy):
    """~15% selected; correct per-strategy split; labels==orig at targets, -100 elsewhere; no leak."""
    rng = random.Random(1234)
    # Build many medium-length all-standard-AA sequences and mask each once.
    n_seqs = 4000
    seq_len = 60  # residues; +2 special -> 62 token positions, 60 maskable each
    stats = _fresh_stats()
    for _ in range(n_seqs):
        seq = "".join(rng.choice(_STD_AA_LETTERS) for _ in range(seq_len))
        ids = data.encode(seq)
        input_ids, labels = data.mask_tokens(ids, mask_rate=0.15, rng=rng, strategy=strategy)
        _accumulate(input_ids, labels, ids, stats)

    n_residue = stats["n_residue"]
    n_target = stats["n_target"]
    assert n_residue == n_seqs * seq_len  # sanity: every residue counted once

    # --- (1) hard invariants: zero tolerance (both strategies) ---
    assert stats["nontarget_modified"] == 0, "a non-target (label==-100) position was modified (leak)"
    assert stats["target_on_special_pos"] == 0, "an MLM target landed on <cls>/<eos>"
    assert stats["label_ne_orig"] == 0, "a target label != original token"
    assert stats["label_is_special"] == 0, "a special token id was used as an MLM label"
    assert stats["target_illegal_input"] == 0, (
        "a target input was neither <mask>, original, nor a std AA (illegal corruption)")
    assert stats["target_input_special"] == 0, "a non-mask special token leaked into a target input"
    # The buckets must exactly partition the targets.
    assert stats["mask80"] + stats["same10"] + stats["rand10"] == n_target
    # Every 'unchanged' slot is a std AA (our corpus is all std AAs).
    assert stats["same10_std"] == stats["same10"]

    # --- (2) masked fraction ~= 15% over the whole sample (both strategies) ---
    frac = n_target / n_residue
    # ~3.6M maskable positions; binomial sd ~= sqrt(.15*.85/N) ~= 1.9e-4. 0.01 is ~50 sd.
    assert abs(frac - 0.15) < 0.01, f"masked fraction {frac:.4f} not ~= 0.15"

    # --- (3) per-strategy split (conditioned on being a target) ---
    p_mask = stats["mask80"] / n_target
    p_same = stats["same10"] / n_target
    p_rand = stats["rand10"] / n_target
    if strategy == "mask":
        # Pure-[MASK]: EVERY target input is <mask>; the answer is never visible.
        assert stats["mask80"] == n_target, "pure-mask: not all targets became <mask>"
        assert p_same == 0.0 and p_rand == 0.0, "pure-mask must not corrupt or leave-unchanged"
    else:
        # bert 80/10/10. NOTE on the two 10% buckets: `_accumulate` classifies by INPUT vs
        # original, so a 'random' draw that happens to pick the SAME std AA as the original
        # (~1/20 of the 10% random bucket) is counted in same10, not rand10. So observed
        # same10 ~= 0.10 + 0.10/20 = 0.105 and rand10 ~= 0.095; the 0.02 band absorbs this.
        assert abs(p_mask - 0.80) < 0.02, f"<mask> share {p_mask:.3f} not ~= 0.80"
        assert abs(p_same - 0.105) < 0.02, f"unchanged share {p_same:.3f} not ~= 0.10"
        assert abs(p_rand - 0.095) < 0.02, f"random-AA share {p_rand:.3f} not ~= 0.10"


# --------------------------------------------------------------------------- #
# bert random-replacement ids are ALWAYS standard AAs in [4, 24), and over a big
# sample cover (nearly) the whole std-AA range — never a special token.
# --------------------------------------------------------------------------- #
def test_random_replacement_only_standard_aas():
    """The bert 10% 'random' bucket draws strictly from std AAs [4,24); never a special id."""
    rng = random.Random(7)
    replaced_ids = Counter()
    n_seqs = 6000
    seq_len = 50
    for _ in range(n_seqs):
        seq = "".join(rng.choice(_STD_AA_LETTERS) for _ in range(seq_len))
        ids = data.encode(seq)
        input_ids, labels = data.mask_tokens(ids, mask_rate=0.15, rng=rng, strategy="bert")
        for i in _residue_positions(ids):
            if labels[i] != -100 and input_ids[i] != data.MASK and input_ids[i] != ids[i]:
                # a genuine random replacement (input differs from both <mask> and original)
                replaced_ids[input_ids[i]] += 1

    assert replaced_ids, "no random replacements observed (sample too small?)"
    # Every replacement id is a standard amino acid in [4, 24).
    bad = {tid for tid in replaced_ids if not (data.AA_MIN <= tid < data.AA_MAX)}
    assert not bad, f"random replacement produced non-std-AA / special ids: {sorted(bad)}"
    # And none is ever a special token.
    assert not (set(replaced_ids) & set(data.SPECIAL_IDS)), "a special id appeared as a random AA"


# --------------------------------------------------------------------------- #
# Special tokens (<cls>/<pad>/<eos>/<mask>) are NEVER chosen as a target and never
# labeled — verified directly on the encoded special positions, for both strategies.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("strategy", ["mask", "bert"])
def test_special_tokens_never_masked_or_labeled(strategy):
    """<cls> (first) and <eos> (last) are never targets; no special id is ever a label."""
    rng = random.Random(99)
    n_seqs = 3000
    cls_targeted = eos_targeted = 0
    special_labels = 0
    for _ in range(n_seqs):
        seq_len = rng.randint(20, 70)
        seq = "".join(rng.choice(_STD_AA_LETTERS) for _ in range(seq_len))
        ids = data.encode(seq)
        assert ids[0] == data.CLS and ids[-1] == data.EOS
        input_ids, labels = data.mask_tokens(ids, mask_rate=0.15, rng=rng, strategy=strategy)
        if labels[0] != -100:
            cls_targeted += 1
        if labels[-1] != -100:
            eos_targeted += 1
        # <cls>/<eos> token *inputs* must also be untouched (never replaced/masked).
        assert input_ids[0] == data.CLS, "<cls> input was modified"
        assert input_ids[-1] == data.EOS, "<eos> input was modified"
        for lab in labels:
            if lab in data.SPECIAL_IDS:
                special_labels += 1
    assert cls_targeted == 0, "<cls> was selected as an MLM target"
    assert eos_targeted == 0, "<eos> was selected as an MLM target"
    assert special_labels == 0, "a special token id (<cls>/<pad>/<eos>/<mask>) was used as a label"


# --------------------------------------------------------------------------- #
# No trivial leak. ``mask``: the answer is NEVER visible at a target (the strongest
# form). ``bert``: visible only on the intended ~10% unchanged slice, bounded away
# from the "never perturb" bug signature (~100%).
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("strategy", ["mask", "bert"])
def test_no_trivial_leak(strategy):
    """Non-targets are untouched; the answer-visible share at targets matches the strategy."""
    rng = random.Random(2024)
    stats = _fresh_stats()
    for _ in range(4000):
        seq_len = rng.randint(30, 80)
        seq = "".join(rng.choice(_STD_AA_LETTERS) for _ in range(seq_len))
        ids = data.encode(seq)
        input_ids, labels = data.mask_tokens(ids, mask_rate=0.15, rng=rng, strategy=strategy)
        _accumulate(input_ids, labels, ids, stats)

    n_target = stats["n_target"]
    assert n_target > 10_000  # plenty of targets for a tight band
    # Hard: no non-target was ever perturbed (the other half of "no leak").
    assert stats["nontarget_modified"] == 0
    p_same = stats["same10"] / n_target
    if strategy == "mask":
        # Pure-[MASK]: the original is NEVER left visible at a target. Strongest no-leak guarantee.
        assert p_same == 0.0, "pure-mask left the answer visible at a target"
        assert stats["mask80"] == n_target, "pure-mask: not every target was masked"
    else:
        # The 'input == original' (answer-visible) share among targets is the 10% bucket and
        # must be near 0.10, NOT near 1.0 (which is exactly what a "never perturb" bug looks like).
        assert 0.07 < p_same < 0.13, f"unchanged share {p_same:.3f} outside expected ~0.10 band"
        # Conversely the perturbed share (mask + random) must dominate (~90%).
        p_pert = (stats["mask80"] + stats["rand10"]) / n_target
        assert p_pert > 0.85, f"perturbed share {p_pert:.3f} too low (possible silent-leak bug)"


# --------------------------------------------------------------------------- #
# Mask rate scales with the configured rate (rules out a hardcoded 0.15).
# Strategy-agnostic (selection is independent of the corruption scheme).
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("rate", [0.05, 0.15, 0.30])
def test_mask_rate_tracks_config(rate):
    """The selected fraction tracks the requested mask_rate, not a hardcoded constant."""
    rng = random.Random(int(rate * 1000))
    n_residue = n_target = 0
    for _ in range(2500):
        seq = "".join(rng.choice(_STD_AA_LETTERS) for _ in range(60))
        ids = data.encode(seq)
        _input_ids, labels = data.mask_tokens(ids, mask_rate=rate, rng=rng)
        for i in _residue_positions(ids):
            n_residue += 1
            if labels[i] != -100:
                n_target += 1
    frac = n_target / n_residue
    # ~150k positions; sd <= sqrt(.3*.7/150k) ~= 1.2e-3. 0.01 band is comfortably >5 sd.
    assert abs(frac - rate) < 0.01, f"rate={rate}: observed {frac:.4f}"


# --------------------------------------------------------------------------- #
# End-to-end through the STREAMING loader (data.UniRefMLM): same contract on
# real batches (dense tensors + attention mask + -100 on padding), per strategy.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("strategy", ["mask", "bert"])
def test_streaming_loader_masking_contract(tiny_fasta, strategy):
    """Stream many batches from data.make_loader; assert the masking contract on tensors."""
    import torch

    cfg = data.MLMConfig(fasta_path=tiny_fasta, max_len=128, mask_rate=0.15, seed=3,
                         mask_strategy=strategy)
    # num_workers=0 -> single-process, deterministic, no CUDA, no fork overhead.
    loader = data.make_loader(cfg, batch_size=4, num_workers=0)

    n_residue = n_target = 0
    mask80 = nonmask = 0  # nonmask = the combined non-<mask> bucket (bert: random-AA + unchanged)
    seen_batches = 0
    # The streaming loader is deterministic per epoch (fixed seed, single process), so
    # replaying it builds a stable sample. We assert only the IDENTIFIABLE split: the
    # <mask> share vs the rest. The bert random-AA-vs-unchanged sub-split is NOT separable
    # from input tensors on an all-std-AA corpus; the per-token invariants below are the
    # real bug-catchers and the pure-function test already pins the full split.
    for _epoch in range(60):
        for batch in loader:
            seen_batches += 1
            input_ids = batch["input_ids"]
            labels = batch["labels"]
            attn = batch["attention_mask"]
            assert input_ids.device.type == "cpu" and labels.device.type == "cpu"

            # -100 on every padding position (collate guards this too; assert here for clarity).
            assert bool((labels[~attn] == -100).all()), "label on a padding position"
            # No special id is ever a label.
            for sp in (data.CLS, data.PAD, data.EOS, data.MASK):
                assert not bool((labels == sp).any()), f"special id {sp} used as a label"

            target = labels != -100
            # Targets only on real (non-padding) tokens.
            assert bool((target <= attn).all()), "target on padding"
            # Per-row, <cls> (col 0) and <eos> (last real col) are never targets.
            for r in range(input_ids.shape[0]):
                row_real = int(attn[r].sum())
                assert labels[r, 0] == -100, "<cls> targeted"
                assert labels[r, row_real - 1] == -100, "<eos> targeted"

            # Count maskable residue positions = real tokens minus <cls> & <eos> per row.
            n_residue += int(attn.sum()) - 2 * input_ids.shape[0]
            n_target += int(target.sum())

            # Target inputs: <mask>, or (bert) a std AA. Every non-mask target input MUST be a
            # standard AA in [4,24) (the load-bearing invariant: no special token / out-of-range
            # id ever leaks into a target input).
            tgt_idx = target.nonzero(as_tuple=False)
            for r, c in tgt_idx.tolist():
                inp = int(input_ids[r, c])
                orig = int(labels[r, c])
                assert orig not in data.SPECIAL_IDS, "special id as label"
                if inp == data.MASK:
                    mask80 += 1
                else:
                    assert data.AA_MIN <= inp < data.AA_MAX, (
                        "non-mask target input is not a std AA (leak/illegal corruption)")
                    nonmask += 1

    assert seen_batches > 0 and n_target > 2000, "too few batches/targets sampled"
    frac = n_target / n_residue
    assert abs(frac - 0.15) < 0.03, f"streaming masked fraction {frac:.4f} not ~= 0.15"
    p_mask = mask80 / n_target
    if strategy == "mask":
        assert nonmask == 0, "pure-mask streaming: a non-<mask> token appeared at a target"
        assert p_mask == 1.0, f"pure-mask streaming <mask> share {p_mask:.3f} != 1.0"
    else:
        assert abs(p_mask - 0.80) < 0.05, f"streaming <mask> share {p_mask:.3f} not ~= 0.80"
        assert abs(nonmask / n_target - 0.20) < 0.05, "streaming non-mask (rand+unchanged) share off"


# --------------------------------------------------------------------------- #
# End-to-end through the PACKED loader (data_packed.PackedMLM): same contract on
# packed blocks, per strategy. Masking is per-segment, so <cls>/<eos> of EACH packed
# sequence (not just block ends) must be protected.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("strategy", ["mask", "bert"])
def test_packed_loader_masking_contract(tiny_packed_corpus, strategy):
    """Sample packed blocks; assert the masking contract incl. per-segment specials."""
    import torch

    loader = data_packed.make_packed_loader(
        tiny_packed_corpus, batch_size=4, max_len=128, mask_rate=0.15,
        seed=5, steps=4000, num_workers=0, mask_strategy=strategy)

    n_residue = n_target = 0
    mask80 = nonmask = 0  # nonmask = combined non-<mask> bucket; see streaming test
    seen = 0
    for batch in loader:
        seen += 1
        input_ids = batch["input_ids"]
        labels = batch["labels"]
        seq_id = batch["seq_id"]
        kpm = batch["key_padding_mask"]
        assert input_ids.device.type == "cpu" and labels.device.type == "cpu"

        # -100 on padding (seq_id == PAD_SEG) positions.
        pad = seq_id == data_packed.PAD_SEG
        assert bool((labels[pad] == -100).all()), "label on a PAD_SEG position"
        # No special id is ever a label.
        for sp in (data.CLS, data.PAD, data.EOS, data.MASK):
            assert not bool((labels == sp).any()), f"special id {sp} used as a label"

        target = labels != -100
        assert bool((target <= kpm).all()), "target on padding"

        # Per packed SEGMENT, the first token is <cls> and last is <eos>; neither may be
        # a target, and the <cls>/<eos> *inputs* must be untouched. Walk runs of seq_id.
        B, L = input_ids.shape
        for r in range(B):
            row = seq_id[r].tolist()
            c = 0
            while c < L:
                if row[c] == data_packed.PAD_SEG:
                    c += 1
                    continue
                seg = row[c]
                start = c
                while c < L and row[c] == seg:
                    c += 1
                end = c - 1  # inclusive
                # First/last token of the segment are this sequence's <cls>/<eos>.
                assert int(input_ids[r, start]) == data.CLS, "segment did not start with <cls>"
                assert int(input_ids[r, end]) == data.EOS, "segment did not end with <eos>"
                assert labels[r, start] == -100, "segment <cls> was targeted"
                assert labels[r, end] == -100, "segment <eos> was targeted"
                # interior residues are maskable
                n_residue += (end - start + 1) - 2

        n_target += int(target.sum())
        for r, col in target.nonzero(as_tuple=False).tolist():
            inp = int(input_ids[r, col])
            orig = int(labels[r, col])
            assert orig not in data.SPECIAL_IDS, "special id as label"
            if inp == data.MASK:
                mask80 += 1
            else:
                # non-<mask> target input (bert): every one MUST be a std AA in [4,24)
                # (no special/out-of-range leak).
                assert data.AA_MIN <= inp < data.AA_MAX, (
                    "non-mask packed target input is not a std AA (leak/illegal corruption)")
                nonmask += 1

    assert seen > 0 and n_target > 8000, "too few packed blocks/targets sampled"
    frac = n_target / n_residue
    assert abs(frac - 0.15) < 0.02, f"packed masked fraction {frac:.4f} not ~= 0.15"
    p_mask = mask80 / n_target
    if strategy == "mask":
        assert nonmask == 0, "pure-mask packed: a non-<mask> token appeared at a target"
        assert p_mask == 1.0, f"pure-mask packed <mask> share {p_mask:.3f} != 1.0"
    else:
        assert abs(p_mask - 0.80) < 0.04, f"packed <mask> share {p_mask:.3f} not ~= 0.80"
        assert abs(nonmask / n_target - 0.20) < 0.04, "packed non-mask (rand+unchanged) share off"


# Pull the 20-standard-AA alphabet from conftest's generator domain. Defined at module
# import (not a fixture) because the pure mask_tokens tests don't take fixtures; it must
# match data.VOCAB[4:24] exactly so 'random replacement' lands in [4,24) by construction.
_STD_AA_LETTERS = "LAGVSERTIDPKQNFYMHWC"
assert len(_STD_AA_LETTERS) == 20
assert {data.TOK2ID[c] for c in _STD_AA_LETTERS} == set(range(data.AA_MIN, data.AA_MAX)), (
    "synthetic AA alphabet must cover exactly the std-AA id range [4,24)")
