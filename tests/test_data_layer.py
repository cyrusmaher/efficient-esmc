"""Data-layer tests for the protein-LM arch comparison (pure CPU, no CUDA).

Covers the on-disk corpus + packed/shuffled loader path that BOTH arms consume,
guarding the data-side bugs from the project's bug history:

  * (c) packed sequences attending across a segment boundary (seq_id routing) —
        here we assert the corpus/packing invariants that the per-arm masks are
        built from (offsets monotone, seq_id segments contiguous & isolated,
        padding fully isolated).
  * (d) masking leaking / wrong rate / masking special tokens — the streaming
        and packed loaders reuse data.mask_tokens; we check rate, that <cls>/<eos>
        are never targets, and that labels never carry a special id.
  * (e) the two arms receiving DIFFERENT batches across envs — we pin
        reproducibility: same seed -> byte-identical batches (a proxy for
        cross-env identity, since the packed loader imports only torch+numpy+data
        and runs identically in `ml` and `protein-esm`), different seed -> differ.

These also lock the prepare_uniref.py <-> data.py encode contract (idx cumulative,
idx[0]==0, idx[-1]==n_tokens, len==n_seqs+1; each sequence decodes to
<cls>+residues+<eos>) and that data_packed reads back the SAME tokens.

ALL CPU-only. Nothing here imports esm/transformers or touches CUDA; the whole
module runs unchanged under both conda envs (it only needs torch + numpy + the
repo's src/), so there is no env-gating and nothing is marked slow/gpu.

Project test convention (also done in conftest.py): src/ is on sys.path, so
`import data`, `import data_packed`, `import prepare_uniref` resolve directly.
"""
from __future__ import annotations

import sys
import os

# Project convention (conftest.py already does this; repeated here so the module
# also imports when collected directly). Absolute path -> CWD-independent.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np
import torch

import data
import data_packed
import prepare_uniref


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _build_corpus_from_fasta(tiny_fasta: str, tmp_path) -> str:
    """Run prepare_uniref.build on the synthetic FASTA -> <prefix>.bin/.idx.

    Returns the prefix. Uses the SAME defaults as the real pipeline (min_len=20,
    max_len=512) so the two short synthetic sequences are filtered exactly as in
    production.
    """
    prefix = os.path.join(str(tmp_path), "prep_corpus")
    n_seqs, n_tokens = prepare_uniref.build(
        tiny_fasta, prefix, limit=None,
        min_len=prepare_uniref.DEFAULT_MIN_LEN,
        max_len=prepare_uniref.DEFAULT_MAX_LEN,
    )
    assert n_seqs > 0 and n_tokens > 0
    return prefix


def _batches(prefix: str, *, seed: int, max_len: int = 128, steps: int = 12,
             batch_size: int = 4):
    """Materialize every batch of a packed loader (num_workers=0 -> single, seeded
    deterministic stream)."""
    loader = data_packed.make_packed_loader(
        prefix, batch_size=batch_size, max_len=max_len,
        mask_rate=0.15, seed=seed, steps=steps, num_workers=0,
    )
    return list(loader)


def _batches_equal(a, b) -> bool:
    if len(a) != len(b):
        return False
    for p, q in zip(a, b):
        for key in ("input_ids", "labels", "seq_id"):
            if not torch.equal(p[key], q[key]):
                return False
    return True


# --------------------------------------------------------------------------- #
# prepare_uniref.py -> .bin/.idx invariants  (encode contract, idx structure)
# --------------------------------------------------------------------------- #
def test_prepare_uniref_builds_bin_and_idx(tiny_fasta, tmp_path):
    """prepare_uniref.build produces both files; .bin is uint8 and as many bytes
    as tokens (uint8 -> 1 byte/token); .idx is int64."""
    prefix = _build_corpus_from_fasta(tiny_fasta, tmp_path)
    bin_path, idx_path = prefix + ".bin", prefix + ".idx"
    assert os.path.exists(bin_path) and os.path.exists(idx_path)

    tokens = np.fromfile(bin_path, dtype=np.uint8)
    idx = np.fromfile(idx_path, dtype=np.int64)
    # uint8 corpus: byte count == token count, and max id fits in a uint8.
    assert os.path.getsize(bin_path) == len(tokens)
    assert int(tokens.max()) < 256
    assert idx.dtype == np.int64


def test_idx_is_cumulative_offsets(tiny_fasta, tmp_path, synthetic_records):
    """idx[0]==0, idx[-1]==n_tokens, len(idx)==n_seqs+1, and idx is strictly
    increasing (cumulative offsets, one positive-length segment per kept seq)."""
    prefix = _build_corpus_from_fasta(tiny_fasta, tmp_path)
    tokens = np.fromfile(prefix + ".bin", dtype=np.uint8)
    idx = np.fromfile(prefix + ".idx", dtype=np.int64)

    n_kept = sum(1 for _u, _t, seq in synthetic_records if len(seq) >= 20)
    assert n_kept > 0
    assert idx[0] == 0
    assert idx[-1] == len(tokens)            # last offset == total token count
    assert len(idx) == n_kept + 1            # n_seqs + 1 entries
    # Strictly increasing -> every sequence has positive length, none empty.
    assert bool((np.diff(idx) > 0).all())


def test_each_sequence_decodes_to_cls_residues_eos(tiny_fasta, tmp_path, synthetic_records):
    """Each on-disk sequence equals data.encode(residues) == <cls>+residues+<eos>,
    and the residue tokens round-trip back to the original synthetic AA string.

    Locks the prepare_uniref.py <-> data.py encode contract (a drift here would
    silently change the corpus content vs. the streaming loader)."""
    prefix = _build_corpus_from_fasta(tiny_fasta, tmp_path)
    tokens = np.fromfile(prefix + ".bin", dtype=np.uint8).astype(np.int64)
    idx = np.fromfile(prefix + ".idx", dtype=np.int64)

    kept = [(u, t, seq) for (u, t, seq) in synthetic_records if len(seq) >= 20]
    assert len(kept) == len(idx) - 1

    id2tok = {i: tok for tok, i in data.TOK2ID.items()}
    for k, (_uid, _taxid, seq) in enumerate(kept):
        seg = tokens[idx[k]: idx[k + 1]].tolist()
        # Exactly the canonical encoder's output.
        assert seg == data.encode(seq)
        # Structure: starts <cls>, ends <eos>, residues in between.
        assert seg[0] == data.CLS
        assert seg[-1] == data.EOS
        residues = "".join(id2tok[i] for i in seg[1:-1])
        assert residues == seq                       # round-trips to the AA string


# --------------------------------------------------------------------------- #
# data_packed reads the SAME tokens as the .bin/.idx written by prepare_uniref
# --------------------------------------------------------------------------- #
def test_packed_corpus_reads_same_tokens(tiny_fasta, tmp_path):
    """data_packed.PackedCorpus exposes byte-identical tokens/offsets to what
    prepare_uniref wrote, and PackedCorpus.get(k) == the raw .bin slice."""
    prefix = _build_corpus_from_fasta(tiny_fasta, tmp_path)
    raw_tokens = np.fromfile(prefix + ".bin", dtype=np.uint8)
    raw_idx = np.fromfile(prefix + ".idx", dtype=np.int64)

    corpus = data_packed.PackedCorpus(prefix)
    assert corpus.n_seqs == len(raw_idx) - 1
    assert np.array_equal(np.asarray(corpus.offsets), raw_idx)
    assert np.array_equal(np.asarray(corpus.tokens), raw_tokens)
    for k in range(corpus.n_seqs):
        a, b = int(raw_idx[k]), int(raw_idx[k + 1])
        assert corpus.get(k) == raw_tokens[a:b].astype(np.int64).tolist()


def test_packed_corpus_matches_conftest_fixture(tiny_packed_corpus, tiny_fasta, tmp_path):
    """The conftest `tiny_packed_corpus` (built directly via data.encode) is
    token-identical to a corpus built through the real prepare_uniref pipeline —
    i.e. the fixture is a faithful stand-in for the on-disk corpus."""
    fixture = data_packed.PackedCorpus(tiny_packed_corpus)
    pipeline = data_packed.PackedCorpus(_build_corpus_from_fasta(tiny_fasta, tmp_path))
    assert fixture.n_seqs == pipeline.n_seqs
    assert np.array_equal(np.asarray(fixture.offsets), np.asarray(pipeline.offsets))
    assert np.array_equal(np.asarray(fixture.tokens), np.asarray(pipeline.tokens))


# --------------------------------------------------------------------------- #
# Packing: fills max_len with minimal padding, no cross-segment contamination
# --------------------------------------------------------------------------- #
def test_packing_fills_with_minimal_padding(tiny_packed_corpus):
    """Every emitted block's padding is strictly less than the longest sequence
    length: a block is only closed early because the NEXT sampled sequence didn't
    fit, so the leftover tail is < max(seq_len). (If packing right-padded each row
    to the batch max instead of packing, padding would routinely exceed this.)"""
    corpus = data_packed.PackedCorpus(tiny_packed_corpus)
    max_seq = int(corpus.lengths.max())
    max_len = 128
    assert max_seq <= max_len

    batches = _batches(tiny_packed_corpus, seed=7, max_len=max_len, steps=16)
    assert batches, "loader produced no blocks"
    n_blocks = 0
    for b in batches:
        kpm = b["key_padding_mask"]            # (B, L) True = real token
        for row in kpm:
            n_real = int(row.sum())
            pad = max_len - n_real
            assert pad < max_seq, (
                f"block padding {pad} >= longest seq {max_seq}: packing left more "
                "padding than necessary (a whole extra sequence would have fit)")
            assert n_real >= 1                  # never an all-padding row
            n_blocks += 1
    assert n_blocks >= len(batches)


def test_packing_seq_ids_isolate_segments(tiny_packed_corpus):
    """seq_id is the single routing signal both arms turn into a block-diagonal
    mask. Assert it can't leak: each real run is a contiguous ascending segment
    (0,1,2,...), padding carries PAD_SEG, and the oracle block-diagonal mask never
    connects two different segments (bug (c))."""
    max_len = 128
    batches = _batches(tiny_packed_corpus, seed=11, max_len=max_len, steps=16)
    for b in batches:
        seq_id = b["seq_id"]                   # (B, L)
        kpm = b["key_padding_mask"]
        # Padding positions <-> PAD_SEG, real positions <-> non-negative segment.
        assert torch.equal(seq_id == data_packed.PAD_SEG, ~kpm)
        for row, real in zip(seq_id, kpm):
            real_ids = row[real].tolist()
            if not real_ids:
                continue
            # Segments start at 0 and increase by 1 between distinct runs; within a
            # run the id is constant (contiguous). Equivalent: the set of distinct
            # ids is exactly {0..max} and they appear as monotonic non-decreasing runs.
            assert real_ids[0] == 0
            cur = 0
            for v in real_ids:
                assert v in (cur, cur + 1), "seq_id is not contiguous/ascending"
                cur = v
            assert set(real_ids) == set(range(cur + 1))

        # Oracle block-diagonal mask: a query may attend a key ONLY within the same
        # non-padding segment -> never across a packed boundary, never to padding.
        mask = data_packed.block_diagonal_mask(seq_id)         # (B, L, L)
        same = seq_id.unsqueeze(2) == seq_id.unsqueeze(1)
        valid = seq_id != data_packed.PAD_SEG
        pair_valid = valid.unsqueeze(2) & valid.unsqueeze(1)
        assert torch.equal(mask, same & pair_valid)
        # No allowed pair crosses segments or involves padding.
        assert bool((~mask | same).all()), "mask connects two different seq_ids"
        assert bool((~mask | pair_valid).all()), "mask connects a padding position"


# --------------------------------------------------------------------------- #
# Masking contract: reused from data.mask_tokens by BOTH loaders (bug (d))
# --------------------------------------------------------------------------- #
def test_packed_masking_never_targets_special_tokens(tiny_packed_corpus):
    """labels (loss targets) only ever sit on real residue tokens — never a
    special id (<cls>/<eos>/<pad>/<mask>) and never on a padding position."""
    batches = _batches(tiny_packed_corpus, seed=5, max_len=128, steps=16)
    specials = {data.CLS, data.EOS, data.PAD, data.MASK}
    saw_target = False
    for b in batches:
        labels = b["labels"]
        kpm = b["key_padding_mask"]
        target = labels != -100
        saw_target = saw_target or bool(target.any())
        # Targets land only on real (non-padding) positions.
        assert bool((target <= kpm).all())
        # No special token id is ever a target label.
        for sp in specials:
            assert not bool((labels == sp).any())
        # Every target label is in the standard-AA id range [4, 24).
        tgt_vals = labels[target]
        if tgt_vals.numel():
            assert bool((tgt_vals >= data.AA_MIN).all() and (tgt_vals < data.AA_MAX).all())
    assert saw_target, "no MLM targets were produced (masking not exercised)"


def test_streaming_masking_rate_and_specials(tiny_fasta):
    """data.py streaming loader masks ~15% of RESIDUE positions, never <cls>/<eos>,
    and special ids never appear as labels (the original masking contract)."""
    cfg = data.MLMConfig(fasta_path=tiny_fasta, max_len=512, mask_rate=0.15, seed=0)
    ds = data.UniRefMLM(cfg)

    total_residue = 0          # maskable positions (everything except <cls>/<eos>)
    total_masked = 0
    for item in ds:
        ids = item["input_ids"]
        labels = item["labels"]
        assert labels[0] == -100 and labels[-1] == -100   # <cls>/<eos> never targets
        # Maskable positions are the interior ones.
        total_residue += len(ids) - 2
        for i, lab in enumerate(labels):
            if lab != -100:
                total_masked += 1
                assert i not in (0, len(ids) - 1)
                assert lab not in data.SPECIAL_IDS
    assert total_residue > 0
    rate = total_masked / total_residue
    # Small corpus -> loose band, but a gross leak (0% or ~100%) fails here.
    assert 0.03 < rate < 0.45, f"masking rate {rate:.3f} far from target 0.15"


def test_streaming_and_packed_encode_same_tokens(tiny_fasta, tiny_packed_corpus):
    """The streaming loader (data.py, file order) and the packed corpus
    (prepare_uniref -> data_packed) encode the SAME multiset of UNMASKED sequences:
    masking aside, both turn each kept residue string into <cls>+residues+<eos>.

    Recover the unmasked tokens from a streaming item by restoring labels at masked
    positions, then compare the sorted set of sequences to the corpus's."""
    cfg = data.MLMConfig(fasta_path=tiny_fasta, max_len=512, mask_rate=0.15, seed=0)
    stream_seqs = []
    for item in data.UniRefMLM(cfg):
        ids = list(item["input_ids"])
        for i, lab in enumerate(item["labels"]):
            if lab != -100:
                ids[i] = lab                 # undo masking -> original token
        stream_seqs.append(tuple(ids))

    corpus = data_packed.PackedCorpus(tiny_packed_corpus)
    corpus_seqs = [tuple(corpus.get(k)) for k in range(corpus.n_seqs)]
    assert sorted(stream_seqs) == sorted(corpus_seqs)


# --------------------------------------------------------------------------- #
# Reproducibility / cross-env identity (bug (e))
# --------------------------------------------------------------------------- #
def test_same_seed_byte_identical(tiny_packed_corpus):
    """Same seed -> byte-identical packed batches. The packed loader imports only
    torch+numpy+data, so this determinism is exactly what makes the two arms (run
    in different conda envs) receive IDENTICAL batches."""
    a = _batches(tiny_packed_corpus, seed=42, max_len=128, steps=16)
    b = _batches(tiny_packed_corpus, seed=42, max_len=128, steps=16)
    assert a, "loader produced no batches"
    assert _batches_equal(a, b)


def test_different_seed_differs(tiny_packed_corpus):
    """Different seeds -> different batches (the seed actually drives both the
    i.i.d. sequence sampling and the BERT masking)."""
    a = _batches(tiny_packed_corpus, seed=1, max_len=128, steps=16)
    c = _batches(tiny_packed_corpus, seed=2, max_len=128, steps=16)
    assert not _batches_equal(a, c)


def test_fixed_seed_identical_when_constructed_twice(tiny_packed_corpus):
    """Constructing two INDEPENDENT loaders with the same fixed seed yields
    identical batches (proxy for the two arms building their own loader in two
    envs and getting the same data). Distinct from the same-seed test above in
    that the loaders are built fresh, exercising no shared in-process state."""
    loader1 = data_packed.make_packed_loader(
        tiny_packed_corpus, batch_size=4, max_len=128, mask_rate=0.15,
        seed=123, steps=16, num_workers=0)
    loader2 = data_packed.make_packed_loader(
        tiny_packed_corpus, batch_size=4, max_len=128, mask_rate=0.15,
        seed=123, steps=16, num_workers=0)
    a = list(loader1)
    b = list(loader2)
    assert a and _batches_equal(a, b)


# --------------------------------------------------------------------------- #
# CPU-only guard: this module must never have allocated CUDA.
# --------------------------------------------------------------------------- #
def test_no_cuda_allocated():
    """Defensive: the 2B run owns the GPU. Nothing in the data layer should
    initialize CUDA. (If torch was built without CUDA this is trivially true.)"""
    if torch.cuda.is_available():
        assert torch.cuda.memory_allocated() == 0, "data-layer test allocated CUDA memory"
