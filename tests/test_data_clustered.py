"""Tests for the balanced-diversity (cluster-structured) loader (src/data_clustered.py).

Validates the ONE thing that differs from the i.i.d. PackedMLM — the cluster-structured index
stream — plus that the reused packing/masking/collate still produce valid batches, and the
eligibility filtering (>= M members so we draw M distinct homologs without replacement).

CPU-only, offline: builds a tiny synthetic packed store (.bin/.idx) + a synthetic CSR cluster
index (contiguous equal-size clusters). No real UniRef data needed.
"""
from __future__ import annotations

import random

import numpy as np
import pytest
import torch

import data
from data_packed import PackedConfig
import data_clustered as dc


def _make_store(tmp_path, n_seqs=120, seqlen=12, seed=0):
    """Write a synthetic <prefix>.bin/.idx: each seq = [CLS] + (seqlen-2) AAs + [EOS]."""
    rng = random.Random(seed)
    toks, offs = [], [0]
    for _ in range(n_seqs):
        seq = [data.CLS] + [rng.randint(data.AA_MIN, data.AA_MAX - 1) for _ in range(seqlen - 2)] + [data.EOS]
        toks.extend(seq)
        offs.append(len(toks))
    prefix = str(tmp_path / "store")
    np.array(toks, dtype=np.uint8).tofile(prefix + ".bin")
    np.array(offs, dtype=np.int64).tofile(prefix + ".idx")
    return prefix


def _make_clusters(n_seqs, n_clusters):
    """CSR index: n_clusters contiguous equal-size clusters covering the first per*n_clusters seqs.
    Returns (offsets, members, per) and a row->cluster lookup."""
    per = n_seqs // n_clusters
    offsets = np.arange(0, per * n_clusters + 1, per, dtype=np.int64)
    members = np.arange(per * n_clusters, dtype=np.int64)
    row2cluster = members // per
    return offsets, members, per, row2cluster


def test_cluster_index_stream_draws_homolog_runs(tmp_path):
    prefix = _make_store(tmp_path, n_seqs=120, seqlen=12)
    offsets, members, per, row2cluster = _make_clusters(120, n_clusters=10)  # 10 clusters x 12
    cfg = PackedConfig(prefix=prefix, max_len=64, mask_rate=0.15, seed=0, steps=50)
    M = 8
    ds = dc.ClusteredPackedMLM(cfg, offsets, members, members_per_cluster=M, min_members=M)
    assert ds.eligible.size == 10                                  # all clusters have 12 >= 8

    rng = np.random.default_rng(0)
    stream = ds._cluster_index_stream(rng)
    draws = [next(stream) for _ in range(4 * M)]                   # 4 homolog sets
    for s in range(4):
        grp = draws[s * M:(s + 1) * M]
        clusters = {int(row2cluster[r]) for r in grp}
        assert len(clusters) == 1, f"homolog set {s} spans multiple clusters: {clusters}"
        assert len(set(grp)) == M, f"homolog set {s} drew duplicates (should be without replacement)"


def test_clustered_loader_emits_valid_batches(tmp_path):
    prefix = _make_store(tmp_path, n_seqs=120, seqlen=12)
    offsets, members, per, _ = _make_clusters(120, n_clusters=10)
    loader = dc.make_clustered_loader(prefix, offsets, members, batch_size=4,
                                      members_per_cluster=8, min_members=8,
                                      max_len=64, mask_rate=0.15, seed=0, steps=20, num_workers=0)
    nbatches = 0
    for b in loader:                                              # collate runs its own guards
        assert b["input_ids"].shape == b["labels"].shape == b["seq_id"].shape
        assert b["input_ids"].shape[1] == 64
        assert b["key_padding_mask"].any(dim=1).all()             # no all-padding row
        # masked targets only on real tokens
        assert bool(((b["labels"] != -100) <= b["key_padding_mask"]).all())
        nbatches += 1
    assert nbatches >= 1


def test_eligibility_filter_and_errors(tmp_path):
    prefix = _make_store(tmp_path, n_seqs=120, seqlen=12)
    # clusters of size 12; M=8 -> all eligible; M=20 -> none eligible -> error
    offsets, members, per, _ = _make_clusters(120, n_clusters=10)
    cfg = PackedConfig(prefix=prefix, max_len=64, mask_rate=0.15, seed=0, steps=10)
    ds = dc.ClusteredPackedMLM(cfg, offsets, members, members_per_cluster=8)
    assert ds.eligible.size == 10
    with pytest.raises(ValueError):
        dc.ClusteredPackedMLM(cfg, offsets, members, members_per_cluster=20)   # no 20-member cluster
    # a member row index outside the store must be rejected (both ends)
    bad_hi = members.copy(); bad_hi[-1] = 999
    with pytest.raises(ValueError):
        dc.ClusteredPackedMLM(cfg, offsets, bad_hi, members_per_cluster=8)
    bad_neg = members.copy(); bad_neg[0] = -1            # negative -> numpy would index from the end
    with pytest.raises(ValueError):
        dc.ClusteredPackedMLM(cfg, offsets, bad_neg, members_per_cluster=8)


def test_malformed_csr_offsets_rejected(tmp_path):
    prefix = _make_store(tmp_path, n_seqs=120, seqlen=12)
    offsets, members, per, _ = _make_clusters(120, n_clusters=10)
    cfg = PackedConfig(prefix=prefix, max_len=64, mask_rate=0.15, seed=0, steps=10)
    # offsets[0] != 0
    bad0 = offsets.copy(); bad0[0] = 1
    with pytest.raises(ValueError):
        dc.ClusteredPackedMLM(cfg, bad0, members, members_per_cluster=8)
    # non-monotonic offsets
    nonmono = offsets.copy(); nonmono[5], nonmono[6] = nonmono[6], nonmono[5]
    with pytest.raises(ValueError):
        dc.ClusteredPackedMLM(cfg, nonmono, members, members_per_cluster=8)
    # offsets[-1] != len(members)
    badend = offsets.copy(); badend[-1] = offsets[-1] + 7
    with pytest.raises(ValueError):
        dc.ClusteredPackedMLM(cfg, badend, members, members_per_cluster=8)
    # FRACTIONAL (non-integral) inputs must be rejected, not silently truncated
    frac_off = offsets.astype(np.float64); frac_off[5] += 0.5
    with pytest.raises(ValueError):
        dc.ClusteredPackedMLM(cfg, frac_off, members, members_per_cluster=8)
    frac_mem = members.astype(np.float64); frac_mem[0] = 2.7
    with pytest.raises(ValueError):
        dc.ClusteredPackedMLM(cfg, offsets, frac_mem, members_per_cluster=8)
    # integral-valued floats (e.g. from a parquet/np pipeline) are fine
    dc.ClusteredPackedMLM(cfg, offsets.astype(np.float64), members.astype(np.float64),
                          members_per_cluster=8)
