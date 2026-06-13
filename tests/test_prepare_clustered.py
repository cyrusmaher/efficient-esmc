"""Test the cluster-index builder (src/prepare_clustered.build): parquet -> store + ur50 CSR.

Builds a tiny synthetic parquet (3 UniRef50 clusters of sizes 3/2/1) and checks the .bin/.idx
store + the CSR cluster index group rows by ur50_id correctly, and that the store decodes back to
the input sequences. Offline; needs pyarrow (present in the `ml` env that runs the Gemma arms).
"""
from __future__ import annotations

import pytest
import numpy as np

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
import prepare_clustered as pc          # noqa: E402  (conftest puts src/ on path)
import data                              # noqa: E402
from data_packed import PackedCorpus     # noqa: E402


def _seq(ch, n=25):
    return ch * n   # n>=min_len(20); ch is a valid AA letter


def test_builder_groups_by_ur50_and_store_decodes(tmp_path):
    # 3 clusters, first-seen order A(3 rows), B(2), C(1) -> gids 0,1,2
    rows = [("A", _seq("A")), ("A", _seq("C")), ("A", _seq("D")),
            ("B", _seq("E")), ("B", _seq("F")),
            ("C", _seq("G"))]
    pqpath = str(tmp_path / "shard.parquet")
    pq.write_table(pa.table({
        "ur50_id": [r[0] for r in rows],
        "ur90_id": [f"UR90_{i}" for i in range(len(rows))],
        "sequence": [r[1] for r in rows],
    }), pqpath)

    out = str(tmp_path / "store")
    n_seqs, n_tokens, n_clusters = pc.build(pqpath, out, min_len=20, max_len=512)
    assert n_seqs == 6 and n_clusters == 3

    coff = np.load(out + ".cluster_offsets.npy")
    cmem = np.load(out + ".cluster_members.npy")
    # CSR: cluster sizes 3,2,1 in first-seen order
    assert coff.tolist() == [0, 3, 5, 6]
    # cluster 0 = the rows whose ur50 was "A" (rows 0,1,2); etc.
    assert sorted(cmem[coff[0]:coff[1]].tolist()) == [0, 1, 2]
    assert sorted(cmem[coff[1]:coff[2]].tolist()) == [3, 4]
    assert sorted(cmem[coff[2]:coff[3]].tolist()) == [5]

    # store decodes: row 0 should be <cls> + 25x 'A' + <eos>
    corpus = PackedCorpus(out)
    assert corpus.n_seqs == 6
    ids = corpus.get(0)
    assert ids[0] == data.CLS and ids[-1] == data.EOS
    assert ids[1:-1] == [data.TOK2ID["A"]] * 25


def test_builder_filters_short_sequences(tmp_path):
    rows = [("A", _seq("A", 25)), ("A", _seq("C", 10)),   # 2nd is < min_len 20 -> dropped
            ("B", _seq("E", 25))]
    pqpath = str(tmp_path / "shard.parquet")
    pq.write_table(pa.table({
        "ur50_id": [r[0] for r in rows],
        "ur90_id": [f"UR90_{i}" for i in range(len(rows))],
        "sequence": [r[1] for r in rows],
    }), pqpath)
    out = str(tmp_path / "store")
    n_seqs, _, n_clusters = pc.build(pqpath, out, min_len=20, max_len=512)
    assert n_seqs == 2 and n_clusters == 2   # the 10-mer dropped; A and B remain (1 each)
