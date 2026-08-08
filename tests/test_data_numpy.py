"""Parity tests for the torch-free NumPy data loader used by JAX benchmarks."""
from __future__ import annotations

import numpy as np
import pytest
import torch

import data_clustered
import data_numpy
import data_packed
import train


def _assert_batch_equal(torch_batch, numpy_batch):
    for key in ("input_ids", "labels", "seq_id", "key_padding_mask"):
        expected = torch_batch[key].numpy()
        actual = numpy_batch[key]
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        assert np.array_equal(actual, expected), key
    assert data_numpy.batch_signature(numpy_batch) == train._batch_stream_signature(torch_batch)


def _torchify(numpy_batch):
    return {key: torch.from_numpy(value) for key, value in numpy_batch.items()}


def test_numpy_random_loader_is_deterministic_but_fresh():
    kwargs = dict(batch_size=4, max_len=64, mask_rate=0.15, seed=101, steps=3)
    batches_a = list(data_numpy.make_random_loader(**kwargs))
    batches_b = list(data_numpy.make_random_loader(**kwargs))

    assert len(batches_a) == 3
    for a, b in zip(batches_a, batches_b):
        for key in ("input_ids", "labels", "seq_id", "key_padding_mask"):
            assert np.array_equal(a[key], b[key]), key

    assert not np.array_equal(batches_a[0]["input_ids"], batches_a[1]["input_ids"])
    assert data_numpy.batch_signature(batches_a[0]) == train._batch_stream_signature(
        _torchify(batches_a[0]))


@pytest.mark.parametrize("mask_rate,mask_strategy", [(0.15, "mask"), (0.30, "mask"), (0.15, "bert")])
def test_numpy_packed_loader_matches_torch_loader(tiny_packed_corpus, mask_rate, mask_strategy):
    kwargs = dict(batch_size=3, max_len=128, mask_rate=mask_rate, mask_strategy=mask_strategy,
                  seed=17, steps=18)
    torch_loader = data_packed.make_packed_loader(
        tiny_packed_corpus, num_workers=0, **kwargs)
    numpy_loader = data_numpy.make_packed_loader(tiny_packed_corpus, **kwargs)

    for torch_batch, numpy_batch in zip(torch_loader, numpy_loader):
        _assert_batch_equal(torch_batch, numpy_batch)


@pytest.mark.parametrize("mask_rate,mask_strategy", [(0.15, "mask"), (0.30, "mask"), (0.15, "bert")])
def test_numpy_clustered_loader_matches_torch_loader(tiny_packed_corpus, mask_rate, mask_strategy):
    n_seqs = data_packed.PackedCorpus(tiny_packed_corpus).n_seqs
    per = n_seqs // 2
    offsets = np.arange(0, per * 2 + 1, per, dtype=np.int64)
    members = np.arange(per * 2, dtype=np.int64)
    kwargs = dict(batch_size=2, members_per_cluster=2, min_members=2,
                  max_len=128, mask_rate=mask_rate, mask_strategy=mask_strategy, seed=23, steps=16)

    torch_loader = data_clustered.make_clustered_loader(
        tiny_packed_corpus, offsets, members, num_workers=0, **kwargs)
    numpy_loader = data_numpy.make_clustered_loader(
        tiny_packed_corpus, offsets, members, **kwargs)

    for torch_batch, numpy_batch in zip(torch_loader, numpy_loader):
        _assert_batch_equal(torch_batch, numpy_batch)
