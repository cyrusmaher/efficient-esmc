"""Torch-free packed/clustered MLM loaders used by the JAX benchmarks.

This mirrors ``data_packed.py`` and ``data_clustered.py`` for the benchmark path where the JAX
environment intentionally does not install torch. Keep the sampling, packing, and masking logic
byte-for-byte compatible with the PyTorch loaders for ``num_workers=0`` so fixed seeds produce
the same batches across frameworks.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Iterable

import numpy as np


VOCAB = ["<cls>", "<pad>", "<eos>", "<unk>",
         "L", "A", "G", "V", "S", "E", "R", "T", "I", "D", "P", "K",
         "Q", "N", "F", "Y", "M", "H", "W", "C", "X", "B", "U", "Z", "O",
         ".", "-", "|", "<mask>"]
TOK2ID = {t: i for i, t in enumerate(VOCAB)}
AA_MIN, AA_MAX = 4, 24
CLS, PAD, EOS, UNK, MASK = (TOK2ID[t] for t in ("<cls>", "<pad>", "<eos>", "<unk>", "<mask>"))
STD_AA_IDS = list(range(AA_MIN, AA_MAX))
SPECIAL_IDS = frozenset({CLS, PAD, EOS, MASK})
PAD_SEG = -1


@dataclass
class PackedConfig:
    prefix: str
    max_len: int = 512
    mask_rate: float = 0.15
    mask_strategy: str = "mask"
    seed: int = 0
    steps: int | None = None


def mask_tokens(ids: list[int], mask_rate: float, rng: random.Random,
                strategy: str = "mask") -> tuple[list[int], list[int]]:
    """Same masking semantics as ``data.mask_tokens`` without importing torch."""
    if strategy not in ("mask", "bert"):
        raise ValueError(f"unknown mask strategy '{strategy}' (expected 'mask' or 'bert')")
    input_ids = ids[:]
    labels = [-100] * len(ids)
    for i in range(1, len(ids) - 1):
        if rng.random() < mask_rate:
            labels[i] = ids[i]
            if strategy == "bert":
                r = rng.random()
                if r < 0.8:
                    input_ids[i] = MASK
                elif r < 0.9:
                    input_ids[i] = rng.choice(STD_AA_IDS)
            else:
                input_ids[i] = MASK

    for i, lab in enumerate(labels):
        if lab == -100:
            assert input_ids[i] == ids[i]
            continue
        assert i not in (0, len(ids) - 1)
        assert lab == ids[i]
        assert lab not in SPECIAL_IDS
        assert input_ids[i] == MASK or input_ids[i] in STD_AA_IDS or input_ids[i] == ids[i]
    return input_ids, labels


class PackedCorpus:
    """Read-only view of ``<prefix>.bin`` and ``<prefix>.idx``."""

    def __init__(self, prefix: str):
        bin_path, idx_path = prefix + ".bin", prefix + ".idx"
        self.tokens = np.memmap(bin_path, dtype=np.uint8, mode="r")
        self.offsets = np.fromfile(idx_path, dtype=np.int64)
        if self.offsets.ndim != 1 or len(self.offsets) < 2:
            raise ValueError("offsets array malformed (need >= 2 entries)")
        if int(self.offsets[0]) != 0:
            raise ValueError("offsets[0] must be 0")
        if int(self.offsets[-1]) != len(self.tokens):
            raise ValueError(
                f"offsets[-1]={int(self.offsets[-1])} != n_tokens={len(self.tokens)}")
        self.n_seqs = len(self.offsets) - 1
        self.lengths = np.diff(self.offsets)
        if bool((self.lengths <= 0).any()):
            raise ValueError("found a non-positive sequence length in offsets")

    def get(self, k: int) -> list[int]:
        a, b = int(self.offsets[k]), int(self.offsets[k + 1])
        return self.tokens[a:b].astype(np.int64).tolist()


class PackedMLM:
    """NumPy equivalent of ``data_packed.PackedMLM`` for ``num_workers=0``."""

    def __init__(self, cfg: PackedConfig):
        self.cfg = cfg
        self.corpus = PackedCorpus(cfg.prefix)
        if int(self.corpus.lengths.max()) > cfg.max_len:
            raise ValueError(
                f"corpus has a sequence of {int(self.corpus.lengths.max())} tokens "
                f"> max_len={cfg.max_len}; rebuild with --max-len <= {cfg.max_len}")

    def _emit(self, packed: list[int], seg: list[int], py_rng: random.Random) -> dict:
        L = self.cfg.max_len
        input_ids = [PAD] * L
        labels = [-100] * L
        seq_id = [PAD_SEG] * L

        n = len(packed)
        i = 0
        while i < n:
            j = i
            while j < n and seg[j] == seg[i]:
                j += 1
            sub = packed[i:j]
            m_in, m_lab = mask_tokens(
                sub, self.cfg.mask_rate, py_rng, strategy=self.cfg.mask_strategy)
            input_ids[i:j] = m_in
            labels[i:j] = m_lab
            seq_id[i:j] = seg[i:j]
            i = j

        for p in range(L):
            sid = seq_id[p]
            if p < n:
                assert 0 <= sid < n
            else:
                assert sid == PAD_SEG
                assert labels[p] == -100
                assert input_ids[p] == PAD
        assert n >= 1
        return {"input_ids": input_ids, "labels": labels, "seq_id": seq_id}

    def _index_stream(self, np_rng: np.random.Generator) -> Iterable[int]:
        while True:
            yield int(np_rng.integers(0, self.corpus.n_seqs))

    def __iter__(self):
        seed = self.cfg.seed
        np_rng = np.random.default_rng(seed)
        py_rng = random.Random(seed)
        L = self.cfg.max_len
        total_steps = self.cfg.steps if self.cfg.steps is not None else self.corpus.n_seqs

        stream = self._index_stream(np_rng)
        packed: list[int] = []
        seg: list[int] = []
        next_seg = 0
        emitted = 0
        while emitted < total_steps:
            k = next(stream)
            ids = self.corpus.get(k)
            ln = len(ids)
            if len(packed) + ln > L:
                if packed:
                    yield self._emit(packed, seg, py_rng)
                    emitted += 1
                    if emitted >= total_steps:
                        break
                packed, seg, next_seg = [], [], 0
            packed.extend(ids)
            seg.extend([next_seg] * ln)
            next_seg += 1

        if emitted < total_steps and packed:
            yield self._emit(packed, seg, py_rng)


class ClusteredPackedMLM(PackedMLM):
    """NumPy equivalent of ``data_clustered.ClusteredPackedMLM`` for ``num_workers=0``."""

    def __init__(self, cfg: PackedConfig, cluster_offsets, cluster_members,
                 members_per_cluster: int = 8, min_members: int | None = None):
        super().__init__(cfg)

        def _as_int_array(x, name):
            a = np.asarray(x)
            if not np.issubdtype(a.dtype, np.integer):
                if not (np.issubdtype(a.dtype, np.floating)
                        and np.all(np.isfinite(a)) and np.all(a == np.floor(a))):
                    raise ValueError(f"{name} must be integer-valued (got dtype {a.dtype})")
            return np.ascontiguousarray(a, dtype=np.int64)

        self.coff = _as_int_array(cluster_offsets, "cluster_offsets")
        self.cmem = _as_int_array(cluster_members, "cluster_members")
        if self.coff.ndim != 1 or self.coff.size < 2:
            raise ValueError("cluster_offsets must be 1D with >= 2 entries (>= 1 cluster)")
        if int(self.coff[0]) != 0:
            raise ValueError("cluster_offsets[0] must be 0 (CSR)")
        if not bool((np.diff(self.coff) >= 0).all()):
            raise ValueError("cluster_offsets must be nondecreasing (CSR)")
        if int(self.coff[-1]) != self.cmem.size:
            raise ValueError(
                f"cluster_offsets[-1]={int(self.coff[-1])} != len(cluster_members)={self.cmem.size}")
        if self.cmem.ndim != 1:
            raise ValueError("cluster_members must be 1D")
        if self.cmem.size and (int(self.cmem.min()) < 0
                               or int(self.cmem.max()) >= self.corpus.n_seqs):
            raise ValueError(
                f"cluster_members has a row index outside [0, n_seqs={self.corpus.n_seqs})")
        self.M = int(members_per_cluster)
        if self.M < 1:
            raise ValueError(f"members_per_cluster must be >= 1, got {self.M}")
        floor = self.M if min_members is None else max(self.M, int(min_members))
        sizes = np.diff(self.coff)
        self.eligible = np.nonzero(sizes >= floor)[0].astype(np.int64)
        if self.eligible.size == 0:
            raise ValueError(
                f"no clusters with >= {floor} members (max cluster size {int(sizes.max(initial=0))})")

    def _index_stream(self, np_rng: np.random.Generator) -> Iterable[int]:
        M = self.M
        E = self.eligible
        while True:
            g = int(E[np_rng.integers(0, E.size)])
            lo, hi = int(self.coff[g]), int(self.coff[g + 1])
            members = self.cmem[lo:hi]
            sel = np_rng.choice(members, size=M, replace=False) if (hi - lo) >= M else members
            for k in sel:
                yield int(k)


def collate(batch: list[dict]) -> dict[str, np.ndarray]:
    input_ids = np.asarray([b["input_ids"] for b in batch], dtype=np.int64)
    labels = np.asarray([b["labels"] for b in batch], dtype=np.int64)
    seq_id = np.asarray([b["seq_id"] for b in batch], dtype=np.int64)
    key_padding = seq_id != PAD_SEG
    assert bool((seq_id >= PAD_SEG).all())
    assert bool(key_padding.any(axis=1).all())
    assert bool(((labels != -100) <= key_padding).all())
    return {
        "input_ids": input_ids,
        "labels": labels,
        "seq_id": seq_id,
        "key_padding_mask": key_padding,
    }


def batch_stream(dataset: Iterable[dict], batch_size: int) -> Iterable[dict[str, np.ndarray]]:
    batch = []
    for item in dataset:
        batch.append(item)
        if len(batch) == batch_size:
            yield collate(batch)
            batch = []
    if batch:
        yield collate(batch)


def make_random_loader(batch_size: int, max_len: int = 512, vocab_size: int = 64,
                       mask_rate: float = 0.15, seed: int = 0,
                       steps: int | None = None, mask_strategy: str = "mask"):
    """Yield fresh full-length random MLM batches from a NumPy RNG.

    This is the shared synthetic stream for benchmark-only PyTorch/JAX comparisons. It avoids
    framework RNG differences and repeats only when callers intentionally prefetch-and-cycle.
    ``steps`` counts batches for this loader, unlike the packed loaders where it counts examples.
    """
    if vocab_size <= AA_MAX:
        raise ValueError(f"vocab_size={vocab_size} does not cover standard AA ids")
    if mask_strategy not in ("mask", "bert"):
        raise ValueError(f"unknown mask strategy '{mask_strategy}' (expected 'mask' or 'bert')")
    rng = np.random.default_rng(seed)
    emitted = 0
    n_mask = max(0, int(round(max_len * mask_rate)))
    n_mask = min(n_mask, max_len)

    while steps is None or emitted < steps:
        ids = rng.integers(AA_MIN, AA_MAX, (batch_size, max_len), dtype=np.int64)
        labels = np.full((batch_size, max_len), -100, dtype=np.int64)
        for row in range(batch_size):
            if n_mask == 0:
                continue
            pos = rng.choice(max_len, size=n_mask, replace=False)
            labels[row, pos] = ids[row, pos]
            if mask_strategy == "bert":
                draws = rng.random(n_mask)
                replace_mask = draws < 0.8
                replace_random = (draws >= 0.8) & (draws < 0.9)
                ids[row, pos[replace_mask]] = MASK
                if bool(replace_random.any()):
                    ids[row, pos[replace_random]] = rng.integers(
                        AA_MIN, AA_MAX, int(replace_random.sum()), dtype=np.int64)
            else:
                ids[row, pos] = MASK

        seq_id = np.zeros((batch_size, max_len), dtype=np.int64)
        key_padding = np.ones((batch_size, max_len), dtype=np.bool_)
        emitted += 1
        yield {
            "input_ids": ids,
            "labels": labels,
            "seq_id": seq_id,
            "key_padding_mask": key_padding,
        }


def make_packed_loader(prefix: str, batch_size: int, max_len: int = 512,
                       mask_rate: float = 0.15, seed: int = 0,
                       steps: int | None = None, mask_strategy: str = "mask"):
    cfg = PackedConfig(prefix=prefix, max_len=max_len, mask_rate=mask_rate,
                       mask_strategy=mask_strategy, seed=seed, steps=steps)
    return batch_stream(PackedMLM(cfg), batch_size)


def make_clustered_loader(prefix: str, cluster_offsets, cluster_members, batch_size: int,
                          members_per_cluster: int = 8, min_members: int | None = None,
                          max_len: int = 512, mask_rate: float = 0.15, seed: int = 0,
                          steps: int | None = None, mask_strategy: str = "mask"):
    cfg = PackedConfig(prefix=prefix, max_len=max_len, mask_rate=mask_rate,
                       mask_strategy=mask_strategy, seed=seed, steps=steps)
    ds = ClusteredPackedMLM(cfg, cluster_offsets, cluster_members,
                            members_per_cluster=members_per_cluster,
                            min_members=min_members)
    return batch_stream(ds, batch_size)


def batch_signature(batch: dict) -> dict:
    """Match ``train._batch_stream_signature`` for NumPy batches."""
    h = hashlib.sha256()
    tensor_keys = []
    dtype_names = {
        np.dtype("int64"): "torch.int64",
        np.dtype("bool"): "torch.bool",
    }
    for key in sorted(batch):
        val = batch[key]
        if not isinstance(val, np.ndarray):
            continue
        tensor_keys.append(key)
        arr = np.ascontiguousarray(val)
        h.update(key.encode("utf-8"))
        h.update(str(tuple(arr.shape)).encode("utf-8"))
        h.update(dtype_names.get(arr.dtype, str(arr.dtype)).encode("utf-8"))
        h.update(arr.tobytes())

    count_mask = batch.get("attention_mask")
    if count_mask is None:
        count_mask = batch.get("key_padding_mask")
    real_tokens = int(count_mask.sum()) if isinstance(count_mask, np.ndarray) else None
    labels = batch.get("labels")
    masked_tokens = int((labels != -100).sum()) if isinstance(labels, np.ndarray) else None
    return {
        "first_batch_sha256": h.hexdigest()[:16],
        "first_batch_keys": tensor_keys,
        "first_batch_real_tokens": real_tokens,
        "first_batch_masked_tokens": masked_tokens,
    }
