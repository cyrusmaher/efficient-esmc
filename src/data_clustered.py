"""Balanced-diversity (cluster-structured) MLM dataloader.

Hypothesis (user): batches that represent WITHIN-cluster diversity — e.g. sample 32 UniRef50
clusters, then 8 UniRef90 member sequences from each (a "homolog set") — teach the model faster
than i.i.d. sequence sampling, because each gradient sees variation within a protein family.

This loader changes ONLY the sampling vs the i.i.d. PackedMLM (src/data_packed.py): it draws a
CLUSTER-STRUCTURED index stream (pick a UniRef50 cluster with >= M members, draw M of its UniRef90
members without replacement, repeat) and feeds it through the SAME packing + per-sequence BERT
masking + collate. So the i.i.d. baseline and this share everything but the index source — a clean
controlled comparison. Independent masks per sequence are preserved (PackedMLM._emit masks each
packed segment independently).

Data contract (built by the prepare step from nvidia/esm2_uniref_pretraining_data — each row is a
UniRef90 rep tagged with its parent `ur50_id`; group by `ur50_id`):
  * <prefix>.bin / <prefix>.idx : the packed token store of UniRef90 rep sequences (PackedCorpus).
  * a CSR cluster index over that store:
      cluster_offsets : int64 [n_clusters + 1]   (CSR row pointers)
      cluster_members : int64 [total_members]    (member = sequence ROW index into the store)
    so cluster g's member rows are cluster_members[cluster_offsets[g] : cluster_offsets[g+1]].

`M` (members_per_cluster) is the primary knob; the number of distinct clusters per effective batch
is emergent (~ effective-batch-sequences / M after packing). M=1 ≈ cluster-uniform sampling;
M=8 = homolog runs. Compare against PackedMLM (i.i.d.) at matched effective batch + compute.
"""
from __future__ import annotations

import random

import numpy as np
import torch

from data_packed import PackedMLM, PackedConfig, collate


class ClusteredPackedMLM(PackedMLM):
    """PackedMLM with cluster-structured sampling. Reuses the corpus, packing, masking (_emit)."""

    def __init__(self, cfg: PackedConfig, cluster_offsets, cluster_members,
                 members_per_cluster: int = 8, min_members: int | None = None):
        super().__init__(cfg)                                  # loads PackedCorpus(cfg.prefix)
        # Validate integrality on the RAW inputs BEFORE casting to int64 — otherwise a fractional
        # value (e.g. 2.7) would be silently truncated to 2 and pass every check below, moving a
        # cluster boundary or a row id. Accept integer dtypes and integral-valued floats only.
        def _as_int_array(x, name):
            a = np.asarray(x)
            if not np.issubdtype(a.dtype, np.integer):
                if not (np.issubdtype(a.dtype, np.floating)
                        and np.all(np.isfinite(a)) and np.all(a == np.floor(a))):
                    raise ValueError(f"{name} must be integer-valued (got dtype {a.dtype})")
            return np.ascontiguousarray(a, dtype=np.int64)
        self.coff = _as_int_array(cluster_offsets, "cluster_offsets")
        self.cmem = _as_int_array(cluster_members, "cluster_members")
        # --- CSR validity: a malformed index silently mis-samples (negative members index from
        # the END of the store via numpy) or crashes later, so validate strictly up front. ---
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
        if self.cmem.size and (int(self.cmem.min()) < 0 or int(self.cmem.max()) >= self.corpus.n_seqs):
            raise ValueError(
                f"cluster_members has a row index outside [0, n_seqs={self.corpus.n_seqs})")
        self.M = int(members_per_cluster)
        if self.M < 1:
            raise ValueError(f"members_per_cluster must be >= 1, got {self.M}")
        # A cluster is eligible if it has at least max(M, min_members) members, so we can draw M
        # WITHOUT replacement (genuine distinct homologs, not duplicates).
        floor = self.M if min_members is None else max(self.M, int(min_members))
        sizes = np.diff(self.coff)
        self.eligible = np.nonzero(sizes >= floor)[0].astype(np.int64)
        if self.eligible.size == 0:
            raise ValueError(f"no clusters with >= {floor} members (max cluster size {int(sizes.max(initial=0))})")

    def _cluster_index_stream(self, np_rng: np.random.Generator):
        """Infinite stream of sequence ROW indices: pick an eligible cluster uniformly, draw M
        members without replacement, yield them, repeat. Consecutive M indices are one homolog set."""
        M = self.M
        E = self.eligible
        while True:
            g = int(E[np_rng.integers(0, E.size)])
            lo, hi = int(self.coff[g]), int(self.coff[g + 1])
            members = self.cmem[lo:hi]
            sel = np_rng.choice(members, size=M, replace=False) if (hi - lo) >= M else members
            for k in sel:
                yield int(k)

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        seed = self.cfg.seed + wid
        np_rng = np.random.default_rng(seed)                   # picks clusters + members
        py_rng = random.Random(seed)                           # drives BERT masking (as PackedMLM)
        L = self.cfg.max_len
        total_steps = self.cfg.steps if self.cfg.steps is not None else self.corpus.n_seqs
        my_steps = total_steps // nw + (1 if wid < total_steps % nw else 0)

        stream = self._cluster_index_stream(np_rng)
        packed: list[int] = []
        seg: list[int] = []
        next_seg = 0
        emitted = 0
        # Same packing loop as PackedMLM.__iter__ (line 196), but the index `k` comes from the
        # cluster-structured stream instead of i.i.d. np_rng.integers — everything else identical.
        while emitted < my_steps:
            k = next(stream)
            ids = self.corpus.get(k)
            ln = len(ids)
            if len(packed) + ln > L:
                if packed:
                    yield self._emit(packed, seg, py_rng)
                    emitted += 1
                    if emitted >= my_steps:
                        break
                packed, seg, next_seg = [], [], 0
            packed.extend(ids)
            seg.extend([next_seg] * ln)
            next_seg += 1
        if emitted < my_steps and packed:
            yield self._emit(packed, seg, py_rng)


def make_clustered_loader(prefix: str, cluster_offsets, cluster_members, batch_size: int,
                          members_per_cluster: int = 8, min_members: int | None = None,
                          max_len: int = 512, mask_rate: float = 0.15, seed: int = 0,
                          steps: int | None = None, num_workers: int = 0,
                          mask_strategy: str = "mask"):
    """DataLoader over <prefix>.bin/.idx that samples cluster-structured (C clusters x M members)
    homolog sets. Same collate / seq_id / masking as the i.i.d. packed loader."""
    cfg = PackedConfig(prefix=prefix, max_len=max_len, mask_rate=mask_rate,
                       mask_strategy=mask_strategy, seed=seed, steps=steps)
    ds = ClusteredPackedMLM(cfg, cluster_offsets, cluster_members,
                            members_per_cluster=members_per_cluster, min_members=min_members)
    return torch.utils.data.DataLoader(
        ds, batch_size=batch_size, num_workers=num_workers, collate_fn=collate, pin_memory=True)
