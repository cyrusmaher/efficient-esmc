"""Packed, shuffled MLM loader over the on-disk token memmap from prepare_uniref.py.

Fixes both flaws of the streaming ``data.py`` for a real (2B-token) run:

  * SHUFFLE: sequences are sampled i.i.d. at random (seeded), not in file order.
  * PADDING: whole sequences are PACKED into fixed ``max_len`` blocks (concatenated
    with their <cls>/<eos>), so blocks are near-fully utilized instead of right-
    padded to the batch max.

To stop cross-sequence leakage across a packed boundary, every position carries an
integer ``seq_id`` (per-token SEGMENT index within the block; padding/leftover
positions get the sentinel ``PAD_SEG = -1``). ``seq_id`` is the SINGLE canonical
signal for both arms and is exactly the format each consumes:
  * ESMC takes ``seq_id`` directly as its ``sequence_id`` argument — it builds the
    block-diagonal mask ``seq_id[i] == seq_id[j]`` internally (esm/layers/attention.py).
  * The Gemma wrapper builds its 4D additive block mask FROM the same ``seq_id``
    (combined with bidirectional + the sliding-window pattern) — see
    ``models_gemma.GemmaProteinMLM.forward(seq_id=...)``.
A position may attend to another only when they share the same NON-PADDING seq_id,
so attention never crosses a sequence boundary even though several sequences live in
one row. Leftover/padding positions (seq_id = -1) form their own isolated block and
are excluded from the loss (labels = -100), so they never contaminate a real sequence.

IMPORTANT (design contract): we deliberately do NOT emit a dense ``attention_mask``
tensor. ``seq_id`` is the source of truth; each arm derives its own mask from it in
its native format. Emitting a 3D ``(B,L,L)`` mask here previously caused a silent
shape/semantics mismatch (models expect a 2D padding mask under that key). A 2D
``key_padding_mask`` (True = real token) is provided only as a convenience for token
counting / logging — it is NOT the attention mask.

Masking is the SAME 15% BERT 80/10/10 rule as data.py — reused via
``data.mask_tokens`` so it can never drift — and <cls>/<eos> are never masked.

PURE: imports only torch + numpy + data.py (which is itself torch-only). No esm /
transformers, so it runs identically in the `protein-esm` and `ml` envs.

Yields per batch: {input_ids (B,L), labels (B,L), seq_id (B,L) int segment ids,
key_padding_mask (B,L) bool}. Both arms receive IDENTICAL batches; only the
per-arm mask derivation differs (routed in models.build_model's forward_fn).
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import IterableDataset, DataLoader

# Reuse the canonical ids + masking from data.py (torch-only, no heavy deps).
from data import mask_tokens, CLS, EOS, PAD, MASK, STD_AA_IDS  # noqa: F401

PAD_SEG = -1  # seq_id sentinel for padding positions (attends to nothing)

# Gate expensive (per-batch tensor) checks behind an env flag; always-on asserts
# below are O(L) per emitted block only.
DEBUG = os.environ.get("PROTEINLM_DEBUG", "") not in ("", "0", "false", "False")


# --------------------------------------------------------------------------- #
# Memmap-backed corpus
# --------------------------------------------------------------------------- #
class PackedCorpus:
    """Read-only view of <prefix>.bin (uint8 tokens) + <prefix>.idx (int64 offsets).

    Sequence k is tokens[idx[k]:idx[k+1]] and already begins with <cls> / ends
    with <eos> (written by prepare_uniref.py). Loaded as a numpy memmap so the
    full corpus is never resident in RAM.
    """

    def __init__(self, prefix: str):
        bin_path, idx_path = prefix + ".bin", prefix + ".idx"
        if not os.path.exists(bin_path) or not os.path.exists(idx_path):
            raise FileNotFoundError(f"missing {bin_path} or {idx_path}")
        self.tokens = np.memmap(bin_path, dtype=np.uint8, mode="r")
        self.offsets = np.fromfile(idx_path, dtype=np.int64)
        if self.offsets.ndim != 1 or len(self.offsets) < 2:
            raise ValueError("offsets array malformed (need >= 2 entries)")
        if self.offsets[0] != 0:
            raise ValueError("offsets[0] must be 0")
        if self.offsets[-1] != len(self.tokens):
            raise ValueError(
                f"offsets[-1]={self.offsets[-1]} != n_tokens={len(self.tokens)} "
                "(.bin/.idx mismatch)")
        self.n_seqs = len(self.offsets) - 1
        # Per-sequence lengths, for validity checks against max_len.
        self.lengths = np.diff(self.offsets)
        if (self.lengths <= 0).any():
            raise ValueError("found a non-positive sequence length in offsets")

    def get(self, k: int) -> list[int]:
        """Token ids of sequence k as a plain Python list (ints)."""
        a, b = int(self.offsets[k]), int(self.offsets[k + 1])
        return self.tokens[a:b].astype(np.int64).tolist()


# --------------------------------------------------------------------------- #
# Packing dataset
# --------------------------------------------------------------------------- #
@dataclass
class PackedConfig:
    prefix: str
    max_len: int = 512        # block length (residues + special tokens, packed)
    mask_rate: float = 0.15
    mask_strategy: str = "mask"  # "mask" (pure-[MASK], = ESMC) | "bert" (80/10/10, = ESM-1b/2)
    seed: int = 0
    steps: int | None = None  # blocks to emit per epoch; None -> n_seqs (one "pass")


class PackedMLM(IterableDataset):
    """Samples sequences i.i.d. at random and packs whole sequences into max_len
    blocks, applying BERT masking. Each yielded item is ONE packed block.

    Sampling is with-replacement i.i.d. (true shuffle; no file-order structure).
    A sequence is appended to the current block only if it fits whole; otherwise
    the block is closed (the leftover tail is padding) and the sequence starts a
    fresh block. Because prepare_uniref.py truncates to max_len, every sequence
    fits in an empty block, so no sequence is ever dropped for being too long.

    Reproducibility: the RNG is seeded by (seed + worker_id), so a fixed seed +
    fixed worker count yields identical blocks every run.
    """

    def __init__(self, cfg: PackedConfig):
        self.cfg = cfg
        self.corpus = PackedCorpus(cfg.prefix)
        if self.corpus.lengths.max() > cfg.max_len:
            raise ValueError(
                f"corpus has a sequence of {int(self.corpus.lengths.max())} tokens "
                f"> max_len={cfg.max_len}; rebuild with --max-len <= {cfg.max_len}")

    def _emit(self, packed: list[int], seg: list[int], py_rng: random.Random):
        """Mask a finished block's tokens, pad to max_len, return the item dict."""
        L = self.cfg.max_len
        # Mask each sequence independently using its own boundaries so <cls>/<eos>
        # are protected per-sequence (mask_tokens skips index 0 and last of what
        # it's given). seg is the per-position segment id for the packed tokens.
        input_ids = [PAD] * L
        labels = [-100] * L
        seq_id = [PAD_SEG] * L

        n = len(packed)
        # Walk contiguous runs of equal seg id (each run is one sequence).
        i = 0
        while i < n:
            j = i
            while j < n and seg[j] == seg[i]:
                j += 1
            sub = packed[i:j]                       # <cls> residues <eos>
            m_in, m_lab = mask_tokens(sub, self.cfg.mask_rate, py_rng,
                                      strategy=self.cfg.mask_strategy)
            input_ids[i:j] = m_in
            labels[i:j] = m_lab
            seq_id[i:j] = seg[i:j]
            i = j

        # --- runtime guardrails (cheap; one O(L) pass over the block) ---
        # Real (packed) positions are [0, n); the leftover tail [n, L) is padding.
        # seq_id must be a valid non-negative segment id on real positions and exactly
        # the PAD_SEG sentinel on padding; labels must be -100 on every padding slot.
        for p in range(L):
            sid = seq_id[p]
            if p < n:
                assert 0 <= sid < n, f"real position {p} has out-of-range seq_id {sid}"
            else:
                assert sid == PAD_SEG, f"padding position {p} has seq_id {sid} != PAD_SEG"
                assert labels[p] == -100, f"padding position {p} carries label {labels[p]}"
                assert input_ids[p] == PAD, f"padding position {p} input {input_ids[p]} != PAD"
        # A block is never a single all-padding row (n>=1 means >=1 real sequence).
        assert n >= 1, "emitted an all-padding block (no real tokens)"

        return {
            "input_ids": input_ids,   # length max_len, padded with PAD
            "labels": labels,         # length max_len, -100 except masked residues
            "seq_id": seq_id,         # length max_len, segment id; PAD_SEG on padding
        }

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        seed = self.cfg.seed + wid
        np_rng = np.random.default_rng(seed)          # picks which sequences
        py_rng = random.Random(seed)                  # drives BERT masking
        L = self.cfg.max_len
        n_seqs = self.corpus.n_seqs

        # Total blocks to emit, split across workers so they don't all emit the
        # same count's worth (each worker draws its own i.i.d. stream).
        total_steps = self.cfg.steps if self.cfg.steps is not None else n_seqs
        my_steps = total_steps // nw + (1 if wid < total_steps % nw else 0)

        packed: list[int] = []
        seg: list[int] = []
        next_seg = 0
        emitted = 0

        while emitted < my_steps:
            k = int(np_rng.integers(0, n_seqs))       # i.i.d. with replacement
            ids = self.corpus.get(k)
            ln = len(ids)
            if len(packed) + ln > L:
                # Won't fit: close the current (non-empty) block and emit it.
                if packed:
                    yield self._emit(packed, seg, py_rng)
                    emitted += 1
                    if emitted >= my_steps:
                        break
                packed, seg, next_seg = [], [], 0
            # ln <= L guaranteed (validated in __init__), so it now fits.
            packed.extend(ids)
            seg.extend([next_seg] * ln)
            next_seg += 1

        # Flush a final partial block so the last block is always handled.
        if emitted < my_steps and packed:
            yield self._emit(packed, seg, py_rng)


# --------------------------------------------------------------------------- #
# Collation
# --------------------------------------------------------------------------- #
def block_diagonal_mask(seq_id: torch.Tensor) -> torch.Tensor:
    """(B, L) seq_id -> (B, L, L) bool: True where query i may attend to key j.

    A position may attend to another only when they share the same non-padding
    segment id. Padding (PAD_SEG) attends to nothing and is attended by nothing,
    so packed sequences are fully isolated (block-diagonal, no leakage).

    NOTE: this is a REFERENCE/oracle implementation used only by tests. The collate
    function below does NOT emit this 3D mask — it emits the integer ``seq_id`` and
    each model arm derives its own native mask from it (ESMC consumes seq_id directly;
    the Gemma wrapper builds a 4D additive mask). Emitting this tensor under an
    ``attention_mask`` key caused a silent shape/semantics mismatch (the models expect
    a 2D padding mask there), so it is intentionally not part of the batch dict.
    """
    valid = seq_id != PAD_SEG                                  # (B, L)
    same = seq_id.unsqueeze(2) == seq_id.unsqueeze(1)         # (B, L, L)
    pair_valid = valid.unsqueeze(2) & valid.unsqueeze(1)      # (B, L, L)
    return same & pair_valid


def collate(batch):
    """Stack equal-length (max_len) blocks into dense tensors.

    Returns the canonical per-token integer ``seq_id`` (the SINGLE source of truth for
    cross-sequence isolation — each arm derives its own attention mask from it) plus a
    2D ``key_padding_mask`` (True = real token) for token counting/logging only. We do
    NOT emit a dense ``attention_mask`` tensor: see the module docstring and
    ``block_diagonal_mask`` for why a 3D mask under that key is a footgun.
    """
    input_ids = torch.tensor([b["input_ids"] for b in batch], dtype=torch.long)
    labels = torch.tensor([b["labels"] for b in batch], dtype=torch.long)
    seq_id = torch.tensor([b["seq_id"] for b in batch], dtype=torch.long)
    key_padding = seq_id != PAD_SEG                           # (B, L) True = real token

    # --- always-on cheap guards ---
    # seq_id integers are valid: either the PAD_SEG sentinel or a non-negative segment.
    assert bool((seq_id >= PAD_SEG).all()), "seq_id below PAD_SEG sentinel"
    # No row may be entirely padding (a real run-of-the-loop block always has >=1 token).
    assert bool(key_padding.any(dim=1).all()), "a packed row is all-padding (no real token)"
    # Loss-bearing labels (-100 elsewhere) must sit only on real (non-padding) tokens.
    assert bool(((labels != -100) <= key_padding).all()), \
        "an MLM target landed on a padding (PAD_SEG) position"
    if DEBUG:
        # No special token id is ever a target label (per-segment masking guarantees this).
        for sp in (CLS, EOS, PAD, MASK):
            assert not bool((labels == sp).any()), f"special id {sp} appears as an MLM label"
    return {
        "input_ids": input_ids,            # (B, L)
        "labels": labels,                  # (B, L), -100 except masked residues
        "seq_id": seq_id,                  # (B, L) int segment ids; PAD_SEG on padding
        "key_padding_mask": key_padding,   # (B, L) bool, real-token count / logging only
    }


def make_packed_loader(prefix: str, batch_size: int, max_len: int = 512,
                       mask_rate: float = 0.15, seed: int = 0,
                       steps: int | None = None, num_workers: int = 0,
                       mask_strategy: str = "mask") -> DataLoader:
    """Build the packed/shuffled MLM DataLoader over <prefix>.bin/.idx."""
    cfg = PackedConfig(prefix=prefix, max_len=max_len, mask_rate=mask_rate,
                       mask_strategy=mask_strategy, seed=seed, steps=steps)
    return DataLoader(
        PackedMLM(cfg), batch_size=batch_size, num_workers=num_workers,
        collate_fn=collate, pin_memory=True,
        persistent_workers=num_workers > 0,
    )


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batches", type=int, default=3)
    a = ap.parse_args()
    loader = make_packed_loader(a.prefix, a.batch_size, max_len=a.max_len,
                                seed=a.seed, num_workers=0)
    it = iter(loader)
    for _ in range(a.batches):
        b = next(it)
        real = b["key_padding_mask"].sum().item()
        masked = (b["labels"] != -100).sum().item()
        util = real / b["input_ids"].numel()
        print(f"batch {tuple(b['input_ids'].shape)}  util={util:.3f}  "
              f"masked={masked} ({100*masked/real:.1f}% of real)")
