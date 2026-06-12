"""Tokenize a UniRef .fasta.gz into a uint8 token memmap + int64 offsets array.

Produces the on-disk corpus consumed by ``data_packed.py`` for the 2B run. The
old streaming loader (``data.py``) reads the .fasta.gz in *file order* with
right-padding; this offline pass instead materializes a flat token array so the
packed loader can sample sequences i.i.d. at random (shuffle fix) and pack them
into dense fixed-length blocks (padding fix).

Outputs (``--out-prefix P``):
  P.bin  uint8   flat concatenation of every kept sequence, each encoded as
                 ``<cls> residues <eos>`` (the EXACT 33-token ESMC vocab from
                 data.py). Max token id is 32, so uint8 is lossless.
  P.idx  int64   cumulative offsets, length n_seqs + 1. Sequence k occupies
                 tokens[idx[k] : idx[k+1]]; idx[0] == 0; idx[-1] == n_tokens.

The token ids, the encode() rule, the min-length filter and the max-length
truncation all come from data.py so the on-disk corpus is identical in content
to what the streaming loader would have produced (only the order/packing differ).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

# Import the canonical vocab/encoder from data.py so this file can never drift
# from the tokenization used everywhere else. Works whether run as a module
# (python -m) or as a script (python src/prepare_uniref.py).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import encode, VOCAB, TOK2ID, iter_uniref  # noqa: E402

# uint8 holds [0, 255]; the 33-token vocab tops out at id 32 -> lossless.
assert max(TOK2ID.values()) < 256, "vocab id exceeds uint8 range"
assert len(VOCAB) == 33, f"expected 33-token vocab, got {len(VOCAB)}"

# Defaults mirror data.py's MLMConfig so the packed corpus matches the streaming
# one in content (min_len filter, truncation to fit max_len incl. <cls>/<eos>).
DEFAULT_MIN_LEN = 20
DEFAULT_MAX_LEN = 512


def build(input_path: str, out_prefix: str, limit: int | None,
          min_len: int = DEFAULT_MIN_LEN, max_len: int = DEFAULT_MAX_LEN,
          flush_every: int = 1_000_000) -> tuple[int, int]:
    """Stream the fasta, encode each kept sequence, append to .bin, record offsets.

    Returns (n_seqs, n_tokens). Writes <prefix>.bin (uint8) and <prefix>.idx (int64).
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)) or ".", exist_ok=True)
    bin_path = out_prefix + ".bin"
    idx_path = out_prefix + ".idx"

    offsets = [0]          # cumulative; offsets[k] = start of seq k, len == n_seqs+1
    buf: list[int] = []    # token buffer flushed to disk periodically
    n_seqs = 0
    n_tokens = 0
    n_seen = 0
    t0 = time.time()

    with open(bin_path, "wb") as fbin:
        for _uid, _taxid, seq in iter_uniref(input_path):
            n_seen += 1
            if len(seq) < min_len:
                continue
            seq = seq[: max_len - 2]            # leave room for <cls>/<eos>
            ids = encode(seq)                  # <cls> residues <eos>
            buf.extend(ids)
            n_tokens += len(ids)
            n_seqs += 1
            offsets.append(n_tokens)
            if len(buf) >= flush_every:
                np.asarray(buf, dtype=np.uint8).tofile(fbin)
                buf.clear()
            if limit is not None and n_seqs >= limit:
                break
            if n_seqs % 500_000 == 0:
                dt = time.time() - t0
                print(f"  ...{n_seqs:,} seqs kept ({n_seen:,} seen), "
                      f"{n_tokens:,} tokens, {dt:.0f}s", flush=True)
        if buf:
            np.asarray(buf, dtype=np.uint8).tofile(fbin)

    np.asarray(offsets, dtype=np.int64).tofile(idx_path)

    # Sanity: the written .bin must be exactly n_tokens bytes (uint8) and the
    # last offset must equal n_tokens.
    bin_bytes = os.path.getsize(bin_path)
    assert bin_bytes == n_tokens, f"bin size {bin_bytes} != n_tokens {n_tokens}"
    assert offsets[-1] == n_tokens, "last offset must equal total token count"
    assert len(offsets) == n_seqs + 1, "offsets must have n_seqs+1 entries"

    dt = time.time() - t0
    print(f"done: {n_seqs:,} seqs, {n_tokens:,} tokens "
          f"({n_tokens / max(n_seqs, 1):.1f} tok/seq) from {n_seen:,} seen in {dt:.0f}s")
    print(f"  wrote {bin_path} ({bin_bytes:,} bytes uint8)")
    print(f"  wrote {idx_path} ({len(offsets):,} int64 offsets)")
    return n_seqs, n_tokens


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="UniRef .fasta.gz (or .fasta) path")
    p.add_argument("--out-prefix", required=True,
                   help="output prefix; writes <prefix>.bin and <prefix>.idx")
    p.add_argument("--limit", type=int, default=None,
                   help="cap number of KEPT sequences (for building validation subsets)")
    p.add_argument("--min-len", type=int, default=DEFAULT_MIN_LEN,
                   help=f"drop sequences shorter than this (default {DEFAULT_MIN_LEN})")
    p.add_argument("--max-len", type=int, default=DEFAULT_MAX_LEN,
                   help=f"truncate to this many tokens incl. <cls>/<eos> (default {DEFAULT_MAX_LEN})")
    args = p.parse_args(argv)
    build(args.input, args.out_prefix, args.limit,
          min_len=args.min_len, max_len=args.max_len)


if __name__ == "__main__":
    main()
