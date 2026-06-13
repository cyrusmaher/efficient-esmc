"""Build the cluster-indexed UniRef90 store for the balanced-diversity loader.

Reads the nvidia/esm2_uniref_pretraining_data parquet shards (columns: ur50_id, ur90_id,
sequence — each row is a UniRef90 representative tagged with its PARENT UniRef50 cluster) and
produces, paralleling src/prepare_uniref.py + a CSR cluster index:

  <prefix>.bin                  uint8  flat <cls> residues <eos> tokens (same encode()/filters
                                       as prepare_uniref: min_len, truncate to max_len)
  <prefix>.idx                  int64  cumulative offsets, len n_seqs+1
  <prefix>.cluster_offsets.npy  int64  CSR row pointers, len n_clusters+1
  <prefix>.cluster_members.npy  int64  member = sequence ROW index into the store; cluster g's
                                       members are cluster_members[offsets[g]:offsets[g+1]]

Grouping is by ur50_id: each UniRef50 cluster -> the row indices of its UniRef90 members. This is
the precomputed UR50<-UR90 hierarchy (no XML parse / mmseqs recompute). The loader
(data_clustered.ClusteredPackedMLM) then samples C clusters x M members per the user's design.

Memory: ur50_id -> int group id assigned on the fly via a dict (~67M keys for full UniRef ->
a few GB); a per-row int32 group-id array (~187M -> 0.75 GB); CSR built by a single argsort.
"""
from __future__ import annotations

import argparse
import array
import glob
import os
import sys
import time

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import encode, TOK2ID, VOCAB  # noqa: E402

assert max(TOK2ID.values()) < 256 and len(VOCAB) == 33

DEFAULT_MIN_LEN = 20
DEFAULT_MAX_LEN = 512


def build(parquet_glob: str, out_prefix: str, limit: int | None = None,
          min_len: int = DEFAULT_MIN_LEN, max_len: int = DEFAULT_MAX_LEN,
          batch_rows: int = 65536, flush_every: int = 1_000_000):
    """Tokenize the parquet shards -> .bin/.idx and build the ur50 CSR cluster index.
    Returns (n_seqs, n_tokens, n_clusters)."""
    files = sorted(glob.glob(parquet_glob))
    if not files:
        raise FileNotFoundError(f"no parquet files match {parquet_glob}")
    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)) or ".", exist_ok=True)
    bin_path, idx_path = out_prefix + ".bin", out_prefix + ".idx"

    offsets = [0]
    buf: list[int] = []
    row_gids = array.array("i")          # int32 group id per kept row
    ur50_to_gid: dict[str, int] = {}
    n_seqs = n_tokens = n_seen = 0
    t0 = time.time()
    done = False

    with open(bin_path, "wb") as fbin:
        for f in files:
            pf = pq.ParquetFile(f)
            for batch in pf.iter_batches(columns=["ur50_id", "sequence"], batch_size=batch_rows):
                d = batch.to_pydict()
                for ur50, seq in zip(d["ur50_id"], d["sequence"]):
                    n_seen += 1
                    if seq is None or len(seq) < min_len:
                        continue
                    ids = encode(seq[: max_len - 2])      # <cls> residues <eos>
                    buf.extend(ids)
                    n_tokens += len(ids)
                    n_seqs += 1
                    offsets.append(n_tokens)
                    gid = ur50_to_gid.get(ur50)
                    if gid is None:
                        gid = len(ur50_to_gid)
                        ur50_to_gid[ur50] = gid
                    row_gids.append(gid)
                    if len(buf) >= flush_every:
                        np.asarray(buf, dtype=np.uint8).tofile(fbin)
                        buf.clear()
                    if limit is not None and n_seqs >= limit:
                        done = True
                        break
                if done:
                    break
                if n_seqs and n_seqs % 5_000_000 == 0:
                    print(f"  ...{n_seqs:,} seqs, {len(ur50_to_gid):,} ur50 clusters, "
                          f"{time.time()-t0:.0f}s", flush=True)
            if done:
                break
        if buf:
            np.asarray(buf, dtype=np.uint8).tofile(fbin)

    np.asarray(offsets, dtype=np.int64).tofile(idx_path)
    assert os.path.getsize(bin_path) == n_tokens and offsets[-1] == n_tokens
    assert len(offsets) == n_seqs + 1

    # CSR cluster index: rows sorted by group id; offsets = cumulative per-group counts.
    g = np.frombuffer(row_gids, dtype=np.int32)
    n_clusters = len(ur50_to_gid)
    order = np.argsort(g, kind="stable").astype(np.int64)         # member rows grouped by cluster
    counts = np.bincount(g, minlength=n_clusters)
    coff = np.empty(n_clusters + 1, dtype=np.int64)
    coff[0] = 0
    np.cumsum(counts, out=coff[1:])
    assert int(coff[-1]) == n_seqs, "CSR offsets[-1] must equal n_seqs"
    np.save(out_prefix + ".cluster_offsets.npy", coff)
    np.save(out_prefix + ".cluster_members.npy", order)

    sizes = counts
    print(f"done: {n_seqs:,} seqs, {n_tokens:,} tokens, {n_clusters:,} ur50 clusters "
          f"(seen {n_seen:,}) in {time.time()-t0:.0f}s")
    for k in (2, 4, 8, 16):
        print(f"  clusters with >= {k} members: {(sizes >= k).sum():,}")
    print(f"  wrote {bin_path}, {idx_path}, {out_prefix}.cluster_offsets.npy, "
          f"{out_prefix}.cluster_members.npy")
    return n_seqs, n_tokens, n_clusters


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--parquet-glob", required=True,
                   help="glob for the nvidia esm2_uniref train parquet shards")
    p.add_argument("--out-prefix", required=True)
    p.add_argument("--limit", type=int, default=None, help="cap KEPT sequences (for a subset build)")
    p.add_argument("--min-len", type=int, default=DEFAULT_MIN_LEN)
    p.add_argument("--max-len", type=int, default=DEFAULT_MAX_LEN)
    args = p.parse_args(argv)
    build(args.parquet_glob, args.out_prefix, args.limit,
          min_len=args.min_len, max_len=args.max_len)


if __name__ == "__main__":
    main()
