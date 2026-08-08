#!/usr/bin/env python
"""Cache ESMC-6B teacher logits at MLM masked positions.

Run in the `protein-esm` environment.  The output is a manifest.jsonl plus sharded .npz files
under /home/cyrus/data/protein/distill/esmc6b by default.  Each manifest row is one student
batch and records the full batch hash, token counts, shard row offsets, teacher provenance, and
loader/masking configuration.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from distill import batch_sha256_np, canonical_mask_positions, normalize_cache_batch  # noqa: E402


DEFAULT_CACHE_ROOT = "/home/cyrus/data/protein/distill/esmc6b"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default=DEFAULT_CACHE_ROOT)
    p.add_argument("--data", default="/home/cyrus/data/protein/packed/uniref90_clustered",
                   help="packed/clustered prefix, or streaming FASTA path with --loader streaming")
    p.add_argument("--loader", choices=["packed", "clustered", "streaming"], default="clustered")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--max_len", type=int, default=512)
    p.add_argument("--mask_rate", type=float, default=0.15)
    p.add_argument("--mask_strategy", choices=["mask", "bert"], default="bert")
    p.add_argument("--members_per_cluster", type=int, default=8)
    p.add_argument("--min_members", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batches", type=int, default=128)
    p.add_argument("--batches_per_shard", type=int, default=8)
    p.add_argument("--teacher_model", default="esmc_6b")
    p.add_argument("--teacher_precision", default="bf16")
    p.add_argument("--use_flash_attn", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--resume", action="store_true",
                   help="append missing batches to an existing manifest by replaying the "
                        "deterministic loader up to the last cached batch")
    return p.parse_args()


def make_loader(args):
    if args.loader == "packed":
        from data_packed import make_packed_loader  # noqa: E402
        return make_packed_loader(
            args.data,
            batch_size=args.batch_size,
            max_len=args.max_len,
            mask_rate=args.mask_rate,
            mask_strategy=args.mask_strategy,
            seed=args.seed,
            steps=max(args.batches * args.batch_size, args.batches),
            num_workers=args.num_workers,
        )
    if args.loader == "clustered":
        from data_clustered import make_clustered_loader  # noqa: E402
        coff = np.load(args.data + ".cluster_offsets.npy")
        cmem = np.load(args.data + ".cluster_members.npy")
        return make_clustered_loader(
            args.data,
            coff,
            cmem,
            batch_size=args.batch_size,
            members_per_cluster=args.members_per_cluster,
            min_members=args.min_members,
            max_len=args.max_len,
            mask_rate=args.mask_rate,
            mask_strategy=args.mask_strategy,
            seed=args.seed,
            steps=max(args.batches * args.batch_size, args.batches),
            num_workers=args.num_workers,
        )
    from data import MLMConfig, make_loader as make_streaming_loader  # noqa: E402
    cfg = MLMConfig(
        fasta_path=args.data,
        max_len=args.max_len,
        mask_rate=args.mask_rate,
        mask_strategy=args.mask_strategy,
        seed=args.seed,
    )
    return make_streaming_loader(cfg, batch_size=args.batch_size, num_workers=args.num_workers)


def load_teacher(args):
    from accelerate import init_empty_weights
    from esm.models.esmc import ESMC
    from esm.tokenization import get_esmc_model_tokenizers

    if args.teacher_model != "esmc_6b":
        raise SystemExit("--teacher_model currently supports only esmc_6b")
    target_dtype = torch.bfloat16 if args.teacher_precision == "bf16" else torch.float32
    snapshot = Path(snapshot_download(repo_id="biohub/esmc-6b-2024-12"))
    shard_paths = sorted(snapshot.glob("model-*-of-*.safetensors"))
    if not shard_paths:
        raise FileNotFoundError(f"no ESMC-6B safetensor shards under {snapshot}")

    with init_empty_weights():
        teacher = ESMC(
            d_model=2560,
            n_heads=40,
            n_layers=80,
            tokenizer=get_esmc_model_tokenizers(),
            use_flash_attn=args.use_flash_attn,
        ).eval()

    loaded_keys = set()
    for shard_path in shard_paths:
        raw = load_file(shard_path, device=args.device)
        state = {}
        for key, value in raw.items():
            if key.startswith("esmc."):
                key = key[len("esmc."):]
            if key.startswith("lm_head."):
                key = "sequence_head." + key[len("lm_head."):]
            if value.is_floating_point() and value.dtype != target_dtype:
                value = value.to(dtype=target_dtype)
            state[key] = value
            loaded_keys.add(key)
        teacher.load_state_dict(state, strict=False, assign=True)
        del raw, state
        if args.device == "cuda":
            torch.cuda.empty_cache()

    expected_keys = set(teacher.state_dict().keys())
    missing = sorted(expected_keys - loaded_keys)
    if missing:
        preview = ", ".join(missing[:10])
        raise RuntimeError(f"ESMC-6B checkpoint did not fill {len(missing)} tensors: {preview}")
    meta_left = [name for name, tensor in teacher.state_dict().items()
                 if getattr(tensor, "is_meta", False)]
    if meta_left:
        preview = ", ".join(meta_left[:10])
        raise RuntimeError(f"ESMC-6B still has {len(meta_left)} meta tensors: {preview}")
    teacher = teacher.to(args.device)
    teacher.eval()
    return teacher


def _torch_batch_to_numpy(batch: dict) -> dict:
    out = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            out[key] = value.detach().cpu().numpy()
    return normalize_cache_batch(out)


def _teacher_sequence_id(batch_gpu: dict):
    if "seq_id" in batch_gpu:
        return batch_gpu["seq_id"]
    if "key_padding_mask" in batch_gpu:
        return batch_gpu["key_padding_mask"]
    return batch_gpu["attention_mask"]


def _write_shard(out_dir: Path, shard_idx: int, pending: list[dict]) -> list[dict]:
    shard_rel = Path("shards") / f"shard_{shard_idx:06d}.npz"
    shard_path = out_dir / shard_rel
    shard_path.parent.mkdir(parents=True, exist_ok=True)

    input_ids = np.stack([p["batch"]["input_ids"] for p in pending])
    labels = np.stack([p["batch"]["labels"] for p in pending])
    seq_id = np.stack([p["batch"]["seq_id"] for p in pending])
    key_padding_mask = np.stack([p["batch"]["key_padding_mask"] for p in pending])
    mask_positions = np.concatenate([p["mask_positions"] for p in pending], axis=0)
    teacher_logits_fp16 = np.concatenate([p["teacher_logits_fp16"] for p in pending], axis=0)

    np.savez_compressed(
        shard_path,
        input_ids=input_ids,
        labels=labels,
        seq_id=seq_id,
        key_padding_mask=key_padding_mask,
        mask_positions=mask_positions,
        teacher_logits_fp16=teacher_logits_fp16,
    )

    rows = []
    cursor = 0
    for local_idx, p in enumerate(pending):
        n = int(p["mask_positions"].shape[0])
        row = dict(p["manifest"])
        row.update({
            "shard_path": str(shard_rel),
            "batch_in_shard": local_idx,
            "row_start": cursor,
            "row_end": cursor + n,
        })
        rows.append(row)
        cursor += n
    return rows


def main():
    args = parse_args()
    if args.batches < 1:
        raise SystemExit("--batches must be >= 1")
    if args.batches_per_shard < 1:
        raise SystemExit("--batches_per_shard must be >= 1")
    if args.overwrite and args.resume:
        raise SystemExit("--overwrite and --resume are mutually exclusive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is required for ESMC-6B teacher caching")

    out_dir = Path(args.out_dir)
    manifest_path = out_dir / "manifest.jsonl"
    existing_rows: list[dict] = []
    if manifest_path.exists() and args.resume:
        with open(manifest_path) as f:
            existing_rows = [json.loads(line) for line in f if line.strip()]
        if len(existing_rows) >= args.batches:
            print(f"[resume] {manifest_path} already has {len(existing_rows)} rows "
                  f">= requested --batches {args.batches}; nothing to do")
            return
    elif manifest_path.exists() and not args.overwrite:
        raise SystemExit(f"{manifest_path} exists; pass --overwrite to replace it")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "shards").mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        manifest_path.unlink(missing_ok=True)

    loader_config = {
        "loader": args.loader,
        "data": args.data,
        "batch_size": args.batch_size,
        "max_len": args.max_len,
        "mask_rate": args.mask_rate,
        "mask_strategy": args.mask_strategy,
        "members_per_cluster": args.members_per_cluster if args.loader == "clustered" else None,
        "min_members": args.min_members if args.loader == "clustered" else None,
        "num_workers": args.num_workers,
        "seed": args.seed,
    }
    if existing_rows:
        prior = existing_rows[0].get("loader_config") or {}
        if prior != loader_config:
            raise SystemExit(
                "--resume loader_config mismatch; refusing to append incompatible cache rows:\n"
                f"existing={prior}\nrequested={loader_config}"
            )
    loader = make_loader(args)
    teacher = load_teacher(args)

    pending: list[dict] = []
    if existing_rows:
        start_batch_idx = len(existing_rows)
        total_real = sum(int(r.get("real_tokens", 0)) for r in existing_rows)
        total_masked = sum(int(r.get("masked_tokens", 0)) for r in existing_rows)
        shard_idx = 1 + max(
            int(Path(str(r.get("shard_path", "shards/shard_000000.npz"))).stem.split("_")[-1])
            for r in existing_rows
        )
        print(f"[resume] manifest={manifest_path} existing_batches={start_batch_idx} "
              f"next_shard={shard_idx:06d} real={total_real} masked={total_masked}")
    else:
        start_batch_idx = 0
        shard_idx = 0
        total_real = 0
        total_masked = 0
    t0 = time.time()
    with open(manifest_path, "a" if existing_rows else "w") as manifest:
        it = iter(loader)
        for _ in range(start_batch_idx):
            try:
                next(it)
            except StopIteration:
                it = iter(loader)
                next(it)
        for batch_idx in range(start_batch_idx, args.batches):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader)
                batch = next(it)

            batch_np = _torch_batch_to_numpy(batch)
            mask_positions = canonical_mask_positions(batch_np["labels"])
            if mask_positions.shape[0] == 0:
                raise RuntimeError(f"batch {batch_idx} has zero masked positions")

            batch_gpu = {
                k: v.to(args.device, non_blocking=True)
                for k, v in batch.items()
                if isinstance(v, torch.Tensor)
            }
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = teacher(
                    sequence_tokens=batch_gpu["input_ids"],
                    sequence_id=_teacher_sequence_id(batch_gpu),
                )
                logits = out.sequence_logits
                mp = torch.as_tensor(mask_positions, dtype=torch.long, device=args.device)
                teacher_logits = logits[mp[:, 0], mp[:, 1], :].float()
            if teacher_logits.ndim != 2 or teacher_logits.shape[0] != mask_positions.shape[0]:
                raise RuntimeError(
                    f"teacher logits shape {tuple(teacher_logits.shape)} does not match "
                    f"{mask_positions.shape[0]} masked positions")
            if not bool(torch.isfinite(teacher_logits).all()):
                raise RuntimeError(f"batch {batch_idx} has non-finite teacher logits")

            teacher_logits_fp16 = teacher_logits.to(torch.float16).cpu().numpy()
            real_tokens = int(batch_np["key_padding_mask"].sum())
            masked_tokens = int(mask_positions.shape[0])
            total_real += real_tokens
            total_masked += masked_tokens
            pending.append({
                "batch": batch_np,
                "mask_positions": mask_positions,
                "teacher_logits_fp16": teacher_logits_fp16,
                "manifest": {
                    "batch_idx": batch_idx,
                    "batch_sha256": batch_sha256_np(batch_np),
                    "real_tokens": real_tokens,
                    "masked_tokens": masked_tokens,
                    "teacher_model": args.teacher_model,
                    "teacher_precision": args.teacher_precision,
                    "loader_config": loader_config,
                    "mask_strategy": args.mask_strategy,
                    "mask_rate": args.mask_rate,
                    "vocab_size": int(teacher_logits_fp16.shape[1]),
                    "input_shape": list(batch_np["input_ids"].shape),
                    "cache_epoch": 0,
                },
            })

            if len(pending) == args.batches_per_shard or batch_idx == args.batches - 1:
                rows = _write_shard(out_dir, shard_idx, pending)
                for row in rows:
                    manifest.write(json.dumps(row) + "\n")
                manifest.flush()
                shard_idx += 1
                pending = []

            if batch_idx == 0 or (batch_idx + 1) % max(1, min(100, args.batches_per_shard * 10)) == 0:
                elapsed = max(time.time() - t0, 1e-6)
                print(
                    f"[cache] batch={batch_idx + 1}/{args.batches} "
                    f"real={total_real} masked={total_masked} "
                    f"{(batch_idx + 1) / elapsed:.2f} batch/s",
                    flush=True,
                )

    print(
        f"[done] manifest={manifest_path} batches={args.batches} shards={shard_idx} "
        f"real_tokens={total_real} masked_tokens={total_masked} "
        f"elapsed_s={time.time() - t0:.1f} batch_per_s={args.batches / max(time.time() - t0, 1e-6):.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
