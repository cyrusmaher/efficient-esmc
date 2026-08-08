"""Shared helpers for ESMC-6B masked-logit distillation caches.

The cache format stores the original student batch plus teacher logits only at MLM target
positions.  This module is intentionally NumPy-first and keeps torch/JAX imports inside helper
functions so it can be imported from the torch-free JAX benchmark environment.
"""
from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np


BATCH_ARRAY_KEYS = ("input_ids", "labels", "seq_id", "key_padding_mask")
COMBINE_ARRAY_KEYS = (
    "input_ids",
    "labels",
    "seq_id",
    "key_padding_mask",
    "mask_positions",
    "teacher_logits_fp16",
)


def batch_sha256_np(batch: dict, keys: tuple[str, ...] = BATCH_ARRAY_KEYS) -> str:
    """Stable full SHA256 over the arrays that define a masked student batch."""
    h = hashlib.sha256()
    for key in keys:
        if key not in batch:
            continue
        arr = np.ascontiguousarray(batch[key])
        h.update(key.encode("utf-8"))
        h.update(str(tuple(arr.shape)).encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def canonical_mask_positions(labels: np.ndarray) -> np.ndarray:
    """Return row-major ``(row, col)`` positions for all MLM labels."""
    return np.argwhere(np.asarray(labels) != -100).astype(np.int64, copy=False)


def normalize_cache_batch(batch: dict) -> dict:
    """Return the four canonical batch arrays used by the distillation cache.

    Packed/clustered loaders already emit ``seq_id`` and ``key_padding_mask``.  Streaming
    loaders emit ``attention_mask`` instead; for a single un-packed sequence per row, one segment
    id per row is enough and padding stays at ``-1``.
    """
    input_ids = np.asarray(batch["input_ids"], dtype=np.int64)
    labels = np.asarray(batch["labels"], dtype=np.int64)
    if "key_padding_mask" in batch:
        key_padding_mask = np.asarray(batch["key_padding_mask"], dtype=np.bool_)
    elif "attention_mask" in batch:
        key_padding_mask = np.asarray(batch["attention_mask"], dtype=np.bool_)
    else:
        key_padding_mask = np.ones_like(input_ids, dtype=np.bool_)

    if "seq_id" in batch:
        seq_id = np.asarray(batch["seq_id"], dtype=np.int64)
    else:
        seq_id = np.where(key_padding_mask, 0, -1).astype(np.int64)

    return {
        "input_ids": input_ids,
        "labels": labels,
        "seq_id": seq_id,
        "key_padding_mask": key_padding_mask,
    }


def combine_distill_batches(batches: list[dict]) -> dict:
    """Concatenate consecutive cached teacher batches into one larger student batch."""
    if not batches:
        raise ValueError("combine_distill_batches requires at least one batch")
    if len(batches) == 1:
        return batches[0]

    seq_len = int(batches[0]["input_ids"].shape[1])
    vocab_size = int(batches[0]["teacher_logits_fp16"].shape[1])
    for batch in batches:
        if int(batch["input_ids"].shape[1]) != seq_len:
            raise ValueError("cannot combine distill batches with different sequence lengths")
        if int(batch["teacher_logits_fp16"].shape[1]) != vocab_size:
            raise ValueError("cannot combine distill batches with different teacher vocab sizes")

    out = {
        "input_ids": np.concatenate([b["input_ids"] for b in batches], axis=0),
        "labels": np.concatenate([b["labels"] for b in batches], axis=0),
        "seq_id": np.concatenate([b["seq_id"] for b in batches], axis=0),
        "key_padding_mask": np.concatenate([b["key_padding_mask"] for b in batches], axis=0),
        "teacher_logits_fp16": np.concatenate(
            [b["teacher_logits_fp16"] for b in batches], axis=0),
    }
    for key in ("segment_count",):
        if all(key in b for b in batches):
            out[key] = np.concatenate([b[key] for b in batches], axis=0)
    for key in ("segment_cluster_id", "segment_row_id"):
        if all(key in b for b in batches):
            max_segments = max(int(b[key].shape[1]) for b in batches)
            padded = []
            for b in batches:
                arr = np.asarray(b[key])
                if arr.shape[1] == max_segments:
                    padded.append(arr)
                    continue
                pad = np.full(
                    (arr.shape[0], max_segments - arr.shape[1]),
                    -1,
                    dtype=arr.dtype,
                )
                padded.append(np.concatenate([arr, pad], axis=1))
            out[key] = np.concatenate(padded, axis=0)

    positions = []
    row_offset = 0
    for batch in batches:
        pos = np.asarray(batch["mask_positions"], dtype=np.int64).copy()
        pos[:, 0] += row_offset
        positions.append(pos)
        row_offset += int(batch["input_ids"].shape[0])
    out["mask_positions"] = np.concatenate(positions, axis=0)

    metas = [dict(b.get("_distill_meta", {})) for b in batches]
    meta0 = metas[0]
    out["_distill_meta"] = {
        **meta0,
        "real_tokens": int(sum(int(m.get("real_tokens", 0)) for m in metas)),
        "masked_tokens": int(sum(int(m.get("masked_tokens", 0)) for m in metas)),
        "batch_size": int(out["input_ids"].shape[0]),
        "combined_batches": len(batches),
        "component_batch_indices": [m.get("batch_idx") for m in metas],
        "component_manifest_indices": [m.get("manifest_index") for m in metas],
        "component_batch_sha256": [m.get("batch_sha256") for m in metas],
        "component_cache_epochs": [m.get("cache_epoch") for m in metas],
        "batch_idx_start": metas[0].get("batch_idx"),
        "batch_idx_end": metas[-1].get("batch_idx"),
        "manifest_index_start": metas[0].get("manifest_index"),
        "manifest_index_end": metas[-1].get("manifest_index"),
        "batch_sha256": batch_sha256_np(out),
    }
    return out


def split_distill_batch(batch: dict, split_batch_size: int) -> list[dict]:
    """Split one cached teacher batch into fixed-size student microbatches.

    Teacher-cache generation can use a larger inference batch than student training.  The
    split happens after validating the original cached row so the parent manifest hash still
    protects the data; each yielded microbatch gets its own derived hash in metadata.
    """
    if split_batch_size < 1:
        raise ValueError("split_batch_size must be >= 1")
    batch_size = int(batch["input_ids"].shape[0])
    if batch_size == split_batch_size:
        return [batch]
    if split_batch_size > batch_size:
        raise ValueError(
            f"split_batch_size={split_batch_size} exceeds cached batch size {batch_size}"
        )
    if batch_size % split_batch_size != 0:
        raise ValueError(
            f"cached batch size {batch_size} is not divisible by "
            f"split_batch_size={split_batch_size}; use a multiple to keep fixed JIT shapes"
        )

    mask_positions = np.asarray(batch["mask_positions"], dtype=np.int64)
    teacher_logits = np.asarray(batch["teacher_logits_fp16"])
    parent_meta = dict(batch.get("_distill_meta", {}))
    pieces: list[dict] = []
    for split_index, start in enumerate(range(0, batch_size, split_batch_size)):
        end = start + split_batch_size
        pos_mask = (mask_positions[:, 0] >= start) & (mask_positions[:, 0] < end)
        sub_positions = mask_positions[pos_mask].copy()
        sub_positions[:, 0] -= start

        sub_batch = {
            "input_ids": batch["input_ids"][start:end],
            "labels": batch["labels"][start:end],
            "seq_id": batch["seq_id"][start:end],
            "key_padding_mask": batch["key_padding_mask"][start:end],
            "mask_positions": sub_positions,
            "teacher_logits_fp16": teacher_logits[pos_mask],
        }
        for key in ("segment_count", "segment_cluster_id", "segment_row_id"):
            if key in batch:
                sub_batch[key] = batch[key][start:end]
        expected_positions = canonical_mask_positions(sub_batch["labels"])
        if not np.array_equal(sub_positions, expected_positions):
            raise ValueError(
                f"split {split_index} from batch_idx={parent_meta.get('batch_idx')}: "
                "mask positions do not match labels != -100"
            )
        if sub_batch["teacher_logits_fp16"].shape[0] != sub_positions.shape[0]:
            raise ValueError(
                f"split {split_index} from batch_idx={parent_meta.get('batch_idx')}: "
                "teacher logits do not align with split mask positions"
            )

        split_hash = batch_sha256_np(sub_batch)
        sub_batch["_distill_meta"] = {
            **parent_meta,
            "source_batch_idx": parent_meta.get("batch_idx"),
            "source_batch_sha256": parent_meta.get("batch_sha256"),
            "source_batch_size": batch_size,
            "split_batch_size": split_batch_size,
            "split_index": split_index,
            "split_start": start,
            "split_end": end,
            "real_tokens": int(np.asarray(sub_batch["key_padding_mask"], dtype=np.bool_).sum()),
            "masked_tokens": int(sub_positions.shape[0]),
            "batch_size": split_batch_size,
            "batch_sha256": split_hash,
        }
        pieces.append(sub_batch)
    return pieces


def _as_json_rows(path: str | os.PathLike) -> list[dict]:
    rows: list[dict] = []
    with open(path) as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{lineno}: manifest row must be an object")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: manifest has no rows")
    return rows


class DistillCacheReader:
    """Read and validate an ESMC teacher-logit manifest."""

    def __init__(
        self,
        manifest_path: str | os.PathLike,
        *,
        verify_hash: bool = True,
        prefetch: bool = True,
        cluster_sidecar_dir: str | os.PathLike | None = None,
    ):
        self.manifest_path = Path(manifest_path)
        self.root = self.manifest_path.parent
        self.rows = _as_json_rows(self.manifest_path)
        self.verify_hash = verify_hash
        self.prefetch = prefetch
        self.cluster_sidecar_dir = Path(cluster_sidecar_dir) if cluster_sidecar_dir else None
        self.max_masked_tokens = max(int(r.get("masked_tokens", 0)) for r in self.rows)
        self.total_real_tokens = sum(int(r.get("real_tokens", 0)) for r in self.rows)
        self._shard_cache: tuple[Path, dict[str, np.ndarray]] | None = None
        self._cluster_shard_cache: tuple[Path, dict[str, np.ndarray]] | None = None
        self._prefetch: tuple[Path, Future[dict[str, np.ndarray]]] | None = None
        self._prefetch_executor: ThreadPoolExecutor | None = None

    def __len__(self) -> int:
        return len(self.rows)

    def close(self):
        self._shard_cache = None
        self._cluster_shard_cache = None
        if self._prefetch is not None:
            self._prefetch[1].cancel()
            self._prefetch = None
        if self._prefetch_executor is not None:
            try:
                self._prefetch_executor.shutdown(wait=False, cancel_futures=True)
            except TypeError:
                self._prefetch_executor.shutdown(wait=False)
            self._prefetch_executor = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _shard_path(self, row: dict) -> Path:
        raw = row.get("shard_path")
        if not raw:
            raise ValueError(f"manifest row {row.get('batch_idx')} missing shard_path")
        path = Path(raw)
        return path if path.is_absolute() else self.root / path

    def _cluster_sidecar_path(self, row: dict) -> Path:
        if self.cluster_sidecar_dir is None:
            raise ValueError("cluster sidecar requested but no cluster_sidecar_dir is set")
        raw = row.get("shard_path")
        if not raw:
            raise ValueError(f"manifest row {row.get('batch_idx')} missing shard_path")
        path = Path(raw)
        if path.is_absolute():
            try:
                path = path.relative_to(self.root)
            except ValueError:
                path = Path(path.name)
        return self.cluster_sidecar_dir / path

    @staticmethod
    def _materialize_shard(path: Path) -> dict[str, np.ndarray]:
        with np.load(path, allow_pickle=False) as shard:
            # np.savez_compressed stores each member as a compressed ZIP entry. Keeping the
            # NpzFile object open still decompresses each array access, so materialize the shard
            # once and slice the in-memory arrays for the 128-ish rows in it.
            return {key: shard[key] for key in shard.files}

    def _executor(self) -> ThreadPoolExecutor:
        if self._prefetch_executor is None:
            self._prefetch_executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="distill-cache-prefetch",
            )
        return self._prefetch_executor

    def _open_shard(self, row: dict) -> tuple[Path, dict[str, np.ndarray], bool]:
        path = self._shard_path(row)
        entered_new_shard = False
        if self._shard_cache is None or self._shard_cache[0] != path:
            if self._prefetch is not None and self._prefetch[0] == path:
                future = self._prefetch[1]
                try:
                    self._shard_cache = (path, future.result())
                finally:
                    self._prefetch = None
            else:
                if self._prefetch is not None:
                    self._prefetch[1].cancel()
                    self._prefetch = None
                self._shard_cache = (path, self._materialize_shard(path))
            entered_new_shard = True
        return self._shard_cache[0], self._shard_cache[1], entered_new_shard

    def _open_cluster_sidecar(self, row: dict) -> tuple[Path, dict[str, np.ndarray]]:
        path = self._cluster_sidecar_path(row)
        if self._cluster_shard_cache is None or self._cluster_shard_cache[0] != path:
            if not path.exists():
                raise FileNotFoundError(f"cluster sidecar shard missing: {path}")
            self._cluster_shard_cache = (path, self._materialize_shard(path))
        return self._cluster_shard_cache

    def _next_distinct_shard_index(self, index: int, *, repeat: bool) -> int | None:
        current_path = self._shard_path(self.rows[index])
        n = len(self.rows)
        max_ahead = n if repeat else n - index - 1
        for offset in range(1, max_ahead + 1):
            next_index = (index + offset) % n
            if not repeat and next_index <= index:
                break
            if self._shard_path(self.rows[next_index]) != current_path:
                return next_index
        return None

    def _schedule_prefetch(self, index: int, *, repeat: bool):
        if not self.prefetch:
            return
        next_index = self._next_distinct_shard_index(index, repeat=repeat)
        if next_index is None:
            return
        path = self._shard_path(self.rows[next_index])
        if self._shard_cache is not None and self._shard_cache[0] == path:
            return
        if self._prefetch is not None:
            if self._prefetch[0] == path:
                return
            self._prefetch[1].cancel()
        self._prefetch = (path, self._executor().submit(self._materialize_shard, path))

    @staticmethod
    def _select_batch_array(arr: np.ndarray, row: dict, key: str) -> np.ndarray:
        batch_in_shard = int(row.get("batch_in_shard", row.get("shard_batch_idx", 0)))
        if arr.ndim >= 3:
            if batch_in_shard >= arr.shape[0]:
                raise ValueError(
                    f"batch_in_shard={batch_in_shard} outside {key} shard shape {arr.shape}"
                )
            return arr[batch_in_shard]
        return arr

    @staticmethod
    def _slice_rows(arr: np.ndarray, row: dict, key: str) -> np.ndarray:
        start = int(row.get("row_start", row.get("logit_row_start", 0)))
        end = int(row.get("row_end", row.get("logit_row_end", arr.shape[0])))
        if start < 0 or end < start or end > arr.shape[0]:
            raise ValueError(
                f"invalid row offsets for {key}: start={start} end={end} shape={arr.shape}"
            )
        return arr[start:end]

    def load_batch(self, index: int, *, repeat: bool = False) -> dict:
        row = self.rows[index]
        _path, shard, entered_new_shard = self._open_shard(row)

        arrays = {}
        for key in ("input_ids", "labels", "seq_id", "key_padding_mask"):
            if key in shard:
                arrays[key] = self._select_batch_array(shard[key], row, key)
        if "key_padding_mask" not in arrays and "attention_mask" in shard:
            arrays["key_padding_mask"] = self._select_batch_array(
                shard["attention_mask"], row, "attention_mask"
            )
        batch = normalize_cache_batch(arrays)

        if "mask_positions" not in shard:
            raise ValueError(f"{self._shard_path(row)} missing mask_positions")
        mask_positions = shard["mask_positions"]
        if mask_positions.ndim != 2 or mask_positions.shape[1] not in (2, 3):
            raise ValueError(f"mask_positions must have shape (N,2) or (N,3), got {mask_positions.shape}")
        if mask_positions.shape[1] == 3:
            batch_in_shard = int(row.get("batch_in_shard", row.get("shard_batch_idx", 0)))
            mask_positions = mask_positions[mask_positions[:, 0] == batch_in_shard][:, 1:3]
        else:
            mask_positions = self._slice_rows(mask_positions, row, "mask_positions")
        mask_positions = np.asarray(mask_positions, dtype=np.int64)

        logits_key = "teacher_logits_fp16" if "teacher_logits_fp16" in shard else "teacher_logits"
        if logits_key not in shard:
            raise ValueError(f"{self._shard_path(row)} missing teacher_logits_fp16")
        teacher_logits = self._slice_rows(shard[logits_key], row, logits_key)
        teacher_logits = np.asarray(teacher_logits)

        self._validate(row, batch, mask_positions, teacher_logits)
        batch.update({
            "mask_positions": mask_positions,
            "teacher_logits_fp16": teacher_logits.astype(np.float16, copy=False),
            "_distill_meta": dict(row),
        })
        if self.cluster_sidecar_dir is not None:
            _sidecar_path, sidecar = self._open_cluster_sidecar(row)
            batch_in_shard = int(row.get("batch_in_shard", row.get("shard_batch_idx", 0)))
            for key in ("segment_count", "segment_cluster_id", "segment_row_id"):
                if key not in sidecar:
                    raise ValueError(f"{self._cluster_sidecar_path(row)} missing {key}")
                arr = sidecar[key]
                if arr.ndim < 2:
                    raise ValueError(f"cluster sidecar {key} must include batch dim, got {arr.shape}")
                if batch_in_shard >= arr.shape[0]:
                    raise ValueError(
                        f"batch_in_shard={batch_in_shard} outside sidecar {key} shape {arr.shape}"
                    )
                batch[key] = np.asarray(arr[batch_in_shard])
            self._validate_cluster_sidecar(row, batch)
        if entered_new_shard:
            self._schedule_prefetch(index, repeat=repeat)
        return batch

    def _validate_cluster_sidecar(self, row: dict, batch: dict):
        seq_id = np.asarray(batch["seq_id"], dtype=np.int64)
        seg_count = np.asarray(batch["segment_count"], dtype=np.int64)
        seg_cluster = np.asarray(batch["segment_cluster_id"], dtype=np.int64)
        seg_row = np.asarray(batch["segment_row_id"], dtype=np.int64)
        if seg_count.shape != seq_id.shape[:1]:
            raise ValueError(
                f"batch_idx={row.get('batch_idx')}: segment_count shape {seg_count.shape} "
                f"does not match batch rows {seq_id.shape[:1]}"
            )
        if seg_cluster.shape != seg_row.shape or seg_cluster.shape[0] != seq_id.shape[0]:
            raise ValueError(
                f"batch_idx={row.get('batch_idx')}: sidecar segment arrays have incompatible "
                f"shapes cluster={seg_cluster.shape} row={seg_row.shape} seq={seq_id.shape}"
            )
        for batch_row in range(seq_id.shape[0]):
            valid = seq_id[batch_row] >= 0
            if not bool(valid.any()):
                continue
            max_seg = int(seq_id[batch_row][valid].max())
            if int(seg_count[batch_row]) <= max_seg:
                raise ValueError(
                    f"batch_idx={row.get('batch_idx')} row={batch_row}: segment_count="
                    f"{int(seg_count[batch_row])} but max seq_id={max_seg}"
                )
            if max_seg >= seg_cluster.shape[1]:
                raise ValueError(
                    f"batch_idx={row.get('batch_idx')} row={batch_row}: max seq_id={max_seg} "
                    f"outside sidecar width={seg_cluster.shape[1]}"
                )
            used = np.arange(max_seg + 1)
            if bool((seg_cluster[batch_row, used] < 0).any()):
                raise ValueError(
                    f"batch_idx={row.get('batch_idx')} row={batch_row}: negative cluster id "
                    "for a used segment"
                )

    def _validate(
        self,
        row: dict,
        batch: dict,
        mask_positions: np.ndarray,
        teacher_logits: np.ndarray,
    ):
        labels = batch["labels"]
        expected_positions = canonical_mask_positions(labels)
        if not np.array_equal(mask_positions, expected_positions):
            raise ValueError(
                f"batch_idx={row.get('batch_idx')}: mask_positions do not match labels != -100 "
                f"({mask_positions.shape[0]} rows vs {expected_positions.shape[0]})"
            )
        if teacher_logits.ndim != 2:
            raise ValueError(
                f"batch_idx={row.get('batch_idx')}: teacher logits must be 2D, got {teacher_logits.shape}"
            )
        if teacher_logits.shape[0] != mask_positions.shape[0]:
            raise ValueError(
                f"batch_idx={row.get('batch_idx')}: teacher rows {teacher_logits.shape[0]} "
                f"!= masked positions {mask_positions.shape[0]}"
            )
        if not np.isfinite(teacher_logits).all():
            raise ValueError(f"batch_idx={row.get('batch_idx')}: non-finite teacher logits")

        masked_tokens = int(mask_positions.shape[0])
        real_tokens = int(np.asarray(batch["key_padding_mask"], dtype=np.bool_).sum())
        if "masked_tokens" in row and int(row["masked_tokens"]) != masked_tokens:
            raise ValueError(
                f"batch_idx={row.get('batch_idx')}: manifest masked_tokens={row['masked_tokens']} "
                f"but shard has {masked_tokens}"
            )
        if "real_tokens" in row and int(row["real_tokens"]) != real_tokens:
            raise ValueError(
                f"batch_idx={row.get('batch_idx')}: manifest real_tokens={row['real_tokens']} "
                f"but shard has {real_tokens}"
            )
        if "vocab_size" in row and int(row["vocab_size"]) != teacher_logits.shape[1]:
            raise ValueError(
                f"batch_idx={row.get('batch_idx')}: manifest vocab_size={row['vocab_size']} "
                f"but teacher logits have width {teacher_logits.shape[1]}"
            )
        if self.verify_hash and row.get("batch_sha256"):
            observed = batch_sha256_np(batch)
            if observed != row["batch_sha256"]:
                raise ValueError(
                    f"batch_idx={row.get('batch_idx')}: batch_sha256 mismatch: "
                    f"manifest={row['batch_sha256']} observed={observed}"
                )

    def iter_batches(
        self,
        *,
        repeat: bool = False,
        combine_batches: int = 1,
        split_batch_size: int = 0,
    ) -> Iterator[dict]:
        if combine_batches < 1:
            raise ValueError("combine_batches must be >= 1")
        if combine_batches > 1:
            source = self.iter_batches(
                repeat=repeat,
                combine_batches=1,
                split_batch_size=split_batch_size,
            )
            while True:
                chunk = []
                for _ in range(combine_batches):
                    try:
                        chunk.append(next(source))
                    except StopIteration:
                        if chunk:
                            yield combine_distill_batches(chunk)
                        return
                yield combine_distill_batches(chunk)
            return

        epoch = 0
        while True:
            for i, row in enumerate(self.rows):
                batch = self.load_batch(i, repeat=repeat)
                pieces = (
                    split_distill_batch(batch, split_batch_size)
                    if split_batch_size > 0 else [batch]
                )
                for piece in pieces:
                    meta = dict(piece["_distill_meta"])
                    meta["cache_epoch"] = epoch
                    meta["manifest_index"] = i
                    piece["_distill_meta"] = meta
                    yield piece
            if not repeat:
                break
            epoch += 1


def pad_distill_arrays(batch: dict, pad_to: int) -> dict:
    """Pad variable masked-position rows to a fixed length for JAX JIT."""
    count = int(batch["mask_positions"].shape[0])
    if pad_to < count:
        raise ValueError(f"pad_to={pad_to} < masked rows {count}")
    out = dict(batch)
    pos = np.zeros((pad_to, 2), dtype=np.int64)
    logits = np.zeros((pad_to, batch["teacher_logits_fp16"].shape[1]), dtype=np.float16)
    pos[:count] = batch["mask_positions"]
    logits[:count] = batch["teacher_logits_fp16"]
    out["mask_positions"] = pos
    out["teacher_logits_fp16"] = logits
    out["mask_count"] = np.asarray(count, dtype=np.int32)
    return out


def torch_distill_loss(
    student_logits,
    labels,
    mask_positions,
    teacher_logits,
    *,
    temperature: float = 2.0,
    hard_ce_weight: float = 0.5,
    distill_weight: float = 1.0,
) -> dict:
    """PyTorch masked CE + reverse-KL distillation loss."""
    import torch
    import torch.nn.functional as F

    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    if mask_positions.numel() == 0:
        raise ValueError("distillation batch has zero masked positions")
    rows = mask_positions[:, 0].long()
    cols = mask_positions[:, 1].long()
    teacher = teacher_logits.float()
    vocab = teacher.shape[-1]
    student = student_logits[rows, cols, :vocab].float()
    target = labels[rows, cols].long()
    if bool((target < 0).any()) or bool((target >= vocab).any()):
        raise ValueError("masked labels are outside the teacher/student vocab support")

    mlm_loss = F.cross_entropy(student, target)
    temp = float(temperature)
    s_logp_t = F.log_softmax(student / temp, dim=-1)
    t_logp_t = F.log_softmax(teacher / temp, dim=-1)
    s_prob_t = s_logp_t.exp()
    distill_kl = (s_prob_t * (s_logp_t - t_logp_t)).sum(dim=-1).mean()
    distill_loss = float(distill_weight) * (temp ** 2) * distill_kl
    loss = float(hard_ce_weight) * mlm_loss + distill_loss

    s_logp = F.log_softmax(student, dim=-1)
    t_logp = F.log_softmax(teacher, dim=-1)
    student_entropy = -(s_logp.exp() * s_logp).sum(dim=-1).mean()
    teacher_entropy = -(t_logp.exp() * t_logp).sum(dim=-1).mean()
    return {
        "loss": loss,
        "mlm_loss": mlm_loss,
        "distill_kl": distill_kl,
        "distill_loss": distill_loss,
        "teacher_entropy": teacher_entropy,
        "student_entropy": student_entropy,
        "masked_tokens": torch.as_tensor(mask_positions.shape[0], device=student_logits.device),
    }


def jax_distill_loss(
    student_logits,
    labels,
    mask_positions,
    teacher_logits,
    mask_count=None,
    *,
    temperature: float = 2.0,
    hard_ce_weight: float = 0.5,
    distill_weight: float = 1.0,
) -> dict:
    """JAX masked CE + reverse-KL distillation loss.

    ``mask_positions`` and ``teacher_logits`` may be padded.  ``mask_count`` gives the number of
    valid rows; when omitted, every row is treated as valid.
    """
    import jax
    import jax.numpy as jnp

    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    teacher = teacher_logits.astype(jnp.float32)
    vocab = teacher.shape[-1]
    m = mask_positions.shape[0]
    if mask_count is None:
        valid = jnp.ones((m,), dtype=jnp.float32)
        denom = jnp.asarray(max(m, 1), jnp.float32)
    else:
        valid = (jnp.arange(m) < mask_count).astype(jnp.float32)
        denom = jnp.maximum(jnp.sum(valid), jnp.asarray(1.0, jnp.float32))

    rows = mask_positions[:, 0]
    cols = mask_positions[:, 1]
    student = student_logits[rows, cols, :vocab].astype(jnp.float32)
    target = labels[rows, cols]
    safe_target = jnp.where(valid > 0, target, 0)

    logp = jax.nn.log_softmax(student, axis=-1)
    nll = -jnp.take_along_axis(logp, safe_target[:, None], axis=-1)[:, 0]
    mlm_loss = jnp.sum(valid * nll) / denom

    temp = float(temperature)
    s_logp_t = jax.nn.log_softmax(student / temp, axis=-1)
    t_logp_t = jax.nn.log_softmax(teacher / temp, axis=-1)
    s_prob_t = jnp.exp(s_logp_t)
    per_row_kl = jnp.sum(s_prob_t * (s_logp_t - t_logp_t), axis=-1)
    distill_kl = jnp.sum(valid * per_row_kl) / denom
    distill_loss = float(distill_weight) * (temp ** 2) * distill_kl
    loss = float(hard_ce_weight) * mlm_loss + distill_loss

    t_logp = jax.nn.log_softmax(teacher, axis=-1)
    per_teacher_entropy = -jnp.sum(jnp.exp(t_logp) * t_logp, axis=-1)
    per_student_entropy = -jnp.sum(jnp.exp(logp) * logp, axis=-1)
    teacher_entropy = jnp.sum(valid * per_teacher_entropy) / denom
    student_entropy = jnp.sum(valid * per_student_entropy) / denom
    return {
        "loss": loss,
        "mlm_loss": mlm_loss,
        "distill_kl": distill_kl,
        "distill_loss": distill_loss,
        "teacher_entropy": teacher_entropy,
        "student_entropy": student_entropy,
        "masked_tokens": denom,
    }
