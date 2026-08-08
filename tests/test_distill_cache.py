from __future__ import annotations

import json
import threading

import numpy as np
import pytest

from distill import (
    DistillCacheReader,
    batch_sha256_np,
    canonical_mask_positions,
    jax_distill_loss,
    split_distill_batch,
    torch_distill_loss,
)


def _fake_cache(tmp_path, *, corrupt_hash: bool = False):
    root = tmp_path / "cache"
    shard_dir = root / "shards"
    shard_dir.mkdir(parents=True)
    batch = {
        "input_ids": np.array([[0, 32, 6, 2], [0, 7, 32, 2]], dtype=np.int64),
        "labels": np.array([[-100, 5, -100, -100], [-100, -100, 8, -100]], dtype=np.int64),
        "seq_id": np.array([[0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.int64),
        "key_padding_mask": np.ones((2, 4), dtype=np.bool_),
    }
    mask_positions = canonical_mask_positions(batch["labels"])
    teacher = np.array(
        [
            [0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0, 0.25],
            [1.5, -0.5, 0.25, 0.0, -1.0, 0.75, 1.0, -2.0],
        ],
        dtype=np.float16,
    )
    np.savez(
        shard_dir / "shard_000000.npz",
        input_ids=batch["input_ids"][None, ...],
        labels=batch["labels"][None, ...],
        seq_id=batch["seq_id"][None, ...],
        key_padding_mask=batch["key_padding_mask"][None, ...],
        mask_positions=mask_positions,
        teacher_logits_fp16=teacher,
    )
    row = {
        "batch_idx": 0,
        "batch_sha256": "bad" if corrupt_hash else batch_sha256_np(batch),
        "real_tokens": 8,
        "masked_tokens": 2,
        "shard_path": "shards/shard_000000.npz",
        "batch_in_shard": 0,
        "row_start": 0,
        "row_end": 2,
        "teacher_model": "esmc_6b",
        "teacher_precision": "bf16",
        "loader_config": {"loader": "fake"},
        "mask_strategy": "bert",
        "mask_rate": 0.15,
        "vocab_size": 8,
    }
    manifest = root / "manifest.jsonl"
    manifest.write_text(json.dumps(row) + "\n")
    return manifest, batch, mask_positions, teacher


def _fake_two_shard_cache(tmp_path):
    root = tmp_path / "cache"
    shard_dir = root / "shards"
    shard_dir.mkdir(parents=True)
    rows = []
    expected = []
    for batch_idx in range(2):
        batch = {
            "input_ids": np.array(
                [[0, 32, 6 + batch_idx, 2], [0, 7 + batch_idx, 32, 2]],
                dtype=np.int64,
            ),
            "labels": np.array(
                [[-100, 5 + batch_idx, -100, -100], [-100, -100, 8 + batch_idx, -100]],
                dtype=np.int64,
            ),
            "seq_id": np.array([[0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.int64),
            "key_padding_mask": np.ones((2, 4), dtype=np.bool_),
        }
        mask_positions = canonical_mask_positions(batch["labels"])
        teacher = np.full((2, 8), batch_idx, dtype=np.float16)
        shard_name = f"shard_{batch_idx:06d}.npz"
        np.savez(
            shard_dir / shard_name,
            input_ids=batch["input_ids"][None, ...],
            labels=batch["labels"][None, ...],
            seq_id=batch["seq_id"][None, ...],
            key_padding_mask=batch["key_padding_mask"][None, ...],
            mask_positions=mask_positions,
            teacher_logits_fp16=teacher,
        )
        rows.append({
            "batch_idx": batch_idx,
            "batch_sha256": batch_sha256_np(batch),
            "real_tokens": 8,
            "masked_tokens": 2,
            "shard_path": f"shards/{shard_name}",
            "batch_in_shard": 0,
            "row_start": 0,
            "row_end": 2,
            "teacher_model": "esmc_6b",
            "teacher_precision": "bf16",
            "loader_config": {"loader": "fake"},
            "mask_strategy": "bert",
            "mask_rate": 0.15,
            "vocab_size": 8,
        })
        expected.append((batch, mask_positions, teacher))
    manifest = root / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return manifest, expected


def test_distill_cache_reader_round_trips_and_repeats(tmp_path):
    manifest, batch, mask_positions, teacher = _fake_cache(tmp_path)
    reader = DistillCacheReader(manifest)

    loaded = reader.load_batch(0)
    for key, expected in batch.items():
        assert np.array_equal(loaded[key], expected)
    assert np.array_equal(loaded["mask_positions"], mask_positions)
    assert np.array_equal(loaded["teacher_logits_fp16"], teacher)
    assert reader.max_masked_tokens == 2
    assert reader.total_real_tokens == 8

    it = reader.iter_batches(repeat=True)
    assert next(it)["_distill_meta"]["cache_epoch"] == 0
    assert next(it)["_distill_meta"]["cache_epoch"] == 1


def test_distill_cache_reader_prefetches_next_shard(tmp_path, monkeypatch):
    manifest, expected = _fake_two_shard_cache(tmp_path)
    reader = DistillCacheReader(manifest)
    original_materialize = reader._materialize_shard
    calls = []

    def materialize(path):
        calls.append((path.name, threading.current_thread().name))
        return original_materialize(path)

    monkeypatch.setattr(reader, "_materialize_shard", materialize)
    first = reader.load_batch(0)
    assert np.array_equal(first["input_ids"], expected[0][0]["input_ids"])
    assert reader._prefetch is not None
    assert reader._prefetch[0].name == "shard_000001.npz"
    reader._prefetch[1].result(timeout=2)

    second = reader.load_batch(1)
    assert np.array_equal(second["input_ids"], expected[1][0]["input_ids"])
    assert reader._shard_cache is not None
    assert reader._shard_cache[0].name == "shard_000001.npz"
    assert ("shard_000001.npz", "MainThread") not in calls
    assert any(name == "shard_000001.npz" and thread.startswith("distill-cache-prefetch")
               for name, thread in calls)
    reader.close()


def test_distill_cache_reader_combines_batches_with_shifted_mask_positions(tmp_path):
    manifest, expected = _fake_two_shard_cache(tmp_path)
    reader = DistillCacheReader(manifest)

    combined = next(reader.iter_batches(repeat=False, combine_batches=2))
    expected_input = np.concatenate([expected[0][0]["input_ids"], expected[1][0]["input_ids"]])
    expected_labels = np.concatenate([expected[0][0]["labels"], expected[1][0]["labels"]])
    shifted_second_positions = expected[1][1].copy()
    shifted_second_positions[:, 0] += expected[0][0]["input_ids"].shape[0]
    expected_positions = np.concatenate([expected[0][1], shifted_second_positions])

    assert np.array_equal(combined["input_ids"], expected_input)
    assert np.array_equal(combined["labels"], expected_labels)
    assert np.array_equal(combined["mask_positions"], expected_positions)
    assert np.array_equal(
        combined["teacher_logits_fp16"],
        np.concatenate([expected[0][2], expected[1][2]]),
    )
    meta = combined["_distill_meta"]
    assert meta["combined_batches"] == 2
    assert meta["real_tokens"] == 16
    assert meta["masked_tokens"] == 4
    assert meta["component_batch_indices"] == [0, 1]
    reader.close()


def test_distill_cache_reader_splits_cached_teacher_batch(tmp_path):
    root = tmp_path / "cache"
    shard_dir = root / "shards"
    shard_dir.mkdir(parents=True)
    batch = {
        "input_ids": np.array(
            [
                [0, 32, 6, 2],
                [0, 7, 32, 2],
                [0, 32, 8, 2],
                [0, 9, 32, 2],
            ],
            dtype=np.int64,
        ),
        "labels": np.array(
            [
                [-100, 5, -100, -100],
                [-100, -100, 8, -100],
                [-100, 9, -100, -100],
                [-100, -100, 10, -100],
            ],
            dtype=np.int64,
        ),
        "seq_id": np.zeros((4, 4), dtype=np.int64),
        "key_padding_mask": np.ones((4, 4), dtype=np.bool_),
    }
    mask_positions = canonical_mask_positions(batch["labels"])
    teacher = np.arange(4 * 8, dtype=np.float16).reshape(4, 8)
    np.savez(
        shard_dir / "shard_000000.npz",
        input_ids=batch["input_ids"][None, ...],
        labels=batch["labels"][None, ...],
        seq_id=batch["seq_id"][None, ...],
        key_padding_mask=batch["key_padding_mask"][None, ...],
        mask_positions=mask_positions,
        teacher_logits_fp16=teacher,
    )
    row = {
        "batch_idx": 0,
        "batch_sha256": batch_sha256_np(batch),
        "real_tokens": 16,
        "masked_tokens": 4,
        "shard_path": "shards/shard_000000.npz",
        "batch_in_shard": 0,
        "row_start": 0,
        "row_end": 4,
        "teacher_model": "esmc_6b",
        "teacher_precision": "bf16",
        "loader_config": {"loader": "fake", "batch_size": 4},
        "mask_strategy": "bert",
        "mask_rate": 0.15,
        "vocab_size": 8,
    }
    manifest = root / "manifest.jsonl"
    manifest.write_text(json.dumps(row) + "\n")

    reader = DistillCacheReader(manifest)
    pieces = list(reader.iter_batches(repeat=False, split_batch_size=2))

    assert len(pieces) == 2
    assert np.array_equal(pieces[0]["input_ids"], batch["input_ids"][:2])
    assert np.array_equal(pieces[1]["input_ids"], batch["input_ids"][2:])
    assert np.array_equal(pieces[0]["mask_positions"], np.array([[0, 1], [1, 2]]))
    assert np.array_equal(pieces[1]["mask_positions"], np.array([[0, 1], [1, 2]]))
    assert np.array_equal(pieces[0]["teacher_logits_fp16"], teacher[:2])
    assert np.array_equal(pieces[1]["teacher_logits_fp16"], teacher[2:])
    assert pieces[0]["_distill_meta"]["source_batch_size"] == 4
    assert pieces[0]["_distill_meta"]["batch_size"] == 2
    assert pieces[1]["_distill_meta"]["split_index"] == 1
    reader.close()


def test_distill_cache_reader_combines_after_splitting(tmp_path):
    manifest, batch, mask_positions, teacher = _fake_cache(tmp_path)
    reader = DistillCacheReader(manifest)

    combined = next(reader.iter_batches(
        repeat=False,
        split_batch_size=1,
        combine_batches=2,
    ))

    assert np.array_equal(combined["input_ids"], batch["input_ids"])
    assert np.array_equal(combined["labels"], batch["labels"])
    assert np.array_equal(combined["mask_positions"], mask_positions)
    assert np.array_equal(combined["teacher_logits_fp16"], teacher)
    assert combined["_distill_meta"]["combined_batches"] == 2
    assert combined["_distill_meta"]["component_batch_indices"] == [0, 0]
    reader.close()


def test_split_distill_batch_rejects_invalid_size(tmp_path):
    manifest, *_ = _fake_cache(tmp_path)
    reader = DistillCacheReader(manifest)
    batch = reader.load_batch(0)

    with pytest.raises(ValueError, match="exceeds cached batch size"):
        split_distill_batch(batch, 3)
    reader.close()


def test_distill_cache_reader_hash_mismatch_fails_loudly(tmp_path):
    manifest, *_ = _fake_cache(tmp_path, corrupt_hash=True)
    reader = DistillCacheReader(manifest)

    with pytest.raises(ValueError, match="batch_sha256 mismatch"):
        reader.load_batch(0)


def test_torch_distill_loss_finite_and_weights_affect_total():
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    student = torch.randn(2, 4, 8, requires_grad=True)
    labels = torch.tensor([[-100, 5, -100, -100], [-100, -100, 6, -100]])
    mask_positions = torch.tensor([[0, 1], [1, 2]])
    teacher = torch.randn(2, 8, dtype=torch.float16)

    mixed = torch_distill_loss(
        student, labels, mask_positions, teacher,
        temperature=2.0, hard_ce_weight=0.5, distill_weight=1.0,
    )
    assert torch.isfinite(mixed["loss"])
    mixed["loss"].backward()
    assert torch.isfinite(student.grad).all()

    ce_only = torch_distill_loss(
        student.detach(), labels, mask_positions, teacher,
        temperature=2.0, hard_ce_weight=1.0, distill_weight=0.0,
    )
    kl_only = torch_distill_loss(
        student.detach(), labels, mask_positions, teacher,
        temperature=2.0, hard_ce_weight=0.0, distill_weight=1.0,
    )
    assert torch.allclose(ce_only["loss"], ce_only["mlm_loss"])
    assert torch.allclose(kl_only["loss"], kl_only["distill_loss"])
    assert not torch.allclose(ce_only["loss"], kl_only["loss"])


def test_jax_distill_loss_finite_and_weights_affect_total():
    pytest.importorskip("jax")
    import jax.numpy as jnp

    student = jnp.asarray(np.random.default_rng(0).normal(size=(2, 4, 8)), dtype=jnp.float32)
    labels = jnp.asarray([[-100, 5, -100, -100], [-100, -100, 6, -100]], dtype=jnp.int32)
    mask_positions = jnp.asarray([[0, 1], [1, 2]], dtype=jnp.int32)
    teacher = jnp.asarray(np.random.default_rng(1).normal(size=(2, 8)), dtype=jnp.float32)

    mixed = jax_distill_loss(
        student, labels, mask_positions, teacher,
        temperature=2.0, hard_ce_weight=0.5, distill_weight=1.0,
    )
    assert np.isfinite(float(mixed["loss"]))

    ce_only = jax_distill_loss(
        student, labels, mask_positions, teacher,
        temperature=2.0, hard_ce_weight=1.0, distill_weight=0.0,
    )
    kl_only = jax_distill_loss(
        student, labels, mask_positions, teacher,
        temperature=2.0, hard_ce_weight=0.0, distill_weight=1.0,
    )
    assert np.isclose(float(ce_only["loss"]), float(ce_only["mlm_loss"]))
    assert np.isclose(float(kl_only["loss"]), float(kl_only["distill_loss"]))
    assert not np.isclose(float(ce_only["loss"]), float(kl_only["loss"]))
