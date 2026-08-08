"""Dashboard logging contract for the JAX ESMC benchmark."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


def _load_bench_module():
    path = Path(__file__).resolve().parents[1] / "tools" / "bench_jax_esmc.py"
    spec = importlib.util.spec_from_file_location("bench_jax_esmc", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_jax_bench_logger_matches_dashboard_schema(tmp_path, monkeypatch):
    bench = _load_bench_module()
    monkeypatch.setattr(bench, "RUNS_DIR", str(tmp_path))

    logger = bench.RunLogger(
        "jax-format",
        {
            "run_id": "jax-format",
            "arm": "esmc",
            "model": "ESMC-JAX",
            "n_params": 152_078_144,
            "config": {"framework": "jax", "precision": "fp8"},
            "status": "running",
        },
    )
    logger.log(step=0, loss=3.125, lr=0.02, tokens=16_384, wall_s=12.5)
    logger.set_status("done")

    meta = json.loads((tmp_path / "jax-format" / "meta.json").read_text())
    metrics = [
        json.loads(line)
        for line in (tmp_path / "jax-format" / "metrics.jsonl").read_text().splitlines()
    ]

    assert meta["status"] == "done"
    assert meta["config"]["framework"] == "jax"
    assert len(metrics) == 1
    assert set(metrics[0]) == {"step", "loss", "lr", "tokens", "wall_s"}


def test_jax_logger_preserves_queued_config_fields(tmp_path, monkeypatch):
    bench = _load_bench_module()
    monkeypatch.setattr(bench, "RUNS_DIR", str(tmp_path))
    run_dir = tmp_path / "jax-queued-merge"
    run_dir.mkdir()
    (run_dir / "meta.json").write_text(json.dumps({
        "run_id": "jax-queued-merge",
        "status": "queued",
        "config": {
            "base_run_id": "debug-base",
            "base_deltas": ["framework=jax!=pytorch"],
            "precision": "queued-placeholder",
        },
    }))

    bench.RunLogger(
        "jax-queued-merge",
        {
            "run_id": "jax-queued-merge",
            "arm": "esmc",
            "model": "ESMC-JAX",
            "n_params": 152_078_144,
            "config": {"framework": "jax", "precision": "bf16"},
            "status": "running",
        },
    )

    meta = json.loads((tmp_path / "jax-queued-merge" / "meta.json").read_text())
    assert meta["status"] == "running"
    assert meta["config"]["base_run_id"] == "debug-base"
    assert meta["config"]["base_deltas"] == ["framework=jax!=pytorch"]
    assert meta["config"]["precision"] == "bf16"


def test_jax_expected_first_batch_guard_marks_mismatch_failed(tmp_path, monkeypatch):
    bench = _load_bench_module()
    monkeypatch.setattr(bench, "RUNS_DIR", str(tmp_path))

    logger = bench.RunLogger(
        "jax-first-batch-guard",
        {
            "run_id": "jax-first-batch-guard",
            "arm": "esmc",
            "model": "ESMC-JAX",
            "n_params": 152_078_144,
            "config": {"framework": "jax"},
            "status": "running",
        },
    )

    with pytest.raises(SystemExit, match="first batch hash mismatch"):
        bench._enforce_expected_first_batch(
            logger,
            "expected00000000",
            {"first_batch_sha256": "observed00000000"},
        )

    meta = json.loads((tmp_path / "jax-first-batch-guard" / "meta.json").read_text())
    assert meta["status"] == "failed"
    assert meta["config"]["first_batch_matches_expected"] is False


def test_jax_model_size_preset_overrides_dimensions():
    bench = _load_bench_module()

    class Args:
        model_size = "esmc-300m"
        d_model = 1
        n_heads = 1
        n_layers = 1

    args = Args()
    bench.apply_model_size_preset(args)
    assert (args.d_model, args.n_heads, args.n_layers) == (960, 15, 30)
    assert bench.model_size_from_shape(args.d_model, args.n_heads, args.n_layers) == "esmc-300m"


def test_jax_npz_loader_is_strict_about_shapes(tmp_path):
    bench = _load_bench_module()
    template = {
        "embed": np.zeros((2, 3), dtype=np.float32),
        "layers": [{"ln1_g": np.zeros((3,), dtype=np.float32)}],
    }
    good = tmp_path / "good.npz"
    np.savez(good, embed=np.ones((2, 3), dtype=np.float32),
             **{"layers.0.ln1_g": np.ones((3,), dtype=np.float32)})
    loaded = bench.load_npz_params_like(template, str(good))
    assert loaded["embed"].shape == (2, 3)
    assert loaded["layers"][0]["ln1_g"].shape == (3,)

    bad = tmp_path / "bad.npz"
    np.savez(bad, embed=np.ones((2, 4), dtype=np.float32),
             **{"layers.0.ln1_g": np.ones((3,), dtype=np.float32)})
    with pytest.raises(ValueError, match="shape"):
        bench.load_npz_params_like(template, str(bad))
