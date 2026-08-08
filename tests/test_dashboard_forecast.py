"""Tests for the dashboard's log-linear loss forecaster (`dashboard.loglinear_forecast`).

Primary guard: the regression that motivated the finite-check — DEGENERATE input (constant
loss -> R^2 = 0/0 = NaN, or a singular HAC covariance) must NOT return NaN/Inf forecast
values. Those would serialize to invalid JSON and freeze the dashboard's auto-refresh (the
same failure mode the `spearman` guard avoids); the function must return None instead.

Also checks the normal path returns a finite, sensible forecast, and that too-few points ->
None. CPU-only, offline. Skips where flask/statsmodels are absent (the dashboard runs under
`ml`); dashboard.py lives at the repo root, so add it to sys.path explicitly.
"""
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pytest.importorskip("flask")
pytest.importorskip("statsmodels")
import dashboard  # noqa: E402


def _series(n, a, b, noise=0.0, seed=0):
    """Synthetic log-linear loss series: loss = a + b*log10(step) (+ optional noise)."""
    import random
    rng = random.Random(seed)
    steps, losses = [], []
    for i in range(n):
        s = 100 + i * 50                       # strictly increasing, > 0
        steps.append(s)
        losses.append(a + b * math.log10(s) + (rng.uniform(-noise, noise) if noise else 0.0))
    return steps, losses


def test_forecast_normal_returns_finite():
    steps, losses = _series(200, a=3.0, b=-0.10, noise=0.01, seed=1)
    fc = dashboard.loglinear_forecast(steps, losses, warmup=0, target=250000)
    assert fc is not None
    for k in ("a", "b", "r2", "pred", "ci_lo", "ci_hi", "first_step", "last_step"):
        assert math.isfinite(fc[k]), f"{k} is not finite"
    assert fc["b"] < 0                          # decreasing loss
    assert fc["ci_lo"] <= fc["pred"] <= fc["ci_hi"]
    assert fc["first_step"] >= 100 and fc["last_step"] > fc["first_step"]
    assert fc["target_step"] == 250000


def test_forecast_constant_loss_returns_none():
    # constant loss -> R^2 = 0/0 = NaN; must be DROPPED, not emitted (dashboard-freeze guard)
    steps = [100 + i * 50 for i in range(40)]
    losses = [2.5] * 40
    assert dashboard.loglinear_forecast(steps, losses, warmup=0) is None


def test_forecast_too_few_points_returns_none():
    steps = [100 + i * 50 for i in range(10)]   # < 20 post-warmup points
    losses = [3.0 - 0.1 * math.log10(s) for s in steps]
    assert dashboard.loglinear_forecast(steps, losses, warmup=0) is None


def test_read_metrics_drops_nonfinite_rows(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_text(
        dashboard.json.dumps({"step": 0, "loss": 3.0, "tokens": 10, "wall_s": 1.0}) + "\n"
        + '{"step": 1, "loss": NaN, "tokens": 20, "wall_s": 2.0}\n'
        + dashboard.json.dumps({"step": 2, "loss": 2.9, "tokens": 30, "wall_s": 3.0}) + "\n"
    )
    rows = dashboard._read_metrics(path)
    assert [r["step"] for r in rows] == [0, 2]
    assert all(math.isfinite(r["loss"]) for r in rows)


def test_forecast_respects_warmup_filter():
    # 200 points but warmup excludes the first ~half; first_step must be past the cutoff.
    steps, losses = _series(200, a=3.0, b=-0.10, noise=0.01, seed=2)
    cutoff = steps[100]
    fc = dashboard.loglinear_forecast(steps, losses, warmup=cutoff, target=250000)
    assert fc is not None and fc["first_step"] > cutoff and fc["warmup"] == cutoff


def test_load_runs_shows_150m_but_hides_matched_small_smoke(tmp_path, monkeypatch):
    """Dashboard should show real 150M sweeps without resurrecting 55M smoke runs."""

    def write_run(run_id, n_params):
        run_dir = tmp_path / run_id
        run_dir.mkdir()
        (run_dir / "meta.json").write_text(
            dashboard.json.dumps({
                "run_id": run_id,
                "arm": "esmc",
                "model": "ESMC",
                "n_params": n_params,
                "status": "done",
                "config": {"optimizer": "muon", "loader": "packed"},
            })
        )
        (run_dir / "metrics.jsonl").write_text(
            dashboard.json.dumps({"step": 1000, "loss": 3.0}) + "\n"
        )

    write_run("esmc-150m", 150_000_000)
    write_run("esmc-55m", 55_000_000)
    monkeypatch.setattr(dashboard, "RUNS_DIR", str(tmp_path))

    assert [r["run_id"] for r in dashboard.load_runs()] == ["esmc-150m"]


def test_load_runs_shows_matched_small_bert_controls(tmp_path, monkeypatch):
    """Small BERT-mask diagnostics should be visible, but isolated in bert-controls."""

    run_dir = tmp_path / "debug-small-bert-control"
    run_dir.mkdir()
    (run_dir / "meta.json").write_text(
        dashboard.json.dumps({
            "run_id": run_dir.name,
            "arm": "esmc",
            "model": "ESMC",
            "n_params": 54_904_896,
            "status": "done",
            "data": "/home/cyrus/data/protein/packed/uniref90_clustered",
            "config": {
                "optimizer": "adamw",
                "loader": "clustered",
                "size": "matched-small",
                "mask_strategy": "bert",
                "precision": "bf16",
            },
        })
    )
    (run_dir / "metrics.jsonl").write_text(
        dashboard.json.dumps({"step": 1200, "loss": 2.9}) + "\n"
    )
    monkeypatch.setattr(dashboard, "RUNS_DIR", str(tmp_path))

    runs = dashboard.load_runs()
    assert [r["run_id"] for r in runs] == [run_dir.name]
    assert runs[0]["group"] == "bert-controls"


def test_dashboard_filters_probes_short_runs_and_defaults_to_comparable_esmc(tmp_path, monkeypatch):
    def write_run(run_id, *, arm="esmc", status="done", data="random", loader="random",
                  precision="fp16", step=1000, n_params=152_078_144,
                  time_limit_s=10800.0):
        run_dir = tmp_path / run_id
        run_dir.mkdir()
        (run_dir / "meta.json").write_text(
            dashboard.json.dumps({
                "run_id": run_id,
                "arm": arm,
                "model": "ESMC",
                "n_params": n_params,
                "status": status,
                "data": data,
                "config": {
                    "optimizer": "muon",
                    "size": "esmc-150m",
                    "batch_size": 32,
                    "max_len": 512,
                    "loader": loader,
                    "precision": precision,
                    "time_limit_s": time_limit_s,
                },
            })
        )
        (run_dir / "metrics.jsonl").write_text(
            dashboard.json.dumps({"step": step, "loss": 3.0}) + "\n"
        )

    write_run("esmc-good", data="/home/cyrus/data/protein/packed/uniref90_clustered",
              loader="clustered")
    write_run("esmc-short-bad", data="/home/cyrus/data/protein/packed/uniref90_clustered",
              loader="clustered", time_limit_s=900.0, step=6400)
    write_run("esmc-synthetic-bad", data="synthetic", loader="synthetic", step=32000)
    write_run("smoke-random-pytorch-fp16", data="random", loader="random", step=1)

    monkeypatch.setattr(dashboard, "RUNS_DIR", str(tmp_path))
    monkeypatch.setattr(dashboard, "data_inventory", lambda: [])
    monkeypatch.setattr(dashboard, "envs_info", lambda: [])
    monkeypatch.setattr(dashboard, "roadmap_directions", lambda: [])
    monkeypatch.setattr(dashboard, "gpu_stats", lambda: [])

    data = dashboard.build_data()
    assert data["default_group"] == "esmc-uniref90"
    assert [r["run_id"] for r in data["runs"]] == ["esmc-good"]
    assert data["runs"][0]["group"] == "esmc-uniref90"


def test_dashboard_defaults_to_bert_controls_when_present(tmp_path, monkeypatch):
    def write_run(run_id, *, mask_strategy="mask"):
        run_dir = tmp_path / run_id
        run_dir.mkdir()
        (run_dir / "meta.json").write_text(
            dashboard.json.dumps({
                "run_id": run_id,
                "arm": "esmc",
                "model": "ESMC",
                "n_params": 152_078_144,
                "status": "done",
                "data": "/home/cyrus/data/protein/packed/uniref90_clustered",
                "config": {
                    "optimizer": "adamw",
                    "loader": "clustered",
                    "size": "esmc-150m",
                    "mask_strategy": mask_strategy,
                    "precision": "bf16",
                    "time_limit_s": 10_800.0,
                },
            })
        )
        (run_dir / "metrics.jsonl").write_text(
            dashboard.json.dumps({"step": 1200, "loss": 3.0}) + "\n"
        )

    write_run("esmc-uniref90-main", mask_strategy="mask")
    write_run("debug-150m-adamw-bert-uniref90-clustered-20260618", mask_strategy="bert")
    monkeypatch.setattr(dashboard, "RUNS_DIR", str(tmp_path))
    monkeypatch.setattr(dashboard, "data_inventory", lambda: [])
    monkeypatch.setattr(dashboard, "envs_info", lambda: [])
    monkeypatch.setattr(dashboard, "roadmap_directions", lambda: [])
    monkeypatch.setattr(dashboard, "gpu_stats", lambda: [])

    data = dashboard.build_data()
    assert data["default_group"] == "bert-controls"
    assert {r["group"] for r in data["runs"]} == {"bert-controls", "other-current"}


def test_bert_150m_controls_are_visible_even_if_debug_and_not_3hr(tmp_path, monkeypatch):
    def write_run(run_id, mask_strategy):
        run_dir = tmp_path / run_id
        run_dir.mkdir()
        (run_dir / "meta.json").write_text(
            dashboard.json.dumps({
                "run_id": run_id,
                "arm": "esmc",
                "model": "ESMC",
                "n_params": 152_078_144,
                "status": "stopped",
                "data": "/home/cyrus/data/protein/packed/uniref90_clustered",
                "config": {
                    "optimizer": "muon",
                    "size": "esmc-150m",
                    "batch_size": 32,
                    "max_len": 512,
                    "loader": "clustered",
                    "precision": "fp16",
                    "mask_strategy": mask_strategy,
                    "time_limit_s": 900.0,
                },
            })
        )
        (run_dir / "metrics.jsonl").write_text(
            dashboard.json.dumps({"step": 1200, "loss": 3.0}) + "\n"
        )

    write_run("debug-150m-muon-uniref90-bert-lr0p001-20260618", "bert")
    write_run("debug-150m-muon-uniref90-m30-fp16-lr0p001-20260618", "mask")
    monkeypatch.setattr(dashboard, "RUNS_DIR", str(tmp_path))

    runs = dashboard.load_runs()
    assert [r["run_id"] for r in runs] == ["debug-150m-muon-uniref90-bert-lr0p001-20260618"]
    assert runs[0]["group"] == "bert-controls"


def test_isolation_runs_get_dedicated_dashboard_group(tmp_path, monkeypatch):
    run_dir = tmp_path / "isolate-adamw-bs12-uniref90-m30mask-bf16-30m-test"
    run_dir.mkdir()
    (run_dir / "meta.json").write_text(
        dashboard.json.dumps({
            "run_id": run_dir.name,
            "arm": "esmc",
            "model": "ESMC",
            "n_params": 152_078_144,
            "status": "queued",
            "data": "/home/cyrus/data/protein/packed/uniref90_clustered",
            "config": {
                "optimizer": "adamw",
                "size": "esmc-150m",
                "batch_size": 12,
                "max_len": 512,
                "loader": "clustered",
                "precision": "bf16",
                "mask_strategy": "mask",
                "mask_rate": 0.30,
                "isolation_axis": "mask_strategy_and_rate",
            },
        })
    )
    (run_dir / "metrics.jsonl").write_text("")
    monkeypatch.setattr(dashboard, "RUNS_DIR", str(tmp_path))

    runs = dashboard.load_runs()
    assert [r["run_id"] for r in runs] == [run_dir.name]
    assert runs[0]["group"] == "mask-isolations"


def test_distill_runs_get_dedicated_dashboard_group(tmp_path, monkeypatch):
    run_dir = tmp_path / "distill-esmc-lib-bf16-150m-3h"
    run_dir.mkdir()
    (run_dir / "meta.json").write_text(
        dashboard.json.dumps({
            "run_id": run_dir.name,
            "arm": "esmc",
            "model": "ESMC",
            "n_params": 152_078_144,
            "status": "done",
            "data": "/tmp/manifest.jsonl",
            "config": {
                "optimizer": "muon",
                "size": "esmc-150m",
                "batch_size": 12,
                "max_len": 512,
                "loader": "distill-cache",
                "precision": "bf16",
                "objective": "distill_esmc6b",
                "teacher_model": "esmc_6b",
                "teacher_precision": "bf16",
                "time_limit_s": 10_800,
            },
        })
    )
    (run_dir / "metrics.jsonl").write_text(
        dashboard.json.dumps({
            "step": 1200,
            "loss": 1.5,
            "mlm_loss": 2.0,
            "distill_kl": 0.1,
            "distill_loss": 0.4,
            "val_loss": 1.4,
            "val_distill_kl": 0.09,
            "tokens": 1000,
            "wall_s": 10.0,
        }) + "\n"
    )
    monkeypatch.setattr(dashboard, "RUNS_DIR", str(tmp_path))

    runs = dashboard.load_runs()
    assert [r["run_id"] for r in runs] == [run_dir.name]
    assert runs[0]["group"] == "distill-esmc6b train/val"
    assert set(runs[0]["available_metrics"]) == {
        "loss",
        "mlm_loss",
        "distill_kl",
        "distill_loss",
        "val_loss",
        "val_distill_kl",
    }
    assert runs[0]["metric_curves"]["loss"]["step"] == [[1200, 1.5]]
    assert runs[0]["metric_curves"]["mlm_loss"]["step"] == [[1200, 2.0]]
    assert runs[0]["metric_curves"]["distill_kl"]["tokens"] == [[1000, 0.1]]
    assert runs[0]["metric_curves"]["distill_loss"]["wall"] == [[10.0, 0.4]]
    assert runs[0]["metric_curves"]["val_loss"]["step"] == [[1200, 1.4]]
    assert runs[0]["latest_metrics"] == {
        "loss": 1.5,
        "mlm_loss": 2.0,
        "distill_kl": 0.1,
        "distill_loss": 0.4,
        "val_loss": 1.4,
        "val_distill_kl": 0.09,
    }

    monkeypatch.setattr(dashboard, "data_inventory", lambda: [])
    monkeypatch.setattr(dashboard, "envs_info", lambda: [])
    monkeypatch.setattr(dashboard, "roadmap_directions", lambda: [])
    monkeypatch.setattr(dashboard, "gpu_stats", lambda: [])
    data = dashboard.build_data()
    assert data["chart_metrics"]["loss"] == "train total loss"
    assert data["chart_metrics"]["mlm_loss"] == "train MLM CE"
    assert data["chart_metrics"]["val_loss"] == "validation total loss"
    assert data["default_group"] == "distill-esmc6b train/val"


def test_load_run_record_builds_forecasts_for_all_chart_axes(tmp_path):
    run_dir = tmp_path / "axis-forecast"
    run_dir.mkdir()
    (run_dir / "meta.json").write_text(
        dashboard.json.dumps({
            "run_id": "axis-forecast",
            "arm": "esmc",
            "model": "ESMC",
            "n_params": 152_078_144,
            "n_params_body": 135_000_000,
            "status": "done",
            "config": {"optimizer": "muon", "loader": "packed"},
        })
    )
    rows = []
    for i in range(60):
        step = 1000 + i * 100
        rows.append(dashboard.json.dumps({
            "step": step,
            "tokens": step * 16384,
            "wall_s": step / 20,
            "loss": 3.0 - 0.04 * math.log10(step),
        }))
    (run_dir / "metrics.jsonl").write_text("\n".join(rows) + "\n")

    rec = dashboard._load_run_record(str(run_dir), "axis-forecast")
    assert rec is not None
    assert {"step", "tokens", "wall", "flops"} <= set(rec["forecast_axes"])
