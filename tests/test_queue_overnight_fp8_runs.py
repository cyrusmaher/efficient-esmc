"""Command/metadata contract for the four-run ESMC queue."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace


def _load_queue_module():
    path = Path(__file__).resolve().parents[1] / "tools" / "queue_overnight_fp8_runs.py"
    spec = importlib.util.spec_from_file_location("queue_overnight_fp8_runs", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_mask_isolation_module():
    path = Path(__file__).resolve().parents[1] / "tools" / "queue_pytorch_mask_isolations.py"
    spec = importlib.util.spec_from_file_location("queue_pytorch_mask_isolations", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_analyzer_module():
    path = Path(__file__).resolve().parents[1] / "tools" / "analyze_150m_runs.py"
    spec = importlib.util.spec_from_file_location("analyze_150m_runs", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_oldfactor_module():
    path = Path(__file__).resolve().parents[1] / "tools" / "queue_oldsetup_factor_isolations.py"
    spec = importlib.util.spec_from_file_location("queue_oldsetup_factor_isolations", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _base_args(**overrides):
    values = dict(
        stamp="unit",
        pytorch_python="/pt/python",
        jax_python="/jax/python",
        time_limit_s=10_800.0,
        steps=100_000_000,
        lr_total_steps=80_000,
        log_every=50,
        trend_check_s=1800.0,
        trend_check_min_logs=8,
        optimizer="adamw",
        batch_size=12,
        members_per_cluster=8,
        min_members=None,
        seed=0,
        lr=3e-4,
        sixteen_precision="bf16",
        muon_lr=None,
        adamw_lr=3e-4,
        lr_warmup_steps=2000,
        mask_rate=0.15,
        mask_strategy="bert",
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _has(cmd, *items):
    return all(item in cmd for item in items)


def _arg_after(cmd, flag):
    return cmd[cmd.index(flag) + 1]


def test_adamw_bert_baseline_generates_four_apples_to_apples_runs(tmp_path, monkeypatch):
    queue = _load_queue_module()
    monkeypatch.setattr(queue, "RUNS_DIR", tmp_path)
    args = _base_args()
    lr_by_kind = {kind: args.lr for kind in queue.KINDS}

    runs = queue.run_configs(
        args,
        lr_by_kind,
        {"mode": "adamw-fixed", "selected": {}, "summary_path": None},
    )

    run_ids = [run_id for run_id, _cmd, _meta in runs]
    assert run_ids == [
        "esmc-adamw-bs12-uniref90-m15bert-bf16-3h-unit",
        "esmc-adamw-bs12-uniref90-m15bert-fp8te-3h-unit",
        "esmc-jax-adamw-bs12-uniref90-m15bert-bf16-3h-unit",
        "esmc-jax-adamw-bs12-uniref90-m15bert-fp8te-3h-unit",
    ]

    pt_bf16 = runs[0][1]
    pt_fp8 = runs[1][1]
    jax_bf16 = runs[2][1]
    jax_fp8 = runs[3][1]

    assert _has(pt_bf16, "src/train.py", "--optimizer", "adamw", "--precision", "bf16")
    assert _arg_after(pt_bf16, "--batch_size") == "12"
    assert _arg_after(pt_bf16, "--members_per_cluster") == "8"
    assert _arg_after(pt_bf16, "--seed") == "0"
    assert _arg_after(pt_bf16, "--lr") == "0.0003"
    assert _arg_after(pt_bf16, "--warmup") == "2000"
    assert _arg_after(pt_bf16, "--lr_total_steps") == "80000"
    assert _arg_after(pt_bf16, "--base_run_id") == queue.BASE_RUN_ID
    assert _arg_after(pt_bf16, "--base_deltas_json") == "[]"
    assert _arg_after(pt_bf16, "--expected_first_batch_sha256") == queue.BASE_FIRST_BATCH_SHA256
    assert "--muon_lr" not in pt_bf16
    assert _arg_after(pt_fp8, "--precision") == "fp8-te"
    assert _arg_after(pt_fp8, "--expected_first_batch_sha256") == queue.BASE_FIRST_BATCH_SHA256

    assert _has(jax_bf16, "tools/bench_jax_esmc.py", "--optimizer", "adamw", "--dtype", "bf16")
    assert _arg_after(jax_bf16, "--batch_size") == "12"
    assert _arg_after(jax_bf16, "--members_per_cluster") == "8"
    assert _arg_after(jax_bf16, "--min_members") == "8"
    assert _arg_after(jax_bf16, "--seed") == "0"
    assert _arg_after(jax_bf16, "--lr") == "0.0003"
    assert _arg_after(jax_bf16, "--lr_warmup_steps") == "2000"
    assert _arg_after(jax_bf16, "--lr_total_steps") == "80000"
    assert _arg_after(jax_bf16, "--base_run_id") == queue.BASE_RUN_ID
    assert _arg_after(jax_bf16, "--base_deltas_json") == "[]"
    assert _arg_after(jax_bf16, "--expected_first_batch_sha256") == queue.BASE_FIRST_BATCH_SHA256
    assert "--muon_lr" not in jax_bf16
    assert _has(
        jax_fp8,
        "--dtype", "fp8",
        "--fp8_compute_dtype", "bf16",
        "--fp8_matmul", "te",
        "--fp8_te_scaling", "current",
    )
    assert _arg_after(jax_fp8, "--expected_first_batch_sha256") == queue.BASE_FIRST_BATCH_SHA256
    jax_fp8_cfg = runs[3][2]["config"]
    assert jax_fp8_cfg["compute_dtype"] == "bfloat16"
    assert jax_fp8_cfg["fp8_compute_dtype"] == "bf16"
    assert jax_fp8_cfg["fp8_scope"] == "transformer_body_linears_only"
    assert jax_fp8_cfg["fp8_skip_roots"] == ["sequence_head"]

    for _run_id, _cmd, meta in runs:
        cfg = meta["config"]
        assert meta["status"] == "queued"
        assert meta["data"] == queue.UNIREF90_CLUSTERED
        assert cfg["optimizer"] == "adamw"
        assert cfg["lr"] == 3e-4
        assert cfg["adamw_lr"] == 3e-4
        assert cfg["batch_size"] == 12
        assert cfg["effective_batch"] == 12
        assert cfg["members_per_cluster"] == 8
        assert cfg["seed"] == 0
        assert cfg["mask_rate"] == 0.15
        assert cfg["mask_strategy"] == "bert"
        assert cfg["warmup"] == 2000
        assert cfg["lr_total_steps"] == 80_000
        assert cfg["base_run_id"] == queue.BASE_RUN_ID
        assert cfg["base_deltas"] == []
        assert cfg["expected_first_batch_sha256"] == queue.BASE_FIRST_BATCH_SHA256


def test_queue_records_base_deltas_and_does_not_expect_hash_for_nonbase_args(tmp_path, monkeypatch):
    queue = _load_queue_module()
    monkeypatch.setattr(queue, "RUNS_DIR", tmp_path)
    args = _base_args(mask_rate=0.30, mask_strategy="mask")
    lr_by_kind = {kind: args.lr for kind in queue.KINDS}

    runs = queue.run_configs(
        args,
        lr_by_kind,
        {"mode": "adamw-fixed", "selected": {}, "summary_path": None},
    )

    for _run_id, cmd, meta in runs:
        cfg = meta["config"]
        assert cfg["base_run_id"] == queue.BASE_RUN_ID
        assert cfg["expected_first_batch_sha256"] is None
        assert "--expected_first_batch_sha256" not in cmd
        assert "mask_rate=0.3!=0.15" in cfg["base_deltas"]
        assert "mask_strategy=mask!=bert" in cfg["base_deltas"]
        assert "mask_rate=0.3!=0.15" in _arg_after(cmd, "--base_deltas_json")
        assert "mask_strategy=mask!=bert" in _arg_after(cmd, "--base_deltas_json")


def test_explicit_min_members_equal_to_members_per_cluster_still_matches_baseline(tmp_path, monkeypatch):
    queue = _load_queue_module()
    monkeypatch.setattr(queue, "RUNS_DIR", tmp_path)
    args = _base_args(min_members=8)
    lr_by_kind = {kind: args.lr for kind in queue.KINDS}

    runs = queue.run_configs(
        args,
        lr_by_kind,
        {"mode": "adamw-fixed", "selected": {}, "summary_path": None},
    )

    for _run_id, cmd, meta in runs:
        cfg = meta["config"]
        assert cfg["base_deltas"] == []
        assert cfg["expected_first_batch_sha256"] == queue.BASE_FIRST_BATCH_SHA256
        assert _arg_after(cmd, "--expected_first_batch_sha256") == queue.BASE_FIRST_BATCH_SHA256


def test_mask_isolation_queue_changes_only_mask_objective(tmp_path, monkeypatch):
    isolate = _load_mask_isolation_module()
    monkeypatch.setattr(isolate, "RUNS_DIR", tmp_path)
    args = SimpleNamespace(
        stamp="unit",
        pytorch_python="/pt/python",
        time_limit_s=1800.0,
        steps=100_000_000,
        warmup=2000,
        lr_total_steps=80_000,
        log_every=50,
    )

    runs = isolate.build_runs(args)
    assert [run_id for run_id, _cmd, _meta in runs] == [
        "isolate-adamw-bs12-uniref90-m15mask-bf16-30m-unit",
        "isolate-adamw-bs12-uniref90-m30mask-bf16-30m-unit",
    ]
    assert [_arg_after(cmd, "--mask_rate") for _run_id, cmd, _meta in runs] == ["0.15", "0.3"]

    expected_deltas = [
        ["mask_strategy=mask!=bert"],
        ["mask_rate=0.3!=0.15", "mask_strategy=mask!=bert"],
    ]
    stable = None
    for idx, (_run_id, cmd, meta) in enumerate(runs):
        cfg = meta["config"]
        current = {
            "optimizer": cfg["optimizer"],
            "lr": cfg["lr"],
            "precision": cfg["precision"],
            "batch_size": cfg["batch_size"],
            "warmup": cfg["warmup"],
            "lr_total_steps": cfg["lr_total_steps"],
            "loader": cfg["loader"],
            "members_per_cluster": cfg["members_per_cluster"],
            "seed": cfg["seed"],
            "base_run_id": cfg["base_run_id"],
        }
        stable = current if stable is None else stable
        assert current == stable
        assert cfg["mask_strategy"] == "mask"
        assert cfg["base_config"] == "adamw-150m-bert-uniref90-clustered"
        assert cfg["base_deltas"] == expected_deltas[idx]
        assert cfg["isolation_axis"] == "mask_strategy_and_rate"
        assert _arg_after(cmd, "--optimizer") == "adamw"
        assert _arg_after(cmd, "--precision") == "bf16"
        assert _arg_after(cmd, "--batch_size") == "12"
        assert _arg_after(cmd, "--warmup") == "2000"
        assert _arg_after(cmd, "--base_run_id") == isolate.BASE_RUN_ID
        assert _arg_after(cmd, "--base_config") == "adamw-150m-bert-uniref90-clustered"
        assert isolate.json.loads(_arg_after(cmd, "--base_deltas_json")) == expected_deltas[idx]
        assert _arg_after(cmd, "--isolation_axis") == "mask_strategy_and_rate"
        assert _arg_after(cmd, "--queued_by") == "tools/queue_pytorch_mask_isolations.py"


def test_oldsetup_factor_queue_changes_one_factor_from_working_m30_base(tmp_path, monkeypatch):
    oldfactor = _load_oldfactor_module()
    monkeypatch.setattr(oldfactor, "RUNS_DIR", tmp_path)
    args = SimpleNamespace(
        stamp="unit",
        pytorch_python="/pt/python",
        time_limit_s=1800.0,
        steps=100_000_000,
        log_every=50,
    )

    runs = oldfactor.build_runs(args)
    assert [run_id for run_id, _cmd, _meta in runs] == [
        "isolate-oldfactor-precision-fp16-m30mask-30m-unit",
        "isolate-oldfactor-batch32-bf16-m30mask-30m-unit",
        "isolate-oldfactor-schedule100-bf16-m30mask-30m-unit",
    ]

    expected = [
        {
            "precision": "fp16",
            "batch_size": 12,
            "warmup": 2000,
            "lr_total_steps": 80_000,
            "deltas": ["precision=fp16!=bf16"],
            "expected_sha": oldfactor.BASE_FIRST_BATCH_SHA256,
            "axis": "precision",
        },
        {
            "precision": "bf16",
            "batch_size": 32,
            "warmup": 2000,
            "lr_total_steps": 80_000,
            "deltas": ["batch_size=32!=12"],
            "expected_sha": None,
            "axis": "batch_size",
        },
        {
            "precision": "bf16",
            "batch_size": 12,
            "warmup": 100,
            "lr_total_steps": 100_000,
            "deltas": ["warmup=100!=2000", "lr_total_steps=100000!=80000"],
            "expected_sha": oldfactor.BASE_FIRST_BATCH_SHA256,
            "axis": "lr_schedule",
        },
    ]

    for idx, (_run_id, cmd, meta) in enumerate(runs):
        exp = expected[idx]
        cfg = meta["config"]
        assert cfg["base_run_id"] == oldfactor.BASE_RUN_ID
        assert cfg["nearest_working_run_id"] == oldfactor.BASE_RUN_ID
        assert cfg["old_failed_run_id"] == oldfactor.OLD_FAILED_RUN_ID
        assert cfg["mask_rate"] == 0.3
        assert cfg["mask_strategy"] == "mask"
        assert cfg["optimizer"] == "adamw"
        assert cfg["precision"] == exp["precision"]
        assert cfg["batch_size"] == exp["batch_size"]
        assert cfg["warmup"] == exp["warmup"]
        assert cfg["lr_total_steps"] == exp["lr_total_steps"]
        assert cfg["base_deltas"] == exp["deltas"]
        assert cfg["expected_first_batch_sha256"] == exp["expected_sha"]
        assert cfg["isolation_axis"] == exp["axis"]
        assert _arg_after(cmd, "--base_run_id") == oldfactor.BASE_RUN_ID
        assert _arg_after(cmd, "--base_config") == oldfactor.BASE_CONFIG
        assert oldfactor.json.loads(_arg_after(cmd, "--base_deltas_json")) == exp["deltas"]
        assert _arg_after(cmd, "--precision") == exp["precision"]
        assert _arg_after(cmd, "--batch_size") == str(exp["batch_size"])
        assert _arg_after(cmd, "--warmup") == str(exp["warmup"])
        assert _arg_after(cmd, "--lr_total_steps") == str(exp["lr_total_steps"])
        if exp["expected_sha"] is None:
            assert "--expected_first_batch_sha256" not in cmd
        else:
            assert _arg_after(cmd, "--expected_first_batch_sha256") == exp["expected_sha"]


def test_150m_analyzer_reports_post_warmup_trend(tmp_path, monkeypatch):
    analyzer = _load_analyzer_module()
    monkeypatch.setattr(analyzer, "REPO", tmp_path)
    run_dir = tmp_path / "runs" / "toy"
    run_dir.mkdir(parents=True)
    (run_dir / "meta.json").write_text(
        analyzer.json.dumps({
            "run_id": "toy",
            "status": "done",
            "config": {
                "framework": "pytorch",
                "precision": "bf16",
                "optimizer": "adamw",
                "mask_rate": 0.15,
                "mask_strategy": "bert",
                "batch_size": 12,
                "warmup": 100,
                "lr_total_steps": 80_000,
                "lr": 3e-4,
                "first_batch_sha256": "abc",
            },
        })
    )
    rows = [
        {"step": 0, "loss": 4.0, "tokens": 10, "wall_s": 1.0},
        {"step": 150, "loss": 3.0, "tokens": 20, "wall_s": 2.0},
        {"step": 200, "loss": 2.8, "tokens": 30, "wall_s": 3.0},
        {"step": 250, "loss": 2.6, "tokens": 40, "wall_s": 4.0},
        {"step": 300, "loss": 2.4, "tokens": 50, "wall_s": 5.0},
    ]
    (run_dir / "metrics.jsonl").write_text(
        "\n".join(analyzer.json.dumps(row) for row in rows) + "\n"
    )

    summary = analyzer.summarize_run("runs/toy")
    assert summary["run_id"] == "toy"
    assert summary["latest_step"] == 300
    assert summary["best_loss"] == 2.4
    assert summary["post_n"] == 4
    assert summary["delta_tail_head"] < 0
    assert summary["slope_log10_step"] < 0
    assert summary["ok"] is True
    assert summary["base_deltas"] == ["warmup=100!=2000"]


def test_150m_analyzer_does_not_call_tiny_negative_trend_converged(tmp_path, monkeypatch):
    analyzer = _load_analyzer_module()
    monkeypatch.setattr(analyzer, "REPO", tmp_path)
    run_dir = tmp_path / "runs" / "flat"
    run_dir.mkdir(parents=True)
    (run_dir / "meta.json").write_text(
        analyzer.json.dumps({
            "run_id": "flat",
            "status": "done",
            "config": {
                "framework": "pytorch",
                "precision": "fp16",
                "optimizer": "adamw",
                "mask_rate": 0.3,
                "mask_strategy": "mask",
                "batch_size": 32,
                "warmup": 100,
                "lr_total_steps": 100_000,
            },
        })
    )
    rows = [
        {"step": 0, "loss": 4.4, "tokens": 10, "wall_s": 1.0},
        {"step": 150, "loss": 2.890, "tokens": 20, "wall_s": 2.0},
        {"step": 200, "loss": 2.888, "tokens": 30, "wall_s": 3.0},
        {"step": 250, "loss": 2.887, "tokens": 40, "wall_s": 4.0},
        {"step": 300, "loss": 2.886, "tokens": 50, "wall_s": 5.0},
    ]
    (run_dir / "metrics.jsonl").write_text(
        "\n".join(analyzer.json.dumps(row) for row in rows) + "\n"
    )

    summary = analyzer.summarize_run("runs/flat")
    assert summary["trend_sign_ok"] is True
    assert summary["delta_tail_head"] < 0
    assert summary["ok"] is False


def test_150m_analyzer_default_paths_discovers_oldfactor_runs(tmp_path, monkeypatch):
    analyzer = _load_analyzer_module()
    monkeypatch.setattr(analyzer, "REPO", tmp_path)
    run_dir = tmp_path / "runs" / "isolate-oldfactor-precision-fp16-m30mask-30m-unit"
    run_dir.mkdir(parents=True)

    paths = analyzer.default_paths()
    assert "runs/isolate-oldfactor-precision-fp16-m30mask-30m-unit" in paths


def test_150m_analyzer_diagnoses_30pct_pure_mask_when_only_m30_fails():
    analyzer = _load_analyzer_module()
    rows = [
        {
            "run_id": "base",
            "framework": "pytorch",
            "precision": "bf16",
            "optimizer": "adamw",
            "mask_rate": 0.15,
            "mask_strategy": "bert",
            "batch_size": 12,
            "status": "done",
            "latest_step": 2000,
            "ok": True,
        },
        {
            "run_id": "isolate-adamw-bs12-uniref90-m15mask-bf16-30m-test",
            "framework": "pytorch",
            "precision": "bf16",
            "optimizer": "adamw",
            "mask_rate": 0.15,
            "mask_strategy": "mask",
            "batch_size": 12,
            "status": "done",
            "latest_step": 2000,
            "ok": True,
        },
        {
            "run_id": "isolate-adamw-bs12-uniref90-m30mask-bf16-30m-test",
            "framework": "pytorch",
            "precision": "bf16",
            "optimizer": "adamw",
            "mask_rate": 0.3,
            "mask_strategy": "mask",
            "batch_size": 12,
            "status": "done",
            "latest_step": 2000,
            "ok": False,
        },
    ]

    lines = analyzer.diagnosis(rows)
    assert any("30% pure-mask" in line for line in lines)


def test_150m_analyzer_waits_for_running_m30_isolation():
    analyzer = _load_analyzer_module()
    rows = [
        {
            "run_id": "base",
            "framework": "pytorch",
            "precision": "bf16",
            "optimizer": "adamw",
            "mask_rate": 0.15,
            "mask_strategy": "bert",
            "batch_size": 12,
            "status": "done",
            "latest_step": 2000,
            "ok": True,
        },
        {
            "run_id": "isolate-adamw-bs12-uniref90-m15mask-bf16-30m-test",
            "framework": "pytorch",
            "precision": "bf16",
            "optimizer": "adamw",
            "mask_rate": 0.15,
            "mask_strategy": "mask",
            "batch_size": 12,
            "status": "done",
            "latest_step": 2000,
            "ok": True,
        },
        {
            "run_id": "isolate-adamw-bs12-uniref90-m30mask-bf16-30m-test",
            "framework": "pytorch",
            "precision": "bf16",
            "optimizer": "adamw",
            "mask_rate": 0.3,
            "mask_strategy": "mask",
            "batch_size": 12,
            "status": "running",
            "latest_step": 1850,
            "ok": None,
        },
    ]

    lines = analyzer.diagnosis(rows)
    assert any("pending: same-base pure-mask isolation runs are still running" in line for line in lines)
    assert not any("likely_cause" in line for line in lines)


def test_150m_analyzer_waits_for_running_old_setup_repro():
    analyzer = _load_analyzer_module()
    rows = [
        {
            "run_id": "base",
            "framework": "pytorch",
            "precision": "bf16",
            "optimizer": "adamw",
            "mask_rate": 0.15,
            "mask_strategy": "bert",
            "batch_size": 12,
            "status": "done",
            "latest_step": 2000,
            "ok": True,
        },
        {
            "run_id": "isolate-adamw-bs12-uniref90-m15mask-bf16-30m-test",
            "framework": "pytorch",
            "precision": "bf16",
            "optimizer": "adamw",
            "mask_rate": 0.15,
            "mask_strategy": "mask",
            "batch_size": 12,
            "status": "done",
            "latest_step": 2000,
            "ok": True,
        },
        {
            "run_id": "isolate-adamw-bs12-uniref90-m30mask-bf16-30m-test",
            "framework": "pytorch",
            "precision": "bf16",
            "optimizer": "adamw",
            "mask_rate": 0.3,
            "mask_strategy": "mask",
            "batch_size": 12,
            "status": "done",
            "latest_step": 2000,
            "ok": True,
        },
        {
            "run_id": "isolate-oldsetup-adamw-bs32-uniref90-m30mask-fp16-30m-test",
            "framework": "pytorch",
            "precision": "fp16",
            "optimizer": "adamw",
            "mask_rate": 0.3,
            "mask_strategy": "mask",
            "batch_size": 32,
            "status": "running",
            "latest_step": 3000,
            "ok": False,
        },
    ]

    lines = analyzer.diagnosis(rows)
    assert any("pending: exact old fp16/batch32/warmup100 reproduction" in line for line in lines)
    assert not any("likely_cause" in line for line in lines)


def test_150m_analyzer_diagnoses_old_setup_when_repro_is_terminal_flat():
    analyzer = _load_analyzer_module()
    rows = [
        {
            "run_id": "base",
            "framework": "pytorch",
            "precision": "bf16",
            "optimizer": "adamw",
            "mask_rate": 0.15,
            "mask_strategy": "bert",
            "batch_size": 12,
            "status": "done",
            "latest_step": 2000,
            "ok": True,
        },
        {
            "run_id": "isolate-adamw-bs12-uniref90-m15mask-bf16-30m-test",
            "framework": "pytorch",
            "precision": "bf16",
            "optimizer": "adamw",
            "mask_rate": 0.15,
            "mask_strategy": "mask",
            "batch_size": 12,
            "status": "done",
            "latest_step": 2000,
            "ok": True,
        },
        {
            "run_id": "isolate-adamw-bs12-uniref90-m30mask-bf16-30m-test",
            "framework": "pytorch",
            "precision": "bf16",
            "optimizer": "adamw",
            "mask_rate": 0.3,
            "mask_strategy": "mask",
            "batch_size": 12,
            "status": "done",
            "latest_step": 2000,
            "ok": True,
        },
        {
            "run_id": "isolate-oldsetup-adamw-bs32-uniref90-m30mask-fp16-30m-test",
            "framework": "pytorch",
            "precision": "fp16",
            "optimizer": "adamw",
            "mask_rate": 0.3,
            "mask_strategy": "mask",
            "batch_size": 32,
            "status": "done",
            "latest_step": 3000,
            "ok": False,
        },
    ]

    lines = analyzer.diagnosis(rows)
    assert any("exact old setup reproduces the plateau" in line for line in lines)


def test_150m_analyzer_reports_pending_oldfactor_isolations():
    analyzer = _load_analyzer_module()
    rows = [
        {
            "run_id": "base",
            "framework": "pytorch",
            "precision": "bf16",
            "optimizer": "adamw",
            "mask_rate": 0.15,
            "mask_strategy": "bert",
            "batch_size": 12,
            "status": "done",
            "latest_step": 2000,
            "ok": True,
        },
        {
            "run_id": "isolate-adamw-bs12-uniref90-m15mask-bf16-30m-test",
            "framework": "pytorch",
            "precision": "bf16",
            "optimizer": "adamw",
            "mask_rate": 0.15,
            "mask_strategy": "mask",
            "batch_size": 12,
            "status": "done",
            "latest_step": 2000,
            "ok": True,
        },
        {
            "run_id": "isolate-adamw-bs12-uniref90-m30mask-bf16-30m-test",
            "framework": "pytorch",
            "precision": "bf16",
            "optimizer": "adamw",
            "mask_rate": 0.3,
            "mask_strategy": "mask",
            "batch_size": 12,
            "status": "done",
            "latest_step": 2000,
            "ok": True,
        },
        {
            "run_id": "isolate-oldsetup-adamw-bs32-uniref90-m30mask-fp16-30m-test",
            "framework": "pytorch",
            "precision": "fp16",
            "optimizer": "adamw",
            "mask_rate": 0.3,
            "mask_strategy": "mask",
            "batch_size": 32,
            "status": "done",
            "latest_step": 3000,
            "ok": False,
        },
        {
            "run_id": "isolate-oldfactor-precision-fp16-m30mask-30m-test",
            "framework": "pytorch",
            "precision": "fp16",
            "optimizer": "adamw",
            "mask_rate": 0.3,
            "mask_strategy": "mask",
            "batch_size": 12,
            "status": "running",
            "latest_step": 1000,
            "ok": True,
            "isolation_axis": "precision",
        },
    ]

    lines = analyzer.diagnosis(rows)
    assert any("pending: old-setup single-factor isolation runs" in line for line in lines)


def test_150m_analyzer_names_failed_oldfactor_subcause():
    analyzer = _load_analyzer_module()
    rows = [
        {
            "run_id": "base",
            "framework": "pytorch",
            "precision": "bf16",
            "optimizer": "adamw",
            "mask_rate": 0.15,
            "mask_strategy": "bert",
            "batch_size": 12,
            "status": "done",
            "latest_step": 2000,
            "ok": True,
        },
        {
            "run_id": "isolate-adamw-bs12-uniref90-m15mask-bf16-30m-test",
            "framework": "pytorch",
            "precision": "bf16",
            "optimizer": "adamw",
            "mask_rate": 0.15,
            "mask_strategy": "mask",
            "batch_size": 12,
            "status": "done",
            "latest_step": 2000,
            "ok": True,
        },
        {
            "run_id": "isolate-adamw-bs12-uniref90-m30mask-bf16-30m-test",
            "framework": "pytorch",
            "precision": "bf16",
            "optimizer": "adamw",
            "mask_rate": 0.3,
            "mask_strategy": "mask",
            "batch_size": 12,
            "status": "done",
            "latest_step": 2000,
            "ok": True,
        },
        {
            "run_id": "isolate-oldsetup-adamw-bs32-uniref90-m30mask-fp16-30m-test",
            "framework": "pytorch",
            "precision": "fp16",
            "optimizer": "adamw",
            "mask_rate": 0.3,
            "mask_strategy": "mask",
            "batch_size": 32,
            "status": "done",
            "latest_step": 3000,
            "ok": False,
        },
        {
            "run_id": "isolate-oldfactor-precision-fp16-m30mask-30m-test",
            "framework": "pytorch",
            "precision": "fp16",
            "optimizer": "adamw",
            "mask_rate": 0.3,
            "mask_strategy": "mask",
            "batch_size": 12,
            "status": "done",
            "latest_step": 3000,
            "ok": False,
            "isolation_axis": "precision",
        },
        {
            "run_id": "isolate-oldfactor-batch32-bf16-m30mask-30m-test",
            "framework": "pytorch",
            "precision": "bf16",
            "optimizer": "adamw",
            "mask_rate": 0.3,
            "mask_strategy": "mask",
            "batch_size": 32,
            "status": "done",
            "latest_step": 3000,
            "ok": True,
            "isolation_axis": "batch_size",
        },
        {
            "run_id": "isolate-oldfactor-schedule100-bf16-m30mask-30m-test",
            "framework": "pytorch",
            "precision": "bf16",
            "optimizer": "adamw",
            "mask_rate": 0.3,
            "mask_strategy": "mask",
            "batch_size": 12,
            "status": "done",
            "latest_step": 3000,
            "ok": True,
            "isolation_axis": "lr_schedule",
        },
    ]

    lines = analyzer.diagnosis(rows)
    assert any("likely_subcause: precision" in line for line in lines)
