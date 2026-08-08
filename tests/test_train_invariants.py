"""Train-loop invariant tests for the protein-LM arch-comparison harness (CPU-only).

These tests exercise the *training-loop* contract in ``src/train.py`` without the GPU:
a 2B job owns the device, so everything here runs on ``device='cpu'`` with tiny configs
and never allocates CUDA. ``src/train.py``'s ``main()`` hard-asserts CUDA and parses argv,
so instead we **import the loop pieces** (``RunLogger``, ``lr_at``, ``RUNS_DIR``) and the
factory/loaders, and drive a faithful ~5-step CPU copy of the loop (``_run_cpu_loop`` below).
The copy mirrors train.py line-for-line on the bits under test — the run-log schema, the
real-token counting, the LR schedule, the loss reduction — so a drift in train.py's contract
fails here.

Invariants asserted (each maps to a real bug this harness must prevent):
  * ``runs/<id>/meta.json`` + ``metrics.jsonl`` are written, with the exact metrics schema
    ``{step, loss, lr, tokens, wall_s}`` the dashboard consumes.
  * The logged token count counts REAL tokens (packed: every non-padding position; streaming:
    ``batch*seqlen`` minus right-padding) — never the ``B*L*L`` 3D-mask footgun, never B*L.
  * Two runs with the SAME seed/loader log IDENTICAL per-step token counts — the equal-budget
    guarantee that lets two arms be compared at a matched token budget (bug (e): the arms
    must receive the same batches).
  * Logged loss is always finite.

Envs (see tests/run_tests.sh):
  * Gemma arms + the pure-data/loop-schema tests run under ``ml`` (transformers 5.11, no esm).
  * The ESMC arm test ``test_esmc_loop_*`` uses ``pytest.importorskip("esm")`` so it only runs
    under ``protein-esm`` and is skipped (not errored) under ``ml``.

Everything is CPU/meta only; nothing here allocates CUDA. RUNS_DIR is redirected to a tmp dir
so the real ``runs/`` is never touched. Uses the conftest fixtures (tiny_fasta,
tiny_packed_corpus, tiny_gemma_config, cpu_device, env).
"""
from __future__ import annotations

import json
import math
import os
import time

import pytest
import torch
import torch.nn.functional as F

# src/ is on sys.path via conftest. Import the actual loop pieces under test.
import train
from data import MLMConfig, make_loader
from data_packed import make_packed_loader
from models import build_model

# Schema the dashboard depends on (train.RunLogger.log writes exactly these keys).
METRICS_SCHEMA = {"step", "loss", "lr", "tokens", "wall_s"}
META_REQUIRED = {"run_id", "arm", "model", "n_params", "config", "data", "status", "start_unix"}


# --------------------------------------------------------------------------- #
# A faithful, CPU-only copy of train.py's inner loop.
#
# We can't call train.main() (it asserts CUDA and parses argv), so we replicate
# the parts under test using the REAL imported helpers: train.RunLogger writes the
# run logs, train.lr_at drives the schedule, and the real-token counting / loss
# reduction match train.py exactly. If train.py's logging schema or token-count
# semantics drift, these tests fail.
# --------------------------------------------------------------------------- #
def _run_cpu_loop(loader, arm, size, device, steps, *, seed, lr=4e-4, warmup=2,
                  log_every=1, attn_impl="eager"):
    """Run `steps` of the MLM loop on CPU, logging via train.RunLogger. Returns the
    RunLogger (for its dir) plus the per-step real-token counts actually seen."""
    torch.manual_seed(seed)
    model, forward_fn, model_meta = build_model(arm, size, device, attn_impl=attn_impl)

    run_id = f"test-{arm}-{seed}-{int(time.time()*1e6)}"
    config_fields = {k: v for k, v in model_meta.items()
                     if k not in ("arm", "size", "n_params", "model")}
    config_fields.update({"size": size, "lr": lr, "warmup": warmup,
                          "steps": steps, "seed": seed})
    meta = {
        "run_id": run_id,
        "arm": arm,
        "model": model_meta.get("model"),
        "n_params": model_meta["n_params"],
        "config": config_fields,
        "data": "tiny-test-corpus",
        "status": "running",
        "start_unix": int(time.time()),
    }
    logger = train.RunLogger(run_id, meta)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    model.train()
    it = iter(loader)
    t0 = time.time()
    tokens_seen = 0
    per_step_real_tokens: list[int] = []
    try:
        for step in range(steps):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader)
                batch = next(it)
            batch = {k: v.to(device) for k, v in batch.items()
                     if isinstance(v, torch.Tensor)}
            labels = batch["labels"]

            # Real-token count exactly as train.py: streaming -> 2D bool attention_mask,
            # packed -> 2D bool key_padding_mask. Never a 3D (B,L,L) mask, never B*L*L.
            count_mask = batch.get("attention_mask")
            if count_mask is None:
                count_mask = batch["key_padding_mask"]
            real_tokens = int(count_mask.sum().item())
            assert 0 < real_tokens <= count_mask.numel()
            per_step_real_tokens.append(real_tokens)
            tokens_seen += real_tokens

            lr_now = train.lr_at(step, lr, warmup, steps)
            for g in opt.param_groups:
                g["lr"] = lr_now

            logits = forward_fn(batch)  # (B, T, vocab); CPU, fp32 (no autocast on cpu)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   labels.reshape(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step % log_every == 0 or step == steps - 1:
                logger.log(step, loss.item(), lr_now, tokens_seen, time.time() - t0)
    except Exception:
        logger.set_status("failed")
        raise
    logger.set_status("done")
    return logger, per_step_real_tokens


def _read_metrics(logger) -> list[dict]:
    with open(os.path.join(logger.dir, "metrics.jsonl")) as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def _read_meta(logger) -> dict:
    with open(os.path.join(logger.dir, "meta.json")) as fh:
        return json.load(fh)


def test_run_logger_updates_config_fields(runs_dir):
    """Late-known stream fields (loader_seed after resume, first-batch hash after first
    DataLoader emission) must land in meta.json without changing the metrics schema."""
    meta = {
        "run_id": "test-meta-update",
        "arm": "test",
        "model": "test",
        "n_params": 1,
        "config": {"seed": 0},
        "data": "tiny-test-corpus",
        "status": "running",
        "start_unix": 1,
    }
    logger = train.RunLogger("test-meta-update", meta)
    logger.update_config(loader="packed", num_workers=6, loader_seed=0,
                         first_batch_sha256="abcdef1234567890")

    written = _read_meta(logger)
    assert written["config"]["loader"] == "packed"
    assert written["config"]["num_workers"] == 6
    assert written["config"]["loader_seed"] == 0
    assert written["config"]["first_batch_sha256"] == "abcdef1234567890"


def test_run_logger_preserves_queued_config_fields(runs_dir):
    run_dir = os.path.join(runs_dir, "test-queued-merge")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "meta.json"), "w") as fh:
        json.dump({
            "run_id": "test-queued-merge",
            "status": "queued",
            "config": {
                "base_run_id": "debug-base",
                "isolation_axis": "mask_strategy_and_rate",
                "stale_field": "preserved",
                "precision": "queued-placeholder",
            },
        }, fh)

    logger = train.RunLogger(
        "test-queued-merge",
        {
            "run_id": "test-queued-merge",
            "arm": "test",
            "model": "test",
            "n_params": 1,
            "config": {"precision": "bf16"},
            "data": "tiny-test-corpus",
            "status": "running",
            "start_unix": 1,
        },
    )

    written = _read_meta(logger)
    assert written["status"] == "running"
    assert written["config"]["base_run_id"] == "debug-base"
    assert written["config"]["isolation_axis"] == "mask_strategy_and_rate"
    assert written["config"]["stale_field"] == "preserved"
    assert written["config"]["precision"] == "bf16"


def test_batch_stream_signature_hashes_batch_contents():
    """Same config but different emitted batch -> different provenance hash; token
    counts remain visible for quick dashboard checks."""
    batch = {
        "input_ids": torch.tensor([[1, 2, 3], [4, 5, 0]], dtype=torch.long),
        "labels": torch.tensor([[-100, 2, -100], [4, -100, -100]], dtype=torch.long),
        "key_padding_mask": torch.tensor([[True, True, True], [True, True, False]]),
    }
    sig = train._batch_stream_signature(batch)
    changed = {k: v.clone() for k, v in batch.items()}
    changed["input_ids"][0, 1] = 9
    sig_changed = train._batch_stream_signature(changed)

    assert len(sig["first_batch_sha256"]) == 16
    assert sig["first_batch_sha256"] != sig_changed["first_batch_sha256"]
    assert sig["first_batch_real_tokens"] == 5
    assert sig["first_batch_masked_tokens"] == 2
    assert sig["first_batch_keys"] == ["input_ids", "key_padding_mask", "labels"]


def test_expected_first_batch_guard_marks_mismatch_failed(runs_dir):
    meta = {
        "run_id": "test-first-batch-guard",
        "arm": "test",
        "model": "test",
        "n_params": 1,
        "config": {},
        "data": "tiny-test-corpus",
        "status": "running",
        "start_unix": 1,
    }
    logger = train.RunLogger("test-first-batch-guard", meta)

    with pytest.raises(SystemExit, match="first batch hash mismatch"):
        train._enforce_expected_first_batch(
            logger,
            "expected00000000",
            {"first_batch_sha256": "observed00000000"},
        )

    written = _read_meta(logger)
    assert written["status"] == "failed"
    assert written["config"]["first_batch_matches_expected"] is False


def test_expected_first_batch_guard_marks_match(runs_dir):
    meta = {
        "run_id": "test-first-batch-match",
        "arm": "test",
        "model": "test",
        "n_params": 1,
        "config": {},
        "data": "tiny-test-corpus",
        "status": "running",
        "start_unix": 1,
    }
    logger = train.RunLogger("test-first-batch-match", meta)

    train._enforce_expected_first_batch(
        logger,
        "expected00000000",
        {"first_batch_sha256": "expected00000000"},
    )

    written = _read_meta(logger)
    assert written["status"] == "running"
    assert written["config"]["first_batch_matches_expected"] is True


def test_precision_policy_records_constant_step_schedule_and_fp8_scope():
    cfg = type("Cfg", (), {"precision": "fp8-te"})()
    fp8_meta = {"modules": 96, "params": 151_388_160}

    policy = train._precision_policy(cfg, torch.bfloat16, fp8_meta)

    assert policy["changes_by_step"] is False
    assert policy["optimizer_step_schedule"] == [
        {"start_step": 0, "precision": "fp8-te", "autocast_dtype": "bfloat16"}
    ]
    assert policy["forward_autocast_dtype"] == "bfloat16"
    assert policy["fp8_enabled"] is True
    assert "eligible nn.Linear" in policy["fp8_scope"]
    assert policy["fp8_modules"] == fp8_meta


# --------------------------------------------------------------------------- #
# Fixtures: redirect RUNS_DIR to tmp so the real runs/ is never touched, and a
# tiny CPU streaming/packed loader over the synthetic conftest corpus.
# --------------------------------------------------------------------------- #
@pytest.fixture
def runs_dir(tmp_path, monkeypatch):
    """Point train.RUNS_DIR at a temp dir so RunLogger writes there, not repo runs/."""
    d = os.path.join(str(tmp_path), "runs")
    os.makedirs(d, exist_ok=True)
    monkeypatch.setattr(train, "RUNS_DIR", d)
    return d


@pytest.fixture
def streaming_loader(tiny_fasta):
    """A CPU streaming MLM loader (num_workers=0 -> deterministic, single-process)."""
    def make(seed=0, batch_size=4, mask_rate=0.15):
        cfg = MLMConfig(fasta_path=tiny_fasta, max_len=128, mask_rate=mask_rate, seed=seed)
        return make_loader(cfg, batch_size=batch_size, num_workers=0)
    return make


@pytest.fixture
def packed_loader(tiny_packed_corpus):
    """A CPU packed MLM loader (num_workers=0, bounded steps) over the tiny corpus."""
    def make(seed=0, batch_size=4, mask_rate=0.15, steps=24):
        return make_packed_loader(tiny_packed_corpus, batch_size=batch_size, max_len=128,
                                  mask_rate=mask_rate, seed=seed, steps=steps, num_workers=0)
    return make


# --------------------------------------------------------------------------- #
# Gemma-arm tests (env `ml`). Use the tiny_gemma_config fixture's skip guard via
# the gemma4_available fixture so they skip cleanly under `protein-esm`.
# --------------------------------------------------------------------------- #
def test_run_logs_written_with_schema(runs_dir, streaming_loader, gemma4_available, cpu_device):
    """meta.json + metrics.jsonl exist; each metrics line has exactly the dashboard schema."""
    if not gemma4_available:
        pytest.skip("Gemma4 not in this env's transformers (Gemma arms run under `ml`)")
    logger, _ = _run_cpu_loop(streaming_loader(seed=0), "gemma-scratch", "matched-small",
                              cpu_device, steps=3, seed=0)

    assert os.path.exists(os.path.join(logger.dir, "meta.json"))
    assert os.path.exists(os.path.join(logger.dir, "metrics.jsonl"))

    meta = _read_meta(logger)
    assert META_REQUIRED <= set(meta), f"meta.json missing keys: {META_REQUIRED - set(meta)}"
    assert meta["status"] == "done"
    assert meta["arm"] == "gemma-scratch"
    assert isinstance(meta["n_params"], int) and meta["n_params"] > 0

    recs = _read_metrics(logger)
    assert len(recs) >= 1, "no metrics rows logged"
    for r in recs:
        assert set(r.keys()) == METRICS_SCHEMA, (
            f"metrics row schema {set(r.keys())} != {METRICS_SCHEMA}")
        assert isinstance(r["step"], int)
        assert isinstance(r["tokens"], int)
        assert r["tokens"] > 0


def test_logged_loss_is_finite(runs_dir, streaming_loader, gemma4_available, cpu_device):
    """Every logged loss is finite (no NaN/inf) — guards a silently diverging loop."""
    if not gemma4_available:
        pytest.skip("Gemma4 not in this env's transformers (Gemma arms run under `ml`)")
    logger, _ = _run_cpu_loop(streaming_loader(seed=0), "gemma-scratch", "matched-small",
                              cpu_device, steps=3, seed=0)
    recs = _read_metrics(logger)
    assert recs, "no metrics rows logged"
    for r in recs:
        assert math.isfinite(r["loss"]), f"non-finite loss at step {r['step']}: {r['loss']}"


def test_token_count_is_real_tokens_streaming(runs_dir, streaming_loader, gemma4_available,
                                              cpu_device):
    """Streaming: logged tokens == cumulative REAL tokens = batch*seqlen minus right-padding.

    Independently recompute the real-token count from the loader and compare to the loop's
    cumulative `tokens` field — and confirm it is strictly below the dense B*L*nbatches, i.e.
    padding really is excluded (and it is never the B*L*L footgun).
    """
    if not gemma4_available:
        pytest.skip("Gemma4 not in this env's transformers (Gemma arms run under `ml`)")
    # The tiny synthetic corpus yields exactly 3 streaming batches per pass; use 3 steps so
    # the count comparison stays within one pass (no iterator-wrap ambiguity).
    steps = 3
    logger, per_step = _run_cpu_loop(streaming_loader(seed=0), "gemma-scratch", "matched-small",
                                     cpu_device, steps=steps, seed=0)

    # Independently re-derive real-token counts from a fresh same-seed loader (one full pass).
    independent = []
    dense_total = 0
    for b in streaming_loader(seed=0):
        attn = b["attention_mask"]
        independent.append(int(attn.sum().item()))
        dense_total += attn.numel()  # B*L (full, incl padding) for this batch
        # A real-token count must never be the 3D-mask sum (B*L*L) footgun.
        assert int(attn.sum().item()) <= attn.numel()
    assert len(independent) == steps, (
        f"expected {steps} streaming batches per pass, got {len(independent)}")
    assert per_step == independent, (
        f"loop real-token counts {per_step} != independent {independent}")

    # The cumulative logged token count == sum of real tokens, and strictly less than the
    # dense B*L total (these tiny synthetic batches contain right-padding).
    recs = _read_metrics(logger)
    assert recs[-1]["tokens"] == sum(per_step), "logged cumulative tokens != real-token sum"
    assert sum(per_step) < dense_total, "no padding excluded — token count counted padding"


def test_token_count_is_real_tokens_packed(runs_dir, packed_loader, gemma4_available,
                                           cpu_device):
    """Packed: logged tokens == sum of key_padding_mask (every non-padding position), not B*L*L."""
    if not gemma4_available:
        pytest.skip("Gemma4 not in this env's transformers (Gemma arms run under `ml`)")
    steps = 4
    logger, per_step = _run_cpu_loop(packed_loader(seed=0, steps=24), "gemma-scratch",
                                     "matched-small", cpu_device, steps=steps, seed=0)
    independent = []
    it = iter(packed_loader(seed=0, steps=24))
    for _ in range(steps):
        b = next(it)
        kpm = b["key_padding_mask"]
        cnt = int(kpm.sum().item())
        independent.append(cnt)
        # Real-token count is the 2D key-padding sum, bounded by B*L — never the B*L*L footgun.
        assert 0 < cnt <= kpm.numel()
        assert cnt != kpm.numel() ** 2  # explicitly not the (B*L)^2 disaster
    assert per_step == independent, (
        f"loop real-token counts {per_step} != independent {independent}")
    recs = _read_metrics(logger)
    assert recs[-1]["tokens"] == sum(per_step)


def test_equal_budget_same_seed_identical_token_counts_streaming(
        runs_dir, streaming_loader, gemma4_available, cpu_device):
    """Two runs, same seed/loader -> IDENTICAL per-step token counts (equal-budget guarantee)."""
    if not gemma4_available:
        pytest.skip("Gemma4 not in this env's transformers (Gemma arms run under `ml`)")
    _, t1 = _run_cpu_loop(streaming_loader(seed=7), "gemma-scratch", "matched-small",
                          cpu_device, steps=3, seed=7)
    _, t2 = _run_cpu_loop(streaming_loader(seed=7), "gemma-scratch", "matched-small",
                          cpu_device, steps=3, seed=7)
    assert t1 == t2, f"per-step token counts differ across same-seed runs: {t1} vs {t2}"


def test_equal_budget_same_seed_identical_token_counts_packed(
        runs_dir, packed_loader, gemma4_available, cpu_device):
    """Packed loader: same seed -> identical per-step token counts (the 2B-run loader)."""
    if not gemma4_available:
        pytest.skip("Gemma4 not in this env's transformers (Gemma arms run under `ml`)")
    _, t1 = _run_cpu_loop(packed_loader(seed=3, steps=24), "gemma-scratch", "matched-small",
                          cpu_device, steps=4, seed=3)
    _, t2 = _run_cpu_loop(packed_loader(seed=3, steps=24), "gemma-scratch", "matched-small",
                          cpu_device, steps=4, seed=3)
    assert t1 == t2, f"per-step token counts differ across same-seed packed runs: {t1} vs {t2}"


# --------------------------------------------------------------------------- #
# ESMC-arm test (env `protein-esm`). `pytest.importorskip("esm")` makes this a
# clean SKIP under `ml`. Tiny ESMC config on CPU, packed loader (seq_id path).
# --------------------------------------------------------------------------- #
def test_esmc_loop_logs_and_token_count(runs_dir, packed_loader, cpu_device):
    """ESMC arm (protein-esm env): run ~3 CPU steps; schema written, tokens real, loss finite.

    Skipped (not errored) under `ml` via importorskip. Uses the packed loader so ESMC's
    native `sequence_id` (seq_id) routing is exercised. ESMC 'matched-small' (d512/L16) is
    a few-tens-of-M params -> a couple of CPU steps are slow-ish but acceptable; keep steps
    minimal.
    """
    pytest.importorskip("esm")
    steps = 3
    logger, per_step = _run_cpu_loop(packed_loader(seed=1, steps=18), "esmc", "matched-small",
                                     cpu_device, steps=steps, seed=1)
    # schema
    meta = _read_meta(logger)
    assert META_REQUIRED <= set(meta)
    assert meta["arm"] == "esmc" and meta["status"] == "done"
    recs = _read_metrics(logger)
    assert recs, "no metrics rows logged"
    for r in recs:
        assert set(r.keys()) == METRICS_SCHEMA
        assert math.isfinite(r["loss"])
    # real-token count matches an independent recompute from a same-seed loader
    independent = []
    it = iter(packed_loader(seed=1, steps=18))
    for _ in range(steps):
        b = next(it)
        independent.append(int(b["key_padding_mask"].sum().item()))
    assert per_step == independent
    assert recs[-1]["tokens"] == sum(per_step)


def test_esmc_equal_budget_same_seed(runs_dir, packed_loader, cpu_device):
    """ESMC arm: same seed -> identical per-step token counts (cross-arm equal-budget)."""
    pytest.importorskip("esm")
    _, t1 = _run_cpu_loop(packed_loader(seed=5, steps=18), "esmc", "matched-small",
                          cpu_device, steps=3, seed=5)
    _, t2 = _run_cpu_loop(packed_loader(seed=5, steps=18), "esmc", "matched-small",
                          cpu_device, steps=3, seed=5)
    assert t1 == t2, f"ESMC per-step token counts differ across same-seed runs: {t1} vs {t2}"


# --------------------------------------------------------------------------- #
# Cross-arm equal-budget: the SAME packed batches feed both arms (bug (e): the
# two arms could receive different batches). Pure-data check on the batch stream
# (no model build), so it runs in BOTH envs.
# --------------------------------------------------------------------------- #
def test_packed_batches_identical_across_arms(packed_loader):
    """The packed loader is the single source of batches both arms consume; with a fixed
    seed the per-step real-token counts (and input_ids) are identical regardless of which
    arm will consume them — guards bug (e) (arms getting different batches)."""
    a = list(iter(packed_loader(seed=11, steps=20)))
    b = list(iter(packed_loader(seed=11, steps=20)))
    assert len(a) == len(b) and len(a) > 0
    for ba, bb in zip(a, b):
        assert torch.equal(ba["input_ids"], bb["input_ids"])
        assert int(ba["key_padding_mask"].sum()) == int(bb["key_padding_mask"].sum())
