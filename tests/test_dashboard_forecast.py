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


def test_forecast_respects_warmup_filter():
    # 200 points but warmup excludes the first ~half; first_step must be past the cutoff.
    steps, losses = _series(200, a=3.0, b=-0.10, noise=0.01, seed=2)
    cutoff = steps[100]
    fc = dashboard.loglinear_forecast(steps, losses, warmup=cutoff, target=250000)
    assert fc is not None and fc["first_step"] > cutoff and fc["warmup"] == cutoff
