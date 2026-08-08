#!/usr/bin/env python
"""Live dashboard for the protein-LM research project. Serves at :8090.

Reads live each request:
  - runs/<run_id>/meta.json + metrics.jsonl  (training runs, per shared contract)
  - ~/data/protein/                          (data inventory, du -sh)
  - nvidia-smi                               (GPU stats)
Static / cached:
  - ROADMAP.md "## Directions (priority order)"  (roadmap checklist)
  - conda env package versions (cached on first request)

Start:  /home/cyrus/miniconda3/envs/ml/bin/python /home/cyrus/projects/protein-lm/dashboard.py
"""
import hashlib
import json
import math
import os
import re
import subprocess
import time

from flask import Flask, jsonify, render_template_string

REPO = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(REPO, "runs")
SMOKE_RUNS_DIR = os.path.join(REPO, "runs_smoke")
LRFINDER_RUNS_DIR = os.path.join(REPO, "runs_lrfinder")
ROADMAP = os.path.join(REPO, "ROADMAP.md")
DATA_DIR = os.path.expanduser("~/data/protein")
PORT = 8090

ARMS = ["esmc", "gemma-scratch", "gemma-pretrained"]
# Stable color per arm for chart grouping.
ARM_COLORS = {
    "esmc": "#4ea1ff",
    "gemma-scratch": "#ff8c42",
    "gemma-pretrained": "#4dd17a",
}
DEFAULT_COLOR = "#bbbbbb"

# Distinct per-RUN colors. Same arm can have many runs (the AdamW base set is all
# gemma-letterinit), so color-by-arm collapses them to one hue. Index a palette by a STABLE
# hash of run_id (not by position) so a run keeps its color as others come and go.
RUN_PALETTE = [
    "#4ea1ff", "#ff8c42", "#4dd17a", "#e15fd0", "#f2c14e", "#7c83ff",
    "#3fc1c9", "#ff6b6b", "#9b7ede", "#5bd06f", "#ffa0c9", "#c0d860",
    "#58c7f3", "#ff9f1c", "#8ad4a0", "#d98cff",
]

CHART_METRICS = {
    "loss": "train total loss",
    "mlm_loss": "train MLM CE",
    "distill_kl": "train distill KL",
    "distill_loss": "train distill loss",
    "val_loss": "validation total loss",
    "val_mlm_loss": "validation MLM CE",
    "val_distill_kl": "validation distill KL",
    "val_distill_loss": "validation distill loss",
}


def _run_color(run_id):
    h = int(hashlib.md5(run_id.encode()).hexdigest(), 16)
    return RUN_PALETTE[h % len(RUN_PALETTE)]


def _run_group(meta):
    """Dashboard cohort.

    Keep the active overlay apples-to-apples. Older dashboard logic put every structured run
    into "current", which mixed Gemma sweeps, synthetic JAX probes, ESMC UniRef90 runs, and
    random-batch FP8 smokes on one chart. That made invalid/incomparable runs dominate the
    y-scale and obscured the actual benchmark comparison.
    """
    cfg = meta.get("config") or {}
    if cfg.get("objective") == "distill_esmc6b":
        return "distill-esmc6b train/val"
    if cfg.get("isolation_axis"):
        return "mask-isolations"
    if _is_bert_control(meta):
        return "bert-controls"
    if _is_esmc_random_bench(meta):
        return "esmc-random"
    if _is_esmc_uniref90_bench(meta):
        return "esmc-uniref90"
    if cfg.get("optimizer") or cfg.get("effective_batch") or cfg.get("loader"):
        return "other-current"
    return "legacy"


def _data_name(meta):
    return str(meta.get("data") or "").lower()


def _is_esmc_150m_muon_bs32(meta):
    cfg = meta.get("config") or {}
    n_params = meta.get("n_params") or 0
    return (
        meta.get("arm") == "esmc"
        and cfg.get("optimizer") == "muon"
        and (cfg.get("size") == "esmc-150m" or 140_000_000 <= n_params <= 170_000_000)
        and (cfg.get("batch_size") == 32 or cfg.get("effective_batch") == 32)
        and (cfg.get("max_len") == 512 or cfg.get("seq_len") == 512)
    )


def _is_esmc_random_bench(meta):
    cfg = meta.get("config") or {}
    return (
        _is_esmc_150m_muon_bs32(meta)
        and cfg.get("loader") == "random"
        and _data_name(meta) == "random"
        and cfg.get("precision") in ("fp16", "fp8", "fp8-te")
    )


def _is_esmc_uniref90_bench(meta):
    cfg = meta.get("config") or {}
    return (
        _is_esmc_150m_muon_bs32(meta)
        and cfg.get("loader") == "clustered"
        and "uniref90_clustered" in _data_name(meta)
        and cfg.get("precision") in ("fp16", "fp8", "fp8-te")
    )


def _is_three_hour_run(meta):
    cfg = meta.get("config") or {}
    limit = cfg.get("time_limit_s")
    return isinstance(limit, (int, float)) and limit >= 10_000


def _is_bert_control(meta):
    cfg = meta.get("config") or {}
    n_params = meta.get("n_params") or 0
    data_name = _data_name(meta)
    return (
        meta.get("arm") == "esmc"
        and cfg.get("mask_strategy") == "bert"
        and cfg.get("loader") in ("packed", "clustered")
        and data_name != "synthetic"
        and (
            cfg.get("size") == "esmc-150m"
            or cfg.get("size") == "matched-small"
            or 1_000_000 <= n_params <= 250_000_000
        )
    )


def _exclude_run_reason(run_id, meta, metrics, status):
    """Return a short reason to hide invalid/dashboard-only runs, else None."""
    cfg = meta.get("config") or {}
    rid = str(run_id)
    loader = cfg.get("loader")
    data_name = _data_name(meta)
    latest_step = metrics[-1].get("step") if metrics and isinstance(metrics[-1], dict) else None

    if status in ("failed", "invalid"):
        return "failed"
    if (
        rid.startswith("smoke")
        or "debug" in rid
        or rid.startswith("jax-dashboard-smoke")
    ) and not _is_bert_control(meta) and cfg.get("objective") != "distill_esmc6b":
        return "smoke/debug"
    if loader == "synthetic" or data_name == "synthetic":
        return "synthetic-probe"
    if (
        (_is_esmc_random_bench(meta) or _is_esmc_uniref90_bench(meta))
        and not _is_bert_control(meta)
        and not _is_three_hour_run(meta)
    ):
        return "not-3hr"
    if status not in ("running", "queued") and isinstance(latest_step, (int, float)) and latest_step < 1000:
        return "too-short"
    return None


def _run_stream(meta):
    cfg = meta.get("config") or {}
    parts = []
    loader = cfg.get("loader")
    if loader:
        parts.append(str(loader))
    if cfg.get("num_workers") is not None:
        parts.append(f"nw={cfg.get('num_workers')}")
    if cfg.get("loader_seed") is not None:
        parts.append(f"seed={cfg.get('loader_seed')}")
    if cfg.get("first_batch_sha256"):
        parts.append(f"batch={str(cfg.get('first_batch_sha256'))[:10]}")
    return " ".join(parts) if parts else "unrecorded"


def _run_dirs():
    """Run directories shown by the dashboard.

    Main results stay in runs/. BERT controls are intentionally loaded from runs_smoke/ but
    grouped separately, so diagnostic curves are visible without polluting the default cohort.
    Tests monkeypatch RUNS_DIR to a temp path; in that case, do not include the real smoke dir.
    """
    dirs = [RUNS_DIR]
    if os.path.abspath(RUNS_DIR) == os.path.join(REPO, "runs"):
        dirs.append(SMOKE_RUNS_DIR)
    extra = os.environ.get("PROTEIN_LM_DASHBOARD_EXTRA_RUNS_DIRS", "")
    dirs.extend(p for p in extra.split(os.pathsep) if p)

    out = []
    seen = set()
    for d in dirs:
        ad = os.path.abspath(d)
        if ad not in seen:
            seen.add(ad)
            out.append(ad)
    return out


app = Flask(__name__)


# ----------------------------------------------------------------------------
# Training runs
# ----------------------------------------------------------------------------
def _read_metrics(path):
    """Return finite metric dicts from a metrics.jsonl (tolerant of bad lines)."""
    rows = []
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict):
                    continue
                # A failed/unstable run can emit JSON NaN/Inf. Python accepts those tokens,
                # but sending them back through /data can produce invalid chart payloads.
                bad = False
                for key in ("step", "lr", "tokens", "wall_s") + tuple(CHART_METRICS):
                    val = rec.get(key)
                    if isinstance(val, (int, float)) and not math.isfinite(float(val)):
                        bad = True
                        break
                if bad:
                    continue
                rows.append(rec)
    except OSError:
        pass
    return rows


def loglinear_forecast_xy(xs, losses, *, keep_steps=None, warmup=0, target_x=250000,
                          target_step=250000, alpha=0.05):
    """Expected loss at ``target_x`` from a log-linear fit  loss = a + b*log10(x).

    If ``keep_steps`` is provided, the fit window is selected by step>warmup while the
    regression x-coordinate is ``xs``. This lets step/tokens/FLOPs/wall plots use
    independent fits but share the same warmup cutoff.

    The CI is the SAMPLING uncertainty of the extrapolation *conditional on the log-linear
    trend holding to* ``target_x`` (HAC-honest about autocorrelation); it does NOT include
    model-misspecification risk (the curve must eventually bend toward an irreducible floor),
    so far extrapolations read optimistic. log-linear is the alpha->0 limit of the power law
    E + A*step^-alpha — the only parametrization this pre-asymptotic window can identify.
    """
    try:
        import numpy as np
        import statsmodels.api as sm
    except Exception:
        return None
    x = np.asarray(xs, dtype=float)
    y = np.asarray(losses, dtype=float)
    keep = (x > 0) & np.isfinite(x) & np.isfinite(y)
    s = None
    if keep_steps is not None:
        s = np.asarray(keep_steps, dtype=float)
        keep &= (s > max(warmup, 0)) & np.isfinite(s)
    x, y = x[keep], y[keep]
    if s is not None:
        s = s[keep]
    if len(x) < 20 or x.max() <= 0 or np.ptp(x) == 0:
        return None
    try:
        X = sm.add_constant(np.log10(x))
        maxlags = max(1, int(round(len(x) ** 0.25)))   # Newey-West rule-of-thumb bandwidth
        res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
        pr = res.get_prediction([[1.0, np.log10(target_x)]])
        ci = pr.conf_int(alpha=alpha)[0]               # HAC-aware mean-prediction CI
        out = {
            "a": float(res.params[0]), "b": float(res.params[1]),
            "slope_per_decade": float(res.params[1]),
            "r2": float(res.rsquared), "n": int(len(x)),
            "warmup": int(max(warmup, 0)),
            "target_step": int(target_step), "target_x": float(target_x),
            "pred": float(pr.predicted_mean[0]),
            "ci_lo": float(ci[0]), "ci_hi": float(ci[1]),
            # span of the FITTED region, so the client can draw the regression line through
            # exactly the points it was fit on (step>warmup) and the extrapolation beyond it.
            "first_x": float(x.min()), "last_x": float(x.max()),
            "last_loss": float(y[-1]),
        }
        if s is not None and len(s):
            out["first_step"] = float(s.min())
            out["last_step"] = float(s.max())
        else:
            out["first_step"] = float(x.min())
            out["last_step"] = float(x.max())
        # Degenerate input (e.g. constant loss -> R^2 = 0/0, or a singular HAC cov) yields
        # NaN/Inf, which would serialize to invalid JSON and FREEZE the dashboard refresh
        # (same failure mode the spearman guard avoids). Drop the forecast if any value is
        # non-finite rather than emit a poisoned payload.
        if not all(math.isfinite(out[k]) for k in
                   ("a", "b", "r2", "pred", "ci_lo", "ci_hi", "first_x", "last_x",
                    "first_step", "last_step", "target_x")):
            return None
        return out
    except Exception:
        return None


def loglinear_forecast(steps, losses, warmup=0, target=250000, alpha=0.05):
    """Backward-compatible step-space forecast used by the forecast table."""
    return loglinear_forecast_xy(
        steps, losses, keep_steps=steps, warmup=warmup,
        target_x=target, target_step=target, alpha=alpha)


def _load_run_record(run_path, run_id, *, skip_exclude=False):
    meta_path = os.path.join(run_path, "meta.json")
    meta = {}
    try:
        with open(meta_path) as f:
            meta = json.load(f)
    except (OSError, json.JSONDecodeError):
        pass

    metrics_path = os.path.join(run_path, "metrics.jsonl")
    metrics = _read_metrics(metrics_path)
    stride = max(1, len(metrics) // 1500)
    sampled = metrics[::stride]

    def _ok(m, k):
        val = m.get(k)
        return isinstance(val, (int, float)) and math.isfinite(float(val))

    def _curve(metric, xkey):
        return [[m.get(xkey), m.get(metric)] for m in sampled if _ok(m, xkey) and _ok(m, metric)]

    metric_curves = {}
    available_metrics = []
    for metric in CHART_METRICS:
        step_curve = _curve(metric, "step")
        tok_curve = _curve(metric, "tokens")
        wall_curve = _curve(metric, "wall_s")
        if step_curve or tok_curve or wall_curve:
            metric_curves[metric] = {
                "step": step_curve,
                "tokens": tok_curve,
                "wall": wall_curve,
            }
            available_metrics.append(metric)

    # Learning-rate schedule (its own panel on the /distill page).
    lr_curves = {
        "step": _curve("lr", "step"),
        "tokens": _curve("lr", "tokens"),
        "wall": _curve("lr", "wall_s"),
    }

    curve = metric_curves.get("loss", {}).get("step", [])
    curve_tok = metric_curves.get("loss", {}).get("tokens", [])
    curve_wall = metric_curves.get("loss", {}).get("wall", [])
    latest = metrics[-1] if metrics else {}
    losses = [m["loss"] for m in metrics if isinstance(m.get("loss"), (int, float))]
    best_loss = min(losses) if losses else None

    val_losses = [m["val_loss"] for m in metrics if isinstance(m.get("val_loss"), (int, float))]
    best_val_loss = min(val_losses) if val_losses else None

    def _latest_metric(mets, key):
        for row in reversed(mets):
            v = row.get(key)
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                return v
        return None

    warmup = (meta.get("config") or {}).get("warmup", 0) or 0
    fit_rows = [m for m in metrics
                if isinstance(m.get("step"), (int, float))
                and isinstance(m.get("loss"), (int, float))]
    fit_steps = [m["step"] for m in fit_rows]
    fit_losses = [m["loss"] for m in fit_rows]
    target_step = 250000
    forecast = (loglinear_forecast(fit_steps, fit_losses, warmup=warmup,
                                   target=target_step) if fit_rows else None)
    forecast_axes = {"step": forecast} if forecast else {}

    def _target_from_step_ratio(rows, key):
        for m in reversed(rows):
            step = m.get("step")
            x = m.get(key)
            if isinstance(step, (int, float)) and isinstance(x, (int, float)) and step > 0 and x > 0:
                return target_step * (x / step)
        return None

    def _axis_forecast(name, rows, xs, target_x):
        if not rows or not isinstance(target_x, (int, float)) or target_x <= 0:
            return
        fc = loglinear_forecast_xy(
            xs,
            [m["loss"] for m in rows],
            keep_steps=[m["step"] for m in rows],
            warmup=warmup,
            target_x=target_x,
            target_step=target_step,
        )
        if fc is not None:
            forecast_axes[name] = fc

    token_rows = [m for m in fit_rows if isinstance(m.get("tokens"), (int, float)) and m["tokens"] > 0]
    target_tokens = _target_from_step_ratio(token_rows, "tokens")
    _axis_forecast("tokens", token_rows, [m["tokens"] for m in token_rows], target_tokens)

    wall_rows = [m for m in fit_rows if isinstance(m.get("wall_s"), (int, float)) and m["wall_s"] > 0]
    target_wall = _target_from_step_ratio(wall_rows, "wall_s")
    _axis_forecast("wall", wall_rows, [m["wall_s"] for m in wall_rows], target_wall)

    n_body = meta.get("n_params_body") or meta.get("n_params")
    if isinstance(n_body, (int, float)) and n_body > 0 and target_tokens:
        flop_rows = token_rows
        flops = [6 * n_body * m["tokens"] for m in flop_rows]
        _axis_forecast("flops", flop_rows, flops, 6 * n_body * target_tokens)

    spearman = None
    try:
        with open(os.path.join(run_path, "proteingym.json")) as f:
            val = json.load(f).get("mean_spearman")
        if isinstance(val, (int, float)) and math.isfinite(val):
            spearman = val
    except (OSError, json.JSONDecodeError):
        pass

    # Distillation reference baselines (teacher MLM CE floor + starting-checkpoint eval),
    # precomputed by tools/distill_baselines.py. Used only by the /distill page.
    baselines = None
    try:
        with open(os.path.join(run_path, "distill_baselines.json")) as f:
            baselines = json.load(f)
    except (OSError, json.JSONDecodeError):
        pass

    STALE_AFTER_S = 900
    meta_status = meta.get("status", "unknown")
    try:
        fresh = (time.time() - os.path.getmtime(metrics_path)) < STALE_AFTER_S
    except OSError:
        fresh = False
    status = "stale" if (meta_status == "running" and not fresh) else meta_status
    if not skip_exclude and _exclude_run_reason(meta.get("run_id", run_id), meta, metrics, status):
        return None

    return {
        "run_id": meta.get("run_id", run_id),
        "arm": meta.get("arm", "unknown"),
        "model": meta.get("model", "-"),
        "n_params": meta.get("n_params"),
        "n_params_body": meta.get("n_params_body"),
        "status": status,
        "data": meta.get("data", "-"),
        "color": _run_color(meta.get("run_id", run_id)),
        "group": _run_group(meta),
        "stream": _run_stream(meta),
        "start_unix": meta.get("start_unix"),
        "latest_step": latest.get("step"),
        "latest_loss": latest.get("loss"),
        "latest_val_loss": _latest_metric(metrics, "val_loss"),
        "best_loss": best_loss,
        "best_val_loss": best_val_loss,
        "final_tokens": latest.get("tokens"),
        "final_wall_s": latest.get("wall_s"),
        "spearman": spearman,
        "n_metrics": len(metrics),
        "curve": curve,
        "curve_tok": curve_tok,
        "curve_wall": curve_wall,
        "metric_curves": metric_curves,
        "available_metrics": available_metrics,
        "latest_metrics": {k: latest.get(k) for k in CHART_METRICS if k in latest},
        "forecast": forecast,
        "forecast_axes": forecast_axes,
        "baselines": baselines,
        "config": meta.get("config") or {},
        "lr_curves": lr_curves,
    }


def load_runs():
    runs = []
    for runs_dir in _run_dirs():
        try:
            entries = sorted(os.listdir(runs_dir))
        except FileNotFoundError:
            continue
        for run_id in entries:
            run_path = os.path.join(runs_dir, run_id)
            if not os.path.isdir(run_path):
                continue
            rec = _load_run_record(run_path, run_id)
            if rec is not None:
                runs.append(rec)
    # Hide tiny validation runs (9M-55M); show only research-scale runs that actually trained
    # (>=1000 steps, enforced above) plus anything live/queued now. Keep this below 150M so the
    # next ESMC-size sweep is visible without letting matched-small smoke tests back in.
    MIN_PARAMS = 1e8
    TERMINAL_SHOWN = ("done", "stopped", "stale")
    LIVE_SHOWN = ("running", "queued")
    runs = [r for r in runs
            if ((r.get("n_params") or 0) >= MIN_PARAMS or r.get("group") == "bert-controls")
            and (r.get("status") in LIVE_SHOWN
                 or (r.get("status") in TERMINAL_SHOWN and (r.get("latest_step") or 0) >= 1000))]
    # Stable order: group by arm (ARMS order), then by run_id.
    runs.sort(key=lambda r: (ARMS.index(r["arm"]) if r["arm"] in ARMS else 99, r["run_id"]))
    return runs


def arm_status(runs):
    """Derive a per-arm status from the runs present."""
    rows = []
    for arm in ARMS:
        arm_runs = [r for r in runs if r["arm"] == arm]
        if not arm_runs:
            status = "no runs"
        elif any(r["status"] == "running" for r in arm_runs):
            status = "running"
        elif any(r["n_metrics"] > 0 for r in arm_runs):
            status = "has results"
        else:
            status = "pending"
        rows.append({"arm": arm, "n_runs": len(arm_runs), "status": status,
                     "color": ARM_COLORS.get(arm, DEFAULT_COLOR)})
    return rows


# ----------------------------------------------------------------------------
# Data inventory
# ----------------------------------------------------------------------------
def data_inventory():
    items = []
    if not os.path.isdir(DATA_DIR):
        return items
    try:
        names = sorted(os.listdir(DATA_DIR))
    except OSError:
        return items
    for name in names:
        path = os.path.join(DATA_DIR, name)
        if name.startswith("."):
            continue
        size = "?"
        try:
            out = subprocess.run(["du", "-sh", path], capture_output=True,
                                 text=True, timeout=15)
            if out.returncode == 0:
                size = out.stdout.split("\t")[0].strip() or "?"
        except (subprocess.SubprocessError, OSError):
            pass
        items.append({"name": name, "size": size,
                      "kind": "dir" if os.path.isdir(path) else "file"})
    return items


# ----------------------------------------------------------------------------
# Environments (cached — heavy-ish subprocess imports)
# ----------------------------------------------------------------------------
_ENV_CACHE = None

ENV_SPECS = [
    ("ml", "/home/cyrus/miniconda3/envs/ml/bin/python", ["torch", "transformers"]),
    ("protein-esm", "/home/cyrus/miniconda3/envs/protein-esm/bin/python", ["torch", "esm"]),
]


def envs_info():
    global _ENV_CACHE
    if _ENV_CACHE is not None:
        return _ENV_CACHE
    result = []
    for name, py, pkgs in ENV_SPECS:
        entry = {"name": name, "exists": os.path.exists(py), "packages": {}}
        if entry["exists"]:
            code = (
                "import importlib\n"
                "for p in %r:\n"
                "    try:\n"
                "        m = importlib.import_module(p)\n"
                "        print(p, getattr(m, '__version__', '?'))\n"
                "    except Exception:\n"
                "        print(p, 'n/a')\n" % pkgs
            )
            try:
                out = subprocess.run([py, "-c", code], capture_output=True,
                                     text=True, timeout=60)
                for line in out.stdout.strip().splitlines():
                    parts = line.split(None, 1)
                    if len(parts) == 2:
                        entry["packages"][parts[0]] = parts[1]
            except (subprocess.SubprocessError, OSError):
                pass
        result.append(entry)
    _ENV_CACHE = result
    return result


# ----------------------------------------------------------------------------
# Roadmap checklist (static-ish; cheap parse)
# ----------------------------------------------------------------------------
def roadmap_directions():
    dirs = []
    try:
        with open(ROADMAP) as f:
            text = f.read()
    except OSError:
        return dirs
    m = re.search(r"## Directions \(priority order\)(.*?)(?:\n## |\Z)", text, re.S)
    if not m:
        return dirs
    section = m.group(1)
    # Numbered top-level items: "1. **Title** — rest"
    for line in section.splitlines():
        nm = re.match(r"^(\d+)\.\s+(.*)", line)
        if not nm:
            continue
        body = nm.group(2)
        tm = re.match(r"\*\*(.+?)\*\*", body)
        title = tm.group(1) if tm else body
        # short blurb = text after the title, trimmed
        rest = body[tm.end():].lstrip(" —-") if tm else ""
        rest = re.sub(r"\*\*|`", "", rest)
        dirs.append({"n": int(nm.group(1)), "title": re.sub(r"`", "", title),
                     "blurb": rest.strip()[:160]})
    return dirs


# ----------------------------------------------------------------------------
# GPU / system
# ----------------------------------------------------------------------------
def gpu_stats():
    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5)
        gpus = []
        for line in out.stdout.strip().splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) < 6:
                continue
            gpus.append({
                "name": p[0],
                "util": _to_int(p[1]),
                "mem_used_gb": round(_to_int(p[2]) / 1024, 1),
                "mem_total_gb": round(_to_int(p[3]) / 1024, 1),
                "temp": _to_int(p[4]),
                "power_w": round(_to_float(p[5])),
            })
        return gpus
    except (subprocess.SubprocessError, OSError):
        return []


def _to_int(s):
    try:
        return int(float(s))
    except (ValueError, TypeError):
        return 0


def _to_float(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return 0.0


# ----------------------------------------------------------------------------
# API
# ----------------------------------------------------------------------------
def _group_recency(run):
    """A sortable recency key for a run: start_unix, else the trailing -<unixts> in run_id."""
    su = run.get("start_unix")
    if isinstance(su, (int, float)):
        return su
    m = re.search(r"-(\d{9,})$", run.get("run_id", ""))
    return int(m.group(1)) if m else 0


def build_data():
    runs = load_runs()
    # Dashboard cohorts, each with its newest run's recency, ordered newest-first. The client
    # defaults to the comparable ESMC benchmark cohort; other historical/current work remains
    # selectable but does not crush the default y-axis.
    g_recency = {}
    for r in runs:
        g = r.get("group", "legacy")
        g_recency[g] = max(g_recency.get(g, 0), _group_recency(r))
    groups = [{"name": g, "n": sum(1 for r in runs if r.get("group") == g)}
              for g in sorted(g_recency, key=lambda g: g_recency[g], reverse=True)]
    group_names = {g["name"] for g in groups}
    def _has_chart_curve(run):
        for curves in (run.get("metric_curves") or {}).values():
            if curves.get("step") or curves.get("tokens") or curves.get("wall"):
                return True
        return bool(run.get("curve") or run.get("curve_tok") or run.get("curve_wall"))

    groups_with_curves = {r.get("group", "legacy") for r in runs if _has_chart_curve(r)}
    default_group = next(
        (g for g in ("distill-esmc6b train/val", "bert-controls", "mask-isolations", "esmc-random",
                     "esmc-uniref90", "other-current", "legacy")
         if g in group_names and g in groups_with_curves),
        groups[0]["name"] if groups else "all",
    )
    return {
        "runs": runs,
        "groups": groups,
        "default_group": default_group,
        "chart_metrics": CHART_METRICS,
        "arms": arm_status(runs),
        "data": data_inventory(),
        "envs": envs_info(),
        "roadmap": roadmap_directions(),
        "gpu": gpu_stats(),
        "now": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


@app.route("/data")
def data_route():
    return jsonify(build_data())


# ----------------------------------------------------------------------------
# Distillation-specific view (/distill)
# ----------------------------------------------------------------------------
# Each "logical metric" pairs a train curve with its val curve, and selects which baseline
# component (start / teacher) to draw as a dotted reference line.
DISTILL_METRICS = {
    "overall": {"label": "overall loss", "train": "loss", "val": "val_loss",
                "baseline_key": "loss"},
    "mlm": {"label": "MLM cross-entropy", "train": "mlm_loss", "val": "val_mlm_loss",
            "baseline_key": "mlm_loss"},
    "kl": {"label": "distill KL", "train": "distill_kl", "val": "val_distill_kl",
           "baseline_key": "distill_kl"},
}


def _distill_run_dirs():
    """Run dirs scanned by the /distill page. Adds runs_lrfinder/ (LR sweeps + the active 300M
    distillation runs live there) on top of the main dashboard's dirs. Tests monkeypatch
    RUNS_DIR to a temp path; in that case, don't pull in the real lrfinder dir."""
    dirs = list(_run_dirs())
    if os.path.abspath(RUNS_DIR) == os.path.join(REPO, "runs"):
        ad = os.path.abspath(LRFINDER_RUNS_DIR)
        if ad not in dirs:
            dirs.append(ad)
    return dirs


def load_distill_runs():
    """All distill_esmc6b runs (no research-scale/too-short filtering — this page is about them)."""
    runs = []
    for runs_dir in _distill_run_dirs():
        try:
            entries = sorted(os.listdir(runs_dir))
        except FileNotFoundError:
            continue
        for run_id in entries:
            run_path = os.path.join(runs_dir, run_id)
            if not os.path.isdir(run_path):
                continue
            rec = _load_run_record(run_path, run_id, skip_exclude=True)
            if rec is None or (rec.get("config") or {}).get("objective") != "distill_esmc6b":
                continue
            runs.append(rec)
    runs.sort(key=lambda r: (-_group_recency(r), r["run_id"]))
    return runs


# Run-id prefixes that mark small-scale / exploratory work (LR finders, batch sweeps, smokes,
# profiles). The /distill page hides these by default and shows only the full-scale production
# run(s) we actually committed to after the sweeps.
EXPERIMENT_PREFIXES = ("lrf-", "lrf_", "batchsweep-", "sweep-", "smoke-", "profile-",
                       "debug-", "nonconverging-", "overnight-")
PRODUCTION_MIN_PARAMS = 2.5e8   # full-scale = the 300M student, not the 150M probes


def _is_production_distill(run):
    rid = str(run.get("run_id", ""))
    if rid.startswith(EXPERIMENT_PREFIXES):
        return False
    return (run.get("n_params") or 0) >= PRODUCTION_MIN_PARAMS


def build_distill_data():
    runs = load_distill_runs()
    for r in runs:
        r["production"] = _is_production_distill(r)
    return {
        "runs": runs,
        "metrics": DISTILL_METRICS,
        "gpu": gpu_stats(),
        "now": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


SHRINK_PERTURB_STAMP = "20260629-sp-torchdefault-v4"


def build_shrink_perturb_data():
    runs = [
        r for r in load_distill_runs()
        if SHRINK_PERTURB_STAMP in str(r.get("run_id", ""))
    ]
    for r in runs:
        r["production"] = True
    order = {
        "control-s1p0": 0,
        "noise0p05": 1,
        "noise0p10": 2,
        "noise0p15": 3,
        "noise0p20": 4,
        "shrink0p6": 5,
        "shrink0p6-noise0p1": 6,
        "shrink0p3": 7,
        "shrink0p3-noise0p1": 8,
    }

    def _rank(run):
        rid = str(run.get("run_id", ""))
        for key, idx in sorted(order.items(), key=lambda item: -len(item[0])):
            if key in rid:
                return idx
        return 99

    runs.sort(key=_rank)
    return {
        "runs": runs,
        "metrics": DISTILL_METRICS,
        "gpu": gpu_stats(),
        "now": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


@app.route("/distill_data")
def distill_data_route():
    return jsonify(build_distill_data())


@app.route("/distill_sp_data")
def distill_sp_data_route():
    return jsonify(build_shrink_perturb_data())


@app.route("/distill")
def distill_index():
    return render_template_string(DISTILL_PAGE, port=PORT)


@app.route("/distill/shrink-perturb")
def distill_shrink_perturb_index():
    page = (DISTILL_PAGE
            .replace("distillation dashboard", "shrink/perturb distillation dashboard")
            .replace("distillation &middot; ESMC-6B &rarr; student",
                     "shrink/perturb &middot; 300M ESMC-6B distillation")
            .replace("train (solid) vs val (dashed), with the <b>starting model</b> and <b>teacher</b> losses as\n"
                     "     dotted reference lines. Auto-refresh 10s.",
                     "dedicated view for <code>20260629-sp-torchdefault-v4</code>; train (solid) vs val (dashed). Auto-refresh 10s.")
            .replace('let runFilter = null;', 'let runFilter = "all";')
            .replace('let showAll = false;', 'let showAll = true;')
            .replace('fetch("/distill_data")', 'fetch("/distill_sp_data")'))
    return render_template_string(page, port=PORT)


@app.route("/")
def index():
    return render_template_string(PAGE, port=PORT)


PAGE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>protein-LM dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4"></script>
<style>
  :root { --bg:#101216; --card:#1a1d24; --line:#262b35; --fg:#e6e8ee; --mut:#9aa3b2; --acc:#4ea1ff; }
  * { box-sizing: border-box; }
  body { font-family: system-ui, -apple-system, sans-serif; background: var(--bg);
         color: var(--fg); margin: 0; padding: 1.5em 2em 3em; }
  h1 { font-size: 1.35em; font-weight: 650; margin: 0 0 .15em; }
  h2 { font-size: 1.0em; font-weight: 600; margin: 1.6em 0 .6em; color: var(--fg); }
  .sub { color: var(--mut); font-size: .82em; margin-bottom: 1em; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1.4em; }
  @media (max-width: 980px){ .grid { grid-template-columns: 1fr; } }
  .card { background: var(--card); border: 1px solid var(--line); border-radius: 10px;
          padding: 1em 1.2em; }
  .full { grid-column: 1 / -1; }
  table { width: 100%; border-collapse: collapse; font-size: .85em; }
  th, td { text-align: left; padding: .4em .6em; border-bottom: 1px solid var(--line); }
  th { color: var(--mut); font-weight: 600; }
  td.num { font-variant-numeric: tabular-nums; text-align: right; }
  .pill { display: inline-block; padding: .12em .6em; border-radius: 999px; font-size: .8em;
          font-weight: 600; }
  .st-running { background:#1e3a2a; color:#6ee7a0; }
  .st-results { background:#1e3050; color:#7fb6ff; }
  .st-none { background:#2a2d35; color:#9aa3b2; }
  .st-pending { background:#3a3320; color:#e0c46a; }
  .dot { display:inline-block; width:.7em; height:.7em; border-radius:2px; margin-right:.45em;
         vertical-align:middle; }
  .empty { color: var(--mut); font-style: italic; padding: .6em 0; }
  .gpucards { display:flex; gap:1em; flex-wrap:wrap; }
  .gpu { background: var(--card); border:1px solid var(--line); border-radius:10px;
         padding:.7em 1em; min-width:150px; }
  .gpu .k { color: var(--mut); font-size:.75em; }
  .gpu .v { font-size:1.15em; font-weight:650; font-variant-numeric: tabular-nums; }
  ol.road { margin:.2em 0 0; padding-left:1.3em; }
  ol.road li { margin:.3em 0; }
  ol.road .t { font-weight:600; }
  ol.road .b { color: var(--mut); font-size:.85em; }
  code { background:#0c0e12; padding:.1em .35em; border-radius:4px; font-size:.85em; }
  .muted { color: var(--mut); }
  #chartwrap { position: relative; height: 340px; }
  .xbtn { background:#222732; color:#9aa3b2; border:1px solid var(--line); padding:.12em .6em;
          font-size:.8em; cursor:pointer; }
  .xbtn:first-child { border-radius:5px 0 0 5px; }
  .xbtn:last-child { border-radius:0 5px 5px 0; border-left:none; }
  .xbtn.on { background:#1e3050; color:#7fb6ff; }
  .xbtn:disabled { opacity:.45; cursor:not-allowed; }
  .gensel { background:#222732; color:#7fb6ff; border:1px solid var(--line); border-radius:5px;
            padding:.12em .5em; font-size:.8em; cursor:pointer; font-family:inherit; }
  .best { color:#7fb6ff; font-weight:600; }
</style></head>
<body>
  <h1>protein-LM &middot; research dashboard</h1>
  <div class="sub">ESMC vs Gemma-scratch vs Gemma-pretrained &mdash; matched-param MLM study.
     Auto-refresh 10s. Updated <span id="now">…</span>.</div>

  <div class="gpucards" id="gpu"></div>

  <div class="grid" style="margin-top:1.4em;">
    <div class="card full">
      <h2 style="margin-top:.2em;">Training runs &mdash; <span id="metric-title">total loss</span>
        <span class="muted" style="font-weight:400;font-size:.7em;">metric</span>
        <span id="mtoggle"></span>
        <span class="muted" style="font-weight:400;font-size:.7em;">vs</span>
        <span id="xtoggle">
          <button class="xbtn on" data-x="step">step</button><button class="xbtn" data-x="tokens">tokens</button><button class="xbtn" data-x="flops">FLOPs</button><button class="xbtn" data-x="wall">wall</button>
        </span>
        <span class="muted" style="font-weight:400;font-size:.7em;">&nbsp; x-scale</span>
        <span id="xstoggle">
          <button class="xbtn on" data-xs="linear">lin</button><button class="xbtn" data-xs="log">log</button>
        </span>
        <span class="muted" style="font-weight:400;font-size:.7em;">&nbsp; smooth</span>
        <span id="stoggle">
          <button class="xbtn on" data-s="on">on</button><button class="xbtn" data-s="off">off</button>
        </span>
        <span class="muted" style="font-weight:400;font-size:.7em;">&nbsp; generation</span>
        <select id="gensel" class="gensel" title="Select current, legacy, or all runs for the overlay."></select></h2>
      <div id="chartwrap"><canvas id="chart"></canvas></div>
      <div id="noruns" class="empty" style="display:none;">No runs yet. Drop
        <code>runs/&lt;run_id&gt;/meta.json</code> + <code>metrics.jsonl</code> to populate.</div>
    </div>

    <div class="card full">
      <h2 style="margin-top:.2em;">Forecast &mdash; expected loss @ 250k steps
        <span class="muted" style="font-weight:400;font-size:.7em;">log-linear fit (step &gt; warmup), HAC 95% CI</span></h2>
      <table id="fc-tbl"><thead><tr>
        <th>arm</th><th>run</th><th class="num">L@250k</th><th class="num">95% CI</th>
        <th class="num">slope/decade</th><th class="num">R&sup2;</th><th class="num">n</th>
        <th class="num">latest train loss</th>
      </tr></thead><tbody></tbody></table>
      <div class="sub" style="margin-top:.6em;">Loss &asymp; a + b&middot;log&#8321;&#8320;(step). The error bars are the
        <em>sampling</em> uncertainty of the extrapolation assuming the log-linear trend holds to 250k
        (HAC-robust to autocorrelation, via statsmodels); they do <em>not</em> capture the risk that the curve
        bends toward an irreducible floor, so far extrapolations read optimistic. 250k &asymp; 0.5 decade past
        current data. Shown on the chart as a dashed extrapolation + a vertical 95% bar at the
        250k-step target projected into the selected x-axis.</div>
    </div>

    <div class="card full">
      <h2 style="margin-top:.2em;">Run comparison</h2>
      <table id="cmp-tbl"><thead><tr>
        <th>arm</th><th>run</th><th class="num">params</th><th class="num">step</th>
        <th class="num">tokens</th><th class="num">best train loss</th><th class="num">final train loss</th>
        <th class="num">best val loss</th><th class="num">final val loss</th>
        <th class="num">ProteinGym &rho;</th>
      </tr></thead><tbody></tbody></table>
      <div class="sub" style="margin-top:.6em;">A <em>fair</em> comparison needs matched params + equal
        token budget &mdash; current smoke runs differ in size, so treat this as a wiring check, not a result.
        Toggle the chart to <em>tokens</em> for a fairer x-axis across differing batch sizes.</div>
    </div>

    <div class="card full">
      <h2 style="margin-top:.2em;">Runs</h2>
      <table id="runs-tbl"><thead><tr>
        <th>run_id</th><th>arm</th><th>stream</th><th>model</th><th class="num">n_params</th>
        <th>status</th><th class="num">step</th><th class="num">train loss</th><th class="num">val loss</th>
      </tr></thead><tbody></tbody></table>
    </div>

    <div class="card">
      <h2 style="margin-top:.2em;">Experiment arms</h2>
      <table id="arms-tbl"><thead><tr>
        <th>arm</th><th class="num">runs</th><th>status</th>
      </tr></thead><tbody></tbody></table>
    </div>

    <div class="card">
      <h2 style="margin-top:.2em;">Environments</h2>
      <table id="envs-tbl"><thead><tr>
        <th>env</th><th>packages</th>
      </tr></thead><tbody></tbody></table>
    </div>

    <div class="card">
      <h2 style="margin-top:.2em;">Data inventory <span class="muted" style="font-weight:400;font-size:.8em;">~/data/protein</span></h2>
      <table id="data-tbl"><thead><tr>
        <th>name</th><th class="num">size</th>
      </tr></thead><tbody></tbody></table>
    </div>

    <div class="card">
      <h2 style="margin-top:.2em;">Roadmap directions</h2>
      <ol class="road" id="road"></ol>
    </div>
  </div>

<script>
let chart = null;
function statusPill(s){
  const map = {"running":"st-running","has results":"st-results","no runs":"st-none","pending":"st-pending"};
  const cls = map[s] || "st-none";
  return `<span class="pill ${cls}">${s}</span>`;
}
function fmtParams(n){
  if (n == null) return "-";
  if (n >= 1e9) return (n/1e9).toFixed(2)+"B";
  if (n >= 1e6) return (n/1e6).toFixed(1)+"M";
  if (n >= 1e3) return (n/1e3).toFixed(1)+"K";
  return ""+n;
}
function fmtLoss(x){ return (x==null) ? "-" : Number(x).toFixed(4); }
function fmtTok(n){
  if (n == null) return "-";
  return fmtScientific(n, 2);
}
function fmtRho(x){ return (x==null) ? "<span class='muted'>—</span>" : Number(x).toFixed(3); }
function fmtScientific(v, digits=2){
  if (!isFinite(v) || v === 0) return "" + v;
  return Number(v).toExponential(digits).replace("e+", "e");
}
function humanFlops(v){  // 4.45e18 -> "4.45e18"; keeps FLOPs unambiguous
  if (!isFinite(v) || v <= 0) return v;
  return fmtScientific(v, 2);
}
function humanTime(v){  // seconds -> "11.3h" / "12m"
  if (!isFinite(v)) return v;
  if (v >= 3600) return (v/3600).toFixed(1) + "h";
  if (v >= 60) return (v/60).toFixed(0) + "m";
  return v.toFixed(0) + "s";
}
function fmtX(v){
  if (xmode === "flops") return humanFlops(v);
  if (xmode === "tokens") return fmtTok(v);
  if (xmode === "wall") return humanTime(v);
  return v;
}
function fmtXTick(v){ return fmtX(v); }

let lastRuns = [];     // all runs from the last payload (the full inventory)
let viewRuns = [];     // runs in the SELECTED generation cohort (what the chart/tables overlay)
let lastData = null;   // last full payload, so the generation selector can re-render w/o refetch
let genFilter = null;  // selected generation cohort name, or "all"; null => use server default
let xmode = "step";   // "step" | "tokens" | "flops" | "wall"
let xscale = "linear"; // x-axis scale: "linear" | "log" (log reveals the power-law tail)
let smooth = true;     // centered moving-average smoothing: denoise without lag
let hiddenRuns = new Set();  // run_ids hidden via chart legend; survives auto-refresh redraws
let chartMetric = "loss";    // y-axis metric: total loss, MLM CE, distill KL, ...
let chartMetricLabels = {loss: "total loss"};

function metricLabel(metric){ return chartMetricLabels[metric] || metric; }
function metricButtonLabel(metric){
  return ({
    loss: "train total",
    mlm_loss: "train CE",
    distill_kl: "train KL",
    distill_loss: "train distill",
    val_loss: "val total",
    val_mlm_loss: "val CE",
    val_distill_kl: "val KL",
    val_distill_loss: "val distill"
  }[metric])
    || metricLabel(metric);
}
function metricCurves(r, metric){
  const curves = ((r.metric_curves || {})[metric]) || {};
  if (metric !== "loss") return curves;
  // Back-compat for older payloads or tests: loss used to be stored as top-level curves.
  return {
    step: curves.step || r.curve || [],
    tokens: curves.tokens || r.curve_tok || [],
    wall: curves.wall || r.curve_wall || [],
  };
}
function curveForMetric(r, metric, axis){
  const curves = metricCurves(r, metric);
  if (axis === "tokens") return curves.tokens || [];
  if (axis === "wall") return curves.wall || [];
  if (axis === "flops"){
    const N = r.n_params_body || r.n_params || 0;
    return (curves.tokens || []).map(p => [6 * N * p[0], p[1]]);
  }
  return curves.step || [];
}
function runHasMetric(r, metric){
  return ["step", "tokens", "wall"].some(axis => curveForMetric(r, metric, axis).length);
}
function metricAvailableInView(metric){
  return viewRuns.some(r => runHasMetric(r, metric));
}

function syncGenSelector(d){
  const groups = d.groups || [];
  if (genFilter === null) genFilter = d.default_group || "all";
  // If the selected cohort disappeared (runs cleared), fall back to the server default.
  if (genFilter !== "all" && !groups.some(g => g.name === genFilter))
    genFilter = d.default_group || "all";
  const sel = document.getElementById("gensel");
  const opts = groups.map(g => `<option value="${g.name}">${g.name} (${g.n})</option>`).join("")
             + `<option value="all">all (${(d.runs||[]).length})</option>`;
  if (sel.dataset.sig !== opts){ sel.innerHTML = opts; sel.dataset.sig = opts; }  // rebuild only on change
  sel.value = genFilter;
}

function syncMetricToggle(d){
  chartMetricLabels = d.chart_metrics || {loss: "total loss"};
  const metrics = Object.keys(chartMetricLabels);
  if (!metricAvailableInView(chartMetric)){
    chartMetric = metricAvailableInView("loss")
      ? "loss"
      : (metrics.find(metricAvailableInView) || "loss");
  }
  const el = document.getElementById("mtoggle");
  const sig = metrics.map(m => `${m}:${metricLabel(m)}:${metricAvailableInView(m)}`).join("|");
  if (el.dataset.sig !== sig){
    el.innerHTML = metrics.map(m => {
      const disabled = metricAvailableInView(m) ? "" : " disabled";
      return `<button class="xbtn" data-m="${m}" title="${metricLabel(m)}"${disabled}>${metricButtonLabel(m)}</button>`;
    }).join("");
    el.dataset.sig = sig;
  }
  el.querySelectorAll(".xbtn").forEach(b => {
    b.classList.toggle("on", b.dataset.m === chartMetric);
    b.disabled = !metricAvailableInView(b.dataset.m);
  });
  document.getElementById("metric-title").textContent = metricLabel(chartMetric);
}

function render(d){
  document.getElementById("now").textContent = d.now;
  lastData = d;
  lastRuns = d.runs || [];
  // Generation selector: populate cohorts and scope the chart/forecast/comparison views.
  syncGenSelector(d);
  viewRuns = (genFilter === "all") ? lastRuns : lastRuns.filter(r => r.group === genFilter);
  syncMetricToggle(d);

  // Comparison table (head-to-head, decisive numbers) — scoped to the selected generation
  let cb = document.querySelector("#cmp-tbl tbody");
  if (!viewRuns.length){
    cb.innerHTML = `<tr><td colspan="10" class="empty">No runs in this generation.</td></tr>`;
  } else {
    cb.innerHTML = viewRuns.map(r => `<tr>
      <td><span class="dot" style="background:${r.color}"></span>${r.arm}</td>
      <td>${r.run_id}</td>
      <td class="num">${fmtParams(r.n_params)}</td>
      <td class="num">${r.latest_step==null?"-":r.latest_step}</td>
      <td class="num">${fmtTok(r.final_tokens)}</td>
      <td class="num best">${fmtLoss(r.best_loss)}</td>
      <td class="num">${fmtLoss(r.latest_loss)}</td>
      <td class="num best">${fmtLoss(r.best_val_loss)}</td>
      <td class="num">${fmtLoss(r.latest_val_loss)}</td>
      <td class="num">${fmtRho(r.spearman)}</td>
    </tr>`).join("");
  }

  // Forecast table (expected loss @250k steps, log-linear + HAC 95% CI)
  let fb = document.querySelector("#fc-tbl tbody");
  const fcRuns = viewRuns.filter(r => r.forecast);
  if (!fcRuns.length){
    fb.innerHTML = `<tr><td colspan="8" class="empty">No forecastable runs yet (need &ge;20 post-warmup points + statsmodels).</td></tr>`;
  } else {
    fb.innerHTML = fcRuns.map(r => {
      const f = r.forecast;
      return `<tr>
        <td><span class="dot" style="background:${r.color}"></span>${r.arm}</td>
        <td>${r.run_id}</td>
        <td class="num best">${f.pred.toFixed(4)}</td>
        <td class="num">[${f.ci_lo.toFixed(4)}, ${f.ci_hi.toFixed(4)}]</td>
        <td class="num">${f.slope_per_decade.toFixed(4)}</td>
        <td class="num">${f.r2.toFixed(3)}</td>
        <td class="num">${f.n}</td>
        <td class="num">${r.latest_loss==null?"-":Number(r.latest_loss).toFixed(4)}</td>
      </tr>`;
    }).join("");
  }

  // GPU
  let g = "";
  if (!d.gpu || !d.gpu.length){
    g = `<div class="gpu"><div class="k">GPU</div><div class="v muted">n/a</div></div>`;
  } else {
    for (const x of d.gpu){
      g += `<div class="gpu">
        <div class="k">${x.name}</div>
        <div class="v">${x.mem_used_gb} / ${x.mem_total_gb} GB</div>
        <div class="k">util ${x.util}% &middot; ${x.temp}&deg;C &middot; ${x.power_w} W</div>
      </div>`;
    }
  }
  document.getElementById("gpu").innerHTML = g;

  // Runs table
  let tb = document.querySelector("#runs-tbl tbody");
  if (!d.runs.length){
    tb.innerHTML = `<tr><td colspan="9" class="empty">No runs yet.</td></tr>`;
  } else {
    tb.innerHTML = d.runs.map(r => `<tr style="${r.group===genFilter||genFilter==='all'?'':'opacity:.5'}">
      <td>${r.run_id}</td>
      <td><span class="dot" style="background:${r.color}"></span>${r.arm}
          <span class="muted" style="font-size:.85em">${r.group||""}</span></td>
      <td>${r.stream || "<span class='muted'>-</span>"}</td>
      <td>${r.model}</td>
      <td class="num">${fmtParams(r.n_params)}</td>
      <td>${statusPill(r.status)}</td>
      <td class="num">${r.latest_step==null?"-":r.latest_step}</td>
      <td class="num">${fmtLoss(r.latest_loss)}</td>
      <td class="num">${fmtLoss(r.latest_val_loss)}</td>
    </tr>`).join("");
  }

  // Arms table
  document.querySelector("#arms-tbl tbody").innerHTML = d.arms.map(a => `<tr>
    <td><span class="dot" style="background:${a.color}"></span>${a.arm}</td>
    <td class="num">${a.n_runs}</td>
    <td>${statusPill(a.status)}</td>
  </tr>`).join("");

  // Envs table
  document.querySelector("#envs-tbl tbody").innerHTML = d.envs.map(e => {
    const pk = Object.entries(e.packages).map(([k,v])=>`${k} ${v}`).join("<br>");
    return `<tr><td>${e.name}${e.exists?"":" <span class='muted'>(missing)</span>"}</td>
      <td>${pk || "<span class='muted'>-</span>"}</td></tr>`;
  }).join("");

  // Data inventory
  let dt = document.querySelector("#data-tbl tbody");
  if (!d.data.length){
    dt.innerHTML = `<tr><td colspan="2" class="empty">No data dir.</td></tr>`;
  } else {
    dt.innerHTML = d.data.map(x => `<tr>
      <td>${x.name}${x.kind=="dir"?"/":""}</td><td class="num">${x.size}</td></tr>`).join("");
  }

  // Roadmap
  let rd = document.getElementById("road");
  if (!d.roadmap.length){
    rd.innerHTML = `<li class="empty">ROADMAP.md not parsed.</li>`;
  } else {
    rd.innerHTML = d.roadmap.map(r =>
      `<li value="${r.n}"><span class="t">${r.title}</span>` +
      (r.blurb?` <span class="b">&mdash; ${r.blurb}</span>`:``) + `</li>`).join("");
  }

  // Chart
  drawChart();
}

function smoothCurve(pts){  // centered moving average, window ~4% of points (min 5) -> no lag
  const n = pts.length;
  if (n < 5) return pts.map(p => ({x: p[0], y: p[1]}));
  const half = Math.floor(Math.max(5, Math.round(0.04 * n)) / 2);
  const ps = [0];
  for (let i = 0; i < n; i++) ps.push(ps[i] + pts[i][1]);
  const out = [];
  for (let i = 0; i < n; i++){
    const a = Math.max(0, i - half), b = Math.min(n - 1, i + half);
    out.push({x: pts[i][0], y: (ps[b+1] - ps[a]) / (b - a + 1)});
  }
  return out;
}
function fcLine(f, x0, x1, n){  // sample y = a + b*log10(x) so the line is correct on BOTH
  const out = [], l0 = Math.log10(x0), l1 = Math.log10(x1);   // linear and log x-axes
  for (let i = 0; i < n; i++){
    const lx = l0 + (l1 - l0) * (n === 1 ? 0 : i / (n - 1));
    out.push({x: Math.pow(10, lx), y: f.a + f.b * lx});
  }
  return out;
}
function forecastFor(r){
  const axes = r.forecast_axes || {};
  return axes[xmode] || (xmode === "step" ? r.forecast : null);
}
// Raw [[x, y], ...] for the current x-axis mode. step/tokens/wall come straight from the
// server curves; FLOPs is the 6*N*D scaling-law estimate with N = NON-EMBEDDING (body) params
// (n_params_body; token-embedding/PLE lookups are gathers, ~0 FLOPs). Using body params keeps
// the FLOPs axis apples-to-apples across arms incl. gemma-letter (full 262144 vocab, ~2.75B
// embeddings) — total params would overcount it ~2.5x. Falls back to total for older runs
// whose meta predates n_params_body (tiny-vocab arms, where body ~= total anyway). FLOPs is
// precision-INDEPENDENT (an fp8-vs-bf16 win shows on the 'wall' axis, not here).
function curveFor(r){
  return curveForMetric(r, chartMetric, xmode);
}
const X_LABEL = {step: "step", tokens: "tokens", flops: "training FLOPs (6·N·D)", wall: "wall-clock (s)"};
function yAxisTitle(){ return `${metricLabel(chartMetric)} (nats)`; }
function drawChart(){
  const xtype = (xscale === "log") ? "logarithmic" : "linear";
  let ymin = Infinity, ymax = -Infinity;
  let datasets = viewRuns
    .filter(r => curveFor(r).length)
    .map(r => {
      const raw = curveFor(r);
      let pts = smooth ? smoothCurve(raw) : raw.map(p => ({x: p[0], y: p[1]}));
      if (xtype === "logarithmic") pts = pts.filter(p => p.x > 0);  // log can't plot x=0 (step 0)
      return {
        label: r.run_id, runId: r.run_id, data: pts,
        borderColor: r.color, backgroundColor: r.color,
        borderWidth: 2, pointRadius: 0, tension: .15,
        hidden: hiddenRuns.has(r.run_id),
      };
    });
  // y-axis range EXCLUDES the first Y_MIN_STEP steps so the warmup/transient spike (e.g.
  // gemma-pretrained starts ~20 nats before its re-init I/O aligns) doesn't compress the
  // converged region. Computed from the STEP-based curve (the metric is identical across x-modes)
  // with the same smoothing that's drawn, so it's correct in both step and tokens views.
  // The curves still DRAW their early points; they simply clip off the top of the axis.
  const Y_MIN_STEP = 1000;
  for (const r of viewRuns.filter(r => !hiddenRuns.has(r.run_id))){
    const base = curveForMetric(r, chartMetric, "step");  // [[step, metric], ...]
    if (!base || !base.length) continue;
    const sm = smooth ? smoothCurve(base) : base.map(p => ({x: p[0], y: p[1]}));
    for (const p of sm){
      if (p.x >= Y_MIN_STEP){ if (p.y < ymin) ymin = p.y; if (p.y > ymax) ymax = p.y; }
    }
  }
  // Fallback: if every shown run is shorter than Y_MIN_STEP, use all points so the axis
  // isn't empty (otherwise ymin/ymax stay Infinity and the y-scale auto-fits unpredictably).
  if (!isFinite(ymin)){
    for (const r of viewRuns.filter(r => !hiddenRuns.has(r.run_id))){
      for (const p of curveForMetric(r, chartMetric, "step")){
        if (p[1] < ymin) ymin = p[1]; if (p[1] > ymax) ymax = p[1];
      }
    }
  }
  // Forecast overlays:
  //   (1) the regression line drawn through EXACTLY the points it was fit on
  //       [first_step(=warmup).. last_step] — long-dash, so you can see it does NOT
  //       run back to step 0 / the full dataset;
  //   (2) the extrapolation [last_step .. 250k] — dotted, visibly "projected";
  //   (3) a vertical HAC 95% CI error bar at 250k.
  // Each x-axis gets its own log-linear/HAC fit. The server selects the fit window by the
  // same step>warmup cutoff, but regresses against the active x-coordinate.
  if (chartMetric === "loss"){
    for (const r of viewRuns.filter(r => !hiddenRuns.has(r.run_id))){
      const f = forecastFor(r);
      if (!f || !(f.first_x > 0) || !(f.last_x > f.first_x)) continue;
      const xFirst = f.first_x, xLast = f.last_x, xTarget = f.target_x;
      if (!(xFirst > 0) || !(xLast > xFirst) || !(xTarget > xLast)) continue;
      const yAt = (x) => f.a + f.b * Math.log10(x);
      for (const yv of [f.pred, f.ci_lo, f.ci_hi, yAt(xFirst), yAt(xLast)]){
        if (yv < ymin) ymin = yv; if (yv > ymax) ymax = yv;   // keep the overlay un-clipped
      }
      datasets.push({   // (1) fit line over the fitted region
        label: `__fc__fit__${r.run_id}`, fc: true, runId: r.run_id,
        data: fcLine(f, xFirst, xLast, 40),
        borderColor: r.color, backgroundColor: r.color,
        borderWidth: 2, borderDash: [8, 4], pointRadius: 0, tension: 0,
        hidden: hiddenRuns.has(r.run_id),
      });
      datasets.push({   // (2) extrapolation region
        label: `__fc__ext__${r.run_id}`, fc: true, runId: r.run_id,
        data: fcLine(f, xLast, xTarget, 40),
        borderColor: r.color, backgroundColor: r.color,
        borderWidth: 2, borderDash: [2, 4], pointRadius: 0, tension: 0,
        hidden: hiddenRuns.has(r.run_id),
      });
      datasets.push({   // (3) vertical 95% CI bar at the target x, with end-caps
        label: `__fc__ci__${r.run_id}`, fc: true, runId: r.run_id,
        data: [{x: xTarget, y: f.ci_lo}, {x: xTarget, y: f.ci_hi}],
        borderColor: r.color, backgroundColor: r.color,
        borderWidth: 2, pointRadius: 3, pointStyle: "line", showLine: true, tension: 0,
        hidden: hiddenRuns.has(r.run_id),
      });
    }
  }
  const noruns = document.getElementById("noruns");
  noruns.innerHTML = viewRuns.length
    ? `No ${metricLabel(chartMetric)} curves in this generation.`
    : `No runs yet. Drop <code>runs/&lt;run_id&gt;/meta.json</code> + <code>metrics.jsonl</code> to populate.`;
  noruns.style.display = datasets.length ? "none" : "block";
  // Pin y to the post-warmup data range (step >= Y_MIN_STEP, computed above independent of the
  // log x>0 filter and x-mode) so toggling step/tokens or linear/log never rescales the loss
  // axis, and the early spike never compresses it.
  const pad = (isFinite(ymax - ymin) && ymax > ymin) ? (ymax - ymin) * 0.05 : 0.1;
  const ylo = isFinite(ymin) ? ymin - pad : undefined;
  const yhi = isFinite(ymax) ? ymax + pad : undefined;
  // Start the x-axis at step 500 in STEP mode (skip the early warmup region on the x-axis).
  // Other axes (tokens/FLOPs/wall) auto-fit: a fixed min would leave empty decades on a log
  // scale where the data starts large. undefined => Chart.js auto-min.
  const xmin = (xmode === "step") ? 500 : undefined;
  if (!chart){
    chart = new Chart(document.getElementById("chart"), {
      type: "line",
      data: { datasets },
      options: {
        animation: false, maintainAspectRatio: false,
        scales: {
          x: { type: xtype, min: xmin, title:{display:true,text:(X_LABEL[xmode]||xmode),color:"#9aa3b2"},
               ticks:{color:"#9aa3b2", callback: fmtXTick}, grid:{color:"#23272f"} },
          y: { type:"linear", min: ylo, max: yhi,
               title:{display:true,text:yAxisTitle(),color:"#9aa3b2"},
               ticks:{color:"#9aa3b2"}, grid:{color:"#23272f"} }
        },
        plugins: {
          legend: {
            labels: { color:"#e6e8ee",
              filter: (item) => !String(item.text).startsWith("__fc__") },
            onClick: (_e, item, legend) => {
              const c = legend.chart;
              const ds = c.data.datasets[item.datasetIndex];
              if (!ds || !ds.runId) return;
              if (hiddenRuns.has(ds.runId)) hiddenRuns.delete(ds.runId);
              else hiddenRuns.add(ds.runId);
              drawChart();  // rebuild axes from the now-visible runs, and persist state
            }
          },
          tooltip: {
            callbacks: {
              title: (items) => {
                if (!items.length) return "";
                return `${X_LABEL[xmode] || xmode}: ${fmtX(items[0].parsed.x)}`;
              },
              label: (ctx) => {
                const ds = ctx.dataset || {};
                const name = ds.fc ? ds.runId : ds.label;
                return `${name}: ${metricLabel(chartMetric)} ${fmtLoss(ctx.parsed.y)}`;
              }
            }
          }
        }
      }
    });
  } else {
    chart.data.datasets = datasets;
    chart.options.scales.x.title.text = (X_LABEL[xmode] || xmode);
    chart.options.scales.x.type = xtype;
    chart.options.scales.x.min = xmin;
    chart.options.scales.y.min = ylo;
    chart.options.scales.y.max = yhi;
    chart.options.scales.y.title.text = yAxisTitle();
    chart.update();
  }
}

// chart toggles: x-axis (step/tokens), y-axis (linear/log), smoothing (on/off)
document.addEventListener("click", (e) => {
  const b = e.target.closest(".xbtn");
  if (!b) return;
  if (b.disabled) return;
  if (b.dataset.m !== undefined) chartMetric = b.dataset.m;
  else if (b.dataset.x !== undefined) xmode = b.dataset.x;
  else if (b.dataset.xs !== undefined) xscale = b.dataset.xs;
  else if (b.dataset.s !== undefined) smooth = (b.dataset.s === "on");
  else return;
  // toggle the 'on' class only within this button's own group
  b.parentElement.querySelectorAll(".xbtn").forEach(x => x.classList.toggle("on", x === b));
  document.getElementById("metric-title").textContent = metricLabel(chartMetric);
  drawChart();
});

// generation cohort selector: re-render from cached payload (no refetch) on change
document.getElementById("gensel").addEventListener("change", (e) => {
  genFilter = e.target.value;
  if (lastData) render(lastData);
});

async function tick(){
  try {
    const r = await fetch("/data");
    render(await r.json());
  } catch(e){ /* keep last render */ }
}
tick();
setInterval(tick, 10000);
</script>
</body></html>
"""


DISTILL_PAGE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>distillation dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4"></script>
<style>
  :root { --bg:#101216; --card:#1a1d24; --line:#262b35; --fg:#e6e8ee; --mut:#9aa3b2; --acc:#4ea1ff; }
  * { box-sizing: border-box; }
  body { font-family: system-ui, -apple-system, sans-serif; background: var(--bg);
         color: var(--fg); margin: 0; padding: 1.5em 2em 3em; }
  h1 { font-size: 1.35em; font-weight: 650; margin: 0 0 .15em; }
  h2 { font-size: 1.0em; font-weight: 600; margin: 1.6em 0 .6em; }
  a { color: var(--acc); text-decoration: none; }
  .sub { color: var(--mut); font-size: .82em; margin-bottom: 1em; }
  .card { background: var(--card); border: 1px solid var(--line); border-radius: 10px;
          padding: 1em 1.2em; margin-top: 1.2em; }
  table { width: 100%; border-collapse: collapse; font-size: .85em; }
  th, td { text-align: left; padding: .4em .6em; border-bottom: 1px solid var(--line); }
  th { color: var(--mut); font-weight: 600; }
  td.num { font-variant-numeric: tabular-nums; text-align: right; }
  .dot { display:inline-block; width:.7em; height:.7em; border-radius:2px; margin-right:.45em;
         vertical-align:middle; }
  .gpucards { display:flex; gap:1em; flex-wrap:wrap; }
  .gpu { background: var(--card); border:1px solid var(--line); border-radius:10px;
         padding:.7em 1em; min-width:150px; }
  .gpu .k { color: var(--mut); font-size:.75em; }
  .gpu .v { font-size:1.15em; font-weight:650; font-variant-numeric: tabular-nums; }
  #chartwrap { position: relative; height: 420px; }
  .xbtn { background:#222732; color:#9aa3b2; border:1px solid var(--line); padding:.12em .6em;
          font-size:.8em; cursor:pointer; }
  .xbtn:first-child { border-radius:5px 0 0 5px; }
  .xbtn:last-child { border-radius:0 5px 5px 0; border-left:none; }
  .xbtn.on { background:#1e3050; color:#7fb6ff; }
  .empty { color: var(--mut); font-style: italic; padding: .6em 0; }
  .muted { color: var(--mut); }
  .gensel { background:#222732; color:#7fb6ff; border:1px solid var(--line); border-radius:5px;
            padding:.12em .5em; font-size:.8em; cursor:pointer; font-family:inherit; max-width:34em; }
  .legend { color: var(--mut); font-size:.8em; margin-top:.5em; line-height:1.6; }
  .swatch { display:inline-block; width:2.2em; height:0; border-top-width:3px;
            border-top-style:solid; vertical-align:middle; margin:0 .3em 0 .9em; }
</style></head>
<body>
  <h1>distillation &middot; ESMC-6B &rarr; student</h1>
  <div class="sub"><a href="/">&larr; main dashboard</a> &nbsp;&middot;&nbsp;
     train (solid) vs val (dashed), with the <b>starting model</b> and <b>teacher</b> losses as
     dotted reference lines. Auto-refresh 10s. Updated <span id="now">…</span>.</div>

  <div class="gpucards" id="gpu"></div>

  <div class="card">
    <h2 style="margin-top:.2em;">Loss &mdash; <span id="metric-title">overall loss</span>
      <span class="muted" style="font-weight:400;font-size:.7em;">metric</span>
      <span id="mtoggle"></span>
      <span class="muted" style="font-weight:400;font-size:.7em;">&nbsp; vs</span>
      <span id="xtoggle">
        <button class="xbtn on" data-x="step">step</button><button class="xbtn" data-x="tokens">tokens</button><button class="xbtn" data-x="wall">wall</button>
      </span>
      <span class="muted" style="font-weight:400;font-size:.7em;">&nbsp; smooth</span>
      <span id="stoggle">
        <button class="xbtn on" data-s="on">on</button><button class="xbtn" data-s="off">off</button>
      </span>
      <span class="muted" style="font-weight:400;font-size:.7em;">&nbsp; run</span>
      <select id="runsel" class="gensel"></select>
      <button class="xbtn" id="allbtn" style="border-radius:5px;margin-left:.4em;"></button>
    </h2>
    <div id="chartwrap"><canvas id="chart"></canvas></div>
    <div id="noruns" class="empty" style="display:none;"></div>
    <div class="legend">
      <span class="swatch" style="border-top-style:solid;border-color:#9aa3b2"></span>train
      <span class="swatch" style="border-top-style:dashed;border-color:#9aa3b2"></span>val
      <span class="swatch" style="border-top-style:dotted;border-color:#9aa3b2"></span>starting model
      <span class="swatch" style="border-top-style:dotted;border-color:#f2c14e"></span>teacher (ESMC-6B)
      <span class="muted">&nbsp;— click a run in the legend to toggle it.</span>
    </div>
    <div style="margin-top:1em;border-top:1px solid var(--line);padding-top:.6em;">
      <span class="muted" style="font-size:.8em;">learning rate &middot; shares the x-axis above</span>
      <div id="lrwrap" style="position:relative;height:150px;"><canvas id="lrchart"></canvas></div>
    </div>
  </div>

  <div class="card">
    <h2 style="margin-top:.2em;">Runs &mdash; distance to teacher</h2>
    <table id="tbl"><thead><tr>
      <th>run</th><th class="num">params</th><th class="num">step</th>
      <th class="num">start</th><th class="num">teacher</th>
      <th class="num">best val</th><th class="num">latest val</th>
      <th class="num">val &minus; teacher</th><th>status</th>
    </tr></thead><tbody></tbody></table>
    <div class="sub" id="baseline-note" style="margin-top:.6em;"></div>
  </div>

<script>
let chart = null;
let lastData = null;
let xmode = "step";       // step | tokens | wall
let smooth = true;
let metric = "overall";   // overall | mlm | kl
let metricDefs = {};
let hiddenRuns = new Set();
let runFilter = null;     // selected run_id, or "all"; null => auto-pick a single run
let showAll = false;      // include LR-finder/sweep/smoke experiments in the selector
const TEACHER_COLOR = "#f2c14e";

// By default the page is about the full-scale production run(s) only — the LR finders, batch
// sweeps and smokes are hidden unless "show experiments" is on. Fall back to all runs if nothing
// is tagged production (e.g. before any full-scale run exists).
function selectableRuns(allRuns){
  if (showAll) return allRuns;
  const prod = allRuns.filter(r => r.production);
  return prod.length ? prod : allRuns;
}
// Default to a SINGLE run so the start/teacher reference lines are legible and the y-axis isn't
// crushed by other runs. Prefer one with baselines computed, newest first.
function pickDefaultRun(runs){
  if (!runs.length) return "all";
  const withBase = runs.find(r => r.baselines);
  return (withBase || runs[0]).run_id;
}
function syncRunSelector(allRuns){
  const runs = selectableRuns(allRuns);
  if (runFilter === null) runFilter = pickDefaultRun(runs);
  if (runFilter !== "all" && !runs.some(r => r.run_id === runFilter))
    runFilter = pickDefaultRun(runs);
  const sel = document.getElementById("runsel");
  const opts = runs.map(r =>
      `<option value="${r.run_id}">${r.run_id}${r.baselines?" ★":""}</option>`).join("")
    + (runs.length > 1 ? `<option value="all">all shown (${runs.length})</option>` : "");
  if (sel.dataset.sig !== opts){ sel.innerHTML = opts; sel.dataset.sig = opts; }
  sel.value = runFilter;
  const nExp = allRuns.length - allRuns.filter(r => r.production).length;
  const btn = document.getElementById("allbtn");
  btn.textContent = showAll ? `production only` : `+ experiments (${nExp})`;
  btn.classList.toggle("on", showAll);
}

function fmtLoss(x){ return (x==null) ? "-" : Number(x).toFixed(4); }
function fmtParams(n){
  if (n == null) return "-";
  if (n >= 1e9) return (n/1e9).toFixed(2)+"B";
  if (n >= 1e6) return (n/1e6).toFixed(1)+"M";
  return ""+n;
}
function fmtX(v){
  if (xmode === "tokens"){ return (v>=1e9)?(v/1e9).toFixed(2)+"e9":Number(v).toExponential(2); }
  if (xmode === "wall"){ return (v>=3600)?(v/3600).toFixed(1)+"h":(v>=60)?(v/60).toFixed(0)+"m":v.toFixed(0)+"s"; }
  return v;
}
function metaDef(){ return metricDefs[metric] || {label:"loss", train:"loss", val:"val_loss", baseline_key:"loss"}; }
function curveOf(r, field){
  const curves = ((r.metric_curves || {})[field]) || {};
  if (xmode === "tokens") return curves.tokens || [];
  if (xmode === "wall") return curves.wall || [];
  return curves.step || [];
}
function smoothCurve(pts){
  const n = pts.length;
  if (n < 5) return pts.map(p => ({x:p[0], y:p[1]}));
  const half = Math.floor(Math.max(5, Math.round(0.04*n)) / 2);
  const ps = [0];
  for (let i=0;i<n;i++) ps.push(ps[i]+pts[i][1]);
  const out = [];
  for (let i=0;i<n;i++){
    const a = Math.max(0,i-half), b = Math.min(n-1,i+half);
    out.push({x:pts[i][0], y:(ps[b+1]-ps[a])/(b-a+1)});
  }
  return out;
}
function baselineVal(r, which){
  const b = r.baselines || {};
  const comp = b[which];
  if (!comp) return null;
  const v = comp[metaDef().baseline_key];
  return (typeof v === "number" && isFinite(v)) ? v : null;
}

function render(d){
  lastData = d;
  metricDefs = d.metrics || {};
  document.getElementById("now").textContent = d.now;
  // metric toggle
  const el = document.getElementById("mtoggle");
  const sig = Object.keys(metricDefs).join("|");
  if (el.dataset.sig !== sig){
    el.innerHTML = Object.entries(metricDefs).map(([k,m]) =>
      `<button class="xbtn${k===metric?' on':''}" data-m="${k}">${m.label}</button>`).join("");
    el.dataset.sig = sig;
  }
  el.querySelectorAll(".xbtn").forEach(b => b.classList.toggle("on", b.dataset.m === metric));
  document.getElementById("metric-title").textContent = metaDef().label;
  // gpu
  let g = "";
  for (const x of (d.gpu||[])){
    g += `<div class="gpu"><div class="k">${x.name}</div>
      <div class="v">${x.mem_used_gb} / ${x.mem_total_gb} GB</div>
      <div class="k">util ${x.util}% &middot; ${x.temp}&deg;C &middot; ${x.power_w} W</div></div>`;
  }
  document.getElementById("gpu").innerHTML = g || `<div class="gpu"><div class="k">GPU</div><div class="v muted">n/a</div></div>`;
  const allRuns = d.runs || [];
  syncRunSelector(allRuns);
  const pool = selectableRuns(allRuns);
  const runs = (runFilter === "all") ? pool : pool.filter(r => r.run_id === runFilter);
  drawTable(runs);
  drawChart(runs);
  drawLrChart(runs);
}

function drawTable(runs){
  const tb = document.querySelector("#tbl tbody");
  if (!runs.length){ tb.innerHTML = `<tr><td colspan="9" class="empty">No distill runs.</td></tr>`; return; }
  tb.innerHTML = runs.map(r => {
    const teacher = baselineVal(r, "teacher");
    const gap = (r.latest_val_loss!=null && teacher!=null) ? (r.latest_val_loss-teacher) : null;
    return `<tr style="${hiddenRuns.has(r.run_id)?'opacity:.45':''}">
      <td><span class="dot" style="background:${r.color}"></span>${r.run_id}</td>
      <td class="num">${fmtParams(r.n_params)}</td>
      <td class="num">${r.latest_step==null?"-":r.latest_step}</td>
      <td class="num">${fmtLoss(baselineVal(r,"start"))}</td>
      <td class="num">${fmtLoss(teacher)}</td>
      <td class="num">${fmtLoss(r.best_val_loss)}</td>
      <td class="num">${fmtLoss(r.latest_val_loss)}</td>
      <td class="num">${gap==null?"-":(gap>=0?"+":"")+gap.toFixed(4)}</td>
      <td>${r.status}</td>
    </tr>`;
  }).join("");
  const anyB = runs.some(r => r.baselines);
  document.getElementById("baseline-note").innerHTML = anyB
    ? `Reference lines: <b>teacher</b> = ESMC-6B's own value on the val cache (MLM CE floor; self-KL=0 so the overall floor is hard_ce_weight&middot;CE). <b>start</b> = the init checkpoint evaluated exactly on the val cache. "val &minus; teacher" is how far the student still is from the teacher.`
    : `<span class="muted">No baselines computed yet. Run <code>python tools/distill_baselines.py runs/&lt;run_id&gt; --start</code> to populate the dotted reference lines.</span>`;
}

function refLine(label, color, val, dash, x0, x1){
  return { label, refLine:true, data:[{x:x0,y:val},{x:x1,y:val}],
           borderColor:color, backgroundColor:color, borderWidth:1.5, borderDash:dash,
           pointRadius:0, tension:0 };
}
function drawChart(runs){
  const def = metaDef();
  let ymin = Infinity, ymax = -Infinity, x0 = Infinity, x1 = -Infinity;
  const datasets = [];
  for (const r of runs){
    if (hiddenRuns.has(r.run_id)) continue;
    const trainRaw = curveOf(r, def.train), valRaw = curveOf(r, def.val);
    for (const raw of [trainRaw, valRaw]) for (const p of raw){
      if (p[0] < x0) x0 = p[0]; if (p[0] > x1) x1 = p[0];
    }
  }
  if (!isFinite(x0)){ x0 = 0; x1 = 1; }
  for (const r of runs){
    const hidden = hiddenRuns.has(r.run_id);
    const trainRaw = curveOf(r, def.train), valRaw = curveOf(r, def.val);
    if (trainRaw.length){
      const pts = smooth ? smoothCurve(trainRaw) : trainRaw.map(p=>({x:p[0],y:p[1]}));
      datasets.push({label:`${r.run_id} · train`, runId:r.run_id, data:pts,
        borderColor:r.color, backgroundColor:r.color, borderWidth:2, pointRadius:0, tension:.15, hidden});
      if (!hidden) for (const p of pts){ if (p.x>=Math.max(x0,500)){ if(p.y<ymin)ymin=p.y; if(p.y>ymax)ymax=p.y; } }
    }
    if (valRaw.length){
      const pts = smooth ? smoothCurve(valRaw) : valRaw.map(p=>({x:p[0],y:p[1]}));
      datasets.push({label:`${r.run_id} · val`, runId:r.run_id, data:pts,
        borderColor:r.color, backgroundColor:r.color, borderWidth:2, borderDash:[6,3],
        pointRadius:0, tension:.15, hidden});
      if (!hidden) for (const p of pts){ if (p.x>=Math.max(x0,500)){ if(p.y<ymin)ymin=p.y; if(p.y>ymax)ymax=p.y; } }
    }
    // per-run starting-model reference line
    if (!hidden){
      const sv = baselineVal(r, "start");
      if (sv != null){ datasets.push(refLine(`${r.run_id} · start`, r.color, sv, [2,3], x0, x1));
        if (sv<ymin) ymin=sv; if (sv>ymax) ymax=sv; }
    }
  }
  // single teacher reference line (shared across runs; same teacher + val cache)
  let teacher = null;
  for (const r of runs){ if (hiddenRuns.has(r.run_id)) continue; const t = baselineVal(r,"teacher"); if (t!=null){ teacher = t; break; } }
  if (teacher != null){ datasets.push(refLine("teacher (ESMC-6B)", TEACHER_COLOR, teacher, [2,3], x0, x1));
    if (teacher<ymin) ymin=teacher; if (teacher>ymax) ymax=teacher; }

  const noruns = document.getElementById("noruns");
  noruns.style.display = datasets.length ? "none" : "block";
  noruns.textContent = "No curves for this metric yet.";

  const pad = (isFinite(ymax-ymin) && ymax>ymin) ? (ymax-ymin)*0.06 : 0.1;
  const ylo = isFinite(ymin)?ymin-pad:undefined, yhi = isFinite(ymax)?ymax+pad:undefined;
  const xmin = (xmode === "step") ? 0 : undefined;
  const X_LABEL = {step:"step", tokens:"tokens", wall:"wall-clock (s)"};
  if (!chart){
    chart = new Chart(document.getElementById("chart"), {
      type:"line", data:{datasets},
      options:{ animation:false, maintainAspectRatio:false,
        scales:{
          x:{ type:"linear", min:xmin, title:{display:true,text:X_LABEL[xmode],color:"#9aa3b2"},
              ticks:{color:"#9aa3b2", callback:fmtX}, grid:{color:"#23272f"} },
          y:{ type:"linear", min:ylo, max:yhi, title:{display:true,text:def.label+" (nats)",color:"#9aa3b2"},
              ticks:{color:"#9aa3b2"}, grid:{color:"#23272f"} }
        },
        plugins:{
          legend:{ labels:{ color:"#e6e8ee", filter:(it)=>!String(it.text).includes("· start") && !String(it.text).includes("teacher (") },
            onClick:(_e,item,legend)=>{ const ds=legend.chart.data.datasets[item.datasetIndex];
              if(!ds||!ds.runId) return;
              if(hiddenRuns.has(ds.runId)) hiddenRuns.delete(ds.runId); else hiddenRuns.add(ds.runId);
              render(lastData); } },
          tooltip:{ callbacks:{
            title:(items)=> items.length?`${X_LABEL[xmode]}: ${fmtX(items[0].parsed.x)}`:"",
            label:(ctx)=>`${ctx.dataset.label}: ${fmtLoss(ctx.parsed.y)}` } }
        }
      }
    });
  } else {
    chart.data.datasets = datasets;
    chart.options.scales.x.title.text = X_LABEL[xmode];
    chart.options.scales.x.min = xmin;
    chart.options.scales.y.min = ylo; chart.options.scales.y.max = yhi;
    chart.options.scales.y.title.text = def.label + " (nats)";
    chart.update();
  }
}

let lrChart = null;
function lrCurveOf(r){
  const c = r.lr_curves || {};
  if (xmode === "tokens") return c.tokens || [];
  if (xmode === "wall") return c.wall || [];
  return c.step || [];
}
function drawLrChart(runs){
  const X_LABEL = {step:"step", tokens:"tokens", wall:"wall-clock (s)"};
  const datasets = [];
  for (const r of runs){
    const raw = lrCurveOf(r);
    if (!raw.length) continue;
    datasets.push({label:r.run_id, runId:r.run_id, data:raw.map(p=>({x:p[0],y:p[1]})),
      borderColor:r.color, backgroundColor:r.color, borderWidth:2, pointRadius:0, tension:.1,
      hidden:hiddenRuns.has(r.run_id)});
  }
  const xmin = (xmode === "step") ? 0 : undefined;
  const expFmt = (v)=>Number(v).toExponential(1);
  if (!lrChart){
    lrChart = new Chart(document.getElementById("lrchart"), {
      type:"line", data:{datasets},
      options:{ animation:false, maintainAspectRatio:false,
        scales:{
          x:{ type:"linear", min:xmin, title:{display:true,text:X_LABEL[xmode],color:"#9aa3b2"},
              ticks:{color:"#9aa3b2", callback:fmtX}, grid:{color:"#23272f"} },
          y:{ type:"linear", title:{display:true,text:"learning rate",color:"#9aa3b2"},
              ticks:{color:"#9aa3b2", callback:expFmt}, grid:{color:"#23272f"} }
        },
        plugins:{ legend:{display:false},
          tooltip:{ callbacks:{
            title:(items)=> items.length?`${X_LABEL[xmode]}: ${fmtX(items[0].parsed.x)}`:"",
            label:(ctx)=>`${ctx.dataset.label}: lr ${Number(ctx.parsed.y).toExponential(2)}` } }
        }
      }
    });
  } else {
    lrChart.data.datasets = datasets;
    lrChart.options.scales.x.title.text = X_LABEL[xmode];
    lrChart.options.scales.x.min = xmin;
    lrChart.update();
  }
}

document.addEventListener("click",(e)=>{
  const b = e.target.closest(".xbtn"); if(!b) return;
  if (b.dataset.m!==undefined) metric=b.dataset.m;
  else if (b.dataset.x!==undefined) xmode=b.dataset.x;
  else if (b.dataset.s!==undefined) smooth=(b.dataset.s==="on");
  else return;
  b.parentElement.querySelectorAll(".xbtn").forEach(x=>x.classList.toggle("on",x===b));
  if (lastData) render(lastData);
});

document.getElementById("runsel").addEventListener("change",(e)=>{
  runFilter = e.target.value;
  if (lastData) render(lastData);
});
document.getElementById("allbtn").addEventListener("click",()=>{
  showAll = !showAll;
  runFilter = null;   // re-pick a sensible default within the new pool
  if (lastData) render(lastData);
});

async function tick(){
  try { const r = await fetch("/distill_data"); render(await r.json()); }
  catch(e){ /* keep last */ }
}
tick();
setInterval(tick, 10000);
</script>
</body></html>
"""


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT, debug=False, threaded=True)
