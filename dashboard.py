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
import json
import math
import os
import re
import subprocess
import time

from flask import Flask, jsonify, render_template_string

REPO = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(REPO, "runs")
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

app = Flask(__name__)


# ----------------------------------------------------------------------------
# Training runs
# ----------------------------------------------------------------------------
def _read_metrics(path):
    """Return list of metric dicts from a metrics.jsonl (tolerant of bad lines)."""
    rows = []
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        pass
    return rows


def loglinear_forecast(steps, losses, warmup=0, target=250000, alpha=0.05):
    """Expected loss at ``target`` steps from a log-linear fit  loss = a + b*log10(step),
    fit on step>warmup with HAC (Newey-West) standard errors robust to the autocorrelated
    training-loss residuals (statsmodels — not hand-rolled). Returns a dict with the point
    estimate + 95% mean-prediction CI, or None if statsmodels is missing / too few points.

    The CI is the SAMPLING uncertainty of the extrapolation *conditional on the log-linear
    trend holding to* ``target`` (HAC-honest about autocorrelation); it does NOT include
    model-misspecification risk (the curve must eventually bend toward an irreducible floor),
    so far extrapolations read optimistic. log-linear is the alpha->0 limit of the power law
    E + A*step^-alpha — the only parametrization this pre-asymptotic window can identify.
    """
    try:
        import numpy as np
        import statsmodels.api as sm
    except Exception:
        return None
    x = np.asarray(steps, dtype=float)
    y = np.asarray(losses, dtype=float)
    keep = (x > max(warmup, 0)) & np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if len(x) < 20 or x.max() <= 0 or np.ptp(x) == 0:
        return None
    try:
        X = sm.add_constant(np.log10(x))
        maxlags = max(1, int(round(len(x) ** 0.25)))   # Newey-West rule-of-thumb bandwidth
        res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
        pr = res.get_prediction([[1.0, np.log10(target)]])
        ci = pr.conf_int(alpha=alpha)[0]               # HAC-aware mean-prediction CI
        out = {
            "a": float(res.params[0]), "b": float(res.params[1]),
            "slope_per_decade": float(res.params[1]),
            "r2": float(res.rsquared), "n": int(len(x)),
            "warmup": int(max(warmup, 0)), "target_step": int(target),
            "pred": float(pr.predicted_mean[0]),
            "ci_lo": float(ci[0]), "ci_hi": float(ci[1]),
            # span of the FITTED region, so the client can draw the regression line through
            # exactly the points it was fit on (step>warmup) and the extrapolation beyond it.
            "first_step": float(x.min()), "last_step": float(x.max()),
            "last_loss": float(y[-1]),
        }
        # Degenerate input (e.g. constant loss -> R^2 = 0/0, or a singular HAC cov) yields
        # NaN/Inf, which would serialize to invalid JSON and FREEZE the dashboard refresh
        # (same failure mode the spearman guard avoids). Drop the forecast if any value is
        # non-finite rather than emit a poisoned payload.
        if not all(math.isfinite(out[k]) for k in
                   ("a", "b", "r2", "pred", "ci_lo", "ci_hi", "first_step", "last_step")):
            return None
        return out
    except Exception:
        return None


def load_runs():
    runs = []
    try:
        entries = sorted(os.listdir(RUNS_DIR))
    except FileNotFoundError:
        return runs
    for run_id in entries:
        run_path = os.path.join(RUNS_DIR, run_id)
        if not os.path.isdir(run_path):
            continue
        meta_path = os.path.join(run_path, "meta.json")
        meta = {}
        try:
            with open(meta_path) as f:
                meta = json.load(f)
        except (OSError, json.JSONDecodeError):
            # No / broken meta.json — still surface the dir, but skip if truly empty.
            pass

        metrics = _read_metrics(os.path.join(run_path, "metrics.jsonl"))
        # Downsample the curve so the payload stays light on long runs.
        stride = max(1, len(metrics) // 1500)
        sampled = metrics[::stride]

        def _ok(m, k):
            return isinstance(m.get(k), (int, float))

        curve = [[m.get("step"), m.get("loss")] for m in sampled if _ok(m, "step") and _ok(m, "loss")]
        curve_tok = [[m.get("tokens"), m.get("loss")] for m in sampled if _ok(m, "tokens") and _ok(m, "loss")]
        # wall-clock curve (seconds): the axis where a throughput win (e.g. fp8) actually shows,
        # since 6ND FLOPs are precision-independent. Client derives the FLOPs axis from curve_tok.
        curve_wall = [[m.get("wall_s"), m.get("loss")] for m in sampled if _ok(m, "wall_s") and _ok(m, "loss")]
        latest = metrics[-1] if metrics else {}
        losses = [m["loss"] for m in metrics if isinstance(m.get("loss"), (int, float))]
        best_loss = min(losses) if losses else None

        # Log-linear forecast of expected loss @250k steps (HAC 95% CI). Fit on the FULL
        # (un-downsampled) curve, step>warmup, so the noise/autocorrelation model is honest.
        fc_pairs = [(m["step"], m["loss"]) for m in metrics
                    if isinstance(m.get("step"), (int, float))
                    and isinstance(m.get("loss"), (int, float))]
        warmup = (meta.get("config") or {}).get("warmup", 0) or 0
        forecast = (loglinear_forecast([p[0] for p in fc_pairs], [p[1] for p in fc_pairs],
                                       warmup=warmup) if fc_pairs else None)

        # Optional eval result written by src/eval_proteingym.py
        spearman = None
        try:
            with open(os.path.join(run_path, "proteingym.json")) as f:
                val = json.load(f).get("mean_spearman")
            if isinstance(val, (int, float)) and math.isfinite(val):
                spearman = val  # guard against NaN -> invalid JSON -> dashboard stops updating
        except (OSError, json.JSONDecodeError):
            pass

        # Staleness: a "running" run whose metrics.jsonl hasn't been written in >120s was
        # killed/crashed but never updated its status -> mark "stale" so it stops
        # masquerading as a live run.
        meta_status = meta.get("status", "unknown")
        try:
            fresh = (time.time() - os.path.getmtime(os.path.join(run_path, "metrics.jsonl"))) < 120
        except OSError:
            fresh = False
        status = "stale" if (meta_status == "running" and not fresh) else meta_status

        arm = meta.get("arm", "unknown")
        runs.append({
            "run_id": meta.get("run_id", run_id),
            "arm": arm,
            "model": meta.get("model", "-"),
            "n_params": meta.get("n_params"),
            "n_params_body": meta.get("n_params_body"),  # non-embedding N for the FLOPs axis
            "status": status,
            "data": meta.get("data", "-"),
            "color": ARM_COLORS.get(arm, DEFAULT_COLOR),
            "latest_step": latest.get("step"),
            "latest_loss": latest.get("loss"),
            "best_loss": best_loss,
            "final_tokens": latest.get("tokens"),
            "final_wall_s": latest.get("wall_s"),
            "spearman": spearman,
            "n_metrics": len(metrics),
            "curve": curve,
            "curve_tok": curve_tok,
            "curve_wall": curve_wall,
            "forecast": forecast,
        })
    # Hide tiny smoke/validation runs (9M-55M) and aborted run-checks; show only the real
    # >=0.5B comparison runs that actually trained (>=1000 steps) plus anything live now.
    # A run that was deliberately STOPPED (or crashed -> "stale") but logged real training is
    # still valid comparison data, so terminal statuses are kept when they have >=1000 steps;
    # only running runs are shown regardless of step count.
    MIN_PARAMS = 5e8
    TERMINAL_SHOWN = ("done", "stopped", "stale")
    runs = [r for r in runs
            if (r.get("n_params") or 0) >= MIN_PARAMS
            and (r.get("status") == "running"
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
def build_data():
    runs = load_runs()
    return {
        "runs": runs,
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
  .best { color:#7fb6ff; font-weight:600; }
</style></head>
<body>
  <h1>protein-LM &middot; research dashboard</h1>
  <div class="sub">ESMC vs Gemma-scratch vs Gemma-pretrained &mdash; matched-param MLM study.
     Auto-refresh 10s. Updated <span id="now">…</span>.</div>

  <div class="gpucards" id="gpu"></div>

  <div class="grid" style="margin-top:1.4em;">
    <div class="card full">
      <h2 style="margin-top:.2em;">Training runs &mdash; loss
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
        </span></h2>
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
        <th class="num">latest loss</th>
      </tr></thead><tbody></tbody></table>
      <div class="sub" style="margin-top:.6em;">Loss &asymp; a + b&middot;log&#8321;&#8320;(step). The error bars are the
        <em>sampling</em> uncertainty of the extrapolation assuming the log-linear trend holds to 250k
        (HAC-robust to autocorrelation, via statsmodels); they do <em>not</em> capture the risk that the curve
        bends toward an irreducible floor, so far extrapolations read optimistic. 250k &asymp; 0.5 decade past
        current data. Shown on the chart (step mode) as a dashed extrapolation + a vertical 95% bar at 250k.</div>
    </div>

    <div class="card full">
      <h2 style="margin-top:.2em;">Run comparison</h2>
      <table id="cmp-tbl"><thead><tr>
        <th>arm</th><th>run</th><th class="num">params</th><th class="num">step</th>
        <th class="num">tokens</th><th class="num">best loss</th><th class="num">final loss</th>
        <th class="num">ProteinGym &rho;</th>
      </tr></thead><tbody></tbody></table>
      <div class="sub" style="margin-top:.6em;">A <em>fair</em> comparison needs matched params + equal
        token budget &mdash; current smoke runs differ in size, so treat this as a wiring check, not a result.
        Toggle the chart to <em>tokens</em> for a fairer x-axis across differing batch sizes.</div>
    </div>

    <div class="card full">
      <h2 style="margin-top:.2em;">Runs</h2>
      <table id="runs-tbl"><thead><tr>
        <th>run_id</th><th>arm</th><th>model</th><th class="num">n_params</th>
        <th>status</th><th class="num">step</th><th class="num">loss</th>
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
  if (n >= 1e9) return (n/1e9).toFixed(2)+"B";
  if (n >= 1e6) return (n/1e6).toFixed(1)+"M";
  if (n >= 1e3) return (n/1e3).toFixed(1)+"K";
  return ""+n;
}
function fmtRho(x){ return (x==null) ? "<span class='muted'>—</span>" : Number(x).toFixed(3); }
function humanFlops(v){  // 4.45e18 -> "4.5E" (EFLOP); keeps axis labels short
  if (!isFinite(v) || v <= 0) return v;
  for (const [s, p] of [[1e18,"E"],[1e15,"P"],[1e12,"T"],[1e9,"G"],[1e6,"M"]]){
    if (v >= s) return (v/s).toFixed(1) + p;
  }
  return "" + v;
}
function humanTime(v){  // seconds -> "11.3h" / "12m"
  if (!isFinite(v)) return v;
  if (v >= 3600) return (v/3600).toFixed(1) + "h";
  if (v >= 60) return (v/60).toFixed(0) + "m";
  return v.toFixed(0) + "s";
}
function fmtXTick(v){ return xmode === "flops" ? humanFlops(v) : xmode === "wall" ? humanTime(v) : v; }

let lastRuns = [];
let xmode = "step";   // "step" | "tokens" | "flops" | "wall"
let xscale = "linear"; // x-axis scale: "linear" | "log" (log reveals the power-law tail)
let smooth = true;     // centered moving-average smoothing: denoise without lag

function render(d){
  document.getElementById("now").textContent = d.now;
  lastRuns = d.runs || [];

  // Comparison table (head-to-head, decisive numbers)
  let cb = document.querySelector("#cmp-tbl tbody");
  if (!lastRuns.length){
    cb.innerHTML = `<tr><td colspan="8" class="empty">No runs yet.</td></tr>`;
  } else {
    cb.innerHTML = lastRuns.map(r => `<tr>
      <td><span class="dot" style="background:${r.color}"></span>${r.arm}</td>
      <td>${r.run_id}</td>
      <td class="num">${fmtParams(r.n_params)}</td>
      <td class="num">${r.latest_step==null?"-":r.latest_step}</td>
      <td class="num">${fmtTok(r.final_tokens)}</td>
      <td class="num best">${fmtLoss(r.best_loss)}</td>
      <td class="num">${fmtLoss(r.latest_loss)}</td>
      <td class="num">${fmtRho(r.spearman)}</td>
    </tr>`).join("");
  }

  // Forecast table (expected loss @250k steps, log-linear + HAC 95% CI)
  let fb = document.querySelector("#fc-tbl tbody");
  const fcRuns = lastRuns.filter(r => r.forecast);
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
    tb.innerHTML = `<tr><td colspan="7" class="empty">No runs yet.</td></tr>`;
  } else {
    tb.innerHTML = d.runs.map(r => `<tr>
      <td>${r.run_id}</td>
      <td><span class="dot" style="background:${r.color}"></span>${r.arm}</td>
      <td>${r.model}</td>
      <td class="num">${fmtParams(r.n_params)}</td>
      <td>${statusPill(r.status)}</td>
      <td class="num">${r.latest_step==null?"-":r.latest_step}</td>
      <td class="num">${fmtLoss(r.latest_loss)}</td>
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
// Raw [[x, y], ...] for the current x-axis mode. step/tokens/wall come straight from the
// server curves; FLOPs is the 6*N*D scaling-law estimate with N = NON-EMBEDDING (body) params
// (n_params_body; token-embedding/PLE lookups are gathers, ~0 FLOPs). Using body params keeps
// the FLOPs axis apples-to-apples across arms incl. gemma-letter (full 262144 vocab, ~2.75B
// embeddings) — total params would overcount it ~2.5x. Falls back to total for older runs
// whose meta predates n_params_body (tiny-vocab arms, where body ~= total anyway). FLOPs is
// precision-INDEPENDENT (an fp8-vs-bf16 win shows on the 'wall' axis, not here).
function curveFor(r){
  if (xmode === "tokens") return r.curve_tok || [];
  if (xmode === "wall")   return r.curve_wall || [];
  if (xmode === "flops"){
    const N = r.n_params_body || r.n_params || 0;
    return (r.curve_tok || []).map(p => [6 * N * p[0], p[1]]);
  }
  return r.curve || [];  // step
}
const X_LABEL = {step: "step", tokens: "tokens", flops: "training FLOPs (6·N·D)", wall: "wall-clock (s)"};
function drawChart(){
  const xtype = (xscale === "log") ? "logarithmic" : "linear";
  let ymin = Infinity, ymax = -Infinity;
  let datasets = lastRuns
    .filter(r => curveFor(r).length)
    .map(r => {
      const raw = curveFor(r);
      let pts = smooth ? smoothCurve(raw) : raw.map(p => ({x: p[0], y: p[1]}));
      if (xtype === "logarithmic") pts = pts.filter(p => p.x > 0);  // log can't plot x=0 (step 0)
      return {
        label: r.run_id, data: pts,
        borderColor: r.color, backgroundColor: r.color,
        borderWidth: 2, pointRadius: 0, tension: .15,
      };
    });
  // y-axis range EXCLUDES the first Y_MIN_STEP steps so the warmup/transient spike (e.g.
  // gemma-pretrained starts ~20 nats before its re-init I/O aligns) doesn't compress the
  // converged region. Computed from the STEP-based curve (loss is identical across x-modes)
  // with the same smoothing that's drawn, so it's correct in both step and tokens views.
  // The curves still DRAW their early points; they simply clip off the top of the axis.
  const Y_MIN_STEP = 1000;
  for (const r of lastRuns){
    const base = r.curve;                       // [[step, loss], ...] (always step-indexed)
    if (!base || !base.length) continue;
    const sm = smooth ? smoothCurve(base) : base.map(p => ({x: p[0], y: p[1]}));
    for (const p of sm){
      if (p.x >= Y_MIN_STEP){ if (p.y < ymin) ymin = p.y; if (p.y > ymax) ymax = p.y; }
    }
  }
  // Fallback: if every shown run is shorter than Y_MIN_STEP, use all points so the axis
  // isn't empty (otherwise ymin/ymax stay Infinity and the y-scale auto-fits unpredictably).
  if (!isFinite(ymin)){
    for (const r of lastRuns){
      for (const p of (r.curve || [])){ if (p[1] < ymin) ymin = p[1]; if (p[1] > ymax) ymax = p[1]; }
    }
  }
  // Forecast overlays (STEP mode only — the forecast lives in step-space):
  //   (1) the regression line drawn through EXACTLY the points it was fit on
  //       [first_step(=warmup).. last_step] — long-dash, so you can see it does NOT
  //       run back to step 0 / the full dataset;
  //   (2) the extrapolation [last_step .. 250k] — dotted, visibly "projected";
  //   (3) a vertical HAC 95% CI error bar at 250k.
  // Each segment is sampled from y = a + b*log10(step) so it is correct on BOTH the
  // linear and log x-axes (a straight line only on log-x). Tagged "__fc__" -> off-legend.
  // STEP axis only: the forecast is fit in step-space; on tokens/FLOPs/wall axes the curves
  // are shown without the overlay (the forecast TABLE still reports L@250k steps regardless).
  if (xmode === "step"){
    for (const r of lastRuns){
      const f = r.forecast;
      if (!f || !(f.first_step > 0) || !(f.last_step > f.first_step)) continue;
      const yAt = (x) => f.a + f.b * Math.log10(x);
      for (const yv of [f.pred, f.ci_lo, f.ci_hi, yAt(f.first_step), yAt(f.last_step)]){
        if (yv < ymin) ymin = yv; if (yv > ymax) ymax = yv;   // keep the overlay un-clipped
      }
      datasets.push({   // (1) fit line over the fitted region
        label: `__fc__fit__${r.run_id}`, fc: true,
        data: fcLine(f, f.first_step, f.last_step, 40),
        borderColor: r.color, backgroundColor: r.color,
        borderWidth: 2, borderDash: [8, 4], pointRadius: 0, tension: 0,
      });
      datasets.push({   // (2) extrapolation region
        label: `__fc__ext__${r.run_id}`, fc: true,
        data: fcLine(f, f.last_step, f.target_step, 40),
        borderColor: r.color, backgroundColor: r.color,
        borderWidth: 2, borderDash: [2, 4], pointRadius: 0, tension: 0,
      });
      datasets.push({   // (3) vertical 95% CI bar at the target step, with end-caps
        label: `__fc__ci__${r.run_id}`, fc: true,
        data: [{x: f.target_step, y: f.ci_lo}, {x: f.target_step, y: f.ci_hi}],
        borderColor: r.color, backgroundColor: r.color,
        borderWidth: 2, pointRadius: 3, pointStyle: "line", showLine: true, tension: 0,
      });
    }
  }
  document.getElementById("noruns").style.display = datasets.length ? "none" : "block";
  // Pin y to the post-warmup data range (step >= Y_MIN_STEP, computed above independent of the
  // log x>0 filter and x-mode) so toggling step/tokens or linear/log never rescales the loss
  // axis, and the early spike never compresses it.
  const pad = (isFinite(ymax - ymin) && ymax > ymin) ? (ymax - ymin) * 0.05 : 0.1;
  const ylo = isFinite(ymin) ? ymin - pad : undefined;
  const yhi = isFinite(ymax) ? ymax + pad : undefined;
  if (!chart){
    chart = new Chart(document.getElementById("chart"), {
      type: "line",
      data: { datasets },
      options: {
        animation: false, maintainAspectRatio: false,
        scales: {
          x: { type: xtype, title:{display:true,text:(X_LABEL[xmode]||xmode),color:"#9aa3b2"},
               ticks:{color:"#9aa3b2", callback: fmtXTick}, grid:{color:"#23272f"} },
          y: { type:"linear", min: ylo, max: yhi,
               title:{display:true,text:"loss (nats)",color:"#9aa3b2"},
               ticks:{color:"#9aa3b2"}, grid:{color:"#23272f"} }
        },
        plugins: { legend: { labels: { color:"#e6e8ee",
          filter: (item) => !String(item.text).startsWith("__fc__") } } }
      }
    });
  } else {
    chart.data.datasets = datasets;
    chart.options.scales.x.title.text = (X_LABEL[xmode] || xmode);
    chart.options.scales.x.type = xtype;
    chart.options.scales.y.min = ylo;
    chart.options.scales.y.max = yhi;
    chart.update();
  }
}

// chart toggles: x-axis (step/tokens), y-axis (linear/log), smoothing (on/off)
document.addEventListener("click", (e) => {
  const b = e.target.closest(".xbtn");
  if (!b) return;
  if (b.dataset.x !== undefined) xmode = b.dataset.x;
  else if (b.dataset.xs !== undefined) xscale = b.dataset.xs;
  else if (b.dataset.s !== undefined) smooth = (b.dataset.s === "on");
  else return;
  // toggle the 'on' class only within this button's own group
  b.parentElement.querySelectorAll(".xbtn").forEach(x => x.classList.toggle("on", x === b));
  drawChart();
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


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT, debug=False, threaded=True)
