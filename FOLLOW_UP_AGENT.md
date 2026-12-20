# Handoff Notes for Next Agent (ESMC-6B Distillation)

## Current status
- I updated `dashboard.py` so distillation runs appear as their own cohort and train/val curves are clearly labeled in the UI.
- I verified dashboards tests: `tests/test_dashboard_forecast.py` passes.
- You asked to hand off the remaining work.

## Important observations
- In `runs/`, there is currently only **one** run that starts near ~1.55 loss:
  - `distill-jax-bf16-300m-from-esmc300m-wsd-c1-20260624-0920`
  - best train loss observed: `~1.2183` at step `900`, then rises to `~3.63` by step `12850` (diverging after warmup/plateau)
- The lower-loss ~1.54 / ~1.0-like values you saw came from **`runs_lrfinder/`**, not `runs/`.
- So 150M runs in `runs/` are not at that level; most are starting around 3–5 loss and best in `~2.1–3.4` (except the 300M warm-start run above).

## Paths / where to find artifacts
- Code + scripts: `/home/cyrus/projects/protein-lm`
- Launch scripts: `/home/cyrus/projects/protein-lm/scripts`
- Main runs: `/home/cyrus/projects/protein-lm/runs`
- LR sweeps/probes: `/home/cyrus/projects/protein-lm/runs_lrfinder`
- Smoke/cache: `/home/cyrus/projects/protein-lm/runs_smoke`
- Logs: `/home/cyrus/projects/protein-lm/logs`
- Operative agent notes: `/home/cyrus/projects/protein-lm/AGENTS.md`
- Dashboard: `/home/cyrus/projects/protein-lm/dashboard.py`

## Useful scripts
- 300M long distill run:
  - `scripts/run_jax_distill_300m_from_esmc300m_wsd_20260620.sh`
- 300M LR sweep/probe:
  - `scripts/run_jax_distill_300m_lr_sweep_20260624.sh`
- Cache generation:
  - `scripts/run_esmc6b_cache_scale_20260620.sh`
- 300M checkpoint export:
  - `scripts/export_esmc300m_jax_20260620.sh`

## Next recommended steps
1. Use `run_jax_distill_300m_lr_sweep_20260624.sh` with conservative LR grid first (same student init/checkpoint + manifests + combine/split/batch), with:
   - `STEPS` short (e.g. `1500`)
   - `LR_WARMUP_TOKENS` around `2_500_000`
   - verify train/val metrics are stable for several val intervals
2. Then launch a new 12–24h production run in `runs/` with safer LR/schedule overrides:
   - `LR=1e-5` to start
   - `LR_WARMUP_TOKENS=2_500_000`
   - `COMBINE=1`, `DISTILL_SPLIT_BATCH_SIZE=12`
   - `RUN_ID` unique; keep `init_checkpoint` from `INIT_NPZ`
3. Stop/reassess if validation total loss and KL trend upward after warmup over multiple intervals.

## Suggested status command
```bash
/home/cyrus/miniconda3/envs/ml/bin/python - <<'PY'
import json, math
from pathlib import Path
for p in sorted(Path('runs').iterdir()):
    if not p.is_dir():
        continue
    mf, mm = p/'meta.json', p/'metrics.jsonl'
    if not (mf.exists() and mm.exists()): 
        continue
    meta = json.loads(mf.read_text())
    if (meta.get('config') or {}).get('objective') != 'distill_esmc6b':
        continue
    rows = [json.loads(l) for l in mm.read_text().splitlines() if l.strip()]
    losses = [r['loss'] for r in rows if isinstance(r.get('loss'), (int, float)) and math.isfinite(r['loss'])]
    if not losses:
        continue
    print(p.name, 'first', losses[0], 'best', min(losses), 'last', losses[-1], 'status', meta.get('status'))
PY
```
