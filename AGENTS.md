# Protein-LM Agent Operating Notes

This repo often has long single-GPU jobs in flight. Treat compute launches as experiments with
explicit gates, not as best-effort background work.

## Before Launching Long Runs

- Do not launch a multi-hour training run after changing model scale, initialization source,
  optimizer, objective, batch size, cache source, or LR schedule without a short LR/stability
  probe first.
- For ESMC-6B distillation, run a small sweep or smoke over the exact target setup:
  - same student size and init checkpoint;
  - same train and validation distillation manifests;
  - same batch/combine/split settings;
  - same precision, attention mode, optimizer, and LR schedule family.
- Write LR-finder/smoke output outside `runs/` unless it is meant for dashboard comparison
  (`runs_lrfinder/` is preferred).
- Promote a configuration to a long run only if:
  - total loss, MLM CE, KL, and validation metrics are finite;
  - train and validation KL do not trend upward after warmup;
  - validation MLM CE is stable or improving;
  - throughput and GPU utilization are plausible for the model size;
  - the first batch hash/cache metadata match the intended cache.

## Distillation Defaults

- Baseline loss is full-vocab masked-position distillation:
  `loss = hard_ce_weight * mlm_ce + distill_weight * T^2 * KL(student/T || teacher/T)`.
- Keep `loss`, `mlm_loss`, `distill_kl`, `distill_loss`, train tokens, cache batch, and
  validation equivalents visible in dashboard-compatible `metrics.jsonl`.
- For late-stage distillation from a competent pretrained student, expect the useful teacher
  signal to be subtle. Separate two noise sources before changing the recipe:
  - validation estimate noise: increase `val_batches` enough to rank runs reliably;
  - training gradient noise: after LR is stable, sweep effective batch size (`combine=1,2,4`)
    with the same token-based LR schedule.
- Do not use tiny validation samples to choose LRs. For 300M ESMC-6B distillation, prefer at
  least `val_batches=64` for LR sweeps; use more if validation MLM/KL still bounce enough to
  change the ranking.
- Larger effective batches can be appropriate late in training because they reduce gradient
  variance and expose subtle residual distillation gradients. For batch-size sweeps in this
  regime, use fixed-LR controls plus square-root LR scaling candidates:
  `lr_new = lr_base * sqrt(batch_new / batch_base)`.
- Treat linear LR scaling (`lr_new = lr_base * batch_new / batch_base`) as a scratch/pretraining
  large-batch heuristic, not the default for late-stage distillation from a pretrained checkpoint.
  It can be tested, but only as an explicit ablation after lower-risk fixed/sqrt-scaled settings.
- Do not replace full KL with naive top-K-only KL for a main run without an ablation. If testing
  sparse/top-K distillation, prefer top-K plus an "other" tail bucket or a documented
  tail-aware/importance-sampled estimator, and compare against the full-KL baseline.

## Runtime Environments

- Do not rely on `/tmp` for required training environments. Reboots wipe it.
- Prefer a persistent JAX interpreter path such as:
  `/home/cyrus/miniconda3/envs/jax-bench/bin/python`
  or set `PROTEIN_LM_JAX_PYTHON` explicitly.
- If a script hardcodes `/tmp/jax-bench-env/bin/python`, either restore that env for the current
  run or patch the script to respect a persistent `JAX_PYTHON`/`PROTEIN_LM_JAX_PYTHON` variable.

## Monitoring And Stop Rules

- After launch, wait for first metrics and at least one validation point before calling a run
  healthy.
- If validation total loss or KL clearly worsens for multiple validation intervals after warmup,
  stop and run an LR/stability sweep instead of burning the full time limit.
- Reboots kill `screen` sessions. After any reboot, verify process state, GPU process list,
  `metrics.jsonl` progress, and latest log lines before relaunching.
