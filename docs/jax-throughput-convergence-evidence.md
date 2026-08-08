# JAX Throughput to Convergence Evidence

Question: can the JAX BF16 ESMC-150M token throughput gain turn into faster wall-clock
convergence, rather than just more tokens with worse per-token learning?

Current answer: yes, for the matched 30-minute distillation control. The effect is modest but
directionally consistent across total loss, distillation KL/loss, and MLM loss. The stronger
evidence is that same-token quality is essentially tied while same-wall quality improves by the
amount predicted from the token-rate gain.

## Matched Runs

Baseline:

```text
runs/distill-esmc-lib-bf16-150m-combine2-30m-tokenlr-gpt2init-20260620-111516/metrics.jsonl
```

Candidate:

```text
runs/distill-jax-bf16-150m-combine2-12h-tokenlr-gpt2init-20260620-154529/metrics.jsonl
```

Both use:

- ESMC-150M student.
- BF16.
- `distill_combine_batches=2`.
- Same ESMC-6B teacher cache.
- Token-based LR schedule.
- `gpt2_residual_scaled` initialization.

## Command

```bash
python3 tools/analyze_convergence_transfer.py \
  runs/distill-esmc-lib-bf16-150m-combine2-30m-tokenlr-gpt2init-20260620-111516/metrics.jsonl \
  runs/distill-jax-bf16-150m-combine2-12h-tokenlr-gpt2init-20260620-154529/metrics.jsonl \
  --warmup_wall_s 300 \
  --smooth_points 31
```

## Results

Common wall interval: `300.0s` to `1799.47s`.

Throughput:

| Run | Tokens/s |
| --- | ---: |
| PyTorch BF16 | 99,101 |
| JAX BF16 | 116,918 |
| JAX speedup | 1.180x |

Smoothed candidate minus baseline means. Negative is better.

| Metric | Same Wall | Same Token | Interpretation |
| --- | ---: | ---: | --- |
| `loss` | -0.02220 | -0.00039 | JAX is tied per token and lower per wall-clock. |
| `mlm_loss` | -0.00552 | +0.00054 | MLM is effectively tied per token and lower per wall-clock. |
| `distill_kl` | -0.00486 | -0.00017 | KL is tied per token and lower per wall-clock. |
| `distill_loss` | -0.01944 | -0.00067 | Distill loss mirrors KL. |

Throughput-converted gain compares:

```text
baseline_loss_at(candidate_tokens(t)) - baseline_loss_at(baseline_tokens(t))
```

against the actual JAX-vs-PyTorch wall-clock gap. This is restricted to the non-extrapolated
interval where JAX's token count is still inside the PyTorch baseline's observed token horizon:
`300.0s` to `1539.56s`.

| Metric | Expected Gain From PyTorch Token Curve | Actual JAX Wall Gain | Actual / Expected |
| --- | ---: | ---: | ---: |
| `loss` | -0.01968 | -0.01969 | 1.000 |
| `mlm_loss` | -0.00272 | -0.00220 | 0.808 |
| `distill_kl` | -0.00458 | -0.00465 | 1.015 |
| `distill_loss` | -0.01832 | -0.01859 | 1.015 |

## Interpretation

This addresses the failure mode we were worried about:

- If JAX were faster but lower quality per token, same-token metrics would be worse.
- If throughput did not convert to convergence, same-wall metrics would not improve.
- Here, same-token metrics are approximately equal, while same-wall metrics improve.
- The actual same-wall gain is almost exactly the gain predicted by giving the PyTorch
  loss-vs-token curve JAX's higher token count.

So the current matched control supports the claim that the JAX token throughput gain is being
converted into wall-clock convergence gain for this setup.

## Caveats

- The evidence is a 30-minute matched control, not a multi-day quality result.
- The throughput-converted estimate intentionally does not extrapolate PyTorch beyond its
  observed token horizon. To quantify this at later wall times, run a longer matched PyTorch
  control.
- The 12-hour JAX run is still useful for stability/longer-horizon monitoring, but it is not
  required for the first throughput-transfer proof.
