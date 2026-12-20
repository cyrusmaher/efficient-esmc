# 300M MoE Student Research Tracks

Last updated: 2026-06-30

## Agent Map

The work is now scoped around one trainable 300M MoE student distilled from cached ESMC-6B logits.
ESMC-6B is not a live expert in the training loop.

1. **Mendel** - distillation loss, router/load-balance objective, and dashboard metric contract.
2. **Heisenberg** - one-GPU memory and throughput for dense 300M vs 300M FFN-MoE.
3. **Lorentz** - expert usage and specialization diagnostics inside the trainable MoE.
4. **Hume** - methodology checks: collapse risk, controls, and whether gains are routing-specific.
5. **Darwin** - smoke/overnight gates, logging, stop rules, and dashboard visibility.

## Current Synthesis

- The main experiment is a **trainable 300M MoE student**, not an offline ensemble.
- The first architecture should share attention/embeddings/head and expertize only selected FFNs.
- The first feasible config is likely `num_experts=2`, `top_k=1`, MoE on the last 8 FFN layers.
- ESMC-6B stays cache-only through the existing train/val manifests.
- A live 6B expert-capacity benchmark can help teacher cache-generation planning, but it does not
  answer 300M MoE training feasibility.

## First Overnight Sequence

Do not launch until the MoE implementation passes a smoke.

1. Dense 300M cached-distillation smoke on the exact target train/val manifests.
2. 300M FFN-MoE smoke:
   - 2 experts;
   - top-1 routing;
   - last 8 FFN layers only;
   - no token dropping;
   - same cache, precision, optimizer, LR schedule, combine/split, and validation rows as control.
3. Compare dense vs MoE validation:
   - `val_loss`
   - `val_mlm_loss`
   - `val_distill_kl`
   - step time / tokens per second
   - expert load fractions
4. Promote to overnight only if the smoke has finite metrics, non-collapsed routing, and no obvious
   validation regression.

## Immediate Action Items

- Implement 300M FFN-MoE flags in `tools/bench_jax_esmc.py`.
- Add dashboard-compatible MoE metrics.
- Add a smoke launcher for dense control plus MoE candidate.
- Remove the 6B live-expert capacity sweep from the primary overnight plan.
