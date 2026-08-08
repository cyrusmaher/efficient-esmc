# Results and findings

Last reviewed: 2026-07-15

This is the curated public-facing summary of the local experiment archive. Raw runs, teacher
caches, datasets, and checkpoints stay outside the source release. Every claim below names the
experiment class, validation size, and the limitation that must travel with the claim.

## Executive summary

The most useful community contribution is a reproducible ESMC research and systems stack, not a
single unqualified “new best” model:

1. The JAX port matches the local ESMC block parameterization and converts a measured throughput
   advantage into faster wall-clock distillation convergence.
2. Cached ESMC-6B logits make 300M-student distillation practical on one GPU and expose a stable,
   hash-checked cache contract that can be reused by other students and objectives.
3. Continued 300M distillation is the strongest current model result. It reaches validation total
   loss around 1.60 on the cached validation gate; the best saved checkpoint is slightly behind the
   best unsaved short-run point and is the one that should be posted first.
4. MoE and cluster-specialist work is valuable mainly as a negative and diagnostic result so far:
   experts can be made stable and balanced, but the current router does not learn a clean task
   signal and does not beat the best dense control.
5. NF4 reduces the ESMC-6B artifact from roughly 25.4 GB of upstream files to about 3.1 GB. The
   interesting question is whether that 6B capacity is useful at a few-GB footprint: current
   paired-logit results are encouraging enough to benchmark, but do not yet establish the best
   niche or a drop-in replacement for the bf16 teacher.

## Headline evidence

### JAX runtime and convergence

The port reproduces the 150M ESMC shape exactly: 152,078,144 total parameters, including the
embedding and sequence head. In a matched 30-minute BF16 distillation control using the same
ESMC-6B cache, JAX processed 116,918 tokens/s versus 99,101 tokens/s for the PyTorch ESMC-library
control, a 1.18x rate. Same-token loss, MLM CE, and KL were effectively tied; same-wall loss was
lower for JAX by 0.0222, and the observed gain closely matched the gain predicted by the extra
tokens processed.

This is the strongest systems claim because it tests both speed and learning, rather than treating
a synthetic step benchmark as a convergence result. The evidence is still a short matched control,
not a multi-day scaling law. See [JAX throughput-to-convergence evidence](jax-throughput-convergence-evidence.md)
and [benchmark details](benchmarks.md).

The precision result is deliberately mixed: the corrected native scaled-FP8 path is numerically
plausible but slower than JAX FP16 on the 150M probe. The earlier unscaled float8-cast path produced
an invalid loss and is retained only as a debug comparison. FP8 should not be advertised as a
training-speed win until a clean, matched TE-JAX benchmark is completed.

### 300M ESMC distillation

The cached distillation objective is:

```text
loss = 0.5 * masked_MLM_CE
     + 1.0 * T^2 * KL(student / T || teacher / T),  T=2
```

The cache stores teacher logits only at masked positions, uses the full width-64 ESMC vocabulary,
and records batch hashes and cache provenance. From the upstream ESMC-300M initialization, the
full validation baseline is `val_loss=1.730652`, `val_mlm_loss=1.732446`, and
`val_distill_kl=0.216107` over 4,096 cached validation batches.

The strongest completed dense runs are:

| run | validation gate | best total loss | checkpoint status | interpretation |
| --- | ---: | ---: | --- | --- |
| `distill-jax-bf16-300m-lr5e6-c8-bigval-20260624-221325` | 128 batches | 1.601120 | no saved checkpoint | best observed dense point |
| `distill-jax-bf16-300m-lr1e5-c16-frombase-20260624-232656` | 64 batches | 1.603031 | saved `latest.npz` | first release candidate |
| `distill-jax-bf16-300m-1epoch-lr5e5-cosine-20260624-172451` | 8 batches | 1.637861 | saved | lower-confidence control |

The `1.60` result is meaningful within this cached distillation task, but it is not yet a claim
of improved biological fitness prediction. The release gate still needs a standard inference
loader and ProteinGym masked-marginal scores for the distilled checkpoint.

### MoE and specialization

The largest tested MoE has 996,664,504 parameters: four copied-and-perturbed experts in all 30
FFN blocks, top-1 routing, and the same cached ESMC-6B target. It is finite, has near-balanced
expert loads, and reaches essentially zero token drops. Its best logged validation point is
`val_loss=1.704815` over 64 batches, slower than dense training and well behind the best dense
checkpoint.

The key diagnostic is that the router remains almost uniform (`val_router_entropy≈ln(4)`) because
the hard top-1 dispatch path provides little task gradient to the router; auxiliary-loss gradients
are stopped at the hidden state by default to keep the run finite. The cluster-oracle and sidecar
pipeline is therefore a useful research contribution, but the current MoE is not a release
candidate model.

Independent dense specialists do show a large slice-local change: the embedding-derived expert-0
specialist reduces filtered full-validation loss from 1.730652 to 1.641337 over 3,054,171 masked
tokens. That comparison mixes continued distillation with specialization, so it is evidence that
the cache contains structured residual signal, not proof that a routed MoE improves generalization.

### ESMC-6B quantization

All quantization comparisons use the same 16 deterministic clustered batches and compare masked
positions against the bf16 teacher. The best small artifact keeps the sequence head in bf16:

| candidate | disk size | KL mean | top-1 agreement | CE delta | result |
| --- | ---: | ---: | ---: | ---: | --- |
| NF4 + bf16 sequence head | 3.1 GB | 0.008963 | 93.18% | 0.03162 | smallest 6B candidate |
| NF4 + bf16 head and all attention projections | 6.0 GB | 0.005644 | 94.05% | 0.01623 | best current fidelity |
| FP4 + bf16 sequence head | 3.1 GB | 0.016953 | 89.22% | 0.03176 | weaker than NF4 |

The sensitivity result is actionable: attention projections, especially QKV and `out_proj`, are
the main post-training quantization hotspots. These measurements are relative to the bf16 teacher;
they are not an absolute student-versus-teacher loss comparison. The full bf16 teacher's cached
validation MLM CE is `1.284472`, while the best saved 300M student's is `1.684634`. The 3.1 GB
NF4 report records a mean hard-label CE increase of `0.03162` over only 807 masked tokens, but it
does not record the quantized model's absolute CE. Therefore, it is reasonable to hypothesize that
the int4 6B model may occupy a useful middle ground—roughly 20x the student parameter count for
only about 2.4x its current 1.3 GB checkpoint footprint—but it would be premature to claim that
without a same-manifest absolute-loss and runtime benchmark.

The likely niches are memory-constrained single-GPU inference, local mutation-effect scoring, and
teacher-cache generation when the quality gain over 300M outweighs quantization drift and runtime.
The decisive comparison is not a pass/fail threshold; it is a Pareto table containing absolute MLM
CE/pseudo-perplexity, ProteinGym per-assay scores, tokens/s, peak VRAM, load time, and disk size for
the bf16 6B teacher, each int4 variant, and the 300M student.

### Other findings worth preserving

* The cache sidecar path reconstructs and verifies all 250,000 train and 4,096 validation batch
  hashes before attaching cluster metadata. This makes cluster routing experiments auditable
  without regenerating 6B teacher logits.
* Repeated-batch difficulty correlates strongly with distillation KL (`r=0.9146`) and weakly with
  teacher entropy (`r=0.0921`). This suggests that hard examples are primarily a student-teacher
  disagreement signal, not simply high-entropy teacher examples.
* A 24-hour 300M diffusion-LM run processed 2.52B tokens and reached best validation loss
  `2.398442`. It is a useful exploratory baseline, but it is not directly comparable to the
  cached MLM objective and should not be marketed as a win.
* The original 2B architecture-transfer study has 20-assay exploratory ProteinGym outputs, but
  the arms, mask rates, and optimizer settings changed across runs. It needs a clean matched rerun
  before supporting an architecture claim.

## What the community can reproduce now

The source release can reproduce the model shapes, data/masking invariants, cache validation,
distillation loss, JAX training loop, MoE routing diagnostics, and int4 paired-logit validation.
The large UniRef corpora, ESMC teacher cache, upstream checkpoints, and generated run directories
are intentionally not bundled. See [DATA.md](../DATA.md) and [RELEASE.md](../RELEASE.md) for the
external-data and publication contract.
