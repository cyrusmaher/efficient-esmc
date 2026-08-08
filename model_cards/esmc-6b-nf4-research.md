# ESMC-6B NF4 research artifact

Status: experimental research candidate; its useful deployment niche is not yet established.

## Summary

This artifact uses bitsandbytes NF4 weight quantization with bf16 compute and keeps the ESMC MLM
sequence head in bf16. Its local disk footprint is about 3.1 GB, versus roughly 25.4 GB for the
upstream six-shard ESMC-6B files.

## Paired validation

The comparison used the same 16 deterministic clustered batches, masked positions, and bf16
reference teacher:

```text
mean KL(ref || int4), T=2       0.008963
top-1 agreement                 0.9318
mean hard-label CE delta        0.03162
mean absolute entropy delta     0.08486
```

These numbers are a paired-fidelity screen designed for the narrow use case of replacing the bf16
teacher in an existing distillation cache. They do not determine whether the artifact is useful for
other use cases. In particular, the current report does not include absolute int4 MLM CE, peak VRAM,
load time, throughput, or ProteinGym scores, so it cannot yet answer whether a 3.1 GB 6B model is a
better quality/size choice than the 300M checkpoint.

## Potential niche

The artifact is a plausible candidate for memory-constrained single-GPU inference, local
mutation-effect scoring, or teacher-cache generation if it provides materially better absolute loss
than the 300M student at acceptable runtime. The current 3.1 GB footprint is about 2.4x the local
1.3 GB 300M JAX archive, while retaining roughly 20x the dense parameter count. Those are useful
tradeoff numbers, not a quality claim.

Before choosing a release role, evaluate bf16 6B, each int4 candidate, and 300M on the same
validation manifest and ProteinGym assays, and report absolute MLM CE, pseudo-perplexity, tokens/s,
peak VRAM, load time, disk size, and per-assay scores. Until then, label this artifact as a
research candidate rather than a behavior-preserving teacher replacement.

## Next work

The current experiments identify QKV and attention output projections as sensitivity hotspots.
Calibration-aware AWQ/GPTQ-style quantization on protein masked batches is the next validation step;
LoRA and output-logit calibration probes did not yet improve held-out drift reliably.

## License and safety

The repository code is MIT-licensed. The artifact is derived from upstream ESMC-6B material; retain
upstream attribution and license notices. Protein models can enable consequential biological work;
this artifact has not been evaluated for safety, misuse, or fitness in any particular application.
See `NOTICE` and the upstream model card before redistribution.
