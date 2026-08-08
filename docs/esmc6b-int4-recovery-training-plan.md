# ESMC-6B Int4 Recovery Training Plan

Date: 2026-06-30

## Current State

The saved int4 artifact is:

```text
quant_artifacts/esmc-6b/esmc-6b-bnb-nf4-dq-bf16-20260630-manual/
```

It is a bitsandbytes NF4/double-quant/bf16-compute model produced with the repo's manual
`esm.models.esmc.ESMC` loader. It smoke-loads and produces finite masked logits.

Paired bf16-vs-int4 validation over 4 deterministic batches did not clear the narrow drop-in-teacher
fidelity screen:

- masked tokens: 226
- mean `KL(bf16 || int4, T=2)`: 0.00896
- p95 `KL(bf16 || int4, T=2)`: 0.02567
- top-1 agreement: 0.9115
- top-5 overlap: 1.0
- mean hard-label CE delta: 0.01298
- mean absolute entropy delta: 0.07708
- report: `quant_artifacts/esmc-6b/validation-bf16-vs-int4-20260630-smoke.json`

The raw KL is close to the screen's reference point, while top-1, CE delta, and entropy drift need
to be weighed against the artifact's size and runtime before using it as a drop-in replacement for
the bf16 teacher. This is not evidence that the model has no useful niche.

A revised mixed artifact leaves the MLM `sequence_head` in bf16:

```text
quant_artifacts/esmc-6b/esmc-6b-bnb-nf4-dq-bf16-headbf16-20260630/
```

This improved the 4-batch paired gate but still did not pass:

- mean `KL(bf16 || int4, T=2)`: 0.00648
- p95 `KL(bf16 || int4, T=2)`: 0.02171
- top-1 agreement: 0.9248
- top-5 overlap: 1.0
- mean hard-label CE delta: 0.01652
- mean absolute entropy delta: 0.06916
- report: `quant_artifacts/esmc-6b/validation-bf16-vs-int4-headbf16-20260630-smoke.json`

## Recovery Probe Already Run

A tiny 64x64 identity-initialized logit calibrator was tested as the cheapest possible recovery
adapter:

```text
tools/train_esmc6b_int4_calibrator.py
```

Results:

- `lr=1e-2` diverged immediately.
- `lr=1e-4` was stable but worsened held-out metrics:
  - val KL: 0.0165
  - top-1 agreement: 0.8909
  - CE delta: 0.0703

Conclusion: the error is not just a simple output-logit affine calibration problem.

## LoRA Recovery Probes

Implemented:

```text
tools/train_esmc6b_int4_lora_recovery.py
```

The script freezes the quantized ESMC-6B base, adds LoRA adapters to `layernorm_qkv.1`,
`out_proj`, `ffn.1`, and `ffn.3`, and distills masked-position logits from the bf16 teacher.

Results so far:

- one-batch forward/backward smoke passed;
- one-batch overfit probe passed:
  - same-batch KL dropped from 0.006744 to 0.001682;
  - same-batch top-1 reached 1.0;
- held-out short probes did not improve validation:
  - full-int4 base, rank 8, 8 train / 4 val, `lr=3e-5`: val KL 0.016893 -> 0.016966;
  - full-int4 base, rank 8, 8 train / 4 val, `lr=1e-5`: val KL 0.016893 -> 0.016998;
  - full-int4 base, rank 8, pure KL, `lr=1e-5`: val KL 0.016893 -> 0.017111;
  - mixed bf16-head base, rank 8, pure KL, `lr=1e-5`: val KL 0.013769 -> 0.013888;
  - mixed bf16-head base, rank 8, pure KL, 32 train / 8 val, 2 epochs, `lr=1e-4`:
    val KL 0.017417 -> 0.017255, top-1 0.9342 -> 0.9288.

Conclusion: adapter mechanics work, but the short held-out probes do not yet justify a long LoRA
run. The mixed bf16-head artifact is a better base than the fully quantized artifact.

## Recommended Training Approach

Do not directly train the packed 4-bit weights. Treat the int4 model as a frozen base and train
small recovery adapters against the bf16 ESMC-6B teacher. This is the same distillation logic as
the existing student work, but the student is now:

```text
frozen int4 ESMC-6B + trainable recovery adapters
```

Recommended objective at masked positions:

```text
loss = T^2 * KL(p_bf16_teacher(. / T) || p_int4_adapter(. / T))
       + hard_ce_weight * CE(labels, int4_adapter_logits)
```

Initial settings:

- temperature: 2.0
- hard CE weight: 0.05 to 0.10
- adapter target modules: attention `layernorm_qkv.1`, attention `out_proj`, FFN `ffn.1`,
  and FFN `ffn.3`
- first LoRA rank: 8
- LoRA alpha: 16
- LoRA dropout: 0.0 for the smoke, then 0.05 as an ablation
- optimizer: AdamW on adapter parameters only
- initial LR sweep: `1e-5`, `3e-5`, `1e-4`
- train smoke: 32 train batches, 16 validation batches
- promotion gate: validation KL/CE/top-1 improve versus the raw int4 baseline without entropy drift

## Execution Gates

1. Implement custom LoRA wrappers for the local `esm` linear modules, or install/use PEFT if the
   environment is allowed to add it.
2. Run a single-batch forward/backward smoke with the frozen int4 model and bf16 teacher loaded.
3. Run the LR smoke sweep above. Do not launch a long adapter run until validation metrics improve.
4. If LoRA rank 8 helps, expand to rank 16 and more validation batches.
5. Only after passing paired validation should the artifact be used for int4 teacher-cache
   generation under `/home/cyrus/data/protein/distill/esmc6b-int4/`.

## Current Recommendation

Prefer the mixed bf16-head artifact over the fully quantized artifact. Do not launch a long LoRA
run yet; first improve the validation/training protocol or test calibration-aware quantization
such as AWQ/GPTQ on protein masked batches. The logit-only calibration path should be considered
rejected for now.
