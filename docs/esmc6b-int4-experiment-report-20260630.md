# ESMC-6B Int4 Quantization Experiment Report

Date: 2026-06-30

## Goal

Find a 4-bit or mixed 4-bit ESMC-6B artifact that is much smaller than bf16 ESMC-6B while
preserving enough of the bf16 6B masked-token behavior to be useful against the 300M baseline.

## Validation Gate

All rows below use the same 16 deterministic clustered batches:

```text
--batches 16 --batch_size 1 --seed 123
```

Metrics compare bf16 ESMC-6B logits against quantized ESMC-6B logits at identical masked
positions. Lower is better for KL/CE delta/entropy/centered logit error; higher is better for
top-1 agreement.

## Results

| candidate | artifact | size | KL mean | top-1 | CE delta | abs entropy delta | centered logit abs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NF4, bf16 head | `esmc-6b-bnb-nf4-dq-bf16-headbf16-20260630` | 3.1G | 0.008963 | 0.9318 | 0.03162 | 0.08486 | 0.49450 |
| NF4 no-DQ, bf16 head | `esmc-6b-bnb-nf4-no-dq-bf16-headbf16-20260630` | 3.4G | 0.008910 | 0.9244 | 0.03131 | 0.08431 | 0.48711 |
| FP4, bf16 head | `esmc-6b-bnb-fp4-dq-bf16-headbf16-20260630` | 3.1G | 0.016953 | 0.8922 | 0.03176 | 0.11947 | 0.71617 |
| NF4, bf16 head + `out_proj` | `esmc-6b-bnb-nf4-dq-bf16-head-outproj-bf16-20260630` | 3.8G | 0.007995 | 0.9356 | 0.02962 | 0.07945 | 0.44021 |
| NF4 no-DQ, bf16 head + `out_proj` | `esmc-6b-bnb-nf4-no-dq-bf16-head-outproj-bf16-20260630` | 4.1G | 0.007926 | 0.9331 | 0.02943 | 0.07899 | 0.43779 |
| NF4, bf16 head + QKV | `esmc-6b-bnb-nf4-dq-bf16-head-qkv-bf16-20260630` | 5.3G | 0.006680 | 0.9368 | 0.01867 | 0.07216 | 0.44899 |
| NF4, bf16 head + all attention projections | `esmc-6b-bnb-nf4-dq-bf16-head-attnproj-bf16-20260630` | 6.0G | 0.005644 | 0.9405 | 0.01623 | 0.06519 | 0.39424 |

## Readout

- NF4 is clearly better than FP4 for this model.
- Double quantization is not the main quality problem. Removing it slightly helps some continuous
  metrics but hurts top-1 and costs disk space.
- Keeping the MLM `sequence_head` bf16 is worthwhile and should remain the default.
- Attention projections are sensitivity hotspots:
  - keeping `out_proj` bf16 gives a useful improvement for only +0.7G;
  - keeping QKV bf16 gives a larger improvement but moves the artifact to 5.3G;
  - keeping all attention projections bf16 gives the best result so far at 6.0G.
- None of the current bitsandbytes variants pass the production validation gate.

## Current Frontier

Best small candidate:

```text
quant_artifacts/esmc-6b/esmc-6b-bnb-nf4-dq-bf16-head-outproj-bf16-20260630/
```

Best quality candidate:

```text
quant_artifacts/esmc-6b/esmc-6b-bnb-nf4-dq-bf16-head-attnproj-bf16-20260630/
```

## Next Queue

1. Compare the best small and best quality candidates directly against the 300M baseline on the
   target validation task, not only bf16-vs-int4 drift.
2. Implement calibration-aware weight quantization for the transformer linears. AWQ/GPTQ-style
   calibration is now higher leverage than more ad hoc bf16 skips.
3. Use the attention sensitivity result to guide calibration:
   prioritize QKV and `out_proj` calibration error first.
4. Only revisit LoRA recovery after the best calibrated artifact is selected.
