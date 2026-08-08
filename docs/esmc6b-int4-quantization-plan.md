# ESMC-6B 4-Bit Quantization Plan

Date: 2026-06-30

## Goal

Create a validated 4-bit ESMC-6B teacher artifact for masked-position distillation. The artifact
must not overwrite existing bf16 ESMC-6B distillation caches and must pass paired logit validation
against the existing bf16 teacher before any long cache-generation run uses it.

## Five-Agent Findings

### 1. Quantization Algorithms

Best-quality post-training candidates are GPTQ or AWQ with protein-domain calibration. Both are
calibration-based and should preserve logits better than calibration-free int4, but their tooling
often assumes causal LMs. SmoothQuant is primarily W8A8, not the right first target for 4-bit
weight-only teacher compression.

Most practical first implementation is bitsandbytes NF4 or torchao A16W4. These replace linear
modules and are more likely to work with encoder MLM inference. They still require validation
because they are not optimized specifically for ESMC masked-token distributions.

### 2. Repo Integration

The existing 6B integration point is `tools/cache_esmc6b_teacher_logits.py`. It currently loads
`biohub/esmc-6b-2024-12` through the `esm` package by manually instantiating
`ESMC(d_model=2560, n_heads=40, n_layers=80)` and assigning safetensor shards.

The repo uses:

- PyTorch `esm` package for ESMC teacher cache generation.
- JAX ESMC implementation for student training and 150M/300M/600M checkpoints.
- Existing 6B bf16 distillation caches under `/home/cyrus/data/protein/distill/esmc6b`.

The local 6B source checkpoint is already cached in the Hugging Face cache and is about 24 GB.

### 3. ESMC/Hugging Face Loading

ESMC-6B also has a Hugging Face Transformers path:

```python
AutoModelForMaskedLM.from_pretrained("biohub/esmc-6b-2024-12", device_map="auto")
```

This path was the first candidate for bitsandbytes integration because the current manual `esm`
loader is not a `PreTrainedModel` and will not honor `BitsAndBytesConfig`. On the current machine,
however, the installed Transformers ESMC class expects renamed parameter keys and does not correctly
consume the cached `biohub/esmc-6b-2024-12` shards. The working path is now the repo's manual `esm`
loader with its `nn.Linear` modules replaced by bitsandbytes `Linear4bit` before checkpoint loading.

Important module targets from the ESMC architecture:

- QKV: `layernorm_qkv.1`
- attention output: `out_proj`
- FFN in/out: `ffn.1`, `ffn.3`
- MLM head: keep unquantized initially if possible, because logits are the distillation target.

### 4. Validation

Use paired batches: same tokens, same masks, same mask positions. Compare bf16 ESMC-6B logits
against int4 ESMC-6B logits at masked positions only.

Primary metrics:

- `KL(ref || int4)` at T=1 and T=2
- reverse KL at T=2
- Jensen-Shannon divergence
- top-1 and top-5 agreement
- hard-label CE delta
- entropy delta
- centered logit MAE/p95/p99
- finite logits and exact shape/vocab checks

Initial conservative gate:

- mean KL(ref || int4, T=2) <= 0.01
- p95 KL(ref || int4, T=2) <= 0.05
- p99 KL(ref || int4, T=2) <= 0.10
- mean JS <= 0.003
- top-1 agreement >= 97%
- top-5 agreement >= 99.5%
- hard-label CE delta mean <= 0.01
- entropy delta absolute mean <= 0.02

### 5. Safe Execution

Work only under:

```text
quant_artifacts/esmc-6b/
quant_artifacts/tmp/
quant_artifacts/logs/
```

Do not write to `runs/`, `runs_lrfinder/`, existing distillation cache directories, or source
checkpoint directories. Publish an artifact only after validation passes.

Preflight before GPU work:

```bash
nvidia-smi --query-gpu=name,memory.total,memory.used,power.draw,power.limit,temperature.gpu,utilization.gpu --format=csv
df -h /home/cyrus /home/cyrus/data /tmp
pgrep -af 'bench_jax_esmc.py|cache_esmc6b_teacher_logits.py|train.py'
```

Current preflight on 2026-06-30 was clean: GPU idle, 300 W cap, 31 C, about 1.6 TB free.

## Recommended First Artifact

The first working bitsandbytes NF4 artifact is:

```text
quant_artifacts/esmc-6b/esmc-6b-bnb-nf4-dq-bf16-20260630-manual/
```

Configuration:

- method: bitsandbytes 4-bit
- quant type: NF4
- double quant: true
- compute dtype: bf16
- source: `biohub/esmc-6b-2024-12`
- runtime: manual `esm.models.esmc.ESMC` loader with 322 bitsandbytes `Linear4bit` modules
- artifact payload: `model_state.pt` plus `metadata.json`

This is not automatically approved as a production teacher. It is a fit/load/runtime artifact
that must pass paired validation before generating an int4 distillation cache.

## Cache Provenance Requirements

Any int4 distillation cache must use a distinct root, for example:

```text
/home/cyrus/data/protein/distill/esmc6b-int4/
```

Each manifest row should include:

```json
{
  "teacher_model": "esmc_6b",
  "teacher_precision": "int4",
  "teacher_quant_method": "bitsandbytes-nf4",
  "teacher_quant_bits": 4,
  "teacher_quant_compute_dtype": "bf16",
  "teacher_quant_artifact": "...",
  "teacher_validation_report": "..."
}
```

Hard-stop conditions:

- missing or mixed quantization provenance;
- first batch hash mismatch;
- non-finite logits;
- `teacher_logits_fp16.shape[1] != 64`;
- missing validation report;
- writing into an existing bf16 cache directory.

## Next Steps

1. Install a quantization backend into `protein-esm`; first candidate is `bitsandbytes`.
2. Run an int4 HF load smoke on a tiny deterministic batch.
3. Save the quantized model artifact and metadata under `quant_artifacts/esmc-6b/`.
4. Implement paired bf16-vs-int4 validation before any cache generation.
5. If NF4 drift is too high, move to GPTQ/AWQ calibration on protein masked batches.
