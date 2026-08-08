# ESMC-300M distilled JAX checkpoint

Status: research release candidate; biological evaluation and a clean-checkout loader smoke are
still required before publication.

## Summary

This is a 332,997,184-parameter ESMC-style 300M masked-language-model student trained in JAX from
the upstream ESMC-300M checkpoint. It was distilled from cached masked-position logits produced by
the upstream ESMC-6B bf16 teacher.

The checkpoint is currently a flat JAX `.npz` parameter archive. It is not a Transformers checkpoint
and does not include the UniRef corpus, teacher cache, or optimizer state.

## Architecture

* 30 transformer layers
* hidden size 960
* 15 attention heads, head dimension 64
* SwiGLU feed-forward blocks and ESMC rotary/QK-normalized attention
* ESMC padded vocabulary width 64; 33 real tokenizer entries
* BF16 training; parameters are stored in the JAX archive format used by this repository

## Training provenance

* Initialization: upstream `esmc-300m-2024-12` JAX export
* Teacher: upstream ESMC-6B, bf16, cached masked-position logits
* Objective: `0.5 * MLM_CE + 1.0 * T^2 * KL(student/T || teacher/T)`, `T=2`
* Effective batch: 192 cached examples (`combine=16`), sequence length 512
* Optimizer: AdamW; peak LR `1e-5`; token-based WSD schedule
* Best saved candidate: run `distill-jax-bf16-300m-lr1e5-c16-frombase-20260624-232656`
* Checkpoint SHA256: `eb26198e4d01a94539e2964f534a4e72e5651c841885e2e0382d7b38b63732fc`

## Reported validation

On the repository's cached validation manifest, with 64 validation batches, the best saved run
logged:

```text
val_loss        1.603031
val_mlm_loss    1.684634
val_distill_kl  0.190178
```

The best observed dense point was `val_loss=1.601120` on a separate 128-batch run that did not save
a checkpoint. These values are cached-distillation metrics, not ProteinGym scores.

## Intended use and limitations

Use this checkpoint for research on protein MLMs, distillation, representation learning, and
runtime benchmarking. It has not been validated for clinical, therapeutic, pathogen, or wet-lab
decision-making. It may memorize training data and its zero-shot fitness performance is not yet
reported. Users must independently evaluate it for their sequence distribution and comply with
the licenses and terms of all upstream models and datasets.

## License and attribution

The repository code is MIT-licensed. The checkpoint is derived from upstream ESMC material; retain
the upstream ESMC attribution and license notices when redistributing it. See `NOTICE` and
https://huggingface.co/biohub/esmc-300m-2024-12.
