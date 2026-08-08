# Benchmarks (single RTX PRO 6000 Blackwell, 96 GB, 24 cores) — 2026-06-12

## On-the-fly homolog retrieval (DIAMOND) vs. a training step
Question: can we build homolog-set batches in the training loop by running DIAMOND per
sampled cluster center? Answer: **no — precompute the graph once.**

- `diamond makedb` on UniRef50 (67M seq): **87 s**, 17 GB `.dmnd` (one-time).
- `diamond blastp`, 256-query batch (avg 315 aa) vs UniRef50, warm cache, 24 threads, `-k50`:
  - **fast: 28–29 s** | default: 34 s | sensitive: 125 s  (~43 homologs/query returned).
- GPU step (149M MLM, 32×512 microbatch, bf16, flash SDPA): **128 ms** (128k tok/s).

**=> In-loop DIAMOND (28 s) is ~220× a GPU step (128 ms).** Verdict: precompute the homolog
adjacency once (makedb + one bulk search), then dict-lookup + mmap fetch at train time.
For the prototype, UniRef's UR50⊃UR90 hierarchy gives the homolog sets for free (no alignment).

Caveat captured: earlier OOMs were a 131k-token (256×512) benchmark batch exceeding activation
memory (activations scale with tokens×layers×width, not param count) — NOT a rogue process; the
GPU was confirmed idle. Realistic per-GPU microbatch is ~32×512.

Artifacts: `~/data/protein/bench/` (uniref50.dmnd, query sets, gpu_step.py).

## ESMC-150M FP8 training probes — 2026-06-17

Target shape: ESMC `d_model=704`, `n_heads=11`, `n_layers=24`, batch `32x512`.
As of 2026-06-18, the framework/precision comparison defaults to fresh NumPy random MLM batches
for all four arms so PyTorch and JAX can consume the exact same batch stream. Use
`--loader clustered --data /home/cyrus/data/protein/packed/uniref90_clustered` only when measuring
real UniRef90 loader throughput.

PyTorch/Transformer Engine benchmark:

```bash
/home/cyrus/miniconda3/envs/protein-esm/bin/python tools/bench_train_tokens.py \
  --loader random --prefetch_batches 0 \
  --batch_size 32 --max_len 512 --size esmc-150m \
  --steps 5 --warmup_steps 3 --precisions fp16,fp8-te
```

Historical result on UniRef90 clustered batches:

- FP16: `98,815 tok/s`, `136.9 ms/step`, peak `18.7 GB`.
- TE FP8: `104,505 tok/s`, `129.4 ms/step`, peak `17.7 GB`.

Random same-shape compute probe:

- FP16: `119,809 tok/s`, `136.8 ms/step`, peak `18.7 GB`.
- TE FP8: `126,860 tok/s`, `129.2 ms/step`, peak `17.7 GB`.

JAX benchmark after porting the actual local ESMC block structure:

```bash
/tmp/jax-bench-env/bin/python tools/bench_jax_esmc.py \
  --batch_size 32 --seq_len 512 --d_model 704 --n_heads 11 --n_layers 24 \
  --optimizer muon --dtype fp16
```

- Exact ESMC parameter match: total `152,078,144`, body `151,490,240`, embed `45,056`,
  sequence head `542,848`.
- JAX FP16+Muon+cudnn-DPA short check: `136,358 tok/s`, `120.2 ms/step`, compile `22.4s`,
  loss `3.1276` over 5 measured steps.
- JAX scaled-FP8+Muon+cudnn-DPA short check: `100,689 tok/s`, `162.7 ms/step`, compile
  `24.1s`, loss `3.1469` over 5 measured steps.

The corrected JAX FP8 path uses `jax.nn.scaled_matmul` with 32-wide E8M0 block scales for
forward matmuls and custom-VJP FP8 scaled contractions for activation/weight gradients when
shapes are block-compatible. That fixes the earlier loss red flag: the old unscaled float8-cast
path produced loss `4.6973` and is now debug-only. The corrected path is numerically plausible
but slower than JAX FP16 on this 150M probe, so it is not a training-speed win yet.

Transformer Engine JAX 2.16.0 was installed into `/tmp/jax-bench-env` after adding the CUDA-12
runtime wheels and an NCCL linker symlink. `tools/bench_jax_esmc.py --dtype fp8 --fp8_matmul te`
now routes every ESMC linear through TE JAX `dense`, so TE owns the forward, dgrad, and wgrad GEMMs
while the rest of the benchmark stays apples-to-apples with the manual JAX ESMC graph. The default
TE mode is current tensor scaling (`Float8CurrentScaling`: E4M3 forward, E5M2 backward), matching
the style of the standard TE training recipe. Full-depth low-batch smoke passed:

```bash
/tmp/jax-bench-env/bin/python tools/bench_jax_esmc.py \
  --batch_size 4 --seq_len 512 --d_model 704 --n_heads 11 --n_layers 24 \
  --optimizer muon --muon_lr 0.005 --steps 1 --warmup_steps 0 \
  --dtype fp8 --fp8_matmul te --fp8_te_scaling current --attention manual
```

Result while another run occupied the GPU: compile `23.5s`, one measured step `98.7 ms`, finite
loss `3.4503`. This is a correctness smoke, not a throughput comparison. The explicit
`--fp8_te_scaling mxfp8` mode currently reaches TE but fails cuBLASLt algorithm selection on this
environment (`CUBLAS_STATUS_NOT_SUPPORTED`), so current scaling is the usable TE-JAX path for the
next speed check. The native `--fp8_matmul scaled` path remains as a baseline/debug comparison.
