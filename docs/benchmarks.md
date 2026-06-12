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
