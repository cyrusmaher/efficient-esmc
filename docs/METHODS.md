# Methods (living document — accumulates decisions for the eventual paper)

Last updated 2026-06-12. Rationale/alternatives live in `arch-comparison.md`; this file is the
precise, reproducible record. "TBD" marks choices not yet finalized.

## 1. Study design
Controlled comparison of protein masked language models, matched on non-embedding parameters
(~3.85B), all trained as **bidirectional MLM encoders**:
- **Arm 1 — ESMC-arch (from scratch).** The ESM Cambrian architecture (Candido et al., bioRxiv
  2026.06.03.729735), instantiated at the matched size.
- **Arm 2 — Gemma-arch (from scratch).** The Gemma 4 E2B text architecture, randomly
  initialized, made bidirectional with an MLM head.
- **Arm 3 — Gemma pretrained (transfer).** The released Gemma 4 E2B text backbone, converted to
  a bidirectional MLM encoder (LLM2Vec-style), token + per-layer (PLE) embeddings re-initialized
  for the protein vocab, then continued-trained. Body-transfer (the PLE can't transfer).
- **Arm 4 — LoRA larger base, time-matched (Q3).** Frozen Gemma4-E4B + LoRA adapters + new
  protein I/O (embedding, PLE, MLM head), bidirectional MLM, wall-clock-matched to arm 1.

Questions: (Q1) protein-specialized vs general-LLM architecture at matched params; (Q2) whether
human-language pretraining transfers (arm 2 vs arm 3, same arch); (Q3) at equal training *time*,
small-from-scratch vs LoRA-adapt-a-larger-pretrained model (arm 1 vs arm 4).

## 2. Architectures and parameter matching
ESMC arm reuses the authors' released model code (`evolutionaryscale/esm` v3.3.0), class
`esm.models.esmc.ESMC(d_model, n_heads, n_layers, tokenizer)` — not reimplemented. It is a
pre-norm bidirectional encoder with: RoPE; QK-LayerNorm; SwiGLU FFN (expansion 8/3); no biases;
residue scaling `√(n_layers/36)` on attention & FFN outputs; a final LayerNorm; and a
`RegressionHead(d_model→64)` MLM head. Embedding is `nn.Embedding(64, d_model)`.

**ESMC scaling rule (from Table S1; verified by instantiating their code):**
head_dim = 64 (so n_heads = d_model/64) and aspect ratio d_model/n_layers = 32, held constant
across all released sizes. We place the matched model on this curve.

| Model | d_model | layers | heads | head_dim | total params | non-emb |
|---|---|---|---|---|---|---|
| ESMC 300M (released) | 960 | 30 | 15 | 64 | 0.333B | 0.333B |
| ESMC 600M (released) | 1152 | 36 | 18 | 64 | 0.575B | 0.575B |
| ESMC 6B (released) | 2560 | 80 | 40 | 64 | 6.352B | 6.352B |
| **ESMC-arch (this work)** | **1728** | **54** | **27** | **64** | **1.939B** | **1.939B** |
| Gemma4-E2B text (arms 2/3) | 1536 | 35 | 8 (GQA, 1 KV) | 256 | ~4.63B | ~1.877B |

(64-token vocab → embedding is negligible, so total ≈ non-emb for the ESMC arm; matching is on
**body / non-embedding** params. ESMC-arch is deeper/narrower than Gemma4-E2B by design — that
contrast is part of Q1. Q3's arm 4 uses the larger E4B as a LoRA base.)

Gemma4-E2B text config (from `google/gemma-4-E2B` config.json): 35 layers, hidden 1536,
intermediate 6144 (gated MLP), 8 attention heads, 1 KV head (MQA), head_dim 256, RoPE,
sliding-window attention (window 512), vocab 262144. **Per-Layer Embeddings (PLE) make E2B's
embeddings (~2.75B) larger than its body (1.877B)** — we use the **text backbone only** (E2B is
multimodal) and match on the **body**. Arms 2/3 replace BOTH the token embedding and the PLE
table with 64-token protein versions + an MLM head, and run attention **bidirectionally**
(`config.is_causal=False`; sliding window becomes symmetric ±512). Arm 3 loads the pretrained
body and re-inits all vocab-indexed embeddings (PLE included) → **body-transfer**, with a longer
adaptation stage (causal→bidirectional + PLE re-init are both OOD for the weights).

Implementation (`src/models_gemma.py`, validated): built on HF `transformers.Gemma4TextModel`
(text backbone only). **Bidirectionality via `config.is_causal=False`** — transformers 5.11 has
native LLM2Vec support that falls back to bidirectional (and symmetric ±512 sliding-window) masks;
also set `use_bidirectional_attention="all"` so fast attention paths honor it. No monkey-patching.
Empirically verified bidirectional (changing a late token shifts an early position's logits;
causal control = exactly 0). Embeddings **untied** (separate `Linear(hidden,64)` MLM head, like
ESMC). Gemma4's Per-Layer-Embeddings (`embed_tokens_per_layer`) is also resized to the 64-token
vocab (NLP-indexed → re-init for arm 3). Treat the released E4B `config.json` as authoritative
(2 KV heads, head_dim 256), not the transformers default. arm-3 adaptation budget: TBD.

## 3. Tokenization
ESM Cambrian sequence tokenizer: 33 tokens = `<cls> <pad> <eos> <unk>` + 20 standard amino acids
+ 5 ambiguity codes (X B U Z O) + 3 separators (. - |) + `<mask>`; standard AAs at ids [4,24).
Embedding width padded to 64. Sequences encoded as `<cls> residues <eos>`. Used identically
across all arms (`src/data.py`; identical to `esm` `SEQUENCE_VOCAB`).

## 4. Training objective
Masked language modeling, 15% of residue positions selected (never `<cls>`/`<eos>`), with the
BERT 80/10/10 rule (80% → `<mask>`, 10% → random standard AA, 10% → unchanged). Loss is
cross-entropy over masked positions; ESMC uses per-sequence weighting so each sequence
contributes equally regardless of length (TBD: apply in train loop). Identical objective across
all three arms.

## 5. Data
Pretraining corpus: UniRef (UniRef50 8.2 GB gz / ~67M clusters; UniRef90 available for
within-cluster members), plus OMG_prot50 (207M metagenomic representatives) for the
diversity/dedup experiments. Sequences length-filtered (min 20) and truncated to the context
length (512 + 2 special tokens for the prototype). Taxonomy (`TaxID=` in UniRef headers) +
NCBI taxdump retained for the species-conditioning experiments. TBD: exact mixture/curriculum,
token budget (single-GPU → fixed sub-ESMC budget; see compute note), dedup/n_eff sampling.

## 6. Optimization
Implemented in `src/train.py` (model-agnostic MLM loop), optimizer construction in `src/optim.py`.
Loss = token-mean cross-entropy over masked positions (ignore_index=-100); gradient clip 1.0 (after
accumulation); bf16 autocast with **fp32 master weights** (do NOT hand-cast). Linear warmup → cosine
decay to 0.1× peak, applied as a shared multiplier to all groups of all optimizers; same token budget,
held identical across arms.

**Round-1 base (arms 1–4 as run): AdamW** (β1=0.9, β2=0.95, weight_decay 0.1), batch 12 / 6,144
tokens/step. This was found to be noisy — far below ESMC's ~4.2M-token batch.

**Next-round base: Muon + gradient accumulation** (`--optimizer muon`, default). Muon (the built-in
`torch.optim.Muon`: canonical Keller-Jordan Newton-Schulz, coeffs (3.4445,−4.775,2.0315), 5 steps,
Nesterov momentum 0.95, decoupled WD 0.1, `adjust_lr_fn="original"`) runs on the **2D body matrices**
(the matched non-embedding quantity — attention/MLP/projection Linears); a paired **AdamW** (β 0.9/0.95)
runs on everything Muon must not touch — the token embedding, Gemma PLE, and output head (vocab-indexed
gathers, not matmuls) plus all norm/bias/scalar params (weight_decay 0 on the 1D group). The split mirrors
`models.body_param_count`'s exclude set exactly. Muon casts only the gradient to bf16 internally; params
and momentum stay fp32. **Gradient accumulation** (`--grad_accum K`) to effective batch ~256–512
(`--steps`/`--warmup` count optimizer steps). The single-AdamW path (`--optimizer adamw`) is retained for
the optimizer ablation. Adopting this is a **fresh re-run of all arms** with a re-tuned LR (Muon ~0.02,
AdamW group ~3e-4; the AdamW-only ablation scales by √batch off 4e-4@batch-12 → ~1.85e-3 @ eff-256,
sweep ~1.4–2.3e-3). The
LR is UNTUNED for proteins — sweep `--muon_lr` before freezing the matched value.

µP LR transfer (proxy d=512/L=16; LR ∝ 1/width·1/√depth, constant LR×WD product) still applies to the
AdamW groups. Loss-scaling note: with `loss/accum` + reduction="mean" and variable per-micro masked-token
counts, the accumulated grad is not the exact token-pooled mean — a small systematic effect applied
identically to every arm (so it cancels in the comparison). TBD: ESMC's per-sequence length weighting.

Validation (smoke): ESMC arm (54.9M µP-proxy, d512/h8/L16) on UniRef50 — loss 4.35→2.58 nats in
300 steps (< ln(20)≈3.0 random baseline), ~5.4 GB GPU. Confirms the arm-1 path end-to-end.

## 7. Evaluation
- ProteinGym variant-effect (substitutions; ESM masked-marginal scoring `logP(mut|ctx) −
  logP(wt|ctx)` — consistent across arms since all are bidirectional MLM).
- Contact prediction (P@L logistic probe on attention/embeddings) — fair across arms.
- Pseudo-perplexity on held-out sequences.

## 8. Software & compute
- Hardware: 1× NVIDIA RTX PRO 6000 Blackwell (96 GB), 24 CPU cores.
- Env `ml` (Gemma/general/dataloader/eval): Python 3.12, PyTorch 2.12+cu130, transformers 5.11.0.
- Env `protein-esm` (ESMC arm, isolated): `esm` 3.3.0 + its pinned Biohub `transformers` fork.
- Data/seq tools: mmseqs2 v18, DIAMOND 2.2.1, seqkit 2.13, prodigal 2.6.3.
- Benchmarks (see `benchmarks.md`): GPU step 128 ms (149M MLM, 32×512); dataloader 4.25M tok/s;
  on-the-fly DIAMOND ~220× too slow → precomputed homolog graph.

## 9. Compute caveat
ESMC-6B used many GPUs × 6.3T tokens; from-scratch arms here run at a fixed, sub-ESMC token
budget on one GPU. Results are *relative* comparisons across arms at matched budget, not absolute
SOTA. Harness validated at small scale (~150M; arm 3 via E2B) before scaling to E4B.
