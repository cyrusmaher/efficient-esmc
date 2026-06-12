# Methods (living document — accumulates decisions for the eventual paper)

Last updated 2026-06-12. Rationale/alternatives live in `arch-comparison.md`; this file is the
precise, reproducible record. "TBD" marks choices not yet finalized.

## 1. Study design
Controlled comparison of protein masked language models, matched on non-embedding parameters
(~3.85B), all trained as **bidirectional MLM encoders**:
- **Arm 1 — ESMC-arch (from scratch).** The ESM Cambrian architecture (Candido et al., bioRxiv
  2026.06.03.729735), instantiated at the matched size.
- **Arm 2 — Gemma-arch (from scratch).** The Gemma 4 E4B text architecture, randomly
  initialized, made bidirectional with an MLM head.
- **Arm 3 — Gemma pretrained (transfer).** The released Gemma 4 E4B text backbone, converted to
  a bidirectional MLM encoder (LLM2Vec-style) and continued-trained on proteins.

Questions: (Q1) protein-specialized vs general-LLM architecture at matched params; (Q2) whether
human-language pretraining transfers to proteins (arm 2 vs arm 3, same architecture).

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
| **ESMC-arch (this work)** | **2176** | **68** | **34** | **64** | **3.908B** | **3.907B** |
| Gemma4-E4B text (arms 2/3) | 2560 | 42 | 8 (GQA, 2 KV) | 256 | ~4.5B | ~3.85B |

(64-token vocab → embedding is negligible, so total ≈ non-emb for the ESMC arm; matching is on
non-embedding params. ESMC-arch is deeper/narrower than Gemma4-E4B by design — that contrast is
part of Q1.)

Gemma4-E4B text config (from `google/gemma-4-E4B` config.json): 42 layers, hidden 2560,
intermediate 10240 (gated MLP), 8 attention heads, 2 KV heads (GQA), head_dim 256, RoPE,
all-layer sliding-window attention (window 512), vocab 262144. We use the **text backbone only**
(E4B is multimodal). Arms 2/3 replace the 262k-vocab embedding + LM head with the 64-token
protein vocab + MLM head, and run attention **bidirectionally** (sliding window becomes symmetric
±512). Arm 3 additionally loads pretrained weights and runs an LLM2Vec-style adaptation stage
(causal→bidirectional is OOD for the weights; a short MLM phase recovers it).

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
Implemented in `src/train.py` (model-agnostic MLM loop): AdamW (β1=0.9, β2=0.95, weight_decay
0.1), gradient clip 1.0, bf16 autocast. Loss = token-mean cross-entropy over masked positions
(ignore_index=-100). At smoke scale: linear warmup (20 steps) → cosine decay to 0.1× peak; swap
to full WSD + µP LR transfer (proxy d=512/L=16; LR ∝ 1/width·1/√depth, constant LR×WD product)
for full runs. Held identical across arms; same token budget. TBD: ESMC's per-sequence length
weighting (not yet applied — current loss is plain token-mean).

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
