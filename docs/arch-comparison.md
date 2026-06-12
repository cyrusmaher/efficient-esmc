# Experiment: ESMC arch vs Qwen3.5 arch vs pretrained-Qwen3.5 (proteins)

## Questions (this design answers two at once)
- **Q1 — architecture:** does a protein-specialized arch (ESMC) beat a general-LLM arch
  (Qwen3.5) when both are trained from scratch on proteins, matched for parameters?
- **Q2 — cross-modal transfer:** does *human-language* pretraining transfer to proteins?
  (Qwen3.5 from-scratch vs the released pretrained checkpoint, same arch.)

## Arms (matched on NON-embedding params — see scale note)
1. **ESMC-arch / scratch** — ESMC block design (pre-LN, RoPE, SwiGLU, QK-norm, √n_layers
   residual scaling, head_dim 64, bias-free), protein vocab. We implement this ourselves.
2. **Qwen3.5-arch / scratch** — a released Qwen3.5 *dense* config, randomly initialized,
   protein vocab + head. Use the HF `transformers` Qwen3.5 model class (random init).
3. **Qwen3.5 pretrained** — the released dense checkpoint, with embedding + LM head replaced
   for the protein vocab, then continued-trained. `from_pretrained` + reinit I/O.

Arms 2 and 3 share identical code; they differ ONLY in initialization → clean isolation of Q2.

## Critical decisions

### (THE fork) Objective / attention paradigm
Qwen3.5 is **causal-AR** with **Gated-DeltaNet hybrid** attention (linear blocks alternating
3:1 with full attention). ESMC is **bidirectional MLM**. Arm 3 is only meaningful if we keep
Qwen's causal-AR nature — that's the regime it was pretrained in.
- **Recommended: train all three as causal-AR decoders.** Arm 1 then uses ESMC's
  *architecture* run causally, NOT the released bidirectional-MLM model. Caveat: this
  handicaps ESMC's design intent (bidirectional context is its point), but it's the only way
  to keep all three comparable AND make Q2 valid. Precedent that causal protein LMs work:
  ProGen2, RITA, ProtGPT2.
- Alternative: bidirectional MLM for all, converting Qwen via LLM2Vec-style bidirectional
  masked training. But arm 3's causal pretraining is then used out-of-distribution → muddier.

### Base-model choice for the general-LLM arms (Qwen3.5 vs Gemma 4)
- **Gemma 4 (recommended for a clean Q1):** conventional attention transformer (local/global
  full attention interleave, QK-norm, RMSNorm, GQA). Close to ESMC → "protein arch vs general
  LLM arch" is an attention-vs-attention contrast, and it's feasible to hand-implement.
  Apache 2.0. Sizes: E2B (2B), E4B (4B), 26B-MoE-A3.8B, 31B dense (released Mar 2026).
- **Qwen3.5:** Gated-DeltaNet *linear* hybrid attention (3:1 linear:full). Exotic and hard to
  reimplement, and it conflates "ESMC vs general LLM" with "full vs linear attention." Use
  only if the question is specifically whether the linear-attention frontier works for proteins.

### Scale — note there is NO clean ~6B dense base model right now
Closest dense pretrained checkpoints to ESMC-6B: ~4B (**Gemma4 E4B**, Qwen3.5 4B); next is ~9B+.
So arm 3 cannot exactly match ESMC-6B with a dense base.
- **Recommended anchor: Gemma4 E4B (4B dense)** — near ESMC's 6B tier, real weights, matchable.
- If from-scratch compute is tight: drop to **E2B (2B)**.
- Capacity-matched alternative: Gemma4 26B-MoE-A3.8B for arm 3 — but MoE-vs-dense muddies it.
- Match arms 1–2 to the chosen base's **non-embedding** param count (the NLP vocab embedding is
  huge and vanishes under the ~64-token protein vocab, so total-param matching is misleading).

### Compute caveat (sets expectations)
ESMC-6B used many GPUs × 6.3T tokens; we cannot match that from scratch on one Blackwell. This
is a **controlled comparison at a fixed, sub-ESMC token budget** (e.g., tens of B tokens) — the
*relative* differences between arms are the result, not absolute SOTA. This regime actually
favors arm 3: a pretrained prior matters most when the protein-training budget is constrained,
which is the realistic setting here.

### Qwen3.5 GDN implementation
Reimplementing Gated-DeltaNet hybrid attention from scratch is a real lift. Don't — reuse the
official HF model class for arms 2 (random init) and 3 (pretrained). Only ESMC's arch (standard
blocks) is hand-written. Verify the HF class supports the chosen dense checkpoint.

### Embedding reinit (arm 3)
Replace token embedding (NLP→protein vocab) and output head. Recipe: warmup-train the new I/O
with the body frozen (~hundreds of steps) to align, then unfreeze full model. Keep RoPE as-is.
Decide tie vs untie (Qwen small ties; ESMC unties).

### Matched protein data + token budget
Same UniRef50-based data and the same protein-training token budget for all three. Arm 3's NLP
pretraining is the "free prior" under test, so **arm 2 vs arm 3 isolates transfer value at
equal protein-compute.**

## Evaluation (objective-appropriate)
- **ProteinGym** variant effect — AR scoring (left-to-right conditional / sequence likelihood).
- **Contact prediction** — note causal models are weaker here (no bidirectional context);
  informative as a structure probe.
- Perplexity / pseudo-perplexity.

## Prior art
- Lu et al. 2021, "Pretrained Transformers as Universal Computation Engines" (FPT) — the
  precedent for Q2 (language→other-modality transfer with frozen pretrained transformers).
- LLM2Vec (BehnamGhader et al. 2024) — decoder→encoder conversion (for the MLM alternative).
- ProGen2 / RITA / ProtGPT2 — causal protein LMs (precedent that arm-1-as-causal is viable).

## Open decisions (need sign-off)
- Base model for general-LLM arms: **Gemma 4** (recommended) vs Qwen3.5.
- Scale: **Gemma4 E4B (4B)** (recommended) vs E2B (2B), given no clean 6B dense exists.
- Objective paradigm: **causal-AR-for-all** (recommended) vs bidirectional-MLM-for-all.
- A 4th arm? (ESMC-arch *bidirectional MLM*, its native setting) — tests "is ESMC's edge the
  architecture or the bidirectional objective?" Cheap add, strengthens interpretation.
