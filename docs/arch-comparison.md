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

### Scale
Arm 3 needs a **released** Qwen3.5 size. Dense options: 0.8B / 2B / 4B. Recommend **0.8B**
(cheapest, matches our ~600M prototype tier). Match arms 1–2 to its non-embedding param count.
Note: Qwen's NLP vocab (~150K) embedding is huge; with the ~64-token protein vocab the
embedding nearly vanishes, so **match on non-embedding params**, not total.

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
- Objective paradigm: causal-AR-for-all (recommended) vs bidirectional-MLM-for-all.
- Scale: Qwen3.5-0.8B (recommended) vs 2B.
- A 4th arm? (ESMC-arch *bidirectional MLM*, its native setting) — tests "is ESMC's edge the
  architecture or the bidirectional objective?" Cheap add, strengthens interpretation.
