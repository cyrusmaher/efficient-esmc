# Experiment: ESMC arch vs Qwen3.5 arch vs pretrained-Qwen3.5 (proteins)

## Questions (this design answers two at once)
- **Q1 — architecture:** does a protein-specialized arch (ESMC) beat a general-LLM arch
  (Qwen3.5) when both are trained from scratch on proteins, matched for parameters?
- **Q2 — cross-modal transfer:** does *human-language* pretraining transfer to proteins?
  (Qwen3.5 from-scratch vs the released pretrained checkpoint, same arch.)

## Arms (matched on NON-embedding params — see scale note)
1. **ESMC-arch / scratch** — the authors' released `esm.models.esmc.ESMC` class (not
   reimplemented), instantiated at **d_model 2176 / 34 heads / 68 layers = 3.91B non-emb**
   (their scaling rule: head_dim 64, d_model/n_layers=32). Already a bidirectional MLM encoder,
   so no conversion — just our masking dataloader + its RegressionHead. Runs in the `protein-esm` env.
2. **Gemma4-E4B-arch / scratch** — the released Gemma4 E4B (4B dense) config, randomly
   initialized, protein vocab + MLM head, **bidirectional attention**. HF model class, random init.
3. **Gemma4-E4B pretrained (converted)** — load the released E4B checkpoint, **convert to a
   bidirectional MLM encoder** (LLM2Vec-style: drop the causal mask, swap embedding + add MLM
   head for the protein vocab), then continue-train with MLM. The causal→bidirectional switch
   is OOD for the weights but a short MLM adaptation recovers it (LLM2Vec precedent).

Arms 2 and 3 share identical code; they differ ONLY in initialization → clean isolation of Q2.

## Critical decisions

### Objective / attention paradigm — LOCKED: bidirectional MLM for all
All three arms train as **bidirectional MLM encoders** (15% masking), matching ESMC's native
setting and how protein representation models are actually used. Benefits: contact prediction
is a fair eval (all bidirectional), and ProteinGym scoring is the consistent ESM-style masked
marginal across arms.
- Arm 1 (ESMC-arch) and arm 2 (Gemma4-arch from scratch): bidirectional from init — just a
  non-causal attention mask + MLM head.
- Arm 3 (pretrained Gemma4): **LLM2Vec-style conversion** — Gemma4 was pretrained causally, so
  enabling bidirectional attention is OOD for the weights; a short MLM adaptation phase recovers
  and surpasses (LLM2Vec, BehnamGhader et al. 2024). Budget an explicit adaptation stage before
  the matched-budget comparison.
- Note: Gemma4's local/global sliding-window attention becomes symmetric (bidirectional) within
  each window — keep the window pattern, drop the causal direction.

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

### Implementation: reuse, don't reimplement (both sides)
- ESMC arm: import `esm.models.esmc.ESMC` (env `protein-esm`). Nothing hand-written.
- Gemma arms: HF `transformers` Gemma4 model class (env `ml`) — random init (arm 2) /
  `from_pretrained` (arm 3), with a non-causal attention mask + protein MLM head.
(If we later add the Qwen3.5 linear-attention probe, likewise reuse its HF class — its
Gated-DeltaNet attention is not worth reimplementing.)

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

## Decisions (locked 2026-06-12)
- **Base model:** Gemma 4 (clean attention-vs-attention contrast with ESMC; easy to implement).
- **Scale:** Gemma4 **E4B (4B dense)** — closest dense to ESMC's 6B tier (no clean 6B exists).
- **Objective:** **bidirectional MLM for all three arms** (15% masking).
- Arm 3 = pretrained Gemma4-E4B converted to a bidirectional MLM encoder (LLM2Vec-style).

Still open / to decide at build time:
- Tie vs untie embeddings (Gemma ties; ESMC unties).
- Adaptation-stage budget for arm 3 before the matched comparison.
- Optional Qwen3.5 linear-attention probe as a later add.
