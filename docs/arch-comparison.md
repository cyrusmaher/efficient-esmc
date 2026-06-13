# Experiment: ESMC arch vs Gemma 4 arch vs pretrained-Gemma4 (proteins)

History: base for the general-LLM arms moved Qwen3.5 → Gemma 4. Qwen3.5 was dropped because
it is a Gated-DeltaNet linear/SSM hybrid (18 of 24 layers in the 2B), which cannot be cleanly
bidirectionalized for MLM (the recurrent layers need a custom bidirectional-SSM, OOD for the
pretrained weights). Gemma 4 does clean bidirectional MLM via `config.is_causal=False`.

## Questions
- **Q1 — architecture:** does a protein-specialized arch (ESMC) beat a general-LLM arch
  (Gemma 4) when both are trained from scratch on proteins, matched for parameters?
- **Q2 — cross-modal transfer:** does *human-language* pretraining transfer to proteins?
  (Gemma4 from-scratch vs the released pretrained checkpoint, same arch.)
- **Q3 — compute allocation (time-matched):** at equal training *wall-clock*, does cheaply
  LoRA-adapting a *larger* pretrained model beat training the small specialist from scratch?

## Arms — anchored at Gemma 4 E2B (~2B); Q1/Q2 matched on NON-embedding params
1. **ESMC-arch / scratch** — the authors' `esm.models.esmc.ESMC` class (not reimplemented), at
   **d_model 1728 / 27 heads / 54 layers = 1.94B** (their scaling rule: head_dim 64,
   d_model/n_layers=32), matching Gemma4-E2B's **1.877B body**. Already a bidirectional MLM
   encoder → no conversion; masking dataloader + its RegressionHead. Env `protein-esm`.
2. **Gemma4-E2B-arch / scratch** — released Gemma4 E2B (2B) config, random init, protein vocab
   + MLM head, **bidirectional** (`config.is_causal=False`). HF class. Env `ml`.
3. **Gemma4-E2B pretrained (converted)** — load the released E2B backbone, convert to a
   bidirectional MLM encoder, re-init token embedding AND Per-Layer-Embeddings (PLE) + add MLM
   head for the protein vocab, then continue-train.
   PLE caveat: E2B = 1.877B body + ~2.75B token/per-layer embeddings; the embeddings are
   NLP-token-indexed and cannot transfer, so arm 3 is **body-transfer** (FPT-style) — keeps the
   ~1.88B transformer body, re-learns all vocab-indexed embeddings. Budget a longer adaptation
   (the body was trained expecting meaningful PLE).
4. **LoRA-adapt larger base / time-matched (Q3)** — freeze a *larger* pretrained base (Gemma4-E4B,
   4B), add LoRA on attn/MLP + train new protein I/O (embedding, PLE, MLM head) in full;
   bidirectional MLM. Run **wall-clock-matched to arm 1** (measure both step times, equalize
   seconds; LoRA doesn't cut the forward — forward time is the currency, so the big base runs
   fewer steps). Essentially an FPT-with-adapters probe. Report vs both wall-clock and tokens-seen.

Arms 2 and 3 share identical code; they differ ONLY in initialization → clean isolation of Q2.

### Arm 4 (gemma-letter, keep-everything) — maximal-transfer control
A separate, curiosity-but-comparable control that pushes transfer to its limit. Where arm 3
re-inits the token embedding + Per-Layer-Embeddings + adds a fresh MLM head (body-transfer),
**arm 4 keeps 100% of the pretrained Gemma-4-E2B**: the body, the NLP **letter-embeddings**, the
Per-Layer-Embeddings, AND the **tied LM head** over the full 262144-token NLP vocab. NOTHING is
reinitialized. Only TWO things change vs the released LLM:
- **objective:** bidirectional MLM (`config.is_causal=False`, same machinery as arms 2/3), and
- **I/O convention:** protein sequences are fed **per-letter** — each amino acid is one Gemma
  single-char token (`tokenizer.convert_tokens_to_ids("M")` etc.; all 20 AAs + ambiguity codes
  are single tokens, ids ~236773–236953) — and **predictions are restricted to amino acids**.

Mechanics (drop-in + loss-comparable):
- *Input translation.* The existing 33-token packed/streaming dataloaders are reused **unchanged**.
  A static `PROTEIN_TO_GEMMA` map (built over `data.VOCAB`) translates each protein-vocab id to a
  Gemma id on-device: the five ESMC specials → Gemma specials (`<cls>`→`<bos>`2, `<pad>`→0,
  `<eos>`→1, `<unk>`→3, `<mask>`→4); every AA/ambiguity letter and the separators (. - |) → their
  Gemma single-char piece id; anything with no single token → `<unk>`.
- *Model.* The full pretrained `Gemma4ForCausalLM` runs bidirectionally over the **whole** 262144
  vocab (tied head intact), producing `(B,T,262144)` logits. Packing isolation uses the same 4D
  block-diagonal mask from `seq_id` as the other Gemma arms (no cross-segment leak).
- *Output remap.* The 262144-wide logits are **gathered** into a `(B,T,64)` tensor laid out in the
  protein vocab (column *j* = the Gemma logit at `PROTEIN_TO_GEMMA[j]`). The AA restriction is then
  applied **only at eval/scoring time** (`model.eval()`): every non-AA column (separators, specials,
  padded 33..63) is forced to −1e4 so predictions live on the **25 valid residues** (20 standard + 5
  ambiguity codes) — the "clip predictions to valid AAs" the experiment is built around. During
  **training** the gathered logits are returned **unclipped**, on the same **64-wide** support as the
  other arms, for two reasons: (1) *comparability* — the ESMC/Gemma arms train over their full 64-column
  head, so arm 4's cross-entropy must see the same-width softmax (clipping to 25 would make its loss
  artificially lower); and (2) *stability* — the masker can select a non-AA target (`data.SPECIAL_IDS`
  excludes only CLS/PAD/EOS/MASK, so a `<unk>` residue or a separator may be masked), and a clipped
  −1e4 target column would spike the loss to ~1e4. So the train-loop cross-entropy (labels = protein AA
  ids, `ignore_index=-100`) and the ProteinGym masked-marginal scorer both run **UNCHANGED**: training
  loss ≈ ln(64) at random init (same scale as the other arms), eval predictions restricted to AAs.

What it isolates: **keeping the pretrained NLP letter-embeddings (arm 4) vs re-initializing them
(arm 3)** — the value of the model's native single-character embeddings as a protein prior. It is a
*separate/curiosity* arm (not part of the matched-param Q1/Q2/Q3 grid: it keeps E2B's full
embeddings/PLE/head rather than the protein-vocab versions), but its loss and variant scores live on
the same scale, so it is read alongside the others. Factory: `build_model("gemma-letter", ...)`;
`matched-e2b` loads the real pretrained E2B via `from_pretrained` (no embedding/head swap, vocab not
shrunk), `matched-small` is a small random full-NLP-vocab Gemma for fast CPU mechanics tests.
(Naming note: "arm 4" is overloaded — the LoRA Q3 probe above and this keep-everything control are
distinct experiments that happen to share the index.)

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

## Decisions (locked 2026-06-12, updated for E2B anchor + Q3)
- **Base model:** Gemma 4 (does clean bidirectional MLM; Qwen3.5 dropped for linear/SSM attention).
- **Scale (Q1/Q2):** anchor **Gemma4 E2B (~2B)** — smallest released size, so all three arms incl.
  pretrained transfer are real and cheap. Match: Gemma4-E2B body = **1.877B**; ESMC-arch =
  **d1728/h27/L54 = 1.94B** (+3%, via their scaling rule). (Earlier E4B reasoning above is the
  trail that led here; E2B supersedes it.)
- **Objective:** **bidirectional MLM for all** (15% masking).
- **Q3 arm:** LoRA-adapt a *larger* base (Gemma4-E4B 4B), wall-clock-matched to arm 1; FPT-style
  (frozen base + adapters + new protein I/O). Reuses the same dataloader/eval/bidirectional path.
- Arm 3 is **body-transfer** (PLE re-init) — see arm 3 note above.

Still open / to decide at build time:
- Tie vs untie embeddings (Gemma ties; ESMC unties).
- Arm-3 adaptation budget (longer, due to PLE re-init).
- Q3: LoRA rank; which base size to LoRA (E2B vs E4B sweep); whether to also unfreeze a few layers.
