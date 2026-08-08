# Protein LM Pretraining — Improvement Roadmap

Goal: improve on ESMC ("Language Modeling Materializes a World Model of Protein Biology",
Candido et al., bioRxiv 2026.06.03.729735). Vehicle: a minimal protein-MLM prototype on
nanoGPT to test ideas cheaply, then scale.

## Baseline (ESMC) — already-modern recipe
Pre-LN, RoPE, SwiGLU, **QK-norm**, **µP** (proxy d=512/L=16, LR∝1/width·1/√depth), **WSD**
LR schedule, **√n_layers** residual down-scaling, bias-free, head_dim 64, full MHA (encoder),
33-token vocab padded to 64, 15% MLM. 300M/600M in bf16, **6B in FP8**. Sizes 333M/575M/6.35B,
all trained on the same ~6.3T tokens (4.2M batch × 1.5M steps), 2-stage data curriculum
(Stage 1: ctx 512, ~65% metagenomic; Stage 2: ctx 2048, ~63% UniRef).

## Findings that ground the work
- tokens:param ≈ 18,900 / 11,000 / 990 for 300M/600M/6B — deliberate inference-optimal
  over-training (their scaling fit: P@L-LR = 0.115·log10(FLOPs) − 1.982, R²=0.99).
- Their own curves: 300M/600M **plateau by ~250k of 1.5M steps** (over-trained); **6B still
  improving at 1.5M with no diminishing returns** → the 6B is the *under-resourced* model.
- MLM mask coverage ≈ **1.1× per residue** over the whole run (~6.3T tokens / ~0.8T unique
  residues × 15%) → NOT over-repeated. Lever is *unique data + capacity*, not fewer epochs.
- Public `evolutionaryscale/esm` repo is **inference/SDK only** — no pretraining dataloader,
  clustering, or masking. Must reimplement from paper §A.1.2–A.1.3.

## Directions (priority order)
1. **Feed the 6B more** — capacity not saturated: more unique data + steps; MoE successor
   (fine-grained experts + shared, aux-loss-free) to keep single-forward inference cheap.
2. **Unique-sequence diversity** — go beyond the 2.46B clusters (UniRef 83M / MGnify 372M /
   JGI 2B @70% id) with Logan (3.0B nr@90%) / OMG (3.3B). Quality-gate (AMPLIFY caution).
3. **Optimizer: Muon** — the one mainstream-2025 lever ESMC skipped (~1.5× sample efficiency).
   **ADOPTED as the next-round base** (built-in `torch.optim.Muon` on the 2D body + AdamW on
   embeddings/PLE/heads/norms; `src/optim.py`), together with **gradient accumulation** to
   effective batch ~256–512 (round-1's batch-12 / 6,144-tok was too noisy). LR re-tuned (sweep
   `--muon_lr`, ~0.02). See docs/METHODS.md §6.
4. **Single-GPU ESMC-6B distillation (near-term)** — use the largest local teacher
   (`ESMC_6B_202412` / `esmc_6b`) to cache masked-position logits, then train 150M BF16
   JAX and PyTorch ESMC-library students on identical cached targets. First gate is pipeline
   stability, finite CE/KL, decreasing KL, cache hash parity, and dashboard compatibility over
   smoke tests plus 3h pilots; compare against existing 150M BF16 non-distilled baselines before
   generating multi-day-scale cache.
5. **Sequence selection / dedup** — decouple the two jobs a single 70% threshold conflates
   (distributional balance vs preserving within-family comparative signal):
   - n_eff **phylogenetic reweighting** within clusters (keep members, downweight dense clades);
   - **homolog-set conditioning** (PoET-style sequences-of-sequences);
   - revisit threshold + the *within-cluster sampling policy* (paper is ambiguous on it).
6. **Species / lineage conditioning** — hierarchical taxonomy token + **conditioning dropout**
   (CFG-style, steerable, not a crutch). Payoff: variant-effect. Diagnostic: does the gain
   shrink with model scale / sequence length? (tests "already-implicit" hypothesis).
7. **Codon-aware pretraining (NEW)** — model coding *nucleotides* / codons jointly with AA to
   capture signal the amino-acid sequence discards: **synonymous codon usage** (per-organism
   fingerprint, translational pressure) and the **dN/dS** selection signal. Sources with an
   explicit protein↔CDS mapping: **JGI/IMG** or **ENA** nucleotide CDS; or call genes on Logan.
   NOTE: OMG *translates* its CDS (only intergenic is nucleotide) → lacks within-gene codon
   signal, so it's not a shortcut here. Design options:
     (a) codon vocabulary (61 sense + stop + specials) instead of AA tokens;
     (b) dual-stream joint AA+codon (shared positions, two heads);
     (c) auxiliary codon-prediction head on an AA backbone.
   Ties to #6: codon bias *is* a learned per-organism quantity → species + codon reinforce.
   Costs: ~3× sequence length; noisy metagenomic gene calls; subtle signal. Test small first.
8. **Objective: mask-rate tuning** — 15%→~30% (ModernBERT) or scheduled; raises supervision
   per residue without more tokens — exactly what a data-limited regime wants. Cheap.
9. **Throughput: unpadding + sequence packing** (ModernBERT-style) for high length-variance
   protein batches → more unique passes per FLOP, funds #2.
10. **Unaligned-homolog cross-attention LM (PoET-style + DeepSeek-efficient) (NEW)** — fix slow
   single-sequence MLM by **concatenating K≈8–16 retrieved, unaligned homologs** into one
   query-first sequence-of-sequences and letting cross-attention learn the soft correspondence
   (no MSA). Bidirectional MLM: mask 15% of the query (+ light 5% context denoising), predict
   conditioned on the homologs. Made tractable by DeepSeek-style efficient long-context attention:
   **two-axis decoupled RoPE** (within-block sequential + **order-invariant** inter-block) and a
   **tiered attention** — full within-block + **DSA learned-top-k** cross-block (MLA on the cross
   tier, off the critical path). UniRef-cluster homologs for training (free, precomputed),
   MMseqs2/dense retrieval at inference. Grounded in PoET (arXiv:2306.06156), E1
   (biorxiv 2025.11.12.688125), RAG-ESM (biorxiv 2025.04.02.646805), ProtMamba
   (biorxiv 2024.05.24.595730), DeepSeek MLA (arXiv:2405.04434) and DSA (arXiv:2512.02556).
   The bet is **sample efficiency** (~K× tokens but ~1.4K× attn-FLOPs/example): win iff it beats a
   **matched-FLOPs ESMC control** on query-MLM loss + ProteinGym. Run as a **separate study** from
   Q1/Q2 (changes the *input regime*, not the arch); make-or-break metric is the homolog-ablation
   delta. Subsumes/expands the "homolog-set conditioning (PoET-style)" sub-bullet of #4. Full
   design: `docs/homolog-attention-design.md`.

## Experiment harness
- Minimal protein-MLM on nanoGPT (~/projects/nanoGPT). Reuse ESMC tokenizer
  (`~/projects/esm/esm/tokenization`, 33-token vocab). 15% MLM masking; cluster-level sampling
  with n_eff weights + lineage tags; optional codon vocab variant.
- Eval: **ProteinGym** (variant effect — primary), contact prediction (structure — expect ~null
  for sequence-selection / lineage / codon studies, which *isolates* the fitness signal),
  pseudoperplexity.
- Beyond MLM for distillation: ProteinGym masked-marginal scoring, contact/P@L if feasible,
  cache/teacher reproducibility checks, and downstream score per GPU-hour so lower MLM/KL does
  not get mistaken for useful biological transfer by itself.
- Mirror paper's scaling sweep at small scale: ~50M and ~400M (Table S4).

## Data — see DATA.md for the prioritized download plan.
