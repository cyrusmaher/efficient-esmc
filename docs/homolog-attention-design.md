# Unaligned-Homolog Cross-Attention Protein MLM (CHAMP)

Last updated 2026-06-12. Status: **design / proposal** (no code yet). This is a *separate study* from
the Q1/Q2 architecture comparison in `arch-comparison.md` — it changes the **input regime**
(homolog-augmented), not the single-sequence architecture. See ROADMAP direction "Unaligned-homolog
cross-attention LM".

## Summary

The slow part of single-sequence protein MLM (ESMC) is that coevolution/conservation signal must be
distilled out of billions of *independent* sequences seen one at a time. Instead of paying the
prohibitive cost of MSA-aligned models (MSA Transformer / Evoformer), **CHAMP** (Cross-attention
Homolog-Augmented Masked Protein model) concatenates a set of *retrieved, unaligned* homologs into one
long "sequence-of-sequences" and lets cross-attention learn the soft correspondence between them
(PoET-style), made tractable at length by DeepSeek-style efficient long-context attention (decoupled
RoPE + a DSA learned-top-k cross-block tier, with MLA available for KV compression). The model is a
**bidirectional MLM**: it masks the query sequence and predicts it conditioned on K≈8–16 unaligned
homologs, with a light auxiliary context-denoising loss to stop the cross-attention from collapsing to
homolog-ignoring. The central bet is **sample efficiency, not peak accuracy** — pay ~K× tokens/example
to inject a comparison signal that single-sequence MLM only learns slowly, and win if FLOPs-to-target
query-MLM accuracy drops. No published work has yet demonstrated *faster convergence* from homolog
concatenation, so this study exists precisely to fill that gap.

## Literature grounding (verified)

Each claim below was checked against the primary source; URLs are the canonical landing pages.

- **PoET — sequences-of-sequences + tiered, order-invariant attention.** PoET models whole protein
  families autoregressively as a "sequence-of-sequences," using a Transformer layer that attends
  *sequentially within* sequences but *order-invariantly between* sequences, which lets it extrapolate
  to context lengths well beyond training. Trained over tens of millions of sequence clusters; SOTA on
  deep-mutational-scanning variant prediction across MSA depths. This is the backbone idea CHAMP
  borrows (input format, within/between tiering, order invariance, cluster-derived homolog sets).
  arXiv:2306.06156 (NeurIPS 2023). https://arxiv.org/abs/2306.06156
- **E1 — retrieval-augmented protein *encoder* with block-causal multi-sequence attention.** E1
  conditions on retrieved homologs by concatenating sequences (each wrapped in start/end special
  tokens) and trains a standard MLM. Attention alternates: most layers are *intra-sequence* (each
  sequence **restarts position IDs at 1**), and every third layer is a **global block-causal**
  multi-sequence layer using *absolute* position over the full concatenation. CHAMP adopts E1's
  restartable within-block position IDs and per-sequence delimiters; it diverges by making the
  cross-block tier *order-invariant* (PoET-style) rather than block-causal/absolute. bioRxiv
  2025.11.12.688125. https://www.biorxiv.org/content/10.1101/2025.11.12.688125v1
  - **E1 is the closest prior work — it validates the bet AND confirms our white space** (read in
    full + repo `github.com/Profluent-AI/E1`). Released results to BEAT (150M/300M/600M, 4T tokens):
    ProteinGym Spearman — E1-600M single-seq **0.420** (> ESM2-650M 0.414, ESMC-600M 0.405),
    +homologs **0.477** (> PoET 0.470, MSA Pairformer 0.45); the RA gain is largest exactly where
    it should be — **low MSA-depth / orphan families** (virus 0.254→**0.500**). Long-range contacts:
    E1-600M single-seq **0.512** P@L *beats ESM2-3B (0.434) & ESMC-300M (0.425)*, +homologs 0.541.
    Inference is the flexible single-seq-OR-RA mode (ensemble 15 prompts over length × query-similarity).
  - **White space (confirmed from the E1 repo):** E1's efficiency is *alternating local/global*
    (block-causal every 3rd layer) implemented with stock `flex_attention`/`varlen_flex_attention` —
    **no MLA, no DSA, no learned sparsity.** So CHAMP's DeepSeek-efficient cross-block tier (DSA
    top-k that *learns the soft alignment* + MLA KV-compression) is genuinely unexplored, and is the
    lever for (a) more homologs / longer context, (b) scaling past E1's 600M. E1 is our concrete
    baseline + a drop-in matched-arch control.
- **RAG-ESM — condition a pretrained ESM2 on homologs via cross-attention; alignment emerges.** Adds a
  minimal number of cross-attention parameters to let ESM2 attend to retrieved homologs; RAG-ESM models
  **outperform larger ESM2 on masked amino-acid prediction**, and **sequence-alignment capability
  spontaneously emerges in specific cross-attention heads**. This is the key evidence that *implicit
  alignment can emerge in cross-attention* without an explicit MSA — the encouraging-but-not-guaranteed
  premise for CHAMP's cross-block tier. bioRxiv 2025.04.02.646805 (PRX Life 2025).
  https://www.biorxiv.org/content/10.1101/2025.04.02.646805v1
- **ProtMamba — homology-aware, alignment-free, concatenated homologs, length warmup.** Trains on
  *concatenated homologous sequences* (fill-in-the-middle, combining AR + MLM) with a Mamba SSM
  backbone for very long context (hundreds of sequences). Demonstrates that a small model
  (≈107M reported) conditioned on homologs is competitive with much larger single-sequence ESM-2,
  supporting CHAMP's sample-efficiency thesis; also the precedent for context-length warmup. bioRxiv
  2024.05.24.595730 (Bioinformatics 2025). https://www.biorxiv.org/content/10.1101/2024.05.24.595730v1
- **DeepSeek-V2 — Multi-head Latent Attention (MLA).** Low-rank key-value *joint compression* into a
  latent vector; reduces the KV cache by **93.3%** vs MHA while matching/beating its quality. Uses a
  **decoupled-RoPE** split (some dimensions carry RoPE, the compressed path does not), which is exactly
  the mechanism CHAMP reuses to split within-block sequential RoPE from order-invariant inter-block
  position. Note MLA's headline benefit is *autoregressive decode* KV-cache amortization, which a
  bidirectional encoder cannot exploit — see §5. arXiv:2405.04434. https://arxiv.org/abs/2405.04434
- **DeepSeek-V3.2 — DeepSeek Sparse Attention (DSA) + Lightning Indexer.** Introduces DSA: a lightweight
  "lightning indexer" scores query–key relevance, **top-k** key blocks are selected, and fine-grained
  attention runs only over them ("index → select → attend"), turning ~quadratic attention roughly
  linear in long context. CHAMP uses this learned-top-k selector as its *cross-block* tier. Caveats
  (verified from the paper's framing): DSA is tuned for very long context (top-k ≈ 2048 over 128K), and
  reaches parity only after a substantial sparse-adaptation training phase — so at our ~8K lengths the
  savings and the indexer's trainability are both weaker. arXiv:2512.02556.
  https://arxiv.org/abs/2512.02556
- **Decoupled-RoPE / MLA mechanics (secondary, explanatory).** A clear write-up of MLA's RoPE-carrying
  vs. NoPE split, which CHAMP's two-axis positional scheme mirrors. planetbanatt.net/articles/mla.html —
  https://planetbanatt.net/articles/mla.html
- **Protriever — end-to-end differentiable homology retrieval (v2 option).** Learns to retrieve homologs
  while training for the downstream task; SOTA among sequence-based fitness models and ~2 orders of
  magnitude faster than MSA retrieval via vector search. A v2 path to make CHAMP's retrieval task-aware;
  v1 keeps retrieval decoupled for a clean experiment. arXiv:2506.08954 (ICML 2025).
  https://arxiv.org/abs/2506.08954
- **Fast, alignment-free retrieval at scale.** GPU-accelerated MMseqs2 gives large speedups for homology
  search / MSA generation (reported **176×** vs JackHMMER+HHblits for AF2 MSA generation; Nature Methods
  s41592-025-02819-8 — https://www.nature.com/articles/s41592-025-02819-8). Dense Homolog Retriever (DHR)
  is a PLM + dense-retrieval method up to **28,700× faster than HMMER** (Nature Biotechnology
  s41587-024-02353-6 — https://www.nature.com/articles/s41587-024-02353-6). These make inference-time
  homolog retrieval cheap *without ever building an MSA*. (The per-query ~0.475 s figure sometimes cited
  for GPU-MMseqs2 is from NVIDIA's benchmark blog and is configuration-dependent — treat as approximate.)
- **Single sequences already encode coevolution (the central risk).** ESM-2's representations store
  pairwise coevolutionary statistics learned from single sequences (categorical-Jacobian analysis,
  MRF-like). If single-sequence MLM already extracts coevolution efficiently enough at scale, CHAMP's
  K× token tax may not pay off — this is the scientific risk the study tests. PNAS 2406285121, "Protein
  language models learn evolutionary statistics of interacting sequence motifs."
  https://www.pnas.org/doi/10.1073/pnas.2406285121

**What is NOT in the literature (genuinely novel here, must be ablated):** an **order-invariant
inter-block RoPE + query/context track embedding for a *masked* (not autoregressive) model** (PoET is
AR; E1's global layers are block-causal/absolute), and a **DSA learned-top-k selector used as the
cross-homolog tier** to discover *corresponding* positions across *unaligned* homologs (RAG-ESM shows
alignment *can* emerge in full cross-attention, but not that a sparse top-k selector will). Both are
flagged below.

---

## Architecture design

Working name: **CHAMP**. A deliberate cross of PoET's tiered/order-invariant attention, E1's
block-structured MLM and restartable positions, RAG-ESM's emergent cross-attention alignment, and
DeepSeek MLA/DSA efficiency. The core bet is **sample efficiency, not peak accuracy**.

### (1) Input format — query-first sequence-of-sequences

```
[CLS] <query, fully tokenized, holes masked> [QSEP]
[HSEP] <homolog_1> [HSEP] <homolog_2> ... [HSEP] <homolog_K>
```

- **Query** = the target the MLM predicts on. Always position 0, always first block. A distinct
  `[QSEP]` boundary lets the model route query vs. context differently (matters for §2 positions and §3
  masking).
- **Homologs**: K retrieved, **unaligned**, truncated/whole sequences, each in its own block with an
  `[HSEP]` delimiter (boundary/EOS-delimiter tokens are the standard pattern and demonstrably help
  boundary-aware attention; E1 wraps each sequence in start/end tokens).
- **How many (K)**: train with a **token budget, not a fixed K** (PoET's recipe) — sample homologs until
  hitting a context cap. Default: **8,192-token budget at pretraining** (~16–40 homologs at typical
  lengths), curriculum-warmed 2,048 → 8,192 (ProtMamba used length warmup). At inference push to
  16K–32K (PoET generalized to ~8× training context). **Diversity-sample across the cluster identity
  range** (control N_eff) — 40 near-identical sequences add tokens but no coevolution signal.

### (2) Positional encoding — the central problem

**Recommendation: two-axis decoupled RoPE — within-block sequential RoPE + order-invariant inter-block
RoPE — plus a learned query/context track embedding** (PoET's scheme, hardened). Each token carries
`(b, p)`:

- `p` = within-block residue index, **reset to 0 at every `[HSEP]`** (E1's restartable position IDs).
  Gives strong sequential structure inside each homolog (needed for local motifs/structure).
- `b` = block identity, encoded **order-invariantly**: the inter-sequence relative position between
  blocks *i* and *j* does **not** depend on concatenation order (PoET). Homolog order is arbitrary
  retrieval noise; baking in "homolog 3 follows homolog 2" injects a spurious phylogenetic-order prior.
  **Order invariance is the single most important property here.**

Implementation: split RoPE frequency bands (MLA's decoupled-RoPE split). Low-frequency bands carry the
within-block index `p`; a separate small set of heads/bands carries block identity order-symmetrically
(all homolog blocks share the same inter-block phase relative to the query; pairwise homolog–homolog
relative phase = 0). This composes cleanly with MLA in §5. Add a **2-way learned track embedding**
(`is_query` vs `is_context`) at the input — the query is the only block scored, so an explicit flag
should accelerate convergence.

**Rejected alternatives.** *Pure set/no-PE (Set Transformer):* order-invariant for free but destroys
within-block sequential structure — fatal. *Naive absolute position over the whole concatenation:*
order-sensitive, ties learned position to retrieval-order noise. *ALiBi:* extrapolates well but its
linear distance bias can't cleanly express "same vs. different homolog" and isn't order-invariant across
blocks (possible within-block fallback only).

**Uncertainty flag.** No paper ablates order-invariant RoPE vs. shared-RoPE+track-embedding for a
*masked* homolog model. PoET is AR; E1's global layers are block-causal/absolute. This combo for an MLM
is novel and **must be ablated** (§9).

### (3) MLM objective

**Mask the query only, plus a small auxiliary context-denoising term.**

- **Primary:** mask **15%** of *query* residues, predict from full context (RAG-ESM/E1 pattern). The
  query is the "row" we improve at; conditioning on K homologs is what should accelerate coevolution
  learning.
- **Auxiliary:** mask a **small** fraction (~5%) of *context* residues too, weighted low (~0.1×). Without
  any pressure on context tokens, the cross-attention pathway can collapse to ignoring homologs (the
  classic retrieval-conditioning shortcut). A light denoising signal forces useful homolog
  representations. (Design choice, not lifted from one paper — needs a tuning sweep.)
- **Mask rate:** 15% query is the safe default (MSA Transformer used 15%+). Consider **25–30%** query
  masking late in training: with rich homolog context you can mask more aggressively and still recover,
  strengthening the comparison signal per forward pass. Worth a sweep. (This ties to ROADMAP direction
  #7, mask-rate tuning.)
- **Caveat:** don't naively mask spans of the query against a near-identical homolog — it degenerates to
  copy-lookup. Mitigate with diversity sampling (§1/§6) and optional span-masking.

Keep it **pure bidirectional MLM**. Skip PoET-2's dual causal+masked decoder for v1 — it doubles
complexity and the sample-efficiency question is cleaner with a single objective.

### (4) Attention pattern

At total tokens L, K homologs, per-block length ℓ (L ≈ Kℓ):

| Pattern | Compute | Pros | Cons |
|---|---|---|---|
| **A. Full dense O(L²)** | (Kℓ)² | Maximally expressive; trivial; correct gradient everywhere | ~64M attn pairs/example at L=8K × layers — tractable on a 96GB Blackwell but painful at 16–32K inference. |
| **B. DSA-sparse O(L·k)** | Kℓ·k | Content-adaptive; learned top-k *could* find corresponding positions (the implicit-alignment dream) | DSA tuned for 128K+ at fixed k≈2048; at L=8K that's ~25% of context → little savings, added indexer cost; needs a large sparse-adaptation budget. |
| **C. Tiered (PoET/E1): full within-block + sparse cross-block** | Kℓ² + Kℓ·c | Encodes the biological prior: dense local + selective cross-homolog; order-invariant; proven. Cheapest at moderate L. | Hand-designed sparsity may miss long-range cross-homolog couplings DSA could find. |

**Recommendation: ship C, with the cross-block tier implemented as a DSA learned-top-k selector** (a
hybrid, "C-hybrid"):

- **Within-block (intra-homolog): full dense.** ℓ small (≤512), Kℓ² cheap, every residue should see its
  own sequence's local grammar. Non-negotiable.
- **Cross-block (inter-homolog): DSA lightning-indexer + top-k over all other blocks' tokens.** This is
  where O(L²) bites and where learned sparsity earns its keep — the indexer picks the few-hundred most
  relevant cross-homolog positions (candidate conserved/coevolving sites). Set **k modestly (256–512)**:
  useful cross-homolog signal is concentrated, not uniform.

Compute at K=16, ℓ=512, k=384: within ≈ 16·512² ≈ 4.2M; cross ≈ 8192·384 ≈ 3.1M → **~7.3M attn pairs
vs. ~67M for full dense (~9× cheaper)**, growing to >20× at inference lengths.

**Decisive call:** ship C-hybrid. Pure DSA (B) wastes its strength at these lengths and risks indexer
collapse on weak signal; full dense (A) is the **validation baseline** you must beat on cost-adjusted
sample efficiency (run at small scale).

**Uncertainty flag.** Whether DSA's indexer selects *corresponding* positions across *unaligned*
homologs is unproven. RAG-ESM shows alignment *can* emerge in full cross-attention heads — encouraging
but no guarantee for a top-k selector. Add an **alignment-emergence probe** (correlate indexer/
cross-attention scores with a held-out MSA) to detect failure early; fall back to dense cross-block
(still tractable at 8K) if sparse underperforms.

### (5) MLA for KV compression — needed?

**For pretraining at L≤8K: not strictly needed, but include it — cheap insurance that composes with the
decoupled RoPE you already chose.**

- MLA's headline win is **KV-cache reduction during autoregressive decode** (93% smaller; DeepSeek-V2).
  CHAMP is a **bidirectional MLM encoder** — no AR decode, no KV cache to amortize → MLA's *primary*
  benefit largely **does not apply**.
- What MLA still buys in an encoder: **lower attention memory per layer** (store low-rank latents,
  reconstruct per head) → longer contexts / bigger batches on the 96GB box. Real but modest at 8K. It
  also trims attention-projection params and pairs naturally with the decoupled-RoPE split you need
  anyway.

**Recommendation:** use MLA latent projections for the **cross-block (cross-homolog) tier specifically**,
where context is large and KV memory dominates; keep standard MHA for the cheap within-block tier. Defer
aggressive MLA tuning to v2 (32K+ inference context, where it becomes load-bearing). **Keep MLA off the
critical path for the v1 sample-efficiency experiment** — it's an efficiency lever, not the hypothesis.

### (6) Homolog retrieval (no alignment, ever)

**Reuse the UniRef cluster hierarchy for training; MMseqs2/dense retrieval for inference. No MSA step.**

- **Training (free homolog sets):** sample the query from a UniRef50 cluster, draw "homologs" as **other
  members of the same UniRef50 cluster**, walk up to UniRef30/UniRef90 neighbors for diversity (PoET /
  ProtMamba trick — clusters are precomputed, zero retrieval cost). Diversity-sample across identity to
  control N_eff.
- **Inference / downstream:** GPU-MMseqs2 (Nature Methods s41592-025-02819-8) or a dense retriever (DHR,
  Nature Biotechnology s41587-024-02353-6, up to 28,700× faster than HMMER) against UniRef/BFD. Return
  top hits, concatenate, **never align**.
- **v2 option:** Protriever-style differentiable retrieval (arXiv:2506.08954) for task-aware retrieval;
  v1 keeps retrieval decoupled for a clean experiment.

Efficiency argument vs. MSA models: you pay **clustering (already done by UniRef) + a fast similarity
search**, never the per-target MSA construction that dominates AlphaFold-style pipelines. (Ties to
ROADMAP direction #4: this is the "homolog-set conditioning, PoET-style" sub-bullet, fully fleshed out.)

### (7) Compute estimate vs. single-sequence ESMC

Honest framing: **~K× tokens/example, but each example carries far more learning signal; the bet is net
tokens-to-target-capability drops.**

- **ESMC:** ~ℓ² attention, ℓ tokens, **1** masked-prediction context (query alone).
- **CHAMP (C-hybrid):** ~Kℓ² (within) + Kℓ·k (cross) attention, Kℓ tokens, query predictions now
  conditioned on K comparison sequences.

Token multiplier **~K×** (K≈16–40). Attention-FLOPs multiplier with C-hybrid is **far below K²** —
roughly **K + (k/ℓ)·K ≈ 1.4K**, not the K² of naive concatenation (the whole point of the tiered+sparse
design; naive full concat ≈ K²ℓ², a non-starter — the (ML)² problem PoET/MSA-Transformer avoid).

The bet, explicit:
- **Loss-per-token may rise** (more tokens, much of it unscored context) — expected, not the metric.
- **Loss-per-*query*-prediction at fixed wall-clock** is the metric. Wager (supported in spirit by
  ProtMamba ≈107M matching ESM-2 650M, and RAG-ESM beating larger ESM2 on masked-AA prediction): CHAMP
  reaches a given query-MLM accuracy / ProteinGym Spearman in **fewer total FLOPs** than ESMC, because
  the comparison signal hands it coevolution/conservation it would otherwise extract slowly.
- **Break-even to track:** CHAMP wins if (FLOPs/query-prediction to reach target) < ESMC's. With ~1.4K×
  FLOPs/example but each example teaching family-level constraints directly, plausible at K≈16, riskier
  as K grows (cost ~linear in K; marginal signal from the 30th homolog is small). **Sweet spot K≈8–16,
  not 40.**

**A bet, not a guarantee.** The literature shows *better converged performance* from homolog
concatenation but **no published training-curve comparison proving faster convergence**. This project is
the experiment that fills that gap.

### (8) Relationship to ESMC and the Q1/Q2 study

- **Separate study, shared infra.** Keep CHAMP distinct from the Q1/Q2 architecture comparison (ESMC vs.
  Gemma4-bidirectional/LLM2Vec arms in `arch-comparison.md`). Q1/Q2 is a *single-sequence*
  architecture/initialization question; CHAMP changes the **input regime**. Mixing confounds two
  variables.
- **ESMC is the control.** Train CHAMP and a single-sequence ESMC-class baseline on the **same UniRef
  data, same param budget, same compute budget**, differing only in homolog augmentation — isolates "does
  the comparison signal accelerate learning."
- **Reuse, don't fork.** The bidirectional-MLM backbone, tokenizer, and optionally a
  Gemma4→bidirectional (LLM2Vec) initialization from the Q1/Q2 arms can seed CHAMP's encoder. Novel parts
  are only the tiered/sparse attention, the 2-axis order-invariant RoPE, and the homolog data pipeline.
- **Decision gate.** CHAMP graduates from side study to main line only if it beats ESMC on
  **cost-adjusted** query-MLM loss and ProteinGym zero-shot **at matched FLOPs**. Winning only at matched
  *steps* (ignoring the K× token cost) is a weaker, possibly negative result.

### (9) Honest risks and failure modes

1. **Cross-attention collapse / homolog-ignoring.** Model predicts masked query residues from the query
   alone. *Mitigations:* auxiliary context-denoising loss (§3); higher query mask rates; monitor an
   **"ablate-the-homologs" delta** (loss with vs. without context) as a *first-class* metric — if it's
   ~0, the premise has failed.
2. **Trivial copy via near-identical homologs.** A 98%-identical homolog + naive masking → lookup, not
   coevolution. *Mitigations:* diversity/N_eff-aware sampling, exclude too-close homologs, span-masking.
3. **Implicit alignment may not emerge from the sparse selector.** RAG-ESM shows it *can* emerge in full
   cross-attention; unproven for a DSA top-k selector. *Mitigations:* C-hybrid keeps full within-block
   attention, sparsifies only cross-block; run full-dense (A) at small scale; probe indexer-vs-MSA
   correlation; fall back to dense cross-block if needed.
4. **DSA needs long-range structure in data + a large sparse-adaptation budget.** DeepSeek-V3.2's DSA
   reaches parity only after substantial sparse-phase training; at moderate context the savings shrink
   and the indexer is harder to train. *Mitigation:* start with a fixed within-block-dense structured
   prior, add learned cross-block sparsity only once the dense version trains stably.
5. **The K× token tax may not pay off.** If single-sequence ESMC already extracts coevolution efficiently
   at scale (PNAS 2406285121: ESM-2 learns coevolutionary statistics from single sequences), CHAMP's
   richer-but-pricier examples could lose on FLOPs-to-target. The central scientific risk — exactly what
   the study tests. *Mitigation:* keep K modest (8–16), measure cost-adjusted, kill early if the
   homolog-ablation delta is small.
6. **Novel positional scheme is unvalidated for MLM.** Order-invariant RoPE + query/context track
   embedding for a *masked* model has no published precedent (PoET is AR; E1 is block-causal). *First
   ablation:* {order-invariant RoPE, E1-style block-causal IDs, full absolute} × {track embedding
   on/off}.
7. **Memory at inference length.** 16–32K tokens stress memory even with the sparse cross tier; this is
   where MLA (§5) becomes load-bearing and the design is least tested.

---

**Bottom line.** Build CHAMP as a bidirectional MLM with: (1) query-first sequences-of-sequences, K≈8–16
homologs to an 8K token budget; (2) two-axis decoupled RoPE — within-block sequential, **order-invariant**
inter-block — plus a query/context track embedding; (3) mask 15% query + light 5% context denoising;
(4) a PoET/E1-style **tiered attention: full within-block + DSA-learned-top-k cross-block** (C-hybrid),
benchmarked against full-dense; (5) MLA on the cross-block tier only, deferred off the critical path;
(6) UniRef-cluster homologs for training, MMseqs2/dense retrieval at inference, never aligned; (7) ~K×
tokens but ~1.4K× attention FLOPs/example, betting on lower FLOPs-to-target query accuracy; (8) run as a
**separate study** from Q1/Q2 with a matched-FLOPs ESMC control; (9) watch the **homolog-ablation delta**
as the make-or-break metric. The single biggest open question — and the experiment's reason to exist — is
whether the comparison signal actually accelerates convergence **on a FLOPs-adjusted basis**, which **no
published work has yet demonstrated**.
