# Experiments: cluster-structured batches + mask rate (on the arm4 + Muon + grad-accum base)

Two planned experiment families, run **on the chosen base** — arm4 `gemma-letterinit` (pretrained
Gemma-4-E2B body + pretrained-letter protein I/O) trained with **Muon + gradient accumulation**
(see docs/METHODS.md §6). Both are **controlled at matched compute** (tokens ⇒ 6ND FLOPs); one knob
at a time; everything except the knob held identical across arms.

## Family 1 — balanced-diversity (cluster-structured) batches

**Hypothesis (user):** batches that represent *within-family* diversity — sample 32 UniRef50
clusters, then 8 UniRef90 members from each — teach faster than i.i.d. sequence sampling, because
each gradient sees variation within a protein family.

**Loader:** `src/data_clustered.ClusteredPackedMLM` — picks a UniRef50 cluster with ≥M members,
draws M UniRef90 members without replacement, repeats; feeds that homolog-structured stream through
the **same** packing + per-sequence BERT masking + collate as the i.i.d. `PackedMLM`. So i.i.d. vs
cluster-structured is a clean one-knob change. `M` is the primary knob; distinct clusters per
effective batch are emergent (~ eff-batch-seqs / M).

**Data — RESOLVED (cheap, no recompute):** the UniRef50↔UniRef90 membership is **precomputed** in
[`nvidia/esm2_uniref_pretraining_data`](https://huggingface.co/datasets/nvidia/esm2_uniref_pretraining_data)
(187.4M rows, ~35 GB parquet; columns `ur50_id, ur90_id, sequence` — each UR90 rep tagged with its
parent UR50). `src/prepare_clustered.py` tokenizes it (same `encode`/min_len/max_len as
`prepare_uniref.py`) → a packed UR90 store + a CSR `ur50` cluster index
(`uniref90_clustered.{bin,idx,cluster_offsets.npy,cluster_members.npy}`). **This supersedes the
earlier 43 GB `uniref90.xml.gz` parse / mmseqs2-recompute proposal** — no XML, no re-clustering.

**Matrix** (all cells matched on real-tokens / masked-targets, eff batch C·M ≈ 256):
- **CONTROL-B = 256×1**: i.i.d. over the *same* UR90 store (`make_packed_loader` on the new prefix),
  one structure-free endpoint. **This — not the old UR50-reps run — is the primary comparator**, so
  the corpus/packing differences are absorbed and *structure* is what's isolated.
- **64×4** (mild), **32×8** (HEADLINE), **16×16** (strong), 8×32 (optional knee-finder).
- Sweeping M at fixed C·M trades family-count/step vs within-family depth. Expectation: M≈4–8 helps;
  M≈16–32 may degrade (homolog gradients collapse effective diversity toward C). Key contrast:
  256×1 vs 32×8.
- **Overlay (only at the winning M, 2×2):** uniform vs **n_eff** within-cluster reweighting (phylo/
  density) — isolates diversity *selection* from the C×M structure.

**Risk to measure first (open question):** after the min_len=20 / 512-trunc filter, how many UR50
clusters retain ≥8 (≥16) UR90 members? UR50 is singleton-dominated. `prepare_clustered.py` reports the
≥2/≥4/≥8/≥16 survival counts; if ≥8 families are too few, drop to ≥4 or allow with-replacement top-up.

## Family 2 — mask rate 15% → 30% (roadmap #7)

No new training data (runs on `uniref50_full`; `--mask_rate` is already a loader knob). Matched on
**tokens == FLOPs** with batch_size/grad_accum/max_len LOCKED (also report matched *supervised
residues* as a second framing — 30% gets ~2× supervision per token for free).

- **A0 = 15% 80/10/10** (= base; reuse, don't re-run) — CONTROL
- **A30 = 30% 80/10/10** — HEADLINE
- **A30-mask = 30% pure-[MASK]** — companion (isolates the 80/10/10 corruption tax; proteins' ~20-AA
  vocab makes random-replacement noisier). **NOT YET RUNNABLE**: needs a mask-corruption-strategy
  flag (pure-[MASK] vs 80/10/10) in `data.mask_tokens` + the loaders — TODO below.
- **A40 = 40%** — brackets the optimum; **A25** only if 30% & 40% both beat 15% and 40%≥30%
- **S = scheduled 30%→15%** — second-order, only after fixed-30% shows signal. **NOT YET RUNNABLE**:
  needs a mask-rate schedule knob (step-dependent rate) in the loader — TODO below.
- Run the `{15, 30, 40}` arc first; ≤4 rate points total. (Protein optimum vs NLP's ~40% is genuinely
  uncertain — the lower-entropy vocab could push it either way; the bracket resolves it.)

## Interaction (LAST)

A single 2×2 bridge `{15%, 30%} × {CONTROL-B, 32×8}` using only the **winning** rate × **winning**
cluster design — not a full 2D grid. Bridges toward the homolog-attention (CHAMP) study (roadmap #9).

## Metrics & controls

- **loss vs TOKENS and vs FLOPs** (dashboard already has these axes) — the "learns faster" read; step
  counts won't line up across designs. Pseudo-perplexity + **ProteinGym Spearman vs compute**;
  contact AUC as a structure probe.
- Held-out eval shard from clusters **disjoint** from training (build a small PPPL set) for Family 2.
- Everything but the knob identical: same base, optimizer (Muon), LR, max_len, effective batch,
  token budget. Family 1 isolates *batch structure*; Family 2 isolates *mask rate*.
- Loss-scaling caveat (`loss/accum` + variable per-micro masked counts) is applied identically to all
  arms ⇒ cancels in the comparison; verify once at 30% (higher target count) and for one-seq-per-row.

## Ordering

1. **Build the cluster index** (`prepare_clustered.py` over the 512 NVIDIA shards) — running. Report
   the ≥M survival counts.
2. **Family 1 grid** (CONTROL-B, 64×4, 32×8, 16×16) at matched compute on the arm4+Muon base; then the
   n_eff overlay at the winning M.
3. **Family 2 arc** ({15, 30, 40}); A25 / scheduled only if warranted.
4. **Interaction bridge** (2×2 at the winners).

## Status (code)
- `src/data_clustered.py` — `ClusteredPackedMLM` + `make_clustered_loader` (tested). ✅
- `src/prepare_clustered.py` — parquet → store + CSR builder (tested; validated on a real shard). ✅
- `train.py --loader clustered` (+ `--members_per_cluster`, `--min_members`) — wired. ✅
- **Family 1 runnable** once the full cluster index finishes building (then a GPU smoke of
  `--loader clustered`, and check the ≥M family-survival counts).
- **Family 2 — only the fixed-rate arms (15/30/40, via `--mask_rate`) are runnable now.** Still TODO:
  - a **mask-corruption-strategy** flag (pure-`[MASK]` vs 80/10/10) in `data.mask_tokens` + loaders →
    enables A30-mask;
  - a **mask-rate schedule** knob (step-dependent rate) → enables the scheduled 30%→15% arm;
  - a disjoint-cluster held-out **PPPL** eval shard.
