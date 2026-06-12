# protein-lm

Research on protein language model pretraining — improving on ESMC ("Language Modeling
Materializes a World Model of Protein Biology", Candido et al., bioRxiv 2026.06), and a
controlled study of architecture vs. cross-modal transfer.

## Layout
- `ROADMAP.md` — research directions (data efficiency, dedup/n_eff, species conditioning,
  codon-aware pretraining, MoE/Muon, mask-rate, throughput).
- `DATA.md` — data acquisition plan + status.
- `docs/arch-comparison.md` — the ESMC vs Qwen3.5 vs pretrained-Qwen3.5 experiment.
- `src/` — model defs, dataloader, eval (to come).
- `configs/`, `experiments/` — run configs and logs.

## Environment
- conda env `ml` (PyTorch 2.12+cu130), single RTX PRO 6000 Blackwell (96 GB), 24 cores.
- Tools: mmseqs2 v18, diamond 2.2.1, seqkit 2.13, prodigal 2.6.3.

## Data (outside the repo, not version-controlled)
`~/data/protein/`: UniRef50/90 (+ taxdump), OMG_prot50, ProteinGym (eval). See `DATA.md`.

## Status
Data downloaded (Tier 1+2). Tooling installed. Next: homolog-set dataloader + the
architecture-comparison harness.
