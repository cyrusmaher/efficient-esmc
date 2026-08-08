# efficient-esmc

Research on protein language model pretraining — improving on ESMC ("Language Modeling
Materializes a World Model of Protein Biology", Candido et al., bioRxiv 2026.06), and a
controlled study of architecture vs. cross-modal transfer.

## Public-release status

The curated findings are summarized in [docs/results.md](docs/results.md), with release gates and
model provenance in [RELEASE.md](RELEASE.md). The strongest current result is a JAX BF16 ESMC port
whose measured throughput advantage transfers to faster wall-clock distillation convergence. The
best saved 300M distilled checkpoint and the experimental NF4 quantization artifact have separate
model cards. The NF4 artifact is being evaluated as a quality/size/runtime tradeoff, not yet
claimed as a drop-in replacement for the bf16 teacher.

Generated runs, caches, datasets, and multi-gigabyte checkpoints are intentionally kept outside the
source tree. See [DATA.md](DATA.md) for the external-data contract.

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
