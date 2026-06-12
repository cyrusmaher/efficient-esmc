# Protein LM — Data Acquisition Plan

Storage: `~/data/protein/` on root (2.9 TB free; 3.7 TB drive at /run/media/cyrus/Data as
overflow). Sizes below are download (gz/native); uncompressed FASTA ≈ 3.5–4× the gz size.
All URLs/sizes verified 2026-06-12 via HTTP HEAD / HF API.

## Tier 1 — essentials (DOWNLOADING NOW, ~9 GB) — unblocks every experiment
| Dataset | Size | Source | Why |
|---|---|---|---|
| UniRef50 | 8.2 GB gz (~67M seq) | ftp.uniprot.org/.../uniref/uniref50/uniref50.fasta.gz | pretraining workhorse (ESM2 baseline); TaxID in headers |
| NCBI taxdump | 75 MB | ftp.ncbi.nlm.nih.gov/pub/taxonomy/taxdump.tar.gz | TaxID→lineage for species/lineage conditioning (#5) |
| ProteinGym | 0.3 GB | HF OATML-Markslab/ProteinGym | variant-effect eval — PRIMARY metric |

## Tier 2 — diversity + within-family signal (~81 GB) — needs green-light
| Dataset | Size | Source | Why |
|---|---|---|---|
| UniRef90 | 29.9 GB gz (~190M seq) | ftp.uniprot.org/.../uniref90.fasta.gz | within-UR50-cluster members → n_eff reweighting + homolog sets (#4) |
| OMG_prot50 | 51.3 GB (207M seq) | HF tattabio/OMG_prot50 | metagenomic diversity beyond UniRef/MGnify (#2); quality-gated reps |

## Tier 3 — scale / full membership (heavy) — only if going big
| Dataset | Size | Source | Why |
|---|---|---|---|
| UniRef100 | 58.8 GB gz (~475M seq) | ftp.uniprot.org/.../uniref100.fasta.gz | full within-cluster diversity |
| MGnify proteins | ~0.5–1 TB | ftp.ebi.ac.uk/pub/databases/metagenomics | full-scale metagenomic corpus |

## Tier 4 — codon-aware (NEW, direction #6) — scope when we reach it
Need nucleotide CDS with explicit protein↔CDS mapping:
- ENA coding (`embl_cds`) / Ensembl Bacteria CDS / RefSeq bacterial CDS — reference-quality subset.
- Or call genes (Prodigal) on **Logan** unitigs for metagenomic codon scale.
- NOT OMG: it translates CDS (only intergenic is nucleotide) → no within-gene codon signal.
- **Logan**: 130+ TB on `s3://logan-pub` (AWS Open Data) — STREAM subsets, do not bulk-download.

## Tools to install (conda, ml env)
- `mmseqs2` — our own clustering / n_eff neighbor counts (don't rely on UniRef's policy).
- `seqkit` — fast FASTA stats/filter/sample.
- `prodigal` — gene calling for codon corpus (Tier 4).

## Notes
- UniRef FASTA headers carry `Tax=<name>` + `TaxID=<id>` + `RepID` for the representative —
  enough for lineage tagging once joined to taxdump.
- Cluster membership across UniRef levels: reconstruct by clustering ourselves with mmseqs2
  rather than parsing UniRef XML (the within-cluster sampling policy is the lever in #4).
- ProteinGym MSAs (hundreds of GB) are NOT needed for single-sequence model eval — skip.
