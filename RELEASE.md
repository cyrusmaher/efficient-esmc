# Open-source release plan

This repository is ready for a curated source release, not for blindly publishing the entire local
experiment directory. The local checkout contains generated runs, private absolute paths, large
checkpoints, and stale queue metadata. The release must contain source, tests, provenance, and
selected evidence; generated artifacts belong in a model/data host with their own cards.

## Release contents

### Publish in the code repository

* `src/`, selected `tools/`, `scripts/`, and CPU-safe tests.
* `README.md`, `DATA.md`, `ROADMAP.md`, `docs/`, `LICENSE`, `NOTICE`, and `CITATION.cff`.
* `docs/results.md` as the canonical findings summary.
* No `runs/`, `logs/`, `reports/`, `quant_artifacts/`, `runs_lrfinder/`, `runs_smoke/`, or
  `runs_invalid/` directories. Those are now ignored and must remain out of Git history.

### Model-host candidates

1. **ESMC-300M distilled JAX checkpoint** — first candidate, after a standard loader smoke and
   ProteinGym evaluation. The saved candidate is the `c16` run described in
   `model_cards/esmc-300m-distilled-jax.md`.
2. **ESMC-6B NF4 research artifact** — optional, explicitly labeled as a quality/size/runtime
   research candidate. Its first publication should include the Pareto comparison against bf16 6B
   and 300M; do not present it as a drop-in teacher until that comparison is complete.
3. **MoE and Gemma-derived checkpoints** — do not publish as MIT artifacts in this release. The MoE
   is not yet a generalization win; Gemma-derived weights and derivatives need their own applicable
   terms and a separate card.

## Blocking gaps

### P0: required before public model links

* Convert or wrap the JAX `.npz` checkpoint in a documented, stable inference entry point. The
  current file is a research checkpoint, not a Transformers-compatible model.
* Run the release candidate through the standard ProteinGym masked-marginal scorer and publish all
  per-mutant scores plus aggregate metrics. MLM/KL alone is not a biological validation.
* Record the exact upstream checkpoint revision, data-manifest hashes, tokenizer/vocabulary, and
  environment lock. Local metadata currently contains absolute paths and a dirty Git flag.
* Choose the public GitHub repository name/owner and model-host namespace. The checkout has no
  remote, and the configured GitHub CLI token is invalid.
* Confirm that the model host supports the artifact size and preserve the SHA256 checksum in the
  model card.

### P1: required for a strong community release

* Replace hard-coded local paths in the public quickstart with environment variables or CLI flags;
  persistent JAX interpreter selection must prefer `PROTEIN_LM_JAX_PYTHON` and never require `/tmp`.
* Add a small CPU-only end-to-end example using synthetic data and a short JAX/torch smoke command.
* Add CI for formatting/import checks and the default CPU test suite.
* Provide a frozen dependency lock or tested version matrix for PyTorch, JAX, Transformers, ESM,
  and bitsandbytes. CUDA and Transformer Engine are optional accelerator paths.
* Publish a data card that states what is not redistributed and how to obtain UniRef/ProteinGym.
* Finish an independent, calibration-aware int4 comparison if the quantized teacher is intended to
  be more than a research artifact.

## Publication gates

Before pushing code:

```text
git status -sb
git check-ignore -v logs runs_lrfinder runs_smoke quant_artifacts
python -m pytest -q -m 'not slow and not gpu'
```

Before posting a model:

1. Load the artifact from a clean checkout using only documented paths.
2. Verify finite logits, expected shapes, tokenizer IDs, parameter count, and checksum.
3. Re-run the release validation with `val_batches>=64`; use 128 or more when ranking close runs.
4. Run ProteinGym and publish every scored mutant, not only the aggregate mean.
5. Attach the exact training config, initialization source, teacher source/precision, data manifest
   hashes, license notices, intended use, and known limitations.
6. Tag the code commit that produced the artifact and put that commit in the model card.

## Scope decision for the first PR

The safe first PR is the curated source/reproducibility release plus the results/model-card files.
It should not stage the existing generated archive. Once the repository owner confirms the GitHub
destination and reviews the mixed working-tree changes, create an `agent/open-source-release` branch,
commit only the intended source/docs/tests, push it, and open a draft PR. Model uploads happen after
the PR's checks pass and the model-specific gates above are complete.
