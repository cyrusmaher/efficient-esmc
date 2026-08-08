# Reproducibility guide

This repository separates source code from large datasets, teacher caches, checkpoints, and
generated run directories. A clean checkout is therefore expected to be paired with explicitly
configured external paths.

## Install the source release

For the CPU-safe test and data utilities:

```bash
python -m venv .venv/protein-lm
. .venv/protein-lm/bin/activate
python -m pip install -e '.[test]'
```

The JAX and accelerator dependencies are intentionally optional. Install the JAX build that
matches the host CUDA stack separately, then point launchers at it:

```bash
export PROTEIN_LM_JAX_PYTHON=/path/to/persistent/jax/bin/python
export PROTEIN_LM_PROTEINGYM_DIR=/path/to/ProteinGym
```

Do not use a temporary directory as the required training environment. The launch scripts honor
`PROTEIN_LM_JAX_PYTHON`; data and output locations should likewise be supplied with command-line
arguments or the documented `*_DIR`, `*_ROOT`, and `*_OUT` environment variables for the selected
experiment.

## Verify a checkout

The default suite is CPU-safe and excludes marked long/GPU tests:

```bash
python -m pytest -q -m 'not slow and not gpu'
python tools/check_release.py
python tools/compare_model_frontier.py
```

The repository's last local run completed with `156 passed, 10 skipped, 3 deselected`. Warnings
about unavailable NVML or CUDA are expected on a CPU-only host.

## Reproduce the headline results

The exact manifests, checkpoint provenance, cache hashes, and validation settings for the headline
experiments are recorded in:

* [results and findings](results.md)
* [JAX throughput/convergence evidence](jax-throughput-convergence-evidence.md)
* [benchmark details](benchmarks.md)
* [release gates](../RELEASE.md)

The JAX throughput claim is a matched short control, not a promise that every hardware or CUDA
version will produce the same absolute token rate. Re-run it with the same model dimensions,
cache manifests, effective batch, precision, attention mode, optimizer, and token-based schedule.

## Quality/size frontier

Build the current evidence table without loading model weights:

```bash
python tools/compare_model_frontier.py \
  --output-json reports/model-frontier.json \
  --output-markdown reports/model-frontier.md
```

The table intentionally labels the current NF4 CE values as estimates. On a GPU host, first
evaluate the saved 300M checkpoint over all 4,096 validation batches, then rerun paired int4
validation with the same manifest and `--batches 4096`. The validator records absolute `ref_ce`
and `cand_ce` alongside the paired drift metrics. Add tokens/s, peak VRAM, and ProteinGym
per-assay results before choosing a model-host release role.

## External data and model artifacts

The UniRef corpora, ProteinGym assays, upstream ESMC checkpoints, teacher caches, and generated
run outputs are not redistributed by this repository. See [DATA.md](../DATA.md), `NOTICE`, and the
model cards for acquisition, attribution, and license boundaries. Before posting a checkpoint,
run the model-specific gates in [RELEASE.md](../RELEASE.md), including a clean-checkout load,
finite-logit check, checksum verification, and ProteinGym per-mutant output.
