"""Shared pytest scaffolding for the protein-LM arch-comparison harness.

Runs under TWO conda envs (see ``tests/run_tests.sh``):
  * ``ml``         — transformers 5.11, NO ``esm``: Gemma arms (2/3) + pure-data tests.
  * ``protein-esm``— ``esm`` 3.3.0 + pinned transformers fork: ESMC-arch (arm 1) tests.

CONSTRAINTS this scaffolding encodes (a 2B job owns the GPU):
  * Everything default-collected is CPU-only and tiny. Nothing here allocates CUDA.
  * Anything needing the GPU is marked ``gpu``; anything needing the ~28GB E2B
    download / multi-GB load is marked ``slow``. Both are skipped by default
    (see ``pytest.ini`` addopts), so a bare ``pytest`` is safe while the GPU is busy.

What this file provides:
  * Registers the ``slow`` / ``gpu`` markers (also in ``pytest.ini`` so ``-m`` filters
    work even if a test file is collected directly).
  * Puts the repo's ``src/`` on ``sys.path`` for every test (the project convention is
    ``import sys; sys.path.insert(0, "src")``; we do it once here so tests need not).
  * Fixtures: a tiny synthetic protein FASTA on a temp path; a tiny packed corpus
    (.bin/.idx) for ``data_packed``; a tiny Gemma4 text config; the ESMC small-config
    dims; and an ``env`` helper describing the current interpreter's capabilities.

NOTE: fixtures here only build cheap inputs (FASTA text, a few-KB memmap, a tiny
config object / a dims dict). They never instantiate a model, download anything, or
touch CUDA — heavy work belongs in the tests, behind the ``slow`` / ``gpu`` markers.
"""
from __future__ import annotations

import gzip
import importlib.util
import os
import random
import sys
from dataclasses import dataclass

import numpy as np
import pytest

# --------------------------------------------------------------------------- #
# Make the repo's src/ importable for every test (project convention:
# `import sys; sys.path.insert(0, "src")`). Done once here so tests can simply
# `import data`, `import data_packed`, `import models`, `import models_gemma`.
# Use an absolute path so it works regardless of pytest's CWD.
# --------------------------------------------------------------------------- #
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


# --------------------------------------------------------------------------- #
# Marker registration. Also declared in pytest.ini; registering here too means
# the markers (and -m filtering) work even when a test file is run directly or
# pytest.ini is not picked up, and silences the "unknown marker" warning.
# --------------------------------------------------------------------------- #
def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "slow: needs a large download (~28GB E2B) or otherwise heavy/slow; "
        "skipped by default.",
    )
    config.addinivalue_line(
        "markers",
        "gpu: allocates CUDA / needs the GPU; skipped by default "
        "(GPU is busy with the 2B run).",
    )


# --------------------------------------------------------------------------- #
# Environment helper. Lets ESMC tests skip cleanly under `ml`, and lets any
# test assert "I must be CPU-only" without importing torch at collection time.
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class EnvInfo:
    """Capabilities of the interpreter currently running the tests."""
    python: str             # sys.executable
    has_esm: bool           # ESMC arm available (only the protein-esm env)
    has_transformers: bool  # Gemma arms available (both envs, different versions)

    @property
    def is_esm_env(self) -> bool:
        return self.has_esm


def _module_available(name: str) -> bool:
    """True if `name` can be imported, without importing it (cheap, no side effects)."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


@pytest.fixture(scope="session")
def env() -> EnvInfo:
    """Describe the running interpreter so tests can route/skip by capability.

    ESMC tests should additionally `pytest.importorskip("esm")` (the canonical
    guard); this fixture is for routing/logging and for asserting CPU-only intent.
    """
    return EnvInfo(
        python=sys.executable,
        has_esm=_module_available("esm"),
        has_transformers=_module_available("transformers"),
    )


# --------------------------------------------------------------------------- #
# Tiny synthetic protein data. Deterministic (fixed seed) so masking-rate /
# leakage tests are reproducible. Sequences are drawn from the 20 standard AAs
# only, with lengths chosen to straddle data.py's min_len=20 filter.
# --------------------------------------------------------------------------- #
STD_AA_LETTERS = "LAGVSERTIDPKQNFYMHWC"  # the 20 standard AAs (data.VOCAB ids [4,24))


def _synth_sequences(n: int = 12, seed: int = 0) -> list[tuple[str, int, str]]:
    """Return [(uniref_id, taxid, sequence)] with a mix of lengths around min_len=20.

    A couple of sequences are deliberately < 20 residues so the length filter is
    exercised; the rest are comfortably long enough to survive and to pack.
    """
    rng = random.Random(seed)
    # Lengths: two below the min_len=20 filter, the rest above (some long enough
    # that two won't co-pack into a tiny block).
    lengths = [8, 15, 22, 27, 31, 40, 55, 64, 80, 33, 48, 60][:n]
    recs: list[tuple[str, int, str]] = []
    for i, L in enumerate(lengths):
        seq = "".join(rng.choice(STD_AA_LETTERS) for _ in range(L))
        taxid = 9606 + i  # arbitrary but present, so the TaxID= header path is exercised
        recs.append((f"UniRef50_TEST{i:03d}", taxid, seq))
    return recs


def _write_fasta(path: str, recs: list[tuple[str, int, str]], gzipped: bool) -> None:
    """Write records in UniRef header style (`>id ... TaxID=NNN ...`)."""
    lines: list[str] = []
    for uid, taxid, seq in recs:
        lines.append(f">{uid} synthetic test sequence n=1 Tax=Test TaxID={taxid} RepID={uid}")
        # wrap at 60 cols like real fasta (the reader strips newlines anyway)
        for j in range(0, len(seq), 60):
            lines.append(seq[j : j + 60])
    text = "\n".join(lines) + "\n"
    if gzipped:
        with gzip.open(path, "wt") as fh:
            fh.write(text)
    else:
        with open(path, "w") as fh:
            fh.write(text)


@pytest.fixture
def synthetic_records() -> list[tuple[str, int, str]]:
    """The raw (uniref_id, taxid, sequence) tuples backing the FASTA / corpus fixtures."""
    return _synth_sequences()


@pytest.fixture
def tiny_fasta(tmp_path, synthetic_records) -> str:
    """Path to a tiny **gzipped** synthetic UniRef FASTA (matches the real .fasta.gz path).

    Use this with `data.MLMConfig(fasta_path=...)` / `data.iter_uniref(...)`. The
    `.gz` suffix is what `data.iter_uniref` keys off to choose gzip vs plain open.
    """
    path = os.path.join(str(tmp_path), "tiny_uniref.fasta.gz")
    _write_fasta(path, synthetic_records, gzipped=True)
    return path


@pytest.fixture
def tiny_fasta_plain(tmp_path, synthetic_records) -> str:
    """Path to a tiny **uncompressed** synthetic UniRef FASTA (exercises the non-gz path)."""
    path = os.path.join(str(tmp_path), "tiny_uniref.fasta")
    _write_fasta(path, synthetic_records, gzipped=False)
    return path


@pytest.fixture
def tiny_packed_corpus(tmp_path, synthetic_records) -> str:
    """Build a tiny <prefix>.bin/.idx packed corpus and return the prefix.

    Mirrors `prepare_uniref.build`: encode each kept sequence as `<cls> residues
    <eos>` via `data.encode`, apply the same min_len filter, write uint8 tokens to
    P.bin and int64 cumulative offsets to P.idx. Consumable by
    `data_packed.PackedCorpus(prefix)` / `data_packed.make_packed_loader(prefix, ...)`.

    Built directly from the canonical `data.encode` (no fasta round-trip needed) so
    the corpus content matches the streaming loader's. min_len=20 -> the two short
    synthetic sequences are dropped, exactly like the real pipeline.
    """
    import data  # repo src on sys.path; pure-torch, available in both envs

    min_len = 20
    prefix = os.path.join(str(tmp_path), "tiny_corpus")
    tokens: list[int] = []
    offsets: list[int] = [0]
    for _uid, _taxid, seq in synthetic_records:
        if len(seq) < min_len:
            continue
        ids = data.encode(seq)  # <cls> residues <eos>
        tokens.extend(ids)
        offsets.append(len(tokens))
    assert len(offsets) >= 2, "synthetic corpus produced no sequences after filtering"
    np.asarray(tokens, dtype=np.uint8).tofile(prefix + ".bin")
    np.asarray(offsets, dtype=np.int64).tofile(prefix + ".idx")
    return prefix


# --------------------------------------------------------------------------- #
# Tiny Gemma4 text config. Reuses models_gemma.small_test_config so the test
# config keeps the real Gemma4 structural quirks (GQA, sliding+full interleave,
# head_dim, PLE) but is small enough for a CPU forward/backward. Requires
# transformers (both envs have it); skip cleanly if somehow absent.
# --------------------------------------------------------------------------- #
def _gemma4_available() -> bool:
    """True only if THIS env's transformers exposes the Gemma4 text arch.

    NOT the same as `transformers` being importable: the `protein-esm` env pins
    esm's transformers fork (4.57), which has NO `Gemma4TextConfig`. So Gemma
    fixtures/tests must guard on this symbol, not on the package — otherwise they
    error (not skip) under `protein-esm`. (`ml` has transformers 5.11 with Gemma4.)
    """
    return _module_available("transformers") and (
        importlib.util.find_spec("transformers.models.gemma4") is not None
    )


@pytest.fixture
def tiny_gemma_config():
    """A small, random-init-ready `Gemma4TextConfig` (protein vocab, bidir-ready).

    Built via `models_gemma.small_test_config()` so it tracks the real config
    builder. Tiny dims (hidden 512, 4 layers) -> CPU forward/backward is cheap.
    Tests that actually instantiate a model should still be CPU-only (device='cpu').

    SKIPS under `protein-esm` (esm's transformers fork lacks Gemma4) — Gemma arms
    only run under `ml`. Tests can also gate themselves on the `gemma4_available`
    fixture below.
    """
    if not _gemma4_available():
        pytest.skip("Gemma4 not in this env's transformers (Gemma arms run under `ml`)")
    import models_gemma
    return models_gemma.small_test_config()


@pytest.fixture
def gemma4_available() -> bool:
    """Whether the Gemma arms can run in this env (mirror of the ESMC `esm` guard).

    Use to route Gemma tests: `if not gemma4_available: pytest.skip(...)`, or just
    depend on the `tiny_gemma_config` fixture which skips automatically.
    """
    return _gemma4_available()


# --------------------------------------------------------------------------- #
# ESMC small-config dims. A plain dict (no esm import) so it's usable for
# assertions even under the `ml` env; ESMC tests that instantiate the model
# must `pytest.importorskip("esm")` themselves and stay CPU-only.
# --------------------------------------------------------------------------- #
@pytest.fixture
def esmc_small_dims() -> dict:
    """The ESMC 'matched-small' muP-proxy dims (METHODS sec. 2 / models.ESMC_CONFIGS).

    Returns a plain dict so it can be imported/asserted in BOTH envs without `esm`.
    d_model/n_heads/n_layers = 512/8/16 (head_dim 64, d_model/n_layers = 32). The
    expected non-emb body param count (54.576M) is included for the param-match test.
    """
    return {
        "d_model": 512,
        "n_heads": 8,
        "n_layers": 16,
        "head_dim": 64,             # ESMC scaling rule: head_dim fixed at 64
        "vocab_size": 64,           # embedding width padded to 64
        "expected_nonemb_body_params": 54_576_000,  # 54.576M (METHODS / models.py docstring)
    }


@pytest.fixture
def cpu_device() -> str:
    """Canonical device string for the CPU-only constraint. Use everywhere a model
    or tensor is placed, so no test silently allocates CUDA while the 2B job runs."""
    return "cpu"
