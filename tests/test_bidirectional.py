"""Bidirectional-attention tests for the Gemma protein-MLM arms (arms 2 & 3).

WHAT THIS GUARDS (METHODS.md sec. 2; bug history item (a)/Q2 depend on it):
the whole point of arms 2/3 is that the Gemma4 text backbone — *causal* by default —
is run as a BIDIRECTIONAL MLM encoder. If that flip silently fails (e.g. a future
transformers bump changes the `config.is_causal is False` "power feature", or the
`use_bidirectional_attention="all"` per-layer flag stops being honored on a fast
attention path), the model would still train and produce loss curves — it would just
be a left-to-right LM masquerading as an encoder, quietly invalidating every
downstream comparison. These tests fail loudly in that case.

TEST DESIGN — a discriminating pair (not just "something changed"):
  * SIGNAL: with `is_causal=False`, perturbing a LATE token j must move the logits at
    an EARLY position i<j. Causal attention CANNOT do this (i never sees j), so a
    non-zero delta at i is positive evidence of bidirectionality.
  * CONTROL: the SAME perturbation under a `is_causal=True` (default-causal) build must
    leave position i EXACTLY unchanged (delta == 0). This proves the probe actually
    discriminates — that delta_i>0 means "bidirectional", not "the probe always wiggles".
  * Both checks also assert the perturbed position j itself moves (delta_j>0), so a
    silently-dead/zeroed forward can't pass by having *everything* be 0.

BACKENDS: the bidirectional mask is asserted to be honored under BOTH `eager` and
`sdpa` (METHODS: "robust across attention backends"). `eager` is the canonical /
required path; `sdpa` is checked too (it runs on CPU here) since the 2B run uses a
fast path and the per-layer `is_causal=False` flag is what makes the fast path honor
bidirectionality. If a backend is unavailable on this CPU it's skipped, not failed.

CONSTRAINTS (a 2B job owns the GPU): every test here is CPU-only and tiny — it uses
the `tiny_gemma_config` conftest fixture (hidden 512, 4 layers) and `cpu_device`, and
asserts no CUDA is allocated. Nothing here is marked `slow`/`gpu`, so a bare `pytest`
runs it. These tests need transformers' Gemma4 arch and therefore run under the `ml`
env (/home/cyrus/miniconda3/envs/ml/bin/python); under `protein-esm` (esm's pinned
transformers fork has no Gemma4) the `tiny_gemma_config` fixture skips them cleanly.
"""
from __future__ import annotations

import sys

import pytest
import torch

# Project convention (mirrors conftest, which also puts src/ on sys.path).
sys.path.insert(0, "src")

import data  # noqa: E402  (VOCAB / AA_MIN / AA_MAX / CLS / EOS) — pure torch, both envs

# NOTE: `models_gemma` imports `Gemma4TextConfig`/`Gemma4TextModel` AT MODULE TOP, which
# do NOT exist in the `protein-esm` env (esm pins a transformers fork without Gemma4). A
# bare `import models_gemma` here would therefore raise ImportError at COLLECTION time —
# crashing the whole module before any fixture (which is what would SKIP these tests) runs.
# So we import it lazily inside the tests via this helper; collection then succeeds in both
# envs and the `tiny_gemma_config` fixture skips the bodies cleanly under `protein-esm`.
def _mg():
    import models_gemma as mg
    return mg


# --------------------------------------------------------------------------- #
# Helpers — all CPU, all deterministic.
# --------------------------------------------------------------------------- #
# An early position i and a late position j>i, with i strictly inside the
# sequence (not <cls> at 0) and j strictly inside (not <eos> at T-1). Causal
# attention lets j see i but never i see j, which is exactly the asymmetry the
# control exploits.
_SEQ_LEN = 16
_EARLY_I = 1
_LATE_J = _SEQ_LEN - 2


def _clean_sequence(seq_len: int = _SEQ_LEN):
    """A single clean (unmasked, unpadded) protein sequence: <cls> AAs... <eos>.

    Returns (input_ids[1,T] long, attention_mask[1,T] bool). Uses only standard
    amino-acid ids so a perturbation can stay within the valid AA range.
    """
    residues = [data.AA_MIN + (k % (data.AA_MAX - data.AA_MIN)) for k in range(seq_len - 2)]
    ids = [data.CLS] + residues + [data.EOS]
    input_ids = torch.tensor([ids], dtype=torch.long)
    attn = torch.ones_like(input_ids, dtype=torch.bool)
    return input_ids, attn


def _perturb_token(input_ids: torch.Tensor, pos: int) -> torch.Tensor:
    """Return a copy of input_ids with the token at `pos` changed to a DIFFERENT
    valid standard amino-acid id (wrap within [AA_MIN, AA_MAX))."""
    x = input_ids.clone()
    orig = int(x[0, pos].item())
    span = data.AA_MAX - data.AA_MIN
    x[0, pos] = data.AA_MIN + ((orig - data.AA_MIN + 1) % span)
    assert int(x[0, pos].item()) != orig, "perturbation must actually change the token"
    return x


def _early_late_delta(forward, input_ids: torch.Tensor) -> tuple[float, float]:
    """Perturb the LATE token j, return (|Δlogits at early i|, |Δlogits at j|).

    `forward(x) -> logits[1,T,vocab]`. Runs under no_grad; caller puts the model in
    eval() so the result is deterministic (no dropout).
    """
    with torch.no_grad():
        base = forward(input_ids)
        pert = forward(_perturb_token(input_ids, _LATE_J))
    delta_i = (base[0, _EARLY_I] - pert[0, _EARLY_I]).abs().max().item()
    delta_j = (base[0, _LATE_J] - pert[0, _LATE_J]).abs().max().item()
    return delta_i, delta_j


def _build_causal_control(base_config):
    """Build a CAUSAL twin of the bidirectional model: identical Gemma4 body +
    linear head, but `config.is_causal=True` (the Gemma default) — i.e. NOT run
    through `_make_bidirectional`. This is the discriminating control: the same
    late-token perturbation must leave the early position EXACTLY unchanged.

    Returns a `forward(input_ids) -> logits` callable (CPU, eval mode). We avoid
    `GemmaProteinMLM` here on purpose — its __init__ always flips to bidirectional —
    and instead drive `Gemma4TextModel` directly so this stays a faithful causal
    reference rather than a re-flipped bidirectional one.
    """
    import torch.nn as nn
    from transformers import Gemma4TextModel

    cfg = base_config
    cfg.is_causal = True                 # default Gemma causal (NOT bidirectional)
    cfg._attn_implementation = "eager"   # eager always honors the (causal) mask
    torch.manual_seed(0)
    body = Gemma4TextModel(cfg).eval()
    head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False).eval()

    def forward(input_ids: torch.Tensor) -> torch.Tensor:
        attn = torch.ones_like(input_ids, dtype=torch.long)
        out = body(input_ids=input_ids, attention_mask=attn, use_cache=False)
        return head(out.last_hidden_state)

    return forward


def _assert_no_cuda():
    """The 2B job owns the GPU: nothing in this module may allocate CUDA."""
    assert torch.cuda.device_count() == 0 or not torch.cuda.is_initialized(), (
        "a bidirectional test initialized CUDA; these tests must stay CPU-only "
        "(the 2B run owns the GPU)"
    )


# --------------------------------------------------------------------------- #
# Tests. Each depends on `tiny_gemma_config` (skips under `protein-esm`) and
# `cpu_device` from conftest, so they are tiny + CPU-only by construction.
# --------------------------------------------------------------------------- #
def test_eager_bidirectional_early_position_moves(tiny_gemma_config, cpu_device):
    """SIGNAL (eager, required): is_causal=False -> perturbing a late token j moves
    the EARLY position i<j. This is the core bidirectionality guarantee; eager is the
    canonical path that always honors the explicit 4D mask."""
    torch.manual_seed(0)
    model = _mg().GemmaProteinMLM.from_scratch(
        tiny_gemma_config, attn_impl="eager").to(cpu_device)
    model.eval()
    assert model.config.is_causal is False
    assert model.config._attn_implementation == "eager"

    input_ids, _ = _clean_sequence()
    delta_i, delta_j = _early_late_delta(lambda x: model(x), input_ids.to(cpu_device))

    assert delta_j > 1e-6, (
        f"perturbed position j={_LATE_J} did not move (delta_j={delta_j:.3e}); "
        "forward looks dead/zeroed — the test would be vacuous"
    )
    assert delta_i > 1e-6, (
        f"early position i={_EARLY_I} did NOT move (delta_i={delta_i:.3e}) when a LATE "
        f"token j={_LATE_J} changed: the eager build is behaving CAUSALLY, not "
        "bidirectionally (is_causal=False not honored)"
    )
    _assert_no_cuda()


def test_causal_control_early_position_unchanged(tiny_gemma_config, cpu_device):
    """CONTROL: the SAME perturbation under a default-CAUSAL build (is_causal=True)
    must leave the early position EXACTLY unchanged (delta == 0). Proves the probe
    discriminates — delta_i>0 in the signal test means 'bidirectional', not noise."""
    forward = _build_causal_control(tiny_gemma_config)
    input_ids, _ = _clean_sequence()
    delta_i, delta_j = _early_late_delta(forward, input_ids.to(cpu_device))

    assert delta_j > 1e-6, (
        f"perturbed position j={_LATE_J} did not move even causally "
        f"(delta_j={delta_j:.3e}); causal control forward looks dead"
    )
    # Exactly 0: position i (which causally cannot see j) must be bit-identical.
    assert delta_i == 0.0, (
        f"CAUSAL control changed the early position i={_EARLY_I} (delta_i={delta_i:.3e}) "
        f"when a LATER token j={_LATE_J} moved. A causal model CANNOT do this — the "
        "control is not actually causal, so the bidirectionality probe can't be trusted"
    )
    _assert_no_cuda()


def test_eager_signal_strictly_exceeds_causal_control(tiny_gemma_config, cpu_device):
    """The signal/control pair, side by side: eager-bidirectional moves the early
    position while the causal twin does not. Ties the two halves together so the
    discrimination is asserted as one fact (bidir delta_i > causal delta_i == 0)."""
    mg = _mg()
    torch.manual_seed(0)
    model = mg.GemmaProteinMLM.from_scratch(tiny_gemma_config, attn_impl="eager").to(cpu_device)
    model.eval()
    bidir_i, _ = _early_late_delta(lambda x: model(x), _clean_sequence()[0].to(cpu_device))

    # Fresh config object for the control (the signal model mutated its own config).
    causal_fwd = _build_causal_control(mg.small_test_config())
    causal_i, _ = _early_late_delta(causal_fwd, _clean_sequence()[0].to(cpu_device))

    assert causal_i == 0.0, f"causal control leaked (delta_i={causal_i:.3e})"
    assert bidir_i > causal_i, (
        f"bidirectional early-position delta ({bidir_i:.3e}) did not strictly exceed the "
        f"causal control ({causal_i:.3e}); the bidirectional flip is not taking effect"
    )
    _assert_no_cuda()


@pytest.mark.parametrize("attn_impl", ["eager", "sdpa"])
def test_attn_impls_honor_bidirectional_mask(tiny_gemma_config, cpu_device, attn_impl):
    """Both `eager` and `sdpa` must honor the bidirectional mask (METHODS: 'robust
    across attention backends'; the 2B run uses a fast path). `eager` is required;
    `sdpa` is checked here too because it runs on CPU — if a backend is unavailable
    on this machine the test is skipped (not failed)."""
    torch.manual_seed(0)
    try:
        model = _mg().GemmaProteinMLM.from_scratch(tiny_gemma_config, attn_impl=attn_impl)
    except (RuntimeError, ValueError, ImportError) as exc:
        if attn_impl == "eager":
            raise  # eager must always work
        pytest.skip(f"{attn_impl} attention unavailable on this CPU build: {exc}")
    model = model.to(cpu_device)
    model.eval()
    assert model.config._attn_implementation == attn_impl

    input_ids, _ = _clean_sequence()
    try:
        delta_i, delta_j = _early_late_delta(lambda x: model(x), input_ids.to(cpu_device))
    except (RuntimeError, NotImplementedError) as exc:
        if attn_impl == "eager":
            raise
        pytest.skip(f"{attn_impl} forward not supported on this CPU build: {exc}")

    assert delta_j > 1e-6, f"{attn_impl}: perturbed position j did not move (forward dead?)"
    assert delta_i > 1e-6, (
        f"{attn_impl} attention did NOT honor the bidirectional mask: early position "
        f"i={_EARLY_I} stayed fixed (delta_i={delta_i:.3e}) when late token j={_LATE_J} "
        "moved — this backend is still attending causally"
    )
    _assert_no_cuda()
