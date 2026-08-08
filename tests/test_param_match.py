"""Parameter-matching guardrail tests for the 3-arm protein-MLM comparison.

The whole study (docs/METHODS.md sec. 2) hinges on the three arms being matched on
NON-EMBEDDING BODY params (~1.88-1.94B at the real "matched-e2b" scale). These tests
pin that match so the historical bugs below cannot silently come back:

  (a) The matched-e2b Gemma-SCRATCH body once came out 1.323B vs Arm-3's real 1.877B
      — a 42% mismatch — because the E2B structural quirks
      (num_kv_shared_layers / use_double_wide_mlp / layer_types) were dropped. We assert
      (1) the scratch body == the pretrained-path body config to <0.1%, (2) it equals
      ~1.877B, and (3) the built E2B config actually carries those three quirks.

CPU / META ONLY. A 2B job owns the GPU, so every model here is built on the `meta`
device (shapes/param-counts only, no data, no CUDA allocation, no ~28GB download).
The one test that does the REAL Arm-3 `from_pretrained` (28GB download + multi-GB
load) is marked ``slow`` and skipped by default.

Env routing (see tests/run_tests.sh):
  * Gemma-side tests run under `ml` (transformers 5.11 with Gemma4). They self-skip
    under `protein-esm` via the ``tiny_gemma_config`` / ``gemma4_available`` fixtures.
  * ESMC-side tests ``pytest.importorskip("esm")`` so they only run under `protein-esm`
    (``/home/cyrus/miniconda3/envs/protein-esm/bin/python``); they no-op under `ml`.

Why a second from_scratch build stands in for Arm-3's body on meta: Arm-2
(``gemma-scratch``) and Arm-3 (``gemma-pretrained``) share ``_gemma_config("matched-e2b")``
*structurally*, so a download-free scratch build is an exact proxy for the pretrained
body SHAPE (the factory itself uses this trick as its PROTEINLM_DEBUG build-time guard,
src/models.py). The real-download equivalence is covered by the ``slow`` test.
"""
from __future__ import annotations

import sys

import pytest
import torch

# Project convention: put repo src/ on sys.path. conftest also does this, but the
# repo's documented pattern is an explicit insert in each test module.
sys.path.insert(0, "src")


# Build everything on meta: no real storage, no CUDA, no data — just shapes/counts.
META = "meta"


def _build_on_meta(arm: str, size: str):
    """Build an arm's model on the meta device and return just the nn.Module.

    `meta` means parameters have shape/dtype but no storage, so this is free and
    never touches CUDA or downloads weights. We only ever read `.numel()` off it.
    """
    import models

    with torch.device(META):
        model, _forward_fn, _meta = models.build_model(arm, size, device=META)
    return model


# ===========================================================================
# Gemma side (Arms 2 & 3). Run under `ml`. Skip cleanly under `protein-esm`.
# ===========================================================================

def test_matched_e2b_gemma_scratch_body_equals_pretrained_body(gemma4_available):
    """Arm-2 (scratch) BODY == Arm-3 (pretrained-path) BODY config, to <0.1%.

    This is THE 42%-mismatch guard. Both arms share `_gemma_config("matched-e2b")`,
    so on meta a second scratch build is a download-free proxy for the pretrained
    body shape (see module docstring / src/models.py PROTEINLM_DEBUG guard). They
    must be EQUAL (the historical bug made them 1.323B vs 1.877B).
    """
    if not gemma4_available:
        pytest.skip("Gemma4 not in this env's transformers (Gemma arms run under `ml`)")
    import models
    from models_gemma import GemmaProteinMLM

    with torch.device(META):
        scratch = models.build_model("gemma-scratch", "matched-e2b", device=META)[0]
        # Download-free proxy for the Arm-3 (pretrained) body: build from the SAME
        # config the from_pretrained path uses. Identical structure -> identical body.
        pretrained_proxy = GemmaProteinMLM.from_scratch(
            models._gemma_config("matched-e2b")
        )

    n_scratch = models.body_param_count(scratch)
    n_pre = models.body_param_count(pretrained_proxy)
    rel = abs(n_scratch - n_pre) / max(n_scratch, n_pre, 1)
    assert rel < 1e-3, (
        f"matched-e2b Gemma scratch body ({n_scratch:,}) != pretrained-path body "
        f"({n_pre:,}); rel diff {rel:.4%} (>0.1%). A dropped E2B quirk "
        f"(num_kv_shared_layers / use_double_wide_mlp / layer_types) reintroduces "
        f"the historical 42% mismatch."
    )


def test_matched_e2b_gemma_body_is_1877B(gemma4_available):
    """The matched-e2b Gemma BODY equals the real E2B text body, ~1.877B (<0.5%).

    Pins the absolute number, not just arm-2==arm-3 — the 42% regression made BOTH
    arms wrong together if the proxy were the only check. METHODS sec. 2: ~1.877B.
    """
    if not gemma4_available:
        pytest.skip("Gemma4 not in this env's transformers (Gemma arms run under `ml`)")
    import models

    model = _build_on_meta("gemma-scratch", "matched-e2b")
    body = models.body_param_count(model)
    expected = 1.877e9
    rel = abs(body - expected) / expected
    assert rel < 0.005, (
        f"matched-e2b Gemma body {body:,} ({body/1e9:.4f}B) != expected ~1.877B "
        f"(rel diff {rel:.3%}). METHODS sec. 2 anchors the E2B text body at 1.877B."
    )


def test_matched_e2b_config_carries_e2b_quirks(gemma4_available):
    """The 42%-bug GUARD on the config itself: the matched-e2b Gemma config MUST
    carry num_kv_shared_layers / use_double_wide_mlp / layer_types (the three quirks
    whose omission produced the 1.323B vs 1.877B mismatch).
    """
    if not gemma4_available:
        pytest.skip("Gemma4 not in this env's transformers (Gemma arms run under `ml`)")
    import models

    cfg = models._gemma_config("matched-e2b")
    # KV-sharing across layers (transformers default 0 -> would inflate KV params).
    assert getattr(cfg, "num_kv_shared_layers", 0) == 20, (
        f"num_kv_shared_layers={getattr(cfg, 'num_kv_shared_layers', None)!r}, "
        f"expected 20 (released E2B). Missing -> body param mismatch."
    )
    # Double-wide MLP (~doubles MLP params; transformers default False).
    assert getattr(cfg, "use_double_wide_mlp", False) is True, (
        f"use_double_wide_mlp={getattr(cfg, 'use_double_wide_mlp', None)!r}, "
        f"expected True (released E2B). Missing -> ~half the MLP params lost."
    )
    # Per-layer attention types: 35 layers, full_attention every 5th (idx 4,9,...).
    layer_types = getattr(cfg, "layer_types", None)
    assert layer_types is not None and len(layer_types) == cfg.num_hidden_layers == 35, (
        f"layer_types must be a 35-entry list matching num_hidden_layers; "
        f"got {None if layer_types is None else len(layer_types)} entries."
    )
    full_idx = {i for i, t in enumerate(layer_types) if t == "full_attention"}
    assert full_idx == {4, 9, 14, 19, 24, 29, 34}, (
        f"unexpected full_attention layer indices {sorted(full_idx)}; "
        f"expected every 5th (4,9,...,34) per the released E2B interleave."
    )


def test_matched_small_gemma_body_within_5pct_of_54_9M(gemma4_available):
    """The matched-small Gemma body is within 5% of 54.9M (fast-harness anchor).

    METHODS sec. 6 / src/models.py: small Gemma body 54.879M, matched to the ESMC
    small anchor (54.576M, +0.55%). Pins the small tier so the harness check stays
    param-matched too.
    """
    if not gemma4_available:
        pytest.skip("Gemma4 not in this env's transformers (Gemma arms run under `ml`)")
    import models

    model = _build_on_meta("gemma-scratch", "matched-small")
    body = models.body_param_count(model)
    expected = 54.9e6
    rel = abs(body - expected) / expected
    assert rel < 0.05, (
        f"matched-small Gemma body {body:,} ({body/1e6:.3f}M) not within 5% of "
        f"54.9M (rel diff {rel:.3%})."
    )


def test_gemma_rejects_esmc_150m_size(gemma4_available):
    """The ESMC-only 150M size must not silently map Gemma arms to matched-e2b."""
    if not gemma4_available:
        pytest.skip("Gemma4 not in this env's transformers (Gemma arms run under `ml`)")
    import models

    with pytest.raises(ValueError, match="ESMC-only"):
        models.build_model("gemma-scratch", "esmc-150m", device=META)


def test_no_cuda_allocated_building_gemma_bodies(gemma4_available):
    """Belt-and-suspenders: building the Gemma bodies here must NOT touch CUDA
    (the 2B job owns the GPU). meta-device builds allocate no real storage at all.
    """
    if not gemma4_available:
        pytest.skip("Gemma4 not in this env's transformers (Gemma arms run under `ml`)")
    import models

    model = _build_on_meta("gemma-scratch", "matched-e2b")
    devices = {p.device.type for p in model.parameters()}
    assert devices == {"meta"}, f"expected all params on meta, got {devices}"
    if torch.cuda.is_available():
        assert torch.cuda.memory_allocated() == 0, "param-match build allocated CUDA memory"


@pytest.mark.slow
def test_matched_e2b_pretrained_real_body_matches_scratch(gemma4_available):
    """REAL Arm-3 from_pretrained body == Arm-2 scratch body (<0.1%).

    The non-slow proxy test asserts arm2==arm3 via a second scratch build; this one
    actually loads the released E2B text backbone (Arm-3's true path: re-init token
    embedding + PLE + MLM head) and re-checks. SLOW: ~28GB download + multi-GB load,
    so skipped by default; opt in with `-m slow` when the GPU/bandwidth is free.
    """
    if not gemma4_available:
        pytest.skip("Gemma4 not in this env's transformers (Gemma arms run under `ml`)")
    import models

    # Real download (Arm 3). Build on CPU (from_pretrained forces bf16); body count only.
    scratch = _build_on_meta("gemma-scratch", "matched-e2b")
    pretrained = models.build_model("gemma-pretrained", "matched-e2b", device="cpu")[0]
    n_scratch = models.body_param_count(scratch)
    n_pre = models.body_param_count(pretrained)
    rel = abs(n_scratch - n_pre) / max(n_scratch, n_pre, 1)
    assert rel < 1e-3, (
        f"REAL pretrained E2B body ({n_pre:,}) != scratch body ({n_scratch:,}); "
        f"rel diff {rel:.4%}. Arm-2/Arm-3 param match broken at full scale."
    )


# ===========================================================================
# ESMC side (Arm 1). Run ONLY under `protein-esm`
# (/home/cyrus/miniconda3/envs/protein-esm/bin/python) via importorskip('esm').
# ===========================================================================

def _esmc_body_count(net) -> int:
    """Non-embedding BODY of an ESMC model: total minus the token embedding (`embed`)
    and the RegressionHead MLM head (`sequence_head`) — mirrors the Gemma body metric
    (everything but vocab-indexed embedding + MLM head) for an apples-to-apples match.
    """
    total = sum(p.numel() for p in net.parameters())
    excluded = 0
    for name in ("embed", "sequence_head"):
        mod = getattr(net, name, None)
        if mod is not None:
            excluded += sum(p.numel() for p in mod.parameters())
    return total - excluded


def _build_esmc_on_meta(d_model: int, n_heads: int, n_layers: int):
    from esm.models.esmc import ESMC
    from esm.tokenization import EsmSequenceTokenizer

    with torch.device(META):
        return ESMC(d_model, n_heads, n_layers, EsmSequenceTokenizer())


def test_esmc_matched_e2b_body_about_1_94B():
    """ESMC matched-e2b BODY ~1.94B (within 0.5%). METHODS sec. 2 / ESMC_CONFIGS.

    Built on meta (the real model is ~2B; never allocate it). Needs `esm` -> runs
    only under the protein-esm interpreter; importorskip makes it a no-op under `ml`.
    """
    pytest.importorskip("esm")
    import models

    sz = models.ESMC_CONFIGS["matched-e2b"]
    net = _build_esmc_on_meta(sz.d_model, sz.n_heads, sz.n_layers)
    body = _esmc_body_count(net)
    expected = 1.94e9
    rel = abs(body - expected) / expected
    assert rel < 0.005, (
        f"ESMC matched-e2b body {body:,} ({body/1e9:.4f}B) not ~1.94B "
        f"(rel diff {rel:.3%})."
    )
    # Regression guard: models.body_param_count must itself exclude ESMC's embed +
    # sequence_head (it's what the dashboard FLOPs axis uses as N). Compared against the
    # independent local oracle above, so a future regression in either fails here.
    assert models.body_param_count(net) == body, (
        f"models.body_param_count={models.body_param_count(net):,} != "
        f"_esmc_body_count={body:,} — ESMC embed/sequence_head no longer excluded.")


def test_esmc_matched_e2b_body_within_5pct_of_gemma_body():
    """The matched-e2b ESMC body is within 5% of the matched-e2b Gemma body.

    This is the CROSS-ARM match that the whole comparison rests on. ESMC ~1.935B vs
    Gemma ~1.877B -> ~3.0%, inside 5%. Gemma's body number is taken from METHODS
    sec. 2 (1.877B) so this test is self-contained under `protein-esm` (which has no
    Gemma4); the Gemma-side tests above pin that 1.877B independently under `ml`.
    """
    pytest.importorskip("esm")
    import models

    sz = models.ESMC_CONFIGS["matched-e2b"]
    net = _build_esmc_on_meta(sz.d_model, sz.n_heads, sz.n_layers)
    esmc_body = _esmc_body_count(net)
    gemma_body = 1.877e9  # pinned independently by the Gemma-side tests (run under `ml`)
    rel = abs(esmc_body - gemma_body) / max(esmc_body, gemma_body)
    assert rel < 0.05, (
        f"ESMC body {esmc_body/1e9:.4f}B vs Gemma body {gemma_body/1e9:.4f}B differ "
        f"by {rel:.3%} (>5%); arms not param-matched."
    )


def test_esmc_matched_e2b_scaling_rule():
    """ESMC scaling rule (METHODS sec. 2 / Table S1): head_dim == 64 and the aspect
    ratio d_model/n_layers == 32, held across all sizes. Pins the matched-e2b point
    on that curve so the chosen dims can't drift off it.
    """
    pytest.importorskip("esm")
    import models

    sz = models.ESMC_CONFIGS["matched-e2b"]
    assert sz.d_model % sz.n_heads == 0, "d_model must be divisible by n_heads"
    head_dim = sz.d_model // sz.n_heads
    assert head_dim == 64, f"head_dim={head_dim}, expected 64 (ESMC scaling rule)."
    assert sz.d_model / sz.n_layers == 32, (
        f"d_model/n_layers={sz.d_model / sz.n_layers}, expected 32 (ESMC aspect ratio)."
    )


def test_esmc_150m_body_about_151M():
    """ESMC 150M-class probe should land near the requested parameter budget."""
    pytest.importorskip("esm")
    import models

    sz = models.ESMC_CONFIGS["esmc-150m"]
    assert sz.d_model % sz.n_heads == 0, "d_model must be divisible by n_heads"
    assert sz.d_model // sz.n_heads == 64, "ESMC 150M probe should keep 64-d heads"
    net = _build_esmc_on_meta(sz.d_model, sz.n_heads, sz.n_layers)
    body = _esmc_body_count(net)
    expected = 151.49e6
    rel = abs(body - expected) / expected
    assert rel < 0.005, (
        f"ESMC 150M body {body:,} ({body/1e6:.3f}M) not ~151.49M "
        f"(rel diff {rel:.3%})."
    )


def test_esmc_matched_small_body_matches_anchor(esmc_small_dims):
    """ESMC matched-small body == the conftest anchor (54.576M) it claims, exactly.

    Cross-checks the figure baked into the `esmc_small_dims` fixture against a real
    (meta) build, so the anchor that the Gemma small match is derived from can't rot.
    """
    pytest.importorskip("esm")
    net = _build_esmc_on_meta(
        esmc_small_dims["d_model"],
        esmc_small_dims["n_heads"],
        esmc_small_dims["n_layers"],
    )
    body = _esmc_body_count(net)
    expected = esmc_small_dims["expected_nonemb_body_params"]
    rel = abs(body - expected) / expected
    assert rel < 1e-3, (
        f"ESMC small body {body:,} != fixture anchor {expected:,} "
        f"(rel diff {rel:.4%})."
    )
