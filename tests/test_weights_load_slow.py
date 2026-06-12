"""Arm-3 (Gemma pretrained / transfer) weight-loading guards.

Two real bugs from this project's history motivate this file:

  (b) ``GemmaProteinMLM.from_pretrained`` once produced an Arm-3 model with a
      RANDOM body, because the released Gemma4 checkpoints are MULTIMODAL: the
      text-backbone weights are nested under ``model.language_model.``. A plain
      ``Gemma4TextModel.from_pretrained(repo)`` does NOT remap them, so it silently
      left the entire body newly-initialized — making Arm 3 identical to Arm 2 and
      Q2 (does human-language pretraining transfer?) meaningless. The fix remaps
      the prefix and ASSERTS no real body weight is missing.

  (the PLE re-init) the ~262k-vocab NLP Per-Layer-Embeddings table must be rebuilt
      for the 64-token protein vocab, or body-transfer and the Arm2/Arm3 param match
      silently break — surfaced here as ``vocab_size_per_layer_input == 64``.

This module has TWO tests:

  * ``test_arm3_pretrained_body_loads_exactly`` — @slow. The REAL guard: build Arm 3
    via ``from_pretrained`` on CPU (needs the ~8-28GB E2B/E4B download, hence
    @pytest.mark.slow → skipped by default while the 2B GPU job runs) and assert the
    loaded ``body.norm.weight`` is EXACTLY the raw checkpoint tensor
    ``model.language_model.norm.weight`` (the random-weights bug guard), plus
    ``is_causal is False`` and ``vocab_size_per_layer_input == 64`` (PLE rebuilt).

  * ``test_from_pretrained_raises_on_missing_body_weight`` — FAST companion. Tests
    the GUARD ITSELF without any download: monkeypatch the ``from_pretrained``
    download/load path to return a tiny fake checkpoint whose multimodal-prefixed
    state dict is MISSING one body weight (``model.language_model.norm.weight``), and
    assert ``from_pretrained`` raises. A positive control in the same test confirms the
    identical path SUCCEEDS (and loads ``norm.weight`` exactly) when nothing is missing,
    so the test cannot pass by always-raising.

CPU/meta only. Nothing here allocates CUDA. The Gemma arms run under the ``ml`` env
(transformers 5.11 with Gemma4); under ``protein-esm`` (esm's transformers fork, no
Gemma4) both tests SKIP cleanly via the ``gemma4_available`` fixture / config build.
"""
from __future__ import annotations

import glob
import os
import sys
import tempfile

import pytest

# Project convention (also done in conftest.py, repeated here so the module is
# importable/runnable directly): put the repo's src/ on sys.path.
sys.path.insert(0, "src")

import torch  # noqa: E402

# The multimodal-checkpoint text-backbone prefix that from_pretrained remaps. Mirror
# the constant used inside GemmaProteinMLM.from_pretrained so the raw-checkpoint
# comparison reads the SAME key the loader read.
TEXT_PREFIX = "model.language_model."

# Arm-3 backbone for the slow load test. METHODS validates the harness "at small
# scale (~150M; arm 3 via E2B)", so default to the E2B text backbone (the ~28GB
# download the @slow marker exists for); override via env var to point at E4B or a
# local snapshot without editing the test.
ARM3_REPO = os.environ.get("PROTEIN_LM_ARM3_REPO", "google/gemma-4-E2B")


# --------------------------------------------------------------------------- #
# SLOW: the real Arm-3 load. Needs the E2B/E4B download -> @pytest.mark.slow, so a
# bare `pytest` skips it (the 2B GPU job is running). CPU-only: from_pretrained does
# all loading on CPU; we never move anything to CUDA here.
# --------------------------------------------------------------------------- #
@pytest.mark.slow
def test_arm3_pretrained_body_loads_exactly(gemma4_available, cpu_device):
    """Arm 3 body weights load from the multimodal checkpoint EXACTLY (bug-b guard).

    Builds the real Arm-3 model and checks ``body.norm.weight`` against the raw
    checkpoint tensor ``model.language_model.norm.weight`` — the canary that would
    catch the "silently random body" bug. Also asserts bidirectionality
    (``is_causal is False``) and that the protein PLE was rebuilt
    (``vocab_size_per_layer_input == 64``).
    """
    if not gemma4_available:
        pytest.skip("Gemma4 not in this env's transformers (Gemma arms run under `ml`)")

    import models_gemma  # noqa: E402  (repo src on sys.path)
    from safetensors.torch import load_file  # noqa: E402
    from huggingface_hub import snapshot_download  # noqa: E402

    # Build Arm 3 on CPU. eager attn impl keeps the bidirectional/packing semantics
    # robust and avoids any fast-path CUDA kernels.
    model = models_gemma.GemmaProteinMLM.from_pretrained(
        ARM3_REPO, attn_impl="eager"
    )

    # Sanity: it must be the bidirectional encoder, not a causal LM, and the PLE
    # must have been rebuilt to the protein vocab (these are the other two bugs).
    assert model.config.is_causal is False, (
        "Arm 3 must be bidirectional (is_causal=False); causal -> wrong objective."
    )
    assert model.config.vocab_size_per_layer_input == 64, (
        "Per-Layer Embeddings must be rebuilt to the 64-token protein vocab "
        f"(got vocab_size_per_layer_input={model.config.vocab_size_per_layer_input}); "
        "otherwise the huge NLP PLE table breaks body-transfer + the Arm2/Arm3 match."
    )
    # And the rebuilt I/O really is 64-vocab on the modules themselves.
    assert model.body.embed_tokens_per_layer.num_embeddings == 64
    assert model.body.embed_tokens.num_embeddings == 64

    # Re-read the RAW checkpoint tensor for model.language_model.norm.weight straight
    # from the safetensors shards (the same files from_pretrained read), independent of
    # the model object, and compare to the loaded body.norm.weight.
    snap = snapshot_download(ARM3_REPO, allow_patterns=["*.safetensors"])
    ckpt_norm = None
    for f in sorted(glob.glob(os.path.join(snap, "*.safetensors"))):
        sd = load_file(f)
        key = TEXT_PREFIX + "norm.weight"
        if key in sd:
            ckpt_norm = sd[key]
            break
    assert ckpt_norm is not None, (
        f"'{TEXT_PREFIX}norm.weight' not found in {ARM3_REPO} safetensors; "
        "checkpoint layout changed (the from_pretrained remap would also break)."
    )

    loaded_norm = model.body.norm.weight.detach().cpu()
    # from_pretrained casts the loaded body to bf16; the released checkpoint is already
    # bf16, so aligning dtype is a lossless cast and equality stays EXACT. This catches
    # a random body (which would differ in essentially every element).
    ckpt_norm = ckpt_norm.detach().cpu().to(loaded_norm.dtype)
    assert loaded_norm.shape == ckpt_norm.shape, (
        f"norm.weight shape mismatch: loaded {tuple(loaded_norm.shape)} "
        f"vs checkpoint {tuple(ckpt_norm.shape)}"
    )
    assert torch.equal(loaded_norm, ckpt_norm), (
        "body.norm.weight does NOT equal the raw checkpoint "
        f"'{TEXT_PREFIX}norm.weight' -> Arm 3 body is (partly) RANDOM, the exact "
        "multimodal-prefix bug this test guards against. Q2 would be invalid."
    )


# --------------------------------------------------------------------------- #
# FAST: test the guard itself, no download. We monkeypatch the three things
# from_pretrained pulls in via *local* imports (resolved from their source modules
# at call time), so we can drive the whole CPU code path off a tiny fake checkpoint:
#   transformers.AutoConfig.from_pretrained   -> return a tiny Gemma4 config
#   huggingface_hub.snapshot_download         -> return a temp dir of fake shards
#   (safetensors.torch.load_file reads our real saved shard)
# The fake checkpoint stores the body weights under the correct multimodal prefix but
# DROPS one body tensor, so the prefix-strip yields a state dict missing norm.weight
# -> the in-method `assert not real_missing` must fire.
# --------------------------------------------------------------------------- #
def _write_fake_checkpoint(tmpdir: str, body_state_dict: dict, *, prefix: str,
                           drop_keys: tuple[str, ...] = ()) -> str:
    """Save a tiny multimodal-style safetensors shard from a body state dict.

    Keys are written under ``prefix`` (the multimodal nesting). ``drop_keys`` (body-
    relative, e.g. ``"norm.weight"``) are omitted to simulate a missing body weight.
    """
    from safetensors.torch import save_file

    drop = set(drop_keys)
    prefixed = {
        prefix + k: v.contiguous().clone()
        for k, v in body_state_dict.items()
        if k not in drop
    }
    path = os.path.join(tmpdir, "model.safetensors")
    save_file(prefixed, path)
    return path


def test_from_pretrained_raises_on_missing_body_weight(
    gemma4_available, monkeypatch, tmp_path, cpu_device
):
    """from_pretrained must RAISE when a body weight is missing after the prefix remap.

    Drives the real from_pretrained code path on CPU against a tiny fake checkpoint
    (NO download) and:
      * NEGATIVE: dropping ``model.language_model.norm.weight`` from the checkpoint
        makes the remapped state dict miss a body weight -> the method's
        `assert not real_missing` must fire (the bug-b guard).
      * POSITIVE control: the identical path with NOTHING dropped SUCCEEDS and loads
        ``body.norm.weight`` EXACTLY — so the test can't pass by always raising, and
        it also exercises is_causal/PLE-rebuild on the fast path.
    """
    if not gemma4_available:
        pytest.skip("Gemma4 not in this env's transformers (Gemma arms run under `ml`)")

    import models_gemma  # noqa: E402
    import huggingface_hub  # noqa: E402
    import transformers  # noqa: E402
    from transformers import Gemma4TextModel  # noqa: E402

    # A tiny bidirectional Gemma4 text body to source a realistic state dict + config.
    cfg = models_gemma.small_test_config()
    models_gemma._make_bidirectional(cfg)
    body = Gemma4TextModel(cfg)
    body_sd = body.state_dict()
    assert "norm.weight" in body_sd, "expected a body norm.weight to drop"

    # Patch the local-import targets of from_pretrained. (`from huggingface_hub import
    # snapshot_download` etc. resolve the name from the *source module* at call time,
    # so patching the attribute on that module is what from_pretrained will see.)
    monkeypatch.setattr(
        transformers.AutoConfig, "from_pretrained",
        staticmethod(lambda repo, *a, **k: cfg), raising=True,
    )

    # ---- NEGATIVE: norm.weight missing -> guard must fire -------------------
    bad_dir = str(tmp_path / "bad")
    os.makedirs(bad_dir, exist_ok=True)
    _write_fake_checkpoint(bad_dir, body_sd, prefix=TEXT_PREFIX,
                           drop_keys=("norm.weight",))
    monkeypatch.setattr(
        huggingface_hub, "snapshot_download",
        lambda repo, **k: bad_dir, raising=True,
    )
    with pytest.raises((AssertionError, RuntimeError)) as excinfo:
        models_gemma.GemmaProteinMLM.from_pretrained(
            "fake/missing-norm", attn_impl="eager"
        )
    # The message should name the offending body weight (proves it's the right guard,
    # not some incidental error).
    assert "norm.weight" in str(excinfo.value), (
        f"guard fired but for the wrong reason: {excinfo.value!r}"
    )

    # ---- POSITIVE control: nothing missing -> succeeds, norm matches exactly -
    good_dir = str(tmp_path / "good")
    os.makedirs(good_dir, exist_ok=True)
    _write_fake_checkpoint(good_dir, body_sd, prefix=TEXT_PREFIX, drop_keys=())
    monkeypatch.setattr(
        huggingface_hub, "snapshot_download",
        lambda repo, **k: good_dir, raising=True,
    )
    model = models_gemma.GemmaProteinMLM.from_pretrained(
        "fake/complete", attn_impl="eager"
    )
    assert model.config.is_causal is False
    assert model.config.vocab_size_per_layer_input == 64
    # body.norm.weight must equal the (correct) checkpoint tensor exactly (bf16 cast
    # is lossless from the float32 fake source for the values we wrote here is NOT
    # guaranteed in general, so compare against the bf16-cast reference — the same
    # contract the slow test asserts).
    ref = body_sd["norm.weight"].detach().cpu().to(model.body.norm.weight.dtype)
    got = model.body.norm.weight.detach().cpu()
    assert torch.equal(got, ref), (
        "positive control: loaded body.norm.weight != checkpoint norm.weight"
    )
