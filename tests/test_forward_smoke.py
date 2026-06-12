"""Forward/backward SMOKE tests for the arch-comparison arms (CPU-only, NOT slow).

Goal: prove each arm's full path — factory build -> one packed batch ->
``forward_fn`` -> logits -> ``cross_entropy(ignore_index=-100).backward()`` — runs
end-to-end on CPU and is numerically sane (finite loss + grads, loss ~ ln(vocab) at
init). This is the cheap canary that the wiring (forward signatures, seq_id routing,
MLM head shape, loss reduction) is intact before any GPU run.

What is asserted, per arm:
  * logits shape is (B, T, vocab=64) — the shared interface contract.
  * cross_entropy over masked positions (ignore_index=-100) is finite (no NaN/Inf).
  * loss at init is ~ ln(vocab) = ln(64) ≈ 4.159 — a freshly-initialized MLM-head
    over a 64-way softmax is near-uniform, so this catches a broken head / wrong
    vocab / accidental label leakage that would push the init loss far from ln(64).
  * backward() runs and produces at least one non-zero grad, with NO NaN/Inf in any
    grad (a dead/exploding init or a detached graph would trip here).

CONSTRAINTS (a 2B job owns the GPU): everything here is CPU-only (``device='cpu'``)
and tiny (the factory's ``matched-small`` tier, ~55M params, runs on CPU in seconds).
Nothing allocates CUDA and nothing downloads E2B, so these stay UNMARKED (collected by
the default ``-m "not slow and not gpu"``). The real-scale ``matched-e2b`` path (which
would download ~28GB for arm 3) is intentionally NOT exercised here.

ENVS (see tests/run_tests.sh):
  * ``test_gemma_scratch_*`` run under ``ml`` (transformers 5.11 w/ Gemma4). Under
    ``protein-esm`` they SKIP cleanly (the ``tiny_gemma_config`` fixture / the
    ``gemma4_available`` guard skip when this env's transformers lacks Gemma4).
  * ``test_esmc_*`` run under ``protein-esm`` (``pytest.importorskip('esm')``). Under
    ``ml`` (no ``esm``) they SKIP cleanly.

Both arms are driven through the SAME ``models.build_model`` factory + the SAME packed
batch (from the ``tiny_packed_corpus`` conftest fixture) so the test mirrors the real
training loop: both arms get IDENTICAL batches and only the per-arm mask derivation
(seq_id routing inside each ``forward_fn``) differs.
"""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

import data  # repo src/ is on sys.path via conftest (PAD, AA ids, etc.)
import data_packed  # PackedCorpus / make_packed_loader
import models  # build_model factory

# Shared interface contract: 64-token protein vocab (embedding width padded to 64).
VOCAB_SIZE = 64
LN_VOCAB = math.log(VOCAB_SIZE)  # ≈ 4.159 — expected MLM loss of a fresh head at init.


# --------------------------------------------------------------------------- #
# Helpers (shared by both arms so the two paths are exercised identically).
# --------------------------------------------------------------------------- #
def _one_packed_batch(prefix: str, batch_size: int = 4, max_len: int = 128):
    """Pull one PACKED batch ({input_ids, labels, seq_id, key_padding_mask}) from the
    tiny corpus. Packed (not streaming) because it is the loader the real run uses and
    it exercises the seq_id routing both arms' ``forward_fn`` depend on. num_workers=0
    keeps it single-process / deterministic and CPU-cheap.
    """
    loader = data_packed.make_packed_loader(
        prefix, batch_size=batch_size, max_len=max_len,
        mask_rate=0.15, seed=0, steps=8, num_workers=0,
    )
    batch = next(iter(loader))
    # Sanity: this really is the packed format the factory routes on (seq_id, no
    # dense attention_mask — see data_packed.py module docstring).
    assert "seq_id" in batch and "attention_mask" not in batch
    # There must be at least one masked target, else the loss is undefined (all -100).
    assert int((batch["labels"] != -100).sum()) > 0, "tiny batch has no masked positions"
    return batch


def _assert_finite(t: torch.Tensor, what: str) -> None:
    assert torch.isfinite(t).all(), f"{what} contains NaN/Inf"


def _smoke_forward_backward(model, forward_fn, batch) -> float:
    """Run forward -> cross_entropy(ignore_index=-100) -> backward on CPU and assert
    the whole path is finite. Returns the scalar loss for the at-init ~ln(vocab) check.
    """
    labels = batch["labels"]
    logits = forward_fn(batch)

    # (1) Shape contract: (B, T, vocab).
    B, T = batch["input_ids"].shape
    assert logits.shape == (B, T, VOCAB_SIZE), (
        f"logits shape {tuple(logits.shape)} != {(B, T, VOCAB_SIZE)}")
    _assert_finite(logits, "logits")

    # (2) MLM loss over masked positions only (ignore_index=-100), as in train.py.
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100)
    _assert_finite(loss, "loss")

    # (3) Backward runs; grads are finite and not all-zero.
    loss.backward()
    grad_sum = 0.0
    saw_grad = False
    for p in model.parameters():
        if p.grad is None:
            continue
        saw_grad = True
        _assert_finite(p.grad, "gradient")
        grad_sum += p.grad.abs().sum().item()
    assert saw_grad, "no parameter received a gradient (graph detached?)"
    assert grad_sum > 0.0, "all gradients are exactly zero (dead init / no signal)"
    return float(loss.item())


def _assert_loss_at_init(loss: float) -> None:
    """A fresh MLM head over a 64-way softmax is near-uniform -> loss ≈ ln(64). Allow a
    generous band (random masked targets + tiny batch make it noisy) but tight enough to
    catch a broken head / wrong vocab / leaked labels (which would land far from ln(64))."""
    assert math.isfinite(loss)
    assert abs(loss - LN_VOCAB) < 1.0, (
        f"init loss {loss:.4f} not ~ ln(vocab)={LN_VOCAB:.4f}; "
        f"suggests a broken MLM head, wrong vocab size, or label leakage")


# --------------------------------------------------------------------------- #
# Arm 2 — Gemma4-scratch (random init, bidirectional MLM). Runs under `ml`.
# --------------------------------------------------------------------------- #
def test_gemma_scratch_forward_backward_smoke(tiny_packed_corpus, gemma4_available,
                                              cpu_device):
    """gemma-scratch: build via factory on CPU, one packed batch, forward -> (B,T,64),
    finite cross_entropy(ignore_index=-100).backward(), finite grads. CPU-only."""
    if not gemma4_available:
        pytest.skip("Gemma4 not in this env's transformers (Gemma arms run under `ml`)")

    torch.manual_seed(0)
    model, forward_fn, meta = models.build_model(
        "gemma-scratch", "matched-small", device=cpu_device, attn_impl="eager")
    # CPU-only intent: no parameter may have landed on CUDA.
    assert all(p.device.type == "cpu" for p in model.parameters()), "model not on CPU"
    assert meta["arm"] == "gemma-scratch" and meta["is_causal"] is False

    batch = _one_packed_batch(tiny_packed_corpus)
    loss = _smoke_forward_backward(model, forward_fn, batch)
    _assert_loss_at_init(loss)


# --------------------------------------------------------------------------- #
# Arm 1 — ESMC-arch (from scratch). Runs ONLY under `protein-esm` (esm import).
# --------------------------------------------------------------------------- #
def test_esmc_forward_backward_smoke(tiny_packed_corpus, cpu_device):
    """esmc: same smoke contract as gemma-scratch. Needs `esm`, so SKIPS under `ml`.
    Build via factory on CPU, one packed batch, forward -> (B,T,64), finite
    cross_entropy(ignore_index=-100).backward(), finite grads. CPU-only."""
    pytest.importorskip("esm")  # canonical guard: ESMC arm only under `protein-esm`.

    torch.manual_seed(0)
    model, forward_fn, meta = models.build_model(
        "esmc", "matched-small", device=cpu_device)
    assert all(p.device.type == "cpu" for p in model.parameters()), "model not on CPU"
    assert meta["arm"] == "esmc"

    batch = _one_packed_batch(tiny_packed_corpus)
    loss = _smoke_forward_backward(model, forward_fn, batch)
    _assert_loss_at_init(loss)
