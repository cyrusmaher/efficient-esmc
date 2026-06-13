"""Tests for train.save_checkpoint — the rolling latest.pt writer.

Guards what matters for an 8-hour run:
  * roundtrip: the saved file holds model+optimizer+step+tokens+meta and reloads exactly
    (so a run can be evaluated at its latest state / resumed);
  * atomicity hygiene: no leftover ``.tpm`` after a good save;
  * NON-FATAL on failure: a bad path returns False (logged), never raises — a failed
    checkpoint must not kill training.

CPU-only, tiny model. `import train` is light (no CUDA at import; build_model lazy-imports
esm), but guard it so collection can't break a two-env run.
"""
import os
import sys

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
train = pytest.importorskip("train")


def _tiny_model_opt():
    torch.manual_seed(0)
    model = nn.Linear(8, 4)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95))
    # one step so the optimizer actually has state (exp_avg / exp_avg_sq) to round-trip
    loss = model(torch.randn(3, 8)).pow(2).sum()
    loss.backward()
    opt.step()
    return model, opt


def test_save_checkpoint_roundtrip(tmp_path):
    model, opt = _tiny_model_opt()
    path = str(tmp_path / "latest.pt")
    extra = {"arm": "esmc", "size": "matched-small", "run_id": "r0", "optimizer_kind": "adamw"}
    # save_checkpoint takes a LIST of optimizers (Muon+AdamW, or a single AdamW).
    assert train.save_checkpoint(path, model, [opt], step=123, tokens_seen=4567, extra=extra)
    assert os.path.exists(path) and not os.path.exists(path + ".tmp")   # atomic: no tmp left

    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert ck["step"] == 123 and ck["tokens_seen"] == 4567
    assert ck["arm"] == "esmc" and ck["size"] == "matched-small" and ck["run_id"] == "r0"
    assert ck["optimizer_kind"] == "adamw"
    assert "model" in ck and isinstance(ck["optimizers"], list) and "torch_rng" in ck

    # reload into fresh objects -> weights and optimizer state match exactly
    m2 = nn.Linear(8, 4)
    o2 = torch.optim.AdamW(m2.parameters(), lr=1e-3, betas=(0.9, 0.95))
    m2.load_state_dict(ck["model"])
    o2.load_state_dict(ck["optimizers"][0])
    for v, v2 in zip(model.state_dict().values(), m2.state_dict().values()):
        assert torch.equal(v, v2)
    # optimizer step counter survived
    assert o2.state_dict()["state"][0]["step"] == opt.state_dict()["state"][0]["step"]


def test_save_checkpoint_failure_is_nonfatal(tmp_path):
    model, opt = _tiny_model_opt()
    bad = str(tmp_path / "no_such_subdir" / "latest.pt")   # parent dir doesn't exist
    assert train.save_checkpoint(bad, model, [opt], 1, 1, {}) is False
    assert not os.path.exists(bad) and not os.path.exists(bad + ".tmp")


def test_cpu_checkpoint_has_no_cuda_rng():
    # finding-4 guard: a CPU model must not capture CUDA RNG (which would init CUDA).
    import tempfile
    model, opt = _tiny_model_opt()                          # CPU model
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "latest.pt")
        assert train.save_checkpoint(p, model, [opt], 1, 1, {})
        assert torch.load(p, map_location="cpu", weights_only=False)["cuda_rng"] is None


def test_factory_ckpt_eval_roundtrip(tmp_path):
    # finding-3 fix: a train.py checkpoint (arm+size+model) reconstructs via the factory
    # in eval and produces a working (ids, attn) -> (B,T,64) forward — no model config needed.
    pytest.importorskip("transformers")
    try:
        from models import build_model
        import eval_proteingym as ev
        model, _fwd, _meta = build_model("gemma-scratch", "matched-small", "cpu")
    except Exception as e:                                  # Gemma4 absent (protein-esm env) etc.
        pytest.skip(f"gemma-scratch factory unavailable: {e}")

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    path = str(tmp_path / "latest.pt")
    assert train.save_checkpoint(path, model, [opt], step=5, tokens_seen=10,
                                 extra={"arm": "gemma-scratch", "size": "matched-small",
                                        "run_id": "r"})
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    fwd = ev._forward_fn_from_factory_ckpt(ckpt, "cpu")
    ids = torch.randint(4, 24, (2, 16))
    attn = torch.ones(2, 16, dtype=torch.bool)
    out = fwd(ids, attn)
    assert out.shape == (2, 16, 64) and torch.isfinite(out).all()
