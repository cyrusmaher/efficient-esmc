"""Tests for src/optim.build_optimizers — the Muon(2D body) + AdamW(rest) split.

The load-bearing guarantee: NO embedding / PLE / output-head param ever lands in Muon (Muon is
for matmul matrices; embeddings/heads are vocab-indexed gathers). Also: every requires_grad param
lands in exactly one group, both optimizer modes step + reduce a toy loss, and state round-trips.

CPU-only, offline; gated on gemma4_available (Gemma arms run under `ml`). The ESMC split is covered
indirectly by the name-based exclude set; the Gemma small model exercises embed_tokens + PLE + head.
"""
from __future__ import annotations

import types

import pytest
import torch
from torch import nn


def _cfg(**kw):
    base = dict(optimizer="muon", lr=4e-4, weight_decay=0.1,
                muon_lr=0.02, adamw_lr=3e-4, muon_momentum=0.95, muon_ns_steps=5)
    base.update(kw)
    return types.SimpleNamespace(**base)


def _small_gemma():
    import models_gemma as mg
    return mg.GemmaProteinMLM.from_scratch(mg.small_test_config(), attn_impl="eager")


class _TinyEsmcLike(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(8, 4)
        self.body = nn.Sequential(nn.Linear(4, 4), nn.LayerNorm(4))
        self.sequence_head = nn.Linear(4, 8)

    def forward(self, x):
        return self.sequence_head(self.body(self.embed(x)))


def test_muon_split_excludes_embeddings_and_head(gemma4_available):
    if not gemma4_available:
        pytest.skip("Gemma arms run under `ml`")
    import optim
    torch.manual_seed(0)
    model = _small_gemma()
    muon_p, adamw_2d, adamw_1d = optim.split_param_groups(model)

    # every requires_grad param in exactly one group
    n_req = sum(1 for p in model.parameters() if p.requires_grad)
    assert len(muon_p) + len(adamw_2d) + len(adamw_1d) == n_req

    # the embedding / PLE / MLM head must NOT be in the Muon group
    muon_ids = {id(p) for p in muon_p}
    for mod in (model.body.embed_tokens, model.body.embed_tokens_per_layer, model.mlm_head):
        for p in mod.parameters():
            assert id(p) not in muon_ids, "an embedding/PLE/head param leaked into Muon"
    # Muon group is non-trivial and all 2D
    assert muon_p and all(p.ndim == 2 for p in muon_p)
    # adamw_1d are all <2D (norms/biases/scalars)
    assert all(p.ndim < 2 for p in adamw_1d)


def test_build_optimizers_muon_steps_and_roundtrips(gemma4_available):
    if not gemma4_available:
        pytest.skip("Gemma arms run under `ml`")
    import optim
    import data
    torch.manual_seed(0)
    model = _small_gemma()
    optimizers, set_lr_mult = optim.build_optimizers(model, _cfg(optimizer="muon"))
    assert len(optimizers) == 2  # Muon + AdamW

    # WSD multiplier scales every group off its construction-time peak LR
    peaks = [[g["lr"] for g in o.param_groups] for o in optimizers]
    set_lr_mult(0.5)
    for o, pk in zip(optimizers, peaks):
        for g, p in zip(o.param_groups, pk):
            assert abs(g["lr"] - p * 0.5) < 1e-12
    set_lr_mult(1.0)
    for o, pk in zip(optimizers, peaks):
        for g, p in zip(o.param_groups, pk):
            assert abs(g["lr"] - p) < 1e-12

    # a few steps reduce a toy MLM loss
    B, T = 2, 16
    ids = torch.randint(data.AA_MIN, data.AA_MAX, (B, T))
    labels = ids.clone()
    losses = []
    for _ in range(5):
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        logits = model(ids)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                                 labels.reshape(-1))
        loss.backward()
        for opt in optimizers:
            opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0], f"Muon+AdamW did not reduce loss: {losses}"

    # state round-trips (Muon state has only 'momentum_buffer'; AdamW has 'step'+moments)
    states = [o.state_dict() for o in optimizers]
    model2 = _small_gemma()
    opt2, _ = optim.build_optimizers(model2, _cfg(optimizer="muon"))
    for o, sd in zip(opt2, states):
        o.load_state_dict(sd)  # must not raise


def test_set_lr_mult_survives_load_state_dict(gemma4_available):
    # Regression (roborev job 87): optimizer.load_state_dict replaces param_groups on resume;
    # set_lr_mult must keep working (it reads peak LRs from its closure, not g["base_lr"]) and
    # must restore the CONSTRUCTION peak, not the decayed lr saved in the checkpoint.
    if not gemma4_available:
        pytest.skip("Gemma arms run under `ml`")
    import optim
    torch.manual_seed(0)
    src = _small_gemma()
    src_opts, src_set = optim.build_optimizers(src, _cfg(optimizer="muon"))
    src_set(0.3)  # decay the source LRs (muon group now 0.02*0.3 = 0.006) before "saving"

    dst = _small_gemma()
    dst_opts, dst_set = optim.build_optimizers(dst, _cfg(optimizer="muon"))
    for d, s in zip(dst_opts, src_opts):
        d.load_state_dict(s.state_dict())   # resume: param_groups replaced (lr now 0.006)

    dst_set(1.0)  # must NOT KeyError, and must restore the construction peak (0.02), not 0.006
    muon_lrs = [g["lr"] for g in dst_opts[0].param_groups]
    assert all(abs(lr - 0.02) < 1e-9 for lr in muon_lrs), f"peak not restored from closure: {muon_lrs}"


def test_build_optimizers_adamw_single(gemma4_available):
    if not gemma4_available:
        pytest.skip("Gemma arms run under `ml`")
    import optim
    torch.manual_seed(0)
    model = _small_gemma()
    optimizers, _ = optim.build_optimizers(model, _cfg(optimizer="adamw"))
    assert len(optimizers) == 1 and isinstance(optimizers[0], torch.optim.AdamW)
    # the single AdamW covers ALL params
    n_in_opt = sum(len(g["params"]) for g in optimizers[0].param_groups)
    assert n_in_opt == sum(1 for p in model.parameters() if p.requires_grad)


def test_adamw_can_exclude_embeddings_from_weight_decay():
    import optim
    model = _TinyEsmcLike()
    opts, _ = optim.build_optimizers(
        model,
        _cfg(optimizer="adamw", no_weight_decay_embeddings=True),
    )
    assert len(opts) == 1
    groups = opts[0].param_groups
    embed_id = id(model.embed.weight)
    no_decay_groups = [g for g in groups if g["weight_decay"] == 0.0]
    assert any(embed_id in {id(p) for p in g["params"]} for g in no_decay_groups)
    decay_groups = [g for g in groups if g["weight_decay"] == pytest.approx(0.1)]
    assert all(embed_id not in {id(p) for p in g["params"]} for g in decay_groups)
