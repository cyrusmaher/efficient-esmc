"""Tests for Arm 4 (chosen design): "gemma-letterinit" — matched-params LETTER-INIT.

This arm is arm 3's architecture (pretrained body + freshly-built 64-token protein I/O) with
ONE change: the protein embedding / PLE / MLM-head rows are SEEDED from the pretrained Gemma
rows of the token each protein symbol maps to (amino acid -> its single-char letter piece),
instead of random. So it must have the SAME trainable-param count as arms 2/3 (a true
init-only difference), and the seeding must copy the right rows.

The real seeding needs the 28GB E2B weights, so we test the MECHANISM offline: a small random
GemmaProteinMLM + a fake full-vocab embedding/PLE + a stub tokenizer, then assert the rows were
copied correctly. Gated on gemma4_available (Gemma arms run under `ml`).
"""
from __future__ import annotations

import pytest
import torch

import data


class _SmallStub:
    """Maps each non-special VOCAB token to a distinct small Gemma id (>=5); UNK (3) otherwise."""
    unk_token_id = 3

    def __init__(self):
        self._m, nxt = {}, 5
        for tok in data.VOCAB:
            if tok in ("<cls>", "<pad>", "<eos>", "<unk>", "<mask>"):
                continue
            self._m[tok] = nxt
            nxt += 1
        self.max_id = nxt - 1

    def convert_tokens_to_ids(self, tok):
        return self._m.get(tok, self.unk_token_id)


def test_letterinit_seeds_rows_and_is_param_matched(gemma4_available):
    if not gemma4_available:
        pytest.skip("Gemma arms run under `ml`")
    import models_gemma as mg
    import models
    torch.manual_seed(0)

    cfg = mg.small_test_config()
    model = mg.GemmaProteinMLM.from_scratch(cfg, attn_impl="eager")

    # Param count must equal a second from_scratch model (arm 2/3 architecture) — letter-init
    # changes only VALUES, never the parameter set.
    twin = mg.GemmaProteinMLM.from_scratch(mg.small_test_config(), attn_impl="eager")
    assert models.body_param_count(model) == models.body_param_count(twin), "param count changed"

    hidden = cfg.hidden_size
    ple_dim = cfg.num_hidden_layers * cfg.hidden_size_per_layer_input
    stub = _SmallStub()   # maps AA/ambiguity letters to ids 5..~32, all < the 64-token vocab

    # Make each SOURCE row identifiable: fill row g of the (pre-_init_io) embed/PLE with g.
    # _gather_letter_rows reads these by the mapped Gemma id; the stub ids are < 64 so the
    # model's own 64-vocab tables stand in for the full pretrained tables.
    with torch.no_grad():
        for g in range(model.body.embed_tokens.weight.shape[0]):
            model.body.embed_tokens.weight[g].fill_(float(g))
        for g in range(model.body.embed_tokens_per_layer.weight.shape[0]):
            model.body.embed_tokens_per_layer.weight[g].fill_(float(g) * 0.5)

    rows = model._gather_letter_rows(stub)   # gather BEFORE rebuilding I/O
    model._init_io()                          # fresh random protein I/O
    pad_row = model.body.embed_tokens.weight[40].detach().clone()  # an UNUSED padded row
    model._apply_letter_rows(rows)            # seed from gathered rows

    p2g, _ = mg.build_protein_to_gemma(tokenizer=stub)
    ie = model.body.embed_tokens.weight
    ip = model.body.embed_tokens_per_layer.weight
    ih = model.mlm_head.weight

    # every amino-acid row is seeded from its mapped Gemma row (constant == gid)
    n_aa = 0
    for pid in range(data.AA_MIN, data.AA_MAX):
        gid = p2g[pid]
        assert torch.allclose(ie[pid], torch.full((hidden,), float(gid))), f"embed row {pid} not seeded"
        assert torch.allclose(ih[pid], torch.full((hidden,), float(gid))), f"head row {pid} not seeded"
        assert torch.allclose(ip[pid], torch.full((ple_dim,), float(gid) * 0.5)), f"PLE row {pid} not seeded"
        n_aa += 1
    assert n_aa == 20

    # ambiguity codes (X B U Z O) also seeded
    for amb in ("X", "B", "U", "Z", "O"):
        pid = data.TOK2ID[amb]; gid = p2g[pid]
        assert torch.allclose(ie[pid], torch.full((hidden,), float(gid)))

    # unused padded row 40 untouched by seeding
    assert torch.equal(model.body.embed_tokens.weight[40], pad_row), "padded row was modified"


def test_letterinit_factory_matched_small_builds(gemma4_available, cpu_device):
    if not gemma4_available:
        pytest.skip("Gemma arms run under `ml`")
    import models
    model, forward_fn, meta = models.build_model(
        "gemma-letterinit", "matched-small", device=cpu_device, attn_impl="eager")
    assert meta["arm"] == "gemma-letterinit" and meta["is_causal"] is False
    # matched-small is the random-body harness path; param count matches the gemma-scratch arch.
    sm, _, sm_meta = models.build_model("gemma-scratch", "matched-small", device=cpu_device,
                                        attn_impl="eager")
    assert meta["n_params"] == sm_meta["n_params"] and meta["n_params_body"] == sm_meta["n_params_body"]
