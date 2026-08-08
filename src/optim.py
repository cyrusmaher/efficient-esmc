"""Optimizer construction for the protein-LM study.

Next-round BASE: Muon (2D body matrices) + AdamW (everything else). Also supports single AdamW
(the old base, retained for the optimizer ablation).

Muon (torch.optim.Muon — canonical Keller-Jordan: Newton-Schulz coeffs (3.4445,-4.775,2.0315),
5 steps, Nesterov momentum 0.95, decoupled weight decay, adjust_lr_fn="original") orthogonalizes
the gradient update for 2D weight MATRICES. It must NOT see the token embedding, the Gemma
Per-Layer-Embeddings (PLE), or the output head — those are 2D but vocab-indexed *gathers*, not the
matmul matrices Muon is for (and Muon raises on anything that isn't ndim==2 anyway). So the split
mirrors models.body_param_count's exclude set EXACTLY:
  * MUON  group = the non-embedding BODY (the matched quantity): all attention q/k/v/o + MLP + the
    Gemma per-layer projection Linears + ESMC fused-qkv/out/ffn Linears (every 2D param NOT excluded).
  * ADAMW group = everything else: the excluded 2D tensors (embeddings / PLE / MLM-head /
    ESMC embed+sequence_head) AND all 1D params (RMSNorm/LayerNorm/q_norm/k_norm weights, biases,
    scalars). The 2D AdamW params get weight decay; the 1D ones get 0.0.

A single WSD multiplier is applied to ALL groups of BOTH optimizers each step (set_lr_mult), so the
Muon:AdamW LR ratio is preserved across warmup+decay.

bf16/fp32: Muon casts only the gradient to bf16 internally for the Newton-Schulz iteration; params
and momentum buffers stay in the param dtype (fp32 master weights) — composes with the train loop's
bf16 autocast, no hand-casting.
"""
from __future__ import annotations

import torch


# (owner_attr, child_name) pairs whose params are the vocab-indexed tensors EXCLUDED from Muon.
# Mirrors models.body_param_count() — keep in sync (test_optim.py guards against drift/leakage).
#   Gemma arms: body.embed_tokens, body.embed_tokens_per_layer (PLE), mlm_head.
#   ESMC arm:   embed, sequence_head.
def _embedding_param_ids(model) -> set:
    ids = set()
    body = getattr(model, "body", None)
    pairs = (
        (body, "embed_tokens"),
        (body, "embed_tokens_per_layer"),
        (model, "embed"),
    )
    for owner, name in pairs:
        mod = getattr(owner, name, None) if owner is not None else None
        if mod is not None:
            for p in mod.parameters():
                ids.add(id(p))
    return ids


def _excluded_param_ids(model) -> set:
    excl = set()
    body = getattr(model, "body", None)
    pairs = ((body, "embed_tokens"),
             (body, "embed_tokens_per_layer"),
             (model, "mlm_head"),
             (model, "embed"),
             (model, "sequence_head"))
    for owner, name in pairs:
        mod = getattr(owner, name, None) if owner is not None else None
        if mod is not None:
            for p in mod.parameters():
                excl.add(id(p))
    return excl


def split_param_groups(model):
    """Return (muon_params, adamw_2d, adamw_1d) by the name/identity rule above.
    muon = 2D params NOT in the exclude set; adamw_2d = excluded 2D (embeddings/PLE/heads);
    adamw_1d = everything ndim<2 (norms/biases/scalars)."""
    excl = _excluded_param_ids(model)
    muon, adamw_2d, adamw_1d = [], [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and id(p) not in excl:
            muon.append(p)
        elif p.ndim >= 2:                # excluded 2D: embeddings / PLE / output head
            adamw_2d.append(p)
        else:                             # ndim < 2: norms, biases, scalars
            adamw_1d.append(p)
    n_req = sum(1 for p in model.parameters() if p.requires_grad)
    assert len(muon) + len(adamw_2d) + len(adamw_1d) == n_req, (
        "param split lost params: a module may have been renamed so embeddings leaked into Muon")
    return muon, adamw_2d, adamw_1d


def build_optimizers(model, cfg):
    """Build the optimizer(s) for `model` from `cfg`. Returns (optimizers: list, set_lr_mult).

    cfg attributes used: optimizer ('adamw'|'muon'), lr, weight_decay, and (muon only) muon_lr,
    adamw_lr, muon_momentum, muon_ns_steps. set_lr_mult(mult) scales every group's lr by `mult`
    off its recorded base_lr (the shared WSD schedule multiplier).
    """
    no_wd_embeddings = bool(getattr(cfg, "no_weight_decay_embeddings", False))
    embedding_ids = _embedding_param_ids(model) if no_wd_embeddings else set()

    if cfg.optimizer == "adamw":
        # Old base / ablation: a single AdamW over ALL params (fully reproducible).
        if no_wd_embeddings:
            wd_params, no_wd_params = [], []
            for p in model.parameters():
                if not p.requires_grad:
                    continue
                (no_wd_params if id(p) in embedding_ids else wd_params).append(p)
            groups = []
            if wd_params:
                groups.append(dict(params=wd_params, lr=cfg.lr, weight_decay=cfg.weight_decay))
            if no_wd_params:
                groups.append(dict(params=no_wd_params, lr=cfg.lr, weight_decay=0.0))
            optimizers = [torch.optim.AdamW(
                groups,
                betas=(0.9, 0.95),
                eps=1e-8,
            )]
        else:
            optimizers = [torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(0.9, 0.95),
                                            weight_decay=cfg.weight_decay)]
    elif cfg.optimizer == "muon":
        muon_p, adamw_2d, adamw_1d = split_param_groups(model)
        assert muon_p, "no 2D body matrices found for Muon — param split is wrong for this arm"
        muon = torch.optim.Muon(
            muon_p, lr=cfg.muon_lr, momentum=cfg.muon_momentum, nesterov=True,
            weight_decay=cfg.weight_decay, ns_steps=cfg.muon_ns_steps, adjust_lr_fn="original")
        adamw_2d_decay = [p for p in adamw_2d if id(p) not in embedding_ids]
        adamw_2d_no_decay = [p for p in adamw_2d if id(p) in embedding_ids]
        adamw_groups = []
        if adamw_2d_decay:
            adamw_groups.append(
                dict(params=adamw_2d_decay, lr=cfg.adamw_lr, weight_decay=cfg.weight_decay)
            )
        if adamw_1d:
            adamw_groups.append(dict(params=adamw_1d, lr=cfg.adamw_lr, weight_decay=0.0))
        if adamw_2d_no_decay:
            adamw_groups.append(
                dict(params=adamw_2d_no_decay, lr=cfg.adamw_lr, weight_decay=0.0)
            )
        adamw = torch.optim.AdamW(
            adamw_groups,
            betas=(0.9, 0.95), eps=1e-8)
        optimizers = [muon, adamw]
    else:
        raise ValueError(f"unknown optimizer '{cfg.optimizer}' (expected 'adamw' or 'muon')")

    # Capture the construction-time peak LRs in the CLOSURE, NOT in the param_groups dict:
    # optimizer.load_state_dict() REPLACES param_groups on resume, so a g["base_lr"] key would be
    # dropped (especially for an older single-"optimizer" checkpoint that never had it) and
    # set_lr_mult would KeyError on the first resumed step. The closure list is immune to
    # load_state_dict and stays the correct peak across resume.
    base_lrs = [[g["lr"] for g in opt.param_groups] for opt in optimizers]

    def set_lr_mult(mult: float):
        for opt, group_base in zip(optimizers, base_lrs):
            for g, b in zip(opt.param_groups, group_base):
                g["lr"] = b * mult

    return optimizers, set_lr_mult
