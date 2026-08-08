"""ProteinGym substitution variant-effect evaluation harness (zero-shot, MLM).

Scoring is model-agnostic at the FUNCTION boundary: `evaluate_proteingym` / `score_assay`
take any `forward_fn(input_ids, attention_mask) -> logits (B, T, vocab)`. The two arms expose
DIFFERENT native signatures (ESMC: `forward(sequence_tokens=, sequence_id=) -> ESMCOutput`;
GemmaProteinMLM: `forward(input_ids, attention_mask) -> logits`), so each must be wrapped into
that `(input_ids, attention_mask) -> logits` adapter before being passed in:
  * In-process (train.py --eval): the factory's forward_fn is wrapped there for BOTH arms.
  * From a checkpoint (this CLI): `_build_forward_fn` builds the adapter; it supports BOTH
    `--arm gemma-*` (in env `ml`) and `--arm esmc` (in env `protein-esm`, where `esm` imports).
Scores variants with ESM-style masked-marginal (default) or wt-marginal scoring, then
Spearman-correlates predicted scores against the experimental `DMS_score` per assay. Headline
metric = mean Spearman across assays.

Methods §7. Scoring (masked-marginal):
    score(variant) = Σ_{p in mutated positions} [ logP(mut_aa_p | x_masked@p) − logP(wt_aa_p | x_masked@p) ]
where logP comes from log_softmax over the full vocab logits at the masked position.
wt-marginal uses one forward of the (unmasked) WT sequence instead.

CLI:
    python src/eval_proteingym.py [--assays N] [--mode masked|wt] [--checkpoint PATH]
                                  [--batch-size B] [--max-len L] [--device cuda]
                                  [--run-id ID] [--data-dir DIR]

Importable:
    from eval_proteingym import evaluate_proteingym, score_assay
    results = evaluate_proteingym(forward_fn, n_assays=5, mode="masked", device="cuda")
"""
from __future__ import annotations
import sys, os, csv, json, time, argparse
from dataclasses import dataclass
from typing import Callable, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # so `import data` works

import torch
from data import VOCAB, TOK2ID, encode, CLS, EOS, MASK, AA_MIN, AA_MAX  # noqa: E402

# Raise CSV field-size limit: some target_seq fields are very long (>3400 chars is fine,
# but be safe for huge multi-line records).
csv.field_size_limit(1 << 22)

DATA_DIR = os.environ.get(
    "PROTEIN_LM_PROTEINGYM_DIR",
    "/home/cyrus/data/protein/eval/ProteinGym",
)
ForwardFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


# ---------------------------------------------------------------------------
# Reference file + assay loading
# ---------------------------------------------------------------------------
@dataclass
class Assay:
    dms_id: str
    target_seq: str
    csv_path: str


def load_reference(data_dir: str = DATA_DIR) -> list[Assay]:
    """Parse the substitutions reference file -> list of Assay (DMS_id, target_seq, CSV path).

    Skips assays whose substitutions CSV is missing on disk.
    """
    ref = os.path.join(data_dir, "ProteinGym_reference_file_substitutions.csv")
    sub_dir = os.path.join(data_dir, "ProteinGym_substitutions")
    assays = []
    with open(ref, newline="") as fh:
        for row in csv.DictReader(fh):
            dms_id = row["DMS_id"]
            csv_path = os.path.join(sub_dir, dms_id + ".csv")
            if not os.path.exists(csv_path):
                continue
            assays.append(Assay(dms_id, row["target_seq"], csv_path))
    return assays


def parse_mutant(mutant: str) -> list[tuple[str, int, str]]:
    """'A30Q' or 'D672V:V710G' -> [(wt_aa, 0-based_pos, mut_aa), ...].

    ProteinGym positions are 1-indexed into target_seq. Returns 0-based positions.
    Raises ValueError on malformed tokens (caller filters those variants out).
    """
    subs = []
    for tok in mutant.split(":"):
        tok = tok.strip()
        if not tok:
            raise ValueError(f"empty sub in {mutant!r}")
        wt, mut = tok[0], tok[-1]
        pos = int(tok[1:-1]) - 1  # 1-indexed -> 0-indexed
        subs.append((wt, pos, mut))
    return subs


def load_variants(assay: Assay):
    """Read an assay CSV -> (mutants, scores) keeping only rows that parse cleanly and whose
    listed WT residue matches target_seq at the stated position (within max len handled later).

    Returns parallel lists: subs_list (list of [(wt,pos,mut)...]) and dms_scores (list[float]).
    """
    seq = assay.target_seq
    subs_list, dms_scores = [], []
    with open(assay.csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            mutant = row["mutant"]
            try:
                subs = parse_mutant(mutant)
                score = float(row["DMS_score"])
            except (ValueError, KeyError):
                continue
            ok = True
            for wt, pos, mut in subs:
                if pos < 0 or pos >= len(seq) or seq[pos] != wt:
                    ok = False  # WT mismatch / out of range -> drop (indexing safety)
                    break
                if mut not in TOK2ID or wt not in TOK2ID:
                    ok = False
                    break
            if not ok:
                continue
            subs_list.append(subs)
            dms_scores.append(score)
    return subs_list, dms_scores


# ---------------------------------------------------------------------------
# Spearman (no scipy dependency)
# ---------------------------------------------------------------------------
def _rankdata(x: list[float]) -> list[float]:
    """Average ranks, ties shared (like scipy.stats.rankdata 'average')."""
    order = sorted(range(len(x)), key=lambda i: x[i])
    ranks = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0  # ranks are 1-based; average over the tie block
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(a: list[float], b: list[float]) -> float:
    """Spearman rho between two equal-length lists. Returns nan if undefined (n<2 or zero var)."""
    n = len(a)
    if n < 2:
        return float("nan")
    ra, rb = _rankdata(a), _rankdata(b)
    ma = sum(ra) / n
    mb = sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra)
    vb = sum((y - mb) ** 2 for y in rb)
    if va == 0 or vb == 0:
        return float("nan")
    return cov / (va * vb) ** 0.5


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def _truncate_seq(seq: str, subs_list, max_len: int):
    """Truncate WT to (max_len - 2) residues (room for <cls>/<eos>). Drop any variant with a
    mutated position falling outside the kept window. Returns (kept_seq, kept_idx_mask).

    kept_idx_mask[i] = True if variant i is fully inside the window.
    """
    keep_residues = max_len - 2
    if len(seq) <= keep_residues:
        kept_seq = seq
    else:
        kept_seq = seq[:keep_residues]
    L = len(kept_seq)
    mask = [all(pos < L for _, pos, _ in subs) for subs in subs_list]
    return kept_seq, mask


@torch.no_grad()
def _logits_at_positions(forward_fn: ForwardFn, base_ids: list[int], positions: list[int],
                         device: str, batch_size: int, mode: str) -> dict[int, torch.Tensor]:
    """Return {position(0-based into residue seq): log_softmax logits vector (vocab,)} on CPU.

    masked mode: one forward per position with that residue's *token slot* masked (batched).
    wt mode: a single forward of the unmasked WT; the same logits row used for every position.

    `positions` are 0-based residue indices; token index in input_ids is position+1 (after <cls>).
    """
    out: dict[int, torch.Tensor] = {}

    if mode == "wt":
        ids = torch.tensor([base_ids], dtype=torch.long, device=device)
        attn = torch.ones_like(ids, dtype=torch.bool)
        logits = forward_fn(ids, attn)[0]  # (T, vocab)
        lsm = torch.log_softmax(logits.float(), dim=-1).cpu()
        for p in positions:
            out[p] = lsm[p + 1]  # +1 for <cls>
        return out

    # masked mode: batch distinct positions
    uniq = sorted(set(positions))
    for start in range(0, len(uniq), batch_size):
        chunk = uniq[start:start + batch_size]
        ids = torch.tensor([base_ids] * len(chunk), dtype=torch.long, device=device)
        for r, p in enumerate(chunk):
            ids[r, p + 1] = MASK  # mask that residue's token slot
        attn = torch.ones_like(ids, dtype=torch.bool)
        logits = forward_fn(ids, attn)  # (B, T, vocab)
        for r, p in enumerate(chunk):
            out[p] = torch.log_softmax(logits[r, p + 1].float(), dim=-1).cpu()
    return out


def score_assay(forward_fn: ForwardFn, assay: Assay, *, mode: str = "masked",
                device: str = "cuda", batch_size: int = 32, max_len: int = 1022):
    """Compute predicted variant-effect scores for one assay and Spearman vs DMS_score.

    Returns dict: {dms_id, n_variants, spearman, mode}. spearman is nan if <2 scorable variants.
    """
    subs_list, dms_scores = load_variants(assay)
    if not subs_list:
        return {"dms_id": assay.dms_id, "n_variants": 0, "spearman": float("nan"), "mode": mode}

    kept_seq, keep_mask = _truncate_seq(assay.target_seq, subs_list, max_len)
    subs_list = [s for s, k in zip(subs_list, keep_mask) if k]
    dms_scores = [d for d, k in zip(dms_scores, keep_mask) if k]
    if not subs_list:
        return {"dms_id": assay.dms_id, "n_variants": 0, "spearman": float("nan"), "mode": mode}

    base_ids = encode(kept_seq)  # <cls> + residues + <eos>

    # Gather all distinct mutated positions across variants, compute their masked logits once.
    all_positions = sorted({pos for subs in subs_list for _, pos, _ in subs})
    pos_logits = _logits_at_positions(forward_fn, base_ids, all_positions,
                                      device, batch_size, mode)

    pred = []
    for subs in subs_list:
        s = 0.0
        for wt, pos, mut in subs:
            lsm = pos_logits[pos]
            s += float(lsm[TOK2ID[mut]] - lsm[TOK2ID[wt]])
        pred.append(s)

    rho = spearman(pred, dms_scores)
    return {"dms_id": assay.dms_id, "n_variants": len(pred), "spearman": rho, "mode": mode}


def evaluate_proteingym(forward_fn: ForwardFn, *, n_assays: Optional[int] = None,
                        mode: str = "masked", device: str = "cuda", batch_size: int = 32,
                        max_len: int = 1022, data_dir: str = DATA_DIR,
                        run_id: Optional[str] = None, verbose: bool = True) -> dict:
    """Run the full ProteinGym substitution benchmark.

    Args:
        forward_fn: (input_ids, attention_mask) -> logits (B, T, vocab).
        n_assays: limit number of assays (for quick runs); None = all.
        mode: "masked" (ESM masked-marginal) or "wt" (wt-marginal, single forward, faster).
        run_id: if given, results saved to runs/<run_id>/proteingym.json.

    Returns: {mean_spearman, n_assays, mode, per_assay: [...]}.
    """
    assays = load_reference(data_dir)
    if n_assays is not None:
        assays = assays[:n_assays]

    per_assay = []
    rhos = []
    t0 = time.time()
    for i, assay in enumerate(assays):
        res = score_assay(forward_fn, assay, mode=mode, device=device,
                          batch_size=batch_size, max_len=max_len)
        per_assay.append(res)
        if res["spearman"] == res["spearman"]:  # not nan
            rhos.append(res["spearman"])
        if verbose:
            print(f"[{i+1}/{len(assays)}] {res['dms_id']:50s} "
                  f"n={res['n_variants']:6d} spearman={res['spearman']:+.4f}")

    mean_rho = sum(rhos) / len(rhos) if rhos else float("nan")
    summary = {
        "mean_spearman": mean_rho,
        "n_assays": len(per_assay),
        "n_scored": len(rhos),
        "mode": mode,
        "max_len": max_len,
        "elapsed_s": round(time.time() - t0, 1),
        "per_assay": per_assay,
    }

    if run_id is not None:
        out_dir = os.path.join("runs", run_id)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "proteingym.json")
        with open(out_path, "w") as fh:
            json.dump(summary, fh, indent=2)
        if verbose:
            print(f"Saved -> {out_path}")
    if verbose:
        print(f"\n== mean Spearman over {len(rhos)} assays: {mean_rho:+.4f} "
              f"(mode={mode}, {summary['elapsed_s']}s) ==")
    return summary


# ---------------------------------------------------------------------------
# Model loading (for CLI). Builds the requested arm and wraps it into the
# (input_ids, attention_mask) -> logits adapter the scorer expects.
# ---------------------------------------------------------------------------
def _build_gemma_forward_fn(checkpoint: Optional[str], device: str):
    """Gemma arms (env `ml`). With a checkpoint, load a full GemmaProteinMLM; otherwise
    build a small random-init model (harness validation)."""
    import models_gemma as mg

    if checkpoint:
        ckpt = torch.load(checkpoint, map_location=device)
        # support either a raw state_dict or {"config":..., "model":...}
        if isinstance(ckpt, dict) and "config" in ckpt and "model" in ckpt:
            cfg = mg.Gemma4TextConfig(**ckpt["config"]) if isinstance(ckpt["config"], dict) \
                else ckpt["config"]
            model = mg.GemmaProteinMLM(cfg)
            model.load_state_dict(ckpt["model"])
        else:
            # fall back to default e4b config; assume state_dict
            cfg = mg.gemma4_e4b_text_config()
            model = mg.GemmaProteinMLM(cfg)
            state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
            model.load_state_dict(state)
    else:
        cfg = mg.small_test_config()
        model = mg.GemmaProteinMLM.from_scratch(cfg)

    model = model.to(device).eval()

    @torch.no_grad()
    def forward_fn(input_ids, attention_mask):
        return model(input_ids, attention_mask)

    return forward_fn


def _build_gemma_letter_forward_fn(checkpoint: Optional[str], device: str,
                                   size: str = "matched-small"):
    """Arm 4 ('gemma-letter', env `ml`). The model keeps the FULL pretrained Gemma over the
    262144 NLP vocab and remaps its logits to the 64-wide protein layout internally, so its
    forward already matches the (input_ids, attention_mask) -> (B,T,64) scorer interface.

    NOTE: train.py does not currently persist a checkpoint, so the canonical arm-4 eval is the
    in-memory pass run at the end of training (forward_fn is reused directly). This standalone
    builder exists for parity: with no checkpoint it builds the small random harness model
    (`build_model('gemma-letter','matched-small')`); with a checkpoint it reconstructs the
    GemmaLetterMLM at `size` and overwrites with the trained weights."""
    import models_gemma as mg
    from models import build_model

    if checkpoint:
        # Rebuild the arm-4 architecture at the requested scale, then load trained weights.
        # matched-e2b reconstructs the full pretrained E2B (the trained state_dict overwrites it).
        model, _fwd, _meta = build_model("gemma-letter", size, device)
        ckpt = torch.load(checkpoint, map_location=device)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model.load_state_dict(state)
    else:
        model, _fwd, _meta = build_model("gemma-letter", "matched-small", device)

    model = model.to(device).eval()

    @torch.no_grad()
    def forward_fn(input_ids, attention_mask):
        return model(input_ids, attention_mask)

    return forward_fn


def _build_esmc_forward_fn(checkpoint: Optional[str], device: str, size: str = "matched-small"):
    """ESMC arm (env `protein-esm`; `esm` imported lazily so the Gemma CLI path stays usable
    in `ml`). Builds the ESMC model at `size`, optionally loads a checkpoint state_dict, and
    adapts ESMC's `(sequence_tokens, sequence_id) -> ESMCOutput.sequence_logits` to the
    `(input_ids, attention_mask) -> logits` interface the scorer uses (eval is unpacked, so
    sequence_id = the bool padding mask)."""
    from esm.models.esmc import ESMC
    from esm.tokenization import EsmSequenceTokenizer
    from models import ESMC_CONFIGS

    sz = ESMC_CONFIGS[size]
    net = ESMC(sz.d_model, sz.n_heads, sz.n_layers, EsmSequenceTokenizer(),
               use_flash_attn=sz.use_flash_attn)
    if checkpoint:
        ckpt = torch.load(checkpoint, map_location=device)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        net.load_state_dict(state)
    net = net.to(device).eval()

    @torch.no_grad()
    def forward_fn(input_ids, attention_mask):
        return net(sequence_tokens=input_ids, sequence_id=attention_mask).sequence_logits

    return forward_fn


def _forward_fn_from_factory_ckpt(ckpt: dict, device: str):
    """Rebuild ANY arm from a train.py rolling checkpoint and adapt it to the
    (input_ids, attention_mask) -> logits scorer interface.

    train.py checkpoints store `arm` + `size`, which are the AUTHORITATIVE architecture spec:
    build_model(arm, size) reconstructs the exact model (so we never depend on serializing a
    full HF config). We then load the trained `model` state_dict over it.

    Two costs are avoided (per the review of 8a1e8c1):
      * The caller loads `ckpt` on CPU, so its AdamW optimizer state never touches the GPU.
      * `gemma-pretrained` shares `gemma-scratch`'s architecture (they differ only in init), so
        we build the SCRATCH variant — the trained state_dict is about to overwrite everything,
        so downloading/loading the 28GB HF base would be pure waste (and needs cache/network).
        (`gemma-letter` keeps its own builder, which does load the base; noted as a known cost.)
    """
    from models import build_model
    arm = ckpt["arm"]
    size = ckpt.get("size", "matched-small")
    # gemma-pretrained AND gemma-letterinit share gemma-scratch's exact 64-vocab architecture
    # (they differ only in INIT, which the trained state_dict overwrites), so rebuild the
    # scratch variant — avoids downloading/seeding the 28GB E2B base just to overwrite it.
    build_arm = "gemma-scratch" if arm in ("gemma-pretrained", "gemma-letterinit") else arm
    model, _fwd, _meta = build_model(build_arm, size, device)
    model.load_state_dict(ckpt["model"])   # CPU tensors copied onto the model's device
    model = model.eval()

    @torch.no_grad()
    def forward_fn(input_ids, attention_mask):
        if arm == "esmc":
            return model(sequence_tokens=input_ids, sequence_id=attention_mask).sequence_logits
        return model(input_ids, attention_mask)

    return forward_fn


def _build_forward_fn(checkpoint: Optional[str], device: str,
                      arm: str = "gemma", size: str = "matched-small"):
    """Return an (input_ids, attention_mask) -> logits forward_fn for the requested arm.

    A train.py rolling checkpoint (a dict carrying `arm`+`size`+`model`) is reconstructed
    uniformly via the factory — build_model(arm, size) + load_state_dict — so it is reliably
    evaluable regardless of arm (the checkpoint does NOT serialize a model config). Legacy
    raw-state_dict / config-style checkpoints (and the no-checkpoint harness path) fall through
    to the per-arm builders below; for those the arm MUST be selected explicitly (their
    state_dict keys differ: ESMC `sequence_head` vs Gemma `mlm_head` vs gemma-letter `lm.*`).
    """
    if checkpoint:
        # CPU load: a rolling latest.pt carries AdamW optimizer state (~2x model size); keep it
        # off the GPU. The model is rebuilt on `device` and load_state_dict copies weights over.
        ckpt = torch.load(checkpoint, map_location="cpu")
        if isinstance(ckpt, dict) and "arm" in ckpt and "size" in ckpt and "model" in ckpt:
            return _forward_fn_from_factory_ckpt(ckpt, device)
    if arm == "esmc":
        return _build_esmc_forward_fn(checkpoint, device, size=size)
    if arm == "gemma-letter":
        return _build_gemma_letter_forward_fn(checkpoint, device, size=size)
    if arm in ("gemma", "gemma-scratch", "gemma-pretrained"):
        return _build_gemma_forward_fn(checkpoint, device)
    raise ValueError(
        f"unknown arm '{arm}' (expected 'gemma', 'gemma-letter', or 'esmc')")


def main():
    ap = argparse.ArgumentParser(description="ProteinGym substitution variant-effect eval")
    ap.add_argument("--assays", type=int, default=None, help="limit number of assays")
    ap.add_argument("--mode", choices=["masked", "wt"], default="masked")
    ap.add_argument("--arm", choices=["gemma", "gemma-letter", "esmc"], default="gemma",
                    help="model family of --checkpoint. 'gemma' (env ml), 'gemma-letter' (arm 4, "
                         "env ml) or 'esmc' (env protein-esm). State_dict keys differ, so explicit.")
    ap.add_argument("--size", choices=["matched-small", "matched-e2b", "esmc-150m"],
                    default="matched-small",
                    help="ESMC + gemma-letter arms: config tier used to instantiate the model "
                         "before loading the checkpoint.")
    ap.add_argument("--checkpoint", type=str, default=None,
                    help="model checkpoint; if omitted a small random model is built")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=1022)
    ap.add_argument("--device", type=str,
                    default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--run-id", type=str, default=None)
    ap.add_argument("--data-dir", type=str, default=DATA_DIR)
    args = ap.parse_args()

    forward_fn = _build_forward_fn(args.checkpoint, args.device, arm=args.arm, size=args.size)
    run_id = args.run_id
    if run_id is None and args.checkpoint:
        run_id = os.path.splitext(os.path.basename(args.checkpoint))[0]

    evaluate_proteingym(forward_fn, n_assays=args.assays, mode=args.mode, device=args.device,
                        batch_size=args.batch_size, max_len=args.max_len,
                        data_dir=args.data_dir, run_id=run_id)


if __name__ == "__main__":
    main()
