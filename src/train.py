"""Minimal, arm-agnostic MLM training loop (nanoGPT-style) for the protein-LM arms.

One loop trains any arm via the `--arm` flag and the `build_model` factory in `models.py`:
  - "esmc"             (env protein-esm)  -- ESM Cambrian encoder.
  - "gemma-scratch"    (env ml)           -- Gemma4-E2B arch, random init, bidirectional MLM.
  - "gemma-pretrained" (env ml)           -- Gemma4-E2B pretrained backbone, converted (LLM2Vec).

The factory returns (model, forward_fn, meta); forward_fn(batch) -> logits (B, T, vocab).

Run logs (the dashboard depends on this exact format) are written to `runs/<run_id>/`:
  - meta.json     : {"run_id","arm","model","n_params","config":{...},"data","status","start_unix"}
  - metrics.jsonl : one JSON line per logged step {"step","loss","lr","tokens","wall_s"}

Run from repo root:
    # Gemma arms (ml env):
    /home/cyrus/miniconda3/envs/ml/bin/python src/train.py --arm gemma-scratch --size matched-small
    # ESMC arm (protein-esm env):
    /home/cyrus/miniconda3/envs/protein-esm/bin/python src/train.py --arm esmc --size matched-small
"""
from __future__ import annotations
import argparse, contextlib, hashlib, json, math, os, sys, time

import torch
import torch.nn as nn
import torch.nn.functional as F

# Make src/ importable whether run from repo root or src/.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import MLMConfig, make_loader, VOCAB  # noqa: E402
from distill import DistillCacheReader, torch_distill_loss  # noqa: E402
from models import build_model  # noqa: E402

# data_packed is imported lazily in main() only when --loader packed is used, so the
# streaming path has no extra import cost.

V = len(VOCAB)  # 33 real tokens; model logits are width-64 (padded), cross-entropy ignores >=33.

# runs/ lives at repo root (one level up from src/); gitignored.
RUNS_DIR = os.environ.get(
    "PROTEIN_LM_RUNS_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs"),
)


# --------------------------------------------------------------------------------------
# Run logging (shared format consumed by the dashboard)
# --------------------------------------------------------------------------------------
class RunLogger:
    """Writes runs/<run_id>/meta.json (+ live status) and metrics.jsonl (one line per log step)."""

    def __init__(self, run_id: str, meta: dict):
        self.run_id = run_id
        self.dir = os.path.join(RUNS_DIR, run_id)
        os.makedirs(self.dir, exist_ok=True)
        self.meta_path = os.path.join(self.dir, "meta.json")
        self.metrics_path = os.path.join(self.dir, "metrics.jsonl")
        self.meta = self._merge_queued_meta(meta)
        self._write_meta()
        # Truncate any stale metrics file for this (fresh) run id.
        open(self.metrics_path, "w").close()

    def _merge_queued_meta(self, meta: dict) -> dict:
        try:
            with open(self.meta_path) as f:
                existing = json.load(f)
        except (OSError, json.JSONDecodeError):
            return meta
        if existing.get("run_id") != self.run_id or existing.get("status") != "queued":
            return meta
        merged = dict(existing)
        merged.update(meta)
        cfg = dict((existing.get("config") or {}))
        cfg.update(meta.get("config") or {})
        merged["config"] = cfg
        return merged

    def _write_meta(self):
        with open(self.meta_path, "w") as f:
            json.dump(self.meta, f, indent=2)

    def set_status(self, status: str):
        self.meta["status"] = status
        self._write_meta()

    def update_config(self, **fields):
        self.meta.setdefault("config", {}).update(fields)
        self._write_meta()

    def log(self, step: int, loss: float, lr: float, tokens: int, wall_s: float,
            extra: dict | None = None):
        rec = {"step": step, "loss": loss, "lr": lr, "tokens": tokens, "wall_s": wall_s}
        if extra:
            rec.update(extra)
        with open(self.metrics_path, "a") as f:
            f.write(json.dumps(rec) + "\n")


def _batch_stream_signature(batch: dict) -> dict:
    """Stable hash and basic counts for the first emitted data batch.

    The batch stream is defined by more than the nominal seed: loader kind, worker count,
    resume offset, and masking strategy all matter. This signature makes accidental stream
    mismatches visible in run metadata without changing what the model consumes.
    """
    h = hashlib.sha256()
    tensor_keys = []
    for key in sorted(batch):
        val = batch[key]
        if not isinstance(val, torch.Tensor):
            continue
        tensor_keys.append(key)
        t = val.detach().cpu().contiguous()
        h.update(key.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.numpy().tobytes())

    count_mask = batch.get("attention_mask")
    if count_mask is None:
        count_mask = batch.get("key_padding_mask")
    real_tokens = int(count_mask.sum().item()) if isinstance(count_mask, torch.Tensor) else None
    labels = batch.get("labels")
    masked_tokens = int((labels != -100).sum().item()) if isinstance(labels, torch.Tensor) else None
    return {
        "first_batch_sha256": h.hexdigest()[:16],
        "first_batch_keys": tensor_keys,
        "first_batch_real_tokens": real_tokens,
        "first_batch_masked_tokens": masked_tokens,
    }


def _base_deltas(value: str) -> list[str]:
    if not value:
        return []
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"--base_deltas_json must be JSON: {exc}") from exc
    if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
        raise SystemExit("--base_deltas_json must encode a list of strings")
    return parsed


def _enforce_expected_first_batch(logger: RunLogger, expected_sha: str, signature: dict):
    if not expected_sha:
        return
    observed = signature.get("first_batch_sha256")
    candidates = {
        v for v in (
            observed,
            signature.get("first_batch_batch_sha256"),
            signature.get("batch_sha256"),
        )
        if v
    }
    if expected_sha in candidates or any(len(expected_sha) >= 16 and c.startswith(expected_sha)
                                         for c in candidates):
        logger.update_config(first_batch_matches_expected=True)
        return
    logger.update_config(first_batch_matches_expected=False)
    logger.set_status("failed")
    raise SystemExit(
        "first batch hash mismatch: "
        f"expected {expected_sha}, observed {observed}. "
        "This run is not apples-to-apples with the requested baseline."
    )


def _precision_policy(cfg, autocast_dtype, fp8_meta: dict | None) -> dict:
    """Dashboard-visible precision scope.

    Precision is a run-level policy in this trainer, not a step schedule. FP8-TE is narrower
    than "everything is FP8": eligible Linear modules are replaced by Transformer Engine and run
    inside TE FP8 autocast, while the surrounding forward still uses the configured torch autocast
    dtype.
    """
    autocast_name = str(autocast_dtype).replace("torch.", "")
    policy = {
        "optimizer_step_schedule": [
            {
                "start_step": 0,
                "precision": cfg.precision,
                "autocast_dtype": autocast_name,
            }
        ],
        "changes_by_step": False,
        "forward_autocast_dtype": autocast_name,
        "fp8_enabled": fp8_meta is not None,
    }
    if fp8_meta is not None:
        policy["fp8_scope"] = "eligible nn.Linear modules converted to Transformer Engine Linear"
        policy["fp8_modules"] = fp8_meta
    return policy


def apply_init_scheme(model: nn.Module, scheme: str, init_std: float, n_layers: int) -> dict:
    """Apply optional modern transformer init after model construction.

    The library_default path leaves the model exactly as its constructor initialized it. The
    other schemes intentionally overwrite parameters so cross-implementation controls can start
    from the same statistically-defined initialization.
    """
    if scheme == "library_default":
        return {"scheme": scheme, "applied": False}
    if init_std <= 0:
        raise SystemExit("--init_std must be > 0")

    residual_suffixes = ("attn.out_proj", "ffn.3")
    counts = {"linear": 0, "embedding": 0, "norm": 0, "residual_scaled_linear": 0}
    with torch.no_grad():
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                std = init_std
                if scheme == "gpt2_residual_scaled" and name.endswith(residual_suffixes):
                    std = init_std / math.sqrt(2.0 * n_layers)
                    counts["residual_scaled_linear"] += 1
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
                counts["linear"] += 1
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=init_std)
                if module.padding_idx is not None:
                    module.weight[module.padding_idx].zero_()
                counts["embedding"] += 1
            elif isinstance(module, nn.LayerNorm):
                if module.weight is not None:
                    nn.init.ones_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
                counts["norm"] += 1

    if scheme not in {"llama_normal", "gpt2_residual_scaled"}:
        raise SystemExit(f"unsupported --init_scheme {scheme}")
    return {
        "scheme": scheme,
        "applied": True,
        "init_std": init_std,
        "residual_scale": (
            1.0 / math.sqrt(2.0 * n_layers)
            if scheme == "gpt2_residual_scaled" else None
        ),
        **counts,
    }


def save_checkpoint(path: str, model, optimizers, step: int, tokens_seen: int, extra: dict) -> bool:
    """Atomically write a ROLLING checkpoint to ``path``.

    Atomic = write to ``<path>.tmp`` then ``os.replace`` (same filesystem -> atomic rename),
    so a crash mid-write can never corrupt the last good checkpoint. Stores the model and ALL
    optimizer states (``optimizers`` is a LIST — Muon+AdamW, or a single AdamW), the NEXT step to
    run, tokens seen, RNG state, and ``extra`` (arm/size/optimizer_kind/run_id) so the run can be
    evaluated, kept, or resumed. ``step`` is the next step index (so resume starts exactly there).
    Returns True on success; on failure it logs a warning, cleans up tmp, and returns False — a
    failed save must never kill a run.
    """
    tmp = path + ".tmp"
    try:
        # Capture CUDA RNG only if the model is ACTUALLY on GPU — gating on
        # torch.cuda.is_available() alone would initialize CUDA during CPU-only tests on a
        # GPU box (and capture an unrelated device's RNG).
        on_cuda = any(p.is_cuda for p in model.parameters())
        torch.save({
            "model": model.state_dict(),
            "optimizers": [o.state_dict() for o in optimizers],  # LIST: Muon+AdamW or [AdamW]
            "step": int(step),
            "tokens_seen": int(tokens_seen),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if on_cuda else None,
            **extra,
        }, tmp)
        os.replace(tmp, path)
        return True
    except Exception as e:
        print(f"[ckpt] WARNING: save to {path} failed: {type(e).__name__}: {e}")
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        return False


# --------------------------------------------------------------------------------------
# LR schedule: short linear warmup, then cosine or WSD decay.
# --------------------------------------------------------------------------------------
def lr_at(
    step: int,
    peak_lr: float,
    warmup: int,
    total: int,
    min_frac: float = 0.1,
    schedule: str = "cosine",
    decay_frac: float = 0.1,
) -> float:
    from schedule import lr_at as _lr_at  # noqa: E402
    return _lr_at(
        step,
        peak_lr,
        warmup,
        total,
        min_frac=min_frac,
        schedule=schedule,
        decay_frac=decay_frac,
    )


def main():
    global RUNS_DIR
    p = argparse.ArgumentParser()
    p.add_argument("--arm", default="gemma-scratch",
                   choices=["esmc", "gemma-scratch", "gemma-pretrained",
                            "gemma-letter", "gemma-letterinit"])
    p.add_argument("--size", default="matched-small",
                   choices=["matched-small", "matched-e2b", "esmc-150m"])
    p.add_argument("--data", default="/home/cyrus/data/protein/uniref/uniref50.fasta.gz",
                   help="streaming loader: a UniRef .fasta.gz; packed loader: the <prefix> "
                        "of the .bin/.idx written by prepare_uniref.py.")
    p.add_argument("--loader", default="streaming", choices=["streaming", "packed", "clustered"],
                   help="'streaming' = data.py (right-padded, file order); 'packed' = "
                        "data_packed.py (i.i.d. shuffled, packed fixed-len blocks; the 2B base); "
                        "'clustered' = data_clustered.py balanced-diversity (sample C clusters x M "
                        "UniRef90 members; needs --data <prefix> + <prefix>.cluster_*.npy). "
                        "All emit integer seq_id -> ESMC.sequence_id / Gemma's 4D block mask.")
    p.add_argument("--members_per_cluster", type=int, default=8,
                   help="clustered loader: M members drawn per sampled UniRef50 cluster (homolog set).")
    p.add_argument("--min_members", type=int, default=None,
                   help="clustered loader: a cluster is eligible if it has >= max(M, this) members "
                        "(default = M, so members are drawn without replacement).")
    p.add_argument("--attn_impl", default="eager",
                   choices=["eager", "sdpa", "flash_attention_2"],
                   help="Gemma attention backend. 'eager' for smoke/correctness; "
                        "'sdpa'/'flash_attention_2' for 2B-run throughput (the 4D "
                        "bidirectional/packed mask is honored on all paths).")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--batch_warmup_size", type=int, default=0,
                   help="optional micro-batch size for the first --batch_warmup_steps optimizer "
                        "steps, then switch to --batch_size. This is a batch-size schedule, not "
                        "gradient accumulation.")
    p.add_argument("--batch_warmup_steps", type=int, default=0,
                   help="optimizer steps to run at --batch_warmup_size before switching to "
                        "--batch_size; 0 disables the batch-size schedule.")
    p.add_argument("--grad_checkpoint", action="store_true",
                   help="enable gradient (activation) checkpointing on the transformer body — "
                        "recompute activations in backward to fit a larger micro-batch in one "
                        "forward, at ~25-30%% throughput cost. Lets micro-batch reach ~128 at e2b.")
    p.add_argument("--compile", action="store_true",
                   help="torch.compile the batch-dict forward_fn for faster steady-state kernels. "
                        "The model object itself is left unwrapped so checkpoints keep normal keys.")
    p.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp8-te"],
                   help="training compute precision. fp8-te replaces eligible Linear modules with "
                        "NVIDIA Transformer Engine Linear and runs them under TE FP8 autocast.")
    p.add_argument("--fp8_min_features", type=int, default=128,
                   help="fp8-te: only replace Linear modules whose smaller feature dimension is "
                        "at least this size.")
    p.add_argument("--fp8_skip_roots", default="sequence_head,mlm_head",
                   help="fp8-te: comma-separated module roots to leave in normal precision.")
    p.add_argument("--fp8_amax_history_len", type=int, default=16,
                   help="fp8-te: Transformer Engine delayed-scaling amax history length.")
    p.add_argument("--max_len", type=int, default=512)
    p.add_argument("--mask_rate", type=float, default=0.15)
    p.add_argument("--mask_strategy", default="mask", choices=["mask", "bert"],
                   help="'mask' (DEFAULT, = ESMC): every selected position -> [MASK] (pure-mask). "
                        "'bert' (= ESM-1b/2): 80%% [MASK] / 10%% random AA / 10%% kept.")
    p.add_argument("--distill_manifest", default="",
                   help="manifest.jsonl for a cached ESMC-6B teacher-logit distillation run. "
                        "When set, batches come from the cache and CE/KL are computed only at "
                        "cached masked positions.")
    p.add_argument("--distill_combine_batches", type=int, default=1,
                   help="concatenate this many cached teacher batches into one larger student "
                        "batch without regenerating teacher logits")
    p.add_argument("--distill_split_batch_size", type=int, default=0,
                   help="split each cached teacher batch into fixed-size student microbatches "
                        "before optional --distill_combine_batches. Use this when teacher "
                        "cache generation uses a larger inference batch than student training.")
    p.add_argument("--distill_temperature", type=float, default=2.0)
    p.add_argument("--distill_weight", type=float, default=1.0)
    p.add_argument("--hard_ce_weight", type=float, default=0.5)
    p.add_argument("--init_scheme",
                   choices=["library_default", "llama_normal", "gpt2_residual_scaled"],
                   default="library_default",
                   help="parameter initialization. library_default leaves the model constructor "
                        "unchanged; llama_normal applies modern transformer normal(0, "
                        "--init_std) to linears and embeddings; gpt2_residual_scaled also "
                        "scales attention-output and FFN-output projections by "
                        "1/sqrt(2*n_layers).")
    p.add_argument("--init_std", type=float, default=0.02,
                   help="base std for llama_normal and gpt2_residual_scaled init schemes.")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--time_limit_s", type=float, default=0.0,
                   help="optional wall-clock training limit in seconds. The loop stops cleanly "
                        "after the first completed optimizer step past this limit; 0 disables.")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--lr_total_steps", type=int, default=0,
                   help="optimizer-step horizon for cosine LR decay. Defaults to --steps; set this "
                        "for time-limited runs where --steps is only a high safety ceiling.")
    p.add_argument("--lr_warmup_tokens", type=int, default=0,
                   help="real-token warmup horizon for cosine LR schedule. When set with "
                        "--lr_total_tokens, LR is scheduled by cumulative real tokens instead "
                        "of optimizer steps.")
    p.add_argument("--lr_total_tokens", type=int, default=0,
                   help="real-token horizon for cosine LR schedule. Requires "
                        "--lr_warmup_tokens; enables token-based LR scheduling.")
    p.add_argument("--lr_schedule", choices=["cosine", "wsd"], default="cosine",
                   help="LR decay shape after warmup. 'wsd' holds peak LR until the final "
                        "--lr_decay_frac of the schedule, then cools down.")
    p.add_argument("--lr_decay_frac", type=float, default=0.1,
                   help="fraction of the post-warmup horizon used for WSD cooldown.")
    p.add_argument("--lr", type=float, default=4e-4,
                   help="peak LR for the single-AdamW path (--optimizer adamw). Ignored for muon.")
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--no_weight_decay_embeddings", action="store_true",
                   help="exclude input embedding tensors from AdamW weight decay.")
    p.add_argument("--grad_clip", type=float, default=1.0)
    # --- optimizer / gradient accumulation (next-round base = muon + grad-accum) ---
    p.add_argument("--optimizer", default="muon", choices=["adamw", "muon"],
                   help="NEXT-ROUND BASE 'muon' = Muon (2D body matrices) + AdamW (embeddings/PLE/"
                        "heads + norms/scalars). 'adamw' = single AdamW over all params (old base / "
                        "ablation; uses --lr). NOTE: muon LR is UNTUNED for proteins — sweep --muon_lr.")
    p.add_argument("--muon_lr", type=float, default=0.02,
                   help="LR for the Muon 2D-matrix (body) group. SWEEP target (~0.01-0.04).")
    p.add_argument("--adamw_lr", type=float, default=3e-4,
                   help="LR for the AdamW group (embeddings/PLE/heads/norms/scalars) under muon.")
    p.add_argument("--muon_momentum", type=float, default=0.95)
    p.add_argument("--muon_ns_steps", type=int, default=5)
    p.add_argument("--grad_accum", type=int, default=1,
                   help="micro-batches accumulated per OPTIMIZER step; effective batch = "
                        "batch_size*grad_accum. --steps/--warmup count OPTIMIZER steps.")
    p.add_argument("--num_workers", type=int, default=6)
    p.add_argument("--log_every", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run_id", default="",
                   help="optional explicit run id; default is a descriptive timestamped id.")
    p.add_argument("--runs_dir", default=RUNS_DIR,
                   help="directory for run metadata; use runs_smoke/ for smoke/test runs.")
    p.add_argument("--base_run_id", default="",
                   help="optional baseline run id used for apples-to-apples comparison metadata")
    p.add_argument("--base_config", default="",
                   help="optional human-readable baseline profile name for dashboard metadata")
    p.add_argument("--base_deltas_json", default="",
                   help="JSON list of intentional config differences from --base_run_id")
    p.add_argument("--expected_first_batch_sha256", default="",
                   help="if set, fail before training when the first batch hash differs")
    p.add_argument("--isolation_axis", default="",
                   help="optional dashboard grouping key for controlled ablation runs")
    p.add_argument("--queued_by", default="",
                   help="optional tool name that queued this run")
    p.add_argument("--eval", action="store_true",
                   help="after training, run ProteinGym (wt-marginal, 20 assays) on the final "
                        "in-memory model and write runs/<run_id>/proteingym.json. Optional + "
                        "non-fatal: failures are logged, not raised.")
    p.add_argument("--ckpt_every", type=int, default=2000,
                   help="save a ROLLING runs/<run_id>/latest.pt every N steps (+ once at the "
                        "end); 0 disables. Holds model+optimizer+step+rng+arm/size/config, so "
                        "the run can be evaluated at its latest state, kept, or resumed.")
    p.add_argument("--resume", default="",
                   help="path to a latest.pt to resume from: restores model+optimizer+step+rng "
                        "and continues the LR schedule. The loader samples i.i.d. with "
                        "replacement, so it is re-seeded (seed+start_step) to draw fresh, "
                        "statistically-equivalent batches rather than replay the same prefix.")
    p.add_argument("--profile_steps", type=int, default=0,
                   help="write per-step phase timings for the first N optimizer steps")
    p.add_argument("--profile_json", default="",
                   help="optional JSON output path for --profile_steps timings")
    cfg = p.parse_args()
    RUNS_DIR = os.path.abspath(cfg.runs_dir)
    if cfg.batch_size < 1:
        raise SystemExit("--batch_size must be >= 1")
    if cfg.batch_warmup_steps < 0:
        raise SystemExit("--batch_warmup_steps must be >= 0")
    if cfg.batch_warmup_size < 0:
        raise SystemExit("--batch_warmup_size must be >= 0")
    if cfg.batch_warmup_steps and cfg.batch_warmup_size < 1:
        raise SystemExit("--batch_warmup_size must be >= 1 when --batch_warmup_steps is set")
    if cfg.batch_warmup_size and not cfg.batch_warmup_steps:
        raise SystemExit("--batch_warmup_size requires --batch_warmup_steps")
    if cfg.distill_temperature <= 0:
        raise SystemExit("--distill_temperature must be > 0")
    if cfg.distill_weight < 0 or cfg.hard_ce_weight < 0:
        raise SystemExit("--distill_weight and --hard_ce_weight must be >= 0")
    if cfg.distill_combine_batches < 1:
        raise SystemExit("--distill_combine_batches must be >= 1")
    if cfg.distill_split_batch_size < 0:
        raise SystemExit("--distill_split_batch_size must be >= 0")
    token_lr_schedule = bool(cfg.lr_warmup_tokens or cfg.lr_total_tokens)
    if token_lr_schedule:
        if cfg.lr_warmup_tokens <= 0:
            raise SystemExit("--lr_warmup_tokens must be > 0 when using token-based LR")
        if cfg.lr_total_tokens <= cfg.lr_warmup_tokens:
            raise SystemExit("--lr_total_tokens must be > --lr_warmup_tokens")
    if not (0.0 < cfg.lr_decay_frac <= 1.0):
        raise SystemExit("--lr_decay_frac must be in (0, 1]")
    if cfg.distill_manifest and cfg.batch_warmup_steps:
        raise SystemExit("--distill_manifest uses fixed cached batch shapes; disable batch warmup")
    distill_reader = DistillCacheReader(cfg.distill_manifest) if cfg.distill_manifest else None

    torch.manual_seed(cfg.seed)
    assert torch.cuda.is_available(), "CUDA required for this smoke test"
    device = "cuda"

    # --- build model via the factory ---
    model, forward_fn, model_meta = build_model(cfg.arm, cfg.size, device,
                                                attn_impl=cfg.attn_impl)
    n_layers = int(model_meta.get("n_layers", 1))
    init_meta = apply_init_scheme(model, cfg.init_scheme, cfg.init_std, n_layers)
    if init_meta.get("applied"):
        print(f"[setup] init_scheme={cfg.init_scheme} init_std={cfg.init_std} "
              f"linear={init_meta['linear']} embedding={init_meta['embedding']} "
              f"residual_scaled_linear={init_meta['residual_scaled_linear']}")
    autocast_dtype = torch.bfloat16 if cfg.precision in ("bf16", "fp8-te") else torch.float16
    fp8_context_factory = contextlib.nullcontext
    fp8_meta = None
    if cfg.precision == "fp8-te":
        from fp8_te import convert_linears_to_te, make_fp8_context_factory, skip_roots_from_csv  # noqa: E402
        fp8_stats = convert_linears_to_te(
            model,
            skip_roots=skip_roots_from_csv(cfg.fp8_skip_roots),
            min_features=cfg.fp8_min_features,
        )
        if fp8_stats.modules == 0:
            raise SystemExit("precision fp8-te replaced 0 Linear modules; check --fp8_skip_roots")
        fp8_context_factory = make_fp8_context_factory(
            margin=0,
            amax_history_len=cfg.fp8_amax_history_len,
            amax_compute_algo="max",
        )
        fp8_meta = fp8_stats.to_dict()
        fp8_meta.update({
            "min_features": cfg.fp8_min_features,
            "skip_roots": skip_roots_from_csv(cfg.fp8_skip_roots),
            "amax_history_len": cfg.fp8_amax_history_len,
            "recipe": "DelayedScaling(HYBRID)",
        })
        print(f"[setup] Transformer Engine FP8 ENABLED: "
              f"{fp8_stats.modules} Linear modules ({fp8_stats.params/1e6:.1f}M params)")
    if cfg.grad_checkpoint:
        # Find the HF transformer submodule that supports checkpointing (GemmaProteinMLM.body,
        # or any submodule exposing gradient_checkpointing_enable + config). use_reentrant=False
        # is the modern path; disable KV cache (no-op in training, silences the warning).
        inner = getattr(model, "body", None)
        if inner is None or not hasattr(inner, "gradient_checkpointing_enable"):
            inner = next((m for m in model.modules()
                          if hasattr(m, "gradient_checkpointing_enable") and hasattr(m, "config")), None)
        if inner is None:
            raise RuntimeError("--grad_checkpoint set but no checkpointable submodule found")
        try:
            inner.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            inner.gradient_checkpointing_enable()
        if hasattr(inner, "config"):
            inner.config.use_cache = False
        print(f"[setup] gradient checkpointing ENABLED on {type(inner).__name__}")
    if cfg.compile:
        # Compile the callable used in the training loop, not `model` itself. Wrapping the model
        # would turn it into an OptimizedModule and can change checkpoint state_dict key names;
        # the callable route preserves optimizer/checkpoint/resume semantics.
        forward_fn = torch.compile(forward_fn)
        print("[setup] torch.compile ENABLED on forward_fn")
    n_params = model_meta["n_params"]
    print(f"[setup] arm={cfg.arm} size={cfg.size} model={model_meta.get('model')} "
          f"params={n_params/1e6:.1f}M")

    # --- run logging setup ---
    # Descriptive run_id: arm-optimizer-bs{effective_batch}[-mask-tag]-{ts}. The leading part is
    # human-readable in the dashboard (e.g. letterinit-adamw-bs252); the timestamp keeps it unique
    # across re-runs/sweeps. Mask tag only when non-default (default = 15% pure-mask).
    _arm_short = {"gemma-letterinit": "letterinit", "gemma-scratch": "scratch",
                  "gemma-pretrained": "pretrained", "gemma-letter": "letterfull",
                  "esmc": "esmc"}.get(cfg.arm, cfg.arm)
    _eff = cfg.batch_size * cfg.grad_accum
    _bwtag = (f"-bw{cfg.batch_warmup_size}x{cfg.batch_warmup_steps}"
              if cfg.batch_warmup_steps else "")
    _mtag = "" if (cfg.mask_rate == 0.15 and cfg.mask_strategy == "mask") \
        else f"-m{int(round(cfg.mask_rate * 100))}{'bert' if cfg.mask_strategy == 'bert' else ''}"
    _comptag = "-compile" if cfg.compile else ""
    # Structure tag: clustered batches (C clusters x M members) get -clust{C}x{M}; C is emergent
    # (effective-batch sequences / M). i.i.d. packed/streaming carry no tag (the default).
    if cfg.loader == "clustered":
        _ctag = f"-clust{max(_eff // max(cfg.members_per_cluster, 1), 1)}x{cfg.members_per_cluster}"
    else:
        _ctag = ""
    _ptag = "" if cfg.precision == "bf16" else f"-{cfg.precision.replace('-', '')}"
    run_id = cfg.run_id or (
        f"{_arm_short}-{cfg.optimizer}-bs{_eff}{_bwtag}{_ctag}{_mtag}{_comptag}"
        f"{_ptag}-{int(time.time())}"
    )
    # config fields = the model's config (minus arm/size/n_params/model) + run hyperparams.
    config_fields = {k: v for k, v in model_meta.items()
                     if k not in ("arm", "size", "n_params", "n_params_body", "model")}
    config_fields.update({
        "size": cfg.size, "batch_size": cfg.batch_size,
        "batch_warmup_size": cfg.batch_warmup_size,
        "batch_warmup_steps": cfg.batch_warmup_steps,
        "max_len": cfg.max_len,
        "mask_rate": cfg.mask_rate, "mask_strategy": cfg.mask_strategy,
        "steps": cfg.steps, "time_limit_s": cfg.time_limit_s, "warmup": cfg.warmup,
        "lr_total_steps": cfg.lr_total_steps or cfg.steps,
        "lr_schedule_unit": "tokens" if token_lr_schedule else "steps",
        "lr_schedule": cfg.lr_schedule,
        "lr_decay_frac": cfg.lr_decay_frac,
        "lr_warmup_tokens": cfg.lr_warmup_tokens if token_lr_schedule else None,
        "lr_total_tokens": cfg.lr_total_tokens if token_lr_schedule else None,
        "lr": cfg.lr, "weight_decay": cfg.weight_decay,
        "no_weight_decay_embeddings": cfg.no_weight_decay_embeddings,
        "grad_clip": cfg.grad_clip,
        "init_scheme": cfg.init_scheme,
        "init_std": cfg.init_std,
        "init_summary": init_meta,
        "seed": cfg.seed,
        # Data-stream provenance. loader_seed is updated after resume is resolved below.
        "loader": cfg.loader, "num_workers": cfg.num_workers,
        "members_per_cluster": cfg.members_per_cluster, "min_members": cfg.min_members,
        # optimizer / grad-accum provenance (steps/warmup count OPTIMIZER steps)
        "optimizer": cfg.optimizer, "grad_accum": cfg.grad_accum,
        "grad_checkpoint": cfg.grad_checkpoint,
        "compile": cfg.compile,
        "precision": cfg.precision,
        "autocast_dtype": str(autocast_dtype).replace("torch.", ""),
        "fp8": fp8_meta,
        "precision_policy": _precision_policy(cfg, autocast_dtype, fp8_meta),
        "effective_batch": cfg.batch_size * cfg.grad_accum,
        "muon_lr": cfg.muon_lr, "adamw_lr": cfg.adamw_lr,
        "muon_momentum": cfg.muon_momentum, "muon_ns_steps": cfg.muon_ns_steps,
    })
    if distill_reader is not None:
        first_cache_row = distill_reader.rows[0]
        config_fields.update({
            "objective": "distill_esmc6b",
            "teacher_model": first_cache_row.get("teacher_model", "esmc_6b"),
            "teacher_precision": first_cache_row.get("teacher_precision", "bf16"),
            "distill_temperature": cfg.distill_temperature,
            "distill_weight": cfg.distill_weight,
            "hard_ce_weight": cfg.hard_ce_weight,
            "distill_combine_batches": cfg.distill_combine_batches,
            "distill_split_batch_size": cfg.distill_split_batch_size,
            "distill_manifest": os.path.abspath(cfg.distill_manifest),
            "cache_tokens": distill_reader.total_real_tokens,
            "cache_batches": len(distill_reader),
            "cache_max_masked_tokens": distill_reader.max_masked_tokens,
        })
    if cfg.base_run_id:
        config_fields.update({
            "base_run_id": cfg.base_run_id,
            "base_config": cfg.base_config,
            "base_deltas": _base_deltas(cfg.base_deltas_json),
            "expected_first_batch_sha256": cfg.expected_first_batch_sha256 or None,
        })
    if cfg.isolation_axis:
        config_fields["isolation_axis"] = cfg.isolation_axis
    if cfg.queued_by:
        config_fields["queued_by"] = cfg.queued_by
    meta = {
        "run_id": run_id,
        "arm": cfg.arm,
        "model": model_meta.get("model"),
        "n_params": n_params,
        "n_params_body": model_meta.get("n_params_body"),  # non-embedding N for the FLOPs axis
        "config": config_fields,
        "data": os.path.abspath(cfg.distill_manifest) if cfg.distill_manifest else cfg.data,
        "status": "running",
        "start_unix": int(time.time()),
    }
    logger = RunLogger(run_id, meta)
    print(f"[setup] run_id={run_id} log_dir={logger.dir}")

    # Optimizer(s): 'muon' = Muon (2D body matrices) + AdamW (embeddings/PLE/heads/norms/scalars);
    # 'adamw' = single AdamW over all params (old base / ablation). build_optimizers also returns
    # set_lr_mult(mult), which scales every group of every optimizer by the shared WSD multiplier.
    from optim import build_optimizers  # noqa: E402
    assert cfg.grad_accum >= 1, "--grad_accum must be >= 1"
    optimizers, set_lr_mult = build_optimizers(model, cfg)
    _lrdesc = (f"muon_lr={cfg.muon_lr} adamw_lr={cfg.adamw_lr}" if cfg.optimizer == "muon"
               else f"lr={cfg.lr}")
    print(f"[setup] optimizer={cfg.optimizer} grad_accum={cfg.grad_accum} "
          f"effective_batch={cfg.batch_size * cfg.grad_accum} {_lrdesc}")

    ckpt_path = os.path.join(logger.dir, "latest.pt")

    # --- resume (optional) -------------------------------------------------------------
    # Restore model+optimizer+step+RNG and continue the LR schedule from start_step. Because
    # the loader samples i.i.d. WITH REPLACEMENT (no epoch/position), we don't replay batches;
    # we re-seed it (below) so it draws fresh, statistically-equivalent samples.
    start_step, tokens_seen = 0, 0
    if cfg.resume:
        # The reseed-on-resume trick is valid for the packed AND clustered loaders, which both
        # sample i.i.d. WITH REPLACEMENT (no position — packed over sequences, clustered over
        # clusters then members). The streaming loader is FILE-ORDERED, so a reseed would just
        # remask the SAME initial batches while labelling them as later steps — replaying the
        # prefix. Reject only streaming rather than silently corrupt the schedule.
        if cfg.loader not in ("packed", "clustered"):
            raise SystemExit(
                "--resume requires --loader packed or clustered (i.i.d. with-replacement). The "
                "streaming loader is file-ordered; resuming it would replay the corpus prefix.")
        ckpt = torch.load(cfg.resume, map_location=device)
        # A Muon run cannot continue an AdamW checkpoint (or vice-versa): the optimizer state
        # shapes/semantics differ. Refuse on mismatch rather than silently mis-load.
        ck_kind = ckpt.get("optimizer_kind")
        if ck_kind is not None and ck_kind != cfg.optimizer:
            raise SystemExit(
                f"--resume optimizer mismatch: checkpoint was trained with '{ck_kind}', but "
                f"--optimizer is '{cfg.optimizer}'. Re-run with --optimizer {ck_kind}.")
        ck_precision = ckpt.get("precision")
        if ck_precision is not None and ck_precision != cfg.precision:
            raise SystemExit(
                f"--resume precision mismatch: checkpoint was trained with '{ck_precision}', but "
                f"--precision is '{cfg.precision}'. Re-run with --precision {ck_precision}.")
        model.load_state_dict(ckpt["model"])
        # New checkpoints store a LIST under "optimizers"; older ones a single AdamW "optimizer".
        opt_states = ckpt.get("optimizers")
        if opt_states is None and "optimizer" in ckpt:
            opt_states = [ckpt["optimizer"]]
        if opt_states is not None:
            if len(opt_states) != len(optimizers):
                raise SystemExit(
                    f"--resume: checkpoint has {len(opt_states)} optimizer state(s) but "
                    f"--optimizer {cfg.optimizer} builds {len(optimizers)}.")
            for o, sd in zip(optimizers, opt_states):
                o.load_state_dict(sd)
        start_step = int(ckpt.get("step", 0))
        tokens_seen = int(ckpt.get("tokens_seen", 0))
        if ckpt.get("torch_rng") is not None:
            torch.set_rng_state(ckpt["torch_rng"].to("cpu", torch.uint8))
        if ckpt.get("cuda_rng") is not None and torch.cuda.is_available():
            # map_location may have moved these onto CUDA; set_rng_state_all wants CPU ByteTensors.
            torch.cuda.set_rng_state_all([s.to("cpu", torch.uint8) for s in ckpt["cuda_rng"]])
        if start_step >= cfg.steps:
            print(f"[resume] {cfg.resume} is already at step {start_step} >= "
                  f"--steps {cfg.steps}; nothing to do.")
        else:
            print(f"[resume] {cfg.resume}: continuing from step {start_step} "
                  f"(tokens_seen={tokens_seen}) to {cfg.steps}")
    loader_seed = cfg.seed + start_step   # fresh i.i.d. draws on resume; == cfg.seed when fresh
    logger.update_config(loader_seed=loader_seed, resume_start_step=start_step)

    def _scheduled_batch_size(step: int) -> int:
        if cfg.batch_warmup_steps and step < cfg.batch_warmup_steps:
            return cfg.batch_warmup_size
        return cfg.batch_size

    # Loader selection. Both produce dict batches the factory's forward_fn handles:
    #   * streaming -> {input_ids, labels, attention_mask (B,T) bool}  (token count = mask.sum)
    #   * packed    -> {input_ids, labels, seq_id (B,T) int, key_padding_mask (B,T) bool}
    # Token counting below uses key_padding_mask (packed) or attention_mask (streaming) so it
    # is always the real-token count (NOT B*L*L); the 3D-mask footgun is avoided by design —
    # data_packed emits integer seq_id, not a dense attention_mask (see data_packed.py).
    def _make_train_loader(batch_size: int, seed: int):
        if cfg.loader == "packed":
            from data_packed import make_packed_loader  # noqa: E402
            return make_packed_loader(cfg.data, batch_size=batch_size, max_len=cfg.max_len,
                                      mask_rate=cfg.mask_rate, mask_strategy=cfg.mask_strategy,
                                      seed=seed, num_workers=cfg.num_workers)
        if cfg.loader == "clustered":
            # Balanced-diversity: sample C clusters x M members from <data>.cluster_*.npy over the
            # <data>.bin/.idx UniRef90 store (built by src/prepare_clustered.py). Same masking/packing
            # /seq_id as packed; only the sampling differs (clean comparison vs --loader packed).
            import numpy as _np  # noqa: E402
            from data_clustered import make_clustered_loader  # noqa: E402
            coff = _np.load(cfg.data + ".cluster_offsets.npy")
            cmem = _np.load(cfg.data + ".cluster_members.npy")
            return make_clustered_loader(
                cfg.data, coff, cmem, batch_size=batch_size,
                members_per_cluster=cfg.members_per_cluster, min_members=cfg.min_members,
                max_len=cfg.max_len, mask_rate=cfg.mask_rate, mask_strategy=cfg.mask_strategy,
                seed=seed, num_workers=cfg.num_workers)
        data_cfg = MLMConfig(fasta_path=cfg.data, max_len=cfg.max_len, mask_rate=cfg.mask_rate,
                             mask_strategy=cfg.mask_strategy, seed=seed)
        return make_loader(data_cfg, batch_size=batch_size, num_workers=cfg.num_workers)

    if distill_reader is not None:
        first_cache_batch = next(distill_reader.iter_batches(
            repeat=True,
            combine_batches=cfg.distill_combine_batches,
            split_batch_size=cfg.distill_split_batch_size,
        ))
        active_batch_size = int(first_cache_batch["input_ids"].shape[0])
        active_max_len = int(first_cache_batch["input_ids"].shape[1])
        distill_it = distill_reader.iter_batches(
            repeat=True,
            combine_batches=cfg.distill_combine_batches,
            split_batch_size=cfg.distill_split_batch_size,
        )
        source_batch_size = int(
            first_cache_batch["_distill_meta"].get("source_batch_size", active_batch_size)
        )
        loader = None
        logger.update_config(
            loader="distill-cache",
            active_batch_size=active_batch_size,
            cache_batch_size=source_batch_size,
            distill_split_batch_size=cfg.distill_split_batch_size,
            distill_combine_batches=cfg.distill_combine_batches,
            effective_batch=active_batch_size * cfg.grad_accum,
            cache_max_len=active_max_len,
            cache_first_batch_sha256=first_cache_batch["_distill_meta"].get("batch_sha256"),
        )
        print(f"[setup] loader=distill-cache manifest={cfg.distill_manifest} "
              f"cache_batches={len(distill_reader)} cache_tokens={distill_reader.total_real_tokens} "
              f"cache_batch={source_batch_size} active_batch={active_batch_size} "
              f"cache_max_len={active_max_len} "
              f"steps={cfg.steps} (optimizer steps)")
    else:
        active_batch_size = _scheduled_batch_size(start_step)
        loader = _make_train_loader(active_batch_size, loader_seed)
        distill_it = None
        logger.update_config(active_batch_size=active_batch_size)

        print(f"[setup] loader={cfg.loader} num_workers={cfg.num_workers} "
              f"loader_seed={loader_seed} data={cfg.data} batch={cfg.batch_size} "
              f"active_batch={active_batch_size} "
              f"max_len={cfg.max_len} steps={cfg.steps} (optimizer steps) "
              f"baseline ln(20)={math.log(20):.3f} nats")

    model.train()
    it = iter(loader) if loader is not None else None
    t0 = time.time()
    losses = []
    accum = cfg.grad_accum
    first_batch_logged = False
    last_step_done = start_step - 1
    profile_rows = []
    profile_t0 = time.perf_counter()

    def _profile_sync():
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()

    # NOTE: tokens_seen is seeded from the resume checkpoint above (0 for a fresh run).
    # The OUTER loop counts OPTIMIZER steps; each does `accum` micro-batch forward/backwards.
    try:
        for step in range(start_step, cfg.steps):
            next_batch_size = _scheduled_batch_size(step)
            if distill_reader is None and next_batch_size != active_batch_size:
                active_batch_size = next_batch_size
                switch_seed = cfg.seed + step
                loader = _make_train_loader(active_batch_size, switch_seed)
                it = iter(loader)
                logger.update_config(active_batch_size=active_batch_size,
                                     batch_warmup_switched_step=step,
                                     batch_warmup_switch_loader_seed=switch_seed)
                print(f"[batch] step {step}: switched active_batch_size="
                      f"{active_batch_size} loader_seed={switch_seed}")
            # Shared WSD multiplier (warmup + cosine-to-10%). Step-based scheduling can be
            # applied before the batch; token-based scheduling is applied after counting this
            # step's real tokens and before optimizer.step().
            if token_lr_schedule:
                mult = None
            else:
                mult = lr_at(
                    step,
                    1.0,
                    cfg.warmup,
                    cfg.lr_total_steps or cfg.steps,
                    schedule=cfg.lr_schedule,
                    decay_frac=cfg.lr_decay_frac,
                )
                set_lr_mult(mult)
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)

            micro_loss_sum = 0.0
            distill_metric_sums = {
                "mlm_loss": 0.0,
                "distill_kl": 0.0,
                "distill_loss": 0.0,
                "teacher_entropy": 0.0,
                "student_entropy": 0.0,
            }
            distill_masked_tokens = 0
            last_distill_meta = None
            profile_active = cfg.profile_steps > 0 and len(profile_rows) < cfg.profile_steps
            step_profile_t0 = time.perf_counter() if profile_active else 0.0
            profile_row = (
                {
                    "step": int(step),
                    "profile_index": len(profile_rows),
                    "step_start_s": step_profile_t0 - profile_t0,
                }
                if profile_active else None
            )
            for micro in range(accum):
                if distill_reader is not None:
                    t_load = time.perf_counter() if profile_active else 0.0
                    batch_np = next(distill_it)
                    if profile_active:
                        profile_row["load_s"] = profile_row.get("load_s", 0.0) + (
                            time.perf_counter() - t_load)
                    distill_meta = batch_np["_distill_meta"]
                    last_distill_meta = distill_meta
                    if profile_active:
                        profile_row["cache_epoch"] = int(distill_meta.get("cache_epoch", 0))
                        profile_row["cache_batch_idx"] = int(distill_meta.get("batch_idx", -1))
                        profile_row["manifest_index"] = int(distill_meta.get("manifest_index", -1))
                        profile_row["masked_tokens"] = int(distill_meta.get("masked_tokens", 0))
                        profile_row["shard_path"] = distill_meta.get("shard_path")
                    if not first_batch_logged:
                        first_batch_sig = {
                            "first_batch_sha256": str(distill_meta["batch_sha256"])[:16],
                            "first_batch_batch_sha256": distill_meta["batch_sha256"],
                            "first_batch_keys": [
                                "input_ids",
                                "key_padding_mask",
                                "labels",
                                "mask_positions",
                                "seq_id",
                                "teacher_logits_fp16",
                            ],
                            "first_batch_real_tokens": int(distill_meta["real_tokens"]),
                            "first_batch_masked_tokens": int(distill_meta["masked_tokens"]),
                        }
                        logger.update_config(
                            first_batch_step=step,
                            first_batch_micro=micro,
                            **first_batch_sig,
                        )
                        expected_first_batch = (
                            cfg.expected_first_batch_sha256
                            or logger.meta.get("config", {}).get("expected_first_batch_sha256")
                            or ""
                        )
                        _enforce_expected_first_batch(
                            logger, expected_first_batch, first_batch_sig
                        )
                        first_batch_logged = True
                    t_h2d = time.perf_counter() if profile_active else 0.0
                    batch = {
                        "input_ids": torch.as_tensor(batch_np["input_ids"], dtype=torch.long,
                                                     device=device),
                        "labels": torch.as_tensor(batch_np["labels"], dtype=torch.long,
                                                  device=device),
                        "seq_id": torch.as_tensor(batch_np["seq_id"], dtype=torch.long,
                                                  device=device),
                        "key_padding_mask": torch.as_tensor(batch_np["key_padding_mask"],
                                                            dtype=torch.bool, device=device),
                        "mask_positions": torch.as_tensor(batch_np["mask_positions"],
                                                          dtype=torch.long, device=device),
                        "teacher_logits_fp16": torch.as_tensor(batch_np["teacher_logits_fp16"],
                                                               dtype=torch.float16,
                                                               device=device),
                    }
                    if profile_active:
                        _profile_sync()
                        profile_row["h2d_s"] = profile_row.get("h2d_s", 0.0) + (
                            time.perf_counter() - t_h2d)
                else:
                    t_load = time.perf_counter() if profile_active else 0.0
                    try:
                        batch = next(it)
                    except StopIteration:
                        it = iter(loader)
                        batch = next(it)
                    if profile_active:
                        profile_row["load_s"] = profile_row.get("load_s", 0.0) + (
                            time.perf_counter() - t_load)
                    if not first_batch_logged:
                        first_batch_sig = _batch_stream_signature(batch)
                        logger.update_config(
                            first_batch_step=step,
                            first_batch_micro=micro,
                            **first_batch_sig,
                        )
                        expected_first_batch = (
                            cfg.expected_first_batch_sha256
                            or logger.meta.get("config", {}).get("expected_first_batch_sha256")
                            or ""
                        )
                        _enforce_expected_first_batch(
                            logger, expected_first_batch, first_batch_sig
                        )
                        first_batch_logged = True
                    t_h2d = time.perf_counter() if profile_active else 0.0
                    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()
                             if isinstance(v, torch.Tensor)}
                    if profile_active:
                        _profile_sync()
                        profile_row["h2d_s"] = profile_row.get("h2d_s", 0.0) + (
                            time.perf_counter() - t_h2d)
                labels = batch["labels"]
                # Real-token count per micro-batch. Streaming: 2D bool attention_mask. Packed:
                # 2D bool key_padding_mask (NOT a 3D attention_mask). Never B*L*L. Summed across
                # micros so tokens_seen is the true tokens processed this optimizer step.
                count_mask = batch.get("attention_mask")
                if count_mask is None:
                    count_mask = batch["key_padding_mask"]
                t_token = time.perf_counter() if profile_active else 0.0
                real_tokens = int(count_mask.sum().item())
                if profile_active:
                    profile_row["token_count_s"] = profile_row.get("token_count_s", 0.0) + (
                        time.perf_counter() - t_token)
                assert 0 < real_tokens <= count_mask.numel(), (
                    f"real-token count {real_tokens} outside (0, {count_mask.numel()}] — "
                    f"padding not excluded or a 3D mask was summed")
                tokens_seen += real_tokens

                # First processed micro-batch of the run (fires once, also on a resumed run):
                # observed mask rate must be within +/-3pp of cfg.mask_rate. Targets are
                # labels != -100, over REAL tokens minus the 2 specials/seq (<cls>/<eos>).
                if step == start_step and micro == 0:
                    n_masked = int((labels != -100).sum().item())
                    n_seqs = count_mask.shape[0] if count_mask.dim() >= 1 else 1
                    maskable = max(real_tokens - 2 * n_seqs, 1)
                    obs_rate = n_masked / maskable
                    expected_mask_rate = float(
                        last_distill_meta.get("mask_rate", cfg.mask_rate)
                        if last_distill_meta is not None else cfg.mask_rate
                    )
                    assert abs(obs_rate - expected_mask_rate) <= 0.03, (
                        f"observed mask rate {obs_rate:.3f} differs from expected mask_rate "
                        f"{expected_mask_rate:.3f} by > 3pp on the first batch")

                if profile_active:
                    _profile_sync()
                    t_forward = time.perf_counter()
                with torch.autocast(device_type="cuda", dtype=autocast_dtype), fp8_context_factory():
                    logits = forward_fn(batch)                # (B, T, vocab)
                    if distill_reader is not None:
                        distill_losses = torch_distill_loss(
                            logits,
                            labels,
                            batch["mask_positions"],
                            batch["teacher_logits_fp16"],
                            temperature=cfg.distill_temperature,
                            hard_ce_weight=cfg.hard_ce_weight,
                            distill_weight=cfg.distill_weight,
                        )
                        loss = distill_losses["loss"]
                    else:
                        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                               labels.reshape(-1), ignore_index=-100)
                if profile_active:
                    _profile_sync()
                    profile_row["forward_loss_s"] = profile_row.get("forward_loss_s", 0.0) + (
                        time.perf_counter() - t_forward)
                # Scale by 1/accum so the summed grad ~ the mean over the effective batch. (Applied
                # identically to every arm; with variable per-micro masked counts it's not the exact
                # token-pooled mean, a small systematic effect that cancels in the comparison.)
                if profile_active:
                    _profile_sync()
                    t_backward = time.perf_counter()
                (loss / accum).backward()
                if profile_active:
                    _profile_sync()
                    profile_row["backward_s"] = profile_row.get("backward_s", 0.0) + (
                        time.perf_counter() - t_backward)
                    t_item = time.perf_counter()
                micro_loss_sum += loss.item()
                if profile_active:
                    profile_row["loss_item_s"] = profile_row.get("loss_item_s", 0.0) + (
                        time.perf_counter() - t_item)
                if distill_reader is not None:
                    t_metric = time.perf_counter() if profile_active else 0.0
                    for name in distill_metric_sums:
                        distill_metric_sums[name] += float(distill_losses[name].detach().item())
                    distill_masked_tokens += int(distill_losses["masked_tokens"].detach().item())
                    if profile_active:
                        profile_row["metric_item_s"] = profile_row.get("metric_item_s", 0.0) + (
                            time.perf_counter() - t_metric)

            # Clip AFTER accumulation (sees the full effective-batch grad, all optimizers' params),
            # then step every optimizer (Muon + AdamW, or just AdamW).
            if profile_active:
                _profile_sync()
                t_opt = time.perf_counter()
            if token_lr_schedule:
                mult = lr_at(
                    tokens_seen,
                    1.0,
                    cfg.lr_warmup_tokens,
                    cfg.lr_total_tokens,
                    schedule=cfg.lr_schedule,
                    decay_frac=cfg.lr_decay_frac,
                )
                set_lr_mult(mult)
            if profile_active:
                profile_row["lr_schedule_position"] = int(tokens_seen if token_lr_schedule else step)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            for opt in optimizers:
                opt.step()
            if profile_active:
                _profile_sync()
                profile_row["optimizer_s"] = time.perf_counter() - t_opt

            step_loss = micro_loss_sum / accum
            losses.append(step_loss)
            if profile_active:
                profile_row["step_total_s"] = time.perf_counter() - step_profile_t0
                profile_row["step_end_s"] = time.perf_counter() - profile_t0
                profile_rows.append(profile_row)
            if step % cfg.log_every == 0 or step == cfg.steps - 1:
                wall_s = time.time() - t0
                # log the body LR (muon_lr or lr) * schedule multiplier as the single scalar.
                log_lr = (cfg.muon_lr if cfg.optimizer == "muon" else cfg.lr) * mult
                extra_metrics = None
                if distill_reader is not None:
                    extra_metrics = {
                        name: distill_metric_sums[name] / accum
                        for name in distill_metric_sums
                    }
                    extra_metrics.update({
                        "masked_tokens": distill_masked_tokens,
                        "cache_epoch": int(last_distill_meta.get("cache_epoch", 0)),
                        "cache_batch_idx": int(last_distill_meta.get("batch_idx", -1)),
                        "batch_sha256": last_distill_meta.get("batch_sha256"),
                        "lr_schedule_position": int(tokens_seen if token_lr_schedule else step),
                    })
                logger.log(step, step_loss, log_lr, tokens_seen, wall_s, extra=extra_metrics)
                mem = torch.cuda.max_memory_allocated() / 1e9
                avg = sum(losses[-cfg.log_every:]) / len(losses[-cfg.log_every:])
                print(f"[step {step:4d}] loss={step_loss:.4f} avg={avg:.4f} lr={log_lr:.2e} "
                      f"tok={tokens_seen} mem={mem:.1f}GB t={wall_s:.0f}s")

            # Rolling checkpoint. step+1 = the NEXT step to run, so a resume starts exactly
            # where this left off. arm+size are the authoritative architecture spec (eval and
            # resume rebuild via build_model(arm, size) + load_state_dict). Atomic + non-fatal.
            if cfg.ckpt_every and (step + 1) % cfg.ckpt_every == 0:
                if save_checkpoint(ckpt_path, model, optimizers, step + 1, tokens_seen,
                                   {"arm": cfg.arm, "size": cfg.size, "run_id": run_id,
                                    "optimizer_kind": cfg.optimizer,
                                    "precision": cfg.precision}):
                    print(f"[ckpt] step {step + 1} -> {ckpt_path}")
            last_step_done = step
            if cfg.time_limit_s and (time.time() - t0) >= cfg.time_limit_s:
                print(f"[time] reached --time_limit_s={cfg.time_limit_s:.1f}; "
                      f"stopping after step {step}")
                break
    except Exception:
        logger.set_status("failed")
        raise

    # Persist a final checkpoint so the trained weights survive process exit — but ONLY if we
    # actually ran steps. Saving when start_step >= cfg.steps (a resume already at/past target)
    # would write step=cfg.steps and move the checkpoint's step metadata BACKWARDS.
    final_step = last_step_done + 1
    if cfg.ckpt_every and last_step_done >= start_step:
        if save_checkpoint(ckpt_path, model, optimizers, final_step, tokens_seen,
                           {"arm": cfg.arm, "size": cfg.size, "run_id": run_id,
                            "optimizer_kind": cfg.optimizer,
                            "precision": cfg.precision}):
            print(f"[ckpt] final -> {ckpt_path}")

    if cfg.profile_json and profile_rows:
        def _avg(key):
            vals = [float(row.get(key, 0.0)) for row in profile_rows]
            return sum(vals) / max(len(vals), 1)

        profile_out = {
            "framework": "pytorch-esmc",
            "run_id": run_id,
            "steps": len(profile_rows),
            "lr_schedule_unit": "tokens" if token_lr_schedule else "steps",
            "lr_schedule_tokens": int(tokens_seen) if token_lr_schedule else None,
            "profile_start_unix": time.time() - (time.perf_counter() - profile_t0),
            "profile_rows": profile_rows,
            "summary_s": {
                key: _avg(key)
                for key in (
                    "load_s",
                    "h2d_s",
                    "token_count_s",
                    "forward_loss_s",
                    "backward_s",
                    "loss_item_s",
                    "metric_item_s",
                    "optimizer_s",
                    "step_total_s",
                )
            },
        }
        os.makedirs(os.path.dirname(os.path.abspath(cfg.profile_json)), exist_ok=True)
        with open(cfg.profile_json, "w") as f:
            json.dump(profile_out, f, indent=2)
        print(f"[profile] wrote {cfg.profile_json}")

    logger.set_status("done")
    if losses:
        print(f"[done] first_loss={losses[0]:.4f} last_loss={losses[-1]:.4f} "
              f"baseline=ln(20)={math.log(20):.3f}  "
              f"-> {'DECREASED' if losses[-1] < losses[0] else 'NO DROP'}")
    else:
        print("[done] no steps run (resume checkpoint already at --steps).")

    # --- optional ProteinGym eval on the final in-memory model (per-env; no checkpoint
    # round-trip). Non-fatal: any failure is logged and swallowed so the run still completes. ---
    if cfg.eval:
        try:
            from eval_proteingym import evaluate_proteingym  # noqa: E402
            model.eval()

            # Both arms' training forward_fn takes a batch dict; eval wants (ids, attn).
            @torch.no_grad()
            def eval_forward(input_ids, attention_mask):
                with torch.autocast(device_type="cuda", dtype=autocast_dtype), fp8_context_factory():
                    return forward_fn({"input_ids": input_ids,
                                       "attention_mask": attention_mask})

            print(f"[eval] running ProteinGym (wt-marginal, 20 assays) -> "
                  f"runs/{run_id}/proteingym.json")
            summary = evaluate_proteingym(eval_forward, n_assays=20, mode="wt",
                                          device=device, run_id=run_id, verbose=True)
            print(f"[eval] mean Spearman={summary['mean_spearman']:+.4f} "
                  f"over {summary['n_scored']}/{summary['n_assays']} assays")
        except Exception as e:
            import traceback
            print(f"[eval] FAILED (non-fatal): {type(e).__name__}: {e}")
            traceback.print_exc()


if __name__ == "__main__":
    main()
