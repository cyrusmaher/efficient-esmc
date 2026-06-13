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
import argparse, json, math, os, sys, time

import torch
import torch.nn.functional as F

# Make src/ importable whether run from repo root or src/.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import MLMConfig, make_loader, VOCAB  # noqa: E402
from models import build_model  # noqa: E402

# data_packed is imported lazily in main() only when --loader packed is used, so the
# streaming path has no extra import cost.

V = len(VOCAB)  # 33 real tokens; model logits are width-64 (padded), cross-entropy ignores >=33.

# runs/ lives at repo root (one level up from src/); gitignored.
RUNS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs")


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
        self.meta = meta
        self._write_meta()
        # Truncate any stale metrics file for this (fresh) run id.
        open(self.metrics_path, "w").close()

    def _write_meta(self):
        with open(self.meta_path, "w") as f:
            json.dump(self.meta, f, indent=2)

    def set_status(self, status: str):
        self.meta["status"] = status
        self._write_meta()

    def log(self, step: int, loss: float, lr: float, tokens: int, wall_s: float):
        rec = {"step": step, "loss": loss, "lr": lr, "tokens": tokens, "wall_s": wall_s}
        with open(self.metrics_path, "a") as f:
            f.write(json.dumps(rec) + "\n")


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
# LR schedule: short linear warmup, then cosine decay to 10% of peak (WSD-ish, smoke scale).
# --------------------------------------------------------------------------------------
def lr_at(step: int, peak_lr: float, warmup: int, total: int, min_frac: float = 0.1) -> float:
    if step < warmup:
        return peak_lr * (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    cos = 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
    return peak_lr * (min_frac + (1 - min_frac) * cos)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", default="gemma-scratch",
                   choices=["esmc", "gemma-scratch", "gemma-pretrained",
                            "gemma-letter", "gemma-letterinit"])
    p.add_argument("--size", default="matched-small",
                   choices=["matched-small", "matched-e2b"])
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
    p.add_argument("--max_len", type=int, default=512)
    p.add_argument("--mask_rate", type=float, default=0.15)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--lr", type=float, default=4e-4,
                   help="peak LR for the single-AdamW path (--optimizer adamw). Ignored for muon.")
    p.add_argument("--weight_decay", type=float, default=0.1)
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
    cfg = p.parse_args()

    torch.manual_seed(cfg.seed)
    assert torch.cuda.is_available(), "CUDA required for this smoke test"
    device = "cuda"

    # --- build model via the factory ---
    model, forward_fn, model_meta = build_model(cfg.arm, cfg.size, device,
                                                attn_impl=cfg.attn_impl)
    n_params = model_meta["n_params"]
    print(f"[setup] arm={cfg.arm} size={cfg.size} model={model_meta.get('model')} "
          f"params={n_params/1e6:.1f}M")

    # --- run logging setup ---
    run_id = f"{cfg.arm}-{int(time.time())}"
    # config fields = the model's config (minus arm/size/n_params/model) + run hyperparams.
    config_fields = {k: v for k, v in model_meta.items()
                     if k not in ("arm", "size", "n_params", "n_params_body", "model")}
    config_fields.update({
        "size": cfg.size, "batch_size": cfg.batch_size, "max_len": cfg.max_len,
        "mask_rate": cfg.mask_rate, "steps": cfg.steps, "warmup": cfg.warmup,
        "lr": cfg.lr, "weight_decay": cfg.weight_decay, "grad_clip": cfg.grad_clip,
        "seed": cfg.seed,
        # optimizer / grad-accum provenance (steps/warmup count OPTIMIZER steps)
        "optimizer": cfg.optimizer, "grad_accum": cfg.grad_accum,
        "effective_batch": cfg.batch_size * cfg.grad_accum,
        "muon_lr": cfg.muon_lr, "adamw_lr": cfg.adamw_lr,
        "muon_momentum": cfg.muon_momentum, "muon_ns_steps": cfg.muon_ns_steps,
    })
    meta = {
        "run_id": run_id,
        "arm": cfg.arm,
        "model": model_meta.get("model"),
        "n_params": n_params,
        "n_params_body": model_meta.get("n_params_body"),  # non-embedding N for the FLOPs axis
        "config": config_fields,
        "data": cfg.data,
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

    # Loader selection. Both produce dict batches the factory's forward_fn handles:
    #   * streaming -> {input_ids, labels, attention_mask (B,T) bool}  (token count = mask.sum)
    #   * packed    -> {input_ids, labels, seq_id (B,T) int, key_padding_mask (B,T) bool}
    # Token counting below uses key_padding_mask (packed) or attention_mask (streaming) so it
    # is always the real-token count (NOT B*L*L); the 3D-mask footgun is avoided by design —
    # data_packed emits integer seq_id, not a dense attention_mask (see data_packed.py).
    if cfg.loader == "packed":
        from data_packed import make_packed_loader  # noqa: E402
        loader = make_packed_loader(cfg.data, batch_size=cfg.batch_size, max_len=cfg.max_len,
                                    mask_rate=cfg.mask_rate, seed=loader_seed,
                                    num_workers=cfg.num_workers)
    elif cfg.loader == "clustered":
        # Balanced-diversity: sample C clusters x M members from <data>.cluster_*.npy over the
        # <data>.bin/.idx UniRef90 store (built by src/prepare_clustered.py). Same masking/packing
        # /seq_id as packed; only the sampling differs (clean comparison vs --loader packed).
        import numpy as _np  # noqa: E402
        from data_clustered import make_clustered_loader  # noqa: E402
        coff = _np.load(cfg.data + ".cluster_offsets.npy")
        cmem = _np.load(cfg.data + ".cluster_members.npy")
        loader = make_clustered_loader(
            cfg.data, coff, cmem, batch_size=cfg.batch_size,
            members_per_cluster=cfg.members_per_cluster, min_members=cfg.min_members,
            max_len=cfg.max_len, mask_rate=cfg.mask_rate, seed=loader_seed,
            num_workers=cfg.num_workers)
    else:
        data_cfg = MLMConfig(fasta_path=cfg.data, max_len=cfg.max_len, mask_rate=cfg.mask_rate,
                             seed=loader_seed)
        loader = make_loader(data_cfg, batch_size=cfg.batch_size, num_workers=cfg.num_workers)

    print(f"[setup] loader={cfg.loader} data={cfg.data} batch={cfg.batch_size} "
          f"max_len={cfg.max_len} steps={cfg.steps} (optimizer steps) "
          f"baseline ln(20)={math.log(20):.3f} nats")

    model.train()
    it = iter(loader)
    t0 = time.time()
    losses = []
    accum = cfg.grad_accum
    # NOTE: tokens_seen is seeded from the resume checkpoint above (0 for a fresh run).
    # The OUTER loop counts OPTIMIZER steps; each does `accum` micro-batch forward/backwards.
    try:
        for step in range(start_step, cfg.steps):
            # Shared WSD multiplier (warmup + cosine-to-10%), on optimizer steps. peak_lr=1.0 so
            # lr_at returns the schedule fraction; set_lr_mult scales every group of every
            # optimizer by it, preserving the Muon:AdamW ratio.
            mult = lr_at(step, 1.0, cfg.warmup, cfg.steps)
            set_lr_mult(mult)
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)

            micro_loss_sum = 0.0
            for micro in range(accum):
                try:
                    batch = next(it)
                except StopIteration:
                    it = iter(loader)
                    batch = next(it)
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()
                         if isinstance(v, torch.Tensor)}
                labels = batch["labels"]
                # Real-token count per micro-batch. Streaming: 2D bool attention_mask. Packed:
                # 2D bool key_padding_mask (NOT a 3D attention_mask). Never B*L*L. Summed across
                # micros so tokens_seen is the true tokens processed this optimizer step.
                count_mask = batch.get("attention_mask")
                if count_mask is None:
                    count_mask = batch["key_padding_mask"]
                real_tokens = int(count_mask.sum().item())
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
                    assert abs(obs_rate - cfg.mask_rate) <= 0.03, (
                        f"observed mask rate {obs_rate:.3f} differs from cfg.mask_rate "
                        f"{cfg.mask_rate:.3f} by > 3pp on the first batch")

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = forward_fn(batch)                # (B, T, vocab)
                    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                           labels.reshape(-1), ignore_index=-100)
                # Scale by 1/accum so the summed grad ~ the mean over the effective batch. (Applied
                # identically to every arm; with variable per-micro masked counts it's not the exact
                # token-pooled mean, a small systematic effect that cancels in the comparison.)
                (loss / accum).backward()
                micro_loss_sum += loss.item()

            # Clip AFTER accumulation (sees the full effective-batch grad, all optimizers' params),
            # then step every optimizer (Muon + AdamW, or just AdamW).
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            for opt in optimizers:
                opt.step()

            step_loss = micro_loss_sum / accum
            losses.append(step_loss)
            if step % cfg.log_every == 0 or step == cfg.steps - 1:
                wall_s = time.time() - t0
                # log the body LR (muon_lr or lr) * schedule multiplier as the single scalar.
                log_lr = (cfg.muon_lr if cfg.optimizer == "muon" else cfg.lr) * mult
                logger.log(step, step_loss, log_lr, tokens_seen, wall_s)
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
                                    "optimizer_kind": cfg.optimizer}):
                    print(f"[ckpt] step {step + 1} -> {ckpt_path}")
    except Exception:
        logger.set_status("failed")
        raise

    # Persist a final checkpoint so the trained weights survive process exit — but ONLY if we
    # actually ran steps. Saving when start_step >= cfg.steps (a resume already at/past target)
    # would write step=cfg.steps and move the checkpoint's step metadata BACKWARDS.
    if cfg.ckpt_every and start_step < cfg.steps:
        if save_checkpoint(ckpt_path, model, optimizers, cfg.steps, tokens_seen,
                           {"arm": cfg.arm, "size": cfg.size, "run_id": run_id,
                            "optimizer_kind": cfg.optimizer}):
            print(f"[ckpt] final -> {ckpt_path}")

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
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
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
