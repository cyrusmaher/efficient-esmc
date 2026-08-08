#!/usr/bin/env python
"""Compute the distillation dashboard reference baselines for a run.

Two horizontal reference lines per metric (overall loss / MLM CE / distill KL):

  * teacher  -- the ESMC-6B teacher's OWN value on the held-out val cache. The teacher's
    MLM cross-entropy against the true labels is the floor the student distils toward; its
    self-KL is 0 by construction, so the overall-loss floor is hard_ce_weight * teacher_ce.
    Computed in pure numpy from the cached teacher logits -- no model, no GPU.

  * start    -- the STARTING model (the --init_checkpoint the run warm-started from), evaluated
    exactly on the same val cache. Requires the JAX model forward, so this shells out to
    bench_jax_esmc.py --eval_baseline_json using the run's exact config.

Writes runs/<run_id>/distill_baselines.json, which dashboard.py reads live.

Usage:
  python tools/distill_baselines.py runs/<run_id>           # teacher floor only (fast, CPU)
  python tools/distill_baselines.py runs/<run_id> --start   # also eval init checkpoint (JAX/GPU)
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from distill import DistillCacheReader  # noqa: E402


def teacher_ce_for_manifest(manifest_path, *, max_batches=0):
    """Token-weighted mean teacher MLM cross-entropy (nats) over a val manifest."""
    reader = DistillCacheReader(manifest_path, verify_hash=False, prefetch=True)
    n = len(reader) if max_batches <= 0 else min(max_batches, len(reader))
    ce_sum = 0.0
    masked_total = 0
    for i in range(n):
        batch = reader.load_batch(i)
        labels = np.asarray(batch["labels"])
        mp = np.asarray(batch["mask_positions"], dtype=np.int64)
        logits = np.asarray(batch["teacher_logits_fp16"], dtype=np.float32)
        if mp.shape[0] == 0:
            continue
        target = labels[mp[:, 0], mp[:, 1]]
        # stable log-softmax gather at the true label
        m = logits.max(axis=-1, keepdims=True)
        lse = m[:, 0] + np.log(np.exp(logits - m).sum(axis=-1))
        true_logit = logits[np.arange(logits.shape[0]), target]
        nll = lse - true_logit                       # -log p_teacher(true)
        ce_sum += float(nll.sum())
        masked_total += int(mp.shape[0])
        if (i + 1) % 500 == 0:
            print(f"[teacher] {i + 1}/{n} masked={masked_total}", flush=True)
    reader.close()
    denom = masked_total or 1
    return ce_sum / denom, masked_total, n


def run_start_eval(meta, out_json, *, max_batches=0):
    """Evaluate the init checkpoint exactly via bench_jax_esmc.py --eval_baseline_json."""
    cfg = meta.get("config") or {}
    init_ckpt = cfg.get("init_checkpoint")
    val_manifest = cfg.get("distill_val_manifest")
    if not init_ckpt or not os.path.exists(init_ckpt):
        raise SystemExit(f"init_checkpoint missing/not found: {init_ckpt!r}")
    if not val_manifest or not os.path.exists(val_manifest):
        raise SystemExit(f"distill_val_manifest missing/not found: {val_manifest!r}")

    jax_python = (os.environ.get("PROTEIN_LM_JAX_PYTHON")
                  or os.environ.get("JAX_PYTHON")
                  or os.path.join(REPO, ".venv/jax-bench/bin/python"))
    if not os.path.exists(jax_python):
        jax_python = "/tmp/jax-bench-env/bin/python"

    dtype = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}.get(
        cfg.get("compute_dtype"), cfg.get("precision") or "bf16")
    # meta records e.g. "dot_product_attention:cudnn"; --attention wants the backend token.
    attn = (cfg.get("attention") or "cudnn").split(":")[-1]
    if attn not in ("auto", "xla", "cudnn", "manual"):
        attn = "cudnn"
    cmd = [
        jax_python, os.path.join(REPO, "tools/bench_jax_esmc.py"),
        "--size", str(cfg.get("size") or cfg.get("model_size_arg") or "esmc-300m"),
        "--distill_manifest", cfg.get("distill_manifest") or val_manifest,
        "--distill_val_manifest", val_manifest,
        "--val_every", "1", "--val_batches", "1",
        "--distill_combine_batches", str(cfg.get("distill_combine_batches", 1)),
        "--distill_split_batch_size", str(cfg.get("distill_split_batch_size", 0)),
        "--distill_temperature", str(cfg.get("distill_temperature", 2.0)),
        "--distill_weight", str(cfg.get("distill_weight", 1.0)),
        "--hard_ce_weight", str(cfg.get("hard_ce_weight", 0.5)),
        "--init_checkpoint", init_ckpt,
        "--batch_size", str(cfg.get("batch_size", 12)),
        "--seq_len", str(cfg.get("max_len", 512)),
        "--vocab_size", "64",
        "--dtype", dtype,
        "--attention", attn,
        "--mask_strategy", str(cfg.get("mask_strategy", "bert")),
        "--seed", str(cfg.get("seed", 0)),
        "--steps", "1", "--warmup_steps", "1",
        "--eval_baseline_json", out_json,
        "--eval_baseline_batches", str(max_batches),
    ]
    if cfg.get("no_weight_decay_embeddings"):
        cmd.append("--no_weight_decay_embeddings")
    print("[start] " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    with open(out_json) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="runs/<run_id> directory")
    ap.add_argument("--start", action="store_true",
                    help="also evaluate the init checkpoint exactly (needs the JAX env + GPU)")
    ap.add_argument("--max_batches", type=int, default=0,
                    help="cap val batches for both teacher and start eval (0 = full val cache)")
    args = ap.parse_args()

    run_dir = os.path.abspath(args.run_dir)
    with open(os.path.join(run_dir, "meta.json")) as f:
        meta = json.load(f)
    cfg = meta.get("config") or {}
    if cfg.get("objective") != "distill_esmc6b":
        raise SystemExit(f"{run_dir} is not a distill_esmc6b run")
    val_manifest = cfg.get("distill_val_manifest")
    if not val_manifest or not os.path.exists(val_manifest):
        raise SystemExit(f"distill_val_manifest missing/not found: {val_manifest!r}")

    hard_ce_weight = float(cfg.get("hard_ce_weight", 0.5))
    out_path = os.path.join(run_dir, "distill_baselines.json")
    sidecar = {}
    if os.path.exists(out_path):
        with open(out_path) as f:
            sidecar = json.load(f)

    print(f"[teacher] computing MLM CE floor over {val_manifest}", flush=True)
    teacher_ce, masked, n = teacher_ce_for_manifest(val_manifest, max_batches=args.max_batches)
    sidecar["teacher"] = {
        "loss": hard_ce_weight * teacher_ce,   # self-KL = 0 -> overall floor is the weighted CE
        "mlm_loss": teacher_ce,
        "distill_kl": 0.0,
        "distill_loss": 0.0,
    }
    sidecar["teacher_meta"] = {
        "teacher_ce_nats": teacher_ce, "masked_tokens": masked, "n_batches": n,
        "hard_ce_weight": hard_ce_weight, "val_manifest": os.path.abspath(val_manifest),
    }
    print(f"[teacher] CE={teacher_ce:.4f} nats over {masked} masked tokens ({n} batches)", flush=True)

    # Persist the (slow) teacher floor immediately so a later start-eval failure can't discard it.
    with open(out_path, "w") as f:
        json.dump(sidecar, f, indent=2)

    if args.start:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            tmp = tf.name
        try:
            start = run_start_eval(meta, tmp, max_batches=args.max_batches)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        sidecar["start"] = {k: start[k] for k in
                            ("loss", "mlm_loss", "distill_kl", "distill_loss")}
        sidecar["start_meta"] = {k: start.get(k) for k in
                                 ("n_batches", "masked_tokens", "init_checkpoint",
                                  "distill_temperature", "distill_weight", "hard_ce_weight")}
        print(f"[start] loss={start['loss']:.4f} mlm={start['mlm_loss']:.4f} "
              f"kl={start['distill_kl']:.4f}", flush=True)

    with open(out_path, "w") as f:
        json.dump(sidecar, f, indent=2)
    print(f"[done] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
