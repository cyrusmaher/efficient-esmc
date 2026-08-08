#!/usr/bin/env python
"""Distil the cached ESMC-6B teacher into ESM-1v (650M), PyTorch.

Mirrors the JAX 300M recipe (src/distill.torch_distill_loss: reverse-KL T=2 +
0.5*hard-CE) but with ESM-1v as the student. The ESMC sequence vocab is
index-identical to ESM-1v's for tokens 0-32, so the cached corrupted input_ids
feed straight into ESM-1v and the 64-wide teacher logits restrict to [:, :33]
(ESMC puts ~0 mass on slots 33-63). Val MLM CE is scored exactly as in
tools/eval_esm1v_distill_val.py so it is directly comparable to the 1.721 base.
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
from distill import DistillCacheReader, torch_distill_loss  # noqa: E402

PAD_ID, EOS_ID, ESM1V_VOCAB = 1, 2, 33
TRAIN_MANIFEST = ("/home/cyrus/data/protein/distill/esmc6b/"
                  "train-b12x250000-bert15-20260620/manifest.jsonl")
VAL_MANIFEST = ("/home/cyrus/data/protein/distill/esmc6b/"
                "val-b12x4096-bert15-seed123-20260620/manifest.jsonl")


@torch.no_grad()
def evaluate(model, val_reader, n_batches, dev, temperature, hard_ce_w, distill_w):
    model.eval()
    ce_sum = kl_sum = 0.0
    masked = 0
    src = val_reader.iter_batches(repeat=True, combine_batches=1)
    for _ in range(n_batches):
        b = next(src)
        ids = torch.from_numpy(np.asarray(b["input_ids"], dtype=np.int64)).to(dev)
        ids = torch.where(ids == EOS_ID, torch.tensor(PAD_ID, device=dev), ids)
        labels = np.asarray(b["labels"], dtype=np.int64)
        mp = np.asarray(b["mask_positions"], dtype=np.int64)
        if mp.shape[0] == 0:
            continue
        attn = (ids != PAD_ID).long()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=ids, attention_mask=attn).logits.float()
        rows = torch.from_numpy(mp[:, 0]).to(dev)
        cols = torch.from_numpy(mp[:, 1]).to(dev)
        sl = logits[rows, cols]                                   # (M, 33)
        tgt = torch.from_numpy(labels[mp[:, 0], mp[:, 1]]).to(dev)
        ce_sum += float(F.cross_entropy(sl, tgt, reduction="sum"))
        tl = torch.from_numpy(
            np.asarray(b["teacher_logits_fp16"][:, :ESM1V_VOCAB], dtype=np.float32)).to(dev)
        s_lp = F.log_softmax(sl / temperature, dim=-1)
        t_lp = F.log_softmax(tl / temperature, dim=-1)
        kl_sum += float((s_lp.exp() * (s_lp - t_lp)).sum(-1).sum())
        masked += int(mp.shape[0])
    model.train()
    mlm = ce_sum / max(masked, 1)
    kl = kl_sum / max(masked, 1)
    overall = hard_ce_w * mlm + distill_w * (temperature ** 2) * kl
    return {"val_mlm_loss": mlm, "val_distill_kl": kl, "val_loss": overall,
            "val_masked": masked}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="facebook/esm1v_t33_650M_UR90S_1")
    ap.add_argument("--run_id", default="")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup_steps", type=int, default=150)
    ap.add_argument("--combine_batches", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--hard_ce_weight", type=float, default=0.5)
    ap.add_argument("--distill_weight", type=float, default=1.0)
    ap.add_argument("--time_limit_s", type=float, default=3600.0)
    ap.add_argument("--val_every", type=int, default=500)
    ap.add_argument("--val_batches", type=int, default=256)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = "cuda"
    run_id = args.run_id or "distill-esm1v-650m-from6b"
    run_dir = os.path.join(REPO, "runs", run_id)
    os.makedirs(run_dir, exist_ok=True)
    mpath = os.path.join(run_dir, "metrics.jsonl")
    with open(os.path.join(run_dir, "meta.json"), "w") as f:
        json.dump({"config": {**vars(args), "objective": "distill_esm1v_from6b",
                              "train_manifest": TRAIN_MANIFEST,
                              "val_manifest": VAL_MANIFEST}}, f, indent=2)

    from transformers import EsmForMaskedLM
    print(f"[esm1v-distill] loading {args.model}", flush=True)
    model = EsmForMaskedLM.from_pretrained(args.model, torch_dtype=torch.float32).to(dev)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01,
                            betas=(0.9, 0.95))

    train_reader = DistillCacheReader(TRAIN_MANIFEST, verify_hash=False, prefetch=True)
    val_reader = DistillCacheReader(VAL_MANIFEST, verify_hash=False, prefetch=True)
    src = train_reader.iter_batches(repeat=True, combine_batches=args.combine_batches)

    def log_row(row):
        with open(mpath, "a") as f:
            f.write(json.dumps(row) + "\n")

    def do_val(step, wall):
        v = evaluate(model, val_reader, args.val_batches, dev,
                     args.temperature, args.hard_ce_weight, args.distill_weight)
        row = {"step": step, "wall_s": wall, **v}
        log_row(row)
        print(f"[val] step {step:>6}  mlm {v['val_mlm_loss']:.4f}  "
              f"overall {v['val_loss']:.4f}  kl {v['val_distill_kl']:.4f}  "
              f"({wall/60:.1f} min)", flush=True)

    t0 = time.time()
    do_val(0, 0.0)                                   # baseline (should ~match 1.721)
    step = 0
    while True:
        step += 1
        b = next(src)
        ids = torch.from_numpy(np.asarray(b["input_ids"], dtype=np.int64)).to(dev)
        ids = torch.where(ids == EOS_ID, torch.tensor(PAD_ID, device=dev), ids)
        labels = torch.from_numpy(np.asarray(b["labels"], dtype=np.int64)).to(dev)
        mp = torch.from_numpy(np.asarray(b["mask_positions"], dtype=np.int64)).to(dev)
        tl = torch.from_numpy(
            np.asarray(b["teacher_logits_fp16"][:, :ESM1V_VOCAB], dtype=np.float32)).to(dev)
        attn = (ids != PAD_ID).long()

        lr = args.lr * min(1.0, step / max(args.warmup_steps, 1))
        for g in opt.param_groups:
            g["lr"] = lr

        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=ids, attention_mask=attn).logits
        out = torch_distill_loss(logits.float(), labels, mp, tl,
                                 temperature=args.temperature,
                                 hard_ce_weight=args.hard_ce_weight,
                                 distill_weight=args.distill_weight)
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        wall = time.time() - t0
        if step % 50 == 0:
            print(f"[train] step {step:>6}  loss {float(out['loss']):.4f}  "
                  f"mlm {float(out['mlm_loss']):.4f}  kl {float(out['distill_kl']):.4f}  "
                  f"lr {lr:.2e}  {step/wall:.2f} it/s", flush=True)
        if step % args.val_every == 0:
            do_val(step, wall)
        if wall >= args.time_limit_s or (args.max_steps and step >= args.max_steps):
            break

    wall = time.time() - t0
    do_val(step, wall)
    torch.save(model.state_dict(), os.path.join(run_dir, "final.pt"))
    print(f"[done] {step} steps in {wall/60:.1f} min -> {run_dir}", flush=True)


if __name__ == "__main__":
    main()
