#!/usr/bin/env python
"""Token-weighted MLM cross-entropy of ESM-1v on the distillation val cache.

The ESMC sequence vocab (src/data.py VOCAB) is index-identical to ESM-1v's HF
vocab for every token that appears in the cache (0-3 specials, 4-23 the 20 AAs,
24-28 X/B/U/Z/O, 32 <mask>), so the cached corrupted ``input_ids`` feed straight
into ESM-1v and CE is scored at the same ``mask_positions`` vs the same
``labels`` -- the exact methodology behind the teacher (1.284) / base (1.732)
reference numbers in distill_baselines.py.
"""
import argparse, json, os, sys, time
import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
from distill import DistillCacheReader  # noqa: E402

PAD_ID = 1
IGNORE = -100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="facebook/esm1v_t33_650M_UR90S_1")
    ap.add_argument("--manifest", default="/home/cyrus/data/protein/distill/esmc6b/"
                    "val-b12x4096-bert15-seed123-20260620/manifest.jsonl")
    ap.add_argument("--max_batches", type=int, default=0, help="0 = full val cache")
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--strip_eos", action="store_true",
                    help="drop the trailing <eos> (token 2) so inputs match ESM-1v's "
                         "native prepend_bos=True/append_eos=False format")
    ap.add_argument("--out_json", default="")
    args = ap.parse_args()

    from transformers import EsmForMaskedLM
    dt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[esm1v] loading {args.model} dtype={args.dtype} dev={dev}", flush=True)
    model = EsmForMaskedLM.from_pretrained(args.model, torch_dtype=dt).to(dev).eval()

    reader = DistillCacheReader(args.manifest, verify_hash=False, prefetch=True)
    n = len(reader) if args.max_batches <= 0 else min(args.max_batches, len(reader))
    print(f"[esm1v] scoring {n}/{len(reader)} val batches", flush=True)

    EOS_ID = 2
    ce_sum, masked_total, stripped = 0.0, 0, 0
    t0 = time.time()
    for i in range(n):
        b = reader.load_batch(i)
        ids_np = np.asarray(b["input_ids"], dtype=np.int64)
        if args.strip_eos:
            eos = ids_np == EOS_ID            # <eos> is never a masked target, so this
            stripped += int(eos.sum())         # only removes it from attention, not scoring
            ids_np = np.where(eos, PAD_ID, ids_np)
        ids = torch.from_numpy(ids_np).to(dev)
        labels = np.asarray(b["labels"], dtype=np.int64)
        mp = np.asarray(b["mask_positions"], dtype=np.int64)
        if mp.shape[0] == 0:
            continue
        attn = (ids != PAD_ID).long()
        with torch.no_grad():
            logits = model(input_ids=ids, attention_mask=attn).logits.float()
        rows = torch.from_numpy(mp[:, 0]).to(dev)
        cols = torch.from_numpy(mp[:, 1]).to(dev)
        lm = logits[rows, cols]                                   # (M, vocab)
        tgt = torch.from_numpy(labels[mp[:, 0], mp[:, 1]]).to(dev)
        nll = torch.nn.functional.cross_entropy(lm, tgt, reduction="sum")
        ce_sum += float(nll.item())
        masked_total += int(mp.shape[0])
        if (i + 1) % 100 == 0:
            rate = (i + 1) / (time.time() - t0)
            print(f"[esm1v] {i+1}/{n}  CE={ce_sum/max(masked_total,1):.4f}  "
                  f"masked={masked_total}  {rate:.1f} batch/s", flush=True)
    reader.close()
    ce = ce_sum / max(masked_total, 1)
    print(f"\n[esm1v] DONE  MLM CE = {ce:.4f} nats  over {masked_total} masked "
          f"tokens ({n} batches)  strip_eos={args.strip_eos} eos_removed={stripped}",
          flush=True)
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump({"model": args.model, "mlm_ce_nats": ce,
                       "masked_tokens": masked_total, "n_batches": n,
                       "manifest": args.manifest}, f, indent=2)
        print(f"[esm1v] wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
