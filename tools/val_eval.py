"""Score a checkpoint's PURE-[MASK] loss on uniref50_val (15%), for apples-to-apples comparison.
Usage: val_eval.py <ckpt_path> [n_seqs]
"""
from __future__ import annotations
import os, sys, random, collections
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import torch, torch.nn.functional as F
from models import build_model
from data_packed import PackedCorpus
import data

CKPT = sys.argv[1]
N_SEQS = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
DEV, VAL, BATCH, MAXLEN, RATE, SEED = "cuda", "/home/cyrus/data/protein/packed/uniref50_val", 8, 512, 0.15, 0

model, forward_fn, meta = build_model("gemma-scratch", "matched-e2b", DEV, attn_impl="sdpa")
ckpt = torch.load(CKPT, map_location="cpu")
miss, unexp = model.load_state_dict(ckpt["model"], strict=False)
print(f"{CKPT}: missing={len(miss)} unexpected={len(unexp)} step={ckpt.get('step')} tokens={ckpt.get('tokens_seen')}", flush=True)
model = model.bfloat16().eval()

corpus = PackedCorpus(VAL); n = min(N_SEQS, corpus.n_seqs); rng = random.Random(SEED)
Ssum = 0.0; Scnt = 0
def run(seqs):
    global Ssum, Scnt
    B = len(seqs); T = max(len(s) for s in seqs)
    inp = torch.full((B, T), data.PAD, dtype=torch.long); attn = torch.zeros((B, T), dtype=torch.bool)
    lab = torch.full((B, T), -100, dtype=torch.long)
    for i, s in enumerate(seqs):
        inp[i, :len(s)] = torch.tensor(s); attn[i, :len(s)] = True
        for pos in range(1, len(s) - 1):
            if rng.random() < RATE:
                lab[i, pos] = s[pos]; inp[i, pos] = data.MASK
    batch = {"input_ids": inp.to(DEV), "attention_mask": attn.to(DEV)}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        logits = forward_fn(batch)
    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), lab.to(DEV).reshape(-1),
                         ignore_index=-100, reduction="sum")
    Ssum += ce.item(); Scnt += int((lab != -100).sum())

buf = []
for i in range(n):
    ids = corpus.get(i)[:MAXLEN]
    if len(ids) >= 22: buf.append(ids)
    if len(buf) == BATCH: run(buf); buf = []
if buf: run(buf)
print(f"PURE-[MASK] val loss = {Ssum/Scnt:.4f}  (n={Scnt})", flush=True)
