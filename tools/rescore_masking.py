"""Re-score the legacy (80/10/10-trained) checkpoint under pure-[MASK] vs 80/10/10, and break
the 80/10/10 loss down by position type (mask / random / unchanged). Quantifies how much of the
loss gap to the pure-mask runs is the masking SCHEME (the unchanged-10% freebie) vs a real deficit.

Runs as a light eval (no_grad, small batch, bf16) so it coexists with the live dinner run.
Same 15% positions are used for BOTH schemes so they differ only in corruption.
"""
from __future__ import annotations
import os, sys, random, collections
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import torch, torch.nn.functional as F
from models import build_model
from data_packed import PackedCorpus
import data

DEV = "cuda"
CKPT = "/home/cyrus/projects/protein-lm/runs/gemma-letterinit-1781378807/latest.pt"
VAL = "/home/cyrus/data/protein/packed/uniref50_val"
N_SEQS, BATCH, MAXLEN, RATE, SEED = 1024, 8, 512, 0.15, 0

# Build the matching arch (gemma-scratch = same body/IO modules, no E2B download) + load legacy weights.
model, forward_fn, meta = build_model("gemma-scratch", "matched-e2b", DEV, attn_impl="sdpa")
ckpt = torch.load(CKPT, map_location="cpu")
missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
print(f"loaded legacy ckpt: missing={len(missing)} unexpected={len(unexpected)} "
      f"(step={ckpt.get('step')}, tokens={ckpt.get('tokens_seen')})", flush=True)
if missing[:2]: print("  e.g. missing:", missing[:2], flush=True)
model = model.bfloat16().eval()

corpus = PackedCorpus(VAL)
n = min(N_SEQS, corpus.n_seqs)
rng = random.Random(SEED)
S = collections.defaultdict(float); C = collections.defaultdict(int)

def run_batch(seqs):
    B = len(seqs); T = max(len(s) for s in seqs)
    base = torch.full((B, T), data.PAD, dtype=torch.long)
    attn = torch.zeros((B, T), dtype=torch.bool)
    for i, s in enumerate(seqs):
        base[i, :len(s)] = torch.tensor(s); attn[i, :len(s)] = True
    pure = base.clone(); bert = base.clone()
    labels = torch.full((B, T), -100, dtype=torch.long)
    types = []
    for i, s in enumerate(seqs):
        for pos in range(1, len(s) - 1):                  # residues only (skip cls/eos)
            if rng.random() >= RATE:
                continue
            labels[i, pos] = s[pos]
            pure[i, pos] = data.MASK                       # pure: always [MASK]
            r = rng.random()
            if r < 0.8:   bert[i, pos] = data.MASK;                 t = "mask"
            elif r < 0.9: bert[i, pos] = rng.choice(data.STD_AA_IDS); t = "random"
            else:                                                   t = "unchanged"  # input left = original
            types.append((i, pos, t))
    lab = labels.to(DEV)
    for scheme, inp in (("pure", pure), ("bert", bert)):
        batch = {"input_ids": inp.to(DEV), "attention_mask": attn.to(DEV)}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = forward_fn(batch)
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), lab.reshape(-1),
                             ignore_index=-100, reduction="none").reshape(B, T)
        sel = lab != -100
        S[(scheme, "all")] += ce[sel].sum().item(); C[(scheme, "all")] += int(sel.sum())
        if scheme == "bert":
            for (i, pos, t) in types:
                S[("bert", t)] += ce[i, pos].item(); C[("bert", t)] += 1

buf = []
for i in range(n):
    ids = corpus.get(i)[:MAXLEN]
    if len(ids) >= 22:
        buf.append(ids)
    if len(buf) == BATCH:
        run_batch(buf); buf = []
if buf: run_batch(buf)

def avg(k): return S[k] / C[k] if C[k] else float("nan")
print("\n=== legacy model (trained on 80/10/10) re-scored on uniref50_val ===", flush=True)
print(f"  PURE-[MASK]  loss = {avg(('pure','all')):.4f}   (n={C[('pure','all')]})", flush=True)
print(f"  80/10/10     loss = {avg(('bert','all')):.4f}   (n={C[('bert','all')]})", flush=True)
print(f"     -> OFFSET (pure - bert) = {avg(('pure','all')) - avg(('bert','all')):+.4f} nats", flush=True)
print("  80/10/10 broken down by position type:", flush=True)
for t in ("mask", "random", "unchanged"):
    print(f"     {t:>10}: loss={avg(('bert',t)):.4f}  (n={C[('bert',t)]}, {100*C[('bert',t)]/max(C[('bert','all')],1):.0f}% of scored)", flush=True)
print("\n(If 'unchanged' << 'mask', the 80/10/10 number is deflated by copy-the-input freebies.)", flush=True)
