"""Protein MLM dataloader — UniRef -> ESMC 33-token vocab -> 15% BERT masking -> batches.

Foundation shared by all arms of the arch comparison and the roadmap experiments.
Extension hooks (TODO, see ROADMAP): cluster-level / n_eff sampling, homolog-set batches
(precomputed UR50->UR90 adjacency), lineage tags for species conditioning, codon vocab.
"""
from __future__ import annotations
import gzip, random, re
from dataclasses import dataclass
import torch
from torch.utils.data import IterableDataset, DataLoader

# ESMC sequence vocabulary (matches evolutionaryscale/esm SEQUENCE_VOCAB, 33 tokens).
VOCAB = ["<cls>", "<pad>", "<eos>", "<unk>",
         "L", "A", "G", "V", "S", "E", "R", "T", "I", "D", "P", "K",
         "Q", "N", "F", "Y", "M", "H", "W", "C", "X", "B", "U", "Z", "O",
         ".", "-", "|", "<mask>"]
TOK2ID = {t: i for i, t in enumerate(VOCAB)}
AA_MIN, AA_MAX = 4, 24                       # standard amino acids occupy ids [4, 24)
CLS, PAD, EOS, UNK, MASK = (TOK2ID[t] for t in ("<cls>", "<pad>", "<eos>", "<unk>", "<mask>"))
STD_AA_IDS = list(range(AA_MIN, AA_MAX))      # for the 10%-random-replacement rule


def encode(seq: str) -> list[int]:
    """<cls> + residues + <eos>, unknown chars -> <unk>."""
    return [CLS] + [TOK2ID.get(c, UNK) for c in seq] + [EOS]


_HDR_TAXID = re.compile(rb"TaxID=(\d+)")

def iter_uniref(path: str):
    """Stream a UniRef .fasta.gz -> (uniref_id, taxid|None, sequence). One pass, no index."""
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rb") as fh:
        uid = taxid = None
        chunks: list[bytes] = []
        for line in fh:
            if line.startswith(b">"):
                if uid is not None:
                    yield uid, taxid, b"".join(chunks).decode("ascii")
                uid = line[1:].split(b" ", 1)[0].decode("ascii")
                m = _HDR_TAXID.search(line)
                taxid = int(m.group(1)) if m else None
                chunks = []
            else:
                chunks.append(line.strip())
        if uid is not None:
            yield uid, taxid, b"".join(chunks).decode("ascii")


def mask_tokens(ids: list[int], mask_rate: float, rng: random.Random):
    """BERT 80/10/10 masking over residue positions only (never <cls>/<eos>).
    Returns (input_ids, labels) with labels = -100 except at masked positions."""
    input_ids = ids[:]
    labels = [-100] * len(ids)
    for i in range(1, len(ids) - 1):                 # skip <cls> (0) and <eos> (last)
        if rng.random() < mask_rate:
            labels[i] = ids[i]
            r = rng.random()
            if r < 0.8:
                input_ids[i] = MASK
            elif r < 0.9:
                input_ids[i] = rng.choice(STD_AA_IDS)
            # else 0.9..1.0: leave unchanged
    return input_ids, labels


@dataclass
class MLMConfig:
    fasta_path: str
    max_len: int = 512          # context length (residues + 2 special tokens)
    mask_rate: float = 0.15
    min_len: int = 20
    seed: int = 0


class UniRefMLM(IterableDataset):
    """Streams UniRef, length-filters, truncates to max_len, applies MLM masking.
    Shards across DataLoader workers by round-robin so workers don't duplicate sequences."""
    def __init__(self, cfg: MLMConfig):
        self.cfg = cfg

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        rng = random.Random(self.cfg.seed + wid)
        for n, (_uid, taxid, seq) in enumerate(iter_uniref(self.cfg.fasta_path)):
            if n % nw != wid:
                continue
            if len(seq) < self.cfg.min_len:
                continue
            seq = seq[: self.cfg.max_len - 2]                 # leave room for <cls>/<eos>
            ids = encode(seq)
            input_ids, labels = mask_tokens(ids, self.cfg.mask_rate, rng)
            yield {"input_ids": input_ids, "labels": labels, "taxid": taxid}


def collate(batch, pad_id: int = PAD):
    """Right-pad to the longest sequence in the batch. Returns dense tensors + attention mask."""
    L = max(len(b["input_ids"]) for b in batch)
    n = len(batch)
    input_ids = torch.full((n, L), pad_id, dtype=torch.long)
    labels = torch.full((n, L), -100, dtype=torch.long)
    attn = torch.zeros((n, L), dtype=torch.bool)
    for i, b in enumerate(batch):
        k = len(b["input_ids"])
        input_ids[i, :k] = torch.tensor(b["input_ids"])
        labels[i, :k] = torch.tensor(b["labels"])
        attn[i, :k] = True
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attn}


def make_loader(cfg: MLMConfig, batch_size: int, num_workers: int = 8) -> DataLoader:
    return DataLoader(UniRefMLM(cfg), batch_size=batch_size, num_workers=num_workers,
                      collate_fn=collate, pin_memory=True, persistent_workers=num_workers > 0)


if __name__ == "__main__":
    import sys, time
    path = sys.argv[1] if len(sys.argv) > 1 else \
        "/home/cyrus/data/protein/uniref/uniref50.fasta.gz"
    cfg = MLMConfig(fasta_path=path, max_len=512)
    loader = make_loader(cfg, batch_size=32, num_workers=4)
    t0 = time.time()
    it = iter(loader)
    b = next(it)
    masked = (b["labels"] != -100).sum().item()
    total = b["attention_mask"].sum().item()
    print(f"vocab={len(VOCAB)}  batch input_ids={tuple(b['input_ids'].shape)} "
          f"labels={tuple(b['labels'].shape)}")
    print(f"masked {masked}/{total} positions = {100*masked/total:.1f}% "
          f"(target {100*cfg.mask_rate:.0f}%)  first batch in {time.time()-t0:.1f}s")
    # throughput over a few batches
    t1 = time.time(); nb = 20; ntok = 0
    for _ in range(nb):
        bb = next(it); ntok += bb["attention_mask"].sum().item()
    dt = time.time() - t1
    print(f"{nb} batches in {dt:.1f}s = {nb/dt:.1f} batch/s, {ntok/dt:,.0f} tok/s")
