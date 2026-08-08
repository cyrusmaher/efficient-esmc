"""Protein MLM dataloader — UniRef -> ESMC 33-token vocab -> 15% BERT masking -> batches.

Foundation shared by all arms of the arch comparison and the roadmap experiments.
Extension hooks (TODO, see ROADMAP): cluster-level / n_eff sampling, homolog-set batches
(precomputed UR50->UR90 adjacency), lineage tags for species conditioning, codon vocab.
"""
from __future__ import annotations
import gzip, os, random, re
from dataclasses import dataclass
import torch
from torch.utils.data import IterableDataset, DataLoader

# Gate expensive (per-call / per-batch) runtime checks behind an env flag so the
# hot path stays cheap; the always-on asserts below are O(masked positions) only.
DEBUG = os.environ.get("PROTEINLM_DEBUG", "") not in ("", "0", "false", "False")

# ESMC sequence vocabulary (matches evolutionaryscale/esm SEQUENCE_VOCAB, 33 tokens).
VOCAB = ["<cls>", "<pad>", "<eos>", "<unk>",
         "L", "A", "G", "V", "S", "E", "R", "T", "I", "D", "P", "K",
         "Q", "N", "F", "Y", "M", "H", "W", "C", "X", "B", "U", "Z", "O",
         ".", "-", "|", "<mask>"]
TOK2ID = {t: i for i, t in enumerate(VOCAB)}
AA_MIN, AA_MAX = 4, 24                       # standard amino acids occupy ids [4, 24)
CLS, PAD, EOS, UNK, MASK = (TOK2ID[t] for t in ("<cls>", "<pad>", "<eos>", "<unk>", "<mask>"))
STD_AA_IDS = list(range(AA_MIN, AA_MAX))      # for the 10%-random-replacement rule
# Special tokens that must NEVER be selected as an MLM target (labels stay -100 there).
SPECIAL_IDS = frozenset({CLS, PAD, EOS, MASK})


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


def mask_tokens(ids: list[int], mask_rate: float, rng: random.Random, strategy: str = "mask"):
    """MLM masking over residue positions only (never <cls>/<eos>).

    strategy="mask" (DEFAULT, = ESMC): every selected position -> <mask> (pure-[MASK], no
        corruption). Each scored position is a genuine prediction — matches ESMC's A.1.3.
    strategy="bert" (= ESM-1b/ESM-2/BERT): of the selected, 80% -> <mask>, 10% -> a random std
        AA, 10% left unchanged. (The 10%-unchanged are scored but trivially copy-able freebies,
        and the 10%-random show a misleading input; both shift the loss vs pure-mask.)

    Returns (input_ids, labels), labels = -100 except at SELECTED positions (target = original
    token in every branch — corrupted/unchanged positions ARE included in the loss)."""
    if strategy not in ("mask", "bert"):
        raise ValueError(f"unknown mask strategy '{strategy}' (expected 'mask' or 'bert')")
    input_ids = ids[:]
    labels = [-100] * len(ids)
    for i in range(1, len(ids) - 1):                 # skip <cls> (0) and <eos> (last)
        if rng.random() < mask_rate:
            labels[i] = ids[i]
            if strategy == "bert":
                r = rng.random()
                if r < 0.8:
                    input_ids[i] = MASK
                elif r < 0.9:
                    input_ids[i] = rng.choice(STD_AA_IDS)
                # else 0.9..1.0: leave unchanged
            else:                                    # "mask": pure [MASK]
                input_ids[i] = MASK

    # --- runtime guardrails (cheap; iterate only over the few masked positions) ---
    # A position is a "target" iff its label != -100. Guard the MLM contract so a
    # masking bug fails loudly here instead of silently corrupting the loss.
    for i, lab in enumerate(labels):
        if lab == -100:
            # Non-target: input must be untouched (no leakage of mask/random into a
            # position that contributes nothing to the loss).
            assert input_ids[i] == ids[i], (
                f"non-target position {i} was modified ({ids[i]}->{input_ids[i]})")
            continue
        # Target invariants:
        assert i not in (0, len(ids) - 1), f"<cls>/<eos> position {i} selected as MLM target"
        assert lab == ids[i], f"label {lab} != original token {ids[i]} at {i}"
        assert lab not in SPECIAL_IDS, (
            f"special token id {lab} selected as MLM target at position {i}")
        # Masked input is either <mask> (80%), a random std AA (10%), or the original
        # token left unchanged (10%). It must never become a *different* special token.
        assert input_ids[i] == MASK or input_ids[i] in STD_AA_IDS or input_ids[i] == ids[i], (
            f"masked input {input_ids[i]} at {i} is neither <mask>, a std AA, nor unchanged")
    return input_ids, labels


@dataclass
class MLMConfig:
    fasta_path: str
    max_len: int = 512          # context length (residues + 2 special tokens)
    mask_rate: float = 0.15
    mask_strategy: str = "mask"  # "mask" (pure-[MASK], = ESMC) | "bert" (80/10/10, = ESM-1b/2)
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
            input_ids, labels = mask_tokens(ids, self.cfg.mask_rate, rng,
                                             strategy=self.cfg.mask_strategy)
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
    # Always-on cheap guard: padding positions must contribute nothing to the loss.
    assert bool((labels[~attn] == -100).all()), "padding position carries a non-(-100) label"
    if DEBUG:
        # Targets only fall on real (non-padding) tokens, and never on a special id.
        target = labels != -100
        assert bool((target <= attn).all()), "an MLM target landed on a padding position"
        assert not bool((labels == PAD).any() or (labels == CLS).any()
                        or (labels == EOS).any() or (labels == MASK).any()), \
            "a special token id appears as an MLM label"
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
