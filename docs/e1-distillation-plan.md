# E1-600M Retrieval-Augmented Distillation Plan

This is the implementation plan for distilling from the largest released E1 model into the
existing ESMC students. It is intentionally separate from the ESMC-6B cache because E1 adds a
retrieval dependency and uses a different tokenizer/vocabulary.

## Source Facts

- Largest released E1 checkpoint: `Profluent-Bio/E1-600m` (600M parameters, BF16 safetensors).
- Code path: `E1ForMaskedLM.from_pretrained("Profluent-Bio/E1-600m")` plus
  `E1BatchPreparer`.
- E1 supports single-sequence and retrieval-augmented mode. Retrieval-augmented inputs are
  comma-separated homologs with the query last, for example `HOMOLOG1,HOMOLOG2,QUERY?SEQ`.
- E1 uses `?` as the mask token. `E1BatchPreparer` emits `input_ids`,
  `within_seq_position_ids`, `global_position_ids`, and `sequence_ids`; logits are returned as
  `(B, L, V)`.
- E1 masks context labels by default when homologs precede the query, so only the last/query
  sequence is scored unless `preserve_context_labels=True`.
- E1 tokenizer is a 34-token alphabet:
  specials/pad/mask plus `1`, `2`, and the letters `A` through `Z`. The mask token is `?`.
- E1 dependency constraints currently require Python `>=3.12,<3.14`, `torch>=2.7,<2.9`,
  `transformers<4.57.0`, and BF16-capable GPU is recommended. Flash attention is recommended on
  Ampere or newer GPUs.

Primary sources:

- E1 repo: https://github.com/Profluent-AI/E1
- E1 README: https://raw.githubusercontent.com/Profluent-AI/E1/main/README.md
- E1-600M model card: https://huggingface.co/Profluent-Bio/E1-600m
- E1 batch preparer: https://raw.githubusercontent.com/Profluent-AI/E1/main/src/E1/batch_preparer.py
- E1 config/model code: https://raw.githubusercontent.com/Profluent-AI/E1/main/src/E1/config.py and
  https://raw.githubusercontent.com/Profluent-AI/E1/main/src/E1/modeling.py

## Distillation Target

Use E1-600M as a retrieval-augmented MLM teacher, caching only logits at the query masked
positions. The student batch remains the normal packed ESMC batch; E1 is only used to produce
teacher logits aligned to each masked `(batch_row, token_col)` in that batch.

The first target should be KL over amino-acid logits only, not over all special-token columns.
Reason: E1 and ESMC do not share a full vocabulary. ESMC training uses a 64-wide padded model
head with a 33-token real ESMC vocabulary; E1 has a 34-token letter tokenizer. The clean common
support is the 20 standard amino acids, with an optional extension to ambiguity codes
`X/B/U/Z/O` after a separate check.

Recommended v1 loss:

```text
loss = hard_ce_weight * ESMC_MLM_CE_64
     + distill_weight * T^2 * KL(student_AA_logits / T || e1_AA_logits / T)
```

Where:

- `ESMC_MLM_CE_64` remains the existing hard-label CE over the student logits.
- `student_AA_logits` selects ESMC columns for `LAGVSERTIDPKQNFYMHWC`.
- `e1_AA_logits` selects E1 tokenizer columns for the same letters, reordered to match the
  ESMC AA order.
- KL is computed only for query masked positions.

This requires a small extension to `src/distill.py`: allow a manifest to declare
`teacher_vocab="e1_aa20"` or provide `teacher_student_vocab_indices`. Existing ESMC-6B caches can
continue to use `teacher_vocab="esmc64"`.

## Prompt Construction

The E1 cache generator should treat each packed sequence segment as a separate E1 query:

1. Start from a packed student batch with `input_ids`, `labels`, `seq_id`, and
   `key_padding_mask`.
2. Split each row into contiguous non-padding `seq_id` segments.
3. For segments with no `labels != -100`, skip E1 scoring.
4. Convert the segment's student input to an E1 query string:
   - ESMC residue tokens become letters.
   - ESMC `<mask>` becomes E1 `?`.
   - BERT-random replacement tokens remain the replacement letters, matching the student
     context.
   - BERT-unchanged target tokens remain visible, matching the current ESMC-6B distillation
     semantics.
5. Retrieve homolog strings for the unmasked original sequence.
6. Build the E1 retrieval-augmented input as:

```text
homolog_1,homolog_2,...,homolog_k,query_with_question_marks
```

7. Run E1 in BF16 autocast/no-grad mode.
8. Select logits only from the last/query sequence residues and only at positions corresponding
   to the student's masked target columns.
9. Project E1 logits to AA20 order and store those FP16 logits.

The query must be last. E1's own README shows that the last-sequence selector is how callers
discard homolog/context tokens from logits and embeddings.

## Retrieval v1: Use Existing UniRef Cluster Hierarchy

For the first pilot, use the existing local UniRef90 clustered store:

```text
/home/cyrus/data/protein/packed/uniref90_clustered.{bin,idx}
/home/cyrus/data/protein/packed/uniref90_clustered.cluster_offsets.npy
/home/cyrus/data/protein/packed/uniref90_clustered.cluster_members.npy
```

These files already encode a CSR mapping from UniRef50 cluster to UniRef90 member row IDs.
That gives a cheap, deterministic homolog source with no online search and no alignment step.

Needed additions:

- The E1 cache generator needs access to source row IDs and cluster IDs for every segment.
  Current packed batches do not emit them. Add an augmented clustered sampling path that emits:
  `segment_row_ids`, `segment_cluster_ids`, and per-segment row/column spans.
- Add a row-ID to sequence-string fetcher over `PackedCorpus`, decoding ESMC token IDs back to
  amino-acid letters and dropping `<cls>/<eos>`.
- For reproducibility beyond this exact packed prefix, add a sidecar metadata file from the
  source parquet with at least `row_id`, `ur90_id`, and `ur50_id`. The current CSR row IDs are
  reproducible only relative to the exact packed store.

Candidate selection policy for v1:

- Exclude the query row itself.
- Draw up to `K=8` homologs from the same UniRef50 cluster.
- Use a deterministic seed derived from `(global_seed, query_row_id, cache_epoch)` so cache rows
  are reproducible.
- Cap the full E1 prompt by total residue tokens, initially `max_context_residues=4096` or
  lower if profiling says E1-600M inference is memory-bound.
- Filter invalid characters to E1's accepted uppercase alphabet; optionally drop sequences with
  too many ambiguous residues.

This is not the final retrieval quality ceiling. It is the right first step because it gives
retrieval-augmented E1 targets without adding a search system to the critical path.

## Retrieval v2: Precomputed Search Adjacency

For higher-quality retrieval, precompute an adjacency table instead of retrieving inside the
teacher cache loop.

Recommended table schema:

```text
query_row_id: int64
hit_row_id: int64
rank: int16
score: float32
evalue: float32 | null
identity: float32 | null
coverage: float32 | null
source_db: string
retrieval_method: string
retrieval_version: string
```

Backends:

- Bulk MMseqs2 or GPU-MMseqs2 against UniRef90/UniRef50 if installed.
- DIAMOND is acceptable for one-time precompute, but local benchmarks show it is far too slow
  for in-loop use: 256 queries against UniRef50 took 28-29 seconds on 24 threads versus roughly
  128 ms for a training step.
- Dense retriever can be a v3 path once the E1 teacher cache works, but it should still write the
  same adjacency table so training/cache code stays unchanged.

The retrieval step must never run synchronously in the student training loop. It should happen
before teacher cache generation or inside the teacher cache generator as a memory-mapped lookup.

## Cache Format

Use a new root:

```text
/home/cyrus/data/protein/distill/e1_600m_ra/
```

Keep the current sharded `.npz` plus `manifest.jsonl` style, but extend metadata.

Shard arrays:

- `input_ids`: original student ESMC input IDs, `(B, L)`
- `labels`: original student labels, `(B, L)`
- `seq_id`: original packed segment IDs, `(B, L)`
- `key_padding_mask`: original real-token mask, `(B, L)`
- `mask_positions`: student masked positions, `(N, 2)` in `(row, col)`
- `teacher_logits_fp16`: E1 AA20 logits, `(N, 20)`
- optional `teacher_vocab_indices`: ESMC AA column IDs corresponding to the 20 teacher columns

Manifest additions:

- `teacher_model="e1_600m"`
- `teacher_precision="bf16"`
- `teacher_vocab="e1_aa20"`
- `teacher_vocab_size=20`
- `teacher_logits_source_vocab_size=34`
- `retrieval_method`: `uniref50_cluster_members` or `mmseqs2_precomputed`
- `retrieval_db`: packed prefix or external DB path/version
- `query_row_ids`
- `query_cluster_ids`
- `homolog_row_ids_by_query`
- `homolog_count_by_query`
- `context_tokens_by_query`
- `max_context_residues`
- `retrieval_seed`
- `self_hit_removed=true`
- `query_is_last=true`
- `batch_sha256`: over the original student batch arrays, same as ESMC cache
- `retrieval_sha256`: over query row IDs plus homolog row IDs, so retrieval drift fails loudly

## Smoke Plan

1. Build a tiny sidecar/augmented loader for 16-32 batches with `K=4` and
   `max_context_residues=2048`.
2. Load `Profluent-Bio/E1-600m` in a Python 3.12 E1 env, BF16 autocast, eval/no-grad.
3. Generate an E1 cache with AA20 logits.
4. Validate:
   - finite E1 logits;
   - `teacher_logits_fp16.shape == (num_masked, 20)`;
   - every mask position maps to a query residue in the last E1 sequence;
   - manifest batch hash is stable;
   - retrieval hash is stable;
   - self hit is absent from homolog IDs;
   - context token cap is respected.
5. Extend PyTorch/JAX distill loss to AA20 teacher logits and run a 200-step smoke from the same
   E1 cache.

## Open Risks

- E1-600M is smaller than ESMC-6B but retrieval context can dominate memory and runtime. The
  first profiling variable is total E1 prompt tokens, not model weight size.
- The current ESMC-6B cache cannot be reused for E1 retrieval because it lacks per-segment source
  row IDs and cluster IDs.
- AA20 KL is the safest first objective. A full-vocab KL would force arbitrary mapping of
  non-shared specials and ambiguity tokens.
- Cluster-only retrieval has no rank score or identity filtering. It is enough for a pipeline
  pilot, but a real quality run should use a precomputed search adjacency with scores.
