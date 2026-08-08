# 300M MoE Student From ESMC-6B Distillation Notes

Date: 2026-06-30

Last touched: 2026-07-01 (implemented 300M MoE target and launched overnight run)

## Current Decision

Do not train a mixture of live 6B experts on this single GPU. Do not make the main experiment
"train several models and pool their logits." That is an ensemble workflow, not the requested
trainable MoE.

The revised target is:

- **Teacher:** frozen ESMC-6B, used only through existing cached masked-position logits.
- **Student:** one trainable ESMC-300M-style MoE model.
- **Main question:** can a sparse/conditional 300M MoE student beat the dense pretrained 300M
  distillation control at matched cached data, validation, and active compute?

Existing teacher cache inputs:

- train: `/home/cyrus/data/protein/distill/esmc6b/train-b12x250000-bert15-20260620/manifest.jsonl`
- val: `/home/cyrus/data/protein/distill/esmc6b/val-b12x4096-bert15-seed123-20260620/manifest.jsonl`
- init: `/home/cyrus/data/protein/checkpoints/esmc-300m-2024-12-jax.npz`

The ESMC-6B capacity script remains a diagnostic for live teacher inference/cache generation only.
It is not the training-capacity answer and should not be the overnight run for this question.

## Model Shape To Test First

Use a shared 300M transformer with MoE only in selected FFN blocks:

- shared input embedding, attention, layer norms, final norm, and MLM head;
- replace selected layer FFNs with `num_experts` parallel FFN experts;
- learned router per selected layer;
- top-1 first, top-2 only after top-1 is stable;
- experts initialized from the upstream 300M FFN weights plus small expert-specific perturbations;
- non-MoE layers loaded exactly from the upstream 300M checkpoint.

This is the first real MoE target because it changes the deployed model architecture while keeping
per-token attention cost close to dense 300M. Full independent 300M replicas are rejected for the
first pass because they mostly behave like an expensive ensemble and multiply attention cost.

## Initial MoE Configs

Started conservative:

- `moe_layers`: last 8 FFN layers first, then last 16 if stable.
- `num_experts`: 2 first; 4 only after memory and routing metrics look sane.
- `top_k`: 1 first.
- `router`: linear projection from hidden state to expert logits.
- `router_noise`: small training-only jitter during warmup.
- `load_balance_weight`: start low, e.g. `0.01`, because the primary objective remains distillation.
- `z_loss_weight`: optional, only if router logits explode.
- `expert_init`: copy upstream FFN weights into every expert, then perturb expert-specific FFN
  weights using the same fresh-init scaled rule already used for shrink-and-perturb.

Approximate parameter impact for ESMC-300M shape:

- FFN per layer is about 7.37M params.
- Expertizing all 30 FFNs adds about 221M params per additional expert.
- Expertizing only the last 8 FFNs adds about 59M params per additional expert.
- A 2-expert last-8-layer MoE is therefore a small step above dense 300M and is the correct smoke.
- The current target uses 4 experts across all 30 FFNs: 996,664,504 params total, which matches
  the requested ~1B-parameter 300M-derived MoE.

## 2026-07-01 Implementation / Stability Findings

Implemented MoE support in `tools/bench_jax_esmc.py`:

- `--moe_num_experts`, `--moe_top_k`, `--moe_routing`, `--moe_layers`;
- copied dense FFN weights into every expert, with optional fresh-init perturbation;
- sparse Switch-style top-1 capacity routing;
- soft routing for diagnostics;
- MoE router/load/drop metrics in dashboard-compatible `metrics.jsonl`;
- `--debug_grad_json` first-batch finite-gradient gate;
- validation early stopping via `--early_stop_patience_vals`.

Important stability result:

- Naive router auxiliary loss backpropagating into the full pretrained hidden state produced
  non-finite gradients, even for identical-expert soft MoE.
- Dense 300M gradients were finite.
- Disabling the aux loss made identical-expert MoE gradients finite.
- Final fix: router auxiliary losses train router weights from stopped hidden states by default
  (`moe_router_aux_backprop_hidden=false`). This keeps the load-balance signal local to the router.
- With that fix, the 4-expert all-FFN target passed first-batch gradient diagnostics:
  `/tmp/protein-lm-moe-smoke/esmc300m-moe-e4-all-switch-perturb-auxstop-grad-debug.json`
  reported `bad_leaves=0`, `nan_elems=0`, `inf_elems=0`.

## Literature Checkpoint

The current architecture is aligned with the sparse-upcycling literature:

- Sparse Upcycling (Komatsuzaki et al., 2022): initializes MoE layers from a dense checkpoint by
  copying attention, norms, embeddings, heads, and replacing selected MLPs with multiple expert
  copies plus a newly initialized router. It reports language and vision improvements over dense
  continuation with modest additional compute. URL: https://arxiv.org/abs/2212.05055
- Upcycling Large Language Models into Mixture of Experts (He et al., 2024/2025): studies
  billion-parameter LLM upcycling; reports that upcycling can beat continued dense training and
  that softmax-then-topK routing and higher-granularity MoEs can help. URL:
  https://arxiv.org/abs/2410.07524
- Drop-Upcycling (Nakamura et al., 2025): argues that pure copied-expert upcycling can learn
  slowly long-term and that partial reinitialization can improve expert specialization at large
  token budgets. URL: https://arxiv.org/abs/2502.19261
- OLMoE (Muennighoff et al., 2024), OpenMoE (Xue et al., 2024), and DeepSeekMoE (Dai et al.,
  2024) are useful next references for expert specialization, shared experts, and router behavior
  diagnostics once this top-1 baseline is complete. URLs: https://arxiv.org/abs/2409.02060,
  https://arxiv.org/abs/2402.01739, https://arxiv.org/abs/2401.06066

Implications for this repo:

- The copied-expert 4x all-FFN run is a legitimate first configuration.
- Our `moe_perturb_factor=0.01` is a mild partial reinitialization; future ablations should include
  stronger perturb/drop-upcycling variants if this run plateaus above dense continuation.
- Top-2 or softmax-then-topK routing is a literature-supported next routing ablation, but should
  wait until the current top-1 run establishes a stable baseline.
- Shared experts and finer-grained experts are plausible later changes, but not a reason to interrupt
  the active run while validation is still improving and token drops are near zero.

## Loss

Keep the established distillation objective:

```text
loss = hard_ce_weight * MLM_CE
     + distill_weight * T^2 * KL(student / T || cached_6B_teacher / T)
     + load_balance_weight * router_load_balance_loss
     + optional z_loss_weight * router_z_loss
```

Initial values:

- `hard_ce_weight=0.5`
- `distill_weight=1.0`
- `distill_temperature=2.0`
- `load_balance_weight=0.01`
- `z_loss_weight=0.0` unless router logits become unstable

Do not change loss weights until dense control and MoE smoke use the same cached batches and both
produce finite train/validation metrics.

## Required MoE Metrics

Dense distillation metrics must remain visible:

- `loss`
- `mlm_loss`
- `distill_kl`
- `distill_loss`
- validation equivalents
- `teacher_entropy`
- `student_entropy`

Add MoE-specific metrics:

- `router_entropy_mean`
- `router_entropy_min`
- `expert_load_frac` per expert, or at least min/max load fraction
- `expert_prob_frac` per expert, or at least min/max router probability mass
- `load_balance_loss`
- `router_z_loss` if enabled
- `tokens_dropped` and `capacity_factor` if using capacity-limited routing

Promotion requires non-collapsed usage. For 2 experts, neither expert should get below 20% of
routed tokens after warmup unless validation loss is clearly better and the imbalance is understood.

## Vocabulary Audit

The ESMC data path is vocabulary-aligned but not obviously "ideal" for every objective:

- repo tokenizer: 33 real ESMC sequence tokens, with standard amino acids at ids `[4, 24)`;
- JAX ESMC checkpoints and distillation caches use width-64 embedding/head/logits, matching the
  padded ESMC release shape;
- train/val ESMC-6B cache manifests report `vocab_size=64`;
- validation labels are effectively AA20: on the full 4096-batch val cache, targets appear in ids
  `4..23` plus only 343 `X` labels at id `24`; no labels appear in ids `29..63`;
- cached teacher logits put essentially all probability mass on valid sequence tokens:
  mean ESMC-6B mass on AA20 is `0.999813`, on AA25 is `0.999959`, and on real 33-token ESMC
  vocabulary is `1.0` within float precision;
- normalizing teacher CE over AA20 instead of full 64 changes the teacher CE on AA20 targets by
  only about `0.00015` nats on the val cache.

Implication: full-width 64 ESMC-to-ESMC distillation is aligned and the padded vocabulary is not a
credible explanation for the weak MoE gain. For biological reporting, still add AA20/AA25-renormalized
MLM CE and KL metrics so results are not obscured by special/padded-token columns.

## Router Caveat From First MoE Run

The first top-1 sparse MoE run should not be treated as a strong negative result for MoE capacity.
Router metrics stayed almost perfectly uniform (`val_router_entropy ~= 1.385`, close to `ln(4)`) and
the implementation's hard top-1 dispatch path uses the selected one-hot dispatch directly. That
preserves the copied dense function, but it means the main MLM/distillation loss has little or no
differentiable path to train the router; the router mostly sees the load-balance auxiliary loss.

Next MoE ablations should therefore focus on router learning before adding parameters:

- soft-routing diagnostic for a short run, to confirm expert perturbations can specialize when the
  router gets task gradients;
- top-2 or softmax-then-topK routing with combine weights, preferably initialized to preserve the
  copied dense function as much as possible;
- straight-through or ratio-scaled router-gradient variants only as explicit ablations, with a
  first-batch gradient gate and matched validation;
- expert-specific usage and loss diagnostics, not just load min/max.

## Learning-Rate Audit

The `1e-5` LR used for the first all-FFN MoE run was a reasonable conservative reuse from dense
300M ESMC-6B distillation, but it was not proven ideal for the MoE target.

Evidence supporting `1e-5` for dense 300M:

- prior val64 300M dense LR finder, `combine=1`, `steps=1500`, same upstream ESMC-300M init:
  - `1e-6`: final `val_loss=1.6630`;
  - `3e-6`: final `val_loss=1.6491`;
  - `1e-5`: final `val_loss=1.6412`;
  - `3e-5`: final `val_loss=1.7024`;
  - `6e-5`: final `val_loss=1.8530`.
- prior batch sweep also favored the fixed `1e-5`, `combine=1` setting over larger effective
  batches/sqrt-scaled candidates for that dense setup.

Caveats for MoE:

- the all-FFN 4-expert MoE changed the parameterization and added copied-but-perturbed experts plus
  a newly initialized router, so the dense LR sweep does not settle the MoE LR;
- a single global LR may be the wrong knob: copied backbone, copied experts, perturb-only expert
  deltas, and router likely want different rates;
- the run reached `1e-5` around step 500 and stayed stable, so there is no evidence that `1e-5` was
  too high; the slow continued improvement through step 2100 leaves open that it was too low or
  simply undertrained;
- because the current hard top-1 router likely receives little task-gradient signal, LR tuning
  alone may not reveal the expected MoE capacity gain until the routing path is fixed or ablated.

Next LR experiments should be exact-target MoE smokes, not dense extrapolations:

- short val64 sweeps at `3e-6`, `1e-5`, `2e-5`, `3e-5` after the router-gradient issue is addressed;
- optionally separate LR multipliers for router and expert-only parameters;
- keep `combine=1`, same manifests, same init, same early-stop/validation slice, and promote only
  if validation total, MLM CE, and KL are all finite and improving.

## Cluster-Guided Router Plan

Biology gives a natural supervision signal for MoE routing: homologous sequences already sit in a
cluster/tree-like structure. The current ESMC-6B cache was generated with the clustered loader, but
the cache only stores local packed `seq_id`, not the global UniRef cluster id or sequence-row id.
So the first implementation task is metadata plumbing, not another blind MoE launch.

Implementation plan:

1. Extend the packed/clustered loaders to optionally emit per-segment metadata:
   - source sequence row id;
   - source cluster id;
   - a token-aligned `cluster_id` array with `-1` on padding.
2. Add a cache annotation tool that replays the original clustered loader config from the manifest,
   verifies every reconstructed batch hash against the existing cache, and writes cluster sidecar
   shards. If any hash mismatches, stop rather than silently attaching wrong clusters. This avoids
   recomputing ESMC-6B teacher logits.
3. Build `cluster_to_expert` mappings:
   - balanced random/hash assignment as a control;
   - biology-aware cluster grouping from cluster-level features or pretrained pooled embeddings;
   - optionally hierarchical/taxonomic grouping if reliable metadata is available.
4. Add router training modes:
   - `cluster_oracle`: dispatch by `cluster_to_expert` to prove experts can specialize;
   - `cluster_supervised`: learned router receives CE to the cluster target while dispatch remains
     stable;
   - `cluster_anneal`: start with oracle/supervised routing and gradually hand control to learned
     top-k routing.
5. Add a cluster-interleaved expert warmup curriculum:
   - build batches that are cluster-homogeneous, or at least dominated by one cluster/family;
   - assign each cluster/family to a target expert, using balanced random assignment as a control
     and biology-aware assignment as the main condition;
   - during warmup, dispatch the batch's masked tokens to the assigned expert and update that expert
     strongly while updating the shared backbone/head with a smaller LR or keeping them frozen;
   - train the router in parallel with supervised CE to predict the assigned expert from hidden
     states, but do not let it control dispatch until its accuracy/entropy is sane;
   - anneal from oracle dispatch to learned routing by mixing oracle and router gates, increasing
     router responsibility over validation-gated intervals.
6. Consider separate router pretraining:
   - train a separate sequence classifier from pretrained/frozen ESMC representations to predict
     the assigned expert or coarse cluster group;
   - avoid predicting millions of raw cluster IDs directly for the first pass; map clusters to a
     small balanced set of expert targets or learned superclusters;
   - use the trained classifier as a teacher for the in-model router, or initialize the in-model
     router from it, so final inference does not require a second full model pass;
   - compare a full-copy router, a frozen-feature classifier, and an in-model lightweight router
     on routing accuracy, compute overhead, and downstream validation loss.
7. Extend from sequence-level to token/domain-level routing only after the sequence router works:
   - sequence-level routing is the clean first target because UniRef/homology clusters label whole
     sequences/families;
   - token-level routing could discover multi-domain proteins or local motifs, but it needs weaker
     supervision, such as domain annotations, segment-level pooled labels, or self-training from a
     stable sequence router;
   - a practical curriculum is: oracle sequence expert -> learned sequence expert -> mixed
     sequence/token routing -> token-level top-k routing with regularizers that keep related
     domains/families coherent;
   - diagnostics must check whether token routes align with known domains or simply fragment
     sequences arbitrarily.
8. Sequence-to-token routing transition:
   - implement the router as a token-level classifier from per-token hidden states, but initially
     train it with the same sequence-level expert label broadcast to every real token;
   - add a sequence-consistency penalty early, such as KL from each token route to the pooled
     sequence route, low route-entropy within a segment, or a small total-variation penalty across
     neighboring positions;
   - during warmup, dispatch all tokens in a sequence/packed segment to the oracle sequence expert,
     while the token router learns to reproduce that constant route;
   - during handoff, mix oracle sequence gates with token-router gates:
     `gate = alpha * sequence_oracle + (1 - alpha) * token_router`, annealing `alpha` down only
     when validation and route diagnostics remain sane;
   - after experts have specialized, allow controlled token-level variation by weakening the
     sequence-consistency penalty and/or adding a small token-route diversity objective;
   - for mixed-domain or mixed-cluster batches, use consistency within known packed segments and
     let different segments in the same batch carry different oracle labels; this gives the router
     examples where one batch contains multiple labels without forcing arbitrary within-sequence
     fragmentation.
9. Add diagnostics:
   - router task-gradient norm vs aux/supervised-gradient norm;
   - route/cluster mutual information;
   - per-expert load, CE, KL, target distribution, and cluster-family coverage;
   - held-out-cluster validation, not only held-out-sequence validation.

Key caveat: a permanent oracle cluster router only helps if inference can also assign a query to a
cluster. For a standalone model, cluster labels should be used as training supervision/initialization,
then the learned router should route from sequence hidden states. Use held-out clusters to make sure
the router learns transferable biological structure rather than memorizing train families.

## Controls

Every MoE result must compare to:

1. Dense pretrained ESMC-300M distillation control.
2. Dense control with identical train/val manifests, combine/split settings, precision, optimizer,
   LR schedule, and init checkpoint.
3. Optional parameter-control later: widened dense FFN or 600M ESMC if we need to separate "more
   parameters" from "conditional routing."

The first comparison is not against an offline logit pool. The deployed candidate is the MoE model.

## Smoke Gate Before Overnight

Run no overnight training until these pass:

1. `bench_jax_esmc.py` supports the MoE arguments and writes MoE metrics to dashboard-compatible
   `metrics.jsonl`.
2. Dense 300M control smoke passes on the exact cached train/val manifests.
3. MoE smoke passes with:
   - `num_experts=2`
   - `moe_layers=last8`
   - `top_k=1`
   - `combine=1` initially
   - `val_batches>=64` before ranking
4. First batch hash matches the dense control.
5. Train and validation loss, MLM CE, KL, and router metrics are finite.
6. Validation KL does not worsen for two consecutive checks after warmup.
7. Expert load does not collapse immediately.

## Cluster-Oracle Implementation Status - 2026-07-01

Implemented the first reusable cluster-guided path without regenerating ESMC-6B logits:

- `tools/annotate_distill_clusters.py` replays the clustered loader config stored in a distillation
  manifest, verifies reconstructed batch hashes, and writes sidecar shards containing
  `segment_count`, `segment_cluster_id`, and `segment_row_id`.
- `src/distill.py` can load those sidecars through `DistillCacheReader`, and preserves the metadata
  through split/combine cache batching.
- `tools/bench_jax_esmc.py` accepts train/validation sidecar roots and supports
  `--moe_cluster_routing oracle_token`, which maps source cluster IDs to experts with a deterministic
  hash and dispatches tokens/segments to those oracle experts during sparse top-1 routing.
- Router supervision is logged as `moe_router_ce`, `moe_router_acc`,
  `moe_cluster_oracle_frac`, `moe_cluster_target_min`, and `moe_cluster_target_max`, with validation
  equivalents.
- `scripts/run_jax_300m_moe_cluster_oracle_smoke_20260701.sh` builds limited smoke sidecars and runs
  a short 300M cluster-oracle MoE smoke.

Smoke result:

- run id: `smoke-300m-moe-cluster-oracle-e2-20260701-092811`
- sidecars: `runs_smoke/cluster_sidecars/20260701-092811/{train,val}`
- model: ESMC-300M init, 2 experts, last 8 FFN layers, `switch_top1`,
  `moe_capacity_factor=2.0`, `moe_cluster_router_ce_weight=0.1`
- status: passed functional gate; finite loss, finite validation, no bad gradients in a separate
  tiny debug pass, no token drops in the 300M smoke
- final smoke metrics at step 4: `val_loss=2.08598`, `val_mlm_loss=1.74044`,
  `val_distill_kl=0.28658`, `val_moe_router_ce=0.69463`,
  `val_moe_router_acc=0.48478`, `val_moe_cluster_oracle_frac=0.74459`,
  `val_moe_tokens_dropped_frac=0.0`

Interpretation: this verifies the plumbing, not quality. The router is still effectively random
after four steps, which is expected. The next gate is a longer LR/router-supervision smoke with
full train/val sidecars and enough validation batches to rank the condition.

### Full Sidecars And Val64 Smoke - 2026-07-01

Full persistent cluster sidecars were generated and hash-verified against the existing ESMC-6B
distillation cache:

- train sidecar:
  `/home/cyrus/data/protein/distill/esmc6b/train-b12x250000-bert15-20260620-cluster-sidecar`
  (`250000/250000` batches verified, about 31 MB)
- validation sidecar:
  `/home/cyrus/data/protein/distill/esmc6b/val-b12x4096-bert15-seed123-20260620-cluster-sidecar`
  (`4096/4096` batches verified, about 524 KB)

Val64 gate smoke:

- run id: `smoke-300m-moe-cluster-oracle-e2-val64-lr1e5-20260701-0948`
- setup: ESMC-300M init, 2 experts, last 8 FFN layers, `switch_top1`,
  `moe_capacity_factor=2.0`, `moe_cluster_router_ce_weight=0.1`, `val_batches=64`,
  `val_every=50`, 100 optimizer steps
- result: passed stability gate; validation total loss and KL improved over the three validation
  points and no tokens were dropped
- validation progression:
  - step 1: `val_loss=1.86635`, `val_mlm_loss=1.81123`, `val_distill_kl=0.22286`
  - step 50: `val_loss=1.85918`, `val_mlm_loss=1.81056`, `val_distill_kl=0.22114`
  - step 100: `val_loss=1.84200`, `val_mlm_loss=1.80896`, `val_distill_kl=0.21705`
- router diagnostics: validation router CE stayed near random two-way routing
  (`val_moe_router_ce ~= 0.693`, `val_moe_router_acc ~= 0.507`), so this short smoke confirms
  oracle-dispatch stability but does not prove the learned router is training quickly enough.

Decision: keep the sidecar/per-token oracle dispatch path for the next experiment and do not
regenerate ESMC-6B teacher logits yet. It is cheaper and already gives exact cluster labels for the
existing cache. If stricter expert-cycling warmup is needed, first build an index over the existing
cached rows by dominant oracle expert or cluster group and interleave from that index; only regenerate
teacher logits if cached-row bucketing cannot provide enough balanced, homogeneous batches.

### K-mer LSH Cluster-to-Expert Map - 2026-07-01

Implemented the cheap non-neural cluster grouping path in
`tools/build_kmer_cluster_expert_map.py`.

Method:

- collect cluster IDs and representative sequence rows from the full train+val sidecars;
- compute a stable k-mer minimizer bucket for one representative sequence per cluster;
- use 4096 microclusters as the locality-sensitive grouping layer;
- greedily assign microclusters to experts to balance total sequence-token weight.

Generated map:

- path:
  `/home/cyrus/data/protein/distill/esmc6b/cluster-maps/kmer-minimizer-e2-m4096-k5-trainval-20260701.npz`
- clusters covered: `475988`
- microclusters used: `4096/4096`
- expert cluster counts: `237731`, `238257`
- expert segment counts: `2058142`, `2061356`
- expert token weights: `634791177`, `634790547`

Val64 smoke using this map:

- run id: `smoke-300m-moe-cluster-kmer-e2-val64-lr1e5-20260701`
- identical setup to the random-hash val64 smoke except `--moe_cluster_map_npz` points at the k-mer
  map above
- step 100: `val_loss=1.84151`, `val_mlm_loss=1.80866`, `val_distill_kl=0.21697`,
  `val_moe_router_ce=0.69288`, `val_moe_router_acc=0.50735`,
  `val_moe_tokens_dropped_frac=0.0`

Comparison to random hash control at step 100:

- hash: `val_loss=1.84200`, `val_distill_kl=0.21705`
- k-mer: `val_loss=1.84151`, `val_distill_kl=0.21697`

Interpretation: k-mer grouping is at least stable and very slightly better than the random hash
control in this 100-step smoke, but the delta is small. Router CE/accuracy remain near random, so
the grouping signal is not yet being learned by the router on this timescale. The next meaningful
test should either run longer with this map or add separate router optimization/stronger router CE;
the k-mer map itself is cheap enough to keep as the main non-neural grouping baseline.

Production-style k-mer training launch:

- run id: `moe-300m-e2-last8-cluster-kmer-esmc6b-20260701-1040`
- launcher: `scripts/run_jax_300m_moe_cluster_kmer_target_20260701.sh`
- setup: ESMC-300M init, 2 k-mer grouped experts, last 8 FFN layers, `switch_top1`,
  `moe_capacity_factor=2.0`, `moe_cluster_router_ce_weight=0.1`, `val_batches=64`,
  `val_every=250`, `time_limit_s=28800`, early stopping on `val_loss`
- first validation at step 1: `val_loss=1.86632`, `val_distill_kl=0.22284`
- second validation at step 250: `val_loss=1.80655`, `val_distill_kl=0.20808`,
  `val_moe_tokens_dropped_frac=0.0`
- launch health: healthy after first validation and continued through normal stepping.

## Overnight Candidate

Promoted after the smoke gate:

- dense control: pretrained 300M, same cache, same LR schedule;
- MoE run: 4 experts, all FFNs, top-1, copied+perturbed expert init;
- `val_batches=64`;
- early stop on validation total loss after warmup:
  `patience=5`, `min_delta=0.001`, `warmup_steps=500`;
- log every 50-100 steps;
- checkpoint every validation interval.

Completed overnight candidate run:

- run id: `moe-300m-e4-allffn-top1-esmc6b-20260701-auxstop-overnight-long-0115`
- dashboard: `http://localhost:8090/distill` (auto-selects the newest production distillation run;
  choose the run id in the selector if needed)
- params: 996,664,504
- first batch: `40af42be5979870d`
- first validation: step 1 `val_loss=1.850905`
- stop reason: early stop at step 2100 after five validation events without a `0.001`
  improvement by the configured criterion
- final / raw-best validation: step 2100 `val_loss=1.704815`, `val_mlm_loss=1.795271`,
  `val_distill_kl=0.201795`
- note: the early-stop bookkeeping best stayed at step 1600 (`val_loss=1.705759`) because later
  raw improvements were smaller than `min_delta=0.001`; for result comparison, use the raw minimum
  at step 2100
- follow-up launcher default: reduce future target-run `min_delta` to `0.0002`; `0.001` was too
  coarse for this val64 slice because the raw validation loss kept improving in sub-0.001 steps
- throughput: 10,479,787 tokens in 782.9s after compile, 13,386 tok/s, 372.8 ms/step
- router at step 2100: val load min/max `0.2389/0.2613`, val drop rate `0.0000008`
- comparison state: clearly better than the exact dense pretrained 300M baseline
  (`val_loss=1.7961`) and now better than the completed short capped run's best
  (`val_loss=1.707584`)
- checkpoint: `runs/moe-300m-e4-allffn-top1-esmc6b-20260701-auxstop-overnight-long-0115/latest.npz`

Completed short capped target run:

- run id: `moe-300m-e4-allffn-top1-esmc6b-20260701-auxstop-overnight-0045`
- cap: 1500 steps, 7.49M real tokens, completed in 559s after compile
- best validation: step 1400 `val_loss=1.707584`, `val_mlm_loss=1.800851`,
  `val_distill_kl=0.201789`
- final validation: step 1500 `val_loss=1.708454`, `val_mlm_loss=1.799576`,
  `val_distill_kl=0.202166`
- exact dense pretrained 300M baseline on same val64 slice:
  `val_loss=1.7961`, `val_mlm_loss=1.8211`, `val_distill_kl=0.2214`

The overnight result should answer:

- Does the 300M MoE improve `val_mlm_loss` or `val_loss` over dense 300M?
- Is any gain larger than validation noise?
- Are both experts used?
- Is the gain worth the added parameters and step time?

## Rejected / Deferred Paths

- Live 6B expert MoE training: rejected for one GPU.
- `1,2,4,6,8,10,12` live 6B expert forward sweep as the overnight run: rejected for this question.
- Training many full 300M models and pooling logits: deferred as an ensemble baseline, not the main
  MoE experiment.
- Full 300M replicated experts with a router: deferred; too close to ensemble behavior and too
  expensive for the first implementation.
- Top-2 routing: deferred until top-1 all-FFN MoE has enough validation history.
- Live 6B MoE variants remain rejected for this single-GPU training setup.

## Implementation Tasks

1. Add MoE flags to `tools/bench_jax_esmc.py`:
   - `--moe_num_experts`
   - `--moe_top_k`
   - `--moe_layers`
   - `--moe_perturb_factor`
   - `--moe_load_balance_weight`
   - `--moe_router_noise`
2. Extend parameter init/load:
   - load dense 300M checkpoint;
   - for selected MoE layers, clone dense `ffn1_w` and `ffn2_w` into each expert;
   - apply small expert-specific perturbation to expert FFN weights only.
3. Extend forward pass:
   - normal attention path unchanged;
   - selected FFN blocks use router + expert FFNs;
   - start with top-1 routing and no token dropping.
4. Extend loss/metrics:
   - add load-balance loss;
   - add router usage metrics;
   - keep distillation metrics unchanged.
5. Add a small script for the smoke:
   - dense control first;
   - MoE last-8 E2 top-1 second;
   - write to `runs_lrfinder/` or `runs_smoke/`, not main `runs/`.

## Decision Rule

Continue the MoE line only if the 4-expert all-FFN run beats dense 300M on matched validation by
at least about `0.005` MLM CE or total loss, with `val_batches>=64`, finite KL, and non-collapsed
expert usage. If it cannot beat dense 300M under those conditions, the next better question is
probably quantization, better 6B teacher cache quality, or a more standard top-2 router rather than
simply adding more experts.

## Cluster-Specialization Warmup, 2026-07-01

Rationale after the first k-mer oracle run:

- `moe-300m-e2-last8-cluster-kmer-esmc6b-20260701-1040` was stable but plateaued at
  `val_loss=1.765914` with router accuracy near chance.
- Likely issue: the shared pretrained backbone and head remained trainable, so the model could
  absorb the distillation signal without forcing the expert FFNs to specialize.
- Next test: keep oracle cluster dispatch, freeze everything except selected MoE expert/router
  parameters, and let the expert FFNs diverge under the k-mer cluster assignment.

Implementation changes:

- `tools/bench_jax_esmc.py` now supports `--trainable_scope {all,moe,moe_experts,moe_router}`.
  The optimizer skips frozen parameters entirely, including AdamW weight decay, so frozen shared
  weights do not drift during warmup.
- The gradient-debug path masks frozen gradients before reporting norms.
- `--init_checkpoint_format {auto,dense,moe}` supports staged runs:
  - dense upstream checkpoints load before MoE expansion;
  - warmed MoE checkpoints load after MoE expansion for later joint fine-tuning.
- New launchers:
  - `scripts/run_jax_300m_moe_cluster_kmer_specialize_smoke_20260701.sh`
  - `scripts/run_jax_300m_moe_cluster_kmer_specialize_target_20260701.sh`

Smoke gates on the exact full sidecars and k-mer map:

- trainable scope: `moe`
- trainable parameters: `117,980,176 / 391,994,960`
- 2 experts, last 8 FFNs, oracle token dispatch, k-mer minimizer map
- `val_batches=64`, no token drops in either smoke

LR probe results at step 250:

- `smoke-300m-e2-last8-cluster-kmer-specialize-moe-lr1e5-20260701`:
  `val_loss=1.822624`, `val_mlm_loss=1.809278`, `val_distill_kl=0.212169`
- `smoke-300m-e2-last8-cluster-kmer-specialize-moe-lr3e5-20260701`:
  `val_loss=1.807685`, `val_mlm_loss=1.809568`, `val_distill_kl=0.208395`

Decision: use `lr=3e-5` for the MoE-only warmup. It is finite and materially better than `1e-5`
over the short probe, while keeping validation token drops at zero.

Active target run:

- run id: `moe-300m-e2-last8-cluster-kmer-specialize-moe-lr3e5-20260701-1352`
- launcher: `scripts/run_jax_300m_moe_cluster_kmer_specialize_target_20260701.sh`
- dashboard: `http://localhost:8090/distill`
- PID at launch: `1830554`
- config: `lr=3e-5`, `trainable_scope=moe`, `val_every=250`, `val_batches=64`,
  `early_stop_patience=8`, `early_stop_min_delta=0.0002`, `time_limit_s=14400`
- first validation:
  - step 1 `val_loss=1.866514`, `val_mlm_loss=1.811437`, `val_distill_kl=0.222876`
  - step 250 `val_loss=1.807933`, `val_mlm_loss=1.809828`, `val_distill_kl=0.208424`
  - step 500 `val_loss=1.789131`, `val_mlm_loss=1.804117`, `val_distill_kl=0.204445`
  - step 750 `val_loss=1.781408`, `val_mlm_loss=1.800085`, `val_distill_kl=0.203023`
  - step 1000 `val_loss=1.776065`, `val_mlm_loss=1.796211`, `val_distill_kl=0.202203`
- target warmup passed launch gates: finite losses, validation KL decreasing, no MoE token drops,
  expected first-batch hash matched, throughput/VRAM plausible.

What this run answers:

- Can forced oracle cluster dispatch plus frozen shared weights produce useful expert adaptation?
- Does an expert-only warmup reach or beat the previous all-trainable k-mer best
  (`val_loss=1.765914`) before it plateaus?
- After the expert warmup, does reloading the MoE checkpoint with `--init_checkpoint_format moe`
  and switching `--trainable_scope all` give a better joint fine-tuning start than direct
  all-trainable MoE?

Completed side result:

- The MoE-only warmup ended by early stop at step 5750.
- Best early-stop-tracked value was `val_loss=1.761038`; final logged validation was
  step 5750 `val_loss=1.764457`, `val_mlm_loss=1.770258`, `val_distill_kl=0.202521`.
- This is useful but not the intended independent-specialist proof of concept.

## Independent Dense Specialist Slices, 2026-07-01

Corrected proof-of-concept:

- Keep using the ESMC-6B distillation cache for efficiency.
- Train independent dense 300M specialists, one per cluster-map group.
- For each specialist, filter the distillation loss to masked positions whose source cluster maps
  to that group.
- Evaluate against the unmodified pretrained 300M on the same held-out filtered slice.
- Routing is deferred; first prove that a specialist improves its own slice.

Implementation:

- `tools/bench_jax_esmc.py` now supports:
  - `--distill_filter_cluster_map_npz`
  - `--distill_filter_expert_id`
- The filter uses the existing cluster sidecar arrays plus the k-mer cluster map.
- For each raw cached batch, it keeps only masked positions assigned to the selected group,
  compacts `mask_positions` and `teacher_logits_fp16`, sets unselected labels to `-100`, and skips
  raw batches with zero selected masked tokens. This prevents AdamW weight decay from running on
  zero-loss specialist steps.
- New launchers:
  - `scripts/eval_jax_300m_dense_specialist_slice_20260701.sh`
  - `scripts/run_jax_300m_dense_specialist_slice_smoke_20260701.sh`
  - `scripts/run_jax_300m_dense_specialist_slice_target_20260701.sh`

Pretrained dense 300M matched baselines, `eval_baseline_batches=256`:

- slice 0:
  `loss=1.780818`, `mlm_loss=1.753894`, `distill_kl=0.225968`, `masked_tokens=110873`
- slice 1:
  `loss=1.695929`, `mlm_loss=1.716851`, `distill_kl=0.209376`, `masked_tokens=110852`

Slice-0 smoke:

- run id: `smoke-300m-dense-specialist-slice-e0-lr1e5-20260701`
- config: dense 300M from upstream checkpoint, no MoE, `lr=1e-5`, filtered slice 0,
  `val_batches=64`
- validation:
  - step 1 `val_loss=1.735927`, `val_mlm_loss=1.756887`, `val_distill_kl=0.214371`
  - step 250 `val_loss=1.673909`, `val_mlm_loss=1.758494`, `val_distill_kl=0.198666`

Slice-0 target:

- run id: `dense-300m-specialist-slice-e0-lr1e5-esmc6b-20260701-2225`
- dashboard: `http://localhost:8090/distill`
- config: dense 300M from upstream checkpoint, filtered slice 0, `lr=1e-5`,
  `val_every=250`, `val_batches=64`, `early_stop_patience=8`,
  `early_stop_min_delta=0.0002`, `time_limit_s=14400`
- ended by early stop at step 4750.
- best validation was step 2750:
  `val_loss=1.646580`, `val_mlm_loss=1.742079`, `val_distill_kl=0.193885`.
- final logged validation was step 4750:
  `val_loss=1.649855`, `val_mlm_loss=1.737625`, `val_distill_kl=0.195261`.
- selected validation history:
  - step 1 `val_loss=1.735927`, `val_mlm_loss=1.756887`, `val_distill_kl=0.214371`
  - step 250 `val_loss=1.674047`, `val_mlm_loss=1.757753`, `val_distill_kl=0.198793`
  - step 500 `val_loss=1.662157`, `val_mlm_loss=1.753975`, `val_distill_kl=0.196292`
  - step 1500 `val_loss=1.651630`, `val_mlm_loss=1.746265`, `val_distill_kl=0.194464`
  - step 2750 `val_loss=1.646580`, `val_mlm_loss=1.742079`, `val_distill_kl=0.193885`
  - step 4750 `val_loss=1.649855`, `val_mlm_loss=1.737625`, `val_distill_kl=0.195261`

Next:

- Replace the k-mer split with a train-fitted embedding cluster map before using held-out loss to
  judge specialist routing.
- Then run matched baselines and specialists for the embedding-derived slices.

## Embedding-Derived Cluster Map, 2026-07-01

Reason for the pivot:

- The k-mer split was useful as a cheap proof of concept, but held-out evaluation needs a
  clustering rule fitted only from training data and applied unchanged to validation clusters.
- The new path embeds representative sequences from each sidecar source cluster using the upstream
  ESMC-300M checkpoint, fits spherical minibatch k-means on train representatives only, then assigns
  validation representatives to the nearest train-fitted centroid.
- Centroids are greedily packed into the requested number of experts by train token weight, so the
  training slices are balanced without using validation loss or validation weights.

Implementation:

- representative collector:
  `tools/collect_distill_cluster_representatives.py`
- embedding export mode:
  `tools/bench_jax_esmc.py --embed_reps_npz ... --embed_out_npz ...`
- embedding cluster map builder:
  `tools/build_embedding_cluster_expert_map.py`
- full pipeline launcher:
  `scripts/build_embedding_cluster_map_300m_20260701.sh`

Smoke result:

- smoke command used `EMBED_CLUSTER_LIMIT_CLUSTERS=256`, `NUM_CENTROIDS=8`, `EPOCHS=2`.
- It produced a valid map at
  `/tmp/protein-lm-embedding-cluster-smoke/embedding-300m-e2-c8-limit256.npz`.
- Train token weights were balanced across two experts:
  `[327387, 328002]`.
- Validation token weights under the train-fitted assignment were:
  `[328299, 302689]`.

Full build:

- launched in detached screen as `embed_cluster_300m_20260701`.
- log:
  `logs/build_embedding_cluster_map_300m_20260701.log`
- output directory:
  `/home/cyrus/data/protein/distill/esmc6b/cluster-maps/embedding-300m-20260701`
- train representative clusters: `468868`
- validation representative clusters: `8285`
- target map:
  `/home/cyrus/data/protein/distill/esmc6b/cluster-maps/embedding-300m-20260701/embedding-300m-e2-c128.npz`
- configuration: upstream ESMC-300M mean-residue embeddings, `num_experts=2`,
  `num_centroids=128`, `kmeans_epochs=8`.
- completed successfully.
- output sizes:
  - train embeddings: `873M`
  - validation embeddings: `16M`
  - cluster map: `20M`
- train cluster/token balance:
  - expert 0: `230885` clusters, `624591771` tokens
  - expert 1: `237983` clusters, `624492075` tokens
- held-out validation assignment under train-fitted centroids:
  - expert 0: `4123` clusters, `10458348` tokens
  - expert 1: `4162` clusters, `10039530` tokens

Pretrained dense 300M matched baselines on embedding-derived slices, `eval_baseline_batches=256`:

- embedding slice 0:
  `loss=1.707487`, `mlm_loss=1.722676`, `distill_kl=0.211537`,
  `distill_loss=0.846149`, `masked_tokens=111045`
- embedding slice 1:
  `loss=1.780291`, `mlm_loss=1.751830`, `distill_kl=0.226094`,
  `distill_loss=0.904376`, `masked_tokens=113219`

Immediate interpretation:

- The train token split is balanced, but the held-out loss is asymmetric: embedding slice 1 is
  harder for the pretrained 300M than slice 0.
- This is a better test bed for specialists than the k-mer split because the validation assignment
  is out-of-sample with respect to centroid fitting.

Embedding-slice specialist smokes, dense 300M, `lr=1e-5`, `steps=250`, `val_batches=64`:

- slice 0 run id: `smoke-300m-dense-specialist-embed-e0-lr1e5-20260701`
  - step 1: `val_loss=1.738650`, `val_mlm_loss=1.835905`, `val_distill_kl=0.205174`
  - step 250: `val_loss=1.683082`, `val_mlm_loss=1.836455`, `val_distill_kl=0.191214`
- slice 1 run id: `smoke-300m-dense-specialist-embed-e1-lr1e5-20260701`
  - step 1: `val_loss=1.846620`, `val_mlm_loss=1.757766`, `val_distill_kl=0.241934`
  - step 250: `val_loss=1.786781`, `val_mlm_loss=1.755088`, `val_distill_kl=0.227309`

Embedding-slice target:

- launched slice 0 target first because its smoke was clearly improving and already below the
  matched 256-batch baseline estimate.
- run id: `dense-300m-specialist-embed-e0-lr1e5-esmc6b-20260701`
- PID at launch: `1895353`
- dashboard: `http://localhost:8090/distill`
- config: dense 300M from upstream checkpoint, embedding cluster map, expert 0,
  `lr=1e-5`, `val_every=250`, `val_batches=64`, `early_stop_patience=8`,
  `early_stop_min_delta=0.0002`, `early_stop_warmup_steps=1000`,
  `time_limit_s=14400`.
- initial target validation at step 250:
  `val_loss=1.683796`, `val_mlm_loss=1.836455`, `val_distill_kl=0.191392`.
- step 500 validation:
  `val_loss=1.669672`, `val_mlm_loss=1.835132`, `val_distill_kl=0.188027`.
- completed by early stop at step 9250:
  `val_loss=1.658267`, `val_mlm_loss=1.812788`, `val_distill_kl=0.187968`.
- best validation was step 7250:
  `val_loss=1.651312`, `val_mlm_loss=1.812451`, `val_distill_kl=0.186272`.
- trajectory: strong early improvement through step 1500, slow improvement until step 7250, then
  plateau/regression for eight validation events.

## Cluster Loss Distribution Diagnostic, 2026-07-02

Question:

- Did the slice-0 specialist mostly help a small set of hard clusters, and are there clusters or
  centroids that look like candidates for an extra expert?

Artifacts:

- upstream full-val cluster loss:
  `logs/cluster-loss-upstream-300m-val4096-embedding-map-20260702.npz`
- final slice-0 specialist full-val cluster loss:
  `logs/cluster-loss-specialist-e0-final-val4096-embedding-map-20260702.npz`
- comparison report:
  `reports/cluster-loss-specialist-e0-comparison-20260702.md`
- comparison JSON:
  `logs/cluster-loss-specialist-e0-comparison-20260702.json`

Setup:

- Both evaluations use all `4096` validation cache batches and identical source-cluster support:
  `8285` source clusters and `3054171` masked tokens.
- The specialist checkpoint is the final early-stopped checkpoint, not the best step-7250
  checkpoint, because the launcher overwrote `latest.npz`.

Global result:

- upstream: `loss=1.730652`, `mlm_loss=1.732446`, `distill_kl=0.216107`
- specialist-final: `loss=1.641337`, `mlm_loss=1.704445`, `distill_kl=0.197279`
- full-val gain: `0.089315`

By embedding expert assignment:

- expert 0 assignment: `4111` clusters, `1553641` masked tokens,
  upstream `1.723965`, specialist `1.633007`, gain `0.090958`
- expert 1 assignment: `4174` clusters, `1500530` masked tokens,
  upstream `1.737576`, specialist `1.649963`, gain `0.087613`

Interpretation:

- The trained slice-0 specialist improved both embedding assignments, not only expert 0. That means
  the current gain is at least partly general continued distillation/adaptation, not clean evidence
  of narrow expert specialization.
- Gain is broad rather than dominated by one centroid:
  top 1 centroid accounts for `2.48%` of positive centroid gain mass, top 5 for `9.83%`, top 10 for
  `17.31%`, and top 20 for `29.81%`.
- Residual hard mass is more useful for deciding where to add capacity. Highest residual centroids
  after the specialist are:
  - centroid `20` expert `1`: specialist loss `2.359966`, residual mass `32722.8`
  - centroid `42` expert `0`: specialist loss `2.362514`, residual mass `29501.9`
  - centroid `59` expert `1`: specialist loss `2.556047`, residual mass `26263.1`
  - centroid `119` expert `1`: specialist loss `2.331670`, residual mass `23210.4`
  - centroid `44` expert `0`: specialist loss `2.339817`, residual mass `19270.4`

Next experimental implication:

- Before adding a generic third expert, test a targeted hard-centroid specialist using residual
  centroids such as `{20, 42, 59, 119, 44, 51, 67, 100, 117, 48}` as the positive slice.
- Also train the missing embedding-slice-1 target, because the current slice-0 target generalized
  surprisingly well to expert-1-assigned validation clusters.

## Embedding Slice-1 Overnight Target, 2026-07-02

Launch:

- run id: `dense-300m-specialist-embed-e1-lr1e5-noearlystop-20260702`
- PID at launch: `1913966`
- dashboard: `http://localhost:8090/distill`
- config: dense 300M from upstream checkpoint, embedding cluster map, expert 1,
  `lr=1e-5`, `val_every=250`, `val_batches=64`, `early_stop_patience=0`,
  `steps=250000`, `time_limit_s=43200`.
- purpose: push the hard embedding slice without early stopping to see whether it continues
  improving beyond the normal plateau point.

Initial health check:

- step 250:
  `val_loss=1.786399`, `val_mlm_loss=1.755120`, `val_distill_kl=0.227210`
- This matches the prior slice-1 smoke trajectory and is finite, so the run is healthy at launch.

Final result:

- completed `250000` steps in about `11.9h`, reaching cache epoch `1` at roughly step `212000`.
- best validation was very early:
  step `3750`, `val_loss=1.737804`, `val_mlm_loss=1.728734`,
  `val_distill_kl=0.218359`.
- final validation was worse:
  step `250000`, `val_loss=1.793794`, `val_mlm_loss=1.742275`,
  `val_distill_kl=0.230664`.
- interpretation: the run got worse before completing the first cache epoch, so the failure mode is
  not simple multi-epoch memorization. It looks like excessive plasticity/catastrophic drift for
  full-model specialist tuning on a narrow slice.

## Slice-1 L2-SP / Lower-LR Follow-Up, 2026-07-02

Implementation changes:

- `tools/bench_jax_esmc.py` now supports `--l2_sp_weight`, which adds the conventional
  `0.5 * lambda * ||theta - theta_pretrained||^2` penalty over trainable parameters.
- Validation remains the unregularized task/distillation loss, so `val_loss` is comparable to the
  previous runs.
- `--save_best_ckpt --best_ckpt_metric val_loss` writes `best.npz` separately from rolling
  `latest.npz`; this fixes the slice-0/slice-1 issue where the best validation point was lost.
- Specialist launchers now expose `SPECIALIST_L2_SP_WEIGHT`, `SPECIALIST_SAVE_BEST_CKPT`, and
  `SPECIALIST_CKPT_EVERY`.

Code-check smoke:

- run id: `smoke-300m-specialist-embed-e1-lr3e6-l2sp001-codecheck-20260702`
- config: embedding slice 1, `lr=3e-6`, `l2_sp_weight=0.01`, `steps=100`.
- result: `best.npz` was written and validation improved from `1.846564` at step 1 to
  `1.839572` at step 100.

Probe sweep:

- wrapper: `scripts/run_jax_300m_dense_specialist_l2sp_probe_sweep_20260702.sh`
- sweep log:
  `logs/probe-sweep-300m-specialist-embed-e1-l2sp-20260702-l2sp-probe.log`
- runs directory: `runs_lrfinder/`
- four sequential probes, all on embedding slice 1:
  - `lr=3e-6`, `l2_sp_weight=0`
  - `lr=3e-6`, `l2_sp_weight=0.01`
  - `lr=1e-6`, `l2_sp_weight=0`
  - `lr=1e-6`, `l2_sp_weight=0.01`
- each probe uses `steps=5000`, `val_every=250`, `val_batches=64`,
  `SPECIALIST_CKPT_EVERY=0`, and best-checkpoint-only saving.

First health signal:

- first probe run id:
  `probe-300m-specialist-embed-e1-lr3em6-l2sp0-20260702-192037`
- step 250: `val_loss=1.810728`
- step 1000: `val_loss=1.769007`
- step 1500: `val_loss=1.760613`
- GPU at launch/early probe stayed under the 300W cap, around `50-60C`.
