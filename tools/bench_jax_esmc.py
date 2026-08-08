#!/usr/bin/env python
"""JAX speed probe for an ESMC training step.

This is intentionally a narrow migration test, not a production training port. It mirrors the
local PyTorch ESMC implementation directly in pure JAX:
  * d_model=704, n_heads=11, n_layers=24, head_dim=64
  * pre-LN attention, Q/K LayerNorm, rotary embeddings, and residual scaling
  * exact SwiGLU FFN width from esm.layers.blocks.swiglu_correction_fn
  * final bias-free LayerNorm plus the GELU+LayerNorm RegressionHead
  * shared NumPy random batches by default, or torch-free UniRef90 packed/clustered batches
    matching tools/bench_train_tokens.py
  * JIT-compiled forward + CE loss + backward + AdamW or Muon+AdamW update

`--dtype fp8` uses BF16 surrounding compute by default. The block-scaled path uses
`jax.nn.scaled_matmul`; `--fp8_matmul te` routes the large transformer-body linears through
Transformer Engine JAX dense custom-VJP GEMMs. The regression/sequence head stays out of FP8 by
default to match the PyTorch TE training path and avoid overhead on small/sensitive projections.
LayerNorm, softmax, activations, and loss stay in BF16/FP32 where appropriate.

Compare against:
  tools/bench_train_tokens.py --loader random --arm esmc --size esmc-150m ...

The benchmark excludes JIT compile time from tokens/s and prints compile time separately.
"""
from __future__ import annotations

import argparse
import ctypes
import itertools
import json
import math
import os
import site
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
RUNS_DIR = os.path.join(REPO, "runs")
RUNS_DIR = os.environ.get("PROTEIN_LM_RUNS_DIR", RUNS_DIR)

# Keep JAX from grabbing the whole GPU on import; useful while the PyTorch dashboard/runs exist.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


ESMC_SIZE_PRESETS = {
    "esmc-150m": {"d_model": 704, "n_heads": 11, "n_layers": 24},
    "esmc-300m": {"d_model": 960, "n_heads": 15, "n_layers": 30},
    "esmc-600m": {"d_model": 1152, "n_heads": 18, "n_layers": 36},
}


def apply_model_size_preset(args):
    if args.model_size == "custom":
        return
    preset = ESMC_SIZE_PRESETS[args.model_size]
    args.d_model = preset["d_model"]
    args.n_heads = preset["n_heads"]
    args.n_layers = preset["n_layers"]


def model_size_from_shape(d_model: int, n_heads: int, n_layers: int) -> str:
    for name, preset in ESMC_SIZE_PRESETS.items():
        if (
            d_model == preset["d_model"]
            and n_heads == preset["n_heads"]
            and n_layers == preset["n_layers"]
        ):
            return name
    return "custom"


def parse_layer_spec(spec: str, n_layers: int) -> set[int]:
    """Parse layer selectors like ``all``, ``last8``, or ``0,2,10-12``."""
    raw = (spec or "").strip().lower()
    if not raw or raw in {"none", "off", "dense"}:
        return set()
    if raw == "all":
        return set(range(n_layers))
    if raw.startswith("last"):
        try:
            count = int(raw[len("last"):])
        except ValueError as exc:
            raise SystemExit(f"invalid --moe_layers={spec!r}") from exc
        if count < 1 or count > n_layers:
            raise SystemExit(f"--moe_layers={spec!r} is outside model depth {n_layers}")
        return set(range(n_layers - count, n_layers))

    out: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            left, right = part.split("-", 1)
            try:
                start, end = int(left), int(right)
            except ValueError as exc:
                raise SystemExit(f"invalid --moe_layers range {part!r}") from exc
            if start > end:
                raise SystemExit(f"invalid --moe_layers range {part!r}")
            out.update(range(start, end + 1))
        else:
            try:
                out.add(int(part))
            except ValueError as exc:
                raise SystemExit(f"invalid --moe_layers entry {part!r}") from exc
    bad = sorted(i for i in out if i < 0 or i >= n_layers)
    if bad:
        raise SystemExit(f"--moe_layers entries outside model depth {n_layers}: {bad[:8]}")
    return out


def _flatten_param_tree(tree, prefix=()):
    if isinstance(tree, dict):
        out = {}
        for key, value in tree.items():
            out.update(_flatten_param_tree(value, prefix + (str(key),)))
        return out
    if isinstance(tree, list):
        out = {}
        for idx, value in enumerate(tree):
            out.update(_flatten_param_tree(value, prefix + (str(idx),)))
        return out
    return {".".join(prefix): tree}


def _unflatten_like(template, arrays, prefix=()):
    if isinstance(template, dict):
        return {
            key: _unflatten_like(value, arrays, prefix + (str(key),))
            for key, value in template.items()
        }
    if isinstance(template, list):
        return [
            _unflatten_like(value, arrays, prefix + (str(idx),))
            for idx, value in enumerate(template)
        ]
    name = ".".join(prefix)
    if name not in arrays:
        raise ValueError(f"checkpoint is missing tensor {name}")
    arr = arrays[name]
    if tuple(arr.shape) != tuple(template.shape):
        raise ValueError(
            f"checkpoint tensor {name} has shape {arr.shape}, expected {tuple(template.shape)}"
        )
    return arr.astype("float32", copy=False)


def load_npz_params_like(template, path: str):
    import numpy as np

    expected = set(_flatten_param_tree(template))
    with np.load(path, allow_pickle=False) as ckpt:
        present = {k for k in ckpt.files if not k.startswith("__")}
        missing = sorted(expected - present)
        extra = sorted(present - expected)
        if missing:
            raise ValueError(f"{path} is missing {len(missing)} tensors, first: {missing[:5]}")
        if extra:
            raise ValueError(f"{path} has {len(extra)} unexpected tensors, first: {extra[:5]}")
        arrays = {k: ckpt[k] for k in present}
    return _unflatten_like(template, arrays)


def checkpoint_has_moe_tensors(path: str) -> bool:
    import numpy as np

    with np.load(path, allow_pickle=False) as ckpt:
        return any(".moe." in key for key in ckpt.files if not key.startswith("__"))


def save_npz_params(path: str, params, metadata: dict | None = None):
    import numpy as np

    flat = {
        key: np.asarray(value, dtype=np.float32)
        for key, value in _flatten_param_tree(params).items()
    }
    if metadata is not None:
        flat["__metadata_json__"] = np.asarray(json.dumps(metadata, sort_keys=True))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(f, **flat)
    os.replace(tmp, path)


def _preload_te_cuda_libs():
    """Best-effort preload for CUDA wheel libraries before importing Transformer Engine.

    The local JAX benchmark env has CUDA runtime wheels under site-packages/nvidia. Importing
    Transformer Engine from a plain shell can fail unless those directories were present in
    LD_LIBRARY_PATH at process startup. Loading the shared objects globally by absolute path makes
    the benchmark less brittle while still allowing a normal LD_LIBRARY_PATH setup to work.
    """

    candidates = [
        ("cuda_runtime", "lib", "libcudart.so.12"),
        ("cublas", "lib", "libcublas.so.12"),
        ("cublas", "lib", "libcublasLt.so.12"),
        ("cudnn", "lib", "libcudnn.so.9"),
        ("curand", "lib", "libcurand.so.10"),
        ("nccl", "lib", "libnccl.so.2"),
        ("nvtx", "lib", "libnvToolsExt.so.1"),
    ]
    site_dirs = []
    try:
        site_dirs.extend(site.getsitepackages())
    except AttributeError:
        pass
    try:
        user_site = site.getusersitepackages()
        if user_site:
            site_dirs.append(user_site)
    except AttributeError:
        pass

    for site_dir in site_dirs:
        nvidia_dir = os.path.join(site_dir, "nvidia")
        for parts in candidates:
            lib_path = os.path.join(nvidia_dir, *parts)
            if os.path.exists(lib_path):
                try:
                    ctypes.CDLL(lib_path, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    # Keep going: the import below will surface a precise error if a library is
                    # actually required and still unavailable.
                    pass


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_size", "--size",
                   choices=["custom", "esmc-150m", "esmc-300m", "esmc-600m"],
                   default="custom",
                   help="ESMC architecture preset. Overrides --d_model/--n_heads/--n_layers "
                        "unless set to custom.")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--d_model", type=int, default=704)
    p.add_argument("--n_heads", type=int, default=11)
    p.add_argument("--n_layers", type=int, default=24)
    p.add_argument("--vocab_size", type=int, default=64)
    p.add_argument("--mask_rate", type=float, default=0.15)
    p.add_argument("--data", default="/home/cyrus/data/protein/packed/uniref90_clustered")
    p.add_argument("--loader", choices=["random", "synthetic", "packed", "clustered"],
                   default="random",
                   help="random is the default fresh NumPy MLM stream; synthetic is an alias.")
    p.add_argument("--mask_strategy", choices=["mask", "bert"], default="mask")
    p.add_argument("--objective", choices=["mlm", "diffusion_lm"], default="mlm",
                   help="training objective for non-distillation runs. diffusion_lm samples "
                        "a per-batch masking time t and trains an absorbing-mask diffusion "
                        "ELBO-style denoising objective.")
    p.add_argument("--diffusion_min_t", type=float, default=1.0e-3,
                   help="lower bound for diffusion_lm t sampling; t is sampled uniformly from "
                        "[diffusion_min_t, diffusion_max_t]. Use a small positive floor to avoid "
                        "rare huge 1/t weights near zero.")
    p.add_argument("--diffusion_max_t", type=float, default=1.0,
                   help="upper bound for diffusion_lm t sampling.")
    p.add_argument("--diffusion_val_t_bins", default="0.05,0.15,0.30,0.50,0.80,0.95",
                   help="comma-separated fixed t values for diffusion_lm binned validation.")
    p.add_argument("--diffusion_seed", type=int, default=0,
                   help="extra RNG seed offset for diffusion_lm corruption masks. 0 derives from "
                        "--seed.")
    p.add_argument("--distill_manifest", default="",
                   help="manifest.jsonl for cached ESMC-6B teacher logits. When set, the "
                        "benchmark trains on distillation batches from this cache.")
    p.add_argument("--distill_cluster_sidecar_dir", default="",
                   help="optional cluster sidecar root produced by "
                        "tools/annotate_distill_clusters.py for the train manifest.")
    p.add_argument("--distill_val_cluster_sidecar_dir", default="",
                   help="optional cluster sidecar root for the validation manifest.")
    p.add_argument("--distill_filter_cluster_map_npz", default="",
                   help="optional cluster-to-group .npz used to train/evaluate only masked "
                        "positions whose source cluster maps to --distill_filter_expert_id. "
                        "This is for independent specialist training, not MoE dispatch.")
    p.add_argument("--distill_filter_expert_id", type=int, default=-1,
                   help="when >=0, keep only distillation masked positions assigned to this "
                        "expert/group by --distill_filter_cluster_map_npz and skip empty batches.")
    p.add_argument("--distill_combine_batches", type=int, default=1,
                   help="concatenate this many cached teacher batches into one larger student "
                        "batch without regenerating teacher logits")
    p.add_argument("--distill_split_batch_size", type=int, default=0,
                   help="split each cached teacher batch into fixed-size student microbatches "
                        "before optional --distill_combine_batches. Use this when teacher "
                        "cache generation uses a larger inference batch than student training.")
    p.add_argument("--distill_temperature", type=float, default=2.0)
    p.add_argument("--distill_weight", type=float, default=1.0)
    p.add_argument("--hard_ce_weight", type=float, default=0.5)
    p.add_argument("--distill_pad_to", type=int, default=0,
                   help="fixed masked-row count for JIT. 0 pads to the manifest maximum.")
    p.add_argument("--members_per_cluster", type=int, default=8)
    p.add_argument("--min_members", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=0,
                   help="NumPy JAX loader currently supports only 0; kept for metadata parity.")
    p.add_argument("--prefetch_batches", type=int, default=0,
                   help="CPU batches to prefetch and cycle through. 0 uses the live NumPy loader.")
    p.add_argument("--dtype", choices=["fp16", "bf16", "fp32", "fp8"], default="fp16")
    p.add_argument("--fp8_compute_dtype", choices=["bf16", "fp16"], default="bf16",
                   help="surrounding non-FP8 compute dtype for --dtype=fp8. BF16 matches the "
                        "PyTorch Transformer Engine path.")
    p.add_argument("--fp8_format", choices=["e4m3fn", "e5m2"], default="e4m3fn")
    p.add_argument("--fp8_matmul", choices=["scaled", "te", "cast"], default="scaled",
                   help="scaled = block-scaled jax.nn.scaled_matmul with E8M0 scales; "
                        "te = Transformer Engine JAX dense custom-VJP path; "
                        "cast = old unscaled float8 cast path for debugging only.")
    p.add_argument("--fp8_te_scaling", choices=["current", "mxfp8"], default="current",
                   help="Transformer Engine scaling mode for --fp8_matmul=te. current uses "
                        "per-tensor current scaling with E4M3 forward/E5M2 backward; mxfp8 "
                        "uses 32-wide E8M0 block scaling.")
    p.add_argument("--fp8_block_size", type=int, default=32,
                   help="K-block size for scaled FP8 matmul; Blackwell cuDNN path expects 32.")
    p.add_argument("--fp8_backward", choices=["scaled", "fp32"], default="scaled",
                   help="backward contractions for scaled FP8 linears. scaled uses FP8 "
                        "scaled_matmul when the contraction dimension is block-compatible; "
                        "fp32 uses dense matmuls for debugging.")
    p.add_argument("--fp8_amax_target", type=float, default=0.0,
                   help="amax target for cast fallback. 0 uses unscaled casts. Ignored by "
                        "--fp8_matmul=scaled/te.")
    p.add_argument("--fp8_include_head", action="store_true",
                   help="also route the regression/sequence head linears through FP8. Default "
                        "keeps the head in the surrounding compute dtype, matching PyTorch TE.")
    p.add_argument("--attention", choices=["auto", "xla", "cudnn", "manual"], default="cudnn",
                   help="cudnn/xla/auto use jax.nn.dot_product_attention; manual uses einsum+softmax.")
    p.add_argument("--remat", action="store_true",
                   help="jax.checkpoint each transformer block to reduce activation memory.")
    p.add_argument("--init_scheme",
                   choices=[
                       "jax_fanin_normal",
                       "torch_default",
                       "llama_normal",
                       "gpt2_residual_scaled",
                   ],
                   default="jax_fanin_normal",
                   help="parameter initialization. jax_fanin_normal is the original JAX port "
                        "normal(0, 1/sqrt(fan_in)); torch_default statistically matches "
                        "PyTorch nn.Linear uniform[-1/sqrt(fan_in), +1/sqrt(fan_in)] and "
                        "nn.Embedding normal(0, 1); llama_normal uses modern transformer "
                        "normal(0, --init_std); gpt2_residual_scaled additionally scales "
                        "attention-output and FFN-output projections by 1/sqrt(2*n_layers).")
    p.add_argument("--init_std", type=float, default=0.02,
                   help="base std for llama_normal and gpt2_residual_scaled init schemes.")
    p.add_argument("--init_checkpoint", default="",
                   help="JAX .npz parameter checkpoint to load after constructing the parameter "
                        "tree. Use tools/export_esmc_to_jax_npz.py for ESMC pretrained weights.")
    p.add_argument("--init_checkpoint_source", default="",
                   help="human-readable provenance string for --init_checkpoint metadata.")
    p.add_argument("--init_checkpoint_format",
                   choices=["auto", "dense", "moe"],
                   default="auto",
                   help="checkpoint tensor layout. dense checkpoints are expanded into MoE after "
                        "load; moe checkpoints are loaded after MoE expansion for staged runs.")
    p.add_argument("--shrink_factor", type=float, default=1.0,
                   help="when loading --init_checkpoint, multiply weight tensors by this factor. "
                        "Used for shrink-and-perturb late-stage adaptation.")
    p.add_argument("--perturb_factor", type=float, default=0.0,
                   help="when loading --init_checkpoint, add this multiple of a freshly "
                        "initialized weight tree to weight tensors. Layernorm gains and biases "
                        "are left unchanged.")
    p.add_argument("--perturb_mode",
                   choices=["fresh_init", "param_std_normal", "param_std_uniform"],
                   default="fresh_init",
                   help="noise source for --perturb_factor. fresh_init adds a freshly initialized "
                        "weight tree. param_std_normal adds N(0, perturb_factor * std(param)) "
                        "noise per weight tensor. param_std_uniform adds U(-a, a) noise with "
                        "a = perturb_factor * std(param), matching NoisyTune-style scaling.")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--warmup_steps", type=int, default=3)
    p.add_argument("--time_limit_s", type=float, default=0.0,
                   help="optional total wall-clock run limit in seconds, including compile/warmup.")
    p.add_argument("--log_every", type=int, default=50,
                   help="dashboard metrics logging interval in optimizer steps.")
    p.add_argument("--run_id", default="",
                   help="optional dashboard run id. If set, writes runs/<run_id>/ metadata.")
    p.add_argument("--runs_dir", default=RUNS_DIR,
                   help="directory for run metadata; use runs_smoke/ for smoke/test runs.")
    p.add_argument("--base_run_id", default="",
                   help="optional baseline run id used for apples-to-apples comparison metadata")
    p.add_argument("--base_config", default="",
                   help="optional human-readable baseline profile name for dashboard metadata")
    p.add_argument("--base_deltas_json", default="",
                   help="JSON list of intentional config differences from --base_run_id")
    p.add_argument("--expected_first_batch_sha256", default="",
                   help="if set, fail before training when the first batch hash differs")
    p.add_argument("--optimizer", choices=["adamw", "muon"], default="adamw")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--muon_lr", type=float, default=0.02)
    p.add_argument("--adamw_lr", type=float, default=3e-4)
    p.add_argument("--lr_warmup_steps", type=int, default=100)
    p.add_argument("--lr_total_steps", type=int, default=0,
                   help="optimizer-step horizon for cosine LR decay. Defaults to --steps; set this "
                        "for time-limited runs where --steps is only a high safety ceiling.")
    p.add_argument("--lr_warmup_tokens", type=int, default=0,
                   help="real-token warmup horizon for cosine LR schedule. When set with "
                        "--lr_total_tokens, LR is scheduled by cumulative real tokens instead "
                        "of optimizer steps.")
    p.add_argument("--lr_total_tokens", type=int, default=0,
                   help="real-token horizon for cosine LR schedule. Requires "
                        "--lr_warmup_tokens; enables token-based LR scheduling.")
    p.add_argument("--lr_schedule", choices=["cosine", "wsd"], default="cosine",
                   help="LR decay shape after warmup. 'wsd' holds peak LR until the final "
                        "--lr_decay_frac of the schedule, then cools down.")
    p.add_argument("--lr_decay_frac", type=float, default=0.1,
                   help="fraction of the post-warmup horizon used for WSD cooldown.")
    p.add_argument("--lr_min_frac", type=float, default=0.1)
    p.add_argument("--muon_momentum", type=float, default=0.95)
    p.add_argument("--muon_ns_steps", type=int, default=5)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--no_weight_decay_embeddings", action="store_true",
                   help="exclude input embedding tensors from AdamW weight decay.")
    p.add_argument("--l2_sp_weight", type=float, default=0.0,
                   help="L2-SP anchor penalty weight. When >0, adds "
                        "0.5 * l2_sp_weight * sum((theta - theta_init_checkpoint)^2) "
                        "over trainable parameters to the training objective. Validation "
                        "loss remains the unregularized task/distillation loss.")
    p.add_argument("--trainable_scope",
                   choices=["all", "moe", "moe_experts", "moe_router"],
                   default="all",
                   help="limit optimizer updates. moe trains only selected MoE expert/router "
                        "parameters for cluster-specialization warmups.")
    p.add_argument("--grad_clip", type=float, default=1.0,
                   help="global gradient norm clip. Set <=0 to disable.")
    p.add_argument("--moe_num_experts", type=int, default=1,
                   help="number of FFN experts in selected MoE layers. 1 disables MoE.")
    p.add_argument("--moe_top_k", type=int, default=1,
                   help="router top-k. Currently only top-1 sparse routing is implemented.")
    p.add_argument("--moe_routing", choices=["switch_top1", "soft"], default="switch_top1",
                   help="MoE routing mode. switch_top1 uses sparse Switch-style dispatch; "
                        "soft evaluates every expert and combines by router probability for "
                        "debugging/stability probes.")
    p.add_argument("--moe_layers", default="",
                   help="MoE FFN layer selector: all, lastN, comma list, or ranges. Empty disables.")
    p.add_argument("--moe_capacity_factor", type=float, default=1.25,
                   help="per-expert token capacity multiplier for sparse top-1 routing.")
    p.add_argument("--moe_perturb_factor", type=float, default=0.01,
                   help="fresh-init noise scale added to copied FFN weights for experts after "
                        "expert 0. Set 0 for identical copied experts.")
    p.add_argument("--moe_load_balance_weight", type=float, default=0.01,
                   help="weight for Switch-style router load-balance auxiliary loss.")
    p.add_argument("--moe_z_loss_weight", type=float, default=0.0,
                   help="optional router z-loss weight.")
    p.add_argument("--moe_router_init_std", type=float, default=1.0e-3,
                   help="stddev for MoE router weight initialization.")
    p.add_argument("--moe_router_noise", type=float, default=0.1,
                   help="deterministic per-token router jitter scale for top-1 exploration.")
    p.add_argument("--moe_router_aux_backprop_hidden", action="store_true",
                   help="let router auxiliary losses backpropagate into the transformer hidden "
                        "states. By default aux losses train router weights with hidden states "
                        "stopped, which is more stable for upcycled pretrained backbones.")
    p.add_argument("--moe_cluster_routing",
                   choices=["none", "oracle_token"],
                   default="none",
                   help="cluster-guided routing mode. oracle_token maps sidecar cluster ids to "
                        "experts and uses those ids for dispatch while optionally training the "
                        "router with --moe_cluster_router_ce_weight.")
    p.add_argument("--moe_cluster_hash_seed", type=int, default=0,
                   help="seed for deterministic cluster-id to expert assignment.")
    p.add_argument("--moe_cluster_map_npz", default="",
                   help="optional cluster-to-expert .npz with cluster_ids and expert_ids arrays. "
                        "When omitted, oracle_token uses the deterministic hash control.")
    p.add_argument("--moe_cluster_router_ce_weight", type=float, default=0.0,
                   help="supervised router CE weight for cluster-assigned expert targets.")
    p.add_argument("--distill_val_manifest", default="",
                   help="optional held-out distillation cache manifest for periodic validation.")
    p.add_argument("--val_data", default="",
                   help="optional packed validation corpus prefix for non-distillation "
                        "diffusion_lm validation, e.g. /path/uniref50_val.")
    p.add_argument("--val_seed", type=int, default=12345,
                   help="seed for non-distillation validation loader and diffusion masks.")
    p.add_argument("--val_every", type=int, default=0,
                   help="run validation every N optimizer steps; 0 disables.")
    p.add_argument("--val_batches", type=int, default=4,
                   help="number of held-out cached batches to average per validation event.")
    p.add_argument("--val_distill_combine_batches", type=int, default=0,
                   help="validation combine factor; 0 uses --distill_combine_batches.")
    p.add_argument("--early_stop_patience_vals", type=int, default=0,
                   help="stop after this many validation events without improvement; 0 disables")
    p.add_argument("--early_stop_min_delta", type=float, default=0.0,
                   help="minimum validation-metric decrease counted as an improvement")
    p.add_argument("--early_stop_warmup_steps", type=int, default=0,
                   help="do not increment early-stop patience before this optimizer step")
    p.add_argument("--early_stop_metric", default="val_loss",
                   help="validation metric used by early stopping")
    p.add_argument("--eval_baseline_json", default="",
                   help="evaluate the (init-checkpoint) model on the val manifest and write the "
                        "averaged distill metrics to this JSON, then exit WITHOUT training. Used to "
                        "compute the dashboard 'starting model' reference lines exactly.")
    p.add_argument("--eval_baseline_batches", type=int, default=0,
                   help="number of cached val batches to average for --eval_baseline_json; "
                        "0 = the entire val manifest.")
    p.add_argument("--eval_cluster_loss_npz", default="",
                   help="evaluate val distillation loss and aggregate per source cluster, then "
                        "write arrays to this .npz and exit without training.")
    p.add_argument("--eval_cluster_loss_json", default="",
                   help="optional summary JSON for --eval_cluster_loss_npz")
    p.add_argument("--eval_cluster_loss_batches", type=int, default=0,
                   help="number of cached val batches for --eval_cluster_loss_npz; "
                        "0 = the entire val manifest.")
    p.add_argument("--eval_cluster_loss_map_npz", default="",
                   help="optional cluster map with cluster_ids, expert_ids, and optional "
                        "centroid_ids used to annotate per-cluster loss summaries.")
    p.add_argument("--eval_cluster_loss_top_k", type=int, default=50)
    p.add_argument("--eval_cluster_loss_min_count", type=int, default=20,
                   help="minimum masked-token count for clusters/centroids in top-loss summaries")
    p.add_argument("--eval_diffusion_t_bins_json", default="",
                   help="evaluate diffusion_lm on --val_data at fixed --diffusion_val_t_bins, "
                        "write JSON, and exit without any optimizer update.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json_out", default="")
    p.add_argument("--profile_steps", type=int, default=0,
                   help="write per-step phase timings for the first N measured train steps")
    p.add_argument("--profile_json", default="",
                   help="optional JSON output path for --profile_steps timings")
    p.add_argument("--ckpt_every", type=int, default=0,
                   help="save rolling JAX params to runs/<run_id>/latest.npz every N measured "
                        "optimizer steps and once at end; 0 disables")
    p.add_argument("--save_best_ckpt", action="store_true",
                   help="when validation is enabled, save runs/<run_id>/best.npz whenever "
                        "--best_ckpt_metric improves.")
    p.add_argument("--best_ckpt_metric", default="val_loss",
                   help="validation metric minimized for --save_best_ckpt")
    p.add_argument("--debug_grad_json", default="",
                   help="compute first-batch loss/gradient finite stats, write JSON, and exit "
                        "before any optimizer update")
    p.add_argument("--debug_grad_top_n", type=int, default=20,
                   help="number of per-leaf gradient rows to include in --debug_grad_json")
    p.add_argument("--embed_reps_npz", default="",
                   help="cluster representative .npz with cluster_ids and representative_row_ids. "
                        "When set with --embed_out_npz, export pooled hidden embeddings and exit "
                        "without training.")
    p.add_argument("--embed_out_npz", default="",
                   help="output .npz for --embed_reps_npz embeddings")
    p.add_argument("--embed_batch_size", type=int, default=64,
                   help="sequence batch size for --embed_reps_npz export")
    p.add_argument("--embed_limit", type=int, default=0,
                   help="debug only: embed at most the first N representative rows")
    p.add_argument("--embed_pool", choices=["mean_residue", "mean_tokens", "cls"],
                   default="mean_residue",
                   help="pooling rule for representative sequence embeddings")
    p.add_argument("--embed_dtype", choices=["float16", "float32"], default="float16",
                   help="stored embedding dtype for --embed_out_npz")
    return p.parse_args()


def parse_float_csv(text: str, *, name: str) -> list[float]:
    values = []
    for raw in text.split(","):
        item = raw.strip()
        if not item:
            continue
        try:
            values.append(float(item))
        except ValueError as exc:
            raise SystemExit(f"{name} contains a non-float value: {item!r}") from exc
    return values


class RunLogger:
    def __init__(self, run_id: str, meta: dict):
        self.run_id = run_id
        self.dir = os.path.join(RUNS_DIR, run_id)
        os.makedirs(self.dir, exist_ok=True)
        self.meta_path = os.path.join(self.dir, "meta.json")
        self.metrics_path = os.path.join(self.dir, "metrics.jsonl")
        self.meta = self._merge_queued_meta(meta)
        self._write_meta()
        open(self.metrics_path, "w").close()

    def _merge_queued_meta(self, meta: dict) -> dict:
        try:
            with open(self.meta_path) as f:
                existing = json.load(f)
        except (OSError, json.JSONDecodeError):
            return meta
        if existing.get("run_id") != self.run_id or existing.get("status") != "queued":
            return meta
        merged = dict(existing)
        merged.update(meta)
        cfg = dict((existing.get("config") or {}))
        cfg.update(meta.get("config") or {})
        merged["config"] = cfg
        return merged

    def _write_meta(self):
        with open(self.meta_path, "w") as f:
            json.dump(self.meta, f, indent=2)

    def set_status(self, status: str):
        self.meta["status"] = status
        self._write_meta()

    def update_config(self, **fields):
        self.meta.setdefault("config", {}).update(fields)
        self._write_meta()

    def log(self, step: int, loss: float, lr: float, tokens: int, wall_s: float,
            extra: dict | None = None):
        rec = {"step": step, "loss": loss, "lr": lr, "tokens": tokens, "wall_s": wall_s}
        if extra:
            rec.update(extra)
        with open(self.metrics_path, "a") as f:
            f.write(json.dumps(rec) + "\n")


def _base_deltas(value: str) -> list[str]:
    if not value:
        return []
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"--base_deltas_json must be JSON: {exc}") from exc
    if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
        raise SystemExit("--base_deltas_json must encode a list of strings")
    return parsed


def _enforce_expected_first_batch(logger: RunLogger | None, expected_sha: str, signature: dict):
    if not expected_sha:
        return
    observed = signature.get("first_batch_sha256")
    candidates = {
        v for v in (
            observed,
            signature.get("first_batch_batch_sha256"),
            signature.get("batch_sha256"),
        )
        if v
    }
    if expected_sha in candidates or any(len(expected_sha) >= 16 and c.startswith(expected_sha)
                                         for c in candidates):
        if logger:
            logger.update_config(first_batch_matches_expected=True)
        return
    if logger:
        logger.update_config(first_batch_matches_expected=False)
        logger.set_status("failed")
    raise SystemExit(
        "first batch hash mismatch: "
        f"expected {expected_sha}, observed {observed}. "
        "This run is not apples-to-apples with the requested baseline."
    )


def main():
    global RUNS_DIR
    args = parse_args()
    apply_model_size_preset(args)
    RUNS_DIR = os.path.abspath(args.runs_dir)
    if args.loader == "synthetic":
        args.loader = "random"
    run_wall0 = time.time()
    embed_enabled = bool(args.embed_reps_npz or args.embed_out_npz)

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax import random
    import data_numpy
    from distill import DistillCacheReader, jax_distill_loss, pad_distill_arrays
    from schedule import lr_multiplier

    dtype_map = {"fp16": jnp.float16, "bf16": jnp.bfloat16, "fp32": jnp.float32}
    fp8_compute_dtype_map = {"fp16": jnp.float16, "bf16": jnp.bfloat16}
    fp8_dtype_map = {"e4m3fn": jnp.float8_e4m3fn, "e5m2": jnp.float8_e5m2}
    compute_dtype = (
        fp8_compute_dtype_map[args.fp8_compute_dtype]
        if args.dtype == "fp8"
        else dtype_map[args.dtype]
    )
    fp8_dtype = fp8_dtype_map[args.fp8_format]
    fp8_max = 448.0 if args.fp8_format == "e4m3fn" else 57344.0
    te_dense = None
    te_quantizer_set = None
    te_scaling = None
    head_dim = args.d_model // args.n_heads
    if args.d_model % args.n_heads:
        raise SystemExit("--d_model must be divisible by --n_heads")
    if head_dim != 64:
        print(f"[warn] head_dim={head_dim}, ESMC default is 64")
    if args.loader != "random" and args.num_workers != 0:
        raise SystemExit("JAX NumPy data loader currently supports --num_workers=0 only")
    if bool(args.embed_reps_npz) != bool(args.embed_out_npz):
        raise SystemExit("--embed_reps_npz and --embed_out_npz must be set together")
    if args.embed_batch_size < 1:
        raise SystemExit("--embed_batch_size must be >= 1")
    if args.embed_limit < 0:
        raise SystemExit("--embed_limit must be >= 0")
    if args.eval_cluster_loss_batches < 0:
        raise SystemExit("--eval_cluster_loss_batches must be >= 0")
    if args.eval_cluster_loss_top_k < 1:
        raise SystemExit("--eval_cluster_loss_top_k must be >= 1")
    if args.eval_cluster_loss_min_count < 1:
        raise SystemExit("--eval_cluster_loss_min_count must be >= 1")
    if args.eval_cluster_loss_json and not args.eval_cluster_loss_npz:
        raise SystemExit("--eval_cluster_loss_json requires --eval_cluster_loss_npz")
    if args.distill_temperature <= 0:
        raise SystemExit("--distill_temperature must be > 0")
    if args.distill_weight < 0 or args.hard_ce_weight < 0:
        raise SystemExit("--distill_weight and --hard_ce_weight must be >= 0")
    if args.objective == "diffusion_lm" and args.distill_manifest:
        raise SystemExit("--objective diffusion_lm is only supported for non-distillation runs")
    if args.objective != "diffusion_lm" and args.val_data:
        raise SystemExit("--val_data is currently supported only with --objective diffusion_lm")
    if not (0.0 <= args.diffusion_min_t < args.diffusion_max_t <= 1.0):
        raise SystemExit("--diffusion_min_t/--diffusion_max_t must satisfy 0 <= min < max <= 1")
    diffusion_val_t_bins = parse_float_csv(
        args.diffusion_val_t_bins,
        name="--diffusion_val_t_bins",
    )
    if args.eval_diffusion_t_bins_json:
        if args.objective != "diffusion_lm":
            raise SystemExit("--eval_diffusion_t_bins_json requires --objective diffusion_lm")
        if not args.val_data:
            raise SystemExit("--eval_diffusion_t_bins_json requires --val_data")
        if not diffusion_val_t_bins:
            raise SystemExit("--eval_diffusion_t_bins_json requires at least one t bin")
    if diffusion_val_t_bins:
        bad_t_bins = [t for t in diffusion_val_t_bins if not (0.0 < t <= 1.0)]
        if bad_t_bins:
            raise SystemExit(
                "--diffusion_val_t_bins values must be in (0, 1]; "
                f"bad={bad_t_bins}"
            )
    if args.distill_combine_batches < 1:
        raise SystemExit("--distill_combine_batches must be >= 1")
    if args.distill_split_batch_size < 0:
        raise SystemExit("--distill_split_batch_size must be >= 0")
    if args.val_distill_combine_batches < 0:
        raise SystemExit("--val_distill_combine_batches must be >= 0")
    if args.val_every < 0:
        raise SystemExit("--val_every must be >= 0")
    if args.val_batches < 1:
        raise SystemExit("--val_batches must be >= 1")
    if args.early_stop_patience_vals < 0:
        raise SystemExit("--early_stop_patience_vals must be >= 0")
    if args.early_stop_patience_vals and not (args.distill_val_manifest or args.val_data):
        raise SystemExit("--early_stop_patience_vals requires validation data")
    if args.early_stop_min_delta < 0:
        raise SystemExit("--early_stop_min_delta must be >= 0")
    if args.early_stop_warmup_steps < 0:
        raise SystemExit("--early_stop_warmup_steps must be >= 0")
    if args.l2_sp_weight < 0:
        raise SystemExit("--l2_sp_weight must be >= 0")
    if args.l2_sp_weight > 0 and not args.init_checkpoint:
        raise SystemExit("--l2_sp_weight requires --init_checkpoint")
    if args.save_best_ckpt and not (args.distill_val_manifest or args.val_data):
        raise SystemExit("--save_best_ckpt requires validation data")
    if args.distill_val_manifest and not args.distill_manifest:
        raise SystemExit("--distill_val_manifest requires --distill_manifest")
    if args.val_data and args.distill_val_manifest:
        raise SystemExit("--val_data and --distill_val_manifest are mutually exclusive")
    if args.distill_val_manifest and args.val_every <= 0:
        raise SystemExit("--distill_val_manifest requires --val_every > 0")
    if args.val_data and args.val_every <= 0 and not args.eval_diffusion_t_bins_json:
        raise SystemExit("--val_data requires --val_every > 0")
    if args.distill_val_cluster_sidecar_dir and not args.distill_val_manifest:
        raise SystemExit("--distill_val_cluster_sidecar_dir requires --distill_val_manifest")
    if not (0.0 < args.lr_decay_frac <= 1.0):
        raise SystemExit("--lr_decay_frac must be in (0, 1]")
    token_lr_schedule = bool(args.lr_warmup_tokens or args.lr_total_tokens)
    if token_lr_schedule:
        if args.lr_warmup_tokens <= 0:
            raise SystemExit("--lr_warmup_tokens must be > 0 when using token-based LR")
        if args.lr_total_tokens <= args.lr_warmup_tokens:
            raise SystemExit("--lr_total_tokens must be > --lr_warmup_tokens")
    if args.distill_manifest and args.prefetch_batches:
        raise SystemExit("--distill_manifest uses a live cache iterator; disable --prefetch_batches")
    if args.moe_num_experts < 1:
        raise SystemExit("--moe_num_experts must be >= 1")
    if args.moe_top_k != 1:
        raise SystemExit("only --moe_top_k=1 is currently implemented")
    if args.moe_capacity_factor <= 0:
        raise SystemExit("--moe_capacity_factor must be > 0")
    if args.moe_perturb_factor < 0:
        raise SystemExit("--moe_perturb_factor must be >= 0")
    if args.moe_load_balance_weight < 0 or args.moe_z_loss_weight < 0:
        raise SystemExit("--moe_load_balance_weight and --moe_z_loss_weight must be >= 0")
    if args.moe_router_init_std < 0:
        raise SystemExit("--moe_router_init_std must be >= 0")
    if args.moe_router_noise < 0.0:
        raise SystemExit("--moe_router_noise must be >= 0")
    moe_layer_indices = parse_layer_spec(args.moe_layers, args.n_layers)
    moe_enabled = args.moe_num_experts > 1 and bool(moe_layer_indices)
    if args.moe_num_experts > 1 and not moe_layer_indices:
        raise SystemExit("--moe_num_experts > 1 requires --moe_layers")
    if args.moe_num_experts == 1 and moe_layer_indices:
        raise SystemExit("--moe_layers requires --moe_num_experts > 1")
    if args.trainable_scope != "all" and not moe_enabled:
        raise SystemExit("--trainable_scope != all requires MoE to be enabled")
    if args.init_checkpoint_format == "moe" and not moe_enabled:
        raise SystemExit("--init_checkpoint_format=moe requires MoE to be enabled")
    if args.moe_cluster_routing != "none":
        if not moe_enabled:
            raise SystemExit("--moe_cluster_routing requires MoE to be enabled")
        if not args.distill_manifest:
            raise SystemExit("--moe_cluster_routing currently requires --distill_manifest")
        if not args.distill_cluster_sidecar_dir:
            raise SystemExit("--moe_cluster_routing requires --distill_cluster_sidecar_dir")
        if args.moe_cluster_routing == "oracle_token" and args.moe_routing != "switch_top1":
            raise SystemExit("--moe_cluster_routing=oracle_token requires --moe_routing=switch_top1")
        if args.distill_val_manifest and not args.distill_val_cluster_sidecar_dir:
            raise SystemExit(
                "--moe_cluster_routing with --distill_val_manifest requires "
                "--distill_val_cluster_sidecar_dir"
            )
    if args.moe_cluster_router_ce_weight < 0:
        raise SystemExit("--moe_cluster_router_ce_weight must be >= 0")

    distill_filter_enabled = args.distill_filter_expert_id >= 0
    if distill_filter_enabled:
        if not args.distill_manifest:
            raise SystemExit("--distill_filter_expert_id requires --distill_manifest")
        if not args.distill_cluster_sidecar_dir:
            raise SystemExit("--distill_filter_expert_id requires --distill_cluster_sidecar_dir")
        if not args.distill_filter_cluster_map_npz:
            raise SystemExit(
                "--distill_filter_expert_id requires --distill_filter_cluster_map_npz"
            )
        if args.distill_val_manifest and not args.distill_val_cluster_sidecar_dir:
            raise SystemExit(
                "--distill_filter_expert_id with --distill_val_manifest requires "
                "--distill_val_cluster_sidecar_dir"
            )
    elif args.distill_filter_cluster_map_npz:
        raise SystemExit(
            "--distill_filter_cluster_map_npz requires --distill_filter_expert_id >= 0"
        )

    def load_cluster_expert_map(path: str, *, label: str):
        with np.load(path, allow_pickle=False) as z:
            if "cluster_ids" not in z or "expert_ids" not in z:
                raise SystemExit(
                    f"{label} must contain cluster_ids and expert_ids arrays"
                )
            ids = np.asarray(z["cluster_ids"], dtype=np.int64)
            experts = np.asarray(z["expert_ids"], dtype=np.int32)
            metadata = {}
            if "metadata_json" in z:
                try:
                    metadata = json.loads(str(np.asarray(z["metadata_json"]).item()))
                except Exception:
                    metadata = {}
        if ids.ndim != 1 or experts.ndim != 1:
            raise SystemExit(f"{label} arrays must be 1D")
        if ids.shape[0] != experts.shape[0]:
            raise SystemExit(f"{label} cluster_ids and expert_ids lengths differ")
        if ids.size == 0:
            raise SystemExit(f"{label} is empty")
        if bool((ids[1:] <= ids[:-1]).any()):
            raise SystemExit(f"{label} cluster_ids must be strictly increasing")
        return ids, experts, metadata

    cluster_map_ids = None
    cluster_map_experts = None
    cluster_map_metadata = {}
    if args.moe_cluster_map_npz:
        if args.moe_cluster_routing == "none":
            raise SystemExit("--moe_cluster_map_npz requires --moe_cluster_routing")
        cluster_map_ids, cluster_map_experts, cluster_map_metadata = load_cluster_expert_map(
            args.moe_cluster_map_npz,
            label="--moe_cluster_map_npz",
        )
        if int(cluster_map_experts.min()) < 0 or int(cluster_map_experts.max()) >= args.moe_num_experts:
            raise SystemExit(
                f"cluster map expert ids must be in [0, {args.moe_num_experts})"
            )
        meta_experts = cluster_map_metadata.get("num_experts")
        if meta_experts is not None and int(meta_experts) != args.moe_num_experts:
            raise SystemExit(
                f"cluster map num_experts={meta_experts} does not match "
                f"--moe_num_experts={args.moe_num_experts}"
            )

    distill_filter_map_ids = None
    distill_filter_map_experts = None
    distill_filter_map_metadata = {}
    if distill_filter_enabled:
        (
            distill_filter_map_ids,
            distill_filter_map_experts,
            distill_filter_map_metadata,
        ) = load_cluster_expert_map(
            args.distill_filter_cluster_map_npz,
            label="--distill_filter_cluster_map_npz",
        )
        filter_num_experts = int(distill_filter_map_experts.max()) + 1
        meta_experts = distill_filter_map_metadata.get("num_experts")
        if meta_experts is not None:
            filter_num_experts = int(meta_experts)
        if args.distill_filter_expert_id >= filter_num_experts:
            raise SystemExit(
                f"--distill_filter_expert_id={args.distill_filter_expert_id} is outside "
                f"filter map num_experts={filter_num_experts}"
            )

    train_cluster_sidecar = args.distill_cluster_sidecar_dir or None
    val_cluster_sidecar = args.distill_val_cluster_sidecar_dir or None
    distill_reader = (
        DistillCacheReader(args.distill_manifest, cluster_sidecar_dir=train_cluster_sidecar)
        if args.distill_manifest else None
    )
    val_reader = (
        DistillCacheReader(args.distill_val_manifest, cluster_sidecar_dir=val_cluster_sidecar)
        if args.distill_val_manifest else None
    )
    diffusion_lm_enabled = args.objective == "diffusion_lm"
    diffusion_train_rng = np.random.default_rng(
        args.seed + (args.diffusion_seed if args.diffusion_seed else 917_503)
    )
    distill_source_batch_size = args.batch_size
    distill_student_batch_size = args.batch_size
    if distill_reader is not None:
        first_loader_cfg = distill_reader.rows[0].get("loader_config") or {}
        distill_source_batch_size = int(first_loader_cfg.get("batch_size", args.batch_size))
        distill_student_batch_size = (
            args.distill_split_batch_size if args.distill_split_batch_size > 0
            else distill_source_batch_size
        )
    val_combine_batches = args.val_distill_combine_batches or args.distill_combine_batches
    distill_pad_to = 0
    if distill_reader is not None:
        min_pad_to = distill_reader.max_masked_tokens * args.distill_combine_batches
        if val_reader is not None:
            min_pad_to = max(min_pad_to, val_reader.max_masked_tokens * val_combine_batches)
        distill_pad_to = args.distill_pad_to or min_pad_to
        if distill_pad_to < min_pad_to:
            raise SystemExit(
                f"--distill_pad_to={distill_pad_to} is smaller than manifest max masked rows "
                f"{distill_reader.max_masked_tokens} * combine "
                f"{args.distill_combine_batches} = {min_pad_to}")

    has_gpu = any(getattr(device, "platform", None) == "gpu" for device in jax.devices())
    use_dpa = args.attention != "manual" and hasattr(jax.nn, "dot_product_attention")
    attention_impl = None if args.attention == "auto" else (
        args.attention if args.attention in ("xla", "cudnn") else None
    )
    if args.attention == "cudnn" and not has_gpu:
        print("[warn] --attention=cudnn requested but JAX sees no GPU; using manual attention")
        use_dpa = False
    if args.dtype == "fp8" and args.fp8_matmul == "scaled":
        if not hasattr(jax.nn, "scaled_matmul"):
            raise SystemExit("JAX scaled FP8 requires jax.nn.scaled_matmul")
        if not hasattr(jnp, "float8_e8m0fnu"):
            raise SystemExit("JAX scaled FP8 requires jnp.float8_e8m0fnu scales")
    if args.dtype == "fp8" and args.fp8_matmul == "te":
        if args.fp8_format != "e4m3fn":
            raise SystemExit("Transformer Engine JAX FP8 path currently requires --fp8_format=e4m3fn")
        _preload_te_cuda_libs()
        try:
            from transformer_engine.jax.dense import dense as te_dense_fn
            from transformer_engine.jax.quantize import QuantizerFactory, ScalingMode
        except Exception as exc:
            lib_hint = ":".join(
                os.path.join(site_dir, "nvidia", pkg, "lib")
                for site_dir in site.getsitepackages()
                for pkg in ("cublas", "cuda_runtime", "cudnn", "curand", "nccl", "nvtx")
                if os.path.isdir(os.path.join(site_dir, "nvidia", pkg, "lib"))
            )
            prefix = sys.prefix
            raise SystemExit(
                "Could not import Transformer Engine JAX. In this local env the fallback is to "
                "launch with CUDA library paths, e.g. "
                f"LD_LIBRARY_PATH={lib_hint}:$LD_LIBRARY_PATH "
                f"{prefix}/bin/python tools/bench_jax_esmc.py ... "
                f"Original import error: {exc}"
            ) from exc
        te_dense = te_dense_fn
        if args.fp8_te_scaling == "mxfp8":
            te_scaling_mode = ScalingMode.MXFP8_1D_SCALING
            te_bwd_dtype = fp8_dtype
            te_scaling = "MXFP8BlockScaling"
        else:
            te_scaling_mode = ScalingMode.CURRENT_TENSOR_SCALING
            te_bwd_dtype = jnp.float8_e5m2
            te_scaling = "Float8CurrentScaling"
        te_quantizer_set = QuantizerFactory.create_set(
            scaling_mode=te_scaling_mode,
            fwd_dtype=fp8_dtype,
            bwd_dtype=te_bwd_dtype,
            is_2x2x=True,
        )
    data_name = (
        os.path.abspath(args.distill_manifest)
        if distill_reader is not None
        else ("random" if args.loader == "random" else args.data)
    )
    print(
        f"[jax] devices={jax.devices()} version={jax.__version__} "
        f"dtype={args.dtype} compute_dtype={compute_dtype} "
        f"optimizer={args.optimizer} "
        f"loader={'distill-cache' if distill_reader is not None else args.loader} "
        f"data={data_name} "
        f"attention={('dot_product_attention:' + (attention_impl or 'auto')) if use_dpa else 'manual'} "
        f"fp8_matmul={args.fp8_matmul if args.dtype == 'fp8' else '-'} "
        f"fp8_backward={args.fp8_backward if args.dtype == 'fp8' and args.fp8_matmul == 'scaled' else '-'} "
        f"te_scaling={te_scaling or '-'} "
        f"fp8_head={'include' if args.fp8_include_head else 'skip'}",
        flush=True,
    )

    def split_key(key):
        key, sub = random.split(key)
        return key, sub

    ffn_hidden = int(math.ceil(((8.0 / 3.0) * args.d_model) / 256.0) * 256)
    residual_scale = math.sqrt(args.n_layers / 36.0)

    def init_weight(key, shape, role="linear", scale=None):
        if scale is not None:
            return (random.normal(key, shape, dtype=jnp.float32) * scale).astype(jnp.float32)
        if args.init_scheme == "torch_default":
            if role == "embedding":
                return random.normal(key, shape, dtype=jnp.float32).astype(jnp.float32)
            limit = shape[0] ** -0.5
            return random.uniform(
                key, shape, dtype=jnp.float32, minval=-limit, maxval=limit
            ).astype(jnp.float32)
        if args.init_scheme == "llama_normal":
            return (
                random.normal(key, shape, dtype=jnp.float32) * args.init_std
            ).astype(jnp.float32)
        if args.init_scheme == "gpt2_residual_scaled":
            std = args.init_std
            if role in {"attn_out", "ffn_out"}:
                std = std / math.sqrt(2.0 * args.n_layers)
            return (random.normal(key, shape, dtype=jnp.float32) * std).astype(jnp.float32)
        scale = shape[0] ** -0.5
        return (random.normal(key, shape, dtype=jnp.float32) * scale).astype(jnp.float32)

    def init_layer(key):
        p = {}
        p["ln1_g"] = jnp.ones((args.d_model,), jnp.float32)
        p["ln1_b"] = jnp.zeros((args.d_model,), jnp.float32)
        key, k = split_key(key)
        p["qkv_w"] = init_weight(k, (args.d_model, 3 * args.d_model), role="attn_qkv")
        p["q_ln_g"] = jnp.ones((args.d_model,), jnp.float32)
        p["k_ln_g"] = jnp.ones((args.d_model,), jnp.float32)
        key, k = split_key(key)
        p["out_w"] = init_weight(k, (args.d_model, args.d_model), role="attn_out")
        p["ln2_g"] = jnp.ones((args.d_model,), jnp.float32)
        p["ln2_b"] = jnp.zeros((args.d_model,), jnp.float32)
        key, k = split_key(key)
        p["ffn1_w"] = init_weight(k, (args.d_model, 2 * ffn_hidden), role="ffn_in")
        key, k = split_key(key)
        p["ffn2_w"] = init_weight(k, (ffn_hidden, args.d_model), role="ffn_out")
        return key, p

    def init_params(seed):
        key = random.PRNGKey(seed)
        params = {}
        key, k = split_key(key)
        params["embed"] = init_weight(k, (args.vocab_size, args.d_model), role="embedding")
        layers = []
        for _ in range(args.n_layers):
            key, layer = init_layer(key)
            layers.append(layer)
        params["layers"] = layers
        params["final_g"] = jnp.ones((args.d_model,), jnp.float32)
        key, k = split_key(key)
        params["head_dense_w"] = init_weight(k, (args.d_model, args.d_model), role="head_dense")
        params["head_dense_b"] = jnp.zeros((args.d_model,), jnp.float32)
        params["head_norm_g"] = jnp.ones((args.d_model,), jnp.float32)
        params["head_norm_b"] = jnp.zeros((args.d_model,), jnp.float32)
        key, k = split_key(key)
        params["head_out_w"] = init_weight(k, (args.d_model, args.vocab_size), role="head_out")
        params["head_out_b"] = jnp.zeros((args.vocab_size,), jnp.float32)
        return params

    def expand_moe_params(params, seed: int):
        if not moe_enabled:
            return params
        layers = []
        for layer_idx, layer in enumerate(params["layers"]):
            if layer_idx not in moe_layer_indices:
                layers.append(layer)
                continue
            base_ffn1 = layer["ffn1_w"]
            base_ffn2 = layer["ffn2_w"]
            expert_ffn1 = []
            expert_ffn2 = []
            for expert_idx in range(args.moe_num_experts):
                if expert_idx == 0:
                    expert_ffn1.append(base_ffn1)
                    expert_ffn2.append(base_ffn2)
                    continue
                k1 = random.PRNGKey(seed + 10_003 * (layer_idx + 1) + 101 * expert_idx)
                k2 = random.PRNGKey(seed + 20_011 * (layer_idx + 1) + 131 * expert_idx)
                noise1 = init_weight(k1, base_ffn1.shape, role="ffn_in")
                noise2 = init_weight(k2, base_ffn2.shape, role="ffn_out")
                expert_ffn1.append(
                    (base_ffn1 + args.moe_perturb_factor * noise1).astype(jnp.float32)
                )
                expert_ffn2.append(
                    (base_ffn2 + args.moe_perturb_factor * noise2).astype(jnp.float32)
                )

            kr = random.PRNGKey(seed + 30_017 * (layer_idx + 1))
            router_w = (
                random.normal(
                    kr,
                    (args.d_model, args.moe_num_experts),
                    dtype=jnp.float32,
                ) * args.moe_router_init_std
            ).astype(jnp.float32)
            router_b = jnp.zeros((args.moe_num_experts,), dtype=jnp.float32)

            new_layer = {
                k: v for k, v in layer.items()
                if k not in {"ffn1_w", "ffn2_w"}
            }
            new_layer["moe"] = {
                "router_w": router_w,
                "router_b": router_b,
                "ffn1_w": jnp.stack(expert_ffn1, axis=0),
                "ffn2_w": jnp.stack(expert_ffn2, axis=0),
            }
            layers.append(new_layer)
        return {**params, "layers": layers}

    def noise_tree_like(template, seed: int, mode: str):
        key = random.PRNGKey(seed)

        def walk(x):
            nonlocal key
            if isinstance(x, dict):
                return {k: walk(x[k]) for k in x}
            if isinstance(x, list):
                return [walk(v) for v in x]
            key, k = random.split(key)
            if mode == "param_std_uniform":
                return random.uniform(k, x.shape, dtype=jnp.float32, minval=-1.0, maxval=1.0)
            return random.normal(k, x.shape, dtype=jnp.float32)

        return walk(template)

    def shrink_and_perturb_params(
            loaded, fresh, shrink_factor: float, perturb_factor: float, perturb_mode: str):
        if shrink_factor == 1.0 and perturb_factor == 0.0:
            return loaded
        if shrink_factor < 0.0:
            raise SystemExit("--shrink_factor must be >= 0")
        if perturb_factor < 0.0:
            raise SystemExit("--perturb_factor must be >= 0")
        if perturb_mode not in {"fresh_init", "param_std_normal", "param_std_uniform"}:
            raise SystemExit(f"unsupported --perturb_mode {perturb_mode}")
        noise = (
            fresh if perturb_mode == "fresh_init"
            else noise_tree_like(loaded, args.seed + 1_000_003, perturb_mode)
        )

        def transform(path, x, z):
            name = path[-1] if path else ""
            is_weight = name == "embed" or name.endswith("_w")
            if not is_weight:
                return x
            if perturb_mode == "fresh_init":
                delta = z * perturb_factor
            else:
                scale = jnp.std(x.astype(jnp.float32)) * perturb_factor
                delta = z * scale
            return (x * shrink_factor + delta).astype(jnp.float32)

        def walk(path, x, z):
            if isinstance(x, dict):
                return {k: walk(path + (k,), x[k], z[k]) for k in x}
            if isinstance(x, list):
                return [walk(path + (str(i),), xi, zi) for i, (xi, zi) in enumerate(zip(x, z))]
            return transform(path, x, z)

        return walk((), loaded, noise)

    def layer_norm(x, g, b=None, eps=1e-5):
        xf = x.astype(jnp.float32)
        mean = jnp.mean(xf, axis=-1, keepdims=True)
        var = jnp.mean((xf - mean) ** 2, axis=-1, keepdims=True)
        y = (xf - mean) * jax.lax.rsqrt(var + eps)
        y = y * g
        if b is not None:
            y = y + b
        return y.astype(compute_dtype)

    def fp8_quantize(x):
        x = x.astype(compute_dtype)
        if args.fp8_amax_target <= 0:
            return x.astype(fp8_dtype), jnp.asarray(1.0, jnp.float32)
        amax = jnp.max(jnp.abs(x)).astype(jnp.float32)
        target = min(args.fp8_amax_target, fp8_max)
        scale = jax.lax.stop_gradient(jnp.maximum(amax / target, 1.0e-12))
        q = jnp.clip(x / scale.astype(compute_dtype), -target, target).astype(fp8_dtype)
        return q, scale

    def fp8_block_quantize_k(x):
        """Quantize the last dimension in E8M0-scaled blocks for jax.nn.scaled_matmul."""
        block = args.fp8_block_size
        k = x.shape[-1]
        if k % block != 0:
            raise ValueError(f"scaled FP8 requires K={k} divisible by block size {block}")
        xf = x.astype(jnp.float32)
        xb = xf.reshape(*xf.shape[:-1], k // block, block)
        amax = jnp.max(jnp.abs(xb), axis=-1, keepdims=True)
        raw_scale = amax / jnp.asarray(fp8_max, jnp.float32)
        raw_scale = jnp.where(amax > 0, raw_scale, jnp.ones_like(raw_scale))
        # Blackwell MXFP8 uses E8M0 scale metadata, so use power-of-two scales and
        # round upward to avoid saturation from scale rounding.
        pow2_scale = jnp.exp2(jnp.ceil(jnp.log2(jnp.maximum(raw_scale, 1.0e-30))))
        q = jnp.clip(xb / pow2_scale, -fp8_max, fp8_max).astype(fp8_dtype)
        scales = pow2_scale[..., 0].astype(jnp.float8_e8m0fnu)
        return q.reshape(x.shape), scales

    def fp8_scaled_contract_forward(lhs, rhs_rows):
        """Compute lhs @ rhs_rows.T with block-scaled FP8 inputs and FP32 accumulation."""
        if lhs.shape[-1] != rhs_rows.shape[-1]:
            raise ValueError(
                f"scaled FP8 contraction dimension mismatch: {lhs.shape[-1]} vs {rhs_rows.shape[-1]}"
            )
        out_features = rhs_rows.shape[0]
        xq, x_scales = fp8_block_quantize_k(lhs)
        wq, w_scales = fp8_block_quantize_k(rhs_rows)
        return jax.nn.scaled_matmul(
            xq[None, :, :],
            wq[None, :, :],
            x_scales[None, :, :],
            w_scales[None, :, :],
            preferred_element_type=jnp.float32,
        )[0].reshape(lhs.shape[0], out_features)

    def fp8_scaled_linear_forward(x2, w):
        return fp8_scaled_contract_forward(x2, w.T)

    @jax.custom_vjp
    def fp8_scaled_linear_core(x2, w):
        return fp8_scaled_linear_forward(x2, w)

    def fp8_scaled_linear_fwd(x2, w):
        return fp8_scaled_linear_forward(x2, w), (x2, w)

    def fp8_scaled_linear_bwd(res, grad_y):
        x2, w = res
        gy = grad_y.astype(jnp.float32)
        if args.fp8_backward == "scaled" and gy.shape[-1] % args.fp8_block_size == 0:
            grad_x = fp8_scaled_contract_forward(gy.astype(compute_dtype), w.astype(compute_dtype))
        else:
            grad_x = gy @ w.T.astype(jnp.float32)

        contract_dim = x2.shape[0]
        if args.fp8_backward == "scaled" and contract_dim % args.fp8_block_size == 0:
            grad_w = fp8_scaled_contract_forward(
                x2.astype(compute_dtype).T,
                gy.astype(compute_dtype).T,
            )
        else:
            grad_w = x2.astype(jnp.float32).T @ gy
        return grad_x.astype(x2.dtype), grad_w.astype(jnp.float32)

    fp8_scaled_linear_core.defvjp(fp8_scaled_linear_fwd, fp8_scaled_linear_bwd)

    def linear(x, w, b=None, *, use_fp8=True):
        if args.dtype == "fp8" and use_fp8:
            if args.fp8_matmul == "te":
                in_features, out_features = w.shape
                x2 = x.reshape((-1, in_features)).astype(compute_dtype)
                y = te_dense(
                    x2,
                    w.astype(compute_dtype),
                    contracting_dims=((1,), (0,)),
                    quantizer_set=te_quantizer_set,
                ).astype(compute_dtype)
                y = y.reshape(*x.shape[:-1], out_features)
            elif args.fp8_matmul == "scaled":
                in_features, out_features = w.shape
                x2 = x.reshape((-1, in_features))
                y = fp8_scaled_linear_core(x2, w).astype(compute_dtype)
                y = y.reshape(*x.shape[:-1], out_features)
            else:
                xq, sx = fp8_quantize(x)
                wq, sw = fp8_quantize(w)
                y = jnp.matmul(xq, wq).astype(compute_dtype)
                y = y * (sx * sw).astype(compute_dtype)
        else:
            y = jnp.matmul(x.astype(compute_dtype), w.astype(compute_dtype))
        if b is not None:
            y = y + b.astype(compute_dtype)
        return y.astype(compute_dtype)

    def make_rotary_cache():
        pos = jnp.arange(args.seq_len, dtype=jnp.float32)
        inv_freq = 1.0 / (
            10000.0 ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim)
        )
        freqs = jnp.outer(pos, inv_freq)
        cos = jnp.concatenate((jnp.cos(freqs), jnp.cos(freqs)), axis=-1).astype(compute_dtype)
        sin = jnp.concatenate((jnp.sin(freqs), jnp.sin(freqs)), axis=-1).astype(compute_dtype)
        return cos[None, :, None, :], sin[None, :, None, :]

    rotary_cos, rotary_sin = make_rotary_cache()

    def rotate_half(x):
        x1, x2 = jnp.split(x, 2, axis=-1)
        return jnp.concatenate((-x2, x1), axis=-1)

    def apply_rotary(q, k):
        return (
            q * rotary_cos + rotate_half(q) * rotary_sin,
            k * rotary_cos + rotate_half(k) * rotary_sin,
        )

    def attention(q, k, v, seq_id):
        q = q.astype(compute_dtype)
        k = k.astype(compute_dtype)
        v = v.astype(compute_dtype)
        mask = None
        if seq_id is not None:
            valid = seq_id >= 0
            same = seq_id[:, :, None] == seq_id[:, None, :]
            pair_valid = valid[:, :, None] & valid[:, None, :]
            mask = (same & pair_valid)[:, None, :, :]
        if use_dpa:
            return jax.nn.dot_product_attention(
                q, k, v, mask=mask, is_causal=False, implementation=attention_impl)
        scale = head_dim ** -0.5
        scores = jnp.einsum("bthd,bshd->bhts", q, k).astype(jnp.float32) * scale
        if mask is not None:
            scores = jnp.where(mask, scores, jnp.asarray(-1.0e30, jnp.float32))
        probs = jax.nn.softmax(scores, axis=-1).astype(compute_dtype)
        return jnp.einsum("bhts,bshd->bthd", probs, v)

    def zero_moe_aux():
        z = jnp.asarray(0.0, jnp.float32)
        return {
            "moe_load_balance_loss": z,
            "moe_router_entropy": z,
            "moe_router_load_min": z,
            "moe_router_load_max": z,
            "moe_router_prob_min": z,
            "moe_router_prob_max": z,
            "moe_tokens_dropped_frac": z,
            "moe_router_z_loss": z,
            "moe_router_ce": z,
            "moe_router_acc": z,
            "moe_cluster_oracle_frac": z,
            "moe_cluster_target_min": z,
            "moe_cluster_target_max": z,
            "moe_layer_count": z,
        }

    def moe_ffn_apply(layer, h, cluster_expert_targets=None):
        moe = layer["moe"]
        batch_size, seq_len, d_model = h.shape
        n_tokens = batch_size * seq_len
        n_experts = args.moe_num_experts
        capacity = max(
            1,
            int(math.ceil((n_tokens * args.moe_capacity_factor) / n_experts)),
        )

        h_flat = h.reshape((n_tokens, d_model))
        def add_router_jitter(logits):
            if args.moe_router_noise <= 0.0:
                return logits
            token_ids = jnp.arange(n_tokens, dtype=jnp.float32)[:, None]
            expert_ids = jnp.arange(n_experts, dtype=jnp.float32)[None, :]
            hashed = jnp.sin(
                (token_ids + 1.0)
                * (expert_ids + 1.0)
                * jnp.asarray(12.9898, jnp.float32)
                + jnp.asarray(float(args.seed) * 0.017, jnp.float32)
            ) * jnp.asarray(43758.5453, jnp.float32)
            jitter = (hashed - jnp.floor(hashed) - 0.5) * 2.0
            return logits + jitter * jnp.asarray(
                args.moe_router_noise, jnp.float32
            )

        router_logits = linear(
            h_flat,
            moe["router_w"],
            moe["router_b"],
            use_fp8=False,
        ).astype(jnp.float32)
        router_logits = add_router_jitter(router_logits)
        router_logits_aux = router_logits
        if not args.moe_router_aux_backprop_hidden:
            router_logits_aux = linear(
                jax.lax.stop_gradient(h_flat),
                moe["router_w"],
                moe["router_b"],
                use_fp8=False,
            ).astype(jnp.float32)
            router_logits_aux = add_router_jitter(router_logits_aux)
        router_probs = jax.nn.softmax(router_logits, axis=-1)
        router_probs_aux = jax.nn.softmax(router_logits_aux, axis=-1)
        router_expert_idx = jnp.argmax(router_probs, axis=-1)
        target_flat = None
        target_valid = None
        if cluster_expert_targets is not None and args.moe_cluster_routing == "oracle_token":
            target_flat = cluster_expert_targets.reshape((n_tokens,))
            target_valid = (target_flat >= 0) & (target_flat < n_experts)
            expert_idx = jnp.where(target_valid, target_flat, router_expert_idx)
        else:
            expert_idx = router_expert_idx
        expert_mask = jax.lax.stop_gradient(
            jax.nn.one_hot(expert_idx, n_experts, dtype=jnp.float32)
        )

        def router_supervision():
            if target_flat is None or target_valid is None:
                return (
                    jnp.asarray(0.0, jnp.float32),
                    jnp.asarray(0.0, jnp.float32),
                    jnp.asarray(0.0, jnp.float32),
                    jnp.asarray(0.0, jnp.float32),
                    jnp.asarray(0.0, jnp.float32),
                )
            valid_f = target_valid.astype(jnp.float32)
            denom = jnp.maximum(jnp.sum(valid_f), jnp.asarray(1.0, jnp.float32))
            safe_target = jnp.where(target_valid, target_flat, 0)
            logp = jax.nn.log_softmax(router_logits_aux, axis=-1)
            nll = -jnp.take_along_axis(logp, safe_target[:, None], axis=-1)[:, 0]
            ce = jnp.sum(nll * valid_f) / denom
            pred = jnp.argmax(router_probs_aux, axis=-1)
            acc = jnp.sum((pred == safe_target).astype(jnp.float32) * valid_f) / denom
            frac = jnp.sum(valid_f) / jnp.asarray(n_tokens, jnp.float32)
            target_counts = jnp.sum(
                jax.nn.one_hot(safe_target, n_experts, dtype=jnp.float32) * valid_f[:, None],
                axis=0,
            )
            target_frac = target_counts / denom
            return (
                ce.astype(jnp.float32),
                acc.astype(jnp.float32),
                frac.astype(jnp.float32),
                jnp.min(target_frac).astype(jnp.float32),
                jnp.max(target_frac).astype(jnp.float32),
            )

        router_ce, router_acc, oracle_frac, target_min, target_max = router_supervision()

        def apply_experts(expert_inputs):
            expert_outputs = []
            for expert_id in range(args.moe_num_experts):
                ff = linear(
                    expert_inputs[expert_id],
                    moe["ffn1_w"][expert_id],
                    use_fp8=False,
                )
                gate, val = jnp.split(ff, 2, axis=-1)
                ff = (
                    jax.nn.silu(gate.astype(jnp.float32)) * val.astype(jnp.float32)
                ).astype(compute_dtype)
                out = linear(
                    ff,
                    moe["ffn2_w"][expert_id],
                    use_fp8=False,
                )
                expert_outputs.append(out)
            return jnp.stack(expert_outputs, axis=0)

        if args.moe_routing == "soft":
            expert_inputs = jnp.broadcast_to(
                h_flat.astype(compute_dtype)[None, :, :],
                (n_experts, n_tokens, d_model),
            )
            expert_outputs = apply_experts(expert_inputs)
            out_flat = jnp.zeros((n_tokens, d_model), dtype=compute_dtype)
            for expert_id in range(args.moe_num_experts):
                out_flat = out_flat + (
                    router_probs[:, expert_id:expert_id + 1].astype(compute_dtype)
                    * expert_outputs[expert_id].astype(compute_dtype)
                )

            prob_frac = jnp.mean(router_probs_aux, axis=0)
            load_frac = prob_frac
            load_balance = n_experts * jnp.sum(prob_frac * prob_frac) - 1.0
            entropy = -jnp.mean(
                jnp.sum(
                    router_probs_aux * jnp.log(jnp.maximum(router_probs_aux, 1.0e-9)),
                    axis=-1,
                )
            )
            z_loss = jnp.mean(jax.nn.logsumexp(router_logits_aux, axis=-1) ** 2)
            aux = {
                "moe_load_balance_loss": load_balance.astype(jnp.float32),
                "moe_router_entropy": entropy.astype(jnp.float32),
                "moe_router_load_min": jnp.min(load_frac).astype(jnp.float32),
                "moe_router_load_max": jnp.max(load_frac).astype(jnp.float32),
                "moe_router_prob_min": jnp.min(prob_frac).astype(jnp.float32),
                "moe_router_prob_max": jnp.max(prob_frac).astype(jnp.float32),
                "moe_tokens_dropped_frac": jnp.asarray(0.0, jnp.float32),
                "moe_router_z_loss": z_loss.astype(jnp.float32),
                "moe_router_ce": router_ce,
                "moe_router_acc": router_acc,
                "moe_cluster_oracle_frac": oracle_frac,
                "moe_cluster_target_min": target_min,
                "moe_cluster_target_max": target_max,
                "moe_layer_count": jnp.asarray(1.0, jnp.float32),
            }
            return out_flat.reshape(batch_size, seq_len, d_model).astype(compute_dtype), aux

        # Switch-style top-1 dispatch. Capacity keeps compute proportional to tokens instead of
        # evaluating every expert on every token. Overflow tokens skip the FFN and are logged.
        position = jnp.cumsum(expert_mask, axis=0) - 1.0
        within_capacity = position < float(capacity)
        dispatch = (
            expert_mask[:, :, None]
            * within_capacity[:, :, None].astype(jnp.float32)
            * jax.nn.one_hot(position.astype(jnp.int32), capacity, dtype=jnp.float32)
        )
        dispatch = jax.lax.stop_gradient(dispatch)
        combine = dispatch

        expert_inputs = jnp.einsum(
            "nd,nec->ecd",
            h_flat.astype(compute_dtype),
            dispatch.astype(compute_dtype),
        )
        expert_outputs = apply_experts(expert_inputs)
        out_flat = jnp.einsum(
            "ecd,nec->nd",
            expert_outputs.astype(compute_dtype),
            combine.astype(compute_dtype),
        )

        load_counts = jnp.sum(dispatch, axis=(0, 2))
        routed_tokens = jnp.maximum(jnp.sum(load_counts), jnp.asarray(1.0, jnp.float32))
        load_frac = load_counts / routed_tokens
        prob_frac = jnp.mean(router_probs_aux, axis=0)
        load_balance = n_experts * jnp.sum(prob_frac * load_frac) - 1.0
        entropy = -jnp.mean(
            jnp.sum(
                router_probs_aux * jnp.log(jnp.maximum(router_probs_aux, 1.0e-9)),
                axis=-1,
            )
        )
        routed_per_token = jnp.sum(dispatch, axis=(1, 2))
        dropped_frac = jnp.mean(1.0 - jnp.minimum(routed_per_token, 1.0))
        z_loss = jnp.mean(jax.nn.logsumexp(router_logits_aux, axis=-1) ** 2)

        aux = {
            "moe_load_balance_loss": load_balance.astype(jnp.float32),
            "moe_router_entropy": entropy.astype(jnp.float32),
            "moe_router_load_min": jnp.min(load_frac).astype(jnp.float32),
            "moe_router_load_max": jnp.max(load_frac).astype(jnp.float32),
            "moe_router_prob_min": jnp.min(prob_frac).astype(jnp.float32),
            "moe_router_prob_max": jnp.max(prob_frac).astype(jnp.float32),
            "moe_tokens_dropped_frac": dropped_frac.astype(jnp.float32),
            "moe_router_z_loss": z_loss.astype(jnp.float32),
            "moe_router_ce": router_ce,
            "moe_router_acc": router_acc,
            "moe_cluster_oracle_frac": oracle_frac,
            "moe_cluster_target_min": target_min,
            "moe_cluster_target_max": target_max,
            "moe_layer_count": jnp.asarray(1.0, jnp.float32),
        }
        return out_flat.reshape(batch_size, seq_len, d_model).astype(compute_dtype), aux

    def block_apply(layer, x, seq_id, cluster_expert_targets=None):
        h = layer_norm(x, layer["ln1_g"], layer["ln1_b"])
        qkv = linear(h, layer["qkv_w"])
        q, k, v = jnp.split(qkv, 3, axis=-1)
        q = layer_norm(q, layer["q_ln_g"], None)
        k = layer_norm(k, layer["k_ln_g"], None)
        batch_size, seq_len = q.shape[:2]
        q = q.reshape(batch_size, seq_len, args.n_heads, head_dim)
        k = k.reshape(batch_size, seq_len, args.n_heads, head_dim)
        v = v.reshape(batch_size, seq_len, args.n_heads, head_dim)
        q, k = apply_rotary(q, k)
        attn = attention(q, k, v, seq_id).reshape(batch_size, seq_len, args.d_model)
        x = x + linear(attn, layer["out_w"]) / jnp.asarray(residual_scale, compute_dtype)

        h = layer_norm(x, layer["ln2_g"], layer["ln2_b"])
        if "moe" in layer:
            ff_out, moe_aux = moe_ffn_apply(layer, h, cluster_expert_targets)
        else:
            ff = linear(h, layer["ffn1_w"])
            gate, val = jnp.split(ff, 2, axis=-1)
            ff = (jax.nn.silu(gate.astype(jnp.float32)) * val.astype(jnp.float32)).astype(compute_dtype)
            ff_out = linear(ff, layer["ffn2_w"])
            moe_aux = zero_moe_aux()
        x = x + ff_out / jnp.asarray(residual_scale, compute_dtype)
        return x.astype(compute_dtype), moe_aux

    block_fn = jax.checkpoint(block_apply) if args.remat else block_apply

    def regression_head(params, x):
        h = linear(
            x,
            params["head_dense_w"],
            params["head_dense_b"],
            use_fp8=args.fp8_include_head,
        )
        h = jax.nn.gelu(h.astype(jnp.float32), approximate=False).astype(compute_dtype)
        h = layer_norm(h, params["head_norm_g"], params["head_norm_b"])
        return linear(
            h,
            params["head_out_w"],
            params["head_out_b"],
            use_fp8=args.fp8_include_head,
        ).astype(jnp.float32)

    def encode_hidden(params, input_ids, seq_id, cluster_expert_targets=None):
        x = params["embed"][input_ids].astype(compute_dtype)
        moe_sums = zero_moe_aux()
        for layer in params["layers"]:
            x, layer_aux = block_fn(layer, x, seq_id, cluster_expert_targets)
            moe_sums = {k: moe_sums[k] + layer_aux[k] for k in moe_sums}
        x = layer_norm(x, params["final_g"], None)
        denom = jnp.maximum(moe_sums["moe_layer_count"], jnp.asarray(1.0, jnp.float32))
        moe_aux = {
            k: (v / denom if k != "moe_layer_count" else v)
            for k, v in moe_sums.items()
        }
        return x, moe_aux

    def forward(params, input_ids, seq_id, cluster_expert_targets=None):
        x, moe_aux = encode_hidden(params, input_ids, seq_id, cluster_expert_targets)
        return regression_head(params, x), moe_aux

    def make_data_loader(batches_needed):
        if distill_reader is not None:
            return distill_reader.iter_batches(
                repeat=True,
                combine_batches=args.distill_combine_batches,
                split_batch_size=args.distill_split_batch_size,
            )
        loader_mask_rate = 0.0 if diffusion_lm_enabled else args.mask_rate
        if args.loader == "random":
            loader = data_numpy.make_random_loader(
                batch_size=args.batch_size,
                max_len=args.seq_len,
                vocab_size=args.vocab_size,
                mask_rate=loader_mask_rate,
                mask_strategy=args.mask_strategy,
                seed=args.seed,
                steps=max(1, batches_needed),
            )
        elif args.loader == "packed":
            dataset_steps = max(1, batches_needed * args.batch_size)
            loader = data_numpy.make_packed_loader(
                args.data,
                batch_size=args.batch_size,
                max_len=args.seq_len,
                mask_rate=loader_mask_rate,
                mask_strategy=args.mask_strategy,
                seed=args.seed,
                steps=dataset_steps,
            )
        elif args.loader == "clustered":
            dataset_steps = max(1, batches_needed * args.batch_size)
            loader = data_numpy.make_clustered_loader(
                args.data,
                np.load(args.data + ".cluster_offsets.npy"),
                np.load(args.data + ".cluster_members.npy"),
                batch_size=args.batch_size,
                members_per_cluster=args.members_per_cluster,
                min_members=args.min_members,
                max_len=args.seq_len,
                mask_rate=loader_mask_rate,
                mask_strategy=args.mask_strategy,
                seed=args.seed,
                steps=dataset_steps,
            )
        else:
            raise ValueError(f"unknown loader {args.loader}")

        if args.prefetch_batches <= 0:
            return loader
        it = iter(loader)
        return [next(it) for _ in range(args.prefetch_batches)]

    def batch_source(prepared):
        if isinstance(prepared, list):
            i = 0
            while True:
                yield prepared[i % len(prepared)]
                i += 1
        else:
            while True:
                for batch_np in prepared:
                    yield batch_np

    def _block_jax_batch(batch):
        return jax.tree_util.tree_map(
            lambda x: x.block_until_ready() if hasattr(x, "block_until_ready") else x,
            batch,
        )

    def map_cluster_ids_np(
        cluster_ids: np.ndarray,
        *,
        map_ids: np.ndarray | None,
        map_experts: np.ndarray | None,
        map_path: str,
        hash_fallback: bool,
        num_experts: int,
    ) -> np.ndarray:
        if map_ids is None or map_experts is None:
            if not hash_fallback:
                raise ValueError("cluster map is required")
            hashed = (
                cluster_ids.astype(np.int64) * np.int64(1103515245)
                + np.int64(12345 + args.moe_cluster_hash_seed)
            )
            return np.mod(hashed, num_experts).astype(np.int32)
        idx = np.searchsorted(map_ids, cluster_ids)
        hit = (
            (idx < map_ids.shape[0])
            & (map_ids[np.minimum(idx, map_ids.shape[0] - 1)] == cluster_ids)
        )
        if not bool(hit.all()):
            missing = cluster_ids[~hit][:8].tolist()
            raise ValueError(f"cluster map {map_path} missing cluster ids {missing}")
        return map_experts[idx].astype(np.int32, copy=False)

    def token_expert_targets_np(
        batch_np,
        *,
        map_ids: np.ndarray | None,
        map_experts: np.ndarray | None,
        map_path: str,
        hash_fallback: bool,
        num_experts: int,
    ):
        if "segment_cluster_id" not in batch_np:
            return None
        seq_id = np.asarray(batch_np["seq_id"], dtype=np.int64)
        segment_cluster = np.asarray(batch_np["segment_cluster_id"], dtype=np.int64)
        targets = np.full(seq_id.shape, -1, dtype=np.int32)

        for row in range(seq_id.shape[0]):
            valid = seq_id[row] >= 0
            if not bool(valid.any()):
                continue
            seg = seq_id[row, valid]
            cluster = segment_cluster[row, seg]
            valid_cluster = cluster >= 0
            expert = np.full(cluster.shape, -1, dtype=np.int32)
            if bool(valid_cluster.any()):
                expert[valid_cluster] = map_cluster_ids_np(
                    cluster[valid_cluster],
                    map_ids=map_ids,
                    map_experts=map_experts,
                    map_path=map_path,
                    hash_fallback=hash_fallback,
                    num_experts=num_experts,
                )
            row_targets = targets[row]
            row_targets[valid] = expert
            targets[row] = row_targets
        return targets

    def cluster_expert_targets_np(batch_np):
        if args.moe_cluster_routing == "none":
            return None
        return token_expert_targets_np(
            batch_np,
            map_ids=cluster_map_ids,
            map_experts=cluster_map_experts,
            map_path=args.moe_cluster_map_npz,
            hash_fallback=True,
            num_experts=args.moe_num_experts,
        )

    def filter_distill_batch_np(batch_np):
        if not distill_filter_enabled:
            return batch_np
        targets = token_expert_targets_np(
            batch_np,
            map_ids=distill_filter_map_ids,
            map_experts=distill_filter_map_experts,
            map_path=args.distill_filter_cluster_map_npz,
            hash_fallback=False,
            num_experts=1,
        )
        if targets is None:
            raise ValueError("distillation filter requires segment_cluster_id sidecar arrays")
        mask_positions = np.asarray(batch_np["mask_positions"], dtype=np.int64)
        if mask_positions.size == 0:
            return None
        rows = mask_positions[:, 0]
        cols = mask_positions[:, 1]
        keep = targets[rows, cols] == args.distill_filter_expert_id
        kept = int(keep.sum())
        if kept <= 0:
            return None
        out = dict(batch_np)
        labels = np.full_like(np.asarray(batch_np["labels"]), -100)
        kept_pos = mask_positions[keep]
        labels[kept_pos[:, 0], kept_pos[:, 1]] = np.asarray(batch_np["labels"])[
            kept_pos[:, 0],
            kept_pos[:, 1],
        ]
        original_masked = int(mask_positions.shape[0])
        out["labels"] = labels
        out["mask_positions"] = kept_pos
        out["teacher_logits_fp16"] = np.asarray(batch_np["teacher_logits_fp16"])[keep]
        meta = dict(batch_np.get("_distill_meta", {}))
        meta["masked_tokens_unfiltered"] = original_masked
        meta["masked_tokens"] = kept
        meta["distill_filter_expert_id"] = int(args.distill_filter_expert_id)
        meta["distill_filter_kept_frac"] = kept / max(original_masked, 1)
        out["_distill_meta"] = meta
        return out

    def apply_diffusion_corruption_np(
            batch_np, rng: np.random.Generator, *, fixed_t: float | None = None):
        input_ids = np.asarray(batch_np["input_ids"], dtype=np.int64)
        key_padding = np.asarray(batch_np["key_padding_mask"], dtype=np.bool_)
        labels = np.full_like(input_ids, -100)
        corrupted = input_ids.copy()
        maskable = (
            key_padding
            & (input_ids != data_numpy.CLS)
            & (input_ids != data_numpy.PAD)
            & (input_ids != data_numpy.EOS)
            & (input_ids != data_numpy.MASK)
        )
        t = float(
            rng.uniform(args.diffusion_min_t, args.diffusion_max_t)
            if fixed_t is None else fixed_t
        )
        selected = maskable & (rng.random(input_ids.shape) < t)
        labels[selected] = input_ids[selected]
        corrupted[selected] = data_numpy.MASK
        masked_tokens = int(selected.sum())
        maskable_tokens = int(maskable.sum())
        meta = dict(batch_np.get("_diffusion_meta", {}))
        meta.update({
            "diffusion_t": t,
            "diffusion_min_t": args.diffusion_min_t,
            "diffusion_max_t": args.diffusion_max_t,
            "diffusion_masked_tokens": masked_tokens,
            "diffusion_maskable_tokens": maskable_tokens,
            "diffusion_mask_fraction": masked_tokens / max(maskable_tokens, 1),
        })
        return {
            **batch_np,
            "input_ids": corrupted,
            "labels": labels,
            "_diffusion_meta": meta,
        }

    def to_jax_batch(batch_np, *, diffusion_rng=None, diffusion_t: float | None = None):
        if distill_reader is not None:
            padded = pad_distill_arrays(batch_np, distill_pad_to)
            batch = {
                "input_ids": jnp.asarray(padded["input_ids"], dtype=jnp.int32),
                "labels": jnp.asarray(padded["labels"], dtype=jnp.int32),
                "seq_id": jnp.asarray(padded["seq_id"], dtype=jnp.int32),
                "mask_positions": jnp.asarray(padded["mask_positions"], dtype=jnp.int32),
                "teacher_logits": jnp.asarray(padded["teacher_logits_fp16"], dtype=compute_dtype),
                "mask_count": jnp.asarray(padded["mask_count"], dtype=jnp.int32),
            }
            expert_targets = cluster_expert_targets_np(batch_np)
            if expert_targets is not None:
                batch["cluster_expert_targets"] = jnp.asarray(expert_targets, dtype=jnp.int32)
            return batch, int(padded["key_padding_mask"].sum()), padded["_distill_meta"]
        if diffusion_lm_enabled:
            if diffusion_rng is None:
                raise ValueError("diffusion_lm batch conversion requires diffusion_rng")
            batch_np = apply_diffusion_corruption_np(
                batch_np,
                diffusion_rng,
                fixed_t=diffusion_t,
            )
            meta = dict(batch_np["_diffusion_meta"])
            batch = {
                "input_ids": jnp.asarray(batch_np["input_ids"], dtype=jnp.int32),
                "labels": jnp.asarray(batch_np["labels"], dtype=jnp.int32),
                "seq_id": jnp.asarray(batch_np["seq_id"], dtype=jnp.int32),
                "diffusion_t": jnp.asarray(meta["diffusion_t"], dtype=jnp.float32),
                "diffusion_maskable_tokens": jnp.asarray(
                    meta["diffusion_maskable_tokens"], dtype=jnp.float32
                ),
            }
            return batch, int(batch_np["key_padding_mask"].sum()), meta
        return {
            "input_ids": jnp.asarray(batch_np["input_ids"], dtype=jnp.int32),
            "labels": jnp.asarray(batch_np["labels"], dtype=jnp.int32),
            "seq_id": jnp.asarray(batch_np["seq_id"], dtype=jnp.int32),
        }, int(batch_np["key_padding_mask"].sum()), {}

    def to_jax_batch_profile(batch_np, *, diffusion_rng=None, diffusion_t: float | None = None):
        timings = {}
        if distill_reader is not None:
            t0 = time.perf_counter()
            padded = pad_distill_arrays(batch_np, distill_pad_to)
            timings["pad_s"] = time.perf_counter() - t0
            t1 = time.perf_counter()
            batch = {
                "input_ids": jnp.asarray(padded["input_ids"], dtype=jnp.int32),
                "labels": jnp.asarray(padded["labels"], dtype=jnp.int32),
                "seq_id": jnp.asarray(padded["seq_id"], dtype=jnp.int32),
                "mask_positions": jnp.asarray(padded["mask_positions"], dtype=jnp.int32),
                "teacher_logits": jnp.asarray(padded["teacher_logits_fp16"], dtype=compute_dtype),
                "mask_count": jnp.asarray(padded["mask_count"], dtype=jnp.int32),
            }
            expert_targets = cluster_expert_targets_np(batch_np)
            if expert_targets is not None:
                batch["cluster_expert_targets"] = jnp.asarray(expert_targets, dtype=jnp.int32)
            _block_jax_batch(batch)
            timings["h2d_s"] = time.perf_counter() - t1
            return batch, int(padded["key_padding_mask"].sum()), padded["_distill_meta"], timings

        t1 = time.perf_counter()
        if diffusion_lm_enabled:
            if diffusion_rng is None:
                raise ValueError("diffusion_lm batch conversion requires diffusion_rng")
            batch_np = apply_diffusion_corruption_np(
                batch_np,
                diffusion_rng,
                fixed_t=diffusion_t,
            )
            meta = dict(batch_np["_diffusion_meta"])
            batch = {
                "input_ids": jnp.asarray(batch_np["input_ids"], dtype=jnp.int32),
                "labels": jnp.asarray(batch_np["labels"], dtype=jnp.int32),
                "seq_id": jnp.asarray(batch_np["seq_id"], dtype=jnp.int32),
                "diffusion_t": jnp.asarray(meta["diffusion_t"], dtype=jnp.float32),
                "diffusion_maskable_tokens": jnp.asarray(
                    meta["diffusion_maskable_tokens"], dtype=jnp.float32
                ),
            }
            _block_jax_batch(batch)
            timings["h2d_s"] = time.perf_counter() - t1
            return batch, int(batch_np["key_padding_mask"].sum()), meta, timings
        batch = {
            "input_ids": jnp.asarray(batch_np["input_ids"], dtype=jnp.int32),
            "labels": jnp.asarray(batch_np["labels"], dtype=jnp.int32),
            "seq_id": jnp.asarray(batch_np["seq_id"], dtype=jnp.int32),
        }
        _block_jax_batch(batch)
        timings["h2d_s"] = time.perf_counter() - t1
        return batch, int(batch_np["key_padding_mask"].sum()), {}, timings

    def task_loss_and_metrics_fn(params, batch):
        logits, moe_aux = forward(
            params,
            batch["input_ids"],
            batch["seq_id"],
            batch.get("cluster_expert_targets"),
        )
        if distill_reader is not None:
            metrics = jax_distill_loss(
                logits,
                batch["labels"],
                batch["mask_positions"],
                batch["teacher_logits"],
                batch["mask_count"],
                temperature=args.distill_temperature,
                hard_ce_weight=args.hard_ce_weight,
                distill_weight=args.distill_weight,
            )
            if moe_enabled:
                aux_loss = (
                    args.moe_load_balance_weight * moe_aux["moe_load_balance_loss"]
                    + args.moe_z_loss_weight * moe_aux["moe_router_z_loss"]
                    + args.moe_cluster_router_ce_weight * moe_aux["moe_router_ce"]
                )
                metrics = dict(metrics)
                metrics.update(moe_aux)
                metrics["moe_aux_loss"] = aux_loss
                metrics["loss"] = metrics["loss"] + aux_loss
            return metrics["loss"], metrics
        labels = batch["labels"]
        valid = labels >= 0
        safe_labels = jnp.where(valid, labels, 0)
        logp = jax.nn.log_softmax(logits, axis=-1)
        nll = -jnp.take_along_axis(logp, safe_labels[..., None], axis=-1)[..., 0]
        masked_count = jnp.sum(valid)
        nll_sum = jnp.sum(jnp.where(valid, nll, 0.0))
        masked_ce = nll_sum / jnp.maximum(masked_count, 1)
        if diffusion_lm_enabled:
            diffusion_t = jnp.maximum(
                batch["diffusion_t"],
                jnp.asarray(max(args.diffusion_min_t, 1.0e-8), jnp.float32),
            )
            maskable = jnp.maximum(batch["diffusion_maskable_tokens"], 1.0)
            loss = (nll_sum / maskable) / diffusion_t
            mask_fraction = masked_count.astype(jnp.float32) / maskable
            metrics = {
                "loss": loss,
                "mlm_loss": masked_ce,
                "diffusion_elbo_loss": loss,
                "diffusion_masked_ce": masked_ce,
                "diffusion_t": batch["diffusion_t"],
                "diffusion_elbo_weight": mask_fraction / diffusion_t,
                "diffusion_mask_fraction": mask_fraction,
                "diffusion_masked_tokens": masked_count.astype(jnp.float32),
                "diffusion_maskable_tokens": maskable,
            }
        else:
            loss = masked_ce
            metrics = {"loss": loss}
        if moe_enabled:
            aux_loss = (
                args.moe_load_balance_weight * moe_aux["moe_load_balance_loss"]
                + args.moe_z_loss_weight * moe_aux["moe_router_z_loss"]
                + args.moe_cluster_router_ce_weight * moe_aux["moe_router_ce"]
            )
            metrics.update(moe_aux)
            metrics["moe_aux_loss"] = aux_loss
            metrics["loss"] = metrics["loss"] + aux_loss
        return metrics["loss"], metrics

    def l2_sp_metrics(params):
        if args.l2_sp_weight <= 0 or l2_sp_anchor_params is None:
            zero = jnp.asarray(0.0, jnp.float32)
            return {
                "l2_sp_loss": zero,
                "l2_sp_sum_sq": zero,
                "l2_sp_mean_sq": zero,
                "l2_sp_rms": zero,
                "l2_sp_params": zero,
            }

        def rec(path, p, anchor):
            if isinstance(p, dict):
                children = [rec(path + (k,), p[k], anchor[k]) for k in p]
            elif isinstance(p, list):
                children = [
                    rec(path + (i,), pp, aa)
                    for i, (pp, aa) in enumerate(zip(p, anchor))
                ]
            else:
                if not trainable_for_path(path):
                    return jnp.asarray(0.0, jnp.float32), jnp.asarray(0.0, jnp.float32)
                delta = p.astype(jnp.float32) - anchor.astype(jnp.float32)
                return (
                    jnp.sum(jnp.square(delta)),
                    jnp.asarray(p.size, jnp.float32),
                )
            if not children:
                return jnp.asarray(0.0, jnp.float32), jnp.asarray(0.0, jnp.float32)
            sums, counts = zip(*children)
            return jnp.sum(jnp.stack(sums)), jnp.sum(jnp.stack(counts))

        sum_sq, count = rec((), params, l2_sp_anchor_params)
        mean_sq = sum_sq / jnp.maximum(count, jnp.asarray(1.0, jnp.float32))
        loss = jnp.asarray(0.5 * args.l2_sp_weight, jnp.float32) * sum_sq
        return {
            "l2_sp_loss": loss,
            "l2_sp_sum_sq": sum_sq,
            "l2_sp_mean_sq": mean_sq,
            "l2_sp_rms": jnp.sqrt(mean_sq),
            "l2_sp_params": count,
        }

    def loss_and_metrics_fn(params, batch):
        task_loss, metrics = task_loss_and_metrics_fn(params, batch)
        if args.l2_sp_weight <= 0:
            return task_loss, metrics
        sp_metrics = l2_sp_metrics(params)
        metrics = dict(metrics)
        metrics["task_loss"] = metrics["loss"]
        metrics.update(sp_metrics)
        metrics["loss"] = metrics["loss"] + sp_metrics["l2_sp_loss"]
        return metrics["loss"], metrics

    def zeros_like_tree(tree):
        return jax.tree.map(lambda x: jnp.zeros_like(x), tree)

    def lr_mult_py(position):
        if token_lr_schedule:
            warmup = args.lr_warmup_tokens
            total = args.lr_total_tokens
        else:
            if args.lr_warmup_steps <= 0:
                return 1.0
            warmup = args.lr_warmup_steps
            total = args.lr_total_steps or args.steps
        return lr_multiplier(
            position,
            warmup,
            total,
            min_frac=args.lr_min_frac,
            schedule=args.lr_schedule,
            decay_frac=args.lr_decay_frac,
        )

    def trainable_for_path(path):
        if args.trainable_scope == "all":
            return True
        if "moe" not in path:
            return False
        leaf = path[-1] if path else None
        if args.trainable_scope == "moe":
            return True
        if args.trainable_scope == "moe_experts":
            return leaf in {"ffn1_w", "ffn2_w"}
        if args.trainable_scope == "moe_router":
            return leaf in {"router_w", "router_b"}
        raise AssertionError(args.trainable_scope)

    def zero_frozen_grads(grads):
        def rec(g, path=()):
            if isinstance(g, dict):
                return {k: rec(g[k], path + (k,)) for k in g}
            if isinstance(g, list):
                return [rec(v, path + (i,)) for i, v in enumerate(g)]
            if trainable_for_path(path):
                return g
            return jnp.zeros_like(g)
        return rec(grads)

    def count_trainable_params(tree):
        def rec(x, path=()):
            if isinstance(x, dict):
                return sum(rec(x[k], path + (k,)) for k in x)
            if isinstance(x, list):
                return sum(rec(v, path + (i,)) for i, v in enumerate(x))
            return int(x.size) if trainable_for_path(path) else 0
        return rec(tree)

    def is_muon_path(path, leaf):
        return (
            leaf.ndim == 2
            and len(path) >= 3
            and path[0] == "layers"
            and path[-1] in {"qkv_w", "out_w", "ffn1_w", "ffn2_w"}
        )

    def weight_decay_for_path(path, leaf, *, single_adamw: bool):
        if args.no_weight_decay_embeddings and path == ("embed",):
            return 0.0
        if not trainable_for_path(path):
            return 0.0
        if not single_adamw and leaf.ndim < 2:
            return 0.0
        return args.weight_decay

    def tree_global_norm(tree):
        leaves = jax.tree.leaves(tree)
        if not leaves:
            return jnp.asarray(0.0, jnp.float32)
        sq = [
            jnp.sum(jnp.square(x.astype(jnp.float32)))
            for x in leaves
        ]
        return jnp.sqrt(jnp.sum(jnp.stack(sq)))

    def clip_grads(grads):
        if args.grad_clip <= 0:
            return grads
        norm = tree_global_norm(grads)
        scale = jnp.minimum(
            jnp.asarray(1.0, jnp.float32),
            jnp.asarray(args.grad_clip, jnp.float32) / (norm + jnp.asarray(1.0e-6, jnp.float32)),
        )
        return jax.tree.map(lambda g: g * scale.astype(g.dtype), grads)

    def zeropower_via_newtonschulz5(g):
        x = g.astype(jnp.bfloat16)
        transposed = x.shape[0] > x.shape[1]
        if transposed:
            x = x.T
        norm = jnp.linalg.norm(x.astype(jnp.float32))
        x = x / jnp.maximum(norm, jnp.asarray(1.0e-7, jnp.float32)).astype(x.dtype)
        a = jnp.asarray(3.4445, x.dtype)
        b = jnp.asarray(-4.7750, x.dtype)
        c = jnp.asarray(2.0315, x.dtype)
        for _ in range(args.muon_ns_steps):
            xx_t = x @ x.T
            x = a * x + (b * xx_t + c * (xx_t @ xx_t)) @ x
        return (x.T if transposed else x).astype(jnp.float32)

    def adamw_update(params, grads, opt, step, lr_mult):
        beta1, beta2, eps = 0.9, 0.95, 1e-8
        lr = jnp.asarray(args.lr, jnp.float32) * lr_mult
        t = step + 1

        def rec(p, g, m, v, path=()):
            if isinstance(p, dict):
                new_p, new_m, new_v = {}, {}, {}
                for k in p:
                    out = rec(p[k], g[k], m[k], v[k], path + (k,))
                    new_p[k], new_m[k], new_v[k] = out
                return new_p, new_m, new_v
            if isinstance(p, list):
                outs = [rec(pp, gg, mm, vv, path + (i,))
                        for i, (pp, gg, mm, vv) in enumerate(zip(p, g, m, v))]
                return [x[0] for x in outs], [x[1] for x in outs], [x[2] for x in outs]

            if not trainable_for_path(path):
                return p, m, v
            new_m = beta1 * m + (1 - beta1) * g
            new_v = beta2 * v + (1 - beta2) * (g * g)
            mhat = new_m / (1 - beta1 ** t)
            vhat = new_v / (1 - beta2 ** t)
            wd = weight_decay_for_path(path, p, single_adamw=True)
            p_new = p - lr * (mhat / (jnp.sqrt(vhat) + eps) + wd * p)
            return p_new, new_m, new_v

        new_params, new_m, new_v = rec(params, grads, opt["m"], opt["v"])
        return new_params, {"m": new_m, "v": new_v}

    def muon_update_tree(params, grads, opt, step, lr_mult):
        beta1, beta2, eps = 0.9, 0.95, 1e-8
        t = step + 1
        muon_lr = jnp.asarray(args.muon_lr, jnp.float32) * lr_mult
        adamw_lr = jnp.asarray(args.adamw_lr, jnp.float32) * lr_mult

        def rec(p, g, adam_m, adam_v, muon_m, path=()):
            if isinstance(p, dict):
                new_p, new_am, new_av, new_mm = {}, {}, {}, {}
                for k in p:
                    out = rec(p[k], g[k], adam_m[k], adam_v[k], muon_m[k], path + (k,))
                    new_p[k], new_am[k], new_av[k], new_mm[k] = out
                return new_p, new_am, new_av, new_mm
            if isinstance(p, list):
                outs = [rec(pp, gg, am, av, mm, path + (i,))
                        for i, (pp, gg, am, av, mm) in enumerate(zip(p, g, adam_m, adam_v, muon_m))]
                return [x[0] for x in outs], [x[1] for x in outs], [x[2] for x in outs], [x[3] for x in outs]

            if not trainable_for_path(path):
                return p, adam_m, adam_v, muon_m
            if is_muon_path(path, p):
                buf = args.muon_momentum * muon_m + g
                update = zeropower_via_newtonschulz5(g + args.muon_momentum * buf)
                p_new = p * (1.0 - muon_lr * args.weight_decay) - muon_lr * update.astype(p.dtype)
                return p_new, adam_m, adam_v, buf

            new_m = beta1 * adam_m + (1 - beta1) * g
            new_v = beta2 * adam_v + (1 - beta2) * (g * g)
            mhat = new_m / (1 - beta1 ** t)
            vhat = new_v / (1 - beta2 ** t)
            weight_decay = weight_decay_for_path(path, p, single_adamw=False)
            p_new = p - adamw_lr * (mhat / (jnp.sqrt(vhat) + eps) + weight_decay * p)
            return p_new, new_m, new_v, muon_m

        new_params, new_adam_m, new_adam_v, new_muon_m = rec(
            params, grads, opt["adam_m"], opt["adam_v"], opt["muon_m"])
        return new_params, {"adam_m": new_adam_m, "adam_v": new_adam_v, "muon_m": new_muon_m}

    def train_step(params, opt, batch, step, lr_mult):
        (loss, metrics), grads = jax.value_and_grad(loss_and_metrics_fn, has_aux=True)(
            params, batch
        )
        grads = zero_frozen_grads(grads)
        grads = clip_grads(grads)
        if args.optimizer == "muon":
            params, opt = muon_update_tree(params, grads, opt, step, lr_mult)
        else:
            params, opt = adamw_update(params, grads, opt, step, lr_mult)
        return params, opt, loss, metrics

    def grad_leaf_stats(g):
        gf = g.astype(jnp.float32)
        finite = jnp.isfinite(gf)
        safe = jnp.where(finite, gf, jnp.asarray(0.0, jnp.float32))
        abs_safe = jnp.abs(safe)
        return jnp.stack([
            jnp.asarray(g.size, jnp.float32),
            jnp.sum(finite.astype(jnp.float32)),
            jnp.sum(jnp.isnan(gf).astype(jnp.float32)),
            jnp.sum(jnp.isinf(gf).astype(jnp.float32)),
            jnp.max(abs_safe),
            jnp.sqrt(jnp.sum(jnp.square(safe))),
        ])

    def grad_debug_step(params, batch):
        (loss, metrics), grads = jax.value_and_grad(loss_and_metrics_fn, has_aux=True)(
            params, batch
        )
        grads = zero_frozen_grads(grads)
        leaf_stats = jax.tree.map(grad_leaf_stats, grads)
        stat_leaves = jax.tree.leaves(leaf_stats)
        total_elems = jnp.sum(jnp.stack([s[0] for s in stat_leaves]))
        finite_elems = jnp.sum(jnp.stack([s[1] for s in stat_leaves]))
        nan_elems = jnp.sum(jnp.stack([s[2] for s in stat_leaves]))
        inf_elems = jnp.sum(jnp.stack([s[3] for s in stat_leaves]))
        max_abs = jnp.max(jnp.stack([s[4] for s in stat_leaves]))
        finite_norm = jnp.sqrt(jnp.sum(jnp.stack([s[5] ** 2 for s in stat_leaves])))
        bad_leaves = jnp.sum(jnp.stack([
            (s[1] < s[0]).astype(jnp.float32) for s in stat_leaves
        ]))
        totals = {
            "total_elems": total_elems,
            "finite_elems": finite_elems,
            "nan_elems": nan_elems,
            "inf_elems": inf_elems,
            "bad_leaves": bad_leaves,
            "max_abs_finite": max_abs,
            "finite_global_norm": finite_norm,
        }
        return loss, metrics, totals, leaf_stats

    train_step_jit = jax.jit(train_step, donate_argnums=(0, 1))
    grad_debug_step_jit = jax.jit(grad_debug_step)
    eval_step_jit = jax.jit(lambda params, batch: task_loss_and_metrics_fn(params, batch)[1])

    def per_token_distill_metrics_fn(params, batch):
        logits, _moe_aux = forward(
            params,
            batch["input_ids"],
            batch["seq_id"],
            batch.get("cluster_expert_targets"),
        )
        teacher = batch["teacher_logits"].astype(jnp.float32)
        vocab = teacher.shape[-1]
        mask_positions = batch["mask_positions"]
        mask_count = batch["mask_count"]
        m = mask_positions.shape[0]
        valid = (jnp.arange(m) < mask_count).astype(jnp.float32)
        rows = mask_positions[:, 0]
        cols = mask_positions[:, 1]
        student = logits[rows, cols, :vocab].astype(jnp.float32)
        target = batch["labels"][rows, cols]
        safe_target = jnp.where(valid > 0, target, 0)

        logp = jax.nn.log_softmax(student, axis=-1)
        nll = -jnp.take_along_axis(logp, safe_target[:, None], axis=-1)[:, 0]

        temp = float(args.distill_temperature)
        s_logp_t = jax.nn.log_softmax(student / temp, axis=-1)
        t_logp_t = jax.nn.log_softmax(teacher / temp, axis=-1)
        s_prob_t = jnp.exp(s_logp_t)
        per_kl = jnp.sum(s_prob_t * (s_logp_t - t_logp_t), axis=-1)
        per_distill_loss = float(args.distill_weight) * (temp ** 2) * per_kl
        per_loss = float(args.hard_ce_weight) * nll + per_distill_loss

        t_logp = jax.nn.log_softmax(teacher, axis=-1)
        teacher_entropy = -jnp.sum(jnp.exp(t_logp) * t_logp, axis=-1)
        student_entropy = -jnp.sum(jnp.exp(logp) * logp, axis=-1)
        return {
            "loss": per_loss,
            "mlm_loss": nll,
            "distill_kl": per_kl,
            "distill_loss": per_distill_loss,
            "teacher_entropy": teacher_entropy,
            "student_entropy": student_entropy,
            "valid": valid,
        }

    per_token_eval_jit = jax.jit(per_token_distill_metrics_fn)

    print("[jax] initializing params", flush=True)
    fresh_params = init_params(args.seed)
    params = fresh_params
    l2_sp_anchor_params = None
    init_checkpoint_format = None
    if args.init_checkpoint:
        init_checkpoint_format = args.init_checkpoint_format
        if init_checkpoint_format == "auto":
            init_checkpoint_format = (
                "moe" if checkpoint_has_moe_tensors(args.init_checkpoint) else "dense"
            )
        print(
            f"[jax] loading init_checkpoint={args.init_checkpoint} "
            f"format={init_checkpoint_format}",
            flush=True,
        )
        if init_checkpoint_format == "moe":
            params = expand_moe_params(fresh_params, args.seed)
            fresh_params = params
        loaded = load_npz_params_like(params, args.init_checkpoint)
        loaded = jax.tree.map(lambda x: jnp.asarray(x, dtype=jnp.float32), loaded)
        if args.l2_sp_weight > 0:
            l2_sp_anchor_params = loaded
        params = shrink_and_perturb_params(
            loaded, fresh_params, args.shrink_factor, args.perturb_factor, args.perturb_mode
        )
        if args.shrink_factor != 1.0 or args.perturb_factor != 0.0:
            print(
                f"[jax] shrink_perturb shrink={args.shrink_factor:g} "
                f"perturb={args.perturb_factor:g} mode={args.perturb_mode} "
                "applied_to=weight_tensors",
                flush=True,
            )
    if not (args.init_checkpoint and init_checkpoint_format == "moe"):
        params = expand_moe_params(params, args.seed)
        if l2_sp_anchor_params is not None:
            l2_sp_anchor_params = expand_moe_params(l2_sp_anchor_params, args.seed)
    if l2_sp_anchor_params is not None:
        l2_sp_anchor_params = jax.tree.map(jax.lax.stop_gradient, l2_sp_anchor_params)
        print(
            f"[jax] l2_sp enabled weight={args.l2_sp_weight:g} "
            f"anchor={args.init_checkpoint} scope=trainable_params",
            flush=True,
        )
    if moe_enabled:
        print(
            f"[jax] moe enabled experts={args.moe_num_experts} top_k={args.moe_top_k} "
            f"routing={args.moe_routing} "
            f"layers={sorted(moe_layer_indices)} capacity_factor={args.moe_capacity_factor:g} "
            f"perturb={args.moe_perturb_factor:g} "
            f"cluster_routing={args.moe_cluster_routing}",
            flush=True,
        )
    n_params = int(sum(x.size for x in jax.tree.leaves(params)))
    n_trainable_params = int(count_trainable_params(params))
    n_params_body = int(
        sum(x.size for layer in params["layers"] for x in jax.tree.leaves(layer))
        + params["final_g"].size
    )
    n_embed = int(params["embed"].size)
    n_head = int(
        params["head_dense_w"].size + params["head_dense_b"].size
        + params["head_norm_g"].size + params["head_norm_b"].size
        + params["head_out_w"].size + params["head_out_b"].size
    )
    if args.trainable_scope != "all":
        print(
            f"[jax] trainable_scope={args.trainable_scope} "
            f"trainable_params={n_trainable_params:,}/{n_params:,}",
            flush=True,
        )

    def export_representative_embeddings():
        reps_path = os.path.abspath(args.embed_reps_npz)
        out_path = os.path.abspath(args.embed_out_npz)
        with np.load(reps_path, allow_pickle=False) as z:
            if "cluster_ids" not in z or "representative_row_ids" not in z:
                raise SystemExit(
                    "--embed_reps_npz must contain cluster_ids and representative_row_ids"
                )
            cluster_ids = np.asarray(z["cluster_ids"], dtype=np.int64)
            row_ids = np.asarray(z["representative_row_ids"], dtype=np.int64)
            cluster_token_weights = np.asarray(
                z["cluster_token_weights"]
                if "cluster_token_weights" in z else np.ones_like(cluster_ids),
                dtype=np.int64,
            )
            cluster_segment_counts = np.asarray(
                z["cluster_segment_counts"]
                if "cluster_segment_counts" in z else np.ones_like(cluster_ids),
                dtype=np.int64,
            )
            reps_metadata = {}
            if "metadata_json" in z:
                try:
                    reps_metadata = json.loads(str(np.asarray(z["metadata_json"]).item()))
                except Exception:
                    reps_metadata = {}
        if cluster_ids.ndim != 1 or row_ids.ndim != 1:
            raise SystemExit("representative arrays must be 1D")
        if cluster_ids.shape[0] != row_ids.shape[0]:
            raise SystemExit("cluster_ids and representative_row_ids lengths differ")
        if cluster_token_weights.shape[0] != cluster_ids.shape[0]:
            raise SystemExit("cluster_token_weights length differs from cluster_ids")
        if cluster_segment_counts.shape[0] != cluster_ids.shape[0]:
            raise SystemExit("cluster_segment_counts length differs from cluster_ids")
        if bool((cluster_ids[1:] <= cluster_ids[:-1]).any()):
            raise SystemExit("cluster_ids must be strictly increasing")
        if args.embed_limit:
            keep = min(args.embed_limit, cluster_ids.shape[0])
            cluster_ids = cluster_ids[:keep]
            row_ids = row_ids[:keep]
            cluster_token_weights = cluster_token_weights[:keep]
            cluster_segment_counts = cluster_segment_counts[:keep]

        corpus_prefix = reps_metadata.get("data_prefix") or args.data
        corpus = data_numpy.PackedCorpus(corpus_prefix)
        if row_ids.size == 0:
            raise SystemExit("no representative rows to embed")
        bad_rows = row_ids[(row_ids < 0) | (row_ids >= corpus.n_seqs)]
        if bad_rows.size:
            raise SystemExit(f"representative row outside corpus range: {bad_rows[:8].tolist()}")

        def make_embedding_batch(start: int):
            batch_rows = row_ids[start:start + args.embed_batch_size]
            n = int(batch_rows.shape[0])
            input_ids = np.full((n, args.seq_len), data_numpy.PAD, dtype=np.int32)
            seq_id = np.full((n, args.seq_len), -1, dtype=np.int32)
            pool_mask = np.zeros((n, args.seq_len), dtype=np.bool_)
            for i, row_id in enumerate(batch_rows):
                ids = np.asarray(corpus.get(int(row_id)), dtype=np.int32)
                if ids.shape[0] > args.seq_len:
                    raise SystemExit(
                        f"row_id={int(row_id)} length={ids.shape[0]} exceeds "
                        f"--seq_len={args.seq_len}"
                    )
                length = int(ids.shape[0])
                input_ids[i, :length] = ids
                seq_id[i, :length] = 0
                if args.embed_pool == "cls":
                    pool_mask[i, 0] = True
                elif args.embed_pool == "mean_tokens":
                    pool_mask[i, :length] = ids != data_numpy.PAD
                else:
                    residue = (
                        (ids != data_numpy.CLS)
                        & (ids != data_numpy.EOS)
                        & (ids != data_numpy.PAD)
                    )
                    if not bool(residue.any()):
                        residue = ids != data_numpy.PAD
                    pool_mask[i, :length] = residue
            return input_ids, seq_id, pool_mask

        @jax.jit
        def embed_step(params, input_ids, seq_id, pool_mask):
            hidden, _ = encode_hidden(params, input_ids, seq_id, None)
            mask = pool_mask[..., None].astype(jnp.float32)
            denom = jnp.maximum(jnp.sum(mask, axis=1), jnp.asarray(1.0, jnp.float32))
            pooled = jnp.sum(hidden.astype(jnp.float32) * mask, axis=1) / denom
            return pooled.astype(jnp.float32)

        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        store_dtype = np.float16 if args.embed_dtype == "float16" else np.float32
        embeddings = np.empty((cluster_ids.shape[0], args.d_model), dtype=store_dtype)
        t0 = time.time()
        for start in range(0, cluster_ids.shape[0], args.embed_batch_size):
            input_ids, seq_id, pool_mask = make_embedding_batch(start)
            pooled = embed_step(
                params,
                jnp.asarray(input_ids, dtype=jnp.int32),
                jnp.asarray(seq_id, dtype=jnp.int32),
                jnp.asarray(pool_mask, dtype=jnp.bool_),
            )
            end = min(start + args.embed_batch_size, cluster_ids.shape[0])
            embeddings[start:end] = np.asarray(pooled, dtype=store_dtype)[:end - start]
            done = end
            if done == cluster_ids.shape[0] or done == args.embed_batch_size or done % 4096 == 0:
                rate = done / max(time.time() - t0, 1.0e-6)
                print(
                    f"[embed] reps={done}/{cluster_ids.shape[0]} "
                    f"rate={rate:.1f}/s elapsed_s={time.time() - t0:.1f}",
                    flush=True,
                )

        metadata = {
            "format": "protein-lm-cluster-representative-embeddings-v1",
            "source_reps_npz": reps_path,
            "source_reps_metadata": reps_metadata,
            "data_prefix": corpus_prefix,
            "model_size": model_size_from_shape(args.d_model, args.n_heads, args.n_layers),
            "d_model": args.d_model,
            "n_heads": args.n_heads,
            "n_layers": args.n_layers,
            "init_checkpoint": os.path.abspath(args.init_checkpoint) if args.init_checkpoint else None,
            "init_checkpoint_source": args.init_checkpoint_source or None,
            "init_checkpoint_format": init_checkpoint_format,
            "embed_pool": args.embed_pool,
            "embed_dtype": args.embed_dtype,
            "seq_len": args.seq_len,
            "clusters": int(cluster_ids.shape[0]),
            "created_unix": int(time.time()),
        }
        tmp = out_path + ".tmp"
        with open(tmp, "wb") as f:
            np.savez(
                f,
                cluster_ids=cluster_ids,
                representative_row_ids=row_ids,
                cluster_token_weights=cluster_token_weights,
                cluster_segment_counts=cluster_segment_counts,
                embeddings=embeddings,
                metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
            )
        os.replace(tmp, out_path)
        print(f"[embed] wrote {out_path}", flush=True)
        print(json.dumps(metadata, indent=2, sort_keys=True), flush=True)

    if embed_enabled:
        export_representative_embeddings()
        return

    run_id = args.run_id
    if not run_id and args.time_limit_s:
        run_id = (
            f"esmc-jax-{args.optimizer}-bs{args.batch_size}-{args.dtype}-"
            f"{int(time.time())}"
        )
    logger = None
    if run_id:
        config_fields = {
            "framework": "jax",
            "size": model_size_from_shape(args.d_model, args.n_heads, args.n_layers),
            "model_size_arg": args.model_size,
            "d_model": args.d_model,
            "n_heads": args.n_heads,
            "n_layers": args.n_layers,
            "head_dim": head_dim,
            "ffn_hidden": ffn_hidden,
            "residual_scale": residual_scale,
            "architecture": "esmc",
            "moe_enabled": moe_enabled,
            "moe_num_experts": args.moe_num_experts if moe_enabled else None,
            "moe_top_k": args.moe_top_k if moe_enabled else None,
            "moe_routing": args.moe_routing if moe_enabled else None,
            "trainable_scope": args.trainable_scope,
            "trainable_params": n_trainable_params,
            "total_params": n_params,
            "moe_layers": args.moe_layers if moe_enabled else None,
            "moe_layer_indices": sorted(moe_layer_indices) if moe_enabled else None,
            "moe_capacity_factor": args.moe_capacity_factor if moe_enabled else None,
            "moe_perturb_factor": args.moe_perturb_factor if moe_enabled else None,
            "moe_load_balance_weight": args.moe_load_balance_weight if moe_enabled else None,
            "moe_z_loss_weight": args.moe_z_loss_weight if moe_enabled else None,
            "moe_router_init_std": args.moe_router_init_std if moe_enabled else None,
            "moe_router_noise": args.moe_router_noise if moe_enabled else None,
            "moe_router_aux_backprop_hidden": (
                args.moe_router_aux_backprop_hidden if moe_enabled else None
            ),
            "moe_cluster_routing": args.moe_cluster_routing if moe_enabled else None,
            "moe_cluster_hash_seed": (
                args.moe_cluster_hash_seed
                if moe_enabled and args.moe_cluster_routing != "none" else None
            ),
            "moe_cluster_map_npz": (
                os.path.abspath(args.moe_cluster_map_npz)
                if moe_enabled and args.moe_cluster_map_npz else None
            ),
            "moe_cluster_map_metadata": (
                cluster_map_metadata
                if moe_enabled and args.moe_cluster_map_npz else None
            ),
            "moe_cluster_router_ce_weight": (
                args.moe_cluster_router_ce_weight
                if moe_enabled and args.moe_cluster_routing != "none" else None
            ),
            "param_breakdown": {
                "embed": n_embed,
                "body": n_params_body,
                "sequence_head": n_head,
            },
            "batch_size": args.batch_size,
            "max_len": args.seq_len,
            "steps": args.steps,
            "time_limit_s": args.time_limit_s,
            "ckpt_every": args.ckpt_every,
            "save_best_ckpt": args.save_best_ckpt,
            "best_ckpt_metric": args.best_ckpt_metric if args.save_best_ckpt else None,
            "early_stop_patience_vals": args.early_stop_patience_vals or None,
            "early_stop_min_delta": args.early_stop_min_delta if args.early_stop_patience_vals else None,
            "early_stop_warmup_steps": (
                args.early_stop_warmup_steps if args.early_stop_patience_vals else None
            ),
            "early_stop_metric": args.early_stop_metric if args.early_stop_patience_vals else None,
            "warmup": args.lr_warmup_steps,
            "compile_warmup_steps": args.warmup_steps,
            "lr_schedule_unit": "tokens" if token_lr_schedule else "steps",
            "lr_warmup_steps": args.lr_warmup_steps,
            "lr_total_steps": args.lr_total_steps or args.steps,
            "lr_schedule": args.lr_schedule,
            "lr_warmup_tokens": args.lr_warmup_tokens if token_lr_schedule else None,
            "lr_total_tokens": args.lr_total_tokens if token_lr_schedule else None,
            "lr_min_frac": args.lr_min_frac,
            "lr_decay_frac": args.lr_decay_frac,
            "optimizer": args.optimizer,
            "muon_lr": args.muon_lr if args.optimizer == "muon" else None,
            "adamw_lr": args.adamw_lr if args.optimizer == "muon" else args.lr,
            "weight_decay": args.weight_decay,
            "no_weight_decay_embeddings": args.no_weight_decay_embeddings,
            "l2_sp_weight": args.l2_sp_weight,
            "l2_sp_anchor": (
                os.path.abspath(args.init_checkpoint) if args.l2_sp_weight > 0 else None
            ),
            "grad_clip": args.grad_clip,
            "precision": args.dtype,
            "compute_dtype": str(compute_dtype).replace("<class 'jax.numpy.", "").replace("'>", ""),
            "fp8_format": args.fp8_format if args.dtype == "fp8" else None,
            "fp8_compute_dtype": args.fp8_compute_dtype if args.dtype == "fp8" else None,
            "fp8_matmul": args.fp8_matmul if args.dtype == "fp8" else None,
            "fp8_te_scaling": te_scaling,
            "fp8_scope": (
                "all_linears" if args.fp8_include_head else "transformer_body_linears_only"
            ) if args.dtype == "fp8" else None,
            "fp8_skip_roots": [] if (args.dtype == "fp8" and args.fp8_include_head) else (
                ["sequence_head"] if args.dtype == "fp8" else None
            ),
            "fp8_backward": args.fp8_backward if (
                args.dtype == "fp8" and args.fp8_matmul == "scaled"
            ) else None,
            "fp8_block_size": args.fp8_block_size if (
                args.dtype == "fp8" and args.fp8_matmul == "scaled"
            ) else None,
            "fp8_amax_target": args.fp8_amax_target if args.dtype == "fp8" else None,
            "attention": ("dot_product_attention:" + (attention_impl or "auto"))
            if use_dpa else "manual",
            "loader": args.loader,
            "prefetch_batches": args.prefetch_batches,
            "mask_rate": args.mask_rate,
            "mask_strategy": args.mask_strategy,
            "objective": args.objective,
            "diffusion_min_t": args.diffusion_min_t if diffusion_lm_enabled else None,
            "diffusion_max_t": args.diffusion_max_t if diffusion_lm_enabled else None,
            "diffusion_seed": (
                args.seed + (args.diffusion_seed if args.diffusion_seed else 917_503)
                if diffusion_lm_enabled else None
            ),
            "diffusion_loss": (
                "absorbing_mask_elbo_sum_ce_over_maskable_tokens_div_t"
                if diffusion_lm_enabled else None
            ),
            "val_data": os.path.abspath(args.val_data) if args.val_data else None,
            "val_seed": args.val_seed if args.val_data else None,
            "members_per_cluster": args.members_per_cluster if args.loader == "clustered" else None,
            "min_members": args.min_members if args.loader == "clustered" else None,
            "num_workers": args.num_workers,
            "effective_batch": distill_student_batch_size * (
                args.distill_combine_batches if distill_reader is not None else 1
            ),
            "init_scheme": args.init_scheme,
            "init_std": args.init_std,
            "init_checkpoint": os.path.abspath(args.init_checkpoint) if args.init_checkpoint else None,
            "init_checkpoint_source": args.init_checkpoint_source or None,
            "init_checkpoint_format": init_checkpoint_format,
            "shrink_factor": args.shrink_factor if args.init_checkpoint else None,
            "perturb_factor": args.perturb_factor if args.init_checkpoint else None,
            "perturb_mode": args.perturb_mode if args.init_checkpoint else None,
            "shrink_perturb_scope": "weight_tensors" if args.init_checkpoint else None,
            "seed": args.seed,
        }
        if distill_reader is not None:
            first_cache_row = distill_reader.rows[0]
            config_fields.update({
                "loader": "distill-cache",
                "objective": "distill_esmc6b",
                "teacher_model": first_cache_row.get("teacher_model", "esmc_6b"),
                "teacher_precision": first_cache_row.get("teacher_precision", "bf16"),
                "distill_temperature": args.distill_temperature,
                "distill_weight": args.distill_weight,
                "hard_ce_weight": args.hard_ce_weight,
                "distill_combine_batches": args.distill_combine_batches,
                "distill_split_batch_size": args.distill_split_batch_size,
                "cache_batch_size": distill_source_batch_size,
                "active_batch_size": distill_student_batch_size * args.distill_combine_batches,
                "distill_manifest": os.path.abspath(args.distill_manifest),
                "distill_pad_to": distill_pad_to,
                "cache_tokens": distill_reader.total_real_tokens,
                "cache_batches": len(distill_reader),
                "cache_max_masked_tokens": distill_reader.max_masked_tokens,
                "distill_cluster_sidecar_dir": (
                    os.path.abspath(args.distill_cluster_sidecar_dir)
                    if args.distill_cluster_sidecar_dir else None
                ),
            })
            if distill_filter_enabled:
                config_fields.update({
                    "distill_filter_cluster_map_npz": os.path.abspath(
                        args.distill_filter_cluster_map_npz
                    ),
                    "distill_filter_map_metadata": distill_filter_map_metadata,
                    "distill_filter_expert_id": args.distill_filter_expert_id,
                })
            if val_reader is not None:
                config_fields.update({
                    "distill_val_manifest": os.path.abspath(args.distill_val_manifest),
                    "distill_val_cluster_sidecar_dir": (
                        os.path.abspath(args.distill_val_cluster_sidecar_dir)
                        if args.distill_val_cluster_sidecar_dir else None
                    ),
                    "val_every": args.val_every,
                    "val_batches": args.val_batches,
                    "val_distill_combine_batches": val_combine_batches,
                    "val_cache_tokens": val_reader.total_real_tokens,
                    "val_cache_batches": len(val_reader),
                    "val_cache_max_masked_tokens": val_reader.max_masked_tokens,
                })
        if args.base_run_id:
            config_fields.update({
                "base_run_id": args.base_run_id,
                "base_config": args.base_config or None,
                "base_deltas": _base_deltas(args.base_deltas_json),
                "expected_first_batch_sha256": args.expected_first_batch_sha256 or None,
            })
        logger = RunLogger(run_id, {
            "run_id": run_id,
            "arm": "esmc",
            "model": "ESMC-JAX",
            "n_params": n_params,
            "n_params_body": n_params_body,
            "config": config_fields,
            "data": data_name,
            "status": "running",
            "start_unix": int(run_wall0),
        })
        print(f"[jax] run_id={run_id} log_dir={logger.dir}", flush=True)
    ckpt_path = os.path.join(logger.dir, "latest.npz") if logger else ""
    best_ckpt_path = os.path.join(logger.dir, "best.npz") if logger and args.save_best_ckpt else ""

    def best_checkpoint_metadata(step, tokens, schedule_tokens, metric_value, val_metrics):
        meta = {
            "run_id": run_id,
            "step": step,
            "tokens": tokens,
            "schedule_tokens": int(schedule_tokens),
            "model_size": model_size_from_shape(args.d_model, args.n_heads, args.n_layers),
            "init_checkpoint_source": args.init_checkpoint_source or None,
            "init_checkpoint_format": init_checkpoint_format,
            "shrink_factor": args.shrink_factor if args.init_checkpoint else None,
            "perturb_factor": args.perturb_factor if args.init_checkpoint else None,
            "perturb_mode": args.perturb_mode if args.init_checkpoint else None,
            "trainable_scope": args.trainable_scope,
            "trainable_params": n_trainable_params,
            "total_params": n_params,
            "l2_sp_weight": args.l2_sp_weight,
            "l2_sp_anchor": os.path.abspath(args.init_checkpoint) if args.l2_sp_weight > 0 else None,
            "best_ckpt_metric": args.best_ckpt_metric,
            "best_ckpt_value": metric_value,
            "validation_metrics": val_metrics,
            "best": True,
        }
        if distill_filter_enabled:
            meta.update({
                "distill_filter_cluster_map_npz": os.path.abspath(
                    args.distill_filter_cluster_map_npz
                ),
                "distill_filter_expert_id": args.distill_filter_expert_id,
            })
        if moe_enabled:
            meta.update({
                "moe_enabled": True,
                "moe_num_experts": args.moe_num_experts,
                "moe_routing": args.moe_routing,
                "moe_router_aux_backprop_hidden": args.moe_router_aux_backprop_hidden,
                "moe_cluster_routing": args.moe_cluster_routing,
                "moe_cluster_hash_seed": (
                    args.moe_cluster_hash_seed
                    if args.moe_cluster_routing != "none" else None
                ),
                "moe_cluster_map_npz": (
                    os.path.abspath(args.moe_cluster_map_npz)
                    if args.moe_cluster_map_npz else None
                ),
                "moe_cluster_router_ce_weight": (
                    args.moe_cluster_router_ce_weight
                    if args.moe_cluster_routing != "none" else None
                ),
                "moe_layers": args.moe_layers,
                "moe_top_k": args.moe_top_k,
            })
        else:
            meta["moe_enabled"] = False
        return meta
    if args.optimizer == "muon":
        z = zeros_like_tree(params)
        opt = {"adam_m": z, "adam_v": zeros_like_tree(params), "muon_m": zeros_like_tree(params)}
    else:
        opt = {"m": zeros_like_tree(params), "v": zeros_like_tree(params)}

    prepared = make_data_loader(args.warmup_steps + args.steps + 2)
    source = batch_source(prepared)
    val_source = (
        batch_source(val_reader.iter_batches(
            repeat=True,
            combine_batches=val_combine_batches,
            split_batch_size=args.distill_split_batch_size,
        ))
        if val_reader is not None else None
    )
    def next_filtered_batch_np(src):
        while True:
            batch_np = next(src)
            filtered = filter_distill_batch_np(batch_np)
            if filtered is not None:
                return filtered

    first_batch_np = next_filtered_batch_np(source)
    if distill_reader is not None:
        first_meta = first_batch_np["_distill_meta"]
        first_batch_keys = [
            "input_ids",
            "key_padding_mask",
            "labels",
            "mask_positions",
            "seq_id",
            "teacher_logits_fp16",
        ]
        first_batch_keys.extend(
            key for key in ("segment_count", "segment_cluster_id", "segment_row_id")
            if key in first_batch_np
        )
        first_batch_sig = {
            "first_batch_sha256": str(first_meta["batch_sha256"])[:16],
            "first_batch_batch_sha256": first_meta["batch_sha256"],
            "first_batch_keys": first_batch_keys,
            "first_batch_real_tokens": int(first_meta["real_tokens"]),
            "first_batch_masked_tokens": int(first_meta["masked_tokens"]),
        }
    else:
        first_batch_sig = data_numpy.batch_signature(first_batch_np)
    if logger:
        logger.update_config(
            first_batch_step=0,
            first_batch_micro=0,
            **first_batch_sig,
        )
    expected_first_batch = (
        args.expected_first_batch_sha256
        or (logger.meta.get("config", {}).get("expected_first_batch_sha256") if logger else "")
        or ""
    )
    _enforce_expected_first_batch(logger, expected_first_batch, first_batch_sig)
    source = itertools.chain([first_batch_np], source)

    def next_batch():
        return to_jax_batch(
            next_filtered_batch_np(source),
            diffusion_rng=diffusion_train_rng if diffusion_lm_enabled else None,
        )

    def next_batch_profile():
        t0 = time.perf_counter()
        batch_np = next_filtered_batch_np(source)
        timings = {"load_s": time.perf_counter() - t0}
        batch, tokens, meta, convert_timings = to_jax_batch_profile(
            batch_np,
            diffusion_rng=diffusion_train_rng if diffusion_lm_enabled else None,
        )
        timings.update(convert_timings)
        return batch, tokens, meta, timings

    def make_diffusion_val_source():
        if not (diffusion_lm_enabled and args.val_data):
            return None
        val_steps = max(1, args.val_batches * args.batch_size)
        return batch_source(data_numpy.make_packed_loader(
            args.val_data,
            batch_size=args.batch_size,
            max_len=args.seq_len,
            mask_rate=0.0,
            mask_strategy=args.mask_strategy,
            seed=args.val_seed,
            steps=val_steps,
        ))

    def run_validation():
        if diffusion_lm_enabled and args.val_data:
            sums = {
                "loss": 0.0,
                "mlm_loss": 0.0,
                "diffusion_masked_ce": 0.0,
                "diffusion_elbo_loss": 0.0,
                "diffusion_t": 0.0,
                "diffusion_mask_fraction": 0.0,
                "diffusion_elbo_weight": 0.0,
            }
            tokens = 0
            masked = 0
            maskable = 0
            vsrc = make_diffusion_val_source()
            val_rng = np.random.default_rng(args.val_seed + 431_771)
            done = 0
            while done < args.val_batches:
                batch_np = next(vsrc)
                batch, batch_tokens, meta = to_jax_batch(batch_np, diffusion_rng=val_rng)
                metrics = eval_step_jit(params, batch)
                metrics["loss"].block_until_ready()
                for key in sums:
                    sums[key] += float(metrics[key])
                tokens += int(batch_tokens)
                masked += int(meta.get("diffusion_masked_tokens", 0))
                maskable += int(meta.get("diffusion_maskable_tokens", 0))
                done += 1
            denom = float(args.val_batches)
            return {
                "val_loss": sums["loss"] / denom,
                "val_mlm_loss": sums["mlm_loss"] / denom,
                "val_diffusion_masked_ce": sums["diffusion_masked_ce"] / denom,
                "val_diffusion_elbo_loss": sums["diffusion_elbo_loss"] / denom,
                "val_diffusion_mean_t": sums["diffusion_t"] / denom,
                "val_diffusion_mask_fraction": sums["diffusion_mask_fraction"] / denom,
                "val_diffusion_elbo_weight": sums["diffusion_elbo_weight"] / denom,
                "val_masked_tokens": masked,
                "val_maskable_tokens": maskable,
                "val_tokens": tokens,
                "val_batches": args.val_batches,
            }
        if val_reader is None:
            return None
        sums = {
            "loss": 0.0,
            "mlm_loss": 0.0,
            "distill_kl": 0.0,
            "distill_loss": 0.0,
            "teacher_entropy": 0.0,
            "student_entropy": 0.0,
        }
        if moe_enabled:
            sums.update({
                "moe_aux_loss": 0.0,
                "moe_load_balance_loss": 0.0,
                "moe_router_entropy": 0.0,
                "moe_router_load_min": 0.0,
                "moe_router_load_max": 0.0,
                "moe_router_prob_min": 0.0,
                "moe_router_prob_max": 0.0,
                "moe_tokens_dropped_frac": 0.0,
                "moe_router_z_loss": 0.0,
                "moe_router_ce": 0.0,
                "moe_router_acc": 0.0,
                "moe_cluster_oracle_frac": 0.0,
                "moe_cluster_target_min": 0.0,
                "moe_cluster_target_max": 0.0,
                "moe_layer_count": 0.0,
            })
        masked = 0
        tokens = 0
        # Deterministic validation: rebuild the iterator each eval so every validation event scores
        # the SAME fixed subset (the first val_batches batches, in fixed manifest order) instead of a
        # rolling window that advances each eval. Without this, consecutive evals sample different
        # slices of the val set, so a fixed checkpoint's val_loss wobbles purely from which slice was
        # drawn — confounding the real training trend. (The val rows are unshuffled, so this is a
        # stable, reproducible subset across steps and across runs.)
        vsrc = batch_source(val_reader.iter_batches(
            repeat=True,
            combine_batches=val_combine_batches,
            split_batch_size=args.distill_split_batch_size,
        ))
        done = 0
        while done < args.val_batches:
            batch_np = next_filtered_batch_np(vsrc)
            batch, batch_tokens, meta = to_jax_batch(batch_np)
            metrics = eval_step_jit(params, batch)
            metrics["loss"].block_until_ready()
            for key in sums:
                sums[key] += float(metrics[key])
            masked += int(meta.get("masked_tokens", 0))
            tokens += int(batch_tokens)
            done += 1
        denom = float(args.val_batches)
        out = {
            "val_loss": sums["loss"] / denom,
            "val_mlm_loss": sums["mlm_loss"] / denom,
            "val_distill_kl": sums["distill_kl"] / denom,
            "val_distill_loss": sums["distill_loss"] / denom,
            "val_teacher_entropy": sums["teacher_entropy"] / denom,
            "val_student_entropy": sums["student_entropy"] / denom,
            "val_masked_tokens": masked,
            "val_tokens": tokens,
            "val_batches": args.val_batches,
        }
        if moe_enabled:
            out.update({
                "val_moe_aux_loss": sums["moe_aux_loss"] / denom,
                "val_moe_load_balance_loss": sums["moe_load_balance_loss"] / denom,
                "val_moe_router_entropy": sums["moe_router_entropy"] / denom,
                "val_moe_router_load_min": sums["moe_router_load_min"] / denom,
                "val_moe_router_load_max": sums["moe_router_load_max"] / denom,
                "val_moe_router_prob_min": sums["moe_router_prob_min"] / denom,
                "val_moe_router_prob_max": sums["moe_router_prob_max"] / denom,
                "val_moe_tokens_dropped_frac": sums["moe_tokens_dropped_frac"] / denom,
                "val_moe_router_z_loss": sums["moe_router_z_loss"] / denom,
                "val_moe_router_ce": sums["moe_router_ce"] / denom,
                "val_moe_router_acc": sums["moe_router_acc"] / denom,
                "val_moe_cluster_oracle_frac": sums["moe_cluster_oracle_frac"] / denom,
                "val_moe_cluster_target_min": sums["moe_cluster_target_min"] / denom,
                "val_moe_cluster_target_max": sums["moe_cluster_target_max"] / denom,
                "val_moe_layer_count": sums["moe_layer_count"] / denom,
            })
        return out

    def run_diffusion_fixed_t_validation(fixed_t: float):
        if not (diffusion_lm_enabled and args.val_data):
            raise SystemExit("fixed-t diffusion validation requires --objective diffusion_lm --val_data")
        sums = {
            "loss": 0.0,
            "mlm_loss": 0.0,
            "diffusion_masked_ce": 0.0,
            "diffusion_elbo_loss": 0.0,
            "diffusion_t": 0.0,
            "diffusion_mask_fraction": 0.0,
            "diffusion_elbo_weight": 0.0,
        }
        tokens = 0
        masked = 0
        maskable = 0
        nll_sum = 0.0
        vsrc = make_diffusion_val_source()
        val_rng = np.random.default_rng(args.val_seed + 431_771)
        for _ in range(args.val_batches):
            batch_np = next(vsrc)
            batch, batch_tokens, meta = to_jax_batch(
                batch_np,
                diffusion_rng=val_rng,
                diffusion_t=fixed_t,
            )
            metrics = eval_step_jit(params, batch)
            metrics["loss"].block_until_ready()
            batch_masked = int(meta.get("diffusion_masked_tokens", 0))
            batch_maskable = int(meta.get("diffusion_maskable_tokens", 0))
            batch_masked_ce = float(metrics["diffusion_masked_ce"])
            if batch_masked > 0:
                nll_sum += batch_masked_ce * batch_masked
            for key in sums:
                sums[key] += float(metrics[key])
            tokens += int(batch_tokens)
            masked += batch_masked
            maskable += batch_maskable
        denom = float(args.val_batches)
        token_weighted_masked_ce = nll_sum / max(float(masked), 1.0)
        token_weighted_loss = (nll_sum / max(float(maskable), 1.0)) / fixed_t
        return {
            "t": fixed_t,
            "val_loss": sums["loss"] / denom,
            "val_mlm_loss": sums["mlm_loss"] / denom,
            "val_diffusion_masked_ce": sums["diffusion_masked_ce"] / denom,
            "val_diffusion_elbo_loss": sums["diffusion_elbo_loss"] / denom,
            "val_diffusion_mean_t": sums["diffusion_t"] / denom,
            "val_diffusion_mask_fraction": sums["diffusion_mask_fraction"] / denom,
            "val_diffusion_elbo_weight": sums["diffusion_elbo_weight"] / denom,
            "token_weighted_loss": token_weighted_loss,
            "token_weighted_masked_ce": token_weighted_masked_ce,
            "masked_tokens": masked,
            "maskable_tokens": maskable,
            "tokens": tokens,
            "batches": args.val_batches,
        }

    if args.eval_diffusion_t_bins_json:
        rows = []
        t0_eval = time.time()
        for fixed_t in diffusion_val_t_bins:
            row = run_diffusion_fixed_t_validation(fixed_t)
            rows.append(row)
            print(
                f"[jax] eval_diffusion_t t={fixed_t:g} "
                f"loss={row['token_weighted_loss']:.6f} "
                f"masked_ce={row['token_weighted_masked_ce']:.6f} "
                f"masked={row['masked_tokens']}",
                flush=True,
            )
        macro_loss = sum(row["token_weighted_loss"] for row in rows) / max(len(rows), 1)
        macro_masked_ce = (
            sum(row["token_weighted_masked_ce"] for row in rows) / max(len(rows), 1)
        )
        out = {
            "mode": "diffusion_fixed_t_bins",
            "model_size": model_size_from_shape(args.d_model, args.n_heads, args.n_layers),
            "init_checkpoint": os.path.abspath(args.init_checkpoint) if args.init_checkpoint else None,
            "init_checkpoint_source": args.init_checkpoint_source or None,
            "init_checkpoint_format": init_checkpoint_format,
            "val_data": os.path.abspath(args.val_data),
            "val_seed": args.val_seed,
            "val_batches": args.val_batches,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "t_bins": diffusion_val_t_bins,
            "macro_token_weighted_loss": macro_loss,
            "macro_token_weighted_masked_ce": macro_masked_ce,
            "rows": rows,
            "elapsed_s": time.time() - t0_eval,
        }
        os.makedirs(
            os.path.dirname(os.path.abspath(args.eval_diffusion_t_bins_json)) or ".",
            exist_ok=True,
        )
        with open(args.eval_diffusion_t_bins_json, "w") as f:
            json.dump(out, f, indent=2)
        print(
            f"[jax] wrote diffusion t-bin eval -> {args.eval_diffusion_t_bins_json}: "
            f"macro_loss={macro_loss:.6f}",
            flush=True,
        )
        if logger:
            logger.set_status("eval_complete")
        return

    if args.debug_grad_json:
        batch, debug_tokens, debug_meta = next_batch()
        eval_metrics = eval_step_jit(params, batch)
        eval_metrics["loss"].block_until_ready()
        grad_loss, grad_metrics, grad_totals, leaf_stats = grad_debug_step_jit(params, batch)
        grad_loss.block_until_ready()

        def scalar_dict(tree):
            return {k: float(jax.device_get(v)) for k, v in tree.items()}

        leaf_rows = []
        for path, raw_stat in _flatten_param_tree(jax.device_get(leaf_stats)).items():
            stat = np.asarray(raw_stat, dtype=np.float64)
            total, finite, nan_count, inf_count, max_abs, finite_norm = stat.tolist()
            leaf_rows.append({
                "path": path,
                "total_elems": int(total),
                "finite_elems": int(finite),
                "nan_elems": int(nan_count),
                "inf_elems": int(inf_count),
                "finite_fraction": float(finite / total) if total else 1.0,
                "max_abs_finite": float(max_abs),
                "finite_norm": float(finite_norm),
            })
        bad_rows = [
            row for row in leaf_rows
            if row["finite_elems"] != row["total_elems"]
        ]
        bad_rows.sort(key=lambda row: (row["nan_elems"] + row["inf_elems"], row["path"]),
                      reverse=True)
        largest_rows = sorted(
            leaf_rows,
            key=lambda row: row["max_abs_finite"],
            reverse=True,
        )[:args.debug_grad_top_n]
        out = {
            "mode": "grad_debug",
            "run_id": run_id or None,
            "moe_enabled": moe_enabled,
            "moe_num_experts": args.moe_num_experts if moe_enabled else None,
            "moe_routing": args.moe_routing if moe_enabled else None,
            "moe_router_aux_backprop_hidden": (
                args.moe_router_aux_backprop_hidden if moe_enabled else None
            ),
            "moe_cluster_routing": args.moe_cluster_routing if moe_enabled else None,
            "moe_cluster_hash_seed": (
                args.moe_cluster_hash_seed
                if moe_enabled and args.moe_cluster_routing != "none" else None
            ),
            "moe_cluster_map_npz": (
                os.path.abspath(args.moe_cluster_map_npz)
                if moe_enabled and args.moe_cluster_map_npz else None
            ),
            "moe_cluster_map_metadata": (
                cluster_map_metadata
                if moe_enabled and args.moe_cluster_map_npz else None
            ),
            "moe_cluster_router_ce_weight": (
                args.moe_cluster_router_ce_weight
                if moe_enabled and args.moe_cluster_routing != "none" else None
            ),
            "moe_layers": args.moe_layers if moe_enabled else None,
            "moe_layer_indices": sorted(moe_layer_indices) if moe_enabled else None,
            "batch_tokens": int(debug_tokens),
            "batch_meta": debug_meta,
            "eval_metrics": scalar_dict(eval_metrics),
            "grad_loss": float(jax.device_get(grad_loss)),
            "grad_metrics": scalar_dict(grad_metrics),
            "grad_totals": scalar_dict(grad_totals),
            "bad_grad_leaves": bad_rows[:args.debug_grad_top_n],
            "largest_finite_grad_leaves": largest_rows,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.debug_grad_json)) or ".", exist_ok=True)
        with open(args.debug_grad_json, "w") as f:
            json.dump(out, f, indent=2)
        print(
            f"[jax] wrote grad debug -> {args.debug_grad_json}: "
            f"eval_loss={out['eval_metrics']['loss']:.4f} "
            f"grad_loss={out['grad_loss']:.4f} "
            f"bad_leaves={out['grad_totals']['bad_leaves']:.0f} "
            f"nan_elems={out['grad_totals']['nan_elems']:.0f} "
            f"inf_elems={out['grad_totals']['inf_elems']:.0f}",
            flush=True,
        )
        if logger:
            logger.set_status("debug_complete")
        return

    if args.eval_cluster_loss_npz:
        if val_reader is None:
            raise SystemExit("--eval_cluster_loss_npz requires --distill_val_manifest")
        cluster_map_eval_ids = None
        cluster_map_eval_experts = None
        cluster_map_eval_centroids = None
        cluster_map_eval_metadata = {}
        if args.eval_cluster_loss_map_npz:
            with np.load(args.eval_cluster_loss_map_npz, allow_pickle=False) as z:
                if "cluster_ids" not in z:
                    raise SystemExit("--eval_cluster_loss_map_npz missing cluster_ids")
                cluster_map_eval_ids = np.asarray(z["cluster_ids"], dtype=np.int64)
                if "expert_ids" in z:
                    cluster_map_eval_experts = np.asarray(z["expert_ids"], dtype=np.int32)
                if "centroid_ids" in z:
                    cluster_map_eval_centroids = np.asarray(z["centroid_ids"], dtype=np.int32)
                if "metadata_json" in z:
                    try:
                        cluster_map_eval_metadata = json.loads(
                            str(np.asarray(z["metadata_json"]).item())
                        )
                    except Exception:
                        cluster_map_eval_metadata = {}
            if bool((cluster_map_eval_ids[1:] <= cluster_map_eval_ids[:-1]).any()):
                raise SystemExit("--eval_cluster_loss_map_npz cluster_ids must be sorted")

        def mask_position_cluster_ids(batch_np):
            if "segment_cluster_id" not in batch_np:
                raise ValueError("cluster loss eval requires segment_cluster_id sidecar arrays")
            mask_positions = np.asarray(batch_np["mask_positions"], dtype=np.int64)
            seq_id_np = np.asarray(batch_np["seq_id"], dtype=np.int64)
            segment_cluster = np.asarray(batch_np["segment_cluster_id"], dtype=np.int64)
            rows = mask_positions[:, 0]
            cols = mask_positions[:, 1]
            seg = seq_id_np[rows, cols]
            clusters = np.full((mask_positions.shape[0],), -1, dtype=np.int64)
            valid = (
                (rows >= 0) & (rows < segment_cluster.shape[0])
                & (seg >= 0) & (seg < segment_cluster.shape[1])
            )
            if bool(valid.any()):
                clusters[valid] = segment_cluster[rows[valid], seg[valid]]
            return clusters

        def annotate_clusters(cluster_ids_arr):
            experts = np.full(cluster_ids_arr.shape, -1, dtype=np.int32)
            centroids = np.full(cluster_ids_arr.shape, -1, dtype=np.int32)
            if cluster_map_eval_ids is None:
                return experts, centroids
            idx = np.searchsorted(cluster_map_eval_ids, cluster_ids_arr)
            hit = (
                (idx < cluster_map_eval_ids.shape[0])
                & (cluster_map_eval_ids[np.minimum(idx, cluster_map_eval_ids.shape[0] - 1)]
                   == cluster_ids_arr)
            )
            safe_idx = np.minimum(idx, cluster_map_eval_ids.shape[0] - 1)
            if cluster_map_eval_experts is not None:
                experts[hit] = cluster_map_eval_experts[safe_idx[hit]]
            if cluster_map_eval_centroids is not None:
                centroids[hit] = cluster_map_eval_centroids[safe_idx[hit]]
            return experts, centroids

        metric_keys = (
            "loss",
            "mlm_loss",
            "distill_kl",
            "distill_loss",
            "teacher_entropy",
            "student_entropy",
        )
        sum_by_cluster: dict[int, dict[str, float]] = {}
        count_by_cluster: dict[int, int] = {}
        n_eval = args.eval_cluster_loss_batches or len(val_reader)
        eval_iter = batch_source(val_reader.iter_batches(
            repeat=False,
            combine_batches=val_combine_batches,
            split_batch_size=args.distill_split_batch_size,
        ))
        done = 0
        skipped = 0
        masked_total = 0
        for batch_np in eval_iter:
            batch_np = filter_distill_batch_np(batch_np)
            if batch_np is None:
                skipped += 1
                continue
            raw_clusters = mask_position_cluster_ids(batch_np)
            batch, _btok, meta = to_jax_batch(batch_np)
            per_metrics = per_token_eval_jit(params, batch)
            per_metrics["loss"].block_until_ready()
            n_masked = int(np.asarray(batch_np["mask_positions"]).shape[0])
            valid_cluster = raw_clusters[:n_masked] >= 0
            if not bool(valid_cluster.any()):
                skipped += 1
                continue
            clusters = raw_clusters[:n_masked][valid_cluster]
            unique, inverse = np.unique(clusters, return_inverse=True)
            counts = np.bincount(inverse).astype(np.int64)
            for cid, count in zip(unique, counts):
                cid_i = int(cid)
                count_by_cluster[cid_i] = count_by_cluster.get(cid_i, 0) + int(count)
                sum_by_cluster.setdefault(cid_i, {key: 0.0 for key in metric_keys})
            valid_idx = np.nonzero(valid_cluster)[0]
            for key in metric_keys:
                vals = np.asarray(per_metrics[key], dtype=np.float64)[:n_masked][valid_idx]
                sums = np.bincount(inverse, weights=vals).astype(np.float64)
                for cid, value in zip(unique, sums):
                    sum_by_cluster[int(cid)][key] += float(value)
            masked_total += int(valid_cluster.sum())
            done += 1
            if done % 200 == 0:
                print(
                    f"[jax] eval_cluster_loss {done}/{n_eval} "
                    f"clusters={len(count_by_cluster)} masked={masked_total}",
                    flush=True,
                )
            if done >= n_eval:
                break

        if not count_by_cluster:
            raise SystemExit("cluster loss eval saw no valid cluster-labeled masked tokens")

        cluster_ids_arr = np.asarray(sorted(count_by_cluster), dtype=np.int64)
        counts_arr = np.asarray([count_by_cluster[int(cid)] for cid in cluster_ids_arr],
                                dtype=np.int64)
        means = {}
        sums_out = {}
        denom = np.maximum(counts_arr.astype(np.float64), 1.0)
        for key in metric_keys:
            sums_arr = np.asarray(
                [sum_by_cluster[int(cid)][key] for cid in cluster_ids_arr],
                dtype=np.float64,
            )
            sums_out[key + "_sum"] = sums_arr
            means[key] = (sums_arr / denom).astype(np.float64)
        expert_ids_arr, centroid_ids_arr = annotate_clusters(cluster_ids_arr)
        global_loss = float(sums_out["loss_sum"].sum() / max(float(counts_arr.sum()), 1.0))

        def summarize_group(ids, label):
            valid = ids >= 0
            if not bool(valid.any()):
                return []
            group_ids = np.unique(ids[valid])
            rows = []
            for gid in group_ids:
                mask = ids == gid
                count = int(counts_arr[mask].sum())
                if count < args.eval_cluster_loss_min_count:
                    continue
                loss_sum = float(sums_out["loss_sum"][mask].sum())
                mlm_sum = float(sums_out["mlm_loss_sum"][mask].sum())
                kl_sum = float(sums_out["distill_kl_sum"][mask].sum())
                mean_loss = loss_sum / max(count, 1)
                rows.append({
                    label: int(gid),
                    "masked_tokens": count,
                    "clusters": int(mask.sum()),
                    "mean_loss": mean_loss,
                    "mean_mlm_loss": mlm_sum / max(count, 1),
                    "mean_distill_kl": kl_sum / max(count, 1),
                    "excess_loss_mass": (mean_loss - global_loss) * count,
                })
            return rows

        cluster_rows = []
        for i, cid in enumerate(cluster_ids_arr):
            count = int(counts_arr[i])
            if count < args.eval_cluster_loss_min_count:
                continue
            cluster_rows.append({
                "cluster_id": int(cid),
                "masked_tokens": count,
                "expert_id": int(expert_ids_arr[i]),
                "centroid_id": int(centroid_ids_arr[i]),
                "mean_loss": float(means["loss"][i]),
                "mean_mlm_loss": float(means["mlm_loss"][i]),
                "mean_distill_kl": float(means["distill_kl"][i]),
                "mean_teacher_entropy": float(means["teacher_entropy"][i]),
                "excess_loss_mass": (float(means["loss"][i]) - global_loss) * count,
            })
        centroids = summarize_group(centroid_ids_arr, "centroid_id")
        experts = summarize_group(expert_ids_arr, "expert_id")
        top_k = args.eval_cluster_loss_top_k
        summary = {
            "n_batches": done,
            "skipped_batches": skipped,
            "clusters": int(cluster_ids_arr.shape[0]),
            "masked_tokens": int(counts_arr.sum()),
            "global_loss": global_loss,
            "global_mlm_loss": float(sums_out["mlm_loss_sum"].sum() / max(float(counts_arr.sum()), 1.0)),
            "global_distill_kl": float(
                sums_out["distill_kl_sum"].sum() / max(float(counts_arr.sum()), 1.0)
            ),
            "init_checkpoint": os.path.abspath(args.init_checkpoint) if args.init_checkpoint else None,
            "distill_val_manifest": os.path.abspath(args.distill_val_manifest),
            "distill_filter_expert_id": (
                args.distill_filter_expert_id if distill_filter_enabled else None
            ),
            "cluster_map_npz": (
                os.path.abspath(args.eval_cluster_loss_map_npz)
                if args.eval_cluster_loss_map_npz else None
            ),
            "cluster_map_metadata": cluster_map_eval_metadata,
            "top_clusters_by_mean_loss": sorted(
                cluster_rows, key=lambda r: r["mean_loss"], reverse=True
            )[:top_k],
            "top_clusters_by_excess_loss_mass": sorted(
                cluster_rows, key=lambda r: r["excess_loss_mass"], reverse=True
            )[:top_k],
            "top_centroids_by_mean_loss": sorted(
                centroids, key=lambda r: r["mean_loss"], reverse=True
            )[:top_k],
            "top_centroids_by_excess_loss_mass": sorted(
                centroids, key=lambda r: r["excess_loss_mass"], reverse=True
            )[:top_k],
            "experts": sorted(experts, key=lambda r: r.get("expert_id", -1)),
        }
        out_dir = os.path.dirname(os.path.abspath(args.eval_cluster_loss_npz))
        os.makedirs(out_dir or ".", exist_ok=True)
        with open(args.eval_cluster_loss_npz + ".tmp", "wb") as f:
            np.savez(
                f,
                cluster_ids=cluster_ids_arr,
                masked_tokens=counts_arr,
                expert_ids=expert_ids_arr,
                centroid_ids=centroid_ids_arr,
                **sums_out,
                **{key: value for key, value in means.items()},
                metadata_json=np.asarray(json.dumps(summary, sort_keys=True)),
            )
        os.replace(args.eval_cluster_loss_npz + ".tmp", args.eval_cluster_loss_npz)
        if args.eval_cluster_loss_json:
            os.makedirs(os.path.dirname(os.path.abspath(args.eval_cluster_loss_json)) or ".",
                        exist_ok=True)
            with open(args.eval_cluster_loss_json, "w") as f:
                json.dump(summary, f, indent=2)
        print(
            f"[jax] wrote cluster loss -> {args.eval_cluster_loss_npz}: "
            f"loss={summary['global_loss']:.4f} clusters={summary['clusters']} "
            f"masked={summary['masked_tokens']}",
            flush=True,
        )
        return

    if args.eval_baseline_json:
        if val_reader is None:
            raise SystemExit("--eval_baseline_json requires --distill_val_manifest")
        # Exact evaluation of the current params (the init-checkpoint when --init_checkpoint is
        # set) over the val manifest. Token-weighted so batches with different masked counts
        # aggregate to the true mean — these become the dashboard 'starting model' dotted lines.
        n_eval = args.eval_baseline_batches or len(val_reader)
        keys = ("loss", "mlm_loss", "distill_kl", "distill_loss",
                "teacher_entropy", "student_entropy")
        sums = {k: 0.0 for k in keys}
        masked_total = 0
        eval_iter = batch_source(val_reader.iter_batches(
            repeat=False,
            combine_batches=val_combine_batches,
            split_batch_size=args.distill_split_batch_size,
        ))
        done = 0
        for batch_np in eval_iter:
            batch_np = filter_distill_batch_np(batch_np)
            if batch_np is None:
                continue
            batch, _btok, meta = to_jax_batch(batch_np)
            metrics = eval_step_jit(params, batch)
            metrics["loss"].block_until_ready()
            w = int(meta.get("masked_tokens", 0)) or 1
            for k in keys:
                sums[k] += float(metrics[k]) * w
            masked_total += w
            done += 1
            if done % 200 == 0:
                print(f"[jax] eval_baseline {done}/{n_eval}", flush=True)
            if done >= n_eval:
                break
        denom = float(masked_total) if masked_total else 1.0
        out = {k: sums[k] / denom for k in keys}
        out.update({
            "n_batches": done,
            "masked_tokens": masked_total,
            "init_checkpoint": os.path.abspath(args.init_checkpoint) if args.init_checkpoint else None,
            "distill_val_manifest": os.path.abspath(args.distill_val_manifest),
            "distill_temperature": args.distill_temperature,
            "distill_weight": args.distill_weight,
            "hard_ce_weight": args.hard_ce_weight,
        })
        os.makedirs(os.path.dirname(os.path.abspath(args.eval_baseline_json)) or ".", exist_ok=True)
        with open(args.eval_baseline_json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"[jax] wrote eval baseline -> {args.eval_baseline_json}: "
              f"loss={out['loss']:.4f} mlm={out['mlm_loss']:.4f} kl={out['distill_kl']:.4f}",
              flush=True)
        return

    def add_moe_extra(extra_metrics, metrics):
        if not moe_enabled:
            return
        extra_metrics.update({
            "moe_aux_loss": float(metrics["moe_aux_loss"]),
            "moe_load_balance_loss": float(metrics["moe_load_balance_loss"]),
            "moe_router_entropy": float(metrics["moe_router_entropy"]),
            "moe_router_load_min": float(metrics["moe_router_load_min"]),
            "moe_router_load_max": float(metrics["moe_router_load_max"]),
            "moe_router_prob_min": float(metrics["moe_router_prob_min"]),
            "moe_router_prob_max": float(metrics["moe_router_prob_max"]),
            "moe_tokens_dropped_frac": float(metrics["moe_tokens_dropped_frac"]),
            "moe_router_z_loss": float(metrics["moe_router_z_loss"]),
            "moe_router_ce": float(metrics["moe_router_ce"]),
            "moe_router_acc": float(metrics["moe_router_acc"]),
            "moe_cluster_oracle_frac": float(metrics["moe_cluster_oracle_frac"]),
            "moe_cluster_target_min": float(metrics["moe_cluster_target_min"]),
            "moe_cluster_target_max": float(metrics["moe_cluster_target_max"]),
            "moe_layer_count": float(metrics["moe_layer_count"]),
        })

    def add_l2_sp_extra(extra_metrics, metrics):
        if args.l2_sp_weight <= 0:
            return
        for key in (
            "task_loss",
            "l2_sp_loss",
            "l2_sp_sum_sq",
            "l2_sp_mean_sq",
            "l2_sp_rms",
            "l2_sp_params",
        ):
            if key in metrics:
                extra_metrics[key] = float(metrics[key])

    def add_diffusion_extra(extra_metrics, metrics, batch_meta, schedule_position):
        if not diffusion_lm_enabled:
            return
        for key in (
            "mlm_loss",
            "diffusion_elbo_loss",
            "diffusion_masked_ce",
            "diffusion_t",
            "diffusion_elbo_weight",
            "diffusion_mask_fraction",
            "diffusion_masked_tokens",
            "diffusion_maskable_tokens",
        ):
            if key in metrics:
                extra_metrics[key] = float(metrics[key])
        extra_metrics.update({
            "masked_tokens": int(batch_meta.get("diffusion_masked_tokens", 0)),
            "maskable_tokens": int(batch_meta.get("diffusion_maskable_tokens", 0)),
            "diffusion_t_sample": float(batch_meta.get("diffusion_t", float("nan"))),
            "diffusion_mask_fraction_sample": float(
                batch_meta.get("diffusion_mask_fraction", float("nan"))
            ),
            "lr_schedule_position": int(schedule_position),
        })

    def maybe_save_best_from_validation(val_metrics, completed, total_tokens, schedule_tokens):
        nonlocal best_ckpt_value, best_ckpt_step
        extra = {}
        if not best_ckpt_path:
            return extra
        best_value = float(val_metrics.get(args.best_ckpt_metric, math.nan))
        if math.isfinite(best_value) and best_value < best_ckpt_value:
            best_ckpt_value = best_value
            best_ckpt_step = completed
            save_npz_params(
                best_ckpt_path,
                params,
                best_checkpoint_metadata(
                    completed,
                    total_tokens,
                    schedule_tokens,
                    best_value,
                    val_metrics,
                ),
            )
            logger.update_config(
                best_checkpoint=os.path.abspath(best_ckpt_path),
                best_checkpoint_metric=args.best_ckpt_metric,
                best_checkpoint_value=best_ckpt_value,
                best_checkpoint_step=best_ckpt_step,
            )
            print(
                f"[ckpt] best {args.best_ckpt_metric}="
                f"{best_value:.6f} step={completed} -> {best_ckpt_path}",
                flush=True,
            )
        extra.update({
            "best_ckpt_metric": args.best_ckpt_metric,
            "best_ckpt_value": best_ckpt_value,
            "best_ckpt_step": best_ckpt_step,
        })
        return extra

    def maybe_update_early_stop(val_metrics, completed):
        nonlocal best_early_stop_value, early_stop_bad_vals, stop_reason
        if not args.early_stop_patience_vals:
            return {}
        val_value = float(val_metrics.get(args.early_stop_metric, math.nan))
        if not math.isfinite(val_value):
            stop_reason = (
                f"nonfinite {args.early_stop_metric} at step {completed}: {val_value}"
            )
        elif val_value < best_early_stop_value - args.early_stop_min_delta:
            best_early_stop_value = val_value
            early_stop_bad_vals = 0
        elif completed >= args.early_stop_warmup_steps:
            early_stop_bad_vals += 1
            if early_stop_bad_vals >= args.early_stop_patience_vals:
                stop_reason = (
                    f"early stop: {args.early_stop_metric} did not improve "
                    f"by {args.early_stop_min_delta:g} for "
                    f"{early_stop_bad_vals} validation events"
                )
        return {
            "early_stop_metric": args.early_stop_metric,
            "early_stop_best": best_early_stop_value,
            "early_stop_bad_vals": early_stop_bad_vals,
        }

    print("[jax] compiling first step", flush=True)
    schedule_tokens = 0
    batch, compile_tokens, _compile_meta = next_batch()
    compile_lr_mult = lr_mult_py(compile_tokens if token_lr_schedule else 0)
    t_compile = time.perf_counter()
    params, opt, loss, metrics = train_step_jit(
        params, opt, batch, jnp.asarray(0, jnp.int32),
        jnp.asarray(compile_lr_mult, jnp.float32))
    loss.block_until_ready()
    compile_s = time.perf_counter() - t_compile
    if token_lr_schedule:
        schedule_tokens += compile_tokens

    warmup_updates = max(args.warmup_steps, 1)
    for i in range(1, warmup_updates):
        batch, warmup_tokens, _warmup_meta = next_batch()
        schedule_position = schedule_tokens + warmup_tokens if token_lr_schedule else i
        params, opt, loss, metrics = train_step_jit(
            params, opt, batch, jnp.asarray(i, jnp.int32),
            jnp.asarray(lr_mult_py(schedule_position), jnp.float32))
        loss.block_until_ready()
        if token_lr_schedule:
            schedule_tokens += warmup_tokens

    t0 = time.perf_counter()
    completed = 0
    total_tokens = 0
    last_loss = float(loss)
    last_metrics = metrics
    last_batch_meta = {}
    profile_rows = []
    profile_t0 = time.perf_counter()
    best_early_stop_value = math.inf
    early_stop_bad_vals = 0
    best_ckpt_value = math.inf
    best_ckpt_step = 0
    stop_reason = ""
    for i in range(args.steps):
        profile_active = args.profile_steps > 0 and len(profile_rows) < args.profile_steps
        step_t0 = time.perf_counter()
        if profile_active:
            batch, step_tokens, batch_meta, prof = next_batch_profile()
        else:
            batch, step_tokens, batch_meta = next_batch()
            prof = {}
        schedule_position = schedule_tokens + step_tokens if token_lr_schedule else warmup_updates + i
        lr_mult = lr_mult_py(schedule_position)
        t_dispatch = time.perf_counter()
        params, opt, loss, metrics = train_step_jit(
            params, opt, batch, jnp.asarray(warmup_updates + i, jnp.int32),
            jnp.asarray(lr_mult, jnp.float32))
        t_after_dispatch = time.perf_counter()
        loss.block_until_ready()
        t_after_sync = time.perf_counter()
        if profile_active:
            prof.update({
                "step": completed + 1,
                "profile_index": len(profile_rows),
                "step_start_s": step_t0 - profile_t0,
                "step_end_s": t_after_sync - profile_t0,
                "tokens": int(step_tokens),
                "lr_schedule_position": int(schedule_position),
                "cache_epoch": int(batch_meta.get("cache_epoch", 0)),
                "cache_batch_idx": int(batch_meta.get("batch_idx", -1)),
                "manifest_index": int(batch_meta.get("manifest_index", -1)),
                "masked_tokens": int(batch_meta.get("masked_tokens", 0)),
                "shard_path": batch_meta.get("shard_path"),
                "dispatch_s": t_after_dispatch - t_dispatch,
                "device_sync_s": t_after_sync - t_after_dispatch,
                "step_total_s": t_after_sync - step_t0,
            })
            profile_rows.append(prof)
        completed = i + 1
        total_tokens += step_tokens
        if token_lr_schedule:
            schedule_tokens += step_tokens
        last_loss = float(loss)
        last_metrics = metrics
        last_batch_meta = batch_meta
        wall_s = time.time() - run_wall0
        if logger and (completed == 1 or completed % max(args.log_every, 1) == 0 or i == args.steps - 1):
            lr = (args.muon_lr if args.optimizer == "muon" else args.lr) * lr_mult
            extra_metrics = None
            if distill_reader is not None:
                extra_metrics = {
                    "mlm_loss": float(metrics["mlm_loss"]),
                    "distill_kl": float(metrics["distill_kl"]),
                    "distill_loss": float(metrics["distill_loss"]),
                    "teacher_entropy": float(metrics["teacher_entropy"]),
                    "student_entropy": float(metrics["student_entropy"]),
                    "masked_tokens": int(batch_meta.get("masked_tokens", 0)),
                    "cache_epoch": int(batch_meta.get("cache_epoch", 0)),
                    "cache_batch_idx": int(batch_meta.get("batch_idx", -1)),
                    "batch_sha256": batch_meta.get("batch_sha256"),
                    "lr_schedule_position": int(schedule_position),
                }
                add_moe_extra(extra_metrics, metrics)
                add_l2_sp_extra(extra_metrics, metrics)
                if val_reader is not None and (
                    completed == 1 or completed % max(args.val_every, 1) == 0 or i == args.steps - 1
                ):
                    val_metrics = run_validation()
                    if val_metrics:
                        extra_metrics.update(val_metrics)
                        if best_ckpt_path:
                            best_value = float(
                                val_metrics.get(args.best_ckpt_metric, math.nan)
                            )
                            if math.isfinite(best_value) and best_value < best_ckpt_value:
                                best_ckpt_value = best_value
                                best_ckpt_step = completed
                                save_npz_params(
                                    best_ckpt_path,
                                    params,
                                    best_checkpoint_metadata(
                                        completed,
                                        total_tokens,
                                        schedule_tokens,
                                        best_value,
                                        val_metrics,
                                    ),
                                )
                                logger.update_config(
                                    best_checkpoint=os.path.abspath(best_ckpt_path),
                                    best_checkpoint_metric=args.best_ckpt_metric,
                                    best_checkpoint_value=best_ckpt_value,
                                    best_checkpoint_step=best_ckpt_step,
                                )
                                print(
                                    f"[ckpt] best {args.best_ckpt_metric}="
                                    f"{best_value:.6f} step={completed} -> {best_ckpt_path}",
                                    flush=True,
                                )
                            extra_metrics.update({
                                "best_ckpt_metric": args.best_ckpt_metric,
                                "best_ckpt_value": best_ckpt_value,
                                "best_ckpt_step": best_ckpt_step,
                            })
                        if args.early_stop_patience_vals:
                            val_value = float(val_metrics.get(args.early_stop_metric, math.nan))
                            if not math.isfinite(val_value):
                                stop_reason = (
                                    f"nonfinite {args.early_stop_metric} at step {completed}: "
                                    f"{val_value}"
                                )
                            elif val_value < best_early_stop_value - args.early_stop_min_delta:
                                best_early_stop_value = val_value
                                early_stop_bad_vals = 0
                            elif completed >= args.early_stop_warmup_steps:
                                early_stop_bad_vals += 1
                                if early_stop_bad_vals >= args.early_stop_patience_vals:
                                    stop_reason = (
                                        f"early stop: {args.early_stop_metric} did not improve "
                                        f"by {args.early_stop_min_delta:g} for "
                                        f"{early_stop_bad_vals} validation events"
                                    )
                            extra_metrics.update({
                                "early_stop_metric": args.early_stop_metric,
                                "early_stop_best": best_early_stop_value,
                                "early_stop_bad_vals": early_stop_bad_vals,
                            })
            else:
                extra_metrics = {}
                add_moe_extra(extra_metrics, metrics)
                add_l2_sp_extra(extra_metrics, metrics)
                add_diffusion_extra(extra_metrics, metrics, batch_meta, schedule_position)
                if (
                    diffusion_lm_enabled and args.val_data
                    and (
                        completed == 1
                        or completed % max(args.val_every, 1) == 0
                        or i == args.steps - 1
                    )
                ):
                    val_metrics = run_validation()
                    if val_metrics:
                        extra_metrics.update(val_metrics)
                        extra_metrics.update(maybe_save_best_from_validation(
                            val_metrics, completed, total_tokens, schedule_tokens
                        ))
                        extra_metrics.update(maybe_update_early_stop(val_metrics, completed))
            logger.log(completed, last_loss, lr, total_tokens, wall_s, extra=extra_metrics)
        if logger and args.ckpt_every and completed % args.ckpt_every == 0:
            save_npz_params(ckpt_path, params, {
                "run_id": run_id,
                "step": completed,
                "tokens": total_tokens,
                "schedule_tokens": int(schedule_tokens),
                "model_size": model_size_from_shape(args.d_model, args.n_heads, args.n_layers),
                "init_checkpoint_source": args.init_checkpoint_source or None,
                "init_checkpoint_format": init_checkpoint_format,
                "shrink_factor": args.shrink_factor if args.init_checkpoint else None,
                "perturb_factor": args.perturb_factor if args.init_checkpoint else None,
                "perturb_mode": args.perturb_mode if args.init_checkpoint else None,
                "trainable_scope": args.trainable_scope,
                "trainable_params": n_trainable_params,
                "total_params": n_params,
                "l2_sp_weight": args.l2_sp_weight,
                "l2_sp_anchor": (
                    os.path.abspath(args.init_checkpoint) if args.l2_sp_weight > 0 else None
                ),
                "best_ckpt_metric": args.best_ckpt_metric if args.save_best_ckpt else None,
                "best_ckpt_value": (
                    best_ckpt_value if math.isfinite(best_ckpt_value) else None
                ),
                "best_ckpt_step": best_ckpt_step or None,
                "moe_enabled": moe_enabled,
                "moe_num_experts": args.moe_num_experts if moe_enabled else None,
                "moe_routing": args.moe_routing if moe_enabled else None,
                "moe_router_aux_backprop_hidden": (
                    args.moe_router_aux_backprop_hidden if moe_enabled else None
                ),
                "moe_cluster_routing": args.moe_cluster_routing if moe_enabled else None,
                "moe_cluster_hash_seed": (
                    args.moe_cluster_hash_seed
                    if moe_enabled and args.moe_cluster_routing != "none" else None
                ),
                "moe_cluster_map_npz": (
                    os.path.abspath(args.moe_cluster_map_npz)
                    if moe_enabled and args.moe_cluster_map_npz else None
                ),
                "moe_cluster_router_ce_weight": (
                    args.moe_cluster_router_ce_weight
                    if moe_enabled and args.moe_cluster_routing != "none" else None
                ),
                "moe_layers": args.moe_layers if moe_enabled else None,
                "moe_top_k": args.moe_top_k if moe_enabled else None,
            })
            print(f"[ckpt] step {completed} -> {ckpt_path}", flush=True)
        if stop_reason:
            print(f"[jax] {stop_reason}; stopping after step {completed}", flush=True)
            break
        if args.time_limit_s and wall_s >= args.time_limit_s:
            print(f"[jax] reached --time_limit_s={args.time_limit_s:.1f}; "
                  f"stopping after step {completed}", flush=True)
            stop_reason = f"time_limit_s={args.time_limit_s:.1f}"
            break
    elapsed = time.perf_counter() - t0
    if args.profile_json and profile_rows:
        def _avg(key):
            vals = [float(r.get(key, 0.0)) for r in profile_rows]
            return sum(vals) / max(len(vals), 1)
        profile_out = {
            "framework": "jax",
            "run_id": run_id or None,
            "steps": len(profile_rows),
            "lr_schedule_unit": "tokens" if token_lr_schedule else "steps",
            "lr_schedule_tokens": int(schedule_tokens) if token_lr_schedule else None,
            "profile_start_unix": time.time() - (time.perf_counter() - profile_t0),
            "profile_rows": profile_rows,
            "summary_s": {
                key: _avg(key)
                for key in ("load_s", "pad_s", "h2d_s", "dispatch_s",
                            "device_sync_s", "step_total_s")
            },
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.profile_json)), exist_ok=True)
        with open(args.profile_json, "w") as f:
            json.dump(profile_out, f, indent=2)
        print(f"[profile] wrote {args.profile_json}", flush=True)
    if logger:
        if completed and completed % max(args.log_every, 1) != 0:
            final_position = (
                schedule_tokens if token_lr_schedule else warmup_updates + completed - 1
            )
            lr = (args.muon_lr if args.optimizer == "muon" else args.lr) * lr_mult_py(final_position)
            extra_metrics = None
            if distill_reader is not None:
                extra_metrics = {
                    "mlm_loss": float(last_metrics["mlm_loss"]),
                    "distill_kl": float(last_metrics["distill_kl"]),
                    "distill_loss": float(last_metrics["distill_loss"]),
                    "teacher_entropy": float(last_metrics["teacher_entropy"]),
                    "student_entropy": float(last_metrics["student_entropy"]),
                    "masked_tokens": int(last_batch_meta.get("masked_tokens", 0)),
                    "cache_epoch": int(last_batch_meta.get("cache_epoch", 0)),
                    "cache_batch_idx": int(last_batch_meta.get("batch_idx", -1)),
                    "batch_sha256": last_batch_meta.get("batch_sha256"),
                    "lr_schedule_position": int(final_position),
                }
                add_moe_extra(extra_metrics, last_metrics)
                add_l2_sp_extra(extra_metrics, last_metrics)
                if val_reader is not None:
                    val_metrics = run_validation()
                    if val_metrics:
                        extra_metrics.update(val_metrics)
                        if best_ckpt_path:
                            best_value = float(
                                val_metrics.get(args.best_ckpt_metric, math.nan)
                            )
                            if math.isfinite(best_value) and best_value < best_ckpt_value:
                                best_ckpt_value = best_value
                                best_ckpt_step = completed
                                save_npz_params(
                                    best_ckpt_path,
                                    params,
                                    best_checkpoint_metadata(
                                        completed,
                                        total_tokens,
                                        schedule_tokens,
                                        best_value,
                                        val_metrics,
                                    ),
                                )
                                logger.update_config(
                                    best_checkpoint=os.path.abspath(best_ckpt_path),
                                    best_checkpoint_metric=args.best_ckpt_metric,
                                    best_checkpoint_value=best_ckpt_value,
                                    best_checkpoint_step=best_ckpt_step,
                                )
                                print(
                                    f"[ckpt] best {args.best_ckpt_metric}="
                                    f"{best_value:.6f} step={completed} -> {best_ckpt_path}",
                                    flush=True,
                                )
                        extra_metrics.update({
                            "best_ckpt_metric": args.best_ckpt_metric,
                            "best_ckpt_value": best_ckpt_value,
                            "best_ckpt_step": best_ckpt_step,
                        })
            else:
                extra_metrics = {}
                add_moe_extra(extra_metrics, last_metrics)
                add_l2_sp_extra(extra_metrics, last_metrics)
                add_diffusion_extra(extra_metrics, last_metrics, last_batch_meta, final_position)
                if diffusion_lm_enabled and args.val_data:
                    val_metrics = run_validation()
                    if val_metrics:
                        extra_metrics.update(val_metrics)
                        extra_metrics.update(maybe_save_best_from_validation(
                            val_metrics, completed, total_tokens, schedule_tokens
                        ))
                        extra_metrics.update(maybe_update_early_stop(val_metrics, completed))
            logger.log(completed, last_loss, lr, total_tokens, time.time() - run_wall0,
                       extra=extra_metrics)
        logger.set_status("stopped" if stop_reason else "done")
    if logger and args.ckpt_every and completed:
        save_npz_params(ckpt_path, params, {
            "run_id": run_id,
            "step": completed,
            "tokens": total_tokens,
            "schedule_tokens": int(schedule_tokens),
            "model_size": model_size_from_shape(args.d_model, args.n_heads, args.n_layers),
            "init_checkpoint_source": args.init_checkpoint_source or None,
            "init_checkpoint_format": init_checkpoint_format,
            "shrink_factor": args.shrink_factor if args.init_checkpoint else None,
            "perturb_factor": args.perturb_factor if args.init_checkpoint else None,
            "perturb_mode": args.perturb_mode if args.init_checkpoint else None,
            "trainable_scope": args.trainable_scope,
            "trainable_params": n_trainable_params,
            "total_params": n_params,
            "l2_sp_weight": args.l2_sp_weight,
            "l2_sp_anchor": (
                os.path.abspath(args.init_checkpoint) if args.l2_sp_weight > 0 else None
            ),
            "best_ckpt_metric": args.best_ckpt_metric if args.save_best_ckpt else None,
            "best_ckpt_value": (
                best_ckpt_value if math.isfinite(best_ckpt_value) else None
            ),
            "best_ckpt_step": best_ckpt_step or None,
            "moe_enabled": moe_enabled,
            "moe_num_experts": args.moe_num_experts if moe_enabled else None,
            "moe_routing": args.moe_routing if moe_enabled else None,
            "moe_router_aux_backprop_hidden": (
                args.moe_router_aux_backprop_hidden if moe_enabled else None
            ),
            "moe_cluster_routing": args.moe_cluster_routing if moe_enabled else None,
            "moe_cluster_hash_seed": (
                args.moe_cluster_hash_seed
                if moe_enabled and args.moe_cluster_routing != "none" else None
            ),
            "moe_cluster_map_npz": (
                os.path.abspath(args.moe_cluster_map_npz)
                if moe_enabled and args.moe_cluster_map_npz else None
            ),
            "moe_cluster_router_ce_weight": (
                args.moe_cluster_router_ce_weight
                if moe_enabled and args.moe_cluster_routing != "none" else None
            ),
            "moe_layers": args.moe_layers if moe_enabled else None,
            "moe_top_k": args.moe_top_k if moe_enabled else None,
            "final": True,
        })
        print(f"[ckpt] final -> {ckpt_path}", flush=True)

    row = {
        "framework": "jax",
        "dtype": args.dtype,
        "optimizer": args.optimizer,
        "fp8_format": args.fp8_format if args.dtype == "fp8" else None,
        "compute_dtype": str(compute_dtype).replace("<class 'jax.numpy.", "").replace("'>", ""),
        "fp8_compute_dtype": args.fp8_compute_dtype if args.dtype == "fp8" else None,
        "fp8_matmul": args.fp8_matmul if args.dtype == "fp8" else None,
        "fp8_te_scaling": te_scaling,
        "fp8_scope": (
            "all_linears" if args.fp8_include_head else "transformer_body_linears_only"
        ) if args.dtype == "fp8" else None,
        "fp8_skip_roots": [] if (args.dtype == "fp8" and args.fp8_include_head) else (
            ["sequence_head"] if args.dtype == "fp8" else None
        ),
        "fp8_backward": args.fp8_backward if (
            args.dtype == "fp8" and args.fp8_matmul == "scaled"
        ) else None,
        "fp8_block_size": args.fp8_block_size if (
            args.dtype == "fp8" and args.fp8_matmul == "scaled"
        ) else None,
        "fp8_amax_target": args.fp8_amax_target if args.dtype == "fp8" else None,
        "attention": ("dot_product_attention:" + (attention_impl or "auto")) if use_dpa else "manual",
        "loader": args.loader,
        "data": data_name,
        "objective": args.objective,
        "diffusion_min_t": args.diffusion_min_t if diffusion_lm_enabled else None,
        "diffusion_max_t": args.diffusion_max_t if diffusion_lm_enabled else None,
        "diffusion_seed": (
            args.seed + (args.diffusion_seed if args.diffusion_seed else 917_503)
            if diffusion_lm_enabled else None
        ),
        "diffusion_loss": (
            "absorbing_mask_elbo_sum_ce_over_maskable_tokens_div_t"
            if diffusion_lm_enabled else None
        ),
        "val_data": os.path.abspath(args.val_data) if args.val_data else None,
        "val_seed": args.val_seed if args.val_data else None,
        "prefetch_batches": args.prefetch_batches,
        "first_batch": first_batch_sig,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "d_model": args.d_model,
        "n_heads": args.n_heads,
        "n_layers": args.n_layers,
        "model_size": model_size_from_shape(args.d_model, args.n_heads, args.n_layers),
        "moe_enabled": moe_enabled,
        "moe_num_experts": args.moe_num_experts if moe_enabled else None,
        "moe_routing": args.moe_routing if moe_enabled else None,
        "trainable_scope": args.trainable_scope,
        "trainable_params": n_trainable_params,
        "total_params": n_params,
        "moe_router_aux_backprop_hidden": (
            args.moe_router_aux_backprop_hidden if moe_enabled else None
        ),
        "moe_cluster_routing": args.moe_cluster_routing if moe_enabled else None,
        "moe_cluster_hash_seed": (
            args.moe_cluster_hash_seed
            if moe_enabled and args.moe_cluster_routing != "none" else None
        ),
        "moe_cluster_map_npz": (
            os.path.abspath(args.moe_cluster_map_npz)
            if moe_enabled and args.moe_cluster_map_npz else None
        ),
        "moe_cluster_map_metadata": (
            cluster_map_metadata
            if moe_enabled and args.moe_cluster_map_npz else None
        ),
        "moe_cluster_router_ce_weight": (
            args.moe_cluster_router_ce_weight
            if moe_enabled and args.moe_cluster_routing != "none" else None
        ),
        "moe_layers": args.moe_layers if moe_enabled else None,
        "moe_top_k": args.moe_top_k if moe_enabled else None,
        "moe_capacity_factor": args.moe_capacity_factor if moe_enabled else None,
        "moe_perturb_factor": args.moe_perturb_factor if moe_enabled else None,
        "moe_load_balance_weight": args.moe_load_balance_weight if moe_enabled else None,
        "moe_router_noise": args.moe_router_noise if moe_enabled else None,
        "remat": args.remat,
        "steps": completed,
        "stop_reason": stop_reason or None,
        "compile_s": compile_s,
        "elapsed_s": elapsed,
        "tokens": total_tokens,
        "tokens_per_s": (total_tokens / elapsed) if elapsed and completed else 0.0,
        "ms_per_step": (1000.0 * elapsed / completed) if completed else 0.0,
        "last_loss": last_loss,
        "run_id": run_id or None,
        "init_checkpoint": os.path.abspath(args.init_checkpoint) if args.init_checkpoint else None,
        "init_checkpoint_source": args.init_checkpoint_source or None,
        "init_checkpoint_format": init_checkpoint_format,
        "shrink_factor": args.shrink_factor if args.init_checkpoint else None,
        "perturb_factor": args.perturb_factor if args.init_checkpoint else None,
        "perturb_mode": args.perturb_mode if args.init_checkpoint else None,
        "lr_schedule_unit": "tokens" if token_lr_schedule else "steps",
        "lr_schedule": args.lr_schedule,
        "lr_warmup_tokens": args.lr_warmup_tokens if token_lr_schedule else None,
        "lr_total_tokens": args.lr_total_tokens if token_lr_schedule else None,
        "lr_schedule_tokens": int(schedule_tokens) if token_lr_schedule else None,
        "lr_min_frac": args.lr_min_frac,
        "lr_decay_frac": args.lr_decay_frac,
        "weight_decay": args.weight_decay,
        "no_weight_decay_embeddings": args.no_weight_decay_embeddings,
        "l2_sp_weight": args.l2_sp_weight,
        "l2_sp_anchor": os.path.abspath(args.init_checkpoint) if args.l2_sp_weight > 0 else None,
        "save_best_ckpt": args.save_best_ckpt,
        "best_ckpt_metric": args.best_ckpt_metric if args.save_best_ckpt else None,
        "best_ckpt_value": best_ckpt_value if math.isfinite(best_ckpt_value) else None,
        "best_ckpt_step": best_ckpt_step or None,
        "best_ckpt_path": os.path.abspath(best_ckpt_path) if best_ckpt_path and best_ckpt_step else None,
        "grad_clip": args.grad_clip,
        "init_scheme": args.init_scheme,
        "init_std": args.init_std,
        "init_checkpoint": os.path.abspath(args.init_checkpoint) if args.init_checkpoint else None,
        "init_checkpoint_source": args.init_checkpoint_source or None,
    }
    if distill_reader is not None:
        row.update({
            "objective": "distill_esmc6b",
            "distill_manifest": os.path.abspath(args.distill_manifest),
            "cache_batches": len(distill_reader),
            "cache_tokens": distill_reader.total_real_tokens,
            "distill_pad_to": distill_pad_to,
            "distill_combine_batches": args.distill_combine_batches,
            "effective_batch": args.batch_size * args.distill_combine_batches,
            "distill_cluster_sidecar_dir": (
                os.path.abspath(args.distill_cluster_sidecar_dir)
                if args.distill_cluster_sidecar_dir else None
            ),
        })
        if distill_filter_enabled:
            row.update({
                "distill_filter_cluster_map_npz": os.path.abspath(
                    args.distill_filter_cluster_map_npz
                ),
                "distill_filter_map_metadata": distill_filter_map_metadata,
                "distill_filter_expert_id": args.distill_filter_expert_id,
            })
        if val_reader is not None:
            row.update({
                "distill_val_manifest": os.path.abspath(args.distill_val_manifest),
                "distill_val_cluster_sidecar_dir": (
                    os.path.abspath(args.distill_val_cluster_sidecar_dir)
                    if args.distill_val_cluster_sidecar_dir else None
                ),
                "val_every": args.val_every,
                "val_batches": args.val_batches,
                "val_distill_combine_batches": val_combine_batches,
                "val_cache_batches": len(val_reader),
                "val_cache_tokens": val_reader.total_real_tokens,
                "early_stop_patience_vals": args.early_stop_patience_vals or None,
                "early_stop_min_delta": (
                    args.early_stop_min_delta if args.early_stop_patience_vals else None
                ),
                "early_stop_warmup_steps": (
                    args.early_stop_warmup_steps if args.early_stop_patience_vals else None
                ),
                "early_stop_metric": (
                    args.early_stop_metric if args.early_stop_patience_vals else None
                ),
            })
    print(
        f"jax {args.dtype:>4} {args.optimizer:>5} {row['tokens_per_s']:>10,.0f} tok/s "
        f"{row['ms_per_step']:>8.1f} ms/step compile={compile_s:.1f}s "
        f"loss={row['last_loss']:.4f}",
        flush=True,
    )
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(row, f, indent=2)


if __name__ == "__main__":
    main()
