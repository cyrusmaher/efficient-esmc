#!/usr/bin/env python3
"""Build a quality/size frontier report for the 300M and ESMC-6B candidates.

This report deliberately distinguishes measured absolute loss from paired quantization drift.
Older int4 validation reports contain only the latter, so the script records an estimated CE only
as a clearly labelled diagnostic and never treats it as an evaluation result.

The script is CPU-safe. It does not load model weights or launch a GPU job. Once a GPU is
available, rerun ``tools/validate_esmc6b_int4.py`` with its updated report writer and provide the
same-manifest 300M/6B absolute evaluation outputs here.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


DEFAULT_STUDENT_RUN = "runs/distill-jax-bf16-300m-lr1e5-c16-frombase-20260624-232656"
DEFAULT_QUANT_REPORTS = (
    "quant_artifacts/esmc-6b/validation-bf16-vs-int4-headbf16-20260630-16b.json",
    "quant_artifacts/esmc-6b/validation-bf16-vs-int4-nf4-dq-head-attnproj-bf16-20260630-16b.json",
)
TEACHER_PARAMS = 6_352_000_000
TEACHER_UPSTREAM_SIZE_GIB = 25.4


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _best_validation_row(run_dir: Path) -> dict[str, Any]:
    rows = []
    path = run_dir / "metrics.jsonl"
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if row.get("val_loss") is not None:
                    rows.append(row)
    if not rows:
        raise ValueError(f"no validation rows found in {path}")
    return min(rows, key=lambda row: float(row["val_loss"]))


def _gib(path: Path) -> float | None:
    if not path.is_file():
        return None
    return path.stat().st_size / (1024**3)


def _artifact_path(root: Path, report: dict[str, Any]) -> Path:
    raw = Path(str(report["artifact_dir"]))
    return raw if raw.is_absolute() else root / raw


def _quant_entry(root: Path, report_path: Path, teacher_ce: float) -> dict[str, Any]:
    report = _read_json(report_path)
    metrics = report.get("metrics") or {}
    artifact = _artifact_path(root, report)
    state_path = artifact / "model_state.pt"
    metadata_path = artifact / "metadata.json"
    metadata = _read_json(metadata_path) if metadata_path.is_file() else {}
    ce_delta = ((metrics.get("ce_delta") or {}).get("mean"))
    measured_ce = ((metrics.get("cand_ce") or {}).get("mean"))
    measured_ref_ce = ((metrics.get("ref_ce") or {}).get("mean"))
    return {
        "name": artifact.name,
        "kind": "esmc-6b-int4",
        "parameters": TEACHER_PARAMS,
        "disk_gib": _gib(state_path),
        "disk_source": str(state_path) if state_path.is_file() else None,
        "absolute_mlm_ce": measured_ce,
        "absolute_mlm_ce_source": "quant_validation_report" if measured_ce is not None else None,
        "validation_scope": f"{report.get('batches')} paired batches / {report.get('masked_tokens')} masked tokens",
        "reference_mlm_ce_in_quant_report": measured_ref_ce,
        "estimated_absolute_mlm_ce": (
            teacher_ce + float(ce_delta) if ce_delta is not None else None
        ),
        "estimated_absolute_mlm_ce_note": (
            "teacher CE plus paired CE delta; not a same-manifest absolute evaluation"
            if ce_delta is not None and measured_ce is None else None
        ),
        "paired_validation": {
            "report": str(report_path),
            "batches": report.get("batches"),
            "masked_tokens": report.get("masked_tokens"),
            "kl_ref_int4_t_mean": (metrics.get("kl_ref_int4_t") or {}).get("mean"),
            "top1_agreement": metrics.get("top1_agreement"),
            "top5_overlap": metrics.get("top5_overlap"),
            "ce_delta_mean": ce_delta,
            "entropy_delta_abs_mean": (metrics.get("entropy_delta") or {}).get("mean"),
        },
        "runtime": {
            "load_s": metadata.get("load_s"),
            "smoke_peak_mem_mib": ((metadata.get("smoke") or {}).get("peak_mem_mib")),
            "tokens_per_s": None,
            "peak_vram_mib": None,
        },
    }


def build_report(root: Path, student_run: str, quant_reports: list[str]) -> dict[str, Any]:
    run_dir = root / student_run
    student_meta = _read_json(run_dir / "meta.json")
    student_baselines = _read_json(run_dir / "distill_baselines.json")
    student_val = _best_validation_row(run_dir)
    teacher_ce = float(student_baselines["teacher"]["mlm_loss"])
    student_ce = float(student_val["val_mlm_loss"])
    checkpoint = run_dir / "latest.npz"

    rows = [
        {
            "name": "esmc-300m-distilled-jax",
            "kind": "student",
            "parameters": student_meta.get("n_params"),
            "disk_gib": _gib(checkpoint),
            "disk_source": str(checkpoint) if checkpoint.is_file() else None,
            "absolute_mlm_ce": student_ce,
            "absolute_mlm_ce_source": str(run_dir / "metrics.jsonl"),
            "validation_scope": f"{student_val.get('val_batches', 'unknown')} validation batches",
            "estimated_absolute_mlm_ce": None,
            "estimated_absolute_mlm_ce_note": None,
            "paired_validation": None,
            "runtime": {
                "load_s": None,
                "smoke_peak_mem_mib": None,
                "tokens_per_s": None,
                "peak_vram_mib": None,
            },
        },
        {
            "name": "esmc-6b-bf16-teacher",
            "kind": "teacher",
            "parameters": TEACHER_PARAMS,
            "disk_gib": TEACHER_UPSTREAM_SIZE_GIB,
            "disk_source": "upstream ESMC-6B model card / local experiment notes",
            "absolute_mlm_ce": teacher_ce,
            "absolute_mlm_ce_source": str(run_dir / "distill_baselines.json"),
            "validation_scope": f"{student_baselines.get('teacher_meta', {}).get('n_batches', 'unknown')} validation batches",
            "estimated_absolute_mlm_ce": None,
            "estimated_absolute_mlm_ce_note": None,
            "paired_validation": None,
            "runtime": {
                "load_s": None,
                "smoke_peak_mem_mib": None,
                "tokens_per_s": None,
                "peak_vram_mib": None,
            },
        },
    ]
    for report in quant_reports:
        report_path = root / report
        if report_path.is_file():
            rows.append(_quant_entry(root, report_path, teacher_ce))

    measured_abs = [row for row in rows if row.get("absolute_mlm_ce") is not None]
    return {
        "schema": "protein-lm-model-frontier-v1",
        "status": "incomplete_without_same_manifest_int4_absolute_eval_and_runtime",
        "comparison": {
            "validation_objective": "masked-position MLM CE",
            "student_best_validation": student_val,
            "teacher_ce_nats": teacher_ce,
            "student_teacher_ce_gap_nats": student_ce - teacher_ce,
            "measured_absolute_rows": len(measured_abs),
            "missing": [
                "absolute int4 MLM CE on the shared validation manifest",
                "absolute 300M MLM CE over all shared validation batches",
                "tokens per second for all candidates",
                "peak VRAM for all candidates",
                "ProteinGym per-assay scores",
            ],
        },
        "models": rows,
    }


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "—"
        return f"{value:.{digits}f}"
    return str(value)


def _ppl(value: Any) -> float | None:
    if value is None:
        return None
    value = float(value)
    return math.exp(value) if math.isfinite(value) else None


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Model quality/size frontier",
        "",
        f"Status: `{report['status']}`",
        "",
        "Absolute MLM CE is measured only where the source report contains it. Quantized CE values",
        "shown as estimates are teacher CE plus paired CE drift; they are not a substitute for a",
        "same-manifest absolute evaluation.",
        "",
        "| model | validation scope | parameters | disk GiB | MLM CE | pseudo-PPL | estimated CE | tok/s | load s | peak MiB |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["models"]:
        runtime = row.get("runtime") or {}
        lines.append(
            f"| {row['name']} | {row.get('validation_scope', '—')} | "
            f"{_fmt(row.get('parameters'), 0)} | {_fmt(row.get('disk_gib'), 2)} | "
            f"{_fmt(row.get('absolute_mlm_ce'))} | {_fmt(_ppl(row.get('absolute_mlm_ce')), 2)} | "
            f"{_fmt(row.get('estimated_absolute_mlm_ce'))} | "
            f"{_fmt(runtime.get('tokens_per_s'), 0)} | {_fmt(runtime.get('load_s'), 2)} | "
            f"{_fmt(runtime.get('peak_vram_mib') or runtime.get('smoke_peak_mem_mib'), 0)} |"
        )
    lines += [
        "",
        "## Current paired int4 evidence",
        "",
        "| artifact | masked tokens | KL(ref||int4) | top-1 | CE delta |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in report["models"]:
        paired = row.get("paired_validation")
        if not paired:
            continue
        lines.append(
            f"| {row['name']} | {paired.get('masked_tokens', '—')} | "
            f"{_fmt(paired.get('kl_ref_int4_t_mean'))} | "
            f"{_fmt(paired.get('top1_agreement'), 3)} | "
            f"{_fmt(paired.get('ce_delta_mean'))} |"
        )
    lines += [
        "",
        "## Required next measurements",
        "",
        *[f"- {item}" for item in report["comparison"]["missing"]],
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--student-run", default=DEFAULT_STUDENT_RUN)
    parser.add_argument("--quant-report", action="append", dest="quant_reports")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-markdown", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    reports = args.quant_reports or list(DEFAULT_QUANT_REPORTS)
    report = build_report(root, args.student_run, reports)
    payload = json.dumps(report, indent=2) + "\n"
    markdown = render_markdown(report)
    if args.output_json:
        output = args.output_json if args.output_json.is_absolute() else root / args.output_json
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload, encoding="utf-8")
    if args.output_markdown:
        output = args.output_markdown if args.output_markdown.is_absolute() else root / args.output_markdown
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(markdown, encoding="utf-8")
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
