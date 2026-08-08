import json
from pathlib import Path

from tools.compare_model_frontier import build_report, render_markdown


def test_frontier_distinguishes_measured_and_estimated_quantized_ce(tmp_path: Path):
    run_dir = tmp_path / "runs" / "student"
    run_dir.mkdir(parents=True)
    (run_dir / "meta.json").write_text(json.dumps({"n_params": 332_997_184}))
    (run_dir / "distill_baselines.json").write_text(json.dumps({
        "teacher": {"mlm_loss": 1.284472},
        "teacher_meta": {"n_batches": 4096},
    }))
    (run_dir / "metrics.jsonl").write_text(json.dumps({
        "val_loss": 1.60,
        "val_mlm_loss": 1.68,
        "val_batches": 64,
    }) + "\n")
    (run_dir / "latest.npz").write_bytes(b"student")

    artifact = tmp_path / "quant_artifacts" / "candidate"
    artifact.mkdir(parents=True)
    (artifact / "model_state.pt").write_bytes(b"quantized")
    (artifact / "metadata.json").write_text(json.dumps({
        "load_s": 2.5,
        "smoke": {"peak_mem_mib": 1234},
    }))
    report = tmp_path / "quant.json"
    report.write_text(json.dumps({
        "artifact_dir": "quant_artifacts/candidate",
        "batches": 16,
        "masked_tokens": 807,
        "metrics": {
            "ce_delta": {"mean": 0.03},
            "kl_ref_int4_t": {"mean": 0.009},
            "top1_agreement": 0.93,
            "top5_overlap": 1.0,
            "entropy_delta": {"mean": 0.08},
        },
    }))

    result = build_report(tmp_path, "runs/student", ["quant.json"])
    student, teacher, quant = result["models"]
    assert student["absolute_mlm_ce"] == 1.68
    assert teacher["absolute_mlm_ce"] == 1.284472
    assert quant["absolute_mlm_ce"] is None
    assert quant["estimated_absolute_mlm_ce"] == 1.314472
    assert quant["runtime"]["load_s"] == 2.5
    assert "estimated CE" in render_markdown(result)
