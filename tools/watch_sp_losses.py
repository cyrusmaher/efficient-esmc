#!/usr/bin/env python3
"""Print one concise validation-loss line per run/step for a shrink-perturb queue."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def iter_metric_files(runs_dir: Path, stamp: str):
    yield from sorted(runs_dir.glob(f"*{stamp}*/metrics.jsonl"))


def run_label(metrics_path: Path) -> str:
    name = metrics_path.parent.name
    prefix = "sp-300m-esmc6b-"
    return name[len(prefix):] if name.startswith(prefix) else name


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs_dir", default="runs_lrfinder")
    parser.add_argument("--stamp", required=True)
    parser.add_argument("--poll_s", type=float, default=20.0)
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    seen: set[tuple[str, int]] = set()
    print(f"watching {runs_dir}/*{args.stamp}*/metrics.jsonl", flush=True)

    while True:
        for metrics_path in iter_metric_files(runs_dir, args.stamp):
            label = run_label(metrics_path)
            try:
                lines = metrics_path.read_text().splitlines()
            except FileNotFoundError:
                continue
            for line in lines:
                if not line.strip():
                    continue
                row = json.loads(line)
                step = row.get("step")
                if step is None or "val_loss" not in row:
                    continue
                key = (str(metrics_path), int(step))
                if key in seen:
                    continue
                seen.add(key)
                print(
                    f"{label} | step {int(step):4d} | "
                    f"val_loss {row['val_loss']:.4f} | "
                    f"val_mlm {row['val_mlm_loss']:.4f} | "
                    f"val_kl {row['val_distill_kl']:.4f} | "
                    f"train_loss {row['loss']:.4f}",
                    flush=True,
                )
        time.sleep(args.poll_s)


if __name__ == "__main__":
    main()
