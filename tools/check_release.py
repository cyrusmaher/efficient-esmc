#!/usr/bin/env python3
"""Check the source-release boundary without importing optional ML dependencies.

This is intentionally a small, read-only preflight. It verifies that the curated release files
exist, generated artifact roots are ignored, and the citation file has been assigned a real
repository URL before a public push.
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path


REQUIRED = (
    "README.md",
    "DATA.md",
    "LICENSE",
    "NOTICE",
    "CITATION.cff",
    "RELEASE.md",
    "docs/results.md",
    "docs/reproducibility.md",
    "model_cards/esmc-300m-distilled-jax.md",
    "model_cards/esmc-6b-nf4-research.md",
    "pyproject.toml",
)
GENERATED_ROOTS = (
    "runs",
    "logs",
    "reports",
    "quant_artifacts",
    "runs_invalid",
    "runs_lrfinder",
    "runs_smoke",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_ignored(root: Path, relative: str) -> str | None:
    result = subprocess.run(
        ["git", "check-ignore", "-q", "--", relative],
        cwd=root,
        check=False,
    )
    return None if result.returncode == 0 else relative


def validate_checkpoint(path: Path, expected_sha256: str | None) -> list[str]:
    errors: list[str] = []
    if not path.is_file():
        return [f"checkpoint does not exist: {path}"]
    if not zipfile.is_zipfile(path):
        errors.append(f"checkpoint is not a readable NumPy .npz archive: {path}")
    if expected_sha256 and sha256(path) != expected_sha256.lower():
        errors.append(f"checkpoint SHA256 mismatch: {path}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--checkpoint", type=Path, help="optional .npz artifact to validate")
    parser.add_argument("--sha256", help="expected SHA256 for --checkpoint")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="fail until CITATION.cff has a concrete GitHub repository URL",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    errors: list[str] = []

    for relative in REQUIRED:
        if not (root / relative).is_file():
            errors.append(f"missing required release file: {relative}")

    citation = root / "CITATION.cff"
    if citation.is_file():
        content = citation.read_text(encoding="utf-8")
        if args.strict and "OWNER/REPOSITORY" in content:
            errors.append("CITATION.cff still contains the OWNER/REPOSITORY placeholder")

    for relative in GENERATED_ROOTS:
        if check_ignored(root, relative) is not None:
            errors.append(f"generated root is not ignored by Git: {relative}")

    if args.sha256 and not args.checkpoint:
        errors.append("--sha256 requires --checkpoint")
    if args.checkpoint:
        checkpoint = args.checkpoint if args.checkpoint.is_absolute() else root / args.checkpoint
        errors.extend(validate_checkpoint(checkpoint.resolve(), args.sha256))

    if errors:
        for error in errors:
            print(f"[release] ERROR: {error}", file=sys.stderr)
        return 1

    print(f"[release] OK: {len(REQUIRED)} curated files present")
    print(f"[release] OK: {len(GENERATED_ROOTS)} generated roots ignored")
    if args.checkpoint:
        checkpoint = args.checkpoint if args.checkpoint.is_absolute() else root / args.checkpoint
        print(f"[release] OK: checkpoint sha256={sha256(checkpoint.resolve())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
