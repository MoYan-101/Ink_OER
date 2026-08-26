#!/usr/bin/env python3
"""Inventory and safely relocate the superseded kNN-era workspace.

The script is intentionally two phase.  ``snapshot`` hashes every move
candidate and critical retained source.  ``move`` refuses to run without that
snapshot, preserves relative paths under ``archive/legacy_20260716/workspace``,
rehashes the destination, and fails if any byte differs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


MOVE_CANDIDATES = (
    "README.md",
    "AGENTS.md",
    "run.sh",
    "requirements.txt",
    "config/knn_tafel.env",
    "knn_tafel_anchor.py",
    "knn_tafel_core.py",
    "knn_tafel_train.py",
    "knn_tafel_visualize.py",
    "final_training_dataset_and_features.md",
    "Data_preprocessing",
    "outputs/knn_tafel_anchor",
    "KNN_refit_58",
    "Current_conditioned_Tafel",
)

CRITICAL_RETAINED = (
    "Data/Data_ink_cleansed_0520_v3.xlsx",
    "Data/Data_ink_0523.csv",
    "Data/ink_properties.xlsx",
    "Tafel_refitting/outputs/20260714_040837/model_config.json",
    "Tafel_refitting/outputs/20260714_040837/csv/curve_fit_summary.csv",
    "Tafel_refitting/outputs/20260714_040837/csv/curve_points_audited.csv",
    "Tafel_refitting/outputs/20260714_040837/csv/bootstrap_draws.csv",
    "backups/final/backup_file_checksums.sha256",
)

CANONICAL_RUNS = {
    "tafel_refit": "Tafel_refitting/outputs/20260714_040837",
    "current_conditioned": "Current_conditioned_Tafel/results/models/20260715_primary_small_repeated_grouped_cv_v3",
    "frozen_knn": "backups/final",
    "bayesian_58": "KNN_refit_58/data/Data_ink_refit_58_bayesian.csv",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def files_under(paths: Iterable[Path], root: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for source in paths:
        candidates = [source] if source.is_file() else sorted(source.rglob("*"))
        for path in candidates:
            if path.is_file():
                rows.append(
                    {
                        "path": str(path.relative_to(root)),
                        "size_bytes": path.stat().st_size,
                        "sha256": sha256(path),
                    }
                )
    return rows


def git_output(root: Path, *args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], cwd=root, check=True, capture_output=True, text=True
        ).stdout.rstrip("\n")
    except (OSError, subprocess.CalledProcessError):
        return None


def snapshot(root: Path, archive_root: Path) -> Path:
    archive_root.mkdir(parents=True, exist_ok=True)
    move_paths = [root / rel for rel in MOVE_CANDIDATES if (root / rel).exists()]
    retained_paths = [root / rel for rel in CRITICAL_RETAINED if (root / rel).is_file()]
    top_level = sorted(
        {
            str(path.relative_to(root))
            for path in root.iterdir()
            if path.name not in {".git", ".venv"}
        }
    )
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "repository_root": str(root),
        "git": {
            "branch": git_output(root, "branch", "--show-current"),
            "commit": git_output(root, "rev-parse", "HEAD"),
            "status_porcelain": git_output(root, "status", "--porcelain=v1"),
        },
        "canonical_runs": CANONICAL_RUNS,
        "top_level_inventory": top_level,
        "move_candidates": list(MOVE_CANDIDATES),
        "move_files": files_under(move_paths, root),
        "critical_retained_files": files_under(retained_paths, root),
    }
    path = archive_root / "pre_move_manifest.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    checksum_path = archive_root / "pre_move_checksums.sha256"
    checksum_path.write_text(
        "".join(f"{row['sha256']}  {row['path']}\n" for row in payload["move_files"]),
        encoding="utf-8",
    )
    return path


def move(root: Path, archive_root: Path) -> Path:
    manifest_path = archive_root / "pre_move_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Run the snapshot phase before move")
    before = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {row["path"]: row["sha256"] for row in before["move_files"]}
    destination_root = archive_root / "workspace"
    destination_root.mkdir(parents=True, exist_ok=True)
    for relative in MOVE_CANDIDATES:
        source = root / relative
        if not source.exists():
            continue
        destination = destination_root / relative
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite archive destination: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))
    after_paths = [destination_root / rel for rel in MOVE_CANDIDATES if (destination_root / rel).exists()]
    after_rows = files_under(after_paths, destination_root)
    actual = {row["path"]: row["sha256"] for row in after_rows}
    if expected != actual:
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        changed = sorted(key for key in set(expected) & set(actual) if expected[key] != actual[key])
        raise RuntimeError(
            f"Post-move checksum mismatch: missing={missing[:5]}, extra={extra[:5]}, changed={changed[:5]}"
        )
    result = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "destination_root": str(destination_root),
        "files_verified": len(actual),
        "bytes_verified": sum(path.stat().st_size for path in destination_root.rglob("*") if path.is_file()),
        "all_sha256_match": True,
    }
    path = archive_root / "post_move_verification.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("snapshot", "move"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    root = args.root.resolve()
    archive_root = root / "archive" / "legacy_20260716"
    result = snapshot(root, archive_root) if args.phase == "snapshot" else move(root, archive_root)
    print(result)


if __name__ == "__main__":
    main()
