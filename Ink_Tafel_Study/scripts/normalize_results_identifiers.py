#!/usr/bin/env python3
"""Normalize human-facing RESULTS identifiers to the canonical 97-record grain.

The canonical ``record_id`` is the human-facing ordering key.  ``curve_id`` is
retained verbatim because it is the immutable key bound to Bayesian evidence
and image hashes.  Image bytes are never modified; only filenames and the
corresponding path fields are changed.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CANONICAL_MASTER = ROOT / "Data" / "canonical_97" / "master.csv"
PPC_DIR = ROOT / "RESULTS" / "01_PPC_REVIEW"
QC_DIR = ROOT / "RESULTS" / "02_TAFEL_CURVE_QC"


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader.fieldnames), list(reader)


def write_csv_atomic(
    path: Path, fieldnames: list[str], rows: list[dict[str, str]]
) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            extrasaction="raise",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_mapping() -> dict[str, int]:
    _, rows = read_csv(CANONICAL_MASTER)
    mapping = {row["curve_id"]: int(row["record_id"]) for row in rows}
    if len(rows) != 97 or len(mapping) != 97:
        raise ValueError("Canonical master must contain 97 unique curve IDs")
    if set(mapping.values()) != set(range(1, 98)):
        raise ValueError("Canonical master must contain record IDs 1 through 97")
    if "sr050" in mapping:
        raise ValueError("Excluded duplicate sr050 must not enter RESULTS")
    return mapping


def ppc_name(record_id: int, curve_id: str) -> str:
    return (
        f"record_{record_id:03d}__curve_{curve_id}__posterior_predictive.png"
    )


def qc_name(record_id: int, curve_id: str) -> str:
    return f"record_{record_id:03d}__curve_{curve_id}__qc.png"


def resolve_existing_image(directory: Path, old_name: str, new_name: str) -> Path:
    old_path = directory / old_name
    new_path = directory / new_name
    existing = [path for path in (old_path, new_path) if path.is_file()]
    if len(existing) != 1:
        raise ValueError(
            f"Expected exactly one old/new image for {old_name}: {existing}"
        )
    return existing[0]


def normalize() -> dict[str, int]:
    mapping = canonical_mapping()
    ppc_image_dir = PPC_DIR / "ready"
    qc_image_dir = QC_DIR / "images"

    # Full preflight before any mutation.
    ppc_moves: list[tuple[Path, Path, str]] = []
    qc_moves: list[tuple[Path, Path, str]] = []
    for curve_id, record_id in mapping.items():
        ppc_new = ppc_name(record_id, curve_id)
        ppc_source = resolve_existing_image(
            ppc_image_dir,
            f"{curve_id}_posterior_predictive.png",
            ppc_new,
        )
        ppc_moves.append((ppc_source, ppc_image_dir / ppc_new, sha256(ppc_source)))

        qc_new = qc_name(record_id, curve_id)
        qc_source = resolve_existing_image(qc_image_dir, f"{curve_id}.png", qc_new)
        qc_moves.append((qc_source, qc_image_dir / qc_new, sha256(qc_source)))

    csv_paths = {
        "ppc_selection": PPC_DIR / "PPC_SELECTION.csv",
        "ppc_review": PPC_DIR / "ppc_review.csv",
        "curve_manifest": QC_DIR / "curve_manifest.csv",
        "curve_fit_summary": QC_DIR / "curve_fit_summary.csv",
        "model_comparison": QC_DIR / "model_comparison.csv",
        "qc_review_queue": QC_DIR / "qc_review_queue.csv",
    }
    tables = {name: read_csv(path) for name, path in csv_paths.items()}

    for name, (_, rows) in tables.items():
        if name == "model_comparison":
            expected_rows = 485
        elif name == "qc_review_queue":
            expected_rows = 28
        else:
            expected_rows = 97
        if len(rows) != expected_rows:
            raise ValueError(f"Unexpected row count for {name}: {len(rows)}")
        unknown = sorted({row["curve_id"] for row in rows} - set(mapping))
        if unknown:
            raise ValueError(f"Unknown curve IDs in {name}: {unknown}")

    ppc_hash_by_curve = {curve_id: image_hash for curve_id, (_, _, image_hash) in zip(mapping, ppc_moves)}

    # Rename image files without touching their contents.
    for source, destination, _ in ppc_moves + qc_moves:
        if source != destination:
            source.rename(destination)

    # Normalize canonical record aliases and path fields.
    for name, (fieldnames, rows) in tables.items():
        for row in rows:
            curve_id = row["curve_id"]
            record_id = mapping[curve_id]
            if "sample_record" in row:
                row["sample_record"] = str(record_id)
            if name == "ppc_selection":
                relative = f"ready/{ppc_name(record_id, curve_id)}"
                row["source_ppc_path"] = relative
                row["published_relative_path"] = relative
                if row["ppc_plot_sha256"] != ppc_hash_by_curve[curve_id]:
                    raise ValueError(f"PPC hash mismatch for {curve_id}")
            elif name == "ppc_review":
                if row["ppc_plot_sha256"] != ppc_hash_by_curve[curve_id]:
                    raise ValueError(f"PPC review hash mismatch for {curve_id}")
            elif name == "qc_review_queue":
                row["image_path"] = (
                    "RESULTS/02_TAFEL_CURVE_QC/images/"
                    + qc_name(record_id, curve_id)
                )
        write_csv_atomic(csv_paths[name], fieldnames, rows)

    # Postconditions: exact filenames, unchanged image bytes, canonical mapping.
    expected_ppc = {
        ppc_name(record_id, curve_id) for curve_id, record_id in mapping.items()
    }
    expected_qc = {
        qc_name(record_id, curve_id) for curve_id, record_id in mapping.items()
    }
    actual_ppc = {path.name for path in ppc_image_dir.glob("*.png")}
    actual_qc = {path.name for path in qc_image_dir.glob("*.png")}
    if actual_ppc != expected_ppc or actual_qc != expected_qc:
        raise ValueError("RESULTS image filenames do not match canonical mapping")
    for _, destination, original_hash in ppc_moves + qc_moves:
        if sha256(destination) != original_hash:
            raise ValueError(f"Image bytes changed during rename: {destination}")

    for name, path in csv_paths.items():
        _, rows = read_csv(path)
        mismatches = [
            row["curve_id"]
            for row in rows
            if "sample_record" in row
            and int(row["sample_record"]) != mapping[row["curve_id"]]
        ]
        if mismatches:
            raise ValueError(f"Canonical record mismatch in {name}: {mismatches}")

    return {
        "canonical_records": len(mapping),
        "ppc_images_renamed": sum(source != destination for source, destination, _ in ppc_moves),
        "qc_images_renamed": sum(source != destination for source, destination, _ in qc_moves),
        "csv_tables_normalized": len(csv_paths),
    }


if __name__ == "__main__":
    result = normalize()
    print(result)
