#!/usr/bin/env python3
"""Build and verify the current PRESTO policy-v2 workflow delivery package.

The package intentionally follows the active scientific lineage only. It does
not copy archive/, interrupted runs, reruns, or superseded model packages.
Source files are never moved or modified.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Iterable
import zipfile


ROOT = Path(__file__).resolve().parent
PACKAGE_NAME = "PRESTO_policy_v2_complete_delivery_20260730"
PACKAGE_DIR = ROOT / PACKAGE_NAME
ARCHIVE_PATH = ROOT / f"{PACKAGE_NAME}.zip"
ARCHIVE_SHA_PATH = ROOT / f"{PACKAGE_NAME}.zip.sha256"

EXCLUDED_NAMES = {
    ".pytest_cache",
    "__pycache__",
    ".venv",
    ".DS_Store",
}
EXCLUDED_SUFFIXES = {".pyc", ".pyo"}


@dataclass(frozen=True)
class CopyItem:
    source: str
    role: str
    copy_mode: str = "exact"


COPY_ITEMS: tuple[CopyItem, ...] = (
    CopyItem("README.md", "project overview"),
    CopyItem("WORKFLOW.md", "canonical paper analysis workflow"),
    CopyItem("AGENTS.md", "analysis editing and reporting guide"),
    CopyItem("CURRENT_MODEL.yaml", "machine-readable active-model pointer"),
    CopyItem("WORKSPACE_MAP.md", "workspace map"),
    CopyItem("Slides", "legacy workflow-path compatibility", "filtered"),
    CopyItem("package_presto_policy_v2_workflow.py", "package rebuild script"),
    CopyItem("validate_active_project.py", "read-only active-state validator"),
    CopyItem("Data/README.md", "raw and processed data map"),
    CopyItem("Data/Data_0718.xlsx", "raw formulation/experiment workbook"),
    CopyItem("Data/Data_ink_0523.csv", "legacy raw-table provenance"),
    CopyItem(
        "Data/Data for refitting/Tafel_fitting_0703.xlsx",
        "raw digitized Tafel-curve workbook",
    ),
    CopyItem(
        "Data/canonical_97_ir_compensation_corrected_v2_20260724",
        "active corrected canonical ML snapshot",
    ),
    CopyItem("Data/provenance", "reviewed provenance workbooks", "filtered"),
    CopyItem("Data/orthogonal_kinetics", "empty import contracts"),
    CopyItem(
        "Ink_Tafel_Study/data/current_support_qc_v2_20260718",
        "current-support QC input tables",
    ),
    CopyItem(
        "Ink_Tafel_Study/outputs/current_97_ir_compensation_corrected_v2_20260724",
        "workflow-bound records, targets, QA, and provenance",
    ),
    CopyItem("Tafel_refitting/README.md", "Bayesian target package overview"),
    CopyItem("Tafel_refitting/DIRECTORY_MAP.md", "Bayesian target code map"),
    CopyItem("Tafel_refitting/pyproject.toml", "Bayesian target environment"),
    CopyItem("Tafel_refitting/uv.lock", "Bayesian target lock file"),
    CopyItem("Tafel_refitting/run.sh", "historical Bayesian target generator entry point"),
    CopyItem("Tafel_refitting/src", "Bayesian refitting library", "filtered"),
    CopyItem("Tafel_refitting/analysis", "formal target scripts", "filtered"),
    CopyItem("Tafel_refitting/config", "Bayesian target configuration", "filtered"),
    CopyItem("Tafel_refitting/notebooks", "Bayesian notebooks", "filtered"),
    CopyItem("Tafel_refitting/tests", "Bayesian target tests", "filtered"),
    CopyItem(
        "Tafel_refitting/outputs/20260723_bayesian_local_line_formal_target_v2",
        "formal Bayesian target evidence",
    ),
    CopyItem("Ink_Tafel_Study/README.md", "integration and ML overview"),
    CopyItem("Ink_Tafel_Study/DIRECTORY_MAP.md", "integration and ML code map"),
    CopyItem("Ink_Tafel_Study/pyproject.toml", "integration environment"),
    CopyItem("Ink_Tafel_Study/requirements.txt", "core requirements"),
    CopyItem("Ink_Tafel_Study/requirements-exploratory-ml.txt", "ML requirements"),
    CopyItem("Ink_Tafel_Study/run.sh", "integration entry point"),
    CopyItem("Ink_Tafel_Study/src", "integration and PRESTO source", "filtered"),
    CopyItem("Ink_Tafel_Study/scripts", "workflow utilities", "filtered"),
    CopyItem("Ink_Tafel_Study/config", "configs, contracts, and registries", "filtered"),
    CopyItem("Ink_Tafel_Study/docs", "artifact and study protocols", "filtered"),
    CopyItem("Ink_Tafel_Study/tests", "integration and ML tests", "filtered"),
    CopyItem("RESULTS/README.md", "controlled-results overview"),
    CopyItem("RESULTS/01_PPC_REVIEW", "approved human-facing PPC publication"),
    CopyItem("RESULTS/02_TAFEL_CURVE_QC", "curve-QC publication"),
    CopyItem("RESULTS/03_TARGET_COMPARISON", "active target comparison"),
    CopyItem(
        "RESULTS/04_MODEL/PRESTO_policy_v2_complete",
        "active probability engine and policy artifacts",
    ),
    CopyItem("RESULTS/05_Feature_importance", "individual PFI and ALE", "filtered"),
    CopyItem("RESULTS/06_REPORT", "source-backed final HTML report", "filtered"),
    CopyItem("RESULTS/Data", "compact human-facing exports"),
)


ARTIFACT_DIRS: tuple[str, ...] = (
    "Data/canonical_97_ir_compensation_corrected_v2_20260724",
    "Tafel_refitting/outputs/20260723_bayesian_local_line_formal_target_v2",
    "RESULTS/04_MODEL/PRESTO_policy_v2_complete/probability_engine",
    "RESULTS/04_MODEL/PRESTO_policy_v2_complete/policy_v2",
)


def sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def should_ignore(_: str, names: list[str]) -> set[str]:
    ignored: set[str] = set()
    for name in names:
        if (
            name in EXCLUDED_NAMES
            or Path(name).suffix in EXCLUDED_SUFFIXES
            or name.startswith("~$")
        ):
            ignored.add(name)
    return ignored


def iter_files(root: Path) -> Iterable[Path]:
    yield from sorted(
        (path for path in root.rglob("*") if path.is_file()),
        key=lambda path: path.as_posix(),
    )


def copy_item(item: CopyItem) -> dict[str, Any]:
    source = ROOT / item.source
    destination = PACKAGE_DIR / item.source
    if not source.exists():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.is_file():
        shutil.copy2(source, destination)
        included_files = 1
        included_bytes = destination.stat().st_size
    else:
        shutil.copytree(
            source,
            destination,
            symlinks=True,
            ignore=should_ignore if item.copy_mode == "filtered" else None,
        )
        files = list(iter_files(destination))
        included_files = len(files)
        included_bytes = sum(path.stat().st_size for path in files)
    return {
        **asdict(item),
        "destination": item.source,
        "included_files": included_files,
        "included_bytes": included_bytes,
    }


def verify_manifest_entries(run: Path) -> dict[str, Any]:
    manifest_path = run / "artifact_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = manifest.get("files", [])
    failures: list[str] = []
    for row in rows:
        path = run / str(row["path"])
        if not path.is_file():
            failures.append(f"missing:{row['path']}")
            continue
        if int(row["size_bytes"]) != path.stat().st_size:
            failures.append(f"size:{row['path']}")
        if str(row["sha256"]) != sha256(path):
            failures.append(f"sha256:{row['path']}")
    return {
        "status": "pass" if not failures else "fail",
        "path": str(run.relative_to(ROOT)),
        "manifest_schema": (
            "tree_manifest_v1"
            if manifest.get("manifest_schema_version") == 1
            else "legacy_file_manifest"
        ),
        "recorded_tree_sha256": manifest.get("tree_sha256"),
        "manifest_file_count": len(rows),
        "entry_failures": failures,
    }


def count_csv_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        next(reader)
        return sum(1 for _ in reader)


def count_gzip_csv_rows(path: Path) -> int:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        next(reader)
        return sum(1 for _ in reader)


def package_readme() -> str:
    return """# PRESTO_policy_v2_complete delivery

Package definition synchronized: 2026-08-15 (Asia/Tokyo)

This is a read-only delivery of the analysis chain used by the Ink
formulation–Tafel paper. It contains raw and processed data, formal target
evidence, the PRESTO/direct-Gower probability engine, policy-v2, individual
feature reliance, ALE, source code, tests, and the source-backed HTML report.
Alternative model results and the cleanup archive are intentionally excluded.

Policy-v2 is the post-hoc High-slope action layer. Its F0.5 utility and
mean-margin aggregation were selected after inspection of the closed outer-OOF
results; its operating metrics are conditional on the selected rule.

Start with `WORKFLOW.md`, `CURRENT_MODEL.yaml`, and `RESULTS/README.md`.

Verification files:

- `PACKAGE_SCOPE.json`: copied sources, roles, and exclusions.
- `SHA256SUMS.txt`: hash and size of every payload file.
- `PACKAGE_QA.json`: record, posterior-draw, PPC, and feature-QA checks.
- The ZIP SHA256 is written beside the archive.

No `.venv`, cache, temporary, archive, or historical model-result directory is
included. Immutable provenance files may retain their original absolute
generation paths; use the matching relative paths inside this delivery.
"""


def write_sha_manifest() -> tuple[Path, list[dict[str, Any]]]:
    manifest_path = PACKAGE_DIR / "SHA256SUMS.txt"
    excluded = {manifest_path, PACKAGE_DIR / "PACKAGE_QA.json"}
    rows: list[dict[str, Any]] = []
    for path in iter_files(PACKAGE_DIR):
        if path in excluded:
            continue
        rows.append(
            {
                "sha256": sha256(path),
                "size_bytes": path.stat().st_size,
                "path": path.relative_to(PACKAGE_DIR).as_posix(),
            }
        )
    manifest_path.write_text(
        "".join(
            f"{row['sha256']}  {row['size_bytes']:>12d}  {row['path']}\n"
            for row in rows
        ),
        encoding="utf-8",
    )
    return manifest_path, rows


def verify_sha_manifest(rows: list[dict[str, Any]]) -> list[str]:
    failures: list[str] = []
    for row in rows:
        path = PACKAGE_DIR / str(row["path"])
        if not path.is_file():
            failures.append(f"missing:{row['path']}")
        elif path.stat().st_size != int(row["size_bytes"]):
            failures.append(f"size:{row['path']}")
        elif sha256(path) != str(row["sha256"]):
            failures.append(f"sha256:{row['path']}")
    return failures


def build_zip() -> dict[str, Any]:
    with zipfile.ZipFile(
        ARCHIVE_PATH,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
        allowZip64=True,
    ) as archive:
        for path in iter_files(PACKAGE_DIR):
            archive.write(
                path,
                arcname=(Path(PACKAGE_NAME) / path.relative_to(PACKAGE_DIR)).as_posix(),
            )
    with zipfile.ZipFile(ARCHIVE_PATH, mode="r") as archive:
        corrupt = archive.testzip()
        names = archive.namelist()
        uncompressed = sum(info.file_size for info in archive.infolist())
    archive_hash = sha256(ARCHIVE_PATH)
    ARCHIVE_SHA_PATH.write_text(
        f"{archive_hash}  {ARCHIVE_PATH.name}\n",
        encoding="utf-8",
    )
    return {
        "status": "pass" if corrupt is None else "fail",
        "archive": ARCHIVE_PATH.name,
        "sha256": archive_hash,
        "size_bytes": ARCHIVE_PATH.stat().st_size,
        "file_count": len(names),
        "uncompressed_size_bytes": uncompressed,
        "first_corrupt_member": corrupt,
    }


def main() -> int:
    if PACKAGE_DIR.exists() or ARCHIVE_PATH.exists() or ARCHIVE_SHA_PATH.exists():
        raise FileExistsError(
            "Package target already exists; refusing to overwrite: "
            f"{PACKAGE_DIR}, {ARCHIVE_PATH}, {ARCHIVE_SHA_PATH}"
        )

    source_verification = {
        relative: verify_manifest_entries(ROOT / relative)
        for relative in ARTIFACT_DIRS
    }
    failed_sources = [
        key
        for key, value in source_verification.items()
        if value["status"] != "pass"
    ]
    if failed_sources:
        raise RuntimeError(f"Source artifact manifest checks failed: {failed_sources}")

    PACKAGE_DIR.mkdir(parents=True)
    copied = [copy_item(item) for item in COPY_ITEMS]
    (PACKAGE_DIR / "README_PACKAGE.md").write_text(
        package_readme(), encoding="utf-8"
    )

    excluded = [
        "archive/ and all superseded/interrupted/rerun model results",
        "all .venv, __pycache__, .pytest_cache, .DS_Store, and temporary files",
        "historical multi-format figures and pre-cleanup delivery checkpoints",
        "local reference PDFs that are not active model evidence",
    ]
    scope = {
        "package_name": PACKAGE_NAME,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_root": str(ROOT),
        "copy_items": copied,
        "source_artifact_verification": source_verification,
        "excluded": excluded,
        "analysis_role": {
            "active_analysis": "PRESTO_policy_v2_complete",
            "probability_layer": "presto_high_gate_plus_direct_gower_conditional",
            "policy_layer": "posthoc_high_slope_policy_v2",
            "policy_metrics_conditional_on_selected_rule": True,
            "independent_confirmation": False,
            "scientifically_releasable_under_frozen_contract": False,
        },
    }
    (PACKAGE_DIR / "PACKAGE_SCOPE.json").write_text(
        json.dumps(scope, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    manifest_path, manifest_rows = write_sha_manifest()
    manifest_failures = verify_sha_manifest(manifest_rows)

    canonical = PACKAGE_DIR / "Data/canonical_97_ir_compensation_corrected_v2_20260724"
    active_output = (
        PACKAGE_DIR
        / "Ink_Tafel_Study/outputs/current_97_ir_compensation_corrected_v2_20260724"
    )
    ppc_dir = PACKAGE_DIR / "RESULTS/01_PPC_REVIEW"
    formal_ppc = (
        PACKAGE_DIR
        / "Tafel_refitting/outputs/20260723_bayesian_local_line_formal_target_v2/ppc"
    )
    feature_qa = json.loads(
        (PACKAGE_DIR / "RESULTS/05_Feature_importance/qa.json").read_text(
            encoding="utf-8"
        )
    )
    ale_qa = json.loads(
        (PACKAGE_DIR / "RESULTS/05_Feature_importance/ale_qa.json").read_text(
            encoding="utf-8"
        )
    )
    non_png_image_suffixes = {".pdf", ".svg", ".jpg", ".jpeg", ".tif", ".tiff"}
    non_png_result_images = [
        path.relative_to(PACKAGE_DIR).as_posix()
        for path in iter_files(PACKAGE_DIR / "RESULTS")
        if path.suffix.lower() in non_png_image_suffixes
    ]
    checks = {
        "canonical_ml_ready_records": count_csv_rows(canonical / "ml_ready.csv"),
        "canonical_target_registry_records": count_csv_rows(
            canonical / "target_registry.csv"
        ),
        "canonical_posterior_draws": count_gzip_csv_rows(
            canonical / "posterior_slope_draws.csv.gz"
        ),
        "active_output_records": count_csv_rows(active_output / "data/records.csv"),
        "published_ppc_png_count": len(list(ppc_dir.glob("*ppc.png"))),
        "formal_target_ppc_png_count": len(list(formal_ppc.glob("*ppc.png"))),
        "individual_feature_importance_qa": feature_qa.get("status"),
        "cross_fitted_ale_qa": ale_qa.get("status"),
        "non_png_result_images": non_png_result_images,
        "source_artifact_manifests_pass": not failed_sources,
        "sha_manifest_failures": manifest_failures,
    }
    expected = {
        "canonical_ml_ready_records": 97,
        "canonical_target_registry_records": 97,
        "canonical_posterior_draws": 776000,
        "active_output_records": 97,
        "published_ppc_png_count": 97,
        "formal_target_ppc_png_count": 97,
        "individual_feature_importance_qa": "pass",
        "cross_fitted_ale_qa": "pass",
        "non_png_result_images": [],
        "source_artifact_manifests_pass": True,
        "sha_manifest_failures": [],
    }
    failures = [
        f"{key}: observed={checks[key]!r}, expected={value!r}"
        for key, value in expected.items()
        if checks[key] != value
    ]
    qa = {
        "status": "pass" if not failures else "fail",
        "package_name": PACKAGE_NAME,
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checks": checks,
        "expected": expected,
        "failures": failures,
        "payload_manifest": manifest_path.name,
        "payload_file_count_excluding_manifest_and_qa": len(manifest_rows),
        "payload_bytes_excluding_manifest_and_qa": sum(
            int(row["size_bytes"]) for row in manifest_rows
        ),
    }
    (PACKAGE_DIR / "PACKAGE_QA.json").write_text(
        json.dumps(qa, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if failures:
        raise RuntimeError(f"Package QA failed before compression: {failures}")

    archive_qa = build_zip()
    if archive_qa["status"] != "pass":
        raise RuntimeError(f"Zip verification failed: {archive_qa}")

    print(
        json.dumps(
            {
                "package_directory": str(PACKAGE_DIR),
                "archive": str(ARCHIVE_PATH),
                "archive_sha256_file": str(ARCHIVE_SHA_PATH),
                "package_qa": qa,
                "archive_qa": archive_qa,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
