#!/usr/bin/env python3
"""Read-only validation for the active Ink formulation–Tafel paper chain."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import yaml


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "Ink_Tafel_Study" / "src"))

from ink_tafel_study.provenance import verify_artifact_manifest  # noqa: E402


EXPECTED_TREES = {
    "RESULTS/04_MODEL/PRESTO_policy_v2_complete/probability_engine": (
        "257c7438545007a3eada169a8d2cdbcccb59a30c3b2f89803128001cf422c0db"
    ),
    "RESULTS/04_MODEL/PRESTO_policy_v2_complete/policy_v2": (
        "67005476961140e6d6b8a610b700c55863465f35953c426d5b9d698d4bb04f13"
    ),
}

NON_PNG_IMAGE_SUFFIXES = {".pdf", ".svg", ".jpg", ".jpeg", ".tif", ".tiff"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> int:
    current = yaml.safe_load((ROOT / "CURRENT_MODEL.yaml").read_text())
    require(current["model_id"] == "PRESTO_policy_v2_complete", "wrong model id")
    require(current["navigation"]["workflow"] == "WORKFLOW.md", "wrong workflow")
    for navigation_key in ("workflow", "artifact_map", "report", "manuscript"):
        navigation_path = ROOT / current["navigation"][navigation_key]
        require(
            navigation_path.exists(),
            f"missing navigation path: {navigation_key}={navigation_path}",
        )
    require(
        current["limitations"]["independent_confirmation"] is False,
        "independent-confirmation boundary was lost",
    )

    for relative, expected_tree in EXPECTED_TREES.items():
        result = verify_artifact_manifest(ROOT / relative)
        require(result["status"] == "pass", f"artifact verification failed: {relative}")
        require(
            result["actual_tree_sha256"] == expected_tree,
            f"artifact tree mismatch: {relative}",
        )

    for relative in (
        "Data/Data_0718.xlsx",
        "Data/Data for refitting/Tafel_fitting_0703.xlsx",
        "Data/canonical_97_ir_compensation_corrected_v2_20260724",
        "Ink_Tafel_Study/outputs/current_97_ir_compensation_corrected_v2_20260724",
        "Tafel_refitting/outputs/20260723_bayesian_local_line_formal_target_v2",
        "RESULTS/06_REPORT/report.html",
        "archive/project_cleanup_pre_presto_policy_v2_complete_20260730/relocation_manifest.csv",
    ):
        require((ROOT / relative).exists(), f"missing active/recovery path: {relative}")

    pfi_qa = json.loads(
        (ROOT / "RESULTS/05_Feature_importance/qa.json").read_text()
    )
    ale_qa = json.loads(
        (ROOT / "RESULTS/05_Feature_importance/ale_qa.json").read_text()
    )
    report_qa = json.loads(
        (ROOT / "RESULTS/06_REPORT/report_delivery_receipt.json").read_text()
    )
    require(pfi_qa["status"] == "pass", "individual PFI QA failed")
    require(ale_qa["status"] == "pass", "ALE QA failed")
    require(report_qa["ok"] is True, "report delivery failed")

    with (ROOT / "RESULTS/05_Feature_importance/feature_importance_summary.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        rows = list(csv.DictReader(handle))
    require(len(rows) == 9, "feature summary must contain nine logical inputs")
    require(
        sorted(int(row["probability_rank"]) for row in rows) == list(range(1, 10)),
        "probability ranks are not exhaustive",
    )
    require(
        all(row["probability_interval_excludes_zero"] == "False" for row in rows),
        "full-probability reliance conclusion changed",
    )
    polarity = next(row for row in rows if row["feature"] == "solvent_polarity_coordinate")
    require(polarity["policy_rank"] == "1", "polarity is not policy-reliance rank 1")

    non_png = [
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "RESULTS").rglob("*")
        if path.is_file() and path.suffix.lower() in NON_PNG_IMAGE_SUFFIXES
    ]
    require(not non_png, f"non-PNG result images remain: {non_png}")
    require(
        not (ROOT / "RESULTS/04_WORKBOOKS").exists(),
        "superseded workbook root unexpectedly restored",
    )

    print(
        json.dumps(
            {
                "status": "pass",
                "model": current["model_id"],
                "workflow": current["navigation"]["workflow"],
                "manuscript": current["navigation"]["manuscript"],
                "records": 97,
                "features": len(rows),
                "results_non_png_images": len(non_png),
                "artifact_trees": EXPECTED_TREES,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
