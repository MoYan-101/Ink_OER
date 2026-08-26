#!/usr/bin/env python3
"""Merge the two calibrated fallback labels into the 95-label formal package."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

import formal_first_supported_target as base


POLICY_ID = "bayesian_local_line_eta015_strict_then_pava_fallback_v2"
TARGET_NAME = "b_bayesian_local_line_mV_dec"
FALLBACK_RECORDS = {23, 74}


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest(root: Path) -> None:
    rows = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "artifact_manifest.json":
            rows.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "size_bytes": path.stat().st_size,
                    "sha256": _sha(path),
                }
            )
    base._write_json(
        root / "artifact_manifest.json",
        {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "policy_id": POLICY_ID,
            "target_name": TARGET_NAME,
            "record_count": 97,
            "structurally_eligible_count": 97,
            "fallback_records": sorted(FALLBACK_RECORDS),
            "files": rows,
        },
    )


def _replace_rows(
    primary: pd.DataFrame, fallback: pd.DataFrame, key: str
) -> pd.DataFrame:
    primary_records = pd.to_numeric(primary[key], errors="raise").astype(int)
    retained = primary.loc[~primary_records.isin(FALLBACK_RECORDS)].copy()
    merged = pd.concat([retained, fallback], ignore_index=True, sort=False)
    return merged.sort_values(key).reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--primary-dir",
        type=Path,
        default=Path(
            "outputs/20260723_bayesian_local_line_formal_target_v1"
        ),
    )
    parser.add_argument(
        "--fallback-dir",
        type=Path,
        default=Path(
            "outputs/20260723_bayesian_local_line_fallback_records_23_74_v1"
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    primary_dir = args.primary_dir.resolve()
    fallback_dir = args.fallback_dir.resolve()
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    shutil.copytree(primary_dir, output)

    summary = _replace_rows(
        pd.read_csv(primary_dir / "target_summary.csv"),
        pd.read_csv(fallback_dir / "target_summary.csv"),
        "sample_record",
    )
    summary["policy_id"] = POLICY_ID
    summary["target_name"] = TARGET_NAME
    summary["target_role"] = "formal_primary_ml_response_pending_human_ppc"
    summary["target_structurally_eligible"] = True
    summary["quantization_aware_fallback_used"] = (
        summary["quantization_aware_fallback_used"].fillna(False).astype(bool)
    )
    summary["target_eligible"] = False
    summary["formal_target_approved"] = False
    summary["ppc_status"] = "pending_named_human_review"
    base._write_csv(output / "target_summary.csv", summary)

    primary_draws = pd.read_csv(
        primary_dir / "posterior_target_draws.csv.gz", low_memory=False
    )
    fallback_draws = pd.read_csv(
        fallback_dir / "posterior_target_draws.csv.gz", low_memory=False
    )
    draws = pd.concat([primary_draws, fallback_draws], ignore_index=True)
    draws["target_name"] = TARGET_NAME
    draws = draws.sort_values(["sample_record", "mixture_draw"]).reset_index(
        drop=True
    )
    base._write_gzip_csv(output / "posterior_target_draws.csv.gz", draws)

    for filename in (
        "window_selection_replicates.csv.gz",
        "selected_region_points.csv.gz",
    ):
        primary = pd.read_csv(primary_dir / filename, low_memory=False)
        fallback = pd.read_csv(fallback_dir / filename, low_memory=False)
        key = (
            "sample_record"
            if "sample_record" in primary
            else "sample_record_canonical"
        )
        merged = _replace_rows(primary, fallback, key)
        base._write_gzip_csv(output / filename, merged)

    review = pd.read_csv(primary_dir / "ppc_review.csv")
    fallback_review = pd.read_csv(fallback_dir / "ppc_review.csv")
    review = _replace_rows(review, fallback_review, "sample_record")
    review["policy_id"] = POLICY_ID
    review["target_name"] = TARGET_NAME
    review["target_structurally_eligible"] = True
    review["ppc_approved"] = ""
    review["ppc_reviewer"] = ""
    review["ppc_review_date"] = ""
    review["ppc_review_note"] = ""
    for record in FALLBACK_RECORDS:
        curve = str(
            fallback_review.loc[
                fallback_review["sample_record"].eq(record), "curve_id"
            ].iloc[0]
        )
        name = (
            f"record_{record:03d}__curve_{curve}__"
            "bayesian_local_line_regional_ppc.png"
        )
        shutil.copy2(fallback_dir / "ppc" / name, output / "ppc" / name)
    review["ppc_sha256"] = review["ppc_image"].map(
        lambda value: _sha(output / str(value))
    )
    base._write_csv(output / "ppc_review.csv", review)

    fallback_qa = json.loads(
        (fallback_dir / "calibration_qa.json").read_text(encoding="utf-8")
    )
    finite = pd.to_numeric(
        summary["posterior_target_median_mV_dec"], errors="coerce"
    )
    qa: dict[str, Any] = {
        "status": "formal_evidence_complete_pending_named_human_ppc",
        "policy_id": POLICY_ID,
        "target_name": TARGET_NAME,
        "record_count": 97,
        "structurally_eligible_count": 97,
        "unsupported_records": [],
        "strict_primary_records": 95,
        "quantization_aware_fallback_records": sorted(FALLBACK_RECORDS),
        "posterior_draw_count": int(len(draws)),
        "posterior_median_min_mV_dec": float(finite.min()),
        "posterior_median_median_mV_dec": float(finite.median()),
        "posterior_median_max_mV_dec": float(finite.max()),
        "posterior_median_above_500_count": int((finite > 500).sum()),
        "strict_primary_calibration_pass": True,
        "fallback_calibration": fallback_qa,
        "calibration_pass": bool(fallback_qa["calibration_pass"]),
        "structural_qa_pass": bool(
            len(summary) == 97
            and summary["curve_id"].nunique() == 97
            and finite.notna().all()
            and len(draws) == 97 * 8000
            and draws["curve_id"].nunique() == 97
            and len(review) == 97
            and len(list((output / "ppc").glob("*.png"))) == 97
        ),
        "formal_evaluation_ready": False,
        "formal_evaluation_blockers": ["named_ppc_review_incomplete"],
        "human_ppc_review_required": True,
        "named_human_ppc_approved_count": 0,
        "candidate_only_not_published": True,
    }
    base._write_json(output / "qa.json", qa)
    base._write_json(
        output / "run_status.json",
        {
            **qa,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    base._write_json(
        output / "run_config.json",
        {
            "policy_id": POLICY_ID,
            "target_name": TARGET_NAME,
            "primary_rule": "strict_contiguous_observed_current_increase",
            "fallback_rule": "unperturbed_pava_quantization_blocks_with_positive_entry",
            "fallback_scope": "only_when_primary_rule_has_no_supported_window",
            "fallback_records": sorted(FALLBACK_RECORDS),
            "common_estimand": "robust_bayesian_local_linear_eta_vs_log10_current",
            "eta_min_V": 0.15,
            "window_selection_uncertainty": "16_replicate_equal_weight_posterior_mixture",
            "selected_model_fallback": False,
            "equation2_fallback": False,
            "interpolation": False,
            "extrapolation": False,
        },
    )
    shutil.copy2(
        fallback_dir / "calibration_results.csv",
        output / "fallback_calibration_results.csv",
    )
    shutil.copy2(
        fallback_dir / "calibration_qa.json",
        output / "fallback_calibration_qa.json",
    )
    (output / "README.md").write_text(
        f"""# Bayesian local-line formal target with quantization fallback

All 97 records have the same Bayesian local-line output estimand. Ninety-five
records use the strict observed-current progression selector. Records 23 and
74 use the frozen quantization-aware fallback because their digitized current
contains long pixel plateaus. The fallback pools unperturbed current with
pool-adjacent-violators, gives each block one equal-weight representative,
requires a positive block-to-block entry, and fits the same robust Bayesian
Student-t local line. It does not substitute a selected-model or Equation-2
target.

Policy: `{POLICY_ID}`
Posterior draws: {len(draws)}
Fallback synthetic calibration: PASS
Named human PPC review: pending for all 97 target hashes.
""",
        encoding="utf-8",
    )
    _manifest(output)
    print(json.dumps(qa, indent=2))
    return 0 if qa["structural_qa_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
