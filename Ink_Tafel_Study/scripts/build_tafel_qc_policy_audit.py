#!/usr/bin/env python3
"""Compare two deterministic Tafel runs at curve and point-membership level."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _as_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _point_membership(frame: pd.DataFrame, column: str) -> dict[str, frozenset[int]]:
    selected = frame.loc[frame[column].map(_as_bool), ["curve_id", "excel_row"]]
    return {
        str(curve_id): frozenset(group["excel_row"].astype(int))
        for curve_id, group in selected.groupby("curve_id", sort=False)
    }


def _config_value(run: Path, key: str, default: str = "unknown") -> str:
    path = run / "model_config.json"
    if not path.is_file():
        return default
    payload = json.loads(path.read_text(encoding="utf-8"))
    value = payload.get(key, payload.get("effective_config", {}).get(key, default))
    return str(value)


def _value(row: pd.Series | None, column: str, default: Any = np.nan) -> Any:
    if row is None or column not in row.index:
        return default
    return row[column]


def build_audit(old_run: Path, new_run: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    old_run = old_run.resolve()
    new_run = new_run.resolve()
    old_summary = pd.read_csv(old_run / "csv" / "curve_fit_summary.csv")
    new_summary = pd.read_csv(new_run / "csv" / "curve_fit_summary.csv")
    old_points = pd.read_csv(old_run / "csv" / "curve_points_audited.csv")
    new_points = pd.read_csv(new_run / "csv" / "curve_points_audited.csv")

    for frame, name in ((old_summary, "old"), (new_summary, "new")):
        if frame["curve_id"].astype(str).duplicated().any():
            raise ValueError(f"{name} curve summary contains duplicated curve_id")

    old_by_id = old_summary.assign(curve_id=old_summary["curve_id"].astype(str)).set_index(
        "curve_id"
    )
    new_by_id = new_summary.assign(curve_id=new_summary["curve_id"].astype(str)).set_index(
        "curve_id"
    )
    old_branch = _point_membership(old_points, "branch_selected")
    new_branch = _point_membership(new_points, "branch_selected")
    old_fit = _point_membership(old_points, "used_for_log_fit")
    new_fit = _point_membership(new_points, "used_for_log_fit")

    old_rule = _config_value(old_run, "qc_rule_version", "legacy_qc_v1")
    new_rule = _config_value(new_run, "qc_rule_version")
    rows: list[dict[str, Any]] = []
    curve_ids = sorted(set(old_by_id.index) | set(new_by_id.index))
    for curve_id in curve_ids:
        old = old_by_id.loc[curve_id] if curve_id in old_by_id.index else None
        new = new_by_id.loc[curve_id] if curve_id in new_by_id.index else None
        old_eligible = _as_bool(_value(old, "fit_eligible", False))
        new_eligible = _as_bool(_value(new, "fit_eligible", False))
        old_model = str(_value(old, "selected_model", ""))
        new_model = str(_value(new, "selected_model", ""))
        branch_changed = old_branch.get(curve_id, frozenset()) != new_branch.get(
            curve_id, frozenset()
        )
        fit_changed = old_fit.get(curve_id, frozenset()) != new_fit.get(
            curve_id, frozenset()
        )
        rows.append(
            {
                "curve_id": curve_id,
                "sample_record": _value(new, "sample_record", _value(old, "sample_record")),
                "old_run": old_run.name,
                "new_run": new_run.name,
                "old_qc_rule_version": old_rule,
                "new_qc_rule_version": new_rule,
                "old_fit_eligible": old_eligible,
                "new_fit_eligible": new_eligible,
                "old_fit_exclusion_reason": _value(old, "fit_exclusion_reason", ""),
                "new_fit_exclusion_reason": _value(new, "fit_exclusion_reason", ""),
                "old_selected_model": old_model,
                "new_selected_model": new_model,
                "eligibility_changed": old_eligible != new_eligible,
                "selected_model_changed": old_model != new_model,
                "branch_membership_changed": branch_changed,
                "fit_region_membership_changed": fit_changed,
                "old_n_branch_points": _value(old, "n_branch_points"),
                "new_n_branch_points": _value(new, "n_branch_points"),
                "old_n_effective_bins": _value(old, "n_effective_bins"),
                "new_n_effective_bins": _value(new, "n_effective_bins"),
                "old_nonpositive_fraction_selected_branch": _value(
                    old, "nonpositive_fraction_selected_branch"
                ),
                "new_nonpositive_fraction_selected_branch": _value(
                    new, "nonpositive_fraction_selected_branch"
                ),
                "new_reliable_positive_run_ordinal": _value(
                    new, "reliable_positive_run_ordinal"
                ),
                "new_n_leading_left_censored": _value(new, "n_leading_left_censored", 0),
                "new_n_pre_reliable_positive_points": _value(
                    new, "n_pre_reliable_positive_points", 0
                ),
                "new_n_nonpositive_after_first_reliable_positive": _value(
                    new, "n_nonpositive_after_first_reliable_positive", 0
                ),
                "new_fit_potential_span_V": _value(new, "fit_potential_span_V"),
                "new_fit_log_current_span_dec": _value(new, "fit_log_current_span_dec"),
                "new_spearman_logj_vs_potential": _value(
                    new, "spearman_logj_vs_potential"
                ),
                "new_qc_flags": _value(new, "qc_flags", ""),
            }
        )

    audit = pd.DataFrame(rows)
    review_rows: list[dict[str, Any]] = []
    for row in audit.to_dict("records"):
        categories: list[str] = []
        if float(row["new_n_leading_left_censored"] or 0) > 0:
            categories.append("leading_left_censored")
        if float(row["new_n_pre_reliable_positive_points"] or 0) > 0:
            categories.append("pre_reliable_onset_positive")
        rho = pd.to_numeric(pd.Series([row["new_spearman_logj_vs_potential"]]), errors="coerce").iloc[0]
        if np.isfinite(rho) and 0 < float(rho) < 0.9:
            categories.append("positive_region_monotonicity_manual_review")
        if row["branch_membership_changed"]:
            categories.append("branch_membership_changed")
        if row["fit_region_membership_changed"]:
            categories.append("fit_region_membership_changed")
        if not categories:
            continue
        review_rows.append(
            {
                "curve_id": row["curve_id"],
                "sample_record": row["sample_record"],
                "review_category": ";".join(categories),
                "n_leading_left_censored": row["new_n_leading_left_censored"],
                "n_pre_reliable_positive_points": row[
                    "new_n_pre_reliable_positive_points"
                ],
                "n_nonpositive_after_first_reliable_positive": row[
                    "new_n_nonpositive_after_first_reliable_positive"
                ],
                "n_effective_bins": row["new_n_effective_bins"],
                "fit_potential_span_V": row["new_fit_potential_span_V"],
                "fit_log_current_span_dec": row["new_fit_log_current_span_dec"],
                "spearman_logj_vs_potential": row[
                    "new_spearman_logj_vs_potential"
                ],
                "qc_flags": row["new_qc_flags"],
                "image_path": f"RESULTS/02_TAFEL_CURVE_QC/images/{row['curve_id']}.png",
            }
        )
    return audit, pd.DataFrame(review_rows)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-run", type=Path, required=True)
    parser.add_argument("--new-run", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--review-output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    audit, review = build_audit(args.old_run, args.new_run)
    for frame, path in (
        (audit, args.audit_output.resolve()),
        (review, args.review_output.resolve()),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
        print(f"{path}: {len(frame)} rows")


if __name__ == "__main__":
    main()
