#!/usr/bin/env python3
"""Calibrate and fit the quantization-aware Bayesian local-line fallback.

The strict observed-progression selector remains the primary rule. Only a
curve that has no strict supported window may use the fallback. The fallback
forms deterministic pool-adjacent-violators blocks from unperturbed
log-current values, assigns one equal-weight representative to each block,
requires a verified positive entry between blocks, and fits the same robust
Bayesian Student-t local line. Coordinate perturbations affect regression and
window uncertainty but never the frozen block topology.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import formal_first_supported_target as base
from contiguous_increase_region import (
    FALLBACK_PROGRESSION_RULE,
    select_bayesian_local_line_with_fallback,
)


POLICY_ID = "bayesian_local_line_eta015_contiguous_increase_pava_fallback_v2"
TARGET_NAME = "b_bayesian_local_line_mV_dec"
TARGET_ROLE = "formal_primary_ml_response_pending_human_ppc"
CALIBRATION_VERSION = "quantization_aware_fallback_recovery_smoke_v1"


def _synthetic_curve(
    scenario: str, slope_mV_dec: float | None, seed: int, record: int
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    if slope_mV_dec is None:
        eta = np.linspace(0.15, 0.40, 52)
        logj = np.repeat(-0.7, len(eta))
    else:
        x = np.linspace(-1.2, 0.9, 56)
        eta = 0.18 + slope_mV_dec / 1000.0 * (x - x.min())
        eta += rng.uniform(-0.0003, 0.0003, len(x))
        # Quantization produces repeated pixel levels that the strict selector
        # cannot treat as independent positive-current steps.
        logj = np.round(x / 0.12) * 0.12
        if scenario == "quantized_with_reversal":
            middle = len(logj) // 2
            logj[middle] = logj[middle - 1] - 0.12
        elif scenario == "early_floor_quantized":
            floor_eta = np.linspace(0.15, 0.205, 12)
            floor_logj = np.repeat(logj.min(), len(floor_eta))
            eta = np.r_[floor_eta, eta + 0.035]
            logj = np.r_[floor_logj, logj]
    order = np.argsort(eta, kind="mergesort")
    eta = np.asarray(eta)[order]
    logj = np.asarray(logj)[order]
    return pd.DataFrame(
        {
            "curve_id": f"synthetic_fallback_{record:04d}",
            "sample_record": record,
            "potential_bin_index": np.arange(len(eta), dtype=int),
            "potential_V": eta + base.OER_EQUILIBRIUM_POTENTIAL_V_RHE,
            "relative_potential_V": eta - eta.min(),
            "log10_current": logj,
        }
    )


def run_calibration(seed: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    scenarios: list[tuple[str, float | None]] = [
        ("quantized_60", 60.0),
        ("quantized_150", 150.0),
        ("quantized_300", 300.0),
        ("quantized_with_reversal", 150.0),
        ("early_floor_quantized", 90.0),
        ("unsupported_platform", None),
    ]
    region = base.RegionConfig()
    formal = base.FormalConfig(
        selection_replicates=6,
        pooled_draws_per_curve=1200,
        seed=seed,
    )
    sampler = base.SamplerConfig(
        draws_per_chain=140,
        tune_per_chain=100,
        chains=2,
        seed=seed + 20000,
    )
    rows: list[dict[str, Any]] = []
    record = 0
    for scenario, truth in scenarios:
        for replicate in range(3):
            record += 1
            points = _synthetic_curve(
                scenario, truth, seed + record * 37, record
            )
            summary, windows, _, _ = base.fit_curve_window_mixture(
                points,
                region_config=region,
                formal_config=formal,
                sampler_config=sampler,
                curve_seed_offset=9000 + record,
                region_selector=select_bayesian_local_line_with_fallback,
                policy_id=POLICY_ID,
                target_name=TARGET_NAME,
                target_role=TARGET_ROLE,
            )
            estimate = summary["posterior_target_median_mV_dec"]
            supported = bool(summary["target_structurally_eligible"])
            rows.append(
                {
                    "scenario": scenario,
                    "replicate": replicate,
                    "truth_mV_dec": truth,
                    "expected_supported": truth is not None,
                    "supported": supported,
                    "estimate_mV_dec": estimate,
                    "absolute_relative_error": (
                        abs(float(estimate) - float(truth)) / float(truth)
                        if truth is not None and supported
                        else np.nan
                    ),
                    "interval_contains_truth": (
                        bool(
                            summary["posterior_target_hdi_low_mV_dec"]
                            <= truth
                            <= summary["posterior_target_hdi_high_mV_dec"]
                        )
                        if truth is not None and supported
                        else False
                    ),
                    "fallback_used": bool(
                        summary.get("quantization_aware_fallback_used", False)
                    ),
                    "successful_window_replicates": int(
                        windows["region_supported"].sum()
                    ),
                }
            )
    frame = pd.DataFrame(rows)
    supported_truth = frame.loc[frame["expected_supported"]]
    unsupported_truth = frame.loc[~frame["expected_supported"]]
    eligible = supported_truth.loc[supported_truth["supported"]]
    qa = {
        "calibration_version": CALIBRATION_VERSION,
        "supported_selection_rate": float(supported_truth["supported"].mean()),
        "median_absolute_relative_error": float(
            eligible["absolute_relative_error"].median()
        ),
        "maximum_absolute_relative_error": float(
            eligible["absolute_relative_error"].max()
        ),
        "interval_coverage": float(eligible["interval_contains_truth"].mean()),
        "fallback_activation_rate_for_quantized_truth": float(
            supported_truth["fallback_used"].mean()
        ),
        "unsupported_false_positive_rate": float(
            unsupported_truth["supported"].mean()
        ),
    }
    qa["calibration_pass"] = bool(
        qa["supported_selection_rate"] >= 0.90
        and qa["median_absolute_relative_error"] <= 0.15
        and qa["maximum_absolute_relative_error"] <= 0.25
        and qa["interval_coverage"] >= 0.75
        and qa["fallback_activation_rate_for_quantized_truth"] >= 0.90
        and qa["unsupported_false_positive_rate"] == 0.0
    )
    return frame, qa


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir", type=Path, default=Path("outputs/20260721_112453")
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--records", default="23,74")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.mkdir(parents=True)
    (output / "ppc").mkdir()

    calibration_rows, calibration_qa = run_calibration(args.seed)
    base._write_csv(output / "calibration_results.csv", calibration_rows)
    base._write_json(output / "calibration_qa.json", calibration_qa)
    if not calibration_qa["calibration_pass"]:
        base._write_json(
            output / "run_status.json",
            {"status": "blocked_by_calibration", **calibration_qa},
        )
        return 1

    region = base.RegionConfig()
    formal = base.FormalConfig(
        selection_replicates=16,
        pooled_draws_per_curve=8000,
        seed=args.seed,
    )
    sampler = base.SamplerConfig(
        draws_per_chain=300,
        tune_per_chain=220,
        chains=4,
        seed=args.seed + 20000,
    )
    requested = {
        int(value.strip()) for value in args.records.split(",") if value.strip()
    }
    if requested != {23, 74}:
        raise ValueError("This registered fallback run is restricted to Records 23 and 74")
    points, _, source_hashes = base.load_source_points(args.run_dir)
    points = points.loc[points["sample_record"].isin(requested)].copy()
    if set(points["sample_record"].astype(int)) != requested:
        raise ValueError("Fallback source does not contain both registered records")

    summaries: list[dict[str, Any]] = []
    windows_all: list[pd.DataFrame] = []
    draws_all: list[pd.DataFrame] = []
    points_all: list[pd.DataFrame] = []
    review_rows: list[dict[str, Any]] = []
    for curve, curve_points in points.groupby("curve_id", sort=False):
        record = int(curve_points["sample_record"].iloc[0])
        summary, windows, pooled, selected = base.fit_curve_window_mixture(
            curve_points,
            region_config=region,
            formal_config=formal,
            sampler_config=sampler,
            curve_seed_offset=record,
            region_selector=select_bayesian_local_line_with_fallback,
            policy_id=POLICY_ID,
            target_name=TARGET_NAME,
            target_role=TARGET_ROLE,
        )
        summary.update({"curve_id": str(curve), "sample_record": record})
        summaries.append(summary)
        windows.insert(0, "curve_id", str(curve))
        windows.insert(1, "sample_record", record)
        windows_all.append(windows)
        pooled.insert(0, "curve_id", str(curve))
        pooled.insert(1, "sample_record", record)
        pooled.insert(2, "target_name", TARGET_NAME)
        draws_all.append(pooled)
        selected.insert(0, "curve_id_canonical", str(curve))
        selected.insert(1, "sample_record_canonical", record)
        points_all.append(selected)
        image_name = (
            f"record_{record:03d}__curve_{curve}__"
            "bayesian_local_line_regional_ppc.png"
        )
        image_path = output / "ppc" / image_name
        base.plot_regional_ppc(
            curve_points,
            summary,
            pooled,
            image_path,
            selected_points=selected,
        )
        review_rows.append(
            {
                "sample_record": record,
                "curve_id": str(curve),
                "policy_id": POLICY_ID,
                "target_name": TARGET_NAME,
                "target_structurally_eligible": summary[
                    "target_structurally_eligible"
                ],
                "ppc_image": f"ppc/{image_name}",
                "ppc_sha256": base.sha256_file(image_path),
                "ppc_approved": "",
                "ppc_reviewer": "",
                "ppc_review_date": "",
                "ppc_review_note": "",
            }
        )

    summary_frame = pd.DataFrame(summaries).sort_values("sample_record")
    draws_frame = pd.concat(draws_all, ignore_index=True)
    windows_frame = pd.concat(windows_all, ignore_index=True)
    selected_frame = pd.concat(points_all, ignore_index=True)
    review_frame = pd.DataFrame(review_rows).sort_values("sample_record")
    base._write_csv(output / "target_summary.csv", summary_frame)
    base._write_gzip_csv(
        output / "posterior_target_draws.csv.gz", draws_frame
    )
    base._write_gzip_csv(
        output / "window_selection_replicates.csv.gz", windows_frame
    )
    base._write_gzip_csv(
        output / "selected_region_points.csv.gz", selected_frame
    )
    base._write_csv(output / "ppc_review.csv", review_frame)
    base._write_json(output / "source_hashes.json", source_hashes)
    qa = {
        **calibration_qa,
        "policy_id": POLICY_ID,
        "target_name": TARGET_NAME,
        "record_count": 2,
        "structurally_eligible_count": int(
            summary_frame["target_structurally_eligible"].sum()
        ),
        "fallback_records": [23, 74],
        "posterior_draw_count": int(len(draws_frame)),
        "all_use_quantization_aware_fallback": bool(
            summary_frame["quantization_aware_fallback_used"].all()
        ),
        "formal_evaluation_ready": False,
        "human_ppc_review_required": True,
    }
    base._write_json(output / "qa.json", qa)
    base._write_json(
        output / "run_config.json",
        {
            "policy_id": POLICY_ID,
            "target_name": TARGET_NAME,
            "region_config": asdict(region),
            "formal_config": asdict(formal),
            "sampler_config": asdict(sampler),
            "fallback_progression_rule": FALLBACK_PROGRESSION_RULE,
            "fallback_scope": "only_after_strict_selector_has_no_supported_window",
            "fallback_records": [23, 74],
        },
    )
    base._write_json(
        output / "run_status.json",
        {"status": "complete_pending_named_human_ppc", **qa},
    )
    (output / "README.md").write_text(
        f"""# Quantization-aware Bayesian local-line fallback

This registered fallback applies only after the strict observed-progression
selector has no supported window. It was used for Records 23 and 74. Frozen
unperturbed log-current values define pool-adjacent-violators quantization
blocks; each block contributes one equal-weight representative, and the
selected interval must enter on a positive block-to-block current increase.
The fitted model remains the same robust Bayesian local line. No selected-model
or Equation-2 value is substituted.

Policy: `{POLICY_ID}`
Synthetic fallback calibration: {'PASS' if qa['calibration_pass'] else 'FAIL'}
Posterior draws: {len(draws_frame)}
Named human PPC review: pending
""",
        encoding="utf-8",
    )
    print(json.dumps(qa, indent=2))
    return 0 if qa["structurally_eligible_count"] == 2 else 1


if __name__ == "__main__":
    sys.exit(main())
