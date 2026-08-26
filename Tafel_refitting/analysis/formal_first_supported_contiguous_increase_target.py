#!/usr/bin/env python3
"""Calibrate and dry-run the contiguous-increase Bayesian Tafel target.

This is a versioned policy amendment to the first-supported target.  A named
human PPC review found that interval jitter could let digitised current
plateaus enter selected windows.  The amended selector therefore requires
strictly increasing *unperturbed* current at every adjacent potential bin in
the selected contiguous slice.  Jitter remains part of posterior/window
uncertainty but cannot create eligibility.

The script writes a candidate package only.  It never updates RESULTS,
canonical data, ML exports, or human PPC decisions.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import formal_first_supported_target as base
from contiguous_increase_region import (
    PROGRESSION_RULE,
    select_contiguous_increase_region,
)


POLICY_ID = "bayesian_first_supported_linear_eta015_contiguous_increase_v3"
TARGET_NAME = "b_first_supported_apparent_tafel_mV_dec"
TARGET_ROLE = "candidate_primary_ml_response_pending_human_ppc"
CALIBRATION_VERSION = (
    "synthetic_recovery_contiguous_increase_v3_frozen_before_candidate_dry_run"
)


@dataclass(frozen=True)
class CalibrationConfig:
    replicates_per_scenario: int = 8
    minimum_supported_selection_rate: float = 0.90
    maximum_median_absolute_relative_error: float = 0.15
    minimum_interval_coverage: float = 0.80
    maximum_false_extreme_rate: float = 0.05
    maximum_unsupported_false_positive_rate: float = 0.10
    maximum_per_scenario_relative_error: float = 0.25
    minimum_recovery_start_pass_rate: float = 0.90
    maximum_progression_violation_rate: float = 0.0


def _curve_frame(
    *, eta: np.ndarray, log_current: np.ndarray, record: int
) -> pd.DataFrame:
    eta = np.asarray(eta, dtype=float)
    log_current = np.asarray(log_current, dtype=float)
    if len(eta) != len(log_current):
        raise ValueError("Synthetic eta/current lengths disagree")
    order = np.argsort(eta, kind="mergesort")
    eta = eta[order]
    log_current = log_current[order]
    return pd.DataFrame(
        {
            "curve_id": f"synthetic_contiguous_{record:04d}",
            "sample_record": record,
            "potential_bin_index": np.arange(len(eta), dtype=int),
            "potential_V": eta + base.OER_EQUILIBRIUM_POTENTIAL_V_RHE,
            "relative_potential_V": eta - eta.min(),
            "log10_current": log_current,
        }
    )


def make_synthetic(
    scenario: str,
    *,
    true_slope: float | None,
    seed: int,
    record: int,
) -> tuple[pd.DataFrame, float | None, float | None]:
    """Return points plus optional minimum-start/maximum-end expectations."""

    rng = np.random.default_rng(seed)

    def clean(slope: float, x: np.ndarray, eta0: float = 0.18) -> tuple[np.ndarray, np.ndarray]:
        # Bounded noise stays below half the smallest clean potential step, so
        # the scenario contains genuine increasing information rather than an
        # accidental reversal created by the generator.
        eta = eta0 + slope / 1000.0 * (x - x.min())
        eta += rng.uniform(-0.00035, 0.00035, len(x))
        return eta, x

    minimum_start: float | None = None
    maximum_end: float | None = None
    if scenario.startswith("clean_"):
        slope = float(true_slope)
        width = 2.2 if slope <= 150 else 0.95 if slope <= 300 else 0.80
        eta, logj = clean(slope, np.linspace(-1.1, -1.1 + width, 44))
    elif scenario == "early_floor_90":
        prefix_eta = np.linspace(0.15, 0.195, 10)
        prefix_logj = np.repeat(-1.30, len(prefix_eta))
        signal_x = np.linspace(-1.10, 1.00, 38)
        signal_eta, signal_logj = clean(90.0, signal_x, eta0=0.205)
        eta = np.concatenate([prefix_eta, signal_eta])
        logj = np.concatenate([prefix_logj, signal_logj])
        minimum_start = 0.190
    elif scenario == "tie_then_recovery_120":
        prefix_eta = np.linspace(0.15, 0.205, 7)
        prefix_logj = np.array([-1.30, -1.15, -1.00, -0.86, -0.86, -0.80, -0.80])
        signal_x = np.linspace(-0.70, 1.05, 34)
        signal_eta, signal_logj = clean(120.0, signal_x, eta0=0.215)
        eta = np.concatenate([prefix_eta, signal_eta])
        logj = np.concatenate([prefix_logj, signal_logj])
        minimum_start = 0.185
    elif scenario == "reversal_then_recovery_120":
        prefix_eta = np.linspace(0.15, 0.205, 7)
        prefix_logj = np.array([-1.30, -1.15, -1.00, -0.76, -0.98, -0.90, -0.90])
        signal_x = np.linspace(-0.80, 1.00, 35)
        signal_eta, signal_logj = clean(120.0, signal_x, eta0=0.215)
        eta = np.concatenate([prefix_eta, signal_eta])
        logj = np.concatenate([prefix_logj, signal_logj])
        minimum_start = 0.185
    elif scenario == "late_plateau_120":
        signal_x = np.linspace(-1.10, 0.70, 38)
        signal_eta, signal_logj = clean(120.0, signal_x, eta0=0.18)
        plateau_eta = np.linspace(float(signal_eta.max()) + 0.006, 0.47, 10)
        eta = np.concatenate([signal_eta, plateau_eta])
        logj = np.concatenate(
            [signal_logj, np.repeat(signal_logj[-1], len(plateau_eta))]
        )
        maximum_end = float(signal_eta.max()) + 0.002
    elif scenario == "unsupported_platform":
        eta = np.linspace(0.15, 0.46, 48)
        logj = np.repeat(-0.8, len(eta))
    elif scenario == "unsupported_staircase":
        eta = np.linspace(0.15, 0.46, 48)
        logj = np.repeat(np.linspace(-1.1, 0.5, 12), 4)
    else:
        raise ValueError(f"Unknown synthetic scenario: {scenario}")
    return _curve_frame(eta=eta, log_current=logj, record=record), minimum_start, maximum_end


def run_calibration(
    *,
    region_config: base.RegionConfig,
    formal_config: base.FormalConfig,
    sampler_config: base.SamplerConfig,
    calibration_config: CalibrationConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    scenarios: list[tuple[str, float | None]] = [
        ("clean_60", 60.0),
        ("clean_150", 150.0),
        ("clean_300", 300.0),
        ("clean_400", 400.0),
        ("early_floor_90", 90.0),
        ("tie_then_recovery_120", 120.0),
        ("reversal_then_recovery_120", 120.0),
        ("late_plateau_120", 120.0),
        ("unsupported_platform", None),
        ("unsupported_staircase", None),
    ]
    rows: list[dict[str, Any]] = []
    record = 0
    for scenario, truth in scenarios:
        for replicate in range(calibration_config.replicates_per_scenario):
            record += 1
            points, minimum_start, maximum_end = make_synthetic(
                scenario,
                true_slope=truth,
                seed=formal_config.seed + record * 17,
                record=record,
            )
            summary, windows, _, _ = base.fit_curve_window_mixture(
                points,
                region_config=region_config,
                formal_config=formal_config,
                sampler_config=sampler_config,
                curve_seed_offset=5000 + record,
                region_selector=select_contiguous_increase_region,
                policy_id=POLICY_ID,
                target_name=TARGET_NAME,
                target_role=TARGET_ROLE,
            )
            estimate = summary["posterior_target_median_mV_dec"]
            supported = bool(summary["target_structurally_eligible"])
            start_pass = bool(
                minimum_start is None
                or (
                    supported
                    and summary["window_start_eta_median_V"]
                    >= minimum_start - 1e-12
                )
            )
            end_pass = bool(
                maximum_end is None
                or (
                    supported
                    and summary["window_end_eta_median_V"]
                    <= maximum_end + 1e-12
                )
            )
            progression_pass = bool(
                summary.get("all_selected_windows_strictly_increasing", True)
                and summary.get("selected_window_max_observed_tie_steps", 0) == 0
                and summary.get("selected_window_max_observed_decrease_steps", 0) == 0
            )
            row: dict[str, Any] = {
                "scenario": scenario,
                "simulation_replicate": replicate,
                "true_slope_mV_dec": truth,
                "expected_supported": truth is not None,
                "minimum_expected_window_start_eta_V": minimum_start,
                "maximum_expected_window_end_eta_V": maximum_end,
                "recovery_start_pass": start_pass,
                "recovery_end_pass": end_pass,
                "strict_progression_pass": progression_pass,
                **summary,
            }
            if truth is not None and supported and np.isfinite(estimate):
                row["absolute_relative_error"] = abs(estimate - truth) / truth
                row["interval_contains_truth"] = bool(
                    summary["posterior_target_hdi_low_mV_dec"]
                    <= truth
                    <= summary["posterior_target_hdi_high_mV_dec"]
                )
                row["false_extreme_above_500"] = bool(estimate > 500)
            else:
                row["absolute_relative_error"] = np.nan
                row["interval_contains_truth"] = False
                row["false_extreme_above_500"] = False
            row["successful_window_replicates"] = int(
                windows["region_supported"].sum()
            )
            rows.append(row)

    frame = pd.DataFrame(rows)
    supported_truth = frame.loc[frame["expected_supported"]].copy()
    unsupported_truth = frame.loc[~frame["expected_supported"]].copy()
    eligible_supported = supported_truth.loc[
        supported_truth["target_structurally_eligible"]
    ].copy()
    scenario_errors = (
        eligible_supported.groupby("scenario")["absolute_relative_error"].median()
        if len(eligible_supported)
        else pd.Series(dtype=float)
    )
    recovery_rows = supported_truth.loc[
        supported_truth["minimum_expected_window_start_eta_V"].notna()
        | supported_truth["maximum_expected_window_end_eta_V"].notna()
    ]
    metrics: dict[str, Any] = {
        "calibration_version": CALIBRATION_VERSION,
        "supported_selection_rate": float(
            supported_truth["target_structurally_eligible"].mean()
        ),
        "median_absolute_relative_error": float(
            eligible_supported["absolute_relative_error"].median()
        ),
        "interval_coverage": float(
            eligible_supported["interval_contains_truth"].mean()
        ),
        "false_extreme_rate": float(
            eligible_supported["false_extreme_above_500"].mean()
        ),
        "unsupported_false_positive_rate": float(
            unsupported_truth["target_structurally_eligible"].mean()
        ),
        "maximum_scenario_median_relative_error": float(scenario_errors.max()),
        "scenario_median_relative_errors": scenario_errors.to_dict(),
        "recovery_start_and_end_pass_rate": float(
            (recovery_rows["recovery_start_pass"] & recovery_rows["recovery_end_pass"]).mean()
        ),
        "progression_violation_rate": float(
            1.0 - frame["strict_progression_pass"].mean()
        ),
        "thresholds": asdict(calibration_config),
    }
    metrics["calibration_pass"] = bool(
        metrics["supported_selection_rate"]
        >= calibration_config.minimum_supported_selection_rate
        and metrics["median_absolute_relative_error"]
        <= calibration_config.maximum_median_absolute_relative_error
        and metrics["interval_coverage"]
        >= calibration_config.minimum_interval_coverage
        and metrics["false_extreme_rate"]
        <= calibration_config.maximum_false_extreme_rate
        and metrics["unsupported_false_positive_rate"]
        <= calibration_config.maximum_unsupported_false_positive_rate
        and metrics["maximum_scenario_median_relative_error"]
        <= calibration_config.maximum_per_scenario_relative_error
        and metrics["recovery_start_and_end_pass_rate"]
        >= calibration_config.minimum_recovery_start_pass_rate
        and metrics["progression_violation_rate"]
        <= calibration_config.maximum_progression_violation_rate
    )
    return frame, metrics


def write_readme(output: Path, qa: dict[str, Any]) -> None:
    output.joinpath("README.md").write_text(
        f"""# Candidate contiguous-increase Bayesian apparent Tafel target

- Policy: `{POLICY_ID}`
- Target: `{TARGET_NAME}`
- Progression rule: `{PROGRESSION_RULE}`
- Synthetic calibration: {'PASS' if qa['calibration_pass'] else 'FAIL'}
- Source records: {qa.get('record_count', 0)}
- Structurally eligible before human PPC: {qa.get('structurally_eligible_count', 0)}
- Named human PPC approvals: 0 (pending)

Every accepted window is a contiguous slice in unperturbed increasing-potential
order. It cannot start on the endpoint of a tie/decrease, and every adjacent
unperturbed log-current step inside that slice is strictly positive. Coordinate perturbations affect fitting and window
uncertainty but cannot make a tie or decrease eligible. All records use the
same Bayesian Student-t local line; there is no collapse, fallback, slope cap,
interpolation, or extrapolation.

This directory is a candidate dry run. It does not update `RESULTS/`, the
canonical snapshot, ML datasets, or any human PPC decision.
""",
        encoding="utf-8",
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir", type=Path, default=Path("outputs/20260721_112453")
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--calibration-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--records", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.mkdir(parents=True)
    region = base.RegionConfig()
    formal = base.FormalConfig(
        selection_replicates=6 if args.smoke else 16,
        pooled_draws_per_curve=1200 if args.smoke else 8000,
        seed=args.seed,
    )
    sampler = base.SamplerConfig(
        draws_per_chain=140 if args.smoke else 300,
        tune_per_chain=100 if args.smoke else 220,
        chains=2 if args.smoke else 4,
        seed=args.seed + 20000,
    )
    calibration = CalibrationConfig(
        replicates_per_scenario=2 if args.smoke else 8
    )
    base._write_json(
        output / "run_status.json",
        {"status": "running", "created_at_utc": base.utc_now(), "policy_id": POLICY_ID},
    )
    base._write_json(
        output / "run_config.json",
        {
            "policy_id": POLICY_ID,
            "target_name": TARGET_NAME,
            "target_role": TARGET_ROLE,
            "region_config": asdict(region),
            "formal_config": asdict(formal),
            "sampler_config": asdict(sampler),
            "calibration_config": asdict(calibration),
            "current_progression_rule": PROGRESSION_RULE,
            "progression_gate_coordinate": "unperturbed_source_bins",
            "fallback_policy": "none; unsupported remains NA",
            "common_estimand": "robust_bayesian_local_linear_eta_vs_log10_current",
            "window_uncertainty": "equal_weight_mixture_across_interval_perturbed_selections",
            "hard_slope_upper_bound": None,
            "publication_boundary": "candidate_dry_run_only",
        },
    )
    calibration_rows, calibration_qa = run_calibration(
        region_config=region,
        formal_config=formal,
        sampler_config=sampler,
        calibration_config=calibration,
    )
    base._write_csv(output / "calibration_results.csv", calibration_rows)
    base._write_json(output / "calibration_qa.json", calibration_qa)
    if not calibration_qa["calibration_pass"]:
        qa = {**calibration_qa, "record_count": 0, "structurally_eligible_count": 0}
        base._write_json(output / "qa.json", qa)
        write_readme(output, qa)
        base._write_json(
            output / "run_status.json",
            {"status": "blocked_by_calibration", "completed_at_utc": base.utc_now(), **qa},
        )
        return 1
    if args.calibration_only:
        qa = {**calibration_qa, "record_count": 0, "structurally_eligible_count": 0}
        base._write_json(output / "qa.json", qa)
        write_readme(output, qa)
        base._write_json(
            output / "run_status.json",
            {"status": "calibration_complete", "completed_at_utc": base.utc_now(), **qa},
        )
        return 0

    points, _, source_hashes = base.load_source_points(args.run_dir)
    base._write_json(output / "source_hashes.json", source_hashes)
    if args.records:
        requested = {
            int(value.strip()) for value in args.records.split(",") if value.strip()
        }
        points = points.loc[points["sample_record"].isin(requested)].copy()
    summaries: list[dict[str, Any]] = []
    windows_all: list[pd.DataFrame] = []
    draws_all: list[pd.DataFrame] = []
    points_all: list[pd.DataFrame] = []
    review_rows: list[dict[str, Any]] = []
    grouped = list(points.groupby("curve_id", sort=False))
    grouped.sort(key=lambda item: int(item[1]["sample_record"].iloc[0]))
    for index, (curve, curve_points) in enumerate(grouped, start=1):
        record = int(curve_points["sample_record"].iloc[0])
        summary, windows, pooled, selected_points = base.fit_curve_window_mixture(
            curve_points,
            region_config=region,
            formal_config=formal,
            sampler_config=sampler,
            curve_seed_offset=record,
            region_selector=select_contiguous_increase_region,
            policy_id=POLICY_ID,
            target_name=TARGET_NAME,
            target_role=TARGET_ROLE,
        )
        summary.update({"curve_id": str(curve), "sample_record": record})
        summaries.append(summary)
        windows.insert(0, "curve_id", str(curve))
        windows.insert(1, "sample_record", record)
        windows_all.append(windows)
        if len(pooled):
            pooled.insert(0, "curve_id", str(curve))
            pooled.insert(1, "sample_record", record)
            pooled.insert(2, "target_name", TARGET_NAME)
            draws_all.append(pooled)
        if len(selected_points):
            selected_points.insert(0, "curve_id_canonical", str(curve))
            selected_points.insert(1, "sample_record_canonical", record)
            points_all.append(selected_points)
        image_name = (
            f"record_{record:03d}__curve_{curve}__"
            "contiguous_increase_regional_ppc.png"
        )
        image_path = output / "ppc" / image_name
        base.plot_regional_ppc(
            curve_points,
            summary,
            pooled,
            image_path,
            selected_points=selected_points,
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
        print(
            f"[{index:03d}/{len(grouped):03d}] Record {record:03d} {curve}: "
            f"support={summary['selection_success_fraction']:.2f} "
            f"structural={summary['target_structurally_eligible']}",
            flush=True,
        )

    summary_frame = pd.DataFrame(summaries).sort_values("sample_record")
    windows_frame = pd.concat(windows_all, ignore_index=True)
    draws_frame = (
        pd.concat(draws_all, ignore_index=True) if draws_all else pd.DataFrame()
    )
    points_frame = (
        pd.concat(points_all, ignore_index=True) if points_all else pd.DataFrame()
    )
    review_frame = pd.DataFrame(review_rows).sort_values("sample_record")
    base._write_csv(output / "target_summary.csv", summary_frame)
    base._write_gzip_csv(output / "window_selection_replicates.csv.gz", windows_frame)
    base._write_gzip_csv(output / "posterior_target_draws.csv.gz", draws_frame)
    base._write_gzip_csv(output / "selected_region_points.csv.gz", points_frame)
    base._write_csv(output / "ppc_review.csv", review_frame)

    eligible = int(summary_frame["target_structurally_eligible"].sum())
    finite = pd.to_numeric(
        summary_frame["posterior_target_median_mV_dec"], errors="coerce"
    )
    qa = {
        **calibration_qa,
        "policy_id": POLICY_ID,
        "target_name": TARGET_NAME,
        "record_count": int(len(summary_frame)),
        "structurally_eligible_count": eligible,
        "unsupported_records": summary_frame.loc[
            ~summary_frame["target_structurally_eligible"], "sample_record"
        ].astype(int).tolist(),
        "named_human_ppc_approved_count": 0,
        "formal_ml_eligible_count": 0,
        "posterior_median_min_mV_dec": float(finite.min()),
        "posterior_median_median_mV_dec": float(finite.median()),
        "posterior_median_max_mV_dec": float(finite.max()),
        "posterior_median_above_500_count": int((finite > 500).sum()),
        "all_supported_windows_strictly_increasing": bool(
            summary_frame.loc[
                summary_frame["target_structurally_eligible"],
                "all_selected_windows_strictly_increasing",
            ].all()
        ),
        "maximum_selected_window_tie_steps": int(
            summary_frame["selected_window_max_observed_tie_steps"].max()
        ),
        "maximum_selected_window_decrease_steps": int(
            summary_frame["selected_window_max_observed_decrease_steps"].max()
        ),
        "all_records_use_common_estimand": True,
        "all_fallbacks_forbidden": True,
        "window_selection_uncertainty_propagated": True,
        "human_ppc_review_required": True,
        "candidate_only_not_published": True,
        "formal_evaluation_ready": False,
        "structural_qa_pass": bool(
            len(summary_frame) == len(grouped)
            and summary_frame["curve_id"].nunique() == len(grouped)
            and len(review_frame) == len(grouped)
            and len(list((output / "ppc").glob("*.png"))) == len(grouped)
            and summary_frame.loc[
                summary_frame["target_structurally_eligible"],
                "all_selected_windows_strictly_increasing",
            ].all()
        ),
    }
    base._write_json(output / "qa.json", qa)
    write_readme(output, qa)
    base._write_json(
        output / "run_status.json",
        {
            "status": "candidate_complete_pending_human_ppc",
            "completed_at_utc": base.utc_now(),
            **qa,
        },
    )
    return 0 if qa["structural_qa_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
