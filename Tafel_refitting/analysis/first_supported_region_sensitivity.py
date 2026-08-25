#!/usr/bin/env python3
"""Bayesian first-supported Tafel-region sensitivity analysis.

This workflow is deliberately separate from the canonical target package.  It
uses only observed equal-potential bins at eta >= 0.15 V, selects the earliest
window with prespecified information support without inspecting a fitted slope,
and estimates an apparent regional Tafel slope with a robust Bayesian
Student-t regression.  It has no hard upper bound on the slope.

The dry-run L1 fallback uses a quadratic regional response and reports its
endpoint secant slope.  It is a curvature-aware feasibility functional, not a
replacement for the project's complete-model formal target.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


OER_EQUILIBRIUM_POTENTIAL_V_RHE = 1.23
POLICY_ID = "bayesian_first_supported_region_eta015_v1_dry_run"
TARGET_NAME = "b_first_supported_apparent_tafel_mV_dec"
ANALYSIS_ROLE = "sensitivity_dry_run_not_canonical_target"


@dataclass(frozen=True)
class RegionConfig:
    eta_min_V: float = 0.15
    minimum_bins: int = 6
    minimum_unique_current_levels: int = 5
    minimum_log_current_span_dec: float = 0.50
    minimum_potential_span_V: float = 0.03
    minimum_spearman_rho: float = 0.80
    maximum_tie_fraction: float = 0.25
    cv_folds: int = 3

    def validate(self) -> None:
        if not np.isfinite(self.eta_min_V):
            raise ValueError("eta_min_V must be finite")
        if self.minimum_bins < 6:
            raise ValueError("minimum_bins must be at least 6")
        if self.minimum_unique_current_levels < 3:
            raise ValueError("minimum_unique_current_levels must be at least 3")
        if self.minimum_log_current_span_dec <= 0:
            raise ValueError("minimum_log_current_span_dec must be positive")
        if self.minimum_potential_span_V <= 0:
            raise ValueError("minimum_potential_span_V must be positive")
        if not -1 <= self.minimum_spearman_rho <= 1:
            raise ValueError("minimum_spearman_rho must be in [-1, 1]")
        if not 0 <= self.maximum_tie_fraction < 1:
            raise ValueError("maximum_tie_fraction must be in [0, 1)")
        if self.cv_folds < 2:
            raise ValueError("cv_folds must be at least 2")


@dataclass(frozen=True)
class SamplerConfig:
    draws_per_chain: int = 600
    tune_per_chain: int = 400
    chains: int = 4
    student_t_nu: float = 4.0
    seed: int = 42

    def validate(self) -> None:
        if self.draws_per_chain < 50:
            raise ValueError("draws_per_chain must be at least 50")
        if self.tune_per_chain < 50:
            raise ValueError("tune_per_chain must be at least 50")
        if self.chains < 2:
            raise ValueError("chains must be at least 2")
        if self.student_t_nu <= 2:
            raise ValueError("student_t_nu must exceed 2")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _atomic_csv(frame: pd.DataFrame, path: Path, *, compression: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, compression=compression)
    temporary.replace(path)


def isotonic_non_decreasing(values: Iterable[float]) -> np.ndarray:
    """Return the equal-weight PAVA projection onto non-decreasing values."""

    y = np.asarray(list(values), dtype=float)
    if y.ndim != 1 or not len(y):
        raise ValueError("values must be a non-empty one-dimensional sequence")
    if not np.isfinite(y).all():
        raise ValueError("values must be finite")

    levels: list[float] = []
    weights: list[int] = []
    for value in y:
        levels.append(float(value))
        weights.append(1)
        while len(levels) >= 2 and levels[-2] > levels[-1]:
            combined_weight = weights[-2] + weights[-1]
            combined_level = (
                levels[-2] * weights[-2] + levels[-1] * weights[-1]
            ) / combined_weight
            levels[-2:] = [combined_level]
            weights[-2:] = [combined_weight]
    return np.concatenate(
        [np.repeat(level, weight) for level, weight in zip(levels, weights, strict=True)]
    ).astype(float)


def longest_tie_run(values: Iterable[float]) -> int:
    array = np.asarray(list(values), dtype=float)
    if not len(array):
        return 0
    longest = 1
    current = 1
    for previous, value in zip(array[:-1], array[1:], strict=True):
        if value == previous:
            current += 1
            longest = max(longest, current)
        else:
            current = 1
    return int(longest)


def _design_matrix(log_current: np.ndarray, model_kind: str) -> tuple[np.ndarray, float]:
    x = np.asarray(log_current, dtype=float)
    center = float((np.min(x) + np.max(x)) / 2.0)
    centered = x - center
    if model_kind == "linear":
        design = np.column_stack([np.ones(len(x)), centered])
    elif model_kind == "quadratic_effective":
        design = np.column_stack([np.ones(len(x)), centered, centered**2])
    else:
        raise ValueError(f"Unsupported regional model: {model_kind}")
    return design, center


def _least_squares_prediction(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    *,
    degree: int,
) -> np.ndarray:
    center = float((np.min(train_x) + np.max(train_x)) / 2.0)
    train_centered = train_x - center
    test_centered = test_x - center
    train_columns = [np.ones(len(train_x)), train_centered]
    test_columns = [np.ones(len(test_x)), test_centered]
    if degree == 2:
        train_columns.append(train_centered**2)
        test_columns.append(test_centered**2)
    train_design = np.column_stack(train_columns)
    test_design = np.column_stack(test_columns)
    coefficients = np.linalg.lstsq(train_design, train_y, rcond=None)[0]
    return test_design @ coefficients


def blocked_linearity_comparison(
    log_current: np.ndarray,
    eta_V: np.ndarray,
    *,
    requested_folds: int,
) -> dict[str, float | int | bool]:
    """Compare line and quadratic using contiguous folds and a one-SE rule."""

    x = np.asarray(log_current, dtype=float)
    y = np.asarray(eta_V, dtype=float)
    n_folds = int(min(requested_folds, max(2, len(x) // 2)))
    folds = [fold for fold in np.array_split(np.arange(len(x)), n_folds) if len(fold)]
    linear_errors: list[float] = []
    quadratic_errors: list[float] = []
    for test_indices in folds:
        train_mask = np.ones(len(x), dtype=bool)
        train_mask[test_indices] = False
        train_x = x[train_mask]
        train_y = y[train_mask]
        if len(train_x) < 4 or len(np.unique(train_x)) < 3:
            continue
        try:
            linear_prediction = _least_squares_prediction(
                train_x, train_y, x[test_indices], degree=1
            )
            quadratic_prediction = _least_squares_prediction(
                train_x, train_y, x[test_indices], degree=2
            )
        except np.linalg.LinAlgError:
            continue
        linear_errors.append(float(np.mean(np.abs(y[test_indices] - linear_prediction))))
        quadratic_errors.append(
            float(np.mean(np.abs(y[test_indices] - quadratic_prediction)))
        )

    if len(linear_errors) < 2:
        return {
            "cv_folds_successful": len(linear_errors),
            "linear_cv_mae_V": np.nan,
            "quadratic_cv_mae_V": np.nan,
            "quadratic_cv_se_V": np.nan,
            "linear_within_one_se": False,
        }
    linear = np.asarray(linear_errors, dtype=float)
    quadratic = np.asarray(quadratic_errors, dtype=float)
    quadratic_se = float(np.std(quadratic, ddof=1) / math.sqrt(len(quadratic)))
    linear_mean = float(np.mean(linear))
    quadratic_mean = float(np.mean(quadratic))
    return {
        "cv_folds_successful": len(linear_errors),
        "linear_cv_mae_V": linear_mean,
        "quadratic_cv_mae_V": quadratic_mean,
        "quadratic_cv_se_V": quadratic_se,
        "linear_within_one_se": bool(linear_mean <= quadratic_mean + quadratic_se),
    }


def _minimal_supported_endpoint(
    ordered: pd.DataFrame,
    start: int,
    config: RegionConfig,
) -> tuple[int | None, dict[str, Any]]:
    for end in range(start + config.minimum_bins - 1, len(ordered)):
        candidate = ordered.iloc[start : end + 1]
        log_current = candidate["log10_current"].to_numpy(dtype=float)
        isotonic = isotonic_non_decreasing(log_current)
        isotonic_span = float(isotonic[-1] - isotonic[0])
        unique_levels = int(candidate["log10_current"].nunique(dropna=True))
        potential_span = float(candidate["potential_V"].iloc[-1] - candidate["potential_V"].iloc[0])
        if (
            isotonic_span >= config.minimum_log_current_span_dec - 1e-12
            and unique_levels >= config.minimum_unique_current_levels
            and potential_span >= config.minimum_potential_span_V - 1e-12
        ):
            return end, {
                "isotonic_log_current_span_dec": isotonic_span,
                "unique_current_levels": unique_levels,
                "potential_span_V": potential_span,
            }
    return None, {}


def collapse_quantized_current_levels(candidate: pd.DataFrame) -> pd.DataFrame:
    """Give each exact digitized current level one median-potential observation."""

    required = {
        "curve_id",
        "sample_record",
        "potential_bin_index",
        "potential_V",
        "eta_V",
        "log10_current",
    }
    missing = sorted(required.difference(candidate.columns))
    if missing:
        raise ValueError(f"Quantized candidate is missing columns: {missing}")
    rows: list[dict[str, Any]] = []
    for log_current, level in candidate.groupby("log10_current", sort=True):
        rows.append(
            {
                "curve_id": str(level["curve_id"].iloc[0]),
                "sample_record": int(level["sample_record"].iloc[0]),
                "potential_bin_index": int(level["potential_bin_index"].min()),
                "potential_V": float(level["potential_V"].median()),
                "relative_potential_V": (
                    float(level["relative_potential_V"].median())
                    if "relative_potential_V" in level
                    else np.nan
                ),
                "eta_V": float(level["eta_V"].median()),
                "log10_current": float(log_current),
                "n_collapsed_bins": int(len(level)),
                "first_source_bin": int(level["potential_bin_index"].min()),
                "last_source_bin": int(level["potential_bin_index"].max()),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["potential_V", "potential_bin_index"], kind="mergesort"
    ).reset_index(drop=True)


def select_first_supported_region(
    curve_points: pd.DataFrame,
    config: RegionConfig,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Select the earliest information-supported regional window.

    Window eligibility and ordering never use a fitted slope value.
    """

    config.validate()
    required = {
        "curve_id",
        "sample_record",
        "potential_bin_index",
        "potential_V",
        "log10_current",
    }
    missing = sorted(required.difference(curve_points.columns))
    if missing:
        raise ValueError(f"Curve points are missing columns: {missing}")
    curve_ids = curve_points["curve_id"].astype(str).unique()
    records = pd.to_numeric(curve_points["sample_record"], errors="raise").unique()
    if len(curve_ids) != 1 or len(records) != 1:
        raise ValueError("curve_points must contain exactly one curve and record")

    ordered = curve_points.sort_values(
        ["potential_V", "potential_bin_index"], kind="mergesort"
    ).reset_index(drop=True)
    ordered = ordered.copy()
    ordered["eta_V"] = (
        ordered["potential_V"].astype(float) - OER_EQUILIBRIUM_POTENTIAL_V_RHE
    )
    ordered = ordered.loc[ordered["eta_V"] >= config.eta_min_V - 1e-12].reset_index(drop=True)
    numeric = ordered[["potential_V", "log10_current", "eta_V"]].apply(
        pd.to_numeric, errors="raise"
    )
    if len(ordered) and not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError(f"Non-finite retained values for {curve_ids[0]}")

    ledger_rows: list[dict[str, Any]] = []
    passing_linear: list[tuple[int, int]] = []
    passing_curved: list[tuple[int, int]] = []
    passing_collapsed_linear: list[tuple[int, int]] = []
    passing_collapsed_curved: list[tuple[int, int]] = []
    for start in range(len(ordered)):
        end, endpoint_metrics = _minimal_supported_endpoint(ordered, start, config)
        base: dict[str, Any] = {
            "curve_id": str(curve_ids[0]),
            "sample_record": int(records[0]),
            "candidate_start_rank": int(start),
            "candidate_start_bin": (
                int(ordered.iloc[start]["potential_bin_index"]) if start < len(ordered) else None
            ),
            "candidate_end_rank": int(end) if end is not None else None,
            "candidate_has_minimum_support": end is not None,
            "selected": False,
        }
        if end is None:
            base.update(
                {
                    "candidate_status": "insufficient_remaining_information",
                    "candidate_failure_reason": "no_endpoint_meets_support",
                }
            )
            ledger_rows.append(base)
            continue

        candidate = ordered.iloc[start : end + 1].copy()
        x = candidate["log10_current"].to_numpy(dtype=float)
        eta = candidate["eta_V"].to_numpy(dtype=float)
        rho_result = spearmanr(eta, x)
        rho = float(rho_result.statistic) if np.isfinite(rho_result.statistic) else np.nan
        unique_levels = int(endpoint_metrics["unique_current_levels"])
        tie_fraction = float(1.0 - unique_levels / len(candidate))
        longest_run = longest_tie_run(x)
        allowed_tie_run = max(3, int(math.ceil(config.maximum_tie_fraction * len(candidate))))
        tie_pass = bool(tie_fraction <= config.maximum_tie_fraction and longest_run <= allowed_tie_run)
        monotone_pass = bool(np.isfinite(rho) and rho >= config.minimum_spearman_rho)
        comparison = blocked_linearity_comparison(
            x, eta, requested_folds=config.cv_folds
        )
        full_linear = np.linalg.lstsq(
            np.column_stack([np.ones(len(x)), x - np.mean(x)]), eta, rcond=None
        )[0]
        linear_direction_pass = bool(full_linear[1] > 0)
        quadratic_design, center = _design_matrix(x, "quadratic_effective")
        quadratic = np.linalg.lstsq(quadratic_design, eta, rcond=None)[0]
        endpoint_centered = np.array([np.min(x) - center, np.max(x) - center])
        endpoint_derivatives = quadratic[1] + 2.0 * quadratic[2] * endpoint_centered
        quadratic_direction_pass = bool(np.min(endpoint_derivatives) > 0)
        collapsed = collapse_quantized_current_levels(candidate)
        collapsed_x = collapsed["log10_current"].to_numpy(dtype=float)
        collapsed_eta = collapsed["eta_V"].to_numpy(dtype=float)
        collapsed_comparison = blocked_linearity_comparison(
            collapsed_x,
            collapsed_eta,
            requested_folds=config.cv_folds,
        )
        collapsed_rho_result = spearmanr(collapsed_eta, collapsed_x)
        collapsed_rho = (
            float(collapsed_rho_result.statistic)
            if np.isfinite(collapsed_rho_result.statistic)
            else np.nan
        )
        collapsed_line = np.linalg.lstsq(
            np.column_stack(
                [np.ones(len(collapsed_x)), collapsed_x - np.mean(collapsed_x)]
            ),
            collapsed_eta,
            rcond=None,
        )[0]
        collapsed_quadratic_design, collapsed_center = _design_matrix(
            collapsed_x, "quadratic_effective"
        )
        collapsed_quadratic = np.linalg.lstsq(
            collapsed_quadratic_design, collapsed_eta, rcond=None
        )[0]
        collapsed_endpoints = np.array(
            [
                np.min(collapsed_x) - collapsed_center,
                np.max(collapsed_x) - collapsed_center,
            ]
        )
        collapsed_derivatives = (
            collapsed_quadratic[1]
            + 2.0 * collapsed_quadratic[2] * collapsed_endpoints
        )
        collapsed_common_pass = bool(
            len(collapsed) >= max(6, config.minimum_unique_current_levels)
            and np.isfinite(collapsed_rho)
            and collapsed_rho >= config.minimum_spearman_rho
        )
        collapsed_linear_pass = bool(
            collapsed_common_pass
            and collapsed_line[1] > 0
            and collapsed_comparison["linear_within_one_se"]
        )
        collapsed_quadratic_pass = bool(
            collapsed_common_pass and np.min(collapsed_derivatives) > 0
        )
        collapsed_model_kind = (
            "linear"
            if collapsed_linear_pass
            else "quadratic_effective"
            if collapsed_quadratic_pass
            else "none"
        )
        collapsed_fallback_pass = bool(
            not tie_pass and collapsed_model_kind != "none"
        )
        common_pass = bool(tie_pass and monotone_pass)
        linear_pass = bool(
            common_pass
            and linear_direction_pass
            and comparison["linear_within_one_se"]
        )
        curved_pass = bool(common_pass and quadratic_direction_pass)
        if linear_pass:
            passing_linear.append((start, end))
            status = "linear_regional_model_supported"
            failure_reason = ""
        elif curved_pass:
            passing_curved.append((start, end))
            status = "curvature_fallback_supported"
            reasons = []
            if not comparison["linear_within_one_se"]:
                reasons.append("quadratic_predictively_preferred")
            if not linear_direction_pass:
                reasons.append("linear_direction_nonpositive")
            failure_reason = ";".join(reasons)
        elif collapsed_fallback_pass:
            if collapsed_model_kind == "linear":
                passing_collapsed_linear.append((start, end))
            else:
                passing_collapsed_curved.append((start, end))
            status = "quantized_unique_level_fallback_supported"
            failure_reason = "point_level_digitization_tie_gate"
        else:
            status = "candidate_rejected"
            reasons = []
            if not tie_pass:
                reasons.append("digitization_tie_gate")
            if not monotone_pass:
                reasons.append("spearman_gate")
            if not quadratic_direction_pass:
                reasons.append("regional_direction_nonpositive")
            if not comparison["linear_within_one_se"]:
                reasons.append("quadratic_predictively_preferred")
            failure_reason = ";".join(reasons) or "regional_adequacy_failed"
        base.update(
            {
                "candidate_end_bin": int(candidate.iloc[-1]["potential_bin_index"]),
                "candidate_n_bins": int(len(candidate)),
                "candidate_unique_current_levels": unique_levels,
                "candidate_raw_log_current_span_dec": float(np.ptp(x)),
                "candidate_isotonic_log_current_span_dec": float(
                    endpoint_metrics["isotonic_log_current_span_dec"]
                ),
                "candidate_potential_span_V": float(endpoint_metrics["potential_span_V"]),
                "candidate_start_eta_V": float(candidate["eta_V"].iloc[0]),
                "candidate_end_eta_V": float(candidate["eta_V"].iloc[-1]),
                "candidate_tie_fraction": tie_fraction,
                "candidate_longest_tie_run": longest_run,
                "candidate_allowed_tie_run": allowed_tie_run,
                "candidate_spearman_rho": rho,
                "candidate_tie_gate_pass": tie_pass,
                "candidate_monotone_gate_pass": monotone_pass,
                "candidate_linear_direction_pass": linear_direction_pass,
                "candidate_quadratic_direction_pass": quadratic_direction_pass,
                "collapsed_unique_level_count": int(len(collapsed)),
                "collapsed_spearman_rho": collapsed_rho,
                "collapsed_linear_within_one_se": bool(
                    collapsed_comparison["linear_within_one_se"]
                ),
                "collapsed_linear_direction_pass": bool(collapsed_line[1] > 0),
                "collapsed_quadratic_direction_pass": bool(
                    np.min(collapsed_derivatives) > 0
                ),
                "collapsed_fallback_pass": collapsed_fallback_pass,
                "collapsed_regional_model_kind": collapsed_model_kind,
                **comparison,
                "candidate_status": status,
                "candidate_failure_reason": failure_reason,
            }
        )
        ledger_rows.append(base)

    selected_pair: tuple[int, int] | None = None
    method_level = "L3_unsupported"
    model_kind = "none"
    if passing_linear:
        selected_pair = min(passing_linear)
        method_level = "L0_direct_window"
        model_kind = "linear"
    elif passing_curved:
        selected_pair = min(passing_curved)
        method_level = "L1_quadratic_window_functional_dry_run"
        model_kind = "quadratic_effective"
    elif passing_collapsed_linear:
        selected_pair = min(passing_collapsed_linear)
        method_level = "L2_collapsed_quantized_window_dry_run"
        model_kind = "linear"
    elif passing_collapsed_curved:
        selected_pair = min(passing_collapsed_curved)
        method_level = "L2_collapsed_quantized_window_dry_run"
        model_kind = "quadratic_effective"

    ledger = pd.DataFrame(ledger_rows)
    if selected_pair is None:
        audit = {
            "curve_id": str(curve_ids[0]),
            "sample_record": int(records[0]),
            "policy_id": POLICY_ID,
            "target_name": TARGET_NAME,
            "analysis_role": ANALYSIS_ROLE,
            "eta_min_V": config.eta_min_V,
            "retained_n_bins": int(len(ordered)),
            "retained_log_current_span_dec": (
                float(ordered["log10_current"].max() - ordered["log10_current"].min())
                if len(ordered)
                else np.nan
            ),
            "region_supported": False,
            "target_method_level": method_level,
            "regional_model_kind": model_kind,
            "support_reason": "no_candidate_passed_information_and_adequacy_gates",
            "selection_used_slope_magnitude": False,
            "no_interpolation": True,
            "no_extrapolation": True,
        }
        return audit, ordered.iloc[0:0].copy(), ledger

    start, end = selected_pair
    original_selected = ordered.iloc[start : end + 1].copy().reset_index(drop=True)
    if method_level == "L2_collapsed_quantized_window_dry_run":
        selected = collapse_quantized_current_levels(original_selected)
        selected["fit_point_rule"] = "median_potential_per_exact_log_current_level"
    else:
        selected = original_selected.copy()
        selected["fit_point_rule"] = "observed_equal_potential_bins"
    ledger.loc[
        ledger["candidate_start_rank"].eq(start)
        & ledger["candidate_end_rank"].eq(end),
        "selected",
    ] = True
    selected_ledger = ledger.loc[ledger["selected"]].iloc[0]
    audit = {
        "curve_id": str(curve_ids[0]),
        "sample_record": int(records[0]),
        "policy_id": POLICY_ID,
        "target_name": TARGET_NAME,
        "analysis_role": ANALYSIS_ROLE,
        "eta_min_V": config.eta_min_V,
        "retained_n_bins": int(len(ordered)),
        "retained_log_current_span_dec": float(
            ordered["log10_current"].max() - ordered["log10_current"].min()
        ),
        "region_supported": True,
        "target_method_level": method_level,
        "regional_model_kind": model_kind,
        "support_reason": "earliest_potential_ordered_passing_candidate",
        "window_scan_rank": int(start),
        "window_start_bin": int(original_selected["potential_bin_index"].iloc[0]),
        "window_end_bin": int(original_selected["potential_bin_index"].iloc[-1]),
        "window_start_eta_V": float(original_selected["eta_V"].iloc[0]),
        "window_end_eta_V": float(original_selected["eta_V"].iloc[-1]),
        "window_n_bins": int(len(original_selected)),
        "window_fit_n_points": int(len(selected)),
        "window_unique_current_levels": int(original_selected["log10_current"].nunique()),
        "window_raw_log_current_span_dec": float(np.ptp(original_selected["log10_current"])),
        "window_isotonic_log_current_span_dec": float(
            selected_ledger["candidate_isotonic_log_current_span_dec"]
        ),
        "window_potential_span_V": float(np.ptp(original_selected["potential_V"])),
        "window_tie_fraction": float(selected_ledger["candidate_tie_fraction"]),
        "window_longest_tie_run": int(selected_ledger["candidate_longest_tie_run"]),
        "window_spearman_rho": float(selected_ledger["candidate_spearman_rho"]),
        "linear_cv_mae_V": float(selected_ledger["linear_cv_mae_V"]),
        "quadratic_cv_mae_V": float(selected_ledger["quadratic_cv_mae_V"]),
        "quadratic_cv_se_V": float(selected_ledger["quadratic_cv_se_V"]),
        "linear_within_one_se": bool(selected_ledger["linear_within_one_se"]),
        "selection_used_slope_magnitude": False,
        "selection_used_record_identity": False,
        "selection_used_literature_slope": False,
        "selection_used_ml_performance": False,
        "no_interpolation": True,
        "no_extrapolation": True,
        "fit_point_rule": str(selected["fit_point_rule"].iloc[0]),
    }
    selected["target_method_level"] = method_level
    selected["regional_model_kind"] = model_kind
    return audit, selected, ledger


def _rhat(chains: np.ndarray) -> float:
    values = np.asarray(chains, dtype=float)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 2:
        return np.nan
    n = values.shape[1]
    within = float(np.mean(np.var(values, axis=1, ddof=1)))
    if within <= 0:
        return 1.0
    between = float(n * np.var(np.mean(values, axis=1), ddof=1))
    variance = (n - 1) / n * within + between / n
    return float(np.sqrt(variance / within))


def _effective_sample_size(chains: np.ndarray, max_lag: int = 100) -> float:
    values = np.asarray(chains, dtype=float)
    m, n = values.shape
    centered = values - np.mean(values, axis=1, keepdims=True)
    variance = float(np.mean(np.var(values, axis=1, ddof=1)))
    if variance <= 0:
        return float(m * n)
    rho_sum = 0.0
    for lag in range(1, min(max_lag, n - 1) + 1):
        covariance = float(
            np.mean(
                [
                    np.dot(chain[:-lag], chain[lag:]) / (n - lag)
                    for chain in centered
                ]
            )
        )
        rho = covariance / variance
        if rho <= 0:
            break
        rho_sum += rho
    return float(min(m * n, m * n / (1.0 + 2.0 * rho_sum)))


def _hdi(values: np.ndarray, probability: float = 0.95) -> tuple[float, float]:
    ordered = np.sort(np.asarray(values, dtype=float))
    interval_count = max(1, int(math.floor(probability * len(ordered))))
    if interval_count >= len(ordered):
        return float(ordered[0]), float(ordered[-1])
    widths = ordered[interval_count:] - ordered[: len(ordered) - interval_count]
    start = int(np.argmin(widths))
    return float(ordered[start]), float(ordered[start + interval_count])


def fit_bayesian_region(
    selected: pd.DataFrame,
    *,
    model_kind: str,
    sampler: SamplerConfig,
    record_seed_offset: int = 0,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Robust Bayesian regression using a Student-t scale-mixture Gibbs sampler."""

    sampler.validate()
    if len(selected) < 6:
        raise ValueError("Bayesian regional fit requires at least 6 bins")
    x = selected["log10_current"].to_numpy(dtype=float)
    y = selected["eta_V"].to_numpy(dtype=float)
    design, x_center = _design_matrix(x, model_kind)
    dimension = design.shape[1]
    prior_mean = np.zeros(dimension, dtype=float)
    prior_mean[0] = float(np.median(y))
    prior_mean[1] = 0.10
    prior_variance = np.full(dimension, 10000.0, dtype=float)
    prior_variance[0] = 400.0
    prior_precision = np.diag(1.0 / prior_variance)
    prior_shape = 2.0
    prior_rate = 0.0004

    beta_draws = np.empty(
        (sampler.chains, sampler.draws_per_chain, dimension), dtype=float
    )
    sigma_draws = np.empty((sampler.chains, sampler.draws_per_chain), dtype=float)
    total_iterations = sampler.tune_per_chain + sampler.draws_per_chain
    for chain in range(sampler.chains):
        rng = np.random.default_rng(
            sampler.seed + record_seed_offset * 1009 + chain * 7919
        )
        beta = np.linalg.lstsq(design, y, rcond=None)[0]
        residual = y - design @ beta
        sigma2 = float(max(np.mean(residual**2), 1e-6))
        weights = np.ones(len(y), dtype=float)
        saved = 0
        for iteration in range(total_iterations):
            weighted_design = design * weights[:, None]
            posterior_covariance_unscaled = np.linalg.inv(
                prior_precision + design.T @ weighted_design
            )
            posterior_mean = posterior_covariance_unscaled @ (
                prior_precision @ prior_mean + design.T @ (weights * y)
            )
            beta = rng.multivariate_normal(
                posterior_mean, sigma2 * posterior_covariance_unscaled
            )
            residual = y - design @ beta
            prior_residual = beta - prior_mean
            posterior_shape = prior_shape + (len(y) + dimension) / 2.0
            posterior_rate = prior_rate + 0.5 * (
                np.dot(weights * residual, residual)
                + prior_residual @ prior_precision @ prior_residual
            )
            sigma2 = float(1.0 / rng.gamma(posterior_shape, 1.0 / posterior_rate))
            weight_shape = (sampler.student_t_nu + 1.0) / 2.0
            weight_rate = (
                sampler.student_t_nu + np.square(residual) / max(sigma2, 1e-12)
            ) / 2.0
            weights = rng.gamma(weight_shape, 1.0 / weight_rate)
            if iteration >= sampler.tune_per_chain:
                beta_draws[chain, saved] = beta
                sigma_draws[chain, saved] = math.sqrt(sigma2)
                saved += 1

    target_chains = beta_draws[:, :, 1] * 1000.0
    target_draws = target_chains.reshape(-1)
    slope_hdi_low, slope_hdi_high = _hdi(target_draws)
    rhat_target = _rhat(target_chains)
    rhat_sigma = _rhat(sigma_draws)
    ess_target = _effective_sample_size(target_chains)
    positive_probability = float(np.mean(target_draws > 0))
    if model_kind == "quadratic_effective":
        centered_endpoints = np.array([np.min(x) - x_center, np.max(x) - x_center])
        derivative_low = (
            beta_draws[:, :, 1]
            + 2.0 * beta_draws[:, :, 2] * centered_endpoints[0]
        ) * 1000.0
        derivative_high = (
            beta_draws[:, :, 1]
            + 2.0 * beta_draws[:, :, 2] * centered_endpoints[1]
        ) * 1000.0
        monotone_probability = float(
            min(np.mean(derivative_low > 0), np.mean(derivative_high > 0))
        )
        curvature_draws = beta_draws[:, :, 2].reshape(-1) * 1000.0
    else:
        monotone_probability = positive_probability
        curvature_draws = np.full_like(target_draws, np.nan)

    sampler_pass = bool(
        max(rhat_target, rhat_sigma) <= 1.05
        and ess_target >= 100
        and np.isfinite(target_draws).all()
    )
    regional_support_pass = bool(
        sampler_pass and positive_probability >= 0.95 and monotone_probability >= 0.90
    )

    rng_ppc = np.random.default_rng(sampler.seed + record_seed_offset * 1013 + 17)
    flat_beta = beta_draws.reshape(-1, dimension)
    flat_sigma = sigma_draws.reshape(-1)
    take = np.linspace(0, len(flat_sigma) - 1, min(500, len(flat_sigma)), dtype=int)
    predictive = np.empty((len(take), len(y)), dtype=float)
    for row_index, draw_index in enumerate(take):
        predictive[row_index] = (
            design @ flat_beta[draw_index]
            + rng_ppc.standard_t(sampler.student_t_nu, size=len(y)) * flat_sigma[draw_index]
        )
    predictive_low = np.quantile(predictive, 0.025, axis=0)
    predictive_high = np.quantile(predictive, 0.975, axis=0)
    predictive_median = np.median(predictive, axis=0)
    ppc_coverage = float(np.mean((y >= predictive_low) & (y <= predictive_high)))
    ppc_median_rmse = float(np.sqrt(np.mean(np.square(y - predictive_median))))

    summary = {
        "posterior_target_median_mV_dec": float(np.median(target_draws)),
        "posterior_target_mean_mV_dec": float(np.mean(target_draws)),
        "posterior_target_hdi_low_mV_dec": slope_hdi_low,
        "posterior_target_hdi_high_mV_dec": slope_hdi_high,
        "posterior_target_positive_probability": positive_probability,
        "posterior_regional_monotone_probability": monotone_probability,
        "posterior_fraction_above_500_mV_dec": float(np.mean(target_draws > 500.0)),
        "posterior_fraction_above_1000_mV_dec": float(np.mean(target_draws > 1000.0)),
        "posterior_has_hard_upper_bound": False,
        "posterior_draw_count": int(len(target_draws)),
        "max_r_hat_dry_run": float(max(rhat_target, rhat_sigma)),
        "target_ess_approx": ess_target,
        "sampler_diagnostics_pass_dry_run": sampler_pass,
        "regional_support_pass_dry_run": regional_support_pass,
        "regional_ppc_95_coverage_fraction": ppc_coverage,
        "regional_ppc_median_rmse_V": ppc_median_rmse,
        "regional_model_kind": model_kind,
        "log_current_center_dec": x_center,
        "student_t_nu": sampler.student_t_nu,
        "slope_prior": "beta_given_sigma_normal_mean_100mVdec_soft_unbounded",
        "rounding_interval_likelihood": (
            "exact_level_collapse_approximation"
            if selected.get("fit_point_rule", pd.Series(dtype=str))
            .astype(str)
            .eq("median_potential_per_exact_log_current_level")
            .any()
            else "not_available_in_dry_run"
        ),
    }
    draw_rows = []
    for chain in range(sampler.chains):
        for draw in range(sampler.draws_per_chain):
            flat_index = chain * sampler.draws_per_chain + draw
            draw_rows.append(
                {
                    "chain": chain,
                    "draw": draw,
                    "target_slope_mV_dec": float(target_chains[chain, draw]),
                    "sigma_eta_V": float(sigma_draws[chain, draw]),
                    "curvature_mV_dec2": float(curvature_draws[flat_index]),
                }
            )
    return summary, pd.DataFrame(draw_rows)


def make_synthetic_curve(
    *,
    sample_record: int,
    true_slope_mV_dec: float | None,
    seed: int,
    floor_bins: int = 0,
    rounding_dec: float = 0.0,
    n_signal_bins: int = 36,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    if true_slope_mV_dec is None:
        eta = np.linspace(0.15, 0.45, n_signal_bins)
        log_current = np.linspace(-1.0, -0.90, n_signal_bins)
    else:
        true_log_current = np.linspace(-1.0, 1.0, n_signal_bins)
        eta = 0.205 + true_slope_mV_dec / 1000.0 * (true_log_current + 1.0)
        eta = eta + rng.normal(0.0, 0.0025, size=n_signal_bins)
        log_current = true_log_current.copy()
        if rounding_dec > 0:
            log_current = np.round(log_current / rounding_dec) * rounding_dec
        if floor_bins:
            floor_eta = np.linspace(0.15, 0.195, floor_bins)
            floor_current = np.repeat(float(log_current[0]), floor_bins)
            eta = np.concatenate([floor_eta, eta])
            log_current = np.concatenate([floor_current, log_current])
    order = np.argsort(eta, kind="mergesort")
    eta = eta[order]
    log_current = log_current[order]
    curve_id = f"synthetic_{sample_record:03d}"
    return pd.DataFrame(
        {
            "curve_id": curve_id,
            "sample_record": sample_record,
            "potential_bin_index": np.arange(len(eta), dtype=int),
            "potential_V": eta + OER_EQUILIBRIUM_POTENTIAL_V_RHE,
            "relative_potential_V": eta - np.min(eta),
            "log10_current": log_current,
        }
    )


def make_repeated_quantized_curve(
    *,
    sample_record: int,
    true_slope_mV_dec: float,
) -> pd.DataFrame:
    unique_current = np.linspace(-0.50, 0.10, 10)
    log_current = np.repeat(unique_current, 4)
    center_eta = 0.20 + true_slope_mV_dec / 1000.0 * (unique_current + 0.50)
    eta = np.concatenate(
        [center + np.linspace(-0.003, 0.003, 4) for center in center_eta]
    )
    order = np.argsort(eta, kind="mergesort")
    eta = eta[order]
    log_current = log_current[order]
    return pd.DataFrame(
        {
            "curve_id": f"synthetic_{sample_record:03d}",
            "sample_record": sample_record,
            "potential_bin_index": np.arange(len(eta), dtype=int),
            "potential_V": eta + OER_EQUILIBRIUM_POTENTIAL_V_RHE,
            "relative_potential_V": eta - np.min(eta),
            "log10_current": log_current,
        }
    )


def run_synthetic_recovery_smoke(
    region_config: RegionConfig,
    sampler_config: SamplerConfig,
) -> tuple[pd.DataFrame, bool]:
    scenarios = [
        {"name": "clean_60", "true": 60.0, "floor": 0, "rounding": 0.0},
        {"name": "clean_150", "true": 150.0, "floor": 0, "rounding": 0.0},
        {"name": "floor_rounded_90", "true": 90.0, "floor": 10, "rounding": 0.05},
        {"name": "rounded_220", "true": 220.0, "floor": 0, "rounding": 0.05},
        {"name": "repeated_quantized_120", "true": 120.0, "floor": 0, "rounding": 0.0},
        {"name": "uninformative_platform", "true": None, "floor": 0, "rounding": 0.0},
    ]
    smoke_sampler = SamplerConfig(
        draws_per_chain=max(150, min(300, sampler_config.draws_per_chain)),
        tune_per_chain=max(100, min(200, sampler_config.tune_per_chain)),
        chains=max(2, min(4, sampler_config.chains)),
        student_t_nu=sampler_config.student_t_nu,
        seed=sampler_config.seed + 50000,
    )
    rows: list[dict[str, Any]] = []
    for index, scenario in enumerate(scenarios, start=1):
        if scenario["name"] == "repeated_quantized_120":
            points = make_repeated_quantized_curve(
                sample_record=index,
                true_slope_mV_dec=float(scenario["true"]),
            )
        else:
            points = make_synthetic_curve(
                sample_record=index,
                true_slope_mV_dec=scenario["true"],
                seed=sampler_config.seed + index,
                floor_bins=int(scenario["floor"]),
                rounding_dec=float(scenario["rounding"]),
            )
        audit, selected, _ = select_first_supported_region(points, region_config)
        row: dict[str, Any] = {
            "scenario": scenario["name"],
            "true_slope_mV_dec": scenario["true"],
            "expected_supported": scenario["true"] is not None,
            "region_supported": bool(audit["region_supported"]),
            "target_method_level": audit["target_method_level"],
            "window_start_eta_V": audit.get("window_start_eta_V"),
            "window_end_eta_V": audit.get("window_end_eta_V"),
            "window_n_bins": audit.get("window_n_bins"),
            "window_unique_current_levels": audit.get("window_unique_current_levels"),
            "window_log_current_span_dec": audit.get("window_raw_log_current_span_dec"),
        }
        if audit["region_supported"]:
            posterior, _ = fit_bayesian_region(
                selected,
                model_kind=str(audit["regional_model_kind"]),
                sampler=smoke_sampler,
                record_seed_offset=index,
            )
            estimate = float(posterior["posterior_target_median_mV_dec"])
            true_value = float(scenario["true"])
            relative_error = abs(estimate - true_value) / true_value
            interval_contains = bool(
                posterior["posterior_target_hdi_low_mV_dec"]
                <= true_value
                <= posterior["posterior_target_hdi_high_mV_dec"]
            )
            row.update(
                {
                    **posterior,
                    "relative_error": relative_error,
                    "interval_contains_true": interval_contains,
                    "scenario_pass": bool(
                        relative_error <= 0.25
                        and estimate < 500.0
                        and posterior["regional_support_pass_dry_run"]
                    ),
                }
            )
        else:
            row.update(
                {
                    "posterior_target_median_mV_dec": np.nan,
                    "relative_error": np.nan,
                    "interval_contains_true": False,
                    "scenario_pass": scenario["true"] is None,
                }
            )
        rows.append(row)
    frame = pd.DataFrame(rows)
    passed = bool(frame["scenario_pass"].fillna(False).all())
    return frame, passed


def load_source_points(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    run_dir = run_dir.resolve()
    points_path = run_dir / "csv/binned_curve_points.csv"
    summary_path = run_dir / "csv/curve_fit_summary.csv"
    status_path = run_dir / "run_status.json"
    for path in (points_path, summary_path, status_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    status = json.loads(status_path.read_text(encoding="utf-8"))
    if status.get("status") != "complete":
        raise ValueError("Source deterministic run must be complete")
    points = pd.read_csv(points_path)
    summary = pd.read_csv(summary_path)
    required_points = {
        "curve_id",
        "sample_record",
        "potential_bin_index",
        "potential_V",
        "relative_potential_V",
        "log10_current",
    }
    missing = sorted(required_points.difference(points.columns))
    if missing:
        raise ValueError(f"Binned points are missing columns: {missing}")
    if points["curve_id"].nunique() != 97 or points["sample_record"].nunique() != 97:
        raise ValueError("First-supported dry run requires exactly 97 source curves")
    mapping = points[["curve_id", "sample_record"]].drop_duplicates()
    if len(mapping) != 97 or mapping["curve_id"].duplicated().any() or mapping["sample_record"].duplicated().any():
        raise ValueError("Source curve/record mapping is not one-to-one")
    summary_mapping = summary[["curve_id", "sample_record"]].drop_duplicates()
    if set(map(tuple, mapping.to_numpy())) != set(map(tuple, summary_mapping.to_numpy())):
        raise ValueError("Curve mapping disagrees between points and fit summary")
    hashes = {
        "csv/binned_curve_points.csv": sha256_file(points_path),
        "csv/curve_fit_summary.csv": sha256_file(summary_path),
        "run_status.json": sha256_file(status_path),
    }
    return points, summary, hashes


def parse_records(value: str | None) -> set[int] | None:
    if value is None:
        return None
    try:
        parsed = {int(item.strip()) for item in value.split(",") if item.strip()}
    except ValueError as exc:
        raise argparse.ArgumentTypeError("records must be comma-separated integers") from exc
    if not parsed:
        raise argparse.ArgumentTypeError("records cannot be empty")
    return parsed


def write_readme(
    output_dir: Path,
    *,
    requested_records: int,
    supported_records: int,
    synthetic_pass: bool,
    qa: dict[str, Any],
) -> None:
    body = f"""# First-supported Bayesian Tafel-region dry run

This directory is a **sensitivity dry run**. It does not modify or supersede
the canonical target package.

- Policy: `{POLICY_ID}`
- Target working name: `{TARGET_NAME}`
- Physical lower bound: eta >= 0.15 V vs RHE-defined OER overpotential
- Requested records: {requested_records}
- Region-supported records: {supported_records}
- Synthetic recovery smoke: {'PASS' if synthetic_pass else 'FAIL'}
- Dry-run structural QA: {'PASS' if qa.get('structural_pass') else 'FAIL'}

## Selection

The selector scans observed equal-potential bins in ascending potential. Each
candidate ends at the first point providing at least 0.50 decade of isotonic
non-decreasing current span, 6 bins, 5 unique current levels, and 0.03 V. It
also applies monotonicity, digitization-tie, and blocked predictive-adequacy
checks. Selection does not read fitted slope magnitude, literature slope,
record identity, or ML performance.

## Bayesian dry-run model

L0 fits a regional line `eta ~ log10(current)` with Student-t residuals using a
scale-mixture Gibbs sampler. L1 is a quadratic regional functional whose target
is the endpoint secant slope in the same preselected window. L2 gives each exact
digitized current level one median-potential observation when repeated levels
would otherwise dominate the fit. Priors are soft and there is no hard upper
slope bound. L2 is a dry-run approximation; figure-specific interval likelihoods
remain unavailable.

## Files

- `window_selection.csv`: one selection/audit row per requested record.
- `candidate_ledger.csv.gz`: every scanned candidate and failure reason.
- `selected_region_points.csv.gz`: observed points used by each regional fit.
- `posterior_target_summary.csv`: posterior and regional-PPC summaries.
- `posterior_target_draws.csv.gz`: synchronized regional target draws.
- `synthetic_recovery_smoke.csv`: known-truth recovery smoke scenarios.
- `qa.json`: structural and distribution checks.
- `run_config.json`, `source_hashes.json`, `run_status.json`: provenance.

Formal promotion requires simulation calibration, figure-resolution-aware
measurement error, new regional PPC/overlay review, and a controlled canonical
publisher.
"""
    (output_dir / "README.md").write_text(body, encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("outputs/20260721_112453"),
        help="Complete deterministic 97-curve source run.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--records", type=str, default=None)
    parser.add_argument("--synthetic-smoke-only", action="store_true")
    parser.add_argument("--draws", type=int, default=600)
    parser.add_argument("--tune", type=int, default=400)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output_dir}")
    output_dir.mkdir(parents=True)
    region_config = RegionConfig()
    sampler_config = SamplerConfig(
        draws_per_chain=args.draws,
        tune_per_chain=args.tune,
        chains=args.chains,
        seed=args.seed,
    )
    region_config.validate()
    sampler_config.validate()
    _atomic_json(
        {
            "status": "running",
            "created_at_utc": utc_now(),
            "policy_id": POLICY_ID,
            "analysis_role": ANALYSIS_ROLE,
        },
        output_dir / "run_status.json",
    )
    _atomic_json(
        {
            "policy_id": POLICY_ID,
            "target_name": TARGET_NAME,
            "analysis_role": ANALYSIS_ROLE,
            "region_config": asdict(region_config),
            "sampler_config": asdict(sampler_config),
            "slope_magnitude_available_to_selector": False,
            "hard_slope_upper_bound": None,
            "rounding_interval_likelihood": "L2_exact_level_collapse_approximation_only",
        },
        output_dir / "run_config.json",
    )

    synthetic, synthetic_pass = run_synthetic_recovery_smoke(
        region_config, sampler_config
    )
    _atomic_csv(synthetic, output_dir / "synthetic_recovery_smoke.csv")
    if not synthetic_pass:
        _atomic_json(
            {
                "status": "blocked_by_synthetic_recovery_smoke",
                "completed_at_utc": utc_now(),
                "synthetic_recovery_smoke_pass": False,
            },
            output_dir / "run_status.json",
        )
        return 1
    if args.synthetic_smoke_only:
        qa = {
            "structural_pass": True,
            "synthetic_recovery_smoke_pass": True,
            "real_record_dry_run_executed": False,
        }
        _atomic_json(qa, output_dir / "qa.json")
        write_readme(
            output_dir,
            requested_records=0,
            supported_records=0,
            synthetic_pass=True,
            qa=qa,
        )
        _atomic_json(
            {
                "status": "complete",
                "completed_at_utc": utc_now(),
                **qa,
            },
            output_dir / "run_status.json",
        )
        return 0

    points, _, hashes = load_source_points(args.run_dir)
    _atomic_json(hashes, output_dir / "source_hashes.json")
    requested = parse_records(args.records)
    if requested is not None:
        available = set(pd.to_numeric(points["sample_record"], errors="raise").astype(int))
        missing_records = sorted(requested.difference(available))
        if missing_records:
            raise ValueError(f"Requested records are unavailable: {missing_records}")
        points = points.loc[points["sample_record"].isin(requested)].copy()

    selection_rows: list[dict[str, Any]] = []
    ledger_frames: list[pd.DataFrame] = []
    selected_frames: list[pd.DataFrame] = []
    posterior_rows: list[dict[str, Any]] = []
    draw_frames: list[pd.DataFrame] = []
    grouped = list(points.groupby("curve_id", sort=False))
    grouped.sort(key=lambda item: int(item[1]["sample_record"].iloc[0]))
    for index, (curve_id, curve_points) in enumerate(grouped, start=1):
        record = int(curve_points["sample_record"].iloc[0])
        audit, selected, ledger = select_first_supported_region(
            curve_points, region_config
        )
        selection_rows.append(audit)
        ledger_frames.append(ledger)
        if audit["region_supported"]:
            selected = selected.copy()
            selected["curve_id"] = str(curve_id)
            selected["sample_record"] = record
            selected_frames.append(selected)
            try:
                posterior, draws = fit_bayesian_region(
                    selected,
                    model_kind=str(audit["regional_model_kind"]),
                    sampler=sampler_config,
                    record_seed_offset=record,
                )
                posterior_rows.append(
                    {
                        "curve_id": str(curve_id),
                        "sample_record": record,
                        "policy_id": POLICY_ID,
                        "target_name": TARGET_NAME,
                        "target_method_level": audit["target_method_level"],
                        "fit_status": "bayesian_gibbs_complete",
                        **posterior,
                    }
                )
                draws.insert(0, "curve_id", str(curve_id))
                draws.insert(1, "sample_record", record)
                draws.insert(2, "target_name", TARGET_NAME)
                draws.insert(3, "target_method_level", audit["target_method_level"])
                draw_frames.append(draws)
            except Exception as exc:
                posterior_rows.append(
                    {
                        "curve_id": str(curve_id),
                        "sample_record": record,
                        "policy_id": POLICY_ID,
                        "target_name": TARGET_NAME,
                        "target_method_level": audit["target_method_level"],
                        "fit_status": "bayesian_gibbs_failed",
                        "fit_error": f"{type(exc).__name__}: {exc}",
                        "regional_support_pass_dry_run": False,
                    }
                )
        else:
            posterior_rows.append(
                {
                    "curve_id": str(curve_id),
                    "sample_record": record,
                    "policy_id": POLICY_ID,
                    "target_name": TARGET_NAME,
                    "target_method_level": audit["target_method_level"],
                    "fit_status": "region_unsupported",
                    "regional_support_pass_dry_run": False,
                }
            )
        print(
            f"[{index:03d}/{len(grouped):03d}] Record {record:03d} {curve_id}: "
            f"{audit['target_method_level']} {posterior_rows[-1]['fit_status']}",
            flush=True,
        )

    selections = pd.DataFrame(selection_rows).sort_values("sample_record")
    ledger = pd.concat(ledger_frames, ignore_index=True) if ledger_frames else pd.DataFrame()
    selected_points = (
        pd.concat(selected_frames, ignore_index=True) if selected_frames else pd.DataFrame()
    )
    posterior_summary = pd.DataFrame(posterior_rows).sort_values("sample_record")
    posterior_draws = (
        pd.concat(draw_frames, ignore_index=True) if draw_frames else pd.DataFrame()
    )
    _atomic_csv(selections, output_dir / "window_selection.csv")
    _atomic_csv(ledger, output_dir / "candidate_ledger.csv.gz", compression="gzip")
    _atomic_csv(
        selected_points,
        output_dir / "selected_region_points.csv.gz",
        compression="gzip",
    )
    _atomic_csv(posterior_summary, output_dir / "posterior_target_summary.csv")
    _atomic_csv(
        posterior_draws,
        output_dir / "posterior_target_draws.csv.gz",
        compression="gzip",
    )

    requested_count = len(grouped)
    selected_count = int(selections["region_supported"].fillna(False).sum())
    completed_count = int(posterior_summary["fit_status"].eq("bayesian_gibbs_complete").sum())
    supported_count = int(
        posterior_summary.get("regional_support_pass_dry_run", pd.Series(dtype=bool))
        .fillna(False)
        .sum()
    )
    medians = pd.to_numeric(
        posterior_summary.get("posterior_target_median_mV_dec"), errors="coerce"
    ).dropna()
    structural_pass = bool(
        requested_count == len(selections) == len(posterior_summary)
        and selections["sample_record"].nunique() == requested_count
        and posterior_summary["sample_record"].nunique() == requested_count
        and completed_count == selected_count
        and len(posterior_draws)
        == completed_count * sampler_config.chains * sampler_config.draws_per_chain
    )
    qa = {
        "created_at_utc": utc_now(),
        "analysis_role": ANALYSIS_ROLE,
        "policy_id": POLICY_ID,
        "target_name": TARGET_NAME,
        "synthetic_recovery_smoke_pass": synthetic_pass,
        "requested_record_count": requested_count,
        "window_selected_count": selected_count,
        "bayesian_fit_complete_count": completed_count,
        "regional_support_pass_count_dry_run": supported_count,
        "method_level_counts": selections["target_method_level"].value_counts().to_dict(),
        "posterior_median_min_mV_dec": float(medians.min()) if len(medians) else None,
        "posterior_median_median_mV_dec": float(medians.median()) if len(medians) else None,
        "posterior_median_max_mV_dec": float(medians.max()) if len(medians) else None,
        "posterior_median_above_300_count": int((medians > 300).sum()),
        "posterior_median_above_400_count": int((medians > 400).sum()),
        "posterior_median_above_500_count": int((medians > 500).sum()),
        "selection_used_slope_magnitude": False,
        "hard_slope_upper_bound": None,
        "canonical_target_modified": False,
        "structural_pass": structural_pass,
        "formal_promotion_ready": False,
        "formal_blockers": [
            "synthetic smoke is not full simulation calibration",
            "figure-specific rounding intervals are unavailable; L2 is only an exact-level collapse approximation",
            "L1 is a quadratic dry-run functional rather than the complete selected model",
            "regional overlays and named human PPC review are not complete",
        ],
    }
    _atomic_json(qa, output_dir / "qa.json")
    write_readme(
        output_dir,
        requested_records=requested_count,
        supported_records=supported_count,
        synthetic_pass=synthetic_pass,
        qa=qa,
    )
    final_status = "complete" if structural_pass else "partial"
    _atomic_json(
        {
            "status": final_status,
            "completed_at_utc": utc_now(),
            **qa,
        },
        output_dir / "run_status.json",
    )
    return 0 if structural_pass else 1


if __name__ == "__main__":
    sys.exit(main())
