#!/usr/bin/env python3
"""Select the first Tafel window with strictly increasing observed current.

This module implements the policy amendment prompted by named human PPC
review.  Coordinate perturbations are still used for measurement/window
uncertainty, but they are never allowed to manufacture current progression:
every adjacent source-bin current in an accepted window must increase in the
original digitised data when potential increases.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from first_supported_region_sensitivity import (
    OER_EQUILIBRIUM_POTENTIAL_V_RHE,
    RegionConfig,
    blocked_linearity_comparison,
)


PROGRESSION_RULE = (
    "positive_observed_entry_step_and_strict_increase_at_every_adjacent_potential_bin"
)
FALLBACK_PROGRESSION_RULE = (
    "quantization_aware_isotonic_pooling_then_positive_entry_and_strict_block_increase"
)


def _ordered_retained_points(
    curve_points: pd.DataFrame, config: RegionConfig
) -> pd.DataFrame:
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

    ordered = curve_points.copy()
    ordered["observed_potential_V"] = pd.to_numeric(
        ordered.get("observed_potential_V", ordered["potential_V"]),
        errors="raise",
    )
    ordered["observed_log10_current"] = pd.to_numeric(
        ordered.get("observed_log10_current", ordered["log10_current"]),
        errors="raise",
    )
    ordered = ordered.sort_values(
        ["observed_potential_V", "potential_bin_index"], kind="mergesort"
    ).reset_index(drop=True)
    observed_steps = ordered["observed_log10_current"].diff()
    ordered["observed_step_from_previous"] = observed_steps
    ordered["observed_has_previous_bin"] = np.arange(len(ordered)) > 0
    ordered["eta_V"] = (
        pd.to_numeric(ordered["potential_V"], errors="raise")
        - OER_EQUILIBRIUM_POTENTIAL_V_RHE
    )
    ordered["observed_eta_V"] = (
        ordered["observed_potential_V"] - OER_EQUILIBRIUM_POTENTIAL_V_RHE
    )
    ordered = ordered.loc[
        ordered["observed_eta_V"] >= config.eta_min_V - 1e-12
    ].reset_index(drop=True)
    numeric = ordered[
        [
            "potential_V",
            "log10_current",
            "eta_V",
            "observed_potential_V",
            "observed_log10_current",
        ]
    ].apply(pd.to_numeric, errors="raise")
    if len(ordered) and not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Retained curve coordinates must all be finite")
    return ordered


def _candidate_metrics(
    candidate: pd.DataFrame, config: RegionConfig
) -> dict[str, Any]:
    observed_x = candidate["observed_log10_current"].to_numpy(dtype=float)
    observed_steps = np.diff(observed_x)
    x = candidate["log10_current"].to_numpy(dtype=float)
    eta = candidate["eta_V"].to_numpy(dtype=float)
    rho_result = spearmanr(eta, x)
    rho = (
        float(rho_result.statistic)
        if np.isfinite(rho_result.statistic)
        else np.nan
    )
    comparison = blocked_linearity_comparison(
        x, eta, requested_folds=config.cv_folds
    )
    coefficients = np.linalg.lstsq(
        np.column_stack([np.ones(len(x)), x - np.mean(x)]),
        eta,
        rcond=None,
    )[0]
    return {
        "candidate_n_bins": int(len(candidate)),
        "candidate_unique_observed_current_levels": int(
            candidate["observed_log10_current"].nunique(dropna=True)
        ),
        "candidate_observed_log_current_span_dec": float(np.ptp(observed_x)),
        "candidate_observed_potential_span_V": float(
            np.ptp(candidate["observed_potential_V"].to_numpy(dtype=float))
        ),
        "candidate_observed_tie_steps": int(np.sum(observed_steps == 0.0)),
        "candidate_observed_decrease_steps": int(np.sum(observed_steps < 0.0)),
        "candidate_strict_progression_pass": bool(
            len(observed_steps) and np.all(observed_steps > 0.0)
        ),
        "candidate_spearman_rho": rho,
        "candidate_monotone_gate_pass": bool(
            np.isfinite(rho) and rho >= config.minimum_spearman_rho
        ),
        "candidate_linear_direction_pass": bool(coefficients[1] > 0.0),
        **comparison,
    }


def select_contiguous_increase_region_with_ledger(
    curve_points: pd.DataFrame,
    config: RegionConfig,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Choose the earliest supported window with no raw-current tie/reversal.

    Candidate ordering and the progression gate use the original digitised
    coordinates.  Perturbed coordinates affect the regression diagnostics and
    posterior, but cannot turn an observed tie or decrease into positive
    current information.
    """

    config.validate()
    curve_ids = curve_points["curve_id"].astype(str).unique()
    records = pd.to_numeric(curve_points["sample_record"], errors="raise").unique()
    if len(curve_ids) != 1 or len(records) != 1:
        raise ValueError("curve_points must contain exactly one curve and record")
    ordered = _ordered_retained_points(curve_points, config)
    ledger_rows: list[dict[str, Any]] = []
    chosen: tuple[int, int, dict[str, Any]] | None = None

    for start in range(len(ordered)):
        start_row: dict[str, Any] = {
            "curve_id": str(curve_ids[0]),
            "sample_record": int(records[0]),
            "candidate_start_rank": int(start),
            "candidate_start_bin": int(
                ordered.iloc[start]["potential_bin_index"]
            ),
            "candidate_start_observed_eta_V": float(
                ordered.iloc[start]["observed_eta_V"]
            ),
            "selected": False,
        }
        start_has_previous = bool(
            ordered.iloc[start]["observed_has_previous_bin"]
        )
        start_step = float(ordered.iloc[start]["observed_step_from_previous"])
        if start_has_previous and not start_step > 0.0:
            ledger_rows.append(
                {
                    **start_row,
                    "candidate_end_rank": int(start),
                    "candidate_end_bin": int(
                        ordered.iloc[start]["potential_bin_index"]
                    ),
                    "candidate_status": "rejected_nonincreasing_start_boundary",
                    "candidate_failure_reason": (
                        "window_cannot_start_on_tie_or_decrease_endpoint"
                    ),
                }
            )
            continue
        maximum_end = len(ordered) - 1
        observed_x = ordered["observed_log10_current"].to_numpy(dtype=float)
        if start + 1 < len(ordered):
            nonincrease = np.flatnonzero(np.diff(observed_x[start:]) <= 0.0)
            if len(nonincrease):
                maximum_end = start + int(nonincrease[0])

        if maximum_end - start + 1 < config.minimum_bins:
            ledger_rows.append(
                {
                    **start_row,
                    "candidate_end_rank": int(maximum_end),
                    "candidate_end_bin": int(
                        ordered.iloc[maximum_end]["potential_bin_index"]
                    ),
                    "candidate_status": "rejected_short_strict_progression_run",
                    "candidate_failure_reason": (
                        "tie_or_decrease_before_minimum_bins"
                    ),
                }
            )
            continue

        endpoint_found = False
        for end in range(start + config.minimum_bins - 1, maximum_end + 1):
            candidate = ordered.iloc[start : end + 1].copy()
            metrics = _candidate_metrics(candidate, config)
            information_pass = bool(
                metrics["candidate_unique_observed_current_levels"]
                >= config.minimum_unique_current_levels
                and metrics["candidate_observed_log_current_span_dec"]
                >= config.minimum_log_current_span_dec - 1e-12
                and metrics["candidate_observed_potential_span_V"]
                >= config.minimum_potential_span_V - 1e-12
            )
            if not information_pass:
                continue
            endpoint_found = True
            linear_pass = bool(
                metrics["candidate_strict_progression_pass"]
                and metrics["candidate_monotone_gate_pass"]
                and metrics["candidate_linear_direction_pass"]
                and metrics["linear_within_one_se"]
            )
            row = {
                **start_row,
                "candidate_end_rank": int(end),
                "candidate_end_bin": int(
                    ordered.iloc[end]["potential_bin_index"]
                ),
                "candidate_end_observed_eta_V": float(
                    ordered.iloc[end]["observed_eta_V"]
                ),
                "candidate_information_pass": information_pass,
                **metrics,
                "candidate_status": (
                    "contiguous_increase_linear_region_supported"
                    if linear_pass
                    else "candidate_rejected"
                ),
                "candidate_failure_reason": (
                    ""
                    if linear_pass
                    else "regional_linearity_or_direction_gate"
                ),
            }
            ledger_rows.append(row)
            if linear_pass:
                chosen = (start, end, metrics)
                break
        if chosen is not None:
            break
        if not endpoint_found:
            ledger_rows.append(
                {
                    **start_row,
                    "candidate_end_rank": int(maximum_end),
                    "candidate_end_bin": int(
                        ordered.iloc[maximum_end]["potential_bin_index"]
                    ),
                    "candidate_status": "rejected_insufficient_information",
                    "candidate_failure_reason": (
                        "strict_run_below_span_or_potential_support"
                    ),
                }
            )

    ledger = pd.DataFrame(ledger_rows)
    base_audit = {
        "curve_id": str(curve_ids[0]),
        "sample_record": int(records[0]),
        "eta_min_V": config.eta_min_V,
        "retained_n_bins": int(len(ordered)),
        "current_progression_rule": PROGRESSION_RULE,
        "progression_gate_uses_unperturbed_coordinates": True,
        "selection_used_slope_magnitude": False,
        "selection_used_record_identity": False,
        "selection_used_literature_slope": False,
        "selection_used_ml_performance": False,
        "no_interpolation": True,
        "no_extrapolation": True,
        "quadratic_fallback_used": False,
        "exact_level_collapse_used": False,
    }
    if chosen is None:
        return (
            {
                **base_audit,
                "region_supported": False,
                "target_method_level": (
                    "unsupported_no_contiguous_increase_linear_window"
                ),
                "regional_model_kind": "none",
                "support_reason": (
                    "no_candidate_passed_strict_progression_information_and_linearity_gates"
                ),
            },
            ordered.iloc[0:0].copy(),
            ledger,
        )

    start, end, metrics = chosen
    selected = ordered.iloc[start : end + 1].copy().reset_index(drop=True)
    selected["fit_point_rule"] = (
        "perturbed_bins_with_strict_unperturbed_current_progression"
    )
    if len(ledger):
        ledger.loc[
            ledger["candidate_start_rank"].eq(start)
            & ledger["candidate_end_rank"].eq(end),
            "selected",
        ] = True
    audit = {
        **base_audit,
        "region_supported": True,
        "target_method_level": "unified_bayesian_local_linear_contiguous_increase",
        "regional_model_kind": "linear",
        "support_reason": (
            "earliest_potential_ordered_strictly_increasing_linear_candidate"
        ),
        "window_scan_rank": int(start),
        "window_start_bin": int(selected["potential_bin_index"].iloc[0]),
        "window_end_bin": int(selected["potential_bin_index"].iloc[-1]),
        "window_start_eta_V": float(selected["eta_V"].iloc[0]),
        "window_end_eta_V": float(selected["eta_V"].iloc[-1]),
        "window_start_observed_eta_V": float(
            selected["observed_eta_V"].iloc[0]
        ),
        "window_end_observed_eta_V": float(
            selected["observed_eta_V"].iloc[-1]
        ),
        "window_n_bins": int(len(selected)),
        "window_unique_current_levels": int(
            selected["observed_log10_current"].nunique()
        ),
        "window_raw_log_current_span_dec": float(
            metrics["candidate_observed_log_current_span_dec"]
        ),
        "window_potential_span_V": float(
            metrics["candidate_observed_potential_span_V"]
        ),
        "window_observed_tie_steps": int(
            metrics["candidate_observed_tie_steps"]
        ),
        "window_observed_decrease_steps": int(
            metrics["candidate_observed_decrease_steps"]
        ),
        "window_strict_progression_pass": bool(
            metrics["candidate_strict_progression_pass"]
        ),
        "window_spearman_rho": float(metrics["candidate_spearman_rho"]),
        "linear_cv_mae_V": float(metrics["linear_cv_mae_V"]),
        "quadratic_cv_mae_V": float(metrics["quadratic_cv_mae_V"]),
        "quadratic_cv_se_V": float(metrics["quadratic_cv_se_V"]),
        "linear_within_one_se": bool(metrics["linear_within_one_se"]),
    }
    return audit, selected, ledger


def select_contiguous_increase_region(
    curve_points: pd.DataFrame,
    config: RegionConfig,
) -> tuple[dict[str, Any], pd.DataFrame]:
    audit, selected, _ = select_contiguous_increase_region_with_ledger(
        curve_points, config
    )
    return audit, selected


def _isotonic_blocks(values: np.ndarray) -> list[np.ndarray]:
    """Return pool-adjacent-violators blocks for a nondecreasing sequence."""

    blocks: list[dict[str, Any]] = []
    for index, value in enumerate(np.asarray(values, dtype=float)):
        blocks.append(
            {
                "indices": [index],
                "weight": 1.0,
                "value": float(value),
            }
        )
        while (
            len(blocks) >= 2
            and blocks[-2]["value"] >= blocks[-1]["value"] - 1e-12
        ):
            right = blocks.pop()
            left = blocks.pop()
            weight = float(left["weight"] + right["weight"])
            pooled = (
                float(left["value"]) * float(left["weight"])
                + float(right["value"]) * float(right["weight"])
            ) / weight
            blocks.append(
                {
                    "indices": [*left["indices"], *right["indices"]],
                    "weight": weight,
                    "value": pooled,
                }
            )
    return [np.asarray(block["indices"], dtype=int) for block in blocks]


def _quantization_aware_representatives(
    curve_points: pd.DataFrame, config: RegionConfig
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Collapse digitization plateaus and small reversals without jitter rescue.

    Block membership is determined only from the unperturbed log-current
    sequence. Pool-adjacent-violators combines exact plateaus and local
    reversals into monotone quantization blocks. Each block contributes one
    equal-weight representative, so long pixel plateaus cannot dominate the
    Bayesian regression.
    """

    ordered = _ordered_retained_points(curve_points, config)
    raw = ordered["observed_log10_current"].to_numpy(dtype=float)
    raw_steps = np.diff(raw)
    blocks = _isotonic_blocks(raw)
    rows: list[pd.Series] = []
    for block_id, indices in enumerate(blocks):
        group = ordered.iloc[indices]
        row = group.iloc[-1].copy()
        row["potential_bin_index"] = int(group["potential_bin_index"].iloc[-1])
        row["potential_V"] = float(group["potential_V"].median())
        row["observed_potential_V"] = float(group["observed_potential_V"].median())
        observed_level = float(group["observed_log10_current"].mean())
        perturbation = float(
            (
                group["log10_current"] - group["observed_log10_current"]
            ).median()
        )
        row["log10_current"] = observed_level + perturbation
        row["observed_log10_current"] = observed_level
        row["eta_V"] = float(row["potential_V"] - OER_EQUILIBRIUM_POTENTIAL_V_RHE)
        row["observed_eta_V"] = float(
            row["observed_potential_V"] - OER_EQUILIBRIUM_POTENTIAL_V_RHE
        )
        row["quantization_block_id"] = int(block_id)
        row["quantization_block_n_source_bins"] = int(len(group))
        row["quantization_block_first_bin"] = int(
            group["potential_bin_index"].iloc[0]
        )
        row["quantization_block_last_bin"] = int(
            group["potential_bin_index"].iloc[-1]
        )
        rows.append(row)
    representatives = pd.DataFrame(rows).reset_index(drop=True)
    representatives["observed_step_from_previous"] = representatives[
        "observed_log10_current"
    ].diff()
    representatives["observed_has_previous_bin"] = np.arange(
        len(representatives)
    ) > 0
    audit = {
        "fallback_raw_retained_bins": int(len(ordered)),
        "fallback_quantization_blocks": int(len(representatives)),
        "fallback_raw_tie_steps": int(np.sum(raw_steps == 0.0)),
        "fallback_raw_decrease_steps": int(np.sum(raw_steps < 0.0)),
        "fallback_pava_merged_bins": int(len(ordered) - len(representatives)),
    }
    return representatives, audit


def select_quantization_aware_fallback_region(
    curve_points: pd.DataFrame,
    config: RegionConfig,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Select one Bayesian local-line window after deterministic PAVA collapse."""

    config.validate()
    curve_ids = curve_points["curve_id"].astype(str).unique()
    records = pd.to_numeric(curve_points["sample_record"], errors="raise").unique()
    if len(curve_ids) != 1 or len(records) != 1:
        raise ValueError("curve_points must contain exactly one curve and record")
    representatives, fallback_audit = _quantization_aware_representatives(
        curve_points, config
    )
    chosen: tuple[int, int, dict[str, Any]] | None = None
    # Index zero has no observed positive entry step. The fallback therefore
    # starts only at the endpoint of a verified increase between PAVA blocks.
    for start in range(1, len(representatives)):
        if not float(
            representatives.iloc[start]["observed_step_from_previous"]
        ) > 0.0:
            continue
        for end in range(
            start + config.minimum_bins - 1, len(representatives)
        ):
            candidate = representatives.iloc[start : end + 1].copy()
            metrics = _candidate_metrics(candidate, config)
            information_pass = bool(
                metrics["candidate_unique_observed_current_levels"]
                >= config.minimum_unique_current_levels
                and metrics["candidate_observed_log_current_span_dec"]
                >= config.minimum_log_current_span_dec - 1e-12
                and metrics["candidate_observed_potential_span_V"]
                >= config.minimum_potential_span_V - 1e-12
            )
            supported = bool(
                information_pass
                and metrics["candidate_strict_progression_pass"]
                and metrics["candidate_monotone_gate_pass"]
                and metrics["candidate_linear_direction_pass"]
                and metrics["linear_within_one_se"]
            )
            if supported:
                chosen = (start, end, metrics)
                break
        if chosen is not None:
            break

    base_audit = {
        "curve_id": str(curve_ids[0]),
        "sample_record": int(records[0]),
        "eta_min_V": config.eta_min_V,
        "retained_n_bins": int(len(representatives)),
        "current_progression_rule": FALLBACK_PROGRESSION_RULE,
        "progression_gate_uses_unperturbed_coordinates": True,
        "selection_used_slope_magnitude": False,
        "selection_used_record_identity": False,
        "selection_used_literature_slope": False,
        "selection_used_ml_performance": False,
        "no_interpolation": True,
        "no_extrapolation": True,
        "quadratic_fallback_used": False,
        "exact_level_collapse_used": True,
        "quantization_aware_fallback_used": True,
        **fallback_audit,
    }
    if chosen is None:
        return (
            {
                **base_audit,
                "region_supported": False,
                "target_method_level": "unsupported_after_quantization_aware_fallback",
                "regional_model_kind": "none",
                "support_reason": "fallback_has_no_supported_local_line_window",
            },
            representatives.iloc[0:0].copy(),
        )

    start, end, metrics = chosen
    selected = representatives.iloc[start : end + 1].copy().reset_index(drop=True)
    selected["fit_point_rule"] = (
        "equal_weight_quantization_blocks_from_unperturbed_pava_topology"
    )
    audit = {
        **base_audit,
        "region_supported": True,
        "target_method_level": "bayesian_local_line_quantization_aware_fallback",
        "regional_model_kind": "linear",
        "support_reason": "lowest_supported_quantization_aware_local_line_window",
        "window_scan_rank": int(start),
        "window_start_bin": int(selected["potential_bin_index"].iloc[0]),
        "window_end_bin": int(selected["potential_bin_index"].iloc[-1]),
        "window_start_eta_V": float(selected["eta_V"].iloc[0]),
        "window_end_eta_V": float(selected["eta_V"].iloc[-1]),
        "window_start_observed_eta_V": float(selected["observed_eta_V"].iloc[0]),
        "window_end_observed_eta_V": float(selected["observed_eta_V"].iloc[-1]),
        "window_n_bins": int(len(selected)),
        "window_unique_current_levels": int(
            selected["observed_log10_current"].nunique()
        ),
        "window_raw_log_current_span_dec": float(
            metrics["candidate_observed_log_current_span_dec"]
        ),
        "window_potential_span_V": float(
            metrics["candidate_observed_potential_span_V"]
        ),
        "window_observed_tie_steps": int(metrics["candidate_observed_tie_steps"]),
        "window_observed_decrease_steps": int(
            metrics["candidate_observed_decrease_steps"]
        ),
        "window_strict_progression_pass": bool(
            metrics["candidate_strict_progression_pass"]
        ),
        "window_spearman_rho": float(metrics["candidate_spearman_rho"]),
        "linear_cv_mae_V": float(metrics["linear_cv_mae_V"]),
        "quadratic_cv_mae_V": float(metrics["quadratic_cv_mae_V"]),
        "quadratic_cv_se_V": float(metrics["quadratic_cv_se_V"]),
        "linear_within_one_se": bool(metrics["linear_within_one_se"]),
    }
    return audit, selected


def select_bayesian_local_line_with_fallback(
    curve_points: pd.DataFrame,
    config: RegionConfig,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Use strict observed progression first, then one frozen PAVA fallback."""

    strict_audit, strict_selected = select_contiguous_increase_region(
        curve_points, config
    )
    if strict_audit["region_supported"]:
        strict_audit["quantization_aware_fallback_used"] = False
        return strict_audit, strict_selected
    fallback_audit, fallback_selected = select_quantization_aware_fallback_region(
        curve_points, config
    )
    fallback_audit["strict_primary_support_reason"] = strict_audit.get(
        "support_reason"
    )
    return fallback_audit, fallback_selected
