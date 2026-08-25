#!/usr/bin/env python3
"""Calibrate and build the formal first-supported Bayesian Tafel target.

The target is one common estimand for every curve: the slope of a robust
Bayesian local-linear model of ``eta`` on ``log10(current)``.  The selector
searches from ``eta >= 0.15 V`` and chooses the earliest information-supported
linear region.  It never reads a fitted slope magnitude, a literature value,
record identity, or ML performance.

Digitisation and window-selection uncertainty are propagated by repeating the
same selector after interval-consistent perturbations of both axes, fitting
the same Bayesian line to every supported perturbation, and pooling equal
numbers of posterior draws across the selected windows.  There is no
quadratic, exact-level-collapse, selected-model, or hard-slope fallback.

Formal real-data output is blocked unless the frozen synthetic calibration
passes.  Generated PPCs are deliberately left pending named human review.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from first_supported_region_sensitivity import (
    OER_EQUILIBRIUM_POTENTIAL_V_RHE,
    RegionConfig,
    SamplerConfig,
    _effective_sample_size,
    _hdi,
    _rhat,
    load_source_points,
    longest_tie_run,
    select_first_supported_region,
    sha256_file,
)


POLICY_ID = "bayesian_first_supported_linear_eta015_window_mixture_v1"
TARGET_NAME = "b_first_supported_apparent_tafel_mV_dec"
TARGET_ROLE = "primary_ml_response"
CALIBRATION_VERSION = "synthetic_recovery_v1_frozen_before_real_fit"


@dataclass(frozen=True)
class FormalConfig:
    selection_replicates: int = 16
    minimum_selection_success_fraction: float = 0.80
    minimum_sampler_success_fraction: float = 0.80
    minimum_positive_probability: float = 0.95
    potential_resolution_floor_V: float = 0.0002
    potential_resolution_cap_V: float = 0.005
    log_current_resolution_floor_dec: float = 0.002
    log_current_resolution_cap_dec: float = 0.10
    resolution_quantile: float = 0.10
    pooled_draws_per_curve: int = 8000
    seed: int = 42

    def validate(self) -> None:
        if self.selection_replicates < 4:
            raise ValueError("selection_replicates must be at least 4")
        for name in (
            "minimum_selection_success_fraction",
            "minimum_sampler_success_fraction",
            "minimum_positive_probability",
        ):
            value = float(getattr(self, name))
            if not 0 < value <= 1:
                raise ValueError(f"{name} must lie in (0, 1]")
        if self.pooled_draws_per_curve < 100:
            raise ValueError("pooled_draws_per_curve must be at least 100")


@dataclass(frozen=True)
class CalibrationConfig:
    replicates_per_scenario: int = 8
    minimum_supported_selection_rate: float = 0.90
    maximum_median_absolute_relative_error: float = 0.15
    minimum_interval_coverage: float = 0.80
    maximum_false_extreme_rate: float = 0.05
    maximum_unsupported_false_positive_rate: float = 0.10
    maximum_per_scenario_relative_error: float = 0.25


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _write_gzip_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as zipped:
            with io.TextIOWrapper(zipped, encoding="utf-8", newline="") as handle:
                frame.to_csv(handle, index=False, lineterminator="\n")
    temporary.replace(path)


def _resolution(values: np.ndarray, *, quantile: float, floor: float, cap: float) -> float:
    unique = np.unique(np.asarray(values, dtype=float))
    differences = np.diff(np.sort(unique))
    positive = differences[differences > 1e-12]
    if not len(positive):
        return float(cap)
    return float(np.clip(np.quantile(positive, quantile), floor, cap))


def estimate_digitisation_resolution(
    points: pd.DataFrame, config: FormalConfig
) -> dict[str, float | str]:
    """Estimate auditable axis intervals without figure-specific pixel metadata."""

    eta = pd.to_numeric(points["potential_V"], errors="raise").to_numpy() - 1.23
    log_current = pd.to_numeric(points["log10_current"], errors="raise").to_numpy()
    return {
        "potential_resolution_V": _resolution(
            eta,
            quantile=config.resolution_quantile,
            floor=config.potential_resolution_floor_V,
            cap=config.potential_resolution_cap_V,
        ),
        "log_current_resolution_dec": _resolution(
            log_current,
            quantile=config.resolution_quantile,
            floor=config.log_current_resolution_floor_dec,
            cap=config.log_current_resolution_cap_dec,
        ),
        "resolution_rule": "q10_positive_unique_spacing_clipped_to_frozen_bounds",
    }


def perturb_points(
    points: pd.DataFrame,
    *,
    potential_resolution_V: float,
    log_current_resolution_dec: float,
    seed: int,
) -> pd.DataFrame:
    """Sample once inside each digitised coordinate's rounding interval."""

    rng = np.random.default_rng(seed)
    perturbed = points.copy()
    potential = pd.to_numeric(perturbed["potential_V"], errors="raise").to_numpy()
    log_current = pd.to_numeric(perturbed["log10_current"], errors="raise").to_numpy()
    # Retain the observed level labels for the platform-support gate. Jitter is
    # measurement-error propagation, not permission to turn a long digitised
    # floor into independent current information.
    perturbed["observed_potential_V"] = potential
    perturbed["observed_log10_current"] = log_current
    perturbed["potential_V"] = potential + rng.uniform(
        -potential_resolution_V / 2.0,
        potential_resolution_V / 2.0,
        len(perturbed),
    )
    perturbed["log10_current"] = log_current + rng.uniform(
        -log_current_resolution_dec / 2.0,
        log_current_resolution_dec / 2.0,
        len(perturbed),
    )
    perturbed["relative_potential_V"] = (
        perturbed["potential_V"] - perturbed["potential_V"].min()
    )
    return perturbed


def select_unified_linear_region(
    points: pd.DataFrame, region_config: RegionConfig
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Return only the common linear estimand; all dry-run fallbacks are forbidden."""

    audit, selected, ledger = select_first_supported_region(points, region_config)
    linear_rows = ledger.loc[
        ledger.get("candidate_status", pd.Series(dtype=str)).eq(
            "linear_regional_model_supported"
        )
    ].copy()
    ordered = points.sort_values(
        ["potential_V", "potential_bin_index"], kind="mergesort"
    ).reset_index(drop=True)
    ordered["eta_V"] = ordered["potential_V"].astype(float) - 1.23
    ordered = ordered.loc[
        ordered["eta_V"] >= region_config.eta_min_V - 1e-12
    ].reset_index(drop=True)
    accepted_rows = []
    for _, row in linear_rows.iterrows():
        start = int(row["candidate_start_rank"])
        end = int(row["candidate_end_rank"])
        candidate = ordered.iloc[start : end + 1]
        observed_levels = candidate.get(
            "observed_log10_current", candidate["log10_current"]
        ).to_numpy(dtype=float)
        allowed_run = max(
            3, int(math.ceil(region_config.maximum_tie_fraction * len(candidate)))
        )
        if longest_tie_run(observed_levels) <= allowed_run:
            accepted_rows.append(row)
    if not accepted_rows:
        return {
            **audit,
            "region_supported": False,
            "target_method_level": "unsupported_no_unified_linear_window",
            "regional_model_kind": "none",
            "support_reason": "no_candidate_supported_common_linear_estimand_and_platform_gate",
            "quadratic_fallback_used": False,
            "exact_level_collapse_used": False,
        }, selected.iloc[0:0].copy()
    chosen = pd.DataFrame(accepted_rows).sort_values(
        ["candidate_start_rank", "candidate_end_rank"], kind="mergesort"
    ).iloc[0]
    start = int(chosen["candidate_start_rank"])
    end = int(chosen["candidate_end_rank"])
    selected = ordered.iloc[start : end + 1].copy().reset_index(drop=True)
    selected["fit_point_rule"] = "perturbed_observed_equal_potential_bins"
    unified = {
        **audit,
        "region_supported": True,
        "target_method_level": "unified_bayesian_local_linear",
        "regional_model_kind": "linear",
        "support_reason": "earliest_potential_ordered_common_linear_candidate",
        "window_scan_rank": start,
        "window_start_bin": int(selected["potential_bin_index"].iloc[0]),
        "window_end_bin": int(selected["potential_bin_index"].iloc[-1]),
        "window_start_eta_V": float(selected["eta_V"].iloc[0]),
        "window_end_eta_V": float(selected["eta_V"].iloc[-1]),
        "window_n_bins": int(len(selected)),
        "window_unique_current_levels": int(selected["log10_current"].nunique()),
        "window_raw_log_current_span_dec": float(np.ptp(selected["log10_current"])),
        "window_potential_span_V": float(np.ptp(selected["potential_V"])),
        "quadratic_fallback_used": False,
        "exact_level_collapse_used": False,
        "selection_used_slope_magnitude": False,
        "selection_used_record_identity": False,
        "selection_used_literature_slope": False,
        "selection_used_ml_performance": False,
        "no_interpolation": True,
        "no_extrapolation": True,
    }
    return unified, selected


def fit_student_t_line(
    selected: pd.DataFrame,
    *,
    sampler: SamplerConfig,
    seed_offset: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Robust Bayesian line using a Student-t scale-mixture Gibbs sampler."""

    sampler.validate()
    x = pd.to_numeric(selected["log10_current"], errors="raise").to_numpy(dtype=float)
    y = pd.to_numeric(selected["eta_V"], errors="raise").to_numpy(dtype=float)
    if len(x) < 6 or not np.isfinite(np.column_stack([x, y])).all():
        raise ValueError("A regional fit needs at least six finite points")
    center = float((x.min() + x.max()) / 2.0)
    design = np.column_stack([np.ones(len(x)), x - center])
    prior_mean = np.array([float(np.median(y)), 0.10])
    prior_precision = np.diag([1.0 / 400.0, 1.0 / 10000.0])
    beta_draws = np.empty((sampler.chains, sampler.draws_per_chain, 2))
    sigma_draws = np.empty((sampler.chains, sampler.draws_per_chain))
    iterations = sampler.tune_per_chain + sampler.draws_per_chain
    for chain in range(sampler.chains):
        rng = np.random.default_rng(sampler.seed + seed_offset * 1009 + chain * 7919)
        beta = np.linalg.lstsq(design, y, rcond=None)[0]
        residual = y - design @ beta
        sigma2 = float(max(np.mean(residual**2), 1e-6))
        weights = np.ones(len(y))
        saved = 0
        for iteration in range(iterations):
            covariance_unscaled = np.linalg.inv(
                prior_precision + design.T @ (design * weights[:, None])
            )
            mean = covariance_unscaled @ (
                prior_precision @ prior_mean + design.T @ (weights * y)
            )
            beta = rng.multivariate_normal(mean, sigma2 * covariance_unscaled)
            residual = y - design @ beta
            prior_residual = beta - prior_mean
            shape = 2.0 + (len(y) + 2) / 2.0
            rate = 0.0004 + 0.5 * (
                np.dot(weights * residual, residual)
                + prior_residual @ prior_precision @ prior_residual
            )
            sigma2 = float(1.0 / rng.gamma(shape, 1.0 / rate))
            weight_shape = (sampler.student_t_nu + 1.0) / 2.0
            weight_rate = (
                sampler.student_t_nu + residual**2 / max(sigma2, 1e-12)
            ) / 2.0
            weights = rng.gamma(weight_shape, 1.0 / weight_rate)
            if iteration >= sampler.tune_per_chain:
                beta_draws[chain, saved] = beta
                sigma_draws[chain, saved] = math.sqrt(sigma2)
                saved += 1
    slope_chains = beta_draws[:, :, 1] * 1000.0
    rhat_slope = _rhat(slope_chains)
    rhat_sigma = _rhat(sigma_draws)
    ess_slope = _effective_sample_size(slope_chains)
    sampler_pass = bool(
        max(rhat_slope, rhat_sigma) <= 1.05
        and ess_slope >= 100
        and np.isfinite(slope_chains).all()
    )
    rows = []
    for chain in range(sampler.chains):
        for draw in range(sampler.draws_per_chain):
            rows.append(
                {
                    "chain": chain,
                    "draw": draw,
                    "intercept_eta_V": float(beta_draws[chain, draw, 0]),
                    "slope_mV_dec": float(slope_chains[chain, draw]),
                    "sigma_eta_V": float(sigma_draws[chain, draw]),
                    "log_current_center_dec": center,
                }
            )
    return {
        "max_r_hat": float(max(rhat_slope, rhat_sigma)),
        "slope_ess_approx": float(ess_slope),
        "sampler_diagnostics_pass": sampler_pass,
        "positive_probability": float(np.mean(slope_chains > 0)),
    }, pd.DataFrame(rows)


def fit_curve_window_mixture(
    points: pd.DataFrame,
    *,
    region_config: RegionConfig,
    formal_config: FormalConfig,
    sampler_config: SamplerConfig,
    curve_seed_offset: int,
    region_selector: Callable[
        [pd.DataFrame, RegionConfig], tuple[dict[str, Any], pd.DataFrame]
    ] = select_unified_linear_region,
    policy_id: str = POLICY_ID,
    target_name: str = TARGET_NAME,
    target_role: str = TARGET_ROLE,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Select, fit, and pool the posterior across perturbed windows."""

    formal_config.validate()
    resolution = estimate_digitisation_resolution(points, formal_config)
    window_rows: list[dict[str, Any]] = []
    draw_frames: list[pd.DataFrame] = []
    point_frames: list[pd.DataFrame] = []
    for replicate in range(formal_config.selection_replicates):
        perturb_seed = (
            formal_config.seed + curve_seed_offset * 100003 + replicate * 1009
        )
        perturbed = perturb_points(
            points,
            potential_resolution_V=float(resolution["potential_resolution_V"]),
            log_current_resolution_dec=float(resolution["log_current_resolution_dec"]),
            seed=perturb_seed,
        )
        audit, selected = region_selector(perturbed, region_config)
        window_row = {
            "selection_replicate": replicate,
            "perturbation_seed": perturb_seed,
            "region_supported": bool(audit["region_supported"]),
            "target_method_level": audit["target_method_level"],
            "window_start_bin": audit.get("window_start_bin"),
            "window_end_bin": audit.get("window_end_bin"),
            "window_start_eta_V": audit.get("window_start_eta_V"),
            "window_end_eta_V": audit.get("window_end_eta_V"),
            "window_n_bins": audit.get("window_n_bins"),
            "window_log_current_span_dec": audit.get("window_raw_log_current_span_dec"),
            "current_progression_rule": audit.get("current_progression_rule"),
            "progression_gate_uses_unperturbed_coordinates": audit.get(
                "progression_gate_uses_unperturbed_coordinates"
            ),
            "window_observed_tie_steps": audit.get("window_observed_tie_steps"),
            "window_observed_decrease_steps": audit.get(
                "window_observed_decrease_steps"
            ),
            "window_strict_progression_pass": audit.get(
                "window_strict_progression_pass"
            ),
            "quantization_aware_fallback_used": audit.get(
                "quantization_aware_fallback_used", False
            ),
            "fallback_raw_retained_bins": audit.get(
                "fallback_raw_retained_bins"
            ),
            "fallback_quantization_blocks": audit.get(
                "fallback_quantization_blocks"
            ),
            "fallback_raw_tie_steps": audit.get("fallback_raw_tie_steps"),
            "fallback_raw_decrease_steps": audit.get(
                "fallback_raw_decrease_steps"
            ),
            "fallback_pava_merged_bins": audit.get(
                "fallback_pava_merged_bins"
            ),
            **resolution,
        }
        if audit["region_supported"]:
            fit_summary, draws = fit_student_t_line(
                selected,
                sampler=sampler_config,
                seed_offset=curve_seed_offset * 100 + replicate,
            )
            window_row.update(fit_summary)
            if fit_summary["sampler_diagnostics_pass"]:
                draws.insert(0, "selection_replicate", replicate)
                draws["window_start_eta_V"] = audit["window_start_eta_V"]
                draws["window_end_eta_V"] = audit["window_end_eta_V"]
                draw_frames.append(draws)
                selected = selected.copy()
                selected.insert(0, "selection_replicate", replicate)
                point_frames.append(selected)
        window_rows.append(window_row)
    windows = pd.DataFrame(window_rows)
    selected_count = int(windows["region_supported"].sum())
    sampler_count = int(
        windows.get("sampler_diagnostics_pass", pd.Series(False, index=windows.index))
        .fillna(False)
        .sum()
    )
    selection_fraction = selected_count / formal_config.selection_replicates
    sampler_fraction = sampler_count / max(selected_count, 1)
    all_draws = pd.concat(draw_frames, ignore_index=True) if draw_frames else pd.DataFrame()
    rng = np.random.default_rng(formal_config.seed + curve_seed_offset * 65537)
    if len(all_draws):
        successful_replicates = sorted(all_draws["selection_replicate"].unique())
        per_replicate = int(
            math.ceil(formal_config.pooled_draws_per_curve / len(successful_replicates))
        )
        pooled_parts = []
        for replicate in successful_replicates:
            available = all_draws.loc[all_draws["selection_replicate"].eq(replicate)]
            take = rng.choice(len(available), size=per_replicate, replace=True)
            pooled_parts.append(available.iloc[take])
        pooled = pd.concat(pooled_parts, ignore_index=True).iloc[
            : formal_config.pooled_draws_per_curve
        ].copy()
        pooled.insert(0, "mixture_draw", np.arange(len(pooled), dtype=int))
        slopes = pooled["slope_mV_dec"].to_numpy(dtype=float)
        low, high = _hdi(slopes)
        positive_probability = float(np.mean(slopes > 0))
    else:
        pooled = pd.DataFrame()
        slopes = np.array([], dtype=float)
        low = high = positive_probability = np.nan
    structurally_eligible = bool(
        selection_fraction >= formal_config.minimum_selection_success_fraction
        and sampler_fraction >= formal_config.minimum_sampler_success_fraction
        and len(slopes) == formal_config.pooled_draws_per_curve
        and positive_probability >= formal_config.minimum_positive_probability
    )
    summary = {
        "policy_id": policy_id,
        "target_name": target_name,
        "target_role": target_role,
        "target_structurally_eligible": structurally_eligible,
        "target_eligible": False,
        "formal_target_approved": False,
        "ppc_status": "pending_named_human_review" if structurally_eligible else "not_applicable_unsupported",
        "selection_replicates": formal_config.selection_replicates,
        "selection_success_count": selected_count,
        "selection_success_fraction": selection_fraction,
        "sampler_success_count": sampler_count,
        "sampler_success_fraction_given_selection": sampler_fraction,
        "posterior_target_draw_count": int(len(slopes)),
        "posterior_target_median_mV_dec": float(np.median(slopes)) if len(slopes) else np.nan,
        "posterior_target_mean_mV_dec": float(np.mean(slopes)) if len(slopes) else np.nan,
        "posterior_target_hdi_low_mV_dec": low,
        "posterior_target_hdi_high_mV_dec": high,
        "posterior_target_positive_probability": positive_probability,
        "posterior_fraction_above_500_mV_dec": float(np.mean(slopes > 500)) if len(slopes) else np.nan,
        "posterior_has_hard_upper_bound": False,
        "window_start_eta_median_V": float(windows["window_start_eta_V"].median()),
        "window_start_eta_low_V": float(windows["window_start_eta_V"].quantile(0.025)),
        "window_start_eta_high_V": float(windows["window_start_eta_V"].quantile(0.975)),
        "window_end_eta_median_V": float(windows["window_end_eta_V"].median()),
        "window_end_eta_low_V": float(windows["window_end_eta_V"].quantile(0.025)),
        "window_end_eta_high_V": float(windows["window_end_eta_V"].quantile(0.975)),
        "quadratic_fallback_used": False,
        "exact_level_collapse_used": bool(
            windows.get(
                "quantization_aware_fallback_used",
                pd.Series(False, index=windows.index),
            )
            .fillna(False)
            .any()
        ),
        "quantization_aware_fallback_used": bool(
            windows.get(
                "quantization_aware_fallback_used",
                pd.Series(False, index=windows.index),
            )
            .fillna(False)
            .any()
        ),
        "selected_model_fallback_used": False,
        "selection_uncertainty_propagated": True,
        "measurement_uncertainty_propagated": True,
        "selection_used_slope_magnitude": False,
        "selection_used_literature_slope": False,
        "selection_used_ml_performance": False,
        "no_interpolation": True,
        "no_extrapolation": True,
        **resolution,
    }
    if "window_strict_progression_pass" in windows:
        supported_windows = windows.loc[windows["region_supported"]].copy()
        summary.update(
            {
                "current_progression_rule": (
                    supported_windows["current_progression_rule"].dropna().iloc[0]
                    if len(supported_windows)
                    and supported_windows["current_progression_rule"].notna().any()
                    else None
                ),
                "progression_gate_uses_unperturbed_coordinates": bool(
                    supported_windows[
                        "progression_gate_uses_unperturbed_coordinates"
                    ].fillna(False).all()
                )
                if len(supported_windows)
                else True,
                "selected_window_max_observed_tie_steps": int(
                    pd.to_numeric(
                        supported_windows["window_observed_tie_steps"],
                        errors="coerce",
                    ).fillna(0).max()
                )
                if len(supported_windows)
                else 0,
                "selected_window_max_observed_decrease_steps": int(
                    pd.to_numeric(
                        supported_windows["window_observed_decrease_steps"],
                        errors="coerce",
                    ).fillna(0).max()
                )
                if len(supported_windows)
                else 0,
                "all_selected_windows_strictly_increasing": bool(
                    supported_windows["window_strict_progression_pass"]
                    .fillna(False)
                    .all()
                )
                if len(supported_windows)
                else True,
            }
        )
    points_used = pd.concat(point_frames, ignore_index=True) if point_frames else pd.DataFrame()
    return summary, windows, pooled, points_used


def make_synthetic(
    scenario: str, *, true_slope: float | None, seed: int, record: int
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 48
    x = np.linspace(-1.2, 1.2, n)
    if true_slope is None:
        eta = np.linspace(0.15, 0.46, n)
        logj = -0.8 + rng.normal(0, 0.015, n)
    else:
        logj = x.copy()
        eta = 0.19 + true_slope / 1000.0 * (x - x.min())
        eta += rng.normal(0, 0.0025, n)
        if scenario == "floor_90":
            floor_eta = np.linspace(0.15, 0.19, 10)
            eta = np.concatenate([floor_eta, eta])
            logj = np.concatenate([np.repeat(logj.min(), 10), logj])
        elif scenario == "rounded_150":
            logj = np.round(logj / 0.05) * 0.05
        elif scenario == "irregular_100":
            keep = np.sort(rng.choice(np.arange(n), size=32, replace=False))
            eta, logj = eta[keep], logj[keep]
        elif scenario == "outlier_120":
            eta[rng.integers(8, n - 8)] += 0.035
        elif scenario == "late_plateau_120":
            eta[x > 0.55] += 0.08 * np.square(x[x > 0.55] - 0.55)
        elif scenario == "two_regime_80":
            eta = 0.19 + 0.080 * (x - x.min())
            mask = x > 0.25
            eta[mask] += 0.10 * (x[mask] - 0.25)
            eta += rng.normal(0, 0.0025, n)
    order = np.argsort(eta, kind="mergesort")
    eta, logj = np.asarray(eta)[order], np.asarray(logj)[order]
    return pd.DataFrame(
        {
            "curve_id": f"synthetic_{record:04d}",
            "sample_record": record,
            "potential_bin_index": np.arange(len(eta), dtype=int),
            "potential_V": eta + OER_EQUILIBRIUM_POTENTIAL_V_RHE,
            "relative_potential_V": eta - eta.min(),
            "log10_current": logj,
        }
    )


def run_calibration(
    *,
    region_config: RegionConfig,
    formal_config: FormalConfig,
    sampler_config: SamplerConfig,
    calibration_config: CalibrationConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    scenarios: list[tuple[str, float | None]] = [
        ("clean_60", 60.0),
        ("clean_150", 150.0),
        ("clean_300", 300.0),
        ("floor_90", 90.0),
        ("rounded_150", 150.0),
        ("irregular_100", 100.0),
        ("outlier_120", 120.0),
        ("late_plateau_120", 120.0),
        ("two_regime_80", 80.0),
        ("unsupported_platform", None),
    ]
    rows = []
    record = 0
    for scenario, truth in scenarios:
        for replicate in range(calibration_config.replicates_per_scenario):
            record += 1
            points = make_synthetic(
                scenario,
                true_slope=truth,
                seed=formal_config.seed + record * 17,
                record=record,
            )
            summary, _, _, _ = fit_curve_window_mixture(
                points,
                region_config=region_config,
                formal_config=formal_config,
                sampler_config=sampler_config,
                curve_seed_offset=5000 + record,
            )
            estimate = summary["posterior_target_median_mV_dec"]
            supported = bool(summary["target_structurally_eligible"])
            row = {
                "scenario": scenario,
                "simulation_replicate": replicate,
                "true_slope_mV_dec": truth,
                "expected_supported": truth is not None,
                "target_structurally_eligible": supported,
                **summary,
            }
            if truth is not None and np.isfinite(estimate):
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
            rows.append(row)
    frame = pd.DataFrame(rows)
    supported_truth = frame.loc[frame["expected_supported"]].copy()
    unsupported_truth = frame.loc[~frame["expected_supported"]].copy()
    eligible_supported = supported_truth.loc[
        supported_truth["target_structurally_eligible"]
    ]
    scenario_errors = (
        eligible_supported.groupby("scenario")["absolute_relative_error"].median()
        if len(eligible_supported)
        else pd.Series(dtype=float)
    )
    metrics = {
        "calibration_version": CALIBRATION_VERSION,
        "supported_selection_rate": float(
            supported_truth["target_structurally_eligible"].mean()
        ),
        "median_absolute_relative_error": float(
            eligible_supported["absolute_relative_error"].median()
        ),
        "interval_coverage": float(eligible_supported["interval_contains_truth"].mean()),
        "false_extreme_rate": float(eligible_supported["false_extreme_above_500"].mean()),
        "unsupported_false_positive_rate": float(
            unsupported_truth["target_structurally_eligible"].mean()
        ),
        "maximum_scenario_median_relative_error": float(scenario_errors.max()),
        "scenario_median_relative_errors": scenario_errors.to_dict(),
        "thresholds": asdict(calibration_config),
    }
    metrics["calibration_pass"] = bool(
        metrics["supported_selection_rate"]
        >= calibration_config.minimum_supported_selection_rate
        and metrics["median_absolute_relative_error"]
        <= calibration_config.maximum_median_absolute_relative_error
        and metrics["interval_coverage"] >= calibration_config.minimum_interval_coverage
        and metrics["false_extreme_rate"] <= calibration_config.maximum_false_extreme_rate
        and metrics["unsupported_false_positive_rate"]
        <= calibration_config.maximum_unsupported_false_positive_rate
        and metrics["maximum_scenario_median_relative_error"]
        <= calibration_config.maximum_per_scenario_relative_error
    )
    return frame, metrics


def plot_regional_ppc(
    points: pd.DataFrame,
    summary: dict[str, Any],
    pooled: pd.DataFrame,
    output: Path,
    *,
    selected_points: pd.DataFrame | None = None,
) -> None:
    eta = points["potential_V"].to_numpy(dtype=float) - 1.23
    logj = points["log10_current"].to_numpy(dtype=float)
    retained = eta >= 0.15 - 1e-12
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.scatter(logj[~retained], eta[~retained], s=13, color="#bbbbbb", alpha=0.45, label="eta < 0.15 V")
    ax.scatter(logj[retained], eta[retained], s=18, color="#555555", alpha=0.75, label="eligible observed bins")
    strict_progression = bool(
        summary.get("current_progression_rule")
        or "contiguous_increase" in str(summary.get("policy_id", ""))
    )
    if strict_progression:
        observed_order = points.assign(_eta=eta).sort_values(
            ["potential_V", "potential_bin_index"], kind="mergesort"
        )
        observed_order = observed_order.loc[
            observed_order["_eta"] >= 0.15 - 1e-12
        ]
        observed_x = observed_order["log10_current"].to_numpy(dtype=float)
        boundary = np.r_[False, np.diff(observed_x) <= 0.0]
        if boundary.any():
            ax.scatter(
                observed_order.loc[boundary, "log10_current"],
                observed_order.loc[boundary, "_eta"],
                s=22,
                marker="x",
                color="#B64342",
                linewidths=1.0,
                label="observed tie/decrease boundary",
                zorder=4,
            )
    if len(pooled):
        grid = np.linspace(np.nanmin(logj[retained]), np.nanmax(logj[retained]), 180)
        take = np.linspace(0, len(pooled) - 1, min(1200, len(pooled)), dtype=int)
        sampled = pooled.iloc[take]
        prediction = (
            sampled["intercept_eta_V"].to_numpy()[:, None]
            + sampled["slope_mV_dec"].to_numpy()[:, None] / 1000.0
            * (grid[None, :] - sampled["log_current_center_dec"].to_numpy()[:, None])
        )
        prediction_median = np.median(prediction, axis=0)
        within_median_window = (
            (prediction_median >= summary["window_start_eta_median_V"])
            & (prediction_median <= summary["window_end_eta_median_V"])
        )
        supported_grid = grid[within_median_window]
        supported_prediction = prediction[:, within_median_window]
        ax.fill_between(
            supported_grid,
            np.quantile(supported_prediction, 0.025, axis=0),
            np.quantile(supported_prediction, 0.975, axis=0),
            color="#3B82F6",
            alpha=0.20,
            label="95% parameter + window mixture (selected support)",
        )
        ax.plot(
            supported_grid,
            np.median(supported_prediction, axis=0),
            color="#1D4ED8",
            lw=2,
            label="posterior median (selected support)",
        )
        if selected_points is not None and len(selected_points):
            representatives = []
            for replicate, group in selected_points.groupby("selection_replicate"):
                representatives.append(
                    (
                        abs(float(group["eta_V"].min()) - summary["window_start_eta_median_V"])
                        + abs(float(group["eta_V"].max()) - summary["window_end_eta_median_V"]),
                        int(replicate),
                    )
                )
            representative = min(representatives)[1]
            display_points = selected_points.loc[
                selected_points["selection_replicate"].eq(representative)
            ]
            display_x = display_points.get(
                "observed_log10_current", display_points["log10_current"]
            ).to_numpy(dtype=float)
            display_eta = display_points.get(
                "observed_eta_V", display_points["eta_V"]
            ).to_numpy(dtype=float)
        else:
            selected_observed = retained & (
                eta >= summary["window_start_eta_median_V"]
            ) & (eta <= summary["window_end_eta_median_V"])
            display_x = logj[selected_observed]
            display_eta = eta[selected_observed]
        ax.scatter(
            display_x,
            display_eta,
            s=27,
            facecolors="none",
            edgecolors="#0F4D92",
            linewidths=1.1,
            label="median selected-window bins",
        )
        ax.axhspan(
            summary["window_start_eta_low_V"],
            summary["window_start_eta_high_V"],
            color="#10B981",
            alpha=0.10,
        )
        ax.axhspan(
            summary["window_end_eta_low_V"],
            summary["window_end_eta_high_V"],
            color="#F59E0B",
            alpha=0.10,
        )
    ax.axhline(0.15, color="#991B1B", ls="--", lw=1.2, label="eta minimum = 0.15 V")
    record = int(points["sample_record"].iloc[0])
    curve = str(points["curve_id"].iloc[0])
    if bool(summary.get("quantization_aware_fallback_used", False)):
        method_title = "quantization-aware PAVA Bayesian local-line fallback"
    elif strict_progression:
        method_title = "contiguous-increase Bayesian local slope"
    else:
        method_title = "first-supported Bayesian local slope"
    title = f"Record {record:03d} | {curve} | {method_title}"
    ax.set_title(title)
    ax.set_xlabel("log10(current; source axis units)")
    ax.set_ylabel("OER overpotential eta (V)")
    if summary["target_structurally_eligible"]:
        annotation = (
            f"b = {summary['posterior_target_median_mV_dec']:.1f} "
            f"[{summary['posterior_target_hdi_low_mV_dec']:.1f}, "
            f"{summary['posterior_target_hdi_high_mV_dec']:.1f}] mV dec$^{{-1}}$\n"
            f"window support = {summary['selection_success_fraction']:.2f}; human PPC pending"
        )
    else:
        annotation = (
            f"unsupported: window support = {summary['selection_success_fraction']:.2f}\n"
            "no ML target assigned"
        )
    ax.text(0.02, 0.98, annotation, transform=ax.transAxes, va="top", fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.9})
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.png")
    fig.savefig(temporary, dpi=170)
    plt.close(fig)
    temporary.replace(output)


def write_readme(output: Path, qa: dict[str, Any]) -> None:
    output.joinpath("README.md").write_text(
        f"""# Formal first-supported Bayesian apparent Tafel target

- Policy: `{POLICY_ID}`
- Target: `{TARGET_NAME}`
- Synthetic calibration: {'PASS' if qa['calibration_pass'] else 'FAIL'}
- Source records: {qa.get('record_count', 0)}
- Structurally eligible before human PPC: {qa.get('structurally_eligible_count', 0)}
- Named human PPC approvals: 0 (pending)

Every record uses the same robust Bayesian local-linear estimand. The search
begins at eta = 0.15 V and chooses the earliest supported region. Quadratic,
exact-level-collapse, selected-model, extreme-value clipping, and record-specific
fallbacks are forbidden. Axis-resolution perturbations rerun selection and the
equal-weight posterior mixture propagates both coordinate and window-selection
uncertainty.

`target_structurally_eligible` records receive a calibrated numerical target,
but `target_eligible` remains false until the corresponding new regional PPC is
approved by a named human reviewer. Unsupported records remain NA; they are not
forced into the ML cohort.
""",
        encoding="utf-8",
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/20260721_112453"))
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
    region = RegionConfig()
    formal = FormalConfig(
        selection_replicates=6 if args.smoke else 16,
        pooled_draws_per_curve=1200 if args.smoke else 8000,
        seed=args.seed,
    )
    sampler = SamplerConfig(
        draws_per_chain=140 if args.smoke else 300,
        tune_per_chain=100 if args.smoke else 220,
        chains=2 if args.smoke else 4,
        seed=args.seed + 20000,
    )
    calibration = CalibrationConfig(replicates_per_scenario=2 if args.smoke else 8)
    _write_json(
        output / "run_status.json",
        {"status": "running", "created_at_utc": utc_now(), "policy_id": POLICY_ID},
    )
    _write_json(
        output / "run_config.json",
        {
            "policy_id": POLICY_ID,
            "target_name": TARGET_NAME,
            "region_config": asdict(region),
            "formal_config": asdict(formal),
            "sampler_config": asdict(sampler),
            "calibration_config": asdict(calibration),
            "fallback_policy": "none; unsupported remains NA",
            "common_estimand": "robust_bayesian_local_linear_eta_vs_log10_current",
            "window_uncertainty": "equal_weight_mixture_across_interval_perturbed_selections",
            "hard_slope_upper_bound": None,
        },
    )
    calibration_rows, calibration_qa = run_calibration(
        region_config=region,
        formal_config=formal,
        sampler_config=sampler,
        calibration_config=calibration,
    )
    _write_csv(output / "calibration_results.csv", calibration_rows)
    _write_json(output / "calibration_qa.json", calibration_qa)
    if not calibration_qa["calibration_pass"]:
        qa = {**calibration_qa, "record_count": 0, "structurally_eligible_count": 0}
        _write_json(output / "qa.json", qa)
        write_readme(output, qa)
        _write_json(
            output / "run_status.json",
            {"status": "blocked_by_calibration", "completed_at_utc": utc_now(), **qa},
        )
        return 1
    if args.calibration_only:
        qa = {**calibration_qa, "record_count": 0, "structurally_eligible_count": 0}
        _write_json(output / "qa.json", qa)
        write_readme(output, qa)
        _write_json(
            output / "run_status.json",
            {"status": "calibration_complete", "completed_at_utc": utc_now(), **qa},
        )
        return 0

    points, _, source_hashes = load_source_points(args.run_dir)
    _write_json(output / "source_hashes.json", source_hashes)
    if args.records:
        requested = {int(value.strip()) for value in args.records.split(",") if value.strip()}
        points = points.loc[points["sample_record"].isin(requested)].copy()
    summaries = []
    windows_all = []
    draws_all = []
    points_all = []
    review_rows = []
    grouped = list(points.groupby("curve_id", sort=False))
    grouped.sort(key=lambda item: int(item[1]["sample_record"].iloc[0]))
    for index, (curve, curve_points) in enumerate(grouped, start=1):
        record = int(curve_points["sample_record"].iloc[0])
        summary, windows, pooled, selected_points = fit_curve_window_mixture(
            curve_points,
            region_config=region,
            formal_config=formal,
            sampler_config=sampler,
            curve_seed_offset=record,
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
        image_name = f"record_{record:03d}__curve_{curve}__first_supported_regional_ppc.png"
        image_path = output / "ppc" / image_name
        plot_regional_ppc(curve_points, summary, pooled, image_path)
        review_rows.append(
            {
                "sample_record": record,
                "curve_id": str(curve),
                "target_name": TARGET_NAME,
                "target_structurally_eligible": summary["target_structurally_eligible"],
                "ppc_image": f"ppc/{image_name}",
                "ppc_sha256": sha256_file(image_path),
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
    draws_frame = pd.concat(draws_all, ignore_index=True) if draws_all else pd.DataFrame()
    points_frame = pd.concat(points_all, ignore_index=True) if points_all else pd.DataFrame()
    review_frame = pd.DataFrame(review_rows).sort_values("sample_record")
    _write_csv(output / "target_summary.csv", summary_frame)
    _write_gzip_csv(output / "window_selection_replicates.csv.gz", windows_frame)
    _write_gzip_csv(output / "posterior_target_draws.csv.gz", draws_frame)
    _write_gzip_csv(output / "selected_region_points.csv.gz", points_frame)
    _write_csv(output / "ppc_review.csv", review_frame)
    eligible = int(summary_frame["target_structurally_eligible"].sum())
    finite = pd.to_numeric(summary_frame["posterior_target_median_mV_dec"], errors="coerce")
    qa = {
        **calibration_qa,
        "policy_id": POLICY_ID,
        "target_name": TARGET_NAME,
        "record_count": int(len(summary_frame)),
        "structurally_eligible_count": eligible,
        "named_human_ppc_approved_count": 0,
        "formal_ml_eligible_count": 0,
        "posterior_median_min_mV_dec": float(finite.min()),
        "posterior_median_median_mV_dec": float(finite.median()),
        "posterior_median_max_mV_dec": float(finite.max()),
        "posterior_median_above_500_count": int((finite > 500).sum()),
        "all_records_use_common_estimand": True,
        "all_fallbacks_forbidden": True,
        "window_selection_uncertainty_propagated": True,
        "human_ppc_review_required": True,
        "formal_evaluation_ready": False,
        "structural_qa_pass": bool(
            len(summary_frame) == len(grouped)
            and summary_frame["curve_id"].nunique() == len(grouped)
            and len(review_frame) == len(grouped)
            and len(list((output / "ppc").glob("*.png"))) == len(grouped)
        ),
    }
    _write_json(output / "qa.json", qa)
    write_readme(output, qa)
    _write_json(
        output / "run_status.json",
        {"status": "complete_pending_human_ppc", "completed_at_utc": utc_now(), **qa},
    )
    return 0 if qa["structural_qa_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
