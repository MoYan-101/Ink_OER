#!/usr/bin/env python3
"""Build transparent analogues of Figure 3 in Antipin & Risch (2021).

The canonical refitting workflow deliberately keeps potential-dependent curves out
of the scalar-label table.  This analysis therefore produces three distinct
views rather than silently mixing incompatible grains:

1. a review-oriented Figure 3 analogue for the 58 sample-level scalar candidates;
2. an NC-style 0--200 mV/dec sensitivity view of the same candidate cohort;
3. a method-compatible point-fit sensitivity using the paper equation on curves;
4. a separate forest/dumbbell plot for potential-dependent two-regime curves.

This file is intentionally outside ``src/tafel_refit`` so adding the derived
analysis does not alter the frozen workflow hash of the canonical run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats


BLUE = "#2F6B85"
ORANGE = "#D97941"
INK = "#222222"
MID_GREY = "#777777"
LIGHT_GREY = "#D8D8D8"
GRID_GREY = "#E9E9E9"
CARDINAL_GREY = "#777777"

CARDINAL_VALUES = (40.0, 60.0, 120.0)
DEFAULT_RUN_DIR = Path(__file__).resolve().parents[1] / "outputs" / "20260714_040837"


@dataclass(frozen=True)
class DistributionBands:
    grid: np.ndarray
    existing_cdf: np.ndarray
    refit_cdf: np.ndarray
    existing_cdf_low: np.ndarray
    existing_cdf_high: np.ndarray
    refit_cdf_low: np.ndarray
    refit_cdf_high: np.ndarray
    existing_density: np.ndarray
    refit_density: np.ndarray
    existing_density_low: np.ndarray
    existing_density_high: np.ndarray
    refit_density_low: np.ndarray
    refit_density_high: np.ndarray
    bandwidth_mV_dec: float


def _finite(values: pd.Series | np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=float)[np.isfinite(np.asarray(values, dtype=float))]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _bool_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.astype(str).str.lower().isin({"true", "1", "yes"})


def _regime(value: float) -> str:
    """Reproduce the active KNN hard-regime rule for audit columns."""
    if not np.isfinite(value):
        return "unknown"
    if value > 122.0:
        return "high_gt120"
    anchors = np.asarray(CARDINAL_VALUES)
    labels = np.asarray(["low_40_60", "low_40_60", "120_like"])
    return str(labels[int(np.argmin(np.abs(anchors - value)))])


def _configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Helvetica",
                "Helvetica Neue",
                "Arial",
                "DejaVu Sans",
            ],
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": GRID_GREY,
            "grid.linewidth": 0.7,
            "grid.alpha": 0.8,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "svg.hashsalt": "tafel-refit-figure3-analog-v1",
        }
    )


def load_reviewed_candidates(run_dir: Path) -> pd.DataFrame:
    path = run_dir / "csv" / "data_ink_with_refit_candidates.csv"
    frame = pd.read_csv(path)
    frame = frame.loc[
        np.isfinite(frame["y_tafel_slope_mV_dec"])
        & np.isfinite(frame["refit_candidate_mV_dec"])
    ].copy()
    frame = frame.rename(
        columns={
            "y_tafel_slope_mV_dec": "existing_label_mV_dec",
            "refit_candidate_mV_dec": "model_selected_refit_mV_dec",
            "refit_candidate_ci_low_mV_dec": "refit_ci_low_mV_dec",
            "refit_candidate_ci_high_mV_dec": "refit_ci_high_mV_dec",
        }
    )
    frame["existing_regime"] = frame["existing_label_mV_dec"].map(_regime)
    frame["regime_changed"] = (
        frame["existing_regime"].astype(str)
        != frame["refit_candidate_regime"].astype(str)
    )
    frame["relative_absolute_error"] = (
        (frame["model_selected_refit_mV_dec"] - frame["existing_label_mV_dec"])
        .abs()
        .div(frame["existing_label_mV_dec"].abs())
    )
    keep = [
        "sample_record",
        "publication_id",
        "doi",
        "paper_name",
        "source_year",
        "tafel_slope_source",
        "curve_ids",
        "existing_label_mV_dec",
        "model_selected_refit_mV_dec",
        "refit_ci_low_mV_dec",
        "refit_ci_high_mV_dec",
        "existing_regime",
        "refit_candidate_regime",
        "regime_changed",
        "relative_absolute_error",
        "refit_candidate_status",
    ]
    return frame.loc[:, keep].sort_values("sample_record").reset_index(drop=True)


def load_paper_pointfit_pairs(run_dir: Path) -> pd.DataFrame:
    path = run_dir / "csv" / "curve_fit_summary.csv"
    frame = pd.read_csv(path)
    success = frame["fit_status"].eq("success") & _bool_series(
        frame["paper_exact_fit_success"]
    )
    frame = frame.loc[success].copy()
    frame = frame.loc[
        np.isfinite(frame["existing_tafel_slope_mV_dec"])
        & np.isfinite(frame["paper_exact_raw_points_slope_mV_dec"])
    ].copy()
    frame = frame.rename(
        columns={
            "existing_tafel_slope_mV_dec": "existing_label_mV_dec",
            "paper_exact_raw_points_slope_mV_dec": "paper_equation_pointfit_mV_dec",
        }
    )
    keep = [
        "curve_id",
        "sample_record",
        "curve_variant",
        "sheet_name",
        "tafel_slope_source",
        "publication_id",
        "doi",
        "existing_label_mV_dec",
        "paper_equation_pointfit_mV_dec",
        "selected_model",
        "potential_dependent_supported",
        "label_eligible",
    ]
    return frame.loc[:, keep].sort_values(["sample_record", "curve_id"]).reset_index(
        drop=True
    )


def load_dual_regime_curves(run_dir: Path) -> pd.DataFrame:
    path = run_dir / "csv" / "curve_fit_summary.csv"
    frame = pd.read_csv(path)
    frame = frame.loc[
        frame["fit_status"].eq("success")
        & _bool_series(frame["potential_dependent_supported"])
    ].copy()
    frame["high_to_low_ratio"] = (
        frame["slope_high_point_mV_dec"] / frame["slope_low_point_mV_dec"]
    )
    frame["slope_direction"] = np.where(
        frame["slope_high_point_mV_dec"] > frame["slope_low_point_mV_dec"],
        "high-potential slope larger",
        "high-potential slope smaller",
    )
    keep = [
        "curve_id",
        "sample_record",
        "tafel_slope_source",
        "publication_id",
        "doi",
        "existing_tafel_slope_mV_dec",
        "selected_model",
        "slope_low_point_mV_dec",
        "slope_low_ci_low_mV_dec",
        "slope_low_ci_high_mV_dec",
        "slope_high_point_mV_dec",
        "slope_high_ci_low_mV_dec",
        "slope_high_ci_high_mV_dec",
        "change_potential_relative_V",
        "conditional_slope_change_probability",
        "high_to_low_ratio",
        "slope_direction",
    ]
    return frame.loc[:, keep].sort_values("high_to_low_ratio").reset_index(drop=True)


def _lin_ccc(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    vx = np.var(x, ddof=1)
    vy = np.var(y, ddof=1)
    covariance = np.cov(x, y, ddof=1)[0, 1]
    denominator = vx + vy + (np.mean(x) - np.mean(y)) ** 2
    if denominator <= 0:
        return float("nan")
    return float(2.0 * covariance / denominator)


def _wilson_interval(successes: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    p = successes / n
    denominator = 1.0 + z**2 / n
    center = (p + z**2 / (2.0 * n)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / n + z**2 / (4.0 * n**2)) / denominator
    return center - half, center + half


def candidate_metrics(
    frame: pd.DataFrame, *, repetitions: int, seed: int
) -> dict[str, Any]:
    x = frame["existing_label_mV_dec"].to_numpy(float)
    y = frame["model_selected_refit_mV_dec"].to_numpy(float)
    delta = y - x
    n = len(frame)
    rng = np.random.default_rng(seed)

    bootstrap = {
        "pearson_r": np.empty(repetitions),
        "spearman_rho": np.empty(repetitions),
        "lin_ccc": np.empty(repetitions),
        "median_signed_difference_mV_dec": np.empty(repetitions),
        "median_absolute_error_mV_dec": np.empty(repetitions),
        "mean_absolute_error_mV_dec": np.empty(repetitions),
        "rmse_mV_dec": np.empty(repetitions),
    }
    for index in range(repetitions):
        selected = rng.integers(0, n, size=n)
        xb = x[selected]
        yb = y[selected]
        db = yb - xb
        bootstrap["pearson_r"][index] = stats.pearsonr(xb, yb).statistic
        bootstrap["spearman_rho"][index] = stats.spearmanr(xb, yb).statistic
        bootstrap["lin_ccc"][index] = _lin_ccc(xb, yb)
        bootstrap["median_signed_difference_mV_dec"][index] = np.median(db)
        bootstrap["median_absolute_error_mV_dec"][index] = np.median(np.abs(db))
        bootstrap["mean_absolute_error_mV_dec"][index] = np.mean(np.abs(db))
        bootstrap["rmse_mV_dec"][index] = np.sqrt(np.mean(db**2))

    point = {
        "pearson_r": float(stats.pearsonr(x, y).statistic),
        "spearman_rho": float(stats.spearmanr(x, y).statistic),
        "lin_ccc": _lin_ccc(x, y),
        "median_signed_difference_mV_dec": float(np.median(delta)),
        "median_absolute_error_mV_dec": float(np.median(np.abs(delta))),
        "mean_absolute_error_mV_dec": float(np.mean(np.abs(delta))),
        "rmse_mV_dec": float(np.sqrt(np.mean(delta**2))),
    }
    intervals = {
        name: [
            float(np.nanpercentile(values, 2.5)),
            float(np.nanpercentile(values, 97.5)),
        ]
        for name, values in bootstrap.items()
    }

    within_10 = int((frame["relative_absolute_error"] <= 0.10).sum())
    within_20 = int((frame["relative_absolute_error"] <= 0.20).sum())
    changed = int(frame["regime_changed"].sum())
    changed_ci = _wilson_interval(changed, n)
    return {
        "grain": "sample",
        "n_pairs": n,
        "point_estimates": point,
        "paired_sample_bootstrap_95_percent_intervals": intervals,
        "bootstrap_repetitions": repetitions,
        "bootstrap_seed": seed,
        "within_fixed_relative_error_bands": {
            "within_10_percent_count": within_10,
            "within_10_percent_fraction": within_10 / n,
            "within_20_percent_count": within_20,
            "within_20_percent_fraction": within_20 / n,
        },
        "regime_changes": {
            "count": changed,
            "fraction": changed / n,
            "wilson_95_percent_interval": [float(changed_ci[0]), float(changed_ci[1])],
        },
        "source_counts": {
            str(key): int(value)
            for key, value in frame["tafel_slope_source"].value_counts().items()
        },
        "existing_label_median_mV_dec": float(np.median(x)),
        "refit_candidate_median_mV_dec": float(np.median(y)),
    }


def _empirical_cdf(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    ordered = np.sort(np.asarray(values, dtype=float))
    return np.searchsorted(ordered, grid, side="right") / ordered.size


def _robust_common_bandwidth(x: np.ndarray, y: np.ndarray) -> float:
    pooled = np.concatenate([x, y])
    standard_deviation = float(np.std(pooled, ddof=1))
    iqr_scale = float((np.percentile(pooled, 75) - np.percentile(pooled, 25)) / 1.34)
    robust_scale = min(standard_deviation, iqr_scale)
    if not np.isfinite(robust_scale) or robust_scale <= 0:
        robust_scale = max(standard_deviation, 1.0)
    # The pooled values estimate one common scale, while each density is based
    # on one paired column.  Using the per-column n avoids treating x and y as
    # 2n independent observations merely because they share a bandwidth.
    effective_n = min(len(x), len(y))
    return float(0.9 * robust_scale * effective_n ** (-1.0 / 5.0))


def _fixed_bandwidth_kernel_matrix(
    values: np.ndarray, grid: np.ndarray, bandwidth: float
) -> np.ndarray:
    z = (grid[None, :] - values[:, None]) / bandwidth
    return np.exp(-0.5 * z**2) / (bandwidth * math.sqrt(2.0 * math.pi))


def paired_distribution_bands(
    x: np.ndarray,
    y: np.ndarray,
    *,
    grid: np.ndarray,
    repetitions: int,
    seed: int,
) -> DistributionBands:
    n = len(x)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n, np.full(n, 1.0 / n), size=repetitions).astype(float)

    x_indicator = (x[:, None] <= grid[None, :]).astype(float)
    y_indicator = (y[:, None] <= grid[None, :]).astype(float)
    x_cdf_boot = weights @ x_indicator / n
    y_cdf_boot = weights @ y_indicator / n

    bandwidth = _robust_common_bandwidth(x, y)
    x_kernel = _fixed_bandwidth_kernel_matrix(x, grid, bandwidth)
    y_kernel = _fixed_bandwidth_kernel_matrix(y, grid, bandwidth)
    x_density_boot = weights @ x_kernel / n
    y_density_boot = weights @ y_kernel / n

    def bounds(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.percentile(values, 2.5, axis=0),
            np.percentile(values, 97.5, axis=0),
        )

    x_cdf_low, x_cdf_high = bounds(x_cdf_boot)
    y_cdf_low, y_cdf_high = bounds(y_cdf_boot)
    x_density_low, x_density_high = bounds(x_density_boot)
    y_density_low, y_density_high = bounds(y_density_boot)
    return DistributionBands(
        grid=grid,
        existing_cdf=_empirical_cdf(x, grid),
        refit_cdf=_empirical_cdf(y, grid),
        existing_cdf_low=x_cdf_low,
        existing_cdf_high=x_cdf_high,
        refit_cdf_low=y_cdf_low,
        refit_cdf_high=y_cdf_high,
        existing_density=np.mean(x_kernel, axis=0),
        refit_density=np.mean(y_kernel, axis=0),
        existing_density_low=x_density_low,
        existing_density_high=x_density_high,
        refit_density_low=y_density_low,
        refit_density_high=y_density_high,
        bandwidth_mV_dec=bandwidth,
    )


def _add_cardinal_lines(axis: plt.Axes, *, labels: bool = False) -> None:
    for value in CARDINAL_VALUES:
        axis.axvline(
            value,
            color=CARDINAL_GREY,
            linestyle=(0, (3, 2)),
            linewidth=0.9,
            alpha=0.8,
            zorder=0,
        )
        if labels:
            axis.text(
                value,
                0.98,
                f"{int(value)}",
                transform=axis.get_xaxis_transform(),
                rotation=90,
                va="top",
                ha="right",
                color=CARDINAL_GREY,
                fontsize=8.5,
            )


def _relative_error_background(axis: plt.Axes, low: float, high: float) -> None:
    line = np.linspace(low, high, 600)
    axis.fill_between(line, 0.80 * line, 1.20 * line, color=ORANGE, alpha=0.09, zorder=0)
    axis.fill_between(line, 0.90 * line, 1.10 * line, color=ORANGE, alpha=0.15, zorder=0)
    axis.plot(line, line, color=ORANGE, linewidth=1.8, zorder=1)


def save_figure(fig: plt.Figure, output_stem: Path) -> list[Path]:
    paths = []
    for suffix in (".png", ".svg"):
        path = output_stem.with_suffix(suffix)
        options: dict[str, Any] = {}
        if suffix == ".svg":
            # Omit the generated timestamp and use a fixed SVG hash salt so
            # rerunning the same analysis yields byte-identical vector output.
            options["metadata"] = {"Date": None}
        fig.savefig(path, bbox_inches="tight", facecolor="white", **options)
        paths.append(path)
    plt.close(fig)
    return paths


def plot_reviewed_figure3(
    frame: pd.DataFrame,
    metrics: dict[str, Any],
    bands: DistributionBands,
    output_stem: Path,
) -> list[Path]:
    x = frame["existing_label_mV_dec"].to_numpy(float)
    y = frame["model_selected_refit_mV_dec"].to_numpy(float)
    y_low = frame["refit_ci_low_mV_dec"].to_numpy(float)
    y_high = frame["refit_ci_high_mV_dec"].to_numpy(float)
    max_value = max(float(np.max(x)), float(np.max(y_high)), float(np.max(y)))
    upper = max(200.0, math.ceil((max_value + 10.0) / 25.0) * 25.0)
    lower = 20.0

    fig, axes = plt.subplots(1, 3, figsize=(19.0, 6.4))
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.19, top=0.79, wspace=0.28)
    fig.suptitle(
        "Figure 3 analogue — reviewed scalar refit candidates",
        x=0.5,
        y=0.965,
        fontsize=18,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.91,
        "Same 58 eligible samples in A–C; ‘existing’ includes 37 reported and 21 reconstructed labels",
        ha="center",
        fontsize=11.5,
        color=MID_GREY,
    )

    axis = axes[0]
    _relative_error_background(axis, lower, upper)
    axis.errorbar(
        x,
        y,
        yerr=np.vstack([y - y_low, y_high - y]),
        fmt="none",
        ecolor=MID_GREY,
        elinewidth=0.8,
        capsize=1.8,
        alpha=0.38,
        zorder=2,
    )
    for source, marker, face in (
        ("reported", "o", BLUE),
        ("reconstructed", "o", "white"),
    ):
        subset = frame["tafel_slope_source"].eq(source).to_numpy()
        axis.scatter(
            x[subset],
            y[subset],
            s=34,
            marker=marker,
            facecolor=face,
            edgecolor=BLUE,
            linewidth=0.9,
            alpha=0.95,
            zorder=3,
        )
    axis.set_xlim(lower, upper)
    axis.set_ylim(lower, upper)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("Existing Tafel-slope label (mV dec$^{-1}$)")
    axis.set_ylabel("Model-selected refit candidate (mV dec$^{-1}$)")
    axis.set_title("A  Paired values + per-curve 95% bootstrap CI", loc="left")
    point = metrics["point_estimates"]
    relative = metrics["within_fixed_relative_error_bands"]
    regime = metrics["regime_changes"]
    annotation = (
        f"n = {len(frame)}\n"
        f"Pearson r = {point['pearson_r']:.2f}\n"
        f"Spearman ρ = {point['spearman_rho']:.2f}\n"
        f"median |Δ| = {point['median_absolute_error_mV_dec']:.1f}\n"
        f"within ±20%: {relative['within_20_percent_count']}/{len(frame)}\n"
        f"regime changed: {regime['count']}/{len(frame)}"
    )
    axis.text(
        0.96,
        0.96,
        annotation,
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=9.2,
        bbox={"facecolor": "white", "edgecolor": LIGHT_GREY, "alpha": 0.92, "pad": 5},
    )
    axis.legend(
        handles=[
            Line2D(
                [], [], marker="o", linestyle="none", markerfacecolor=BLUE,
                markeredgecolor=BLUE, label="Source: reported"
            ),
            Line2D(
                [], [], marker="o", linestyle="none", markerfacecolor="white",
                markeredgecolor=BLUE, label="Source: reconstructed"
            ),
            Line2D([], [], color=ORANGE, linewidth=1.8, label="Parity"),
            Patch(facecolor=ORANGE, alpha=0.15, label="Fixed ±10% / ±20% bands"),
        ],
        loc="lower right",
        fontsize=8.6,
    )

    axis = axes[1]
    axis.fill_between(
        bands.grid,
        bands.existing_cdf_low,
        bands.existing_cdf_high,
        color=BLUE,
        alpha=0.14,
        linewidth=0,
    )
    axis.fill_between(
        bands.grid,
        bands.refit_cdf_low,
        bands.refit_cdf_high,
        color=ORANGE,
        alpha=0.14,
        linewidth=0,
    )
    axis.step(
        bands.grid,
        bands.existing_cdf,
        where="post",
        color=BLUE,
        linewidth=2.0,
        label="Existing label",
    )
    axis.step(
        bands.grid,
        bands.refit_cdf,
        where="post",
        color=ORANGE,
        linewidth=2.0,
        linestyle=(0, (5, 2)),
        label="Refit candidate",
    )
    _add_cardinal_lines(axis, labels=True)
    axis.set_xlim(lower, upper)
    axis.set_ylim(0.0, 1.02)
    axis.set_xlabel("Tafel slope (mV dec$^{-1}$)")
    axis.set_ylabel("Empirical cumulative fraction")
    axis.set_title("B  Empirical CDF", loc="left")
    axis.legend(loc="lower right", fontsize=9.2)

    axis = axes[2]
    axis.fill_between(
        bands.grid,
        bands.existing_density_low,
        bands.existing_density_high,
        color=BLUE,
        alpha=0.14,
        linewidth=0,
    )
    axis.fill_between(
        bands.grid,
        bands.refit_density_low,
        bands.refit_density_high,
        color=ORANGE,
        alpha=0.14,
        linewidth=0,
    )
    axis.plot(
        bands.grid,
        bands.existing_density,
        color=BLUE,
        linewidth=2.1,
        label="Existing label",
    )
    axis.plot(
        bands.grid,
        bands.refit_density,
        color=ORANGE,
        linewidth=2.1,
        linestyle=(0, (5, 2)),
        label="Refit candidate",
    )
    ymax = float(
        max(np.max(bands.existing_density_high), np.max(bands.refit_density_high))
    )
    axis.vlines(x, 0, ymax * 0.025, color=BLUE, linewidth=0.7, alpha=0.35)
    axis.vlines(y, 0, ymax * 0.05, color=ORANGE, linewidth=0.7, alpha=0.35)
    _add_cardinal_lines(axis, labels=True)
    axis.set_xlim(lower, upper)
    axis.set_ylim(0.0, ymax * 1.06)
    axis.set_xlabel("Tafel slope (mV dec$^{-1}$)")
    axis.set_ylabel("Kernel density")
    axis.set_title(
        f"C  KDE (common absolute bandwidth = {bands.bandwidth_mV_dec:.1f} mV dec$^{{-1}}$)",
        loc="left",
    )
    axis.legend(loc="upper right", fontsize=9.2)

    fig.text(
        0.5,
        0.065,
        "A bands are fixed relative-error zones, not uncertainty intervals. B/C shading is pointwise 95% paired sample-bootstrap (10,000 resamples); B/C do not propagate each curve’s fit uncertainty. Cardinal guides: 40, 60, 120 mV dec⁻¹.",
        ha="center",
        va="center",
        fontsize=9.1,
        color=MID_GREY,
    )
    return save_figure(fig, output_stem)


def _nc_style_bootstrap(
    values: np.ndarray,
    grid: np.ndarray,
    *,
    repetitions: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cdfs = np.empty((repetitions, len(grid)))
    densities = np.empty((repetitions, len(grid)))
    for index in range(repetitions):
        sampled = rng.choice(values, size=len(values), replace=True)
        cdfs[index] = _empirical_cdf(sampled, grid)
        densities[index] = stats.gaussian_kde(sampled)(grid)
    return (
        np.std(cdfs, axis=0, ddof=1),
        np.std(densities, axis=0, ddof=1),
        _empirical_cdf(values, grid),
        stats.gaussian_kde(values)(grid),
    )


def plot_nc_style_figure3(
    frame: pd.DataFrame,
    *,
    x_column: str,
    y_column: str,
    y_label: str,
    title: str,
    subtitle: str,
    output_stem: Path,
    seed: int,
) -> tuple[list[Path], pd.DataFrame]:
    x = frame[x_column].to_numpy(float)
    y = frame[y_column].to_numpy(float)
    grid = np.linspace(0.0, 250.0, 501)
    rng = np.random.default_rng(seed)
    x_cdf_sd, x_kde_sd, x_cdf, x_kde = _nc_style_bootstrap(
        x, grid, repetitions=20, rng=rng
    )
    y_cdf_sd, y_kde_sd, y_cdf, y_kde = _nc_style_bootstrap(
        y, grid, repetitions=20, rng=rng
    )

    fig, axes = plt.subplots(1, 3, figsize=(19.0, 6.1))
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.18, top=0.78, wspace=0.28)
    fig.suptitle(title, x=0.5, y=0.96, fontsize=18, fontweight="bold")
    fig.text(0.5, 0.905, subtitle, ha="center", fontsize=10.8, color=MID_GREY)

    axis = axes[0]
    _relative_error_background(axis, 25.0, 200.0)
    axis.scatter(x, y, s=30, color=INK, alpha=0.9, edgecolor="white", linewidth=0.35)
    axis.set_xlim(25.0, 200.0)
    axis.set_ylim(25.0, 200.0)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("Existing Tafel-slope label (mV dec$^{-1}$)")
    axis.set_ylabel(y_label)
    axis.set_title(f"A  Paired values (n = {len(frame)})", loc="left")

    axis = axes[1]
    axis.fill_between(
        grid,
        np.clip(x_cdf - x_cdf_sd, 0, 1),
        np.clip(x_cdf + x_cdf_sd, 0, 1),
        color=BLUE,
        alpha=0.16,
        linewidth=0,
    )
    axis.fill_between(
        grid,
        np.clip(y_cdf - y_cdf_sd, 0, 1),
        np.clip(y_cdf + y_cdf_sd, 0, 1),
        color=ORANGE,
        alpha=0.16,
        linewidth=0,
    )
    axis.step(grid, x_cdf, where="post", color=BLUE, linewidth=2.1, label="Existing label")
    axis.step(
        grid,
        y_cdf,
        where="post",
        color=ORANGE,
        linewidth=2.1,
        linestyle=(0, (5, 2)),
        label=y_label.replace(" (mV dec$^{-1}$)", ""),
    )
    _add_cardinal_lines(axis, labels=True)
    axis.set_xlim(25.0, 200.0)
    axis.set_ylim(0.0, 1.02)
    axis.set_xlabel("Tafel slope (mV dec$^{-1}$)")
    axis.set_ylabel("Empirical cumulative fraction")
    axis.set_title("B  Empirical CDF", loc="left")
    axis.legend(loc="lower right", fontsize=9.0)

    axis = axes[2]
    axis.fill_between(
        grid,
        np.clip(x_kde - x_kde_sd, 0, None),
        x_kde + x_kde_sd,
        color=BLUE,
        alpha=0.16,
        linewidth=0,
    )
    axis.fill_between(
        grid,
        np.clip(y_kde - y_kde_sd, 0, None),
        y_kde + y_kde_sd,
        color=ORANGE,
        alpha=0.16,
        linewidth=0,
    )
    axis.plot(grid, x_kde, color=BLUE, linewidth=2.1, label="Existing label")
    axis.plot(
        grid,
        y_kde,
        color=ORANGE,
        linewidth=2.1,
        linestyle=(0, (5, 2)),
        label=y_label.replace(" (mV dec$^{-1}$)", ""),
    )
    _add_cardinal_lines(axis, labels=True)
    axis.set_xlim(0.0, 250.0)
    ymax = max(float(np.max(x_kde + x_kde_sd)), float(np.max(y_kde + y_kde_sd)))
    axis.set_ylim(0.0, ymax * 1.07)
    axis.set_xlabel("Tafel slope (mV dec$^{-1}$)")
    axis.set_ylabel("Kernel density")
    axis.set_title("C  Gaussian KDE (SciPy Scott bandwidth)", loc="left")
    axis.legend(loc="upper right", fontsize=9.0)

    fig.text(
        0.5,
        0.06,
        "NC-style graphical rules: both axes restricted to 0–200 mV dec⁻¹ (shown from 25); A uses parity with fixed ±10%/±20% bands; B/C use 20 same-size bootstrap resamples and pointwise ±1 SD. The paper explicitly documents the 0–200 restriction only for A.",
        ha="center",
        fontsize=9.0,
        color=MID_GREY,
    )
    curves = pd.DataFrame(
        {
            "grid_mV_dec": grid,
            "existing_cdf": x_cdf,
            "comparison_cdf": y_cdf,
            "existing_cdf_sd_20_bootstrap": x_cdf_sd,
            "comparison_cdf_sd_20_bootstrap": y_cdf_sd,
            "existing_kde": x_kde,
            "comparison_kde": y_kde,
            "existing_kde_sd_20_bootstrap": x_kde_sd,
            "comparison_kde_sd_20_bootstrap": y_kde_sd,
        }
    )
    return save_figure(fig, output_stem), curves


def plot_dual_regime_supplement(
    frame: pd.DataFrame, output_stem: Path
) -> list[Path]:
    ordered = frame.sort_values("high_to_low_ratio").reset_index(drop=True)
    positions = np.arange(len(ordered))
    low = ordered["slope_low_point_mV_dec"].to_numpy(float)
    high = ordered["slope_high_point_mV_dec"].to_numpy(float)
    low_lo = ordered["slope_low_ci_low_mV_dec"].to_numpy(float)
    low_hi = ordered["slope_low_ci_high_mV_dec"].to_numpy(float)
    high_lo = ordered["slope_high_ci_low_mV_dec"].to_numpy(float)
    high_hi = ordered["slope_high_ci_high_mV_dec"].to_numpy(float)

    fig, axis = plt.subplots(figsize=(11.2, 9.4))
    fig.subplots_adjust(left=0.20, right=0.97, bottom=0.12, top=0.78)
    for position, left, right in zip(positions, low, high, strict=True):
        axis.plot(
            [left, right],
            [position, position],
            color=LIGHT_GREY,
            linewidth=1.5,
            zorder=1,
        )
    axis.errorbar(
        low,
        positions,
        xerr=np.vstack([low - low_lo, low_hi - low]),
        fmt="o",
        markersize=5.4,
        color=BLUE,
        ecolor=BLUE,
        elinewidth=1.0,
        capsize=2.0,
        label="Low-potential slope (95% moving-block bootstrap CI)",
        zorder=3,
    )
    axis.errorbar(
        high,
        positions,
        xerr=np.vstack([high - high_lo, high_hi - high]),
        fmt="o",
        markersize=5.4,
        markerfacecolor="white",
        markeredgecolor=ORANGE,
        color=ORANGE,
        ecolor=ORANGE,
        elinewidth=1.0,
        capsize=2.0,
        label="High-potential slope (95% moving-block bootstrap CI)",
        zorder=3,
    )
    _add_cardinal_lines(axis)
    axis.set_xscale("log")
    axis.set_xlim(18.0, 1100.0)
    axis.set_xticks([20, 40, 60, 120, 250, 500, 1000])
    axis.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    axis.set_yticks(positions)
    axis.set_yticklabels(
        [
            f"{row.curve_id} / sample {int(row.sample_record)}"
            for row in ordered.itertuples()
        ],
        fontsize=9.0,
    )
    axis.set_xlabel("Tafel slope (mV dec$^{-1}$; logarithmic scale)")
    axis.set_ylabel("Potential-dependent curve")
    fig.suptitle(
        "Potential-dependent curves must remain two-label results",
        fontsize=17,
        fontweight="bold",
        y=0.975,
    )
    increasing = int((high > low).sum())
    decreasing = int((high < low).sum())
    fig.text(
        0.5,
        0.925,
        f"21 exploratory model-gated curves: {increasing} have a larger high-potential slope; {decreasing} have a smaller one",
        ha="center",
        fontsize=10.6,
        color=MID_GREY,
    )
    axis.invert_yaxis()
    handles, labels = axis.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.58, 0.885),
        ncol=2,
        fontsize=9.2,
    )
    fig.text(
        0.5,
        0.045,
        "Exploratory screening only: intervals can be wide or boundary-limited, no multiplicity correction is shown, and curvature alone does not identify a mechanistic transition. Cardinal guides: 40, 60, 120 mV dec⁻¹.",
        ha="center",
        fontsize=9.0,
        color=MID_GREY,
    )
    return save_figure(fig, output_stem)


def _main_distribution_frame(bands: DistributionBands) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "grid_mV_dec": bands.grid,
            "existing_cdf": bands.existing_cdf,
            "refit_cdf": bands.refit_cdf,
            "existing_cdf_bootstrap_low": bands.existing_cdf_low,
            "existing_cdf_bootstrap_high": bands.existing_cdf_high,
            "refit_cdf_bootstrap_low": bands.refit_cdf_low,
            "refit_cdf_bootstrap_high": bands.refit_cdf_high,
            "existing_density": bands.existing_density,
            "refit_density": bands.refit_density,
            "existing_density_bootstrap_low": bands.existing_density_low,
            "existing_density_bootstrap_high": bands.existing_density_high,
            "refit_density_bootstrap_low": bands.refit_density_low,
            "refit_density_bootstrap_high": bands.refit_density_high,
            "common_absolute_bandwidth_mV_dec": bands.bandwidth_mV_dec,
        }
    )


def _write_readme(output_dir: Path, metrics: dict[str, Any], counts: dict[str, int]) -> Path:
    point = metrics["point_estimates"]
    rel = metrics["within_fixed_relative_error_bands"]
    regime = metrics["regime_changes"]
    text = f"""# Figure 3 analogues for canonical run 20260714_040837

## Bottom line

The local data can reproduce the **structure and plotting rules** of the NC Figure 3, but not its exact result. The release package does not include the aggregate Figure 3 script or saved posterior draws, and the canonical local workflow intentionally uses a model-selected moving-block-bootstrap candidate rather than the paper's posterior mean for every curve.

The primary review figure therefore compares the same {counts['reviewed_candidates']} eligible samples in all three panels. Its x-axis is called **Existing label**, not **Reported**, because {counts['candidate_reported']} values are reported and {counts['candidate_reconstructed']} are reconstructed. The three samples outside the NC 0–200 window remain visible in the primary full-range figure.

## Main paired result

- Pearson r: {point['pearson_r']:.3f}
- Spearman rho: {point['spearman_rho']:.3f}
- Lin concordance correlation coefficient: {point['lin_ccc']:.3f}
- Median signed refit minus existing difference: {point['median_signed_difference_mV_dec']:.2f} mV/dec
- Median absolute difference: {point['median_absolute_error_mV_dec']:.2f} mV/dec
- Within fixed ±10% band: {rel['within_10_percent_count']}/{counts['reviewed_candidates']}
- Within fixed ±20% band: {rel['within_20_percent_count']}/{counts['reviewed_candidates']}
- Regime changes: {regime['count']}/{counts['reviewed_candidates']}

These are agreement/descriptive statistics, not validation against ground truth.

## Files

- `figure3_reviewed_candidates_full_range.*`: recommended primary view; n={counts['reviewed_candidates']}, full range, per-curve CI in A, paired sample-bootstrap uncertainty in B/C.
- `figure3_nc_0_200_candidate_sensitivity.*`: NC-style graphical sensitivity after excluding any pair outside 0–200 mV/dec; n={counts['nc_candidate_pairs']}.
- `figure3_paper_equation_pointfit_analog.*`: closest equation-level analogue based on the paper equation's raw-point point estimate; n={counts['nc_paper_pointfit_pairs']} curves after the same filter. It is **not** an all-curve Bayesian posterior-mean result.
- `figure3_dual_regime_supplement.*`: 21 potential-dependent curves kept as low/high slopes rather than forced into A–C.
- CSV files preserve every plotted cohort and distribution curve; `metrics.json` stores definitions and results; `figure_manifest.csv` stores hashes.

## Important assumptions

1. The NC Methods explicitly state the 0–200 filter for panel A only. The NC-style sensitivity applies the same filtered cohort to B/C so their denominators remain aligned; this is an explicit local assumption.
2. In the primary figure, B/C bands are pointwise 95% paired sample-bootstrap intervals with 10,000 resamples. They quantify cohort sampling variability and do not propagate each curve's within-fit bootstrap uncertainty.
3. In the NC-style figures, B/C use 20 same-size bootstrap resamples and pointwise ±1 SD, matching the reported graphical convention as closely as the available release permits.
4. Panel A's ±10%/±20% zones are fixed relative-error bands around parity, not confidence or credible intervals.
5. KDE peaks near 40/60/120 are descriptive and do not prove cardinal-value preference or reaction mechanism.
6. Scalar-candidate eligibility differs by existing-label source: {counts['candidate_reported']}/{counts['total_reported']} reported records ({100 * counts['candidate_reported'] / counts['total_reported']:.1f}%) versus {counts['candidate_reconstructed']}/{counts['total_reconstructed']} reconstructed records ({100 * counts['candidate_reconstructed'] / counts['total_reconstructed']:.1f}%). The primary 58-sample cohort is therefore a QC-selected subset, not a source-neutral census.
"""
    path = output_dir / "README.md"
    path.write_text(text, encoding="utf-8")
    return path


def _write_manifest(output_dir: Path, files: list[Path]) -> Path:
    rows = []
    for path in sorted(set(files)):
        rows.append(
            {
                "relative_path": str(path.relative_to(output_dir)),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
    path = output_dir / "figure_manifest.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def run(run_dir: Path, output_dir: Path, *, repetitions: int, seed: int) -> dict[str, Any]:
    _configure_matplotlib()
    output_dir.mkdir(parents=True, exist_ok=True)

    full_sample_table = pd.read_csv(run_dir / "csv" / "data_ink_with_refit_candidates.csv")
    candidates = load_reviewed_candidates(run_dir)
    if len(candidates) != 58:
        raise RuntimeError(f"Expected 58 scalar candidate pairs, found {len(candidates)}")
    metrics = candidate_metrics(candidates, repetitions=repetitions, seed=seed)
    x = candidates["existing_label_mV_dec"].to_numpy(float)
    y = candidates["model_selected_refit_mV_dec"].to_numpy(float)
    main_grid = np.linspace(20.0, 400.0, 761)
    bands = paired_distribution_bands(
        x,
        y,
        grid=main_grid,
        repetitions=repetitions,
        seed=seed + 1,
    )

    candidate_path = output_dir / "reviewed_candidate_pairs.csv"
    candidates.to_csv(candidate_path, index=False)
    distribution_path = output_dir / "reviewed_candidate_distribution_curves.csv"
    _main_distribution_frame(bands).to_csv(distribution_path, index=False)

    generated: list[Path] = [candidate_path, distribution_path]
    generated.extend(
        plot_reviewed_figure3(
            candidates,
            metrics,
            bands,
            output_dir / "figure3_reviewed_candidates_full_range",
        )
    )

    nc_candidates = candidates.loc[
        candidates["existing_label_mV_dec"].between(0.0, 200.0, inclusive="both")
        & candidates["model_selected_refit_mV_dec"].between(
            0.0, 200.0, inclusive="both"
        )
    ].copy()
    nc_candidate_path = output_dir / "nc_0_200_candidate_pairs.csv"
    nc_candidates.to_csv(nc_candidate_path, index=False)
    generated.append(nc_candidate_path)
    nc_paths, nc_curves = plot_nc_style_figure3(
        nc_candidates,
        x_column="existing_label_mV_dec",
        y_column="model_selected_refit_mV_dec",
        y_label="Model-selected refit candidate (mV dec$^{-1}$)",
        title="NC-style sensitivity — reviewed scalar candidates",
        subtitle=(
            "55/58 sample pairs remain after the 0–200 mV dec⁻¹ filter; this crop is a sensitivity view, not the primary result"
        ),
        output_stem=output_dir / "figure3_nc_0_200_candidate_sensitivity",
        seed=seed + 2,
    )
    generated.extend(nc_paths)
    nc_curve_path = output_dir / "nc_0_200_candidate_distribution_curves.csv"
    nc_curves.to_csv(nc_curve_path, index=False)
    generated.append(nc_curve_path)

    paper_pairs = load_paper_pointfit_pairs(run_dir)
    paper_nc = paper_pairs.loc[
        paper_pairs["existing_label_mV_dec"].between(0.0, 200.0, inclusive="both")
        & paper_pairs["paper_equation_pointfit_mV_dec"].between(
            0.0, 200.0, inclusive="both"
        )
    ].copy()
    paper_path = output_dir / "paper_equation_pointfit_pairs_nc_0_200.csv"
    paper_nc.to_csv(paper_path, index=False)
    generated.append(paper_path)
    paper_paths, paper_curves = plot_nc_style_figure3(
        paper_nc,
        x_column="existing_label_mV_dec",
        y_column="paper_equation_pointfit_mV_dec",
        y_label="Paper-equation point fit (mV dec$^{-1}$)",
        title="NC-method point-fit analogue — paper equation on local curves",
        subtitle=(
            "85/94 successful curve fits remain after the 0–200 filter; point estimates are not Bayesian posterior means"
        ),
        output_stem=output_dir / "figure3_paper_equation_pointfit_analog",
        seed=seed + 3,
    )
    generated.extend(paper_paths)
    paper_curve_path = output_dir / "paper_equation_pointfit_distribution_curves.csv"
    paper_curves.to_csv(paper_curve_path, index=False)
    generated.append(paper_curve_path)

    dual = load_dual_regime_curves(run_dir)
    if len(dual) != 21:
        raise RuntimeError(f"Expected 21 potential-dependent curves, found {len(dual)}")
    dual_path = output_dir / "dual_regime_slopes.csv"
    dual.to_csv(dual_path, index=False)
    generated.append(dual_path)
    generated.extend(
        plot_dual_regime_supplement(
            dual, output_dir / "figure3_dual_regime_supplement"
        )
    )

    counts = {
        "total_samples": int(len(full_sample_table)),
        "total_reported": int(
            full_sample_table["tafel_slope_source"].eq("reported").sum()
        ),
        "total_reconstructed": int(
            full_sample_table["tafel_slope_source"].eq("reconstructed").sum()
        ),
        "reviewed_candidates": int(len(candidates)),
        "candidate_reported": int(candidates["tafel_slope_source"].eq("reported").sum()),
        "candidate_reconstructed": int(
            candidates["tafel_slope_source"].eq("reconstructed").sum()
        ),
        "nc_candidate_pairs": int(len(nc_candidates)),
        "successful_paper_pointfit_pairs": int(len(paper_pairs)),
        "successful_paper_pointfit_samples": int(paper_pairs["sample_record"].nunique()),
        "nc_paper_pointfit_pairs": int(len(paper_nc)),
        "nc_paper_pointfit_samples": int(paper_nc["sample_record"].nunique()),
        "nc_paper_pointfit_reported": int(
            paper_nc["tafel_slope_source"].eq("reported").sum()
        ),
        "nc_paper_pointfit_reconstructed": int(
            paper_nc["tafel_slope_source"].eq("reconstructed").sum()
        ),
        "potential_dependent_curves": int(len(dual)),
        "potential_dependent_high_larger": int(
            (dual["slope_high_point_mV_dec"] > dual["slope_low_point_mV_dec"]).sum()
        ),
        "potential_dependent_high_smaller": int(
            (dual["slope_high_point_mV_dec"] < dual["slope_low_point_mV_dec"]).sum()
        ),
    }
    paper_x = paper_nc["existing_label_mV_dec"].to_numpy(float)
    paper_y = paper_nc["paper_equation_pointfit_mV_dec"].to_numpy(float)
    payload = {
        "analysis_name": "NC Figure 3 analogues",
        "canonical_run": run_dir.name,
        "definitions": {
            "primary_comparison": "existing sample-level label versus model-selected scalar refit candidate",
            "primary_grain": "sample",
            "primary_cohort": "only samples with a reliable scalar refit candidate",
            "nc_filter": "both paired values between 0 and 200 mV/dec inclusive",
            "primary_uncertainty": "pointwise 95% paired sample bootstrap for B/C; moving-block fit CI for A y-error bars",
            "nc_style_uncertainty": "20 same-size bootstrap resamples, pointwise +/-1 SD",
            "panel_a_relative_bands": "fixed +/-10% and +/-20% around parity; not inferential intervals",
            "paper_equation_analog": "raw-point point estimate from the paper equation; not posterior mean/MAP",
        },
        "counts": counts,
        "scalar_candidate_eligibility_by_existing_label_source": {
            "reported": {
                "eligible": counts["candidate_reported"],
                "total": counts["total_reported"],
                "fraction": counts["candidate_reported"] / counts["total_reported"],
            },
            "reconstructed": {
                "eligible": counts["candidate_reconstructed"],
                "total": counts["total_reconstructed"],
                "fraction": counts["candidate_reconstructed"]
                / counts["total_reconstructed"],
            },
        },
        "primary_candidate_metrics": metrics,
        "primary_kde_common_absolute_bandwidth_mV_dec": bands.bandwidth_mV_dec,
        "paper_equation_nc_pointfit_descriptives": {
            "grain": "curve",
            "n_pairs": int(len(paper_nc)),
            "pearson_r": float(stats.pearsonr(paper_x, paper_y).statistic),
            "spearman_rho": float(stats.spearmanr(paper_x, paper_y).statistic),
            "median_signed_difference_mV_dec": float(np.median(paper_y - paper_x)),
            "median_absolute_error_mV_dec": float(np.median(np.abs(paper_y - paper_x))),
        },
        "excluded_from_nc_candidate_sensitivity": candidates.loc[
            ~candidates.index.isin(nc_candidates.index),
            [
                "sample_record",
                "existing_label_mV_dec",
                "model_selected_refit_mV_dec",
            ],
        ].to_dict(orient="records"),
        "random_seed": seed,
        "bootstrap_repetitions_primary": repetitions,
    }
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    generated.append(metrics_path)

    readme_path = _write_readme(output_dir, metrics, counts)
    generated.append(readme_path)
    manifest_path = _write_manifest(output_dir, generated)
    return {
        "output_dir": str(output_dir),
        "manifest": str(manifest_path),
        "counts": counts,
        "primary_metrics": metrics,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=DEFAULT_RUN_DIR,
        help="Canonical Tafel_refitting run directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Derived output directory (default: RUN_DIR/figure3_analog).",
    )
    parser.add_argument(
        "--bootstrap-repetitions",
        type=int,
        default=10_000,
        help="Paired sample bootstrap repetitions for the primary figure.",
    )
    parser.add_argument("--seed", type=int, default=20260714)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else run_dir / "figure3_analog"
    )
    result = run(
        run_dir,
        output_dir,
        repetitions=args.bootstrap_repetitions,
        seed=args.seed,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
