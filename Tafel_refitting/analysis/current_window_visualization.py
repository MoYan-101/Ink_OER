#!/usr/bin/env python3
"""Visualize current windows for the canonical OER Tafel refit cohorts.

The source workbooks do not print a current-density unit, but the data owner
confirmed that every curve headed ``Current density`` is in mA cm^-2.  The
figures retain both absolute current-density windows and within-curve
log-current spans.  Four mass-specific curves in A g^-1_Ir remain separate so
unlike quantities are never pooled silently.

For potential-dependent curves, the fitted change-potential centre ``c`` is
mapped to current with the selected model's smooth fitted curve.  The resulting
low-/high-potential segments are visualization partitions of a smooth model,
not independently hand-selected windows or proven mechanism boundaries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator


DEFAULT_RUN_DIR = Path(__file__).resolve().parents[1] / "outputs" / "20260714_040837"

DENSITY_UNIT_INTERPRETED = "mA cm^-2"
DENSITY_UNIT_CONFIRMATION = "user_confirmed_2026-07-15_not_encoded_in_workbook"

INK = "#222222"
NEUTRAL = "#6B6B6B"
MID_GREY = "#777777"
LIGHT_GREY = "#D8D8D8"
GRID_GREY = "#E7E7E7"
BLUE = "#0072B2"
ORANGE = "#D55E00"
GOLD = "#B58A00"
PINK = "#B24C63"

REGIME_STYLE = {
    "low_40_60": (BLUE, "o", "40/60-like"),
    "120_like": (GOLD, "s", "120-like"),
    "high_gt120": (PINK, "^", ">120"),
}


def _configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 600,
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Helvetica",
                "Helvetica Neue",
                "Arial",
                "DejaVu Sans",
            ],
            "font.size": 9.5,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID_GREY,
            "grid.linewidth": 0.7,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "svg.hashsalt": "tafel-current-window-v1",
        }
    )


def _bool_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.astype(str).str.lower().isin({"true", "1", "yes"})


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sample_label(sample_record: int, curve_id: str) -> str:
    base = f"S{int(sample_record):03d}"
    suffix = str(curve_id).replace(f"sr{int(sample_record):03d}", "")
    return base + suffix


def _curve_current_metrics(
    row: pd.Series,
    binned: pd.DataFrame,
    fitted: pd.DataFrame,
) -> dict[str, float | int | str]:
    observed = binned.loc[binned["curve_id"].eq(row["curve_id"])].sort_values(
        "relative_potential_V"
    )
    if observed.empty:
        raise ValueError(f"No binned points for {row['curve_id']}")

    x_observed = observed["relative_potential_V"].to_numpy(dtype=float)
    y_observed = observed["log10_current"].to_numpy(dtype=float)
    if not np.isfinite(x_observed).all() or not np.isfinite(y_observed).all():
        raise ValueError(f"Non-finite binned data for {row['curve_id']}")

    log_min = float(np.min(y_observed))
    log_max = float(np.max(y_observed))
    full_span = log_max - log_min
    if not full_span > 0:
        raise ValueError(f"Non-positive current span for {row['curve_id']}")

    result: dict[str, float | int | str] = {
        "log10_current_min_binned": log_min,
        "log10_current_max_binned": log_max,
        "current_min_source_numeric": float(10.0**log_min),
        "current_max_source_numeric": float(10.0**log_max),
        "full_log_current_span_dec": full_span,
        "log10_current_first_bin": float(y_observed[0]),
        "log10_current_last_bin": float(y_observed[-1]),
        "n_effective_bins_recomputed": int(len(observed)),
        "n_raw_points_in_bins": int(observed["n_raw_points"].sum()),
    }

    if bool(row["potential_dependent_supported"]):
        model_name = str(row["selected_model"])
        model = fitted.loc[
            fitted["curve_id"].eq(row["curve_id"])
            & fitted["model_name"].eq(model_name)
        ].sort_values("relative_potential_V")
        if model.empty:
            raise ValueError(
                f"No selected fitted curve for {row['curve_id']} / {model_name}"
            )
        x_model = model["relative_potential_V"].to_numpy(dtype=float)
        y_model = model["predicted_log10_current"].to_numpy(dtype=float)
        change_potential = float(row["change_potential_relative_V"])
        if not x_model[0] <= change_potential <= x_model[-1]:
            raise ValueError(f"Change point outside fitted grid for {row['curve_id']}")
        log_change = float(np.interp(change_potential, x_model, y_model))
        if not (log_min <= log_change <= log_max):
            raise ValueError(
                f"Model-mapped change current outside binned support for "
                f"{row['curve_id']}: {log_change:.6g} not in "
                f"[{log_min:.6g}, {log_max:.6g}]"
            )
        low_span = log_change - log_min
        high_span = log_max - log_change
        result.update(
            {
                "log10_current_at_change_model": log_change,
                "current_at_change_source_numeric": float(10.0**log_change),
                "low_potential_log_current_span_dec": low_span,
                "high_potential_log_current_span_dec": high_span,
                "change_fraction_of_log_current_span": low_span / full_span,
                "change_current_mapping": "selected_model_prediction_at_fitted_c",
            }
        )
    else:
        result.update(
            {
                "log10_current_at_change_model": np.nan,
                "current_at_change_source_numeric": np.nan,
                "low_potential_log_current_span_dec": np.nan,
                "high_potential_log_current_span_dec": np.nan,
                "change_fraction_of_log_current_span": np.nan,
                "change_current_mapping": "not_applicable_single_regime",
            }
        )
    return result


def load_current_window_data(
    run_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str]]:
    csv_dir = run_dir / "csv"
    source_paths = {
        "sample_refit_candidates": csv_dir / "sample_refit_candidates.csv",
        "curve_fit_summary": csv_dir / "curve_fit_summary.csv",
        "curve_manifest": csv_dir / "curve_manifest.csv",
        "binned_curve_points": csv_dir / "binned_curve_points.csv",
        "fitted_curves": csv_dir / "fitted_curves.csv",
    }
    for path in source_paths.values():
        if not path.exists():
            raise FileNotFoundError(path)

    candidates = pd.read_csv(source_paths["sample_refit_candidates"])
    fits = pd.read_csv(source_paths["curve_fit_summary"])
    manifest = pd.read_csv(source_paths["curve_manifest"])
    binned = pd.read_csv(source_paths["binned_curve_points"])
    fitted = pd.read_csv(source_paths["fitted_curves"])

    if not candidates["sample_record"].is_unique:
        raise ValueError("sample_refit_candidates.sample_record must be unique")
    if not fits["curve_id"].is_unique or not manifest["curve_id"].is_unique:
        raise ValueError("curve_id must be unique in fit summary and manifest")

    manifest_columns = [
        "curve_id",
        "current_header_raw",
        "current_unit_raw",
        "current_min_raw",
        "current_max_raw",
        "n_positive_current",
        "n_zero_current",
        "n_negative_current",
        "catalyst_type",
    ]
    frame = fits.merge(
        manifest.loc[:, manifest_columns],
        on="curve_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_manifest"),
    )

    eligible_samples = candidates.loc[
        candidates["refit_candidate_status"].eq("eligible_single_curve"),
        ["sample_record", "refit_candidate_regime"],
    ]
    single = frame.merge(
        eligible_samples,
        on="sample_record",
        how="inner",
        validate="many_to_one",
    )
    single = single.loc[single["fit_status"].eq("success")].copy()
    if len(single) != 58 or single["sample_record"].nunique() != 58:
        raise ValueError(
            "Expected 58 distinct reliable single-regime sample curves; "
            f"found {len(single)} rows / {single['sample_record'].nunique()} samples"
        )

    potential_dependent = frame.loc[
        frame["fit_status"].eq("success")
        & _bool_series(frame["potential_dependent_supported"])
    ].copy()
    if len(potential_dependent) != 21 or potential_dependent["sample_record"].nunique() != 21:
        raise ValueError(
            "Expected 21 distinct potential-dependent curves; "
            f"found {len(potential_dependent)} rows / "
            f"{potential_dependent['sample_record'].nunique()} samples"
        )

    def add_metrics(group: pd.DataFrame, cohort: str) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for _, source_row in group.iterrows():
            metrics = _curve_current_metrics(source_row, binned, fitted)
            record = source_row.to_dict()
            record.update(metrics)
            record["cohort"] = cohort
            rows.append(record)
        return pd.DataFrame(rows)

    single = add_metrics(single, "reliable_single_regime")
    potential_dependent = add_metrics(
        potential_dependent, "potential_dependent"
    )
    potential_dependent["refit_candidate_regime"] = "not_applicable_two_regime"

    combined = pd.concat([single, potential_dependent], ignore_index=True, sort=False)
    combined["current_scale_group"] = np.where(
        combined["current_unit_raw"].eq("A g^-1_Ir"),
        "mass_specific_A_g^-1_Ir",
        "current_density_mA_cm^-2_user_confirmed",
    )
    combined["current_unit_interpreted"] = np.where(
        combined["current_unit_raw"].eq("A g^-1_Ir"),
        "A g^-1_Ir",
        DENSITY_UNIT_INTERPRETED,
    )
    combined["current_unit_interpretation_source"] = np.where(
        combined["current_unit_raw"].eq("A g^-1_Ir"),
        "encoded_in_workbook_header",
        DENSITY_UNIT_CONFIRMATION,
    )

    span_difference = (
        combined["full_log_current_span_dec"]
        - combined["fit_log_current_span_dec"]
    ).abs()
    if float(span_difference.max()) > 1e-10:
        raise ValueError(
            "Recomputed binned current spans disagree with curve_fit_summary; "
            f"maximum absolute difference={float(span_difference.max()):.6g} dec"
        )
    bin_difference = (
        combined["n_effective_bins_recomputed"] - combined["n_effective_bins"]
    ).abs()
    if int(bin_difference.max()) != 0:
        raise ValueError("Recomputed binned point counts disagree with fit summary")

    single_units = single.groupby(["current_header_raw", "current_unit_raw"]).size()
    expected_single_units = {
        ("Current density", "unknown_current_density"): 54,
        ("Current (A g^-1_Ir)", "A g^-1_Ir"): 4,
    }
    if single_units.to_dict() != expected_single_units:
        raise ValueError(
            f"Reliable-cohort current-unit composition changed: {single_units.to_dict()}"
        )
    pd_units = potential_dependent.groupby(
        ["current_header_raw", "current_unit_raw"]
    ).size()
    expected_pd_units = {("Current density", "unknown_current_density"): 21}
    if pd_units.to_dict() != expected_pd_units:
        raise ValueError(
            f"PD-cohort current-unit composition changed: {pd_units.to_dict()}"
        )

    export_columns = [
        "curve_id",
        "sample_record",
        "cohort",
        "refit_candidate_regime",
        "publication_id",
        "doi",
        "tafel_slope_source",
        "catalyst_type",
        "selected_model",
        "current_header_raw",
        "current_unit_raw",
        "current_scale_group",
        "current_unit_interpreted",
        "current_unit_interpretation_source",
        "log10_current_min_binned",
        "log10_current_max_binned",
        "current_min_source_numeric",
        "current_max_source_numeric",
        "full_log_current_span_dec",
        "log10_current_first_bin",
        "log10_current_last_bin",
        "log10_current_at_change_model",
        "current_at_change_source_numeric",
        "low_potential_log_current_span_dec",
        "high_potential_log_current_span_dec",
        "change_fraction_of_log_current_span",
        "change_current_mapping",
        "change_potential_relative_V",
        "transition_width_V",
        "slope_low_point_mV_dec",
        "slope_high_point_mV_dec",
        "n_effective_bins_recomputed",
        "n_raw_points_in_bins",
        "n_nonpositive_selected_branch",
        "nonpositive_fraction_selected_branch",
        "n_positive_current",
        "n_zero_current",
        "n_negative_current",
    ]
    combined_export = combined.loc[:, export_columns].sort_values(
        ["cohort", "sample_record", "curve_id"]
    )
    source_hashes = {name: _sha256(path) for name, path in source_paths.items()}
    return single, potential_dependent, combined_export, source_hashes


def _finish_axis(ax: plt.Axes, *, grid_axis: str = "x") -> None:
    ax.grid(axis=grid_axis)
    if grid_axis == "x":
        ax.grid(axis="y", visible=False)
    else:
        ax.grid(axis="x", visible=False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def _regime_handles() -> list[Line2D]:
    handles: list[Line2D] = []
    for regime in ("low_40_60", "120_like", "high_gt120"):
        color, marker, label = REGIME_STYLE[regime]
        handles.append(
            Line2D(
                [0],
                [0],
                color=NEUTRAL,
                marker=marker,
                markerfacecolor=color,
                markeredgecolor="white",
                linewidth=1.8,
                label=label,
            )
        )
    return handles


def _save_figure(figure: plt.Figure, output_dir: Path, basename: str) -> None:
    for suffix in ("png", "svg"):
        figure.savefig(
            output_dir / f"{basename}.{suffix}",
            dpi=600 if suffix == "png" else None,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(figure)


def plot_normalized_current_windows(
    single: pd.DataFrame,
    potential_dependent: pd.DataFrame,
    output_dir: Path,
) -> None:
    single_plot = single.sort_values(
        ["full_log_current_span_dec", "sample_record"]
    ).reset_index(drop=True)
    pd_plot = potential_dependent.sort_values(
        ["change_fraction_of_log_current_span", "full_log_current_span_dec"]
    ).reset_index(drop=True)
    x_max = max(
        float(single_plot["full_log_current_span_dec"].max()),
        float(pd_plot["full_log_current_span_dec"].max()),
    )
    x_limit = max(4.0, np.ceil(x_max * 10.0) / 10.0 + 0.10)

    figure = plt.figure(figsize=(10.2, 15.1), constrained_layout=False)
    grid = figure.add_gridspec(
        2,
        1,
        height_ratios=[58, 27],
        left=0.12,
        right=0.985,
        bottom=0.10,
        top=0.875,
        hspace=0.16,
    )
    axes = [figure.add_subplot(grid[0]), figure.add_subplot(grid[1])]

    ax = axes[0]
    for index, row in single_plot.iterrows():
        color, marker, _ = REGIME_STYLE[str(row["refit_candidate_regime"])]
        span = float(row["full_log_current_span_dec"])
        ax.hlines(index, 0.0, span, color=NEUTRAL, linewidth=1.9, alpha=0.86)
        ax.scatter(
            [0.0],
            [index],
            s=16,
            facecolors="white",
            edgecolors=NEUTRAL,
            linewidths=0.8,
            zorder=3,
        )
        ax.scatter(
            [span],
            [index],
            s=22,
            marker=marker,
            facecolors=color,
            edgecolors="white",
            linewidths=0.45,
            zorder=3,
        )
    ax.set_yticks(np.arange(len(single_plot)))
    ax.set_yticklabels(
        [
            _sample_label(row.sample_record, row.curve_id)
            for row in single_plot.itertuples()
        ],
        fontsize=6.2,
    )
    ax.invert_yaxis()
    ax.set_xlim(-0.05, x_limit)
    ax.xaxis.set_major_locator(MultipleLocator(1.0))
    ax.tick_params(axis="x", labelbottom=False)
    ax.set_ylabel("Sample")
    ax.set_title(
        "A  Reliable single-regime samples (n=58)",
        loc="left",
        fontweight="bold",
        pad=8,
    )
    ax.legend(
        handles=_regime_handles(),
        ncol=3,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.005),
        fontsize=8.2,
    )
    _finish_axis(ax)

    ax = axes[1]
    for index, row in pd_plot.iterrows():
        low_span = float(row["low_potential_log_current_span_dec"])
        full_span = float(row["full_log_current_span_dec"])
        ax.hlines(index, 0.0, low_span, color=BLUE, linewidth=2.3)
        ax.hlines(
            index,
            low_span,
            full_span,
            color=ORANGE,
            linewidth=2.3,
            linestyles=(0, (4, 2)),
        )
        ax.scatter(
            [0.0],
            [index],
            s=18,
            facecolors="white",
            edgecolors=BLUE,
            linewidths=0.85,
            zorder=3,
        )
        ax.scatter(
            [low_span],
            [index],
            s=25,
            marker="D",
            facecolors="white",
            edgecolors=INK,
            linewidths=0.9,
            zorder=4,
        )
        ax.scatter(
            [full_span],
            [index],
            s=19,
            marker="s",
            facecolors=ORANGE,
            edgecolors=ORANGE,
            linewidths=0.7,
            zorder=3,
        )
    ax.set_yticks(np.arange(len(pd_plot)))
    ax.set_yticklabels(
        [
            _sample_label(row.sample_record, row.curve_id)
            for row in pd_plot.itertuples()
        ],
        fontsize=7.0,
    )
    ax.invert_yaxis()
    ax.set_xlim(-0.05, x_limit)
    ax.xaxis.set_major_locator(MultipleLocator(1.0))
    ax.set_xlabel(r"Within-curve current span, $\log_{10}(j/j_{\min})$ (decades)")
    ax.set_ylabel("Sample")
    ax.set_title(
        "B  Potential-dependent samples (n=21)",
        loc="left",
        fontweight="bold",
        pad=8,
    )
    ax.legend(
        handles=[
            Line2D([0], [0], color=BLUE, linewidth=2.3, label="Low-potential segment"),
            Line2D(
                [0],
                [0],
                color=ORANGE,
                linewidth=2.3,
                linestyle=(0, (4, 2)),
                label="High-potential segment",
            ),
            Line2D(
                [0],
                [0],
                color=INK,
                marker="D",
                markerfacecolor="white",
                linestyle="none",
                markersize=5,
                label="Model-mapped transition centre, c",
            ),
        ],
        ncol=3,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.005),
        fontsize=7.9,
    )
    _finish_axis(ax)

    figure.suptitle(
        "Current dynamic ranges supporting OER Tafel refitting",
        x=0.12,
        y=0.985,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    figure.text(
        0.12,
        0.950,
        "Each curve is normalized to its own minimum positive binned current; spans remain comparable under constant unit rescaling.",
        ha="left",
        va="top",
        fontsize=9.1,
        color=MID_GREY,
    )
    figure.text(
        0.12,
        0.030,
        "Only positive, selected-branch, equal-potential bins are represented. For PD curves, c is mapped through the selected smooth model; "
        "the two colored sections are low-/high-potential segments, not separately selected fit windows or proven mechanism switches.",
        ha="left",
        va="bottom",
        fontsize=8.1,
        color=MID_GREY,
        wrap=True,
    )
    _save_figure(figure, output_dir, "current_window_by_curve")


def _box_strip(
    ax: plt.Axes,
    groups: list[np.ndarray],
    labels: list[str],
    colors: list[str],
    ylabel: str,
    *,
    seed: int,
) -> None:
    positions = np.arange(1, len(groups) + 1)
    box = ax.boxplot(
        groups,
        positions=positions,
        widths=0.52,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": INK, "linewidth": 1.4},
        whiskerprops={"color": MID_GREY, "linewidth": 0.9},
        capprops={"color": MID_GREY, "linewidth": 0.9},
        boxprops={"color": MID_GREY, "linewidth": 0.9},
    )
    for patch, color in zip(box["boxes"], colors, strict=True):
        patch.set_facecolor(color)
        patch.set_alpha(0.18)
    rng = np.random.default_rng(seed)
    for position, values, color in zip(positions, groups, colors, strict=True):
        jitter = rng.uniform(-0.12, 0.12, size=len(values))
        ax.scatter(
            np.full(len(values), position) + jitter,
            values,
            s=19,
            color=color,
            edgecolor="white",
            linewidth=0.35,
            alpha=0.82,
            zorder=3,
        )
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    _finish_axis(ax, grid_axis="y")


def _ecdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.sort(np.asarray(values, dtype=float))
    y = np.arange(1, len(x) + 1, dtype=float) / len(x)
    return x, y


def plot_current_window_distributions(
    single: pd.DataFrame,
    potential_dependent: pd.DataFrame,
    output_dir: Path,
) -> pd.DataFrame:
    figure, axes = plt.subplots(2, 2, figsize=(11.2, 8.6), constrained_layout=False)
    figure.subplots_adjust(
        left=0.09,
        right=0.98,
        bottom=0.13,
        top=0.83,
        wspace=0.28,
        hspace=0.42,
    )

    _box_strip(
        axes[0, 0],
        [
            single["full_log_current_span_dec"].to_numpy(float),
            potential_dependent["full_log_current_span_dec"].to_numpy(float),
        ],
        ["Single regime\n(n=58)", "Potential dependent\n(n=21)"],
        [NEUTRAL, ORANGE],
        "Full current-window span (decades)",
        seed=4301,
    )
    axes[0, 0].set_title("A  Full dynamic-range support", loc="left", fontweight="bold")

    regime_order = ["low_40_60", "120_like", "high_gt120"]
    regime_groups = [
        single.loc[
            single["refit_candidate_regime"].eq(regime),
            "full_log_current_span_dec",
        ].to_numpy(float)
        for regime in regime_order
    ]
    _box_strip(
        axes[0, 1],
        regime_groups,
        ["40/60-like\n(n=36)", "120-like\n(n=6)", ">120\n(n=16)"],
        [REGIME_STYLE[regime][0] for regime in regime_order],
        "Full current-window span (decades)",
        seed=4302,
    )
    axes[0, 1].set_title(
        "B  Reliable single-regime groups", loc="left", fontweight="bold"
    )

    ax = axes[1, 0]
    ecdf_rows: list[dict[str, float | int | str]] = []
    ecdf_series = [
        (
            "Reliable single regime",
            single["full_log_current_span_dec"].to_numpy(float),
            NEUTRAL,
            "solid",
        ),
        (
            "Potential dependent",
            potential_dependent["full_log_current_span_dec"].to_numpy(float),
            ORANGE,
            (0, (4, 2)),
        ),
    ]
    for label, values, color, linestyle in ecdf_series:
        x, y = _ecdf(values)
        ax.step(x, y, where="post", color=color, linewidth=2.1, linestyle=linestyle, label=label)
        ecdf_rows.extend(
            {
                "series": label,
                "full_log_current_span_dec": float(x_value),
                "empirical_cdf": float(y_value),
                "denominator_curves": int(len(values)),
            }
            for x_value, y_value in zip(x, y, strict=True)
        )
    ax.set_xlim(0.5, 4.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Full current-window span (decades)")
    ax.set_ylabel("Empirical cumulative fraction")
    ax.set_title("C  Empirical span distributions", loc="left", fontweight="bold")
    ax.legend(fontsize=8.0, loc="lower right")
    _finish_axis(ax)

    ax = axes[1, 1]
    low = potential_dependent["low_potential_log_current_span_dec"].to_numpy(float)
    high = potential_dependent["high_potential_log_current_span_dec"].to_numpy(float)
    for low_value, high_value in zip(low, high, strict=True):
        ax.plot([1, 2], [low_value, high_value], color=LIGHT_GREY, linewidth=0.85, zorder=1)
    ax.scatter(
        np.ones(len(low)),
        low,
        s=25,
        color=BLUE,
        edgecolor="white",
        linewidth=0.4,
        zorder=2,
    )
    ax.scatter(
        np.full(len(high), 2),
        high,
        s=25,
        marker="s",
        facecolor="white",
        edgecolor=ORANGE,
        linewidth=1.0,
        zorder=2,
    )
    for position, values in ((1, low), (2, high)):
        q25, median, q75 = np.quantile(values, [0.25, 0.5, 0.75])
        ax.vlines(position, q25, q75, color=INK, linewidth=2.0, zorder=3)
        ax.hlines(median, position - 0.14, position + 0.14, color=INK, linewidth=1.7, zorder=4)
        ax.text(
            position + 0.17,
            median,
            f"median {median:.2f}",
            va="center",
            fontsize=7.7,
        )
    ax.set_xlim(0.65, 2.55)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Low-potential\nsegment", "High-potential\nsegment"])
    ax.set_ylabel("Segment current span (decades)")
    ax.set_title("D  Paired PD segment support (n=21)", loc="left", fontweight="bold")
    _finish_axis(ax, grid_axis="y")

    figure.suptitle(
        "Distribution of current ranges supporting OER Tafel fits",
        x=0.09,
        y=0.980,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    figure.text(
        0.09,
        0.938,
        "Spans are log10 ratios within each curve and are invariant to a constant multiplicative current-unit conversion.",
        ha="left",
        va="top",
        fontsize=9.1,
        color=MID_GREY,
    )
    figure.text(
        0.09,
        0.035,
        "These descriptive cohorts were selected by the refitting workflow, not randomized treatments; no between-group significance test is implied. "
        "The PD split uses the selected model at the fitted smooth-transition centre c.",
        ha="left",
        va="bottom",
        fontsize=8.1,
        color=MID_GREY,
        wrap=True,
    )
    _save_figure(figure, output_dir, "current_window_distributions")
    return pd.DataFrame(ecdf_rows)


def _power_tick(value: float, _position: float) -> str:
    rounded = int(np.round(value))
    if abs(value - rounded) < 1e-6:
        return rf"$10^{{{rounded}}}$"
    return ""


def _plot_absolute_intervals(
    ax: plt.Axes,
    frame: pd.DataFrame,
    *,
    pd_segments: bool,
    show_regime_legend: bool = False,
) -> None:
    if pd_segments:
        plot = frame.sort_values(
            ["log10_current_at_change_model", "full_log_current_span_dec"]
        ).reset_index(drop=True)
    else:
        plot = frame.assign(
            window_mid=(
                frame["log10_current_min_binned"]
                + frame["log10_current_max_binned"]
            )
            / 2.0
        ).sort_values(["window_mid", "sample_record"]).reset_index(drop=True)

    for index, row in plot.iterrows():
        low = float(row["log10_current_min_binned"])
        high = float(row["log10_current_max_binned"])
        if pd_segments:
            change = float(row["log10_current_at_change_model"])
            ax.hlines(index, low, change, color=BLUE, linewidth=2.2)
            ax.hlines(
                index,
                change,
                high,
                color=ORANGE,
                linewidth=2.2,
                linestyles=(0, (4, 2)),
            )
            ax.scatter(
                [change],
                [index],
                s=23,
                marker="D",
                facecolors="white",
                edgecolors=INK,
                linewidths=0.85,
                zorder=4,
            )
            end_color = ORANGE
        else:
            color, marker, _ = REGIME_STYLE[str(row["refit_candidate_regime"])]
            ax.hlines(index, low, high, color=NEUTRAL, linewidth=1.9)
            ax.scatter(
                [high],
                [index],
                s=21,
                marker=marker,
                facecolors=color,
                edgecolors="white",
                linewidths=0.4,
                zorder=3,
            )
            end_color = NEUTRAL
        ax.scatter(
            [low],
            [index],
            s=16,
            facecolors="white",
            edgecolors=BLUE if pd_segments else NEUTRAL,
            linewidths=0.8,
            zorder=3,
        )
        if pd_segments:
            ax.scatter(
                [high],
                [index],
                s=18,
                marker="s",
                facecolors=end_color,
                edgecolors=end_color,
                linewidths=0.7,
                zorder=3,
            )
    ax.set_yticks(np.arange(len(plot)))
    ax.set_yticklabels(
        [
            _sample_label(row.sample_record, row.curve_id)
            for row in plot.itertuples()
        ],
        fontsize=6.2 if len(plot) > 25 else 7.0,
    )
    ax.invert_yaxis()
    ax.xaxis.set_major_locator(MultipleLocator(1.0))
    ax.xaxis.set_major_formatter(FuncFormatter(_power_tick))
    if show_regime_legend:
        ax.legend(
            handles=_regime_handles(),
            ncol=3,
            loc="lower right",
            bbox_to_anchor=(1.0, 1.005),
            fontsize=8.0,
        )
    _finish_axis(ax)


def plot_absolute_current_windows(
    single: pd.DataFrame,
    potential_dependent: pd.DataFrame,
    output_dir: Path,
) -> None:
    density_single = single.loc[
        single["current_unit_raw"].eq("unknown_current_density")
    ].copy()
    mass_single = single.loc[single["current_unit_raw"].eq("A g^-1_Ir")].copy()
    density_pd = potential_dependent.copy()

    density_min = min(
        float(density_single["log10_current_min_binned"].min()),
        float(density_pd["log10_current_min_binned"].min()),
    )
    density_max = max(
        float(density_single["log10_current_max_binned"].max()),
        float(density_pd["log10_current_max_binned"].max()),
    )
    density_padding = 0.04 * (density_max - density_min)
    mass_min = float(mass_single["log10_current_min_binned"].min())
    mass_max = float(mass_single["log10_current_max_binned"].max())
    mass_padding = 0.06 * (mass_max - mass_min)

    figure = plt.figure(figsize=(10.2, 18.2), constrained_layout=False)
    grid = figure.add_gridspec(
        3,
        1,
        height_ratios=[54, 8, 25],
        left=0.12,
        right=0.985,
        bottom=0.100,
        top=0.885,
        hspace=0.40,
    )
    axes = [figure.add_subplot(grid[index]) for index in range(3)]

    ax = axes[0]
    _plot_absolute_intervals(
        ax, density_single, pd_segments=False, show_regime_legend=True
    )
    ax.set_xlim(density_min - density_padding, density_max + density_padding)
    ax.set_title(
        r"A  Reliable single-regime current density (n=54; mA cm$^{-2}$)",
        loc="left",
        fontweight="bold",
        pad=8,
    )
    ax.set_ylabel("Sample")
    ax.set_xlabel(r"Current density, mA cm$^{-2}$ (logarithmic scale)")

    ax = axes[1]
    _plot_absolute_intervals(ax, mass_single, pd_segments=False)
    ax.set_xlim(mass_min - mass_padding, mass_max + mass_padding)
    ax.set_title(
        r"B  Reliable single-regime, mass-specific current (n=4; A g$^{-1}_{Ir}$)",
        loc="left",
        fontweight="bold",
        pad=8,
    )
    ax.set_xlabel(r"Mass-specific current, A g$^{-1}_{Ir}$ (logarithmic scale)")
    ax.set_ylabel("Sample")

    ax = axes[2]
    _plot_absolute_intervals(ax, density_pd, pd_segments=True)
    ax.set_xlim(density_min - density_padding, density_max + density_padding)
    ax.set_title(
        r"C  Potential-dependent current density (n=21; mA cm$^{-2}$)",
        loc="left",
        fontweight="bold",
        pad=8,
    )
    ax.set_xlabel(
        r"Current density, mA cm$^{-2}$ (logarithmic scale)"
    )
    ax.set_ylabel("Sample")
    ax.legend(
        handles=[
            Line2D([0], [0], color=BLUE, linewidth=2.2, label="Low-potential segment"),
            Line2D(
                [0],
                [0],
                color=ORANGE,
                linewidth=2.2,
                linestyle=(0, (4, 2)),
                label="High-potential segment",
            ),
            Line2D(
                [0],
                [0],
                color=INK,
                marker="D",
                markerfacecolor="white",
                linestyle="none",
                markersize=5,
                label="Model-mapped transition centre, c",
            ),
        ],
        ncol=3,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.13),
        fontsize=7.9,
    )

    figure.suptitle(
        "Current windows represented in the OER Tafel fits",
        x=0.12,
        y=0.985,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    figure.text(
        0.12,
        0.952,
        "Current-density units were confirmed by the data owner; the four mass-specific curves remain in a separate panel.",
        ha="left",
        va="top",
        fontsize=9.1,
        color=MID_GREY,
    )
    figure.text(
        0.12,
        0.030,
        "The mA cm⁻² unit is user-confirmed but absent from the workbook header. Cross-study magnitudes remain descriptive because current "
        "normalization details, iR correction and experimental protocols are not fully verified. Only positive equal-potential bins entering the refit are represented.",
        ha="left",
        va="bottom",
        fontsize=8.1,
        color=MID_GREY,
        wrap=True,
    )
    _save_figure(figure, output_dir, "current_density_window_by_curve")


def _metric_summary(
    frame: pd.DataFrame,
    cohort: str,
    metrics: list[str],
) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for metric in metrics:
        values = frame[metric].dropna().to_numpy(dtype=float)
        rows.append(
            {
                "cohort": cohort,
                "metric": metric,
                "n": int(len(values)),
                "mean": float(np.mean(values)),
                "sd": float(np.std(values, ddof=1)) if len(values) > 1 else np.nan,
                "minimum": float(np.min(values)),
                "q25": float(np.quantile(values, 0.25)),
                "median": float(np.median(values)),
                "q75": float(np.quantile(values, 0.75)),
                "maximum": float(np.max(values)),
            }
        )
    return rows


def write_outputs(
    run_dir: Path,
    output_dir: Path,
    single: pd.DataFrame,
    potential_dependent: pd.DataFrame,
    combined: pd.DataFrame,
    ecdf: pd.DataFrame,
    source_hashes: dict[str, str],
) -> None:
    data_path = output_dir / "current_window_data.csv"
    summary_path = output_dir / "current_window_summary.csv"
    ecdf_path = output_dir / "current_window_ecdf.csv"
    metadata_path = output_dir / "current_window_metadata.json"
    readme_path = output_dir / "README.md"

    combined.to_csv(data_path, index=False)
    ecdf.to_csv(ecdf_path, index=False)

    summary_rows = _metric_summary(
        single,
        "reliable_single_regime_all",
        ["full_log_current_span_dec"],
    )
    for regime in ("low_40_60", "120_like", "high_gt120"):
        summary_rows.extend(
            _metric_summary(
                single.loc[single["refit_candidate_regime"].eq(regime)],
                f"reliable_single_regime_{regime}",
                ["full_log_current_span_dec"],
            )
        )
    summary_rows.extend(
        _metric_summary(
            potential_dependent,
            "potential_dependent",
            [
                "full_log_current_span_dec",
                "low_potential_log_current_span_dec",
                "high_potential_log_current_span_dec",
                "change_fraction_of_log_current_span",
            ],
        )
    )
    density_single = single.loc[
        single["current_unit_raw"].eq("unknown_current_density")
    ]
    mass_single = single.loc[single["current_unit_raw"].eq("A g^-1_Ir")]
    summary_rows.extend(
        _metric_summary(
            density_single,
            "reliable_single_current_density_mA_cm^-2",
            [
                "log10_current_min_binned",
                "log10_current_max_binned",
                "current_min_source_numeric",
                "current_max_source_numeric",
            ],
        )
    )
    summary_rows.extend(
        _metric_summary(
            mass_single,
            "reliable_single_mass_specific_A_g^-1_Ir",
            ["log10_current_min_binned", "log10_current_max_binned"],
        )
    )
    summary_rows.extend(
        _metric_summary(
            potential_dependent,
            "potential_dependent_current_density_mA_cm^-2",
            [
                "log10_current_min_binned",
                "log10_current_at_change_model",
                "log10_current_max_binned",
                "current_min_source_numeric",
                "current_at_change_source_numeric",
                "current_max_source_numeric",
            ],
        )
    )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(summary_path, index=False)

    def median(cohort: str, metric: str) -> float:
        values = summary.loc[
            summary["cohort"].eq(cohort) & summary["metric"].eq(metric),
            "median",
        ]
        return float(values.iloc[0])

    unit_counts = (
        combined.groupby(
            [
                "cohort",
                "current_header_raw",
                "current_unit_raw",
                "current_unit_interpreted",
                "current_unit_interpretation_source",
            ]
        )
        .size()
        .rename("n")
        .reset_index()
        .to_dict(orient="records")
    )
    nonpositive_total = int(combined["n_nonpositive_selected_branch"].sum())
    metadata = {
        "source_run": str(run_dir.resolve()),
        "source_artifact_sha256": source_hashes,
        "grain": "curve; reliable single-regime cohort is also one curve per sample",
        "cohort_counts": {
            "reliable_single_regime": int(len(single)),
            "potential_dependent": int(len(potential_dependent)),
        },
        "unit_audit": {
            "counts": unit_counts,
            "density_unit_interpreted": DENSITY_UNIT_INTERPRETED,
            "density_unit_confirmation": DENSITY_UNIT_CONFIRMATION,
            "interpretation": (
                "The workbook header omits the density unit; the data owner "
                "confirmed mA cm^-2. Four reliable curves are explicitly "
                "mass-specific A g^-1_Ir and remain separated."
            ),
        },
        "window_definition": {
            "observed_support": (
                "minimum to maximum median log10(current) among positive "
                "equal-potential bins on the selected fitting branch"
            ),
            "normalized_coordinate": "log10(j/j_min) within each curve",
            "pd_change_current": (
                "selected model prediction evaluated by interpolation at the "
                "fitted change-potential centre c"
            ),
            "pd_low_span": "log10(j(c)/j_min)",
            "pd_high_span": "log10(j_max/j(c))",
        },
        "descriptive_medians": {
            "single_full_span_dec": median(
                "reliable_single_regime_all", "full_log_current_span_dec"
            ),
            "pd_full_span_dec": median(
                "potential_dependent", "full_log_current_span_dec"
            ),
            "pd_low_potential_span_dec": median(
                "potential_dependent", "low_potential_log_current_span_dec"
            ),
            "pd_high_potential_span_dec": median(
                "potential_dependent", "high_potential_log_current_span_dec"
            ),
            "pd_change_fraction_of_log_span": median(
                "potential_dependent", "change_fraction_of_log_current_span"
            ),
            "single_density_min_mA_cm^-2": median(
                "reliable_single_current_density_mA_cm^-2",
                "current_min_source_numeric",
            ),
            "single_density_max_mA_cm^-2": median(
                "reliable_single_current_density_mA_cm^-2",
                "current_max_source_numeric",
            ),
            "pd_density_min_mA_cm^-2": median(
                "potential_dependent_current_density_mA_cm^-2",
                "current_min_source_numeric",
            ),
            "pd_density_at_change_mA_cm^-2": median(
                "potential_dependent_current_density_mA_cm^-2",
                "current_at_change_source_numeric",
            ),
            "pd_density_max_mA_cm^-2": median(
                "potential_dependent_current_density_mA_cm^-2",
                "current_max_source_numeric",
            ),
        },
        "excluded_nonpositive_selected_branch_points": nonpositive_total,
        "caveats": [
            "mA cm^-2 is user-confirmed but is not encoded in the workbook header",
            "four reliable curves use A g^-1_Ir and are not pooled with current density",
            "within-curve log spans are invariant only to constant multiplicative unit rescaling",
            "current normalization details, potential reference and iR-correction metadata are unverified",
            "potential-dependent flags are exploratory screening results",
            "the fitted c is a smooth transition centre, not a proven mechanism switch",
            "nonpositive currents were excluded from logarithms without absolute values or epsilon offsets",
        ],
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    readme = f"""# OER Tafel current-window visualization

Source run: `{run_dir.resolve()}`

## Bottom line

The data owner confirmed that every curve whose source header says `Current
density` is in `mA cm^-2`; this unit is not written in the workbook and is
therefore retained as user-supplied metadata. The 4 curves explicitly reported
as `A g^-1_Ir` remain separate. The outputs show both absolute current-density
windows and unit-invariant within-curve dynamic ranges.

## Cohorts and unit audit

- Reliable single-regime curves: **{len(single)}**
  - current density, user-confirmed `mA cm^-2`: **{len(density_single)}**
  - mass-specific current, `A g^-1_Ir`: **{len(mass_single)}**
- Potential-dependent curves: **{len(potential_dependent)}**
  - current density, user-confirmed `mA cm^-2`: **{len(potential_dependent)}**
- Nonpositive selected-branch raw points excluded before log fitting: **{nonpositive_total}**

## Definitions

- Full current window: `log10(j_max/j_min)` across positive, equal-potential bins
  entering the selected branch fit.
- PD low-potential segment: `log10(j(c)/j_min)`.
- PD high-potential segment: `log10(j_max/j(c))`.
- `j(c)` is the selected smooth model prediction at the fitted transition centre
  `c`; it is not a hand-picked current threshold.

## Descriptive medians

- Reliable single-regime full span: **{metadata['descriptive_medians']['single_full_span_dec']:.2f} decades**
- Potential-dependent full span: **{metadata['descriptive_medians']['pd_full_span_dec']:.2f} decades**
- PD low-potential segment: **{metadata['descriptive_medians']['pd_low_potential_span_dec']:.2f} decades**
- PD high-potential segment: **{metadata['descriptive_medians']['pd_high_potential_span_dec']:.2f} decades**
- PD transition centre position: **{metadata['descriptive_medians']['pd_change_fraction_of_log_span']:.1%}** of the full log-current span
- Reliable current-density window median bounds: **{metadata['descriptive_medians']['single_density_min_mA_cm^-2']:.3g}–{metadata['descriptive_medians']['single_density_max_mA_cm^-2']:.3g} mA cm^-2**
- PD current-density median start / transition / end: **{metadata['descriptive_medians']['pd_density_min_mA_cm^-2']:.3g} / {metadata['descriptive_medians']['pd_density_at_change_mA_cm^-2']:.3g} / {metadata['descriptive_medians']['pd_density_max_mA_cm^-2']:.3g} mA cm^-2**

## Files

- `current_window_by_curve.png/.svg`: unit-invariant interval atlas for all 58/21 curves.
- `current_window_distributions.png/.svg`: span distributions, ECDF and paired PD support.
- `current_density_window_by_curve.png/.svg`: absolute current-density windows plus a separate mass-specific panel.
- `current_window_data.csv`: curve-level values behind all figures.
- `current_window_summary.csv`: descriptive statistics.
- `current_window_ecdf.csv`: data behind the ECDF panel.
- `current_window_metadata.json`: definitions, source hashes and caveats.
- `figure_manifest.csv`: output roles, byte sizes and SHA256 hashes.

## Critical interpretation limit

The `mA cm^-2` unit was confirmed by the data owner but is absent from the
workbook header. Absolute density windows can now be read on that unit scale,
but cross-study differences remain descriptive because current normalization
details, mass transport, iR correction and experimental protocols are not fully
verified. The 4 `A g^-1_Ir` curves must not be pooled with current density.
"""
    readme_path.write_text(readme, encoding="utf-8")

    figure_rows: list[dict[str, str | int]] = []
    roles = {
        "current_window_by_curve.png": "main_normalized_raster",
        "current_window_by_curve.svg": "main_normalized_vector",
        "current_window_distributions.png": "main_distribution_raster",
        "current_window_distributions.svg": "main_distribution_vector",
        "current_density_window_by_curve.png": "main_absolute_current_raster",
        "current_density_window_by_curve.svg": "main_absolute_current_vector",
    }
    for filename, role in roles.items():
        path = output_dir / filename
        figure_rows.append(
            {
                "filename": filename,
                "role": role,
                "bytes": int(path.stat().st_size),
                "sha256": _sha256(path),
            }
        )
    pd.DataFrame(figure_rows).to_csv(output_dir / "figure_manifest.csv", index=False)


def build(run_dir: Path, output_dir: Path) -> None:
    _configure_matplotlib()
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale_name in (
        "current_numeric_scale_supplement.png",
        "current_numeric_scale_supplement.svg",
    ):
        stale_path = output_dir / stale_name
        if stale_path.exists():
            stale_path.unlink()
    single, potential_dependent, combined, source_hashes = load_current_window_data(
        run_dir
    )
    plot_normalized_current_windows(single, potential_dependent, output_dir)
    ecdf = plot_current_window_distributions(single, potential_dependent, output_dir)
    plot_absolute_current_windows(single, potential_dependent, output_dir)
    write_outputs(
        run_dir,
        output_dir,
        single,
        potential_dependent,
        combined,
        ecdf,
        source_hashes,
    )
    print(f"Current-window output directory: {output_dir.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Visualize current-window support for reliable single-regime and "
            "potential-dependent OER Tafel curves."
        )
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else run_dir / "current_window_analysis"
    )
    build(run_dir, output_dir)


if __name__ == "__main__":
    main()
