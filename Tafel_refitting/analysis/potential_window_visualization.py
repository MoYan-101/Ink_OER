#!/usr/bin/env python3
"""Visualize potential-window coverage for the canonical OER Tafel refit run.

The analysis keeps two scientifically different cohorts separate:

* sample-level, reliable single-regime candidates: show the complete selected
  fitting branch; these curves have no supported internal change point;
* potential-dependent curves: split the selected fitting branch at the fitted
  change point ``c`` into low- and high-potential segments.

The dual-regime model uses a smooth logistic transition.  The split at ``c`` is
therefore a visualization of the model-defined centre of transition, not two
independently hand-picked fitting windows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


DEFAULT_RUN_DIR = Path(__file__).resolve().parents[1] / "outputs" / "20260714_040837"

INK = "#222222"
MID_GREY = "#777777"
LIGHT_GREY = "#D8D8D8"
GRID_GREY = "#EAEAEA"
BLUE = "#2F6B85"
GOLD = "#B58A00"
ORANGE = "#D97941"
PINK = "#B24C63"

REGIME_STYLE = {
    "low_40_60": (BLUE, "o", "40/60-like"),
    "120_like": (GOLD, "s", "120-like"),
    "high_gt120": (PINK, "^", ">120"),
}


def _bool_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.astype(str).str.lower().isin({"true", "1", "yes"})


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
            "svg.hashsalt": "tafel-potential-window-v1",
        }
    )


def load_window_data(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    csv_dir = run_dir / "csv"
    candidates = pd.read_csv(csv_dir / "sample_refit_candidates.csv")
    fits = pd.read_csv(csv_dir / "curve_fit_summary.csv")
    binned = pd.read_csv(csv_dir / "binned_curve_points.csv")
    manifest = pd.read_csv(csv_dir / "curve_manifest.csv")

    bounds = (
        binned.groupby(["curve_id", "sample_record"], as_index=False)
        .agg(
            fit_start_V=("potential_V", "min"),
            fit_end_V=("potential_V", "max"),
            relative_start_V=("relative_potential_V", "min"),
            relative_end_V=("relative_potential_V", "max"),
            n_effective_bins_observed=("potential_bin_index", "size"),
        )
    )
    bounds["fit_span_observed_V"] = bounds["fit_end_V"] - bounds["fit_start_V"]

    frame = fits.merge(
        bounds,
        on=["curve_id", "sample_record"],
        how="left",
        validate="one_to_one",
    )
    if "catalyst_type" not in frame.columns:
        frame = frame.merge(
            manifest.loc[:, ["curve_id", "catalyst_type"]],
            on="curve_id",
            how="left",
            validate="one_to_one",
        )

    successful = frame["fit_status"].eq("success")
    if frame.loc[successful, "fit_start_V"].isna().any():
        missing = frame.loc[successful & frame["fit_start_V"].isna(), "curve_id"].tolist()
        raise ValueError(f"Successful curves missing binned-window bounds: {missing}")

    span_difference = (
        frame.loc[successful, "fit_span_observed_V"]
        - frame.loc[successful, "fit_potential_span_V"]
    ).abs()
    if float(span_difference.max()) > 1e-8:
        raise ValueError(
            "Binned potential bounds disagree with curve_fit_summary fit span; "
            f"maximum absolute difference={float(span_difference.max()):.6g} V"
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
    if not _bool_series(single["label_eligible"]).all():
        raise ValueError("A reliable single-regime candidate is not curve-label eligible")

    potential_dependent = frame.loc[
        successful & _bool_series(frame["potential_dependent_supported"])
    ].copy()
    if len(potential_dependent) != 21:
        raise ValueError(
            "Expected 21 potential-dependent curves; "
            f"found {len(potential_dependent)}"
        )

    potential_dependent["change_potential_absolute_V"] = (
        potential_dependent["fit_start_V"]
        + potential_dependent["change_potential_relative_V"]
    )
    potential_dependent["low_window_span_V"] = potential_dependent[
        "change_potential_relative_V"
    ]
    potential_dependent["high_window_span_V"] = (
        potential_dependent["fit_span_observed_V"]
        - potential_dependent["change_potential_relative_V"]
    )
    potential_dependent["change_fraction_of_fit_window"] = (
        potential_dependent["change_potential_relative_V"]
        / potential_dependent["fit_span_observed_V"]
    )

    invalid_change = ~(
        (potential_dependent["change_potential_absolute_V"]
         > potential_dependent["fit_start_V"])
        & (potential_dependent["change_potential_absolute_V"]
           < potential_dependent["fit_end_V"])
    )
    if invalid_change.any():
        raise ValueError(
            "Potential-dependent change point falls outside selected fitting window: "
            + ", ".join(potential_dependent.loc[invalid_change, "curve_id"])
        )

    shared_columns = [
        "curve_id",
        "sample_record",
        "publication_id",
        "doi",
        "tafel_slope_source",
        "catalyst_type",
        "selected_model",
        "fit_start_V",
        "fit_end_V",
        "fit_span_observed_V",
        "n_effective_bins_observed",
        "potential_unit_assumption",
        "potential_reference_raw",
        "ir_status",
    ]

    single_export = single.loc[:, shared_columns + ["refit_candidate_regime"]].copy()
    single_export.insert(2, "cohort", "reliable_single_regime")
    single_export["change_potential_relative_V"] = np.nan
    single_export["change_potential_absolute_V"] = np.nan
    single_export["low_window_span_V"] = np.nan
    single_export["high_window_span_V"] = np.nan
    single_export["change_fraction_of_fit_window"] = np.nan

    pd_export = potential_dependent.loc[
        :,
        shared_columns
        + [
            "change_potential_relative_V",
            "change_potential_absolute_V",
            "low_window_span_V",
            "high_window_span_V",
            "change_fraction_of_fit_window",
            "transition_width_V",
            "slope_low_point_mV_dec",
            "slope_high_point_mV_dec",
        ],
    ].copy()
    pd_export.insert(2, "cohort", "potential_dependent")
    pd_export["refit_candidate_regime"] = "not_applicable_two_regime"

    combined = pd.concat([single_export, pd_export], ignore_index=True, sort=False)
    combined = combined.sort_values(["cohort", "sample_record", "curve_id"]).reset_index(
        drop=True
    )
    return single, potential_dependent, combined


def _sample_label(sample_record: int, curve_id: str) -> str:
    base = f"S{int(sample_record):03d}"
    suffix = str(curve_id).replace(f"sr{int(sample_record):03d}", "")
    return base + suffix


def plot_window_overview(
    single: pd.DataFrame, potential_dependent: pd.DataFrame, output_dir: Path
) -> None:
    single_plot = single.copy()
    single_plot["window_midpoint_V"] = (
        single_plot["fit_start_V"] + single_plot["fit_end_V"]
    ) / 2.0
    single_plot = single_plot.sort_values(
        ["window_midpoint_V", "fit_span_observed_V", "sample_record"]
    ).reset_index(drop=True)

    pd_plot = potential_dependent.sort_values(
        ["change_potential_absolute_V", "fit_start_V", "sample_record"]
    ).reset_index(drop=True)

    all_start = min(single_plot["fit_start_V"].min(), pd_plot["fit_start_V"].min())
    all_end = max(single_plot["fit_end_V"].max(), pd_plot["fit_end_V"].max())
    padding = 0.035 * (all_end - all_start)

    figure = plt.figure(figsize=(10.2, 15.3), constrained_layout=False)
    grid = figure.add_gridspec(
        2,
        1,
        height_ratios=[58, 27],
        left=0.12,
        right=0.985,
        bottom=0.095,
        top=0.875,
        hspace=0.16,
    )
    axes = [figure.add_subplot(grid[0]), figure.add_subplot(grid[1])]

    ax = axes[0]
    y = np.arange(len(single_plot))
    for index, row in single_plot.iterrows():
        color, marker, _ = REGIME_STYLE[str(row["refit_candidate_regime"])]
        ax.hlines(
            index,
            row["fit_start_V"],
            row["fit_end_V"],
            color=color,
            linewidth=2.1,
            alpha=0.9,
        )
        ax.scatter(
            [row["fit_start_V"]],
            [index],
            s=18,
            marker="o",
            facecolors="white",
            edgecolors=color,
            linewidths=0.9,
            zorder=3,
        )
        ax.scatter(
            [(row["fit_start_V"] + row["fit_end_V"]) / 2.0],
            [index],
            s=19,
            marker=marker,
            facecolors=color,
            edgecolors="white",
            linewidths=0.45,
            zorder=3,
        )
        ax.scatter(
            [row["fit_end_V"]],
            [index],
            s=18,
            marker="o",
            facecolors=color,
            edgecolors=color,
            linewidths=0.8,
            zorder=3,
        )
    ax.set_yticks(y)
    ax.set_yticklabels(
        [
            _sample_label(row.sample_record, row.curve_id)
            for row in single_plot.itertuples()
        ],
        fontsize=6.2,
    )
    ax.invert_yaxis()
    ax.set_xlim(all_start - padding, all_end + padding)
    ax.set_title(
        "A  Reliable single-regime samples (n=58)",
        loc="left",
        fontweight="bold",
        pad=8,
    )
    ax.set_ylabel("Sample")
    ax.tick_params(axis="x", labelbottom=False)
    ax.grid(axis="y", visible=False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    regime_handles = []
    for regime in ("low_40_60", "120_like", "high_gt120"):
        color, marker, label = REGIME_STYLE[regime]
        regime_handles.append(
            Line2D(
                [0],
                [0],
                color=color,
                marker=marker,
                markerfacecolor=color,
                markeredgecolor="white",
                linewidth=2.0,
                label=label,
            )
        )
    ax.legend(
        handles=regime_handles,
        ncol=3,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.005),
        fontsize=8.3,
    )

    ax = axes[1]
    y = np.arange(len(pd_plot))
    for index, row in pd_plot.iterrows():
        change = row["change_potential_absolute_V"]
        transition_half_width = row["transition_width_V"]
        ax.hlines(
            index,
            max(row["fit_start_V"], change - transition_half_width),
            min(row["fit_end_V"], change + transition_half_width),
            color=LIGHT_GREY,
            linewidth=6.2,
            alpha=0.85,
            zorder=1,
        )
        ax.hlines(
            index,
            row["fit_start_V"],
            change,
            color=BLUE,
            linewidth=2.4,
            linestyles="solid",
            zorder=2,
        )
        ax.hlines(
            index,
            change,
            row["fit_end_V"],
            color=ORANGE,
            linewidth=2.4,
            linestyles=(0, (4, 2)),
            zorder=2,
        )
        ax.scatter(
            [row["fit_start_V"]],
            [index],
            s=20,
            facecolors="white",
            edgecolors=BLUE,
            linewidths=0.9,
            zorder=3,
        )
        ax.scatter(
            [change],
            [index],
            s=24,
            marker="D",
            facecolors=INK,
            edgecolors="white",
            linewidths=0.45,
            zorder=4,
        )
        ax.scatter(
            [row["fit_end_V"]],
            [index],
            s=20,
            facecolors=ORANGE,
            edgecolors=ORANGE,
            linewidths=0.8,
            zorder=3,
        )
    ax.set_yticks(y)
    ax.set_yticklabels(
        [
            _sample_label(row.sample_record, row.curve_id)
            for row in pd_plot.itertuples()
        ],
        fontsize=7.0,
    )
    ax.invert_yaxis()
    ax.set_xlim(all_start - padding, all_end + padding)
    ax.set_title(
        "B  Potential-dependent samples (n=21)",
        loc="left",
        fontweight="bold",
        pad=8,
    )
    ax.set_xlabel("Recorded potential (V; unit inferred, reference unverified)")
    ax.set_ylabel("Sample")
    ax.grid(axis="y", visible=False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(
        handles=[
            Line2D([0], [0], color=BLUE, linewidth=2.4, label="Low-potential segment"),
            Line2D(
                [0],
                [0],
                color=ORANGE,
                linewidth=2.4,
                linestyle=(0, (4, 2)),
                label="High-potential segment",
            ),
            Line2D(
                [0],
                [0],
                color=INK,
                marker="D",
                linestyle="none",
                markersize=5,
                label="Change-point centre, c",
            ),
        ],
        ncol=3,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.005),
        fontsize=8.0,
    )

    figure.suptitle(
        "Potential windows used in OER Tafel refitting",
        x=0.12,
        y=0.985,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    figure.text(
        0.12,
        0.950,
        "Selected fitting branches are shown in full; dual-regime curves are split at the fitted smooth-transition centre c.",
        ha="left",
        va="top",
        fontsize=9.2,
        color=MID_GREY,
    )
    figure.text(
        0.12,
        0.028,
        "Caveat: the workbook potential header has no verified reference electrode or iR-correction metadata. "
        "For dual-regime curves, c is the centre of a smooth transition; the colored segments are not independently selected fit windows.",
        ha="left",
        va="bottom",
        fontsize=8.2,
        color=MID_GREY,
        wrap=True,
    )

    for suffix in ("png", "svg"):
        figure.savefig(
            output_dir / f"potential_window_overview.{suffix}",
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(figure)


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
            s=18,
            color=color,
            edgecolor="white",
            linewidth=0.35,
            alpha=0.8,
            zorder=3,
        )
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def _coverage_curve(
    starts: np.ndarray, ends: np.ndarray, grid: np.ndarray, denominator: int
) -> np.ndarray:
    covered = (grid[:, None] >= starts[None, :]) & (grid[:, None] <= ends[None, :])
    return covered.sum(axis=1) / denominator


def plot_window_distributions(
    single: pd.DataFrame, potential_dependent: pd.DataFrame, output_dir: Path
) -> pd.DataFrame:
    figure, axes = plt.subplots(2, 2, figsize=(11.2, 8.6), constrained_layout=False)
    figure.subplots_adjust(left=0.09, right=0.98, bottom=0.13, top=0.83, wspace=0.28, hspace=0.42)

    _box_strip(
        axes[0, 0],
        [
            single["fit_start_V"].to_numpy(float),
            potential_dependent["fit_start_V"].to_numpy(float),
            single["fit_end_V"].to_numpy(float),
            potential_dependent["fit_end_V"].to_numpy(float),
        ],
        ["Single\nstart", "PD\nstart", "Single\nend", "PD\nend"],
        [BLUE, ORANGE, BLUE, ORANGE],
        "Recorded potential (V)",
        seed=4201,
    )
    axes[0, 0].set_title("A  Recorded fitting-window bounds", loc="left", fontweight="bold")

    _box_strip(
        axes[0, 1],
        [
            single["fit_span_observed_V"].to_numpy(float),
            potential_dependent["fit_span_observed_V"].to_numpy(float),
        ],
        ["Single regime\n(n=58)", "Potential dependent\n(n=21)"],
        [BLUE, ORANGE],
        "Full fitting-window span (V)",
        seed=4202,
    )
    axes[0, 1].set_title("B  Full fitting-window spans", loc="left", fontweight="bold")

    ax = axes[1, 0]
    grid_min = min(single["fit_start_V"].min(), potential_dependent["fit_start_V"].min())
    grid_max = max(single["fit_end_V"].max(), potential_dependent["fit_end_V"].max())
    grid = np.linspace(grid_min, grid_max, 500)
    coverage_rows: list[dict[str, float | str]] = []

    series = [
        (
            "Reliable single-regime window",
            single["fit_start_V"].to_numpy(float),
            single["fit_end_V"].to_numpy(float),
            len(single),
            BLUE,
            "solid",
        ),
        (
            "PD low-potential segment",
            potential_dependent["fit_start_V"].to_numpy(float),
            potential_dependent["change_potential_absolute_V"].to_numpy(float),
            len(potential_dependent),
            GOLD,
            "solid",
        ),
        (
            "PD high-potential segment",
            potential_dependent["change_potential_absolute_V"].to_numpy(float),
            potential_dependent["fit_end_V"].to_numpy(float),
            len(potential_dependent),
            ORANGE,
            (0, (4, 2)),
        ),
    ]
    for label, starts, ends, denominator, color, linestyle in series:
        coverage = _coverage_curve(starts, ends, grid, denominator)
        ax.plot(grid, coverage, color=color, linewidth=2.1, linestyle=linestyle, label=label)
        coverage_rows.extend(
            {
                "recorded_potential_V": float(potential),
                "series": label,
                "coverage_fraction": float(fraction),
                "denominator_curves": int(denominator),
            }
            for potential, fraction in zip(grid, coverage, strict=True)
        )
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Recorded potential (V; reference unverified)")
    ax.set_ylabel("Fraction of cohort covered")
    ax.set_title("C  Potential coverage across curves", loc="left", fontweight="bold")
    ax.legend(fontsize=7.9, loc="upper right")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    ax = axes[1, 1]
    low = potential_dependent["low_window_span_V"].to_numpy(float)
    high = potential_dependent["high_window_span_V"].to_numpy(float)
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
        color=ORANGE,
        edgecolor="white",
        linewidth=0.4,
        zorder=2,
    )
    ax.hlines(np.median(low), 0.82, 1.18, color=INK, linewidth=1.6)
    ax.hlines(np.median(high), 1.82, 2.18, color=INK, linewidth=1.6)
    ax.text(1.20, np.median(low), f"median {np.median(low):.3f}", va="center", fontsize=7.8)
    ax.text(2.20, np.median(high), f"median {np.median(high):.3f}", va="center", fontsize=7.8)
    ax.set_xlim(0.65, 2.55)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Low-potential\nsegment", "High-potential\nsegment"])
    ax.set_ylabel("Segment span (V)")
    ax.set_title("D  Paired PD segment spans (n=21)", loc="left", fontweight="bold")
    ax.grid(axis="x", visible=False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    figure.suptitle(
        "Distribution and overlap of OER Tafel fitting windows",
        x=0.09,
        y=0.980,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    figure.text(
        0.09,
        0.938,
        "Points are curves; boxes show median and interquartile range. Coverage uses each cohort as its own denominator.",
        ha="left",
        va="top",
        fontsize=9.1,
        color=MID_GREY,
    )
    figure.text(
        0.09,
        0.035,
        "Recorded potential values are shown descriptively only: potential reference and iR-correction metadata are unverified. "
        "The PD split is at each curve's fitted smooth-transition centre c.",
        ha="left",
        va="bottom",
        fontsize=8.2,
        color=MID_GREY,
        wrap=True,
    )

    for suffix in ("png", "svg"):
        figure.savefig(
            output_dir / f"potential_window_distributions.{suffix}",
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(figure)
    return pd.DataFrame(coverage_rows)


def _metric_summary(
    frame: pd.DataFrame, cohort: str, metrics: list[str]
) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for metric in metrics:
        values = frame[metric].dropna().to_numpy(float)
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
    coverage: pd.DataFrame,
) -> None:
    combined.to_csv(output_dir / "potential_window_data.csv", index=False)
    coverage.to_csv(output_dir / "potential_window_coverage.csv", index=False)

    summary_rows = _metric_summary(
        single,
        "reliable_single_regime",
        ["fit_start_V", "fit_end_V", "fit_span_observed_V"],
    )
    summary_rows.extend(
        _metric_summary(
            potential_dependent,
            "potential_dependent",
            [
                "fit_start_V",
                "fit_end_V",
                "fit_span_observed_V",
                "change_potential_relative_V",
                "change_potential_absolute_V",
                "change_fraction_of_fit_window",
                "low_window_span_V",
                "high_window_span_V",
            ],
        )
    )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "potential_window_summary.csv", index=False)

    def metric(cohort: str, name: str, stat: str = "median") -> float:
        value = summary.loc[
            summary["cohort"].eq(cohort) & summary["metric"].eq(name), stat
        ]
        return float(value.iloc[0])

    metadata = {
        "source_run": str(run_dir.resolve()),
        "grain": "curve (sample-level single-regime cohort; curve-level potential-dependent cohort)",
        "cohort_counts": {
            "reliable_single_regime": int(len(single)),
            "potential_dependent": int(len(potential_dependent)),
        },
        "window_definition": {
            "full_window": "minimum to maximum binned potential in the selected monotonic fitting branch",
            "pd_low_window": "fit start to fitted change-point centre c",
            "pd_high_window": "fitted change-point centre c to fit end",
            "transition_note": "the two-regime model transitions smoothly around c; these are visualization segments, not independently selected fits",
        },
        "descriptive_medians": {
            "single_full_span_V": metric(
                "reliable_single_regime", "fit_span_observed_V"
            ),
            "pd_full_span_V": metric("potential_dependent", "fit_span_observed_V"),
            "pd_change_relative_V": metric(
                "potential_dependent", "change_potential_relative_V"
            ),
            "pd_change_absolute_recorded_V": metric(
                "potential_dependent", "change_potential_absolute_V"
            ),
            "pd_change_fraction_of_fit_window": metric(
                "potential_dependent", "change_fraction_of_fit_window"
            ),
            "pd_low_window_span_V": metric(
                "potential_dependent", "low_window_span_V"
            ),
            "pd_high_window_span_V": metric(
                "potential_dependent", "high_window_span_V"
            ),
        },
        "caveats": [
            "potential unit is inferred as V from numeric scale, not verified from the workbook header",
            "potential reference and iR-correction status are unavailable or unverified",
            "absolute recorded potential comparisons are descriptive and do not establish a universal OER threshold",
            "potential-dependent flags are exploratory screening results",
        ],
    }
    (output_dir / "potential_window_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    readme = f"""# OER Tafel potential-window visualization

Source run: `{run_dir.resolve()}`

## Cohorts

- Reliable sample-level single-regime candidates: **{len(single)}**
- Potential-dependent curves: **{len(potential_dependent)}**

## Window definitions

- Full window: minimum to maximum binned potential on the selected monotonic fitting branch.
- Potential-dependent low segment: fit start to fitted change-point centre `c`.
- Potential-dependent high segment: `c` to fit end.
- The two-regime equation changes smoothly around `c`; the colored split is a visualization convention, not two independently selected fitting windows.

## Files

- `potential_window_overview.png/.svg`: curve-by-curve interval atlas.
- `potential_window_distributions.png/.svg`: bounds, spans, coverage and paired low/high segment widths.
- `potential_window_data.csv`: curve-level source table.
- `potential_window_summary.csv`: descriptive statistics.
- `potential_window_coverage.csv`: data behind the coverage curves.
- `potential_window_metadata.json`: definitions and caveats.

## Critical caveat

The potential column is inferred to be in volts from its numeric scale, while the reference electrode and iR-correction status are not verified. Recorded absolute potentials are therefore descriptive only and must not be used to define a universal low/high OER potential threshold without source-level verification.
"""
    (output_dir / "README.md").write_text(readme, encoding="utf-8")


def build(run_dir: Path, output_dir: Path) -> None:
    _configure_matplotlib()
    output_dir.mkdir(parents=True, exist_ok=True)
    single, potential_dependent, combined = load_window_data(run_dir)
    plot_window_overview(single, potential_dependent, output_dir)
    coverage = plot_window_distributions(single, potential_dependent, output_dir)
    write_outputs(
        run_dir,
        output_dir,
        single,
        potential_dependent,
        combined,
        coverage,
    )
    print(f"Potential-window output directory: {output_dir.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize reliable single-regime and potential-dependent OER Tafel windows."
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
        else run_dir / "potential_window_analysis"
    )
    build(run_dir, output_dir)


if __name__ == "__main__":
    main()
