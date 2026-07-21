#!/usr/bin/env python3
"""Compare the Bayesian exact-2 mA target with a raw local OLS slope.

The Bayesian target is retained unchanged.  The observation-facing comparator
is fitted directly to QC-selected raw digitized points in the log-symmetric
1--4 mA cm^-2 window around 2 mA cm^-2.  Exact duplicate current levels are
collapsed to their median potential before ordinary least squares so that
digitization duplicates do not receive extra weight.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import numpy as np
import pandas as pd
from scipy.stats import linregress, spearmanr


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "Tafel_refitting" / "src"))

from tafel_refit.data import load_inputs  # noqa: E402
from tafel_refit.preprocess import preprocess_curve  # noqa: E402


TARGET_CURRENT = 2.0
WINDOW_LOW = 1.0
WINDOW_HIGH = 4.0
MIN_UNIQUE_CURRENT_LEVELS = 3
MIN_WINDOW_LOG_SPAN_DEC = 0.30
LOW_R2_THRESHOLD = 0.90

PALETTE = {
    "blue_main": "#0F4D92",
    "red_strong": "#B64342",
    "neutral": "#767676",
    "teal": "#42949E",
    "violet": "#9A4D8E",
}

MODEL_ORDER = [
    "linear",
    "paper_single_plateau",
    "two_regime_plateau",
    "single_background_plateau",
    "two_regime_background_plateau",
]

MODEL_LABELS = {
    "linear": "Linear",
    "paper_single_plateau": "Single +\nplateau",
    "two_regime_plateau": "Two-regime +\nplateau",
    "single_background_plateau": "Single + bg +\nplateau",
    "two_regime_background_plateau": "Two-regime + bg +\nplateau",
}

MODEL_COLORS = {
    "linear": PALETTE["neutral"],
    "paper_single_plateau": PALETTE["blue_main"],
    "two_regime_plateau": PALETTE["teal"],
    "single_background_plateau": PALETTE["red_strong"],
    "two_regime_background_plateau": PALETTE["violet"],
}

MODEL_MARKERS = {
    "linear": "o",
    "paper_single_plateau": "s",
    "two_regime_plateau": "D",
    "single_background_plateau": "^",
    "two_regime_background_plateau": "P",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workbook",
        type=Path,
        default=REPO_ROOT / "Data/Data for refitting/Tafel_fitting_0703.xlsx",
    )
    parser.add_argument(
        "--mapping",
        type=Path,
        default=REPO_ROOT / "Data/Data_ink_0523.csv",
    )
    parser.add_argument(
        "--canonical-master",
        type=Path,
        default=REPO_ROOT / "Data/canonical_97/master.csv",
    )
    parser.add_argument(
        "--refit-config",
        type=Path,
        default=REPO_ROOT / "Tafel_refitting/config/default.json",
    )
    parser.add_argument(
        "--draws",
        type=Path,
        default=REPO_ROOT / "Data/canonical_97/posterior_draws_at_2mA.csv.gz",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=REPO_ROOT / "Data/canonical_97/target_registry.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            REPO_ROOT
            / "RESULTS/03_TARGET_COMPARISON/latent_vs_apparent_slope_at_2mA.png"
        ),
    )
    return parser.parse_args()


def load_bayesian_summary(draws_path: Path, metadata_path: Path) -> pd.DataFrame:
    draws = pd.read_csv(
        draws_path,
        usecols=["curve_id", "kinetic_slope_mV_dec"],
    )
    draw_medians = (
        draws.groupby("curve_id", as_index=False)
        .agg(bayesian_median_mV_dec=("kinetic_slope_mV_dec", "median"))
    )
    metadata = pd.read_csv(
        metadata_path,
        usecols=[
            "record_id",
            "curve_id",
            "selected_model",
            "target_name",
            "target_eligible",
            "posterior_target_supported",
            "target_value_mV_dec",
            "target_interval_low_mV_dec",
            "target_interval_high_mV_dec",
        ],
    )
    supported = metadata.loc[
        metadata["target_name"].eq("b_refit_at_2mA_mV_dec")
        & metadata["target_eligible"]
        & metadata["posterior_target_supported"]
    ].copy()
    summary = supported.merge(
        draw_medians,
        on="curve_id",
        how="inner",
        validate="one_to_one",
    )
    if len(summary) != 89:
        raise ValueError(
            "Expected 89 supported Bayesian exact-2 mA targets; "
            f"found {len(summary)}"
        )
    difference = np.abs(
        summary["target_value_mV_dec"] - summary["bayesian_median_mV_dec"]
    )
    if float(difference.max()) > 1e-9:
        raise ValueError("Posterior-draw medians disagree with Bayesian target metadata")
    if summary["selected_model"].isna().any():
        raise ValueError("Selected-model metadata is missing")
    return summary.drop(
        columns=[
            "target_name",
            "target_eligible",
            "posterior_target_supported",
            "target_value_mV_dec",
        ]
    )


def fit_raw_local_slopes(
    workbook_path: Path,
    mapping_path: Path,
    canonical_master_path: Path,
    config_path: Path,
) -> pd.DataFrame:
    bundle = load_inputs(
        workbook_path,
        mapping_path,
        canonical_master_path,
        config_path,
    )
    rows: list[dict[str, object]] = []
    for _, manifest_row in bundle.manifest.iterrows():
        curve_id = str(manifest_row["curve_id"])
        record_id = int(manifest_row["sample_record"])
        curve_points = bundle.raw_points.loc[
            bundle.raw_points["curve_id"].eq(curve_id)
        ]
        processed = preprocess_curve(manifest_row, curve_points, bundle.config)
        raw = processed.raw_points.loc[
            processed.raw_points["used_for_log_fit"],
            ["current_raw", "potential_raw"],
        ].dropna()
        raw = raw.loc[raw["current_raw"] > 0].copy()

        current_unit = str(manifest_row["current_unit_raw"])
        current_min = float(raw["current_raw"].min()) if len(raw) else np.nan
        current_max = float(raw["current_raw"].max()) if len(raw) else np.nan
        target_bracketed = bool(
            len(raw)
            and current_min <= TARGET_CURRENT
            and current_max >= TARGET_CURRENT
        )
        local = raw.loc[
            raw["current_raw"].between(WINDOW_LOW, WINDOW_HIGH, inclusive="both")
        ]
        # Pixel digitization can create repeated x levels.  Collapse only exact
        # duplicates; otherwise use the original observation coordinates.
        local_levels = (
            local.groupby("current_raw", as_index=False)
            .agg(potential_raw=("potential_raw", "median"))
            .sort_values("current_raw")
        )
        n_unique = int(local_levels["current_raw"].nunique())
        local_target_bracketed = bool(
            n_unique
            and float(local_levels["current_raw"].min()) <= TARGET_CURRENT
            and float(local_levels["current_raw"].max()) >= TARGET_CURRENT
        )
        log_span = (
            float(
                np.log10(local_levels["current_raw"].max())
                - np.log10(local_levels["current_raw"].min())
            )
            if n_unique >= 2
            else np.nan
        )
        supported = bool(
            current_unit == "unknown_current_density"
            and target_bracketed
            and local_target_bracketed
            and n_unique >= MIN_UNIQUE_CURRENT_LEVELS
            and log_span >= MIN_WINDOW_LOG_SPAN_DEC
        )
        row: dict[str, object] = {
            "record_id_raw": record_id,
            "curve_id": curve_id,
            "raw_local_supported": supported,
            "raw_n_points": int(len(local)),
            "raw_n_unique_current": n_unique,
            "raw_window_log_span_dec": log_span,
        }
        if supported:
            regression = linregress(
                np.log10(local_levels["current_raw"].to_numpy(dtype=float)),
                local_levels["potential_raw"].to_numpy(dtype=float),
            )
            row.update(
                raw_local_slope_mV_dec=1000.0 * float(regression.slope),
                raw_local_r2=float(regression.rvalue**2),
                raw_local_slope_se_mV_dec=1000.0 * float(regression.stderr),
            )
        rows.append(row)

    summary = pd.DataFrame(rows)
    if len(summary) != 97:
        raise ValueError(f"Expected 97 canonical curves; found {len(summary)}")
    if int(summary["raw_local_supported"].sum()) != 91:
        raise ValueError(
            "Expected 91 raw curves to support the local 2 mA comparison; "
            f"found {int(summary['raw_local_supported'].sum())}"
        )
    return summary


def build_paired_summary(
    bayesian: pd.DataFrame,
    raw_local: pd.DataFrame,
) -> pd.DataFrame:
    paired = bayesian.merge(
        raw_local.loc[raw_local["raw_local_supported"]],
        on="curve_id",
        how="inner",
        validate="one_to_one",
    )
    if len(paired) != 89:
        raise ValueError(f"Expected 89 paired records; found {len(paired)}")
    if not paired["record_id"].eq(paired["record_id_raw"]).all():
        raise ValueError("Canonical record IDs disagree between Bayesian and raw data")
    paired["raw_to_bayesian_ratio"] = (
        paired["raw_local_slope_mV_dec"] / paired["bayesian_median_mV_dec"]
    )
    paired["absolute_relative_difference"] = np.abs(
        paired["raw_local_slope_mV_dec"] - paired["bayesian_median_mV_dec"]
    ) / paired["bayesian_median_mV_dec"]
    paired["absolute_log_ratio"] = np.abs(
        np.log(paired["raw_to_bayesian_ratio"])
    )
    paired["low_raw_r2"] = paired["raw_local_r2"] < LOW_R2_THRESHOLD
    numeric = paired[
        [
            "bayesian_median_mV_dec",
            "raw_local_slope_mV_dec",
            "raw_to_bayesian_ratio",
        ]
    ].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or (numeric <= 0).any():
        raise ValueError("Paired slopes and ratios must be finite and positive")
    return paired


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 11.5,
            "axes.linewidth": 1.7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
            "xtick.major.width": 1.4,
            "ytick.major.width": 1.4,
            "xtick.major.size": 5,
            "ytick.major.size": 5,
        }
    )


def _scatter_by_model(ax: plt.Axes, paired: pd.DataFrame) -> None:
    for model_name in MODEL_ORDER:
        group = paired.loc[paired["selected_model"].eq(model_name)]
        high_quality = group.loc[~group["low_raw_r2"]]
        low_quality = group.loc[group["low_raw_r2"]]
        ax.scatter(
            high_quality["bayesian_median_mV_dec"],
            high_quality["raw_local_slope_mV_dec"],
            s=60,
            marker=MODEL_MARKERS[model_name],
            facecolor=MODEL_COLORS[model_name],
            edgecolor="white",
            linewidth=0.7,
            alpha=0.90,
            zorder=3,
        )
        ax.scatter(
            low_quality["bayesian_median_mV_dec"],
            low_quality["raw_local_slope_mV_dec"],
            s=74,
            marker=MODEL_MARKERS[model_name],
            facecolor=MODEL_COLORS[model_name],
            edgecolor="#171717",
            linewidth=1.5,
            alpha=0.96,
            zorder=4,
        )


def plot_parity(ax: plt.Axes, paired: pd.DataFrame) -> None:
    lower, upper = 28.0, 420.0
    ax.plot(
        [lower, upper],
        [lower, upper],
        color="#272727",
        linewidth=1.5,
        linestyle="--",
        zorder=1,
    )
    for model_name in MODEL_ORDER:
        group = paired.loc[paired["selected_model"].eq(model_name)]
        x = group["bayesian_median_mV_dec"].to_numpy(dtype=float)
        xerr = np.vstack(
            [
                x
                - group["target_interval_low_mV_dec"].to_numpy(dtype=float),
                group["target_interval_high_mV_dec"].to_numpy(dtype=float)
                - x,
            ]
        )
        ax.errorbar(
            x,
            group["raw_local_slope_mV_dec"],
            xerr=xerr,
            fmt="none",
            ecolor=MODEL_COLORS[model_name],
            elinewidth=0.75,
            alpha=0.24,
            capsize=0,
            zorder=2,
        )
    _scatter_by_model(ax, paired)

    label_rows = pd.concat(
        [
            paired.nlargest(5, "absolute_log_ratio"),
            paired.loc[paired["low_raw_r2"]],
        ]
    ).drop_duplicates("curve_id")
    for ordinal, row in enumerate(label_rows.itertuples(index=False)):
        above = row.raw_local_slope_mV_dec >= row.bayesian_median_mV_dec
        offset_y = 6 if above else -10
        if ordinal % 2:
            offset_y += 3 if above else -3
        ax.annotate(
            f"R{int(row.record_id)}",
            xy=(row.bayesian_median_mV_dec, row.raw_local_slope_mV_dec),
            xytext=(5, offset_y),
            textcoords="offset points",
            fontsize=8.5,
            va="bottom" if above else "top",
            color="#272727",
        )

    ticks = [30, 50, 100, 200, 400]
    plain_number = FuncFormatter(lambda value, _: f"{value:g}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(plain_number)
    ax.yaxis.set_major_formatter(plain_number)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(
        "Bayesian kinetic-like slope at 2 mA cm$^{-2}$\n"
        "(posterior median, mV dec$^{-1}$)"
    )
    ax.set_ylabel(
        "Raw local apparent slope\n"
        "(OLS over 1–4 mA cm$^{-2}$, mV dec$^{-1}$)"
    )
    ax.set_title("a  Paired record-level comparison", loc="left", fontweight="bold")
    rho = float(
        spearmanr(
            paired["bayesian_median_mV_dec"],
            paired["raw_local_slope_mV_dec"],
        ).statistic
    )
    median_relative = 100.0 * float(
        paired["absolute_relative_difference"].median()
    )
    ax.text(
        0.04,
        0.96,
        f"n = {len(paired)}\nSpearman $\\rho$ = {rho:.2f}\n"
        f"Median |difference| = {median_relative:.1f}%",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.5,
        color="#3F3F3F",
    )


def plot_ratio_by_model(ax: plt.Axes, paired: pd.DataFrame) -> None:
    rng = np.random.default_rng(20260719)
    positions = np.arange(1, len(MODEL_ORDER) + 1)
    grouped = [
        paired.loc[paired["selected_model"].eq(model)].copy()
        for model in MODEL_ORDER
    ]
    grouped_values = [
        group["raw_to_bayesian_ratio"].to_numpy(dtype=float) for group in grouped
    ]
    box = ax.boxplot(
        grouped_values,
        positions=positions,
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#272727", "linewidth": 1.8},
        whiskerprops={"color": "#4D4D4D", "linewidth": 1.2},
        capprops={"color": "#4D4D4D", "linewidth": 1.2},
        boxprops={"color": "#272727", "linewidth": 1.2},
    )
    for patch, model_name in zip(box["boxes"], MODEL_ORDER, strict=True):
        patch.set_facecolor(MODEL_COLORS[model_name])
        patch.set_alpha(0.30)

    for position, model_name, group in zip(
        positions, MODEL_ORDER, grouped, strict=True
    ):
        jitter = rng.uniform(-0.17, 0.17, size=len(group))
        for low_quality, edgecolor, linewidth, size in (
            (False, "white", 0.55, 38),
            (True, "#171717", 1.35, 46),
        ):
            subset = group.loc[group["low_raw_r2"].eq(low_quality)]
            subset_jitter = jitter[group["low_raw_r2"].eq(low_quality).to_numpy()]
            ax.scatter(
                np.full(len(subset), position) + subset_jitter,
                subset["raw_to_bayesian_ratio"],
                s=size,
                marker=MODEL_MARKERS[model_name],
                facecolor=MODEL_COLORS[model_name],
                edgecolor=edgecolor,
                linewidth=linewidth,
                alpha=0.88,
                zorder=3,
            )
    ax.axhline(1.0, color="#272727", linewidth=1.5, linestyle="--", zorder=1)
    ax.set_yscale("log")
    ax.set_ylim(0.25, 4.0)
    ratio_ticks = [0.25, 0.5, 1.0, 2.0, 4.0]
    ax.yaxis.set_major_locator(FixedLocator(ratio_ticks))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    axis_labels = [
        f"{MODEL_LABELS[model]}\n(n={len(group)})"
        for model, group in zip(MODEL_ORDER, grouped, strict=True)
    ]
    ax.set_xticks(positions, axis_labels)
    ax.tick_params(axis="x", labelsize=8.7)
    ax.set_ylabel("Raw local OLS / Bayesian posterior median")
    ax.set_title("b  Relative difference by Bayesian model", loc="left", fontweight="bold")
    overall_median = float(paired["raw_to_bayesian_ratio"].median())
    low_quality_n = int(paired["low_raw_r2"].sum())
    ax.text(
        0.03,
        0.96,
        f"Overall median ratio = {overall_median:.2f}×\n"
        f"Local OLS $R^2$ < 0.90: {low_quality_n} records",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.5,
        color="#3F3F3F",
    )


def build_figure(paired: pd.DataFrame, output_path: Path) -> None:
    apply_style()
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13.4, 6.2),
        gridspec_kw={"wspace": 0.31},
    )
    plot_parity(axes[0], paired)
    plot_ratio_by_model(axes[1], paired)

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker=MODEL_MARKERS[model],
            linestyle="none",
            markerfacecolor=MODEL_COLORS[model],
            markeredgecolor="white",
            markersize=8,
            label=MODEL_LABELS[model].replace("\n", " "),
        )
        for model in MODEL_ORDER
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.040),
        ncol=5,
        fontsize=9.0,
        handletextpad=0.45,
        columnspacing=1.25,
    )
    fig.suptitle(
        "Bayesian exact-2 mA target vs local slope from raw observations\n"
        "Paired comparison using a fixed, log-symmetric 1–4 mA cm$^{-2}$ window",
        fontsize=14.5,
        fontweight="bold",
        y=0.995,
    )
    fig.text(
        0.5,
        0.010,
        "QC-selected raw observations; exact duplicate current levels collapsed by median potential; "
        "no extrapolation. Black outlines: local OLS $R^2$ < 0.90.",
        ha="center",
        va="bottom",
        fontsize=8.7,
        color="#4D4D4D",
    )
    fig.subplots_adjust(top=0.82, bottom=0.23, left=0.085, right=0.985)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    bayesian = load_bayesian_summary(args.draws, args.metadata)
    raw_local = fit_raw_local_slopes(
        args.workbook,
        args.mapping,
        args.canonical_master,
        args.refit_config,
    )
    paired = build_paired_summary(bayesian, raw_local)
    build_figure(paired, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
