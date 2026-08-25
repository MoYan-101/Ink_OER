#!/usr/bin/env python3
"""Publish record-level KDEs for the two non-canonical uniform Equation-2 targets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, spearmanr


REPO_ROOT = Path(__file__).resolve().parents[2]
PRIMARY_DIR = (
    REPO_ROOT
    / "Tafel_refitting/outputs/20260723_uniform_equation2_dual_target_v1"
)
RETRY_DIR = (
    REPO_ROOT
    / "Tafel_refitting/outputs/20260723_uniform_equation2_paper_retry2_v2"
)
OUTPUT_DIR = REPO_ROOT / "RESULTS/03_TARGET_COMPARISON"

ETA_TARGET = "uniform_eq2_eta015"
PAPER_TARGET = "uniform_eq2_paper_replication"
TARGET_ORDER = (ETA_TARGET, PAPER_TARGET)
TARGET_LABELS = {
    ETA_TARGET: r"Equation 2, $\eta \geq 0.15$ V",
    PAPER_TARGET: "Equation 2, Limaye-style replication",
}
TARGET_TITLES = {
    ETA_TARGET: r"Uniform Equation 2 after $\eta \geq 0.15$ V",
    PAPER_TARGET: "Uniform Equation 2 — Limaye-style replication",
}
TARGET_COLORS = {
    ETA_TARGET: ("#0F4D92", "#3775BA"),
    PAPER_TARGET: ("#A6402D", "#D87559"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary-dir", type=Path, default=PRIMARY_DIR)
    parser.add_argument("--retry-dir", type=Path, default=RETRY_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return parser.parse_args()


def _as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.lower().eq("true")


def _read_results(directory: Path) -> pd.DataFrame:
    path = directory.resolve() / "target_results.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    required = {
        "sample_record",
        "curve_id",
        "target_id",
        "target_name",
        "fit_status",
        "posterior_slope_median_mV_dec",
        "posterior_slope_hdi_low_mV_dec",
        "posterior_slope_hdi_high_mV_dec",
        "sampler_diagnostics_pass",
        "max_r_hat",
        "min_ess_bulk",
        "divergences",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    if not frame["fit_status"].eq("bayesian_sampling_complete").all():
        raise ValueError(f"Every requested fit must be numerically complete in {path}")
    frame["source_results_file"] = str(path.relative_to(REPO_ROOT))
    return frame


def assemble_final_targets(primary_dir: Path, retry_dir: Path) -> pd.DataFrame:
    """Use attempt 1 except for its seven failures, which use the fixed retry."""

    primary = _read_results(primary_dir)
    primary = primary.loc[primary["target_id"].isin(TARGET_ORDER)].copy()
    counts = primary.groupby("target_id")["sample_record"].nunique().to_dict()
    if counts != {ETA_TARGET: 97, PAPER_TARGET: 97} or len(primary) != 194:
        raise ValueError(f"Expected 97 records per target in attempt 1; found {counts}")
    if primary.duplicated(["target_id", "sample_record"]).any():
        raise ValueError("Attempt 1 contains duplicate target/record rows")

    retry = _read_results(retry_dir)
    retry = retry.loc[retry["target_id"].eq(PAPER_TARGET)].copy()
    first_failed = set(
        primary.loc[
            primary["target_id"].eq(PAPER_TARGET)
            & ~_as_bool(primary["sampler_diagnostics_pass"]),
            "sample_record",
        ].astype(int)
    )
    retry_records = set(retry["sample_record"].astype(int))
    if retry_records != first_failed:
        raise ValueError(
            "Retry records must exactly match the attempt-1 diagnostic failures; "
            f"attempt 1={sorted(first_failed)}, retry={sorted(retry_records)}"
        )
    if retry.duplicated(["target_id", "sample_record"]).any():
        raise ValueError("Retry contains duplicate target/record rows")

    final = primary.copy()
    final["attempt_1_diagnostics_pass"] = _as_bool(
        final["sampler_diagnostics_pass"]
    )
    final["final_selected_attempt"] = 1
    final["retry_reason"] = ""

    retry_by_record = retry.set_index("sample_record", drop=False)
    replace_mask = final["target_id"].eq(PAPER_TARGET) & final["sample_record"].isin(
        retry_records
    )
    for idx in final.index[replace_mask]:
        record = int(final.at[idx, "sample_record"])
        replacement = retry_by_record.loc[record]
        attempt_1_pass = bool(final.at[idx, "attempt_1_diagnostics_pass"])
        for column in retry.columns:
            if column in final.columns:
                final.at[idx, column] = replacement[column]
        final.at[idx, "attempt_1_diagnostics_pass"] = attempt_1_pass
        final.at[idx, "final_selected_attempt"] = 2
        final.at[idx, "retry_reason"] = (
            "attempt_1_failed_registered_sampler_diagnostics"
        )

    final["sampler_diagnostics_pass"] = _as_bool(
        final["sampler_diagnostics_pass"]
    )
    final["analysis_role"] = "sensitivity_target_not_canonical"
    final["canonical_target_modified"] = False
    final["record_id"] = final["sample_record"].astype(int)

    values = pd.to_numeric(
        final["posterior_slope_median_mV_dec"], errors="coerce"
    )
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("All final target values must be finite and positive")
    if len(final) != 194 or final["sample_record"].nunique() != 97:
        raise ValueError("Final target table must contain two rows for each of 97 records")
    return final.sort_values(["target_id", "sample_record"]).reset_index(drop=True)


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


def log_space_kde(slopes: np.ndarray, limits: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Fit on log10(slope) and return density with respect to raw slope."""

    log_slopes = np.log10(slopes)
    grid = np.geomspace(limits[0], limits[1], 900)
    density = gaussian_kde(log_slopes, bw_method="scott")(
        np.log10(grid)
    ) / (grid * np.log(10.0))
    return grid, density


def _axis_ticks(upper: float) -> list[int]:
    candidates = [30, 40, 60, 80, 100, 150, 200, 300, 400, 600, 800, 1000]
    return [tick for tick in candidates if 25 <= tick <= upper]


def _configure_x_axis(ax: plt.Axes, limits: tuple[float, float]) -> None:
    ax.set_xscale("log")
    ax.set_xlim(*limits)
    ax.xaxis.set_major_locator(FixedLocator(_axis_ticks(limits[1])))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())


def _save_figure(fig: plt.Figure, output_stem: Path) -> None:
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output_stem.with_suffix(".png"),
        dpi=300,
        facecolor="white",
        bbox_inches="tight",
    )
    fig.savefig(
        output_stem.with_suffix(".pdf"),
        facecolor="white",
        bbox_inches="tight",
    )
    plt.close(fig)


def build_single_kde(
    target: pd.DataFrame,
    target_id: str,
    output_stem: Path,
    limits: tuple[float, float],
) -> None:
    slopes = target["posterior_slope_median_mV_dec"].to_numpy(float)
    passed = target["sampler_diagnostics_pass"].to_numpy(bool)
    grid, density = log_space_kde(slopes, limits)
    median = float(np.median(slopes))
    q1, q3 = np.quantile(slopes, [0.25, 0.75])
    line_color, fill_color = TARGET_COLORS[target_id]

    fig, ax = plt.subplots(figsize=(8.6, 5.7))
    ax.fill_between(grid, density, color=fill_color, alpha=0.23, linewidth=0)
    ax.plot(grid, density, color=line_color, linewidth=2.6, label="Log-space KDE")
    rug_height = density.max() * 0.037
    ax.vlines(
        slopes[passed],
        0,
        rug_height,
        color="#4D4D4D",
        alpha=0.32,
        linewidth=0.65,
        label="Record-level posterior medians",
    )
    if (~passed).any():
        ax.vlines(
            slopes[~passed],
            0,
            rug_height * 1.7,
            color="#B2182B",
            linewidth=1.6,
            label="Sampler diagnostic not passed",
        )
    ax.axvline(
        median,
        color="#272727",
        linestyle="--",
        linewidth=1.6,
        label=f"Median = {median:.1f} mV dec$^{{-1}}$",
    )
    _configure_x_axis(ax, limits)
    ax.set_ylim(bottom=0)
    ax.set_xlabel(r"Bayesian Tafel slope (mV dec$^{-1}$)")
    ax.set_ylabel("Probability density")
    ax.set_title(
        f"{TARGET_TITLES[target_id]}\n"
        "Posterior medians across all 97 curves",
        loc="left",
        fontsize=14,
        fontweight="bold",
        pad=14,
    )
    ax.text(
        0.98,
        0.95,
        f"n = {len(slopes)}\n"
        f"Diagnostics pass = {passed.sum()}/{len(slopes)}\n"
        f"IQR = {q1:.1f}–{q3:.1f} mV dec$^{{-1}}$\n"
        f"Range = {slopes.min():.1f}–{slopes.max():.1f} mV dec$^{{-1}}$",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=10.0,
        color="#3F3F3F",
    )
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.63), fontsize=9.1)
    fig.text(
        0.12,
        0.015,
        "KDE uses one posterior median per curve, is fitted after log10 transformation, "
        "and is converted back to the original slope scale.",
        ha="left",
        va="bottom",
        fontsize=8.5,
        color="#4D4D4D",
    )
    fig.subplots_adjust(left=0.12, right=0.98, top=0.81, bottom=0.18)
    _save_figure(fig, output_stem)


def build_overlay_kde(
    final: pd.DataFrame, output_stem: Path, limits: tuple[float, float]
) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    ymax = 0.0
    for target_id in TARGET_ORDER:
        values = final.loc[
            final["target_id"].eq(target_id), "posterior_slope_median_mV_dec"
        ].to_numpy(float)
        grid, density = log_space_kde(values, limits)
        ymax = max(ymax, float(density.max()))
        line_color, fill_color = TARGET_COLORS[target_id]
        median = float(np.median(values))
        ax.fill_between(grid, density, color=fill_color, alpha=0.13, linewidth=0)
        ax.plot(
            grid,
            density,
            color=line_color,
            linewidth=2.6,
            label=f"{TARGET_LABELS[target_id]} (median {median:.1f})",
        )
        ax.axvline(median, color=line_color, linestyle="--", linewidth=1.25, alpha=0.8)

    _configure_x_axis(ax, limits)
    ax.set_ylim(0, ymax * 1.13)
    ax.set_xlabel(r"Bayesian Tafel slope (mV dec$^{-1}$)")
    ax.set_ylabel("Probability density")
    ax.set_title(
        "How the two uniform Equation-2 targets differ\n"
        "Record-level posterior medians across the same 97 curves",
        loc="left",
        fontsize=14,
        fontweight="bold",
        pad=14,
    )
    ax.legend(loc="upper right", fontsize=9.5)
    fig.text(
        0.12,
        0.015,
        "Curves are positive-support log-space KDEs. The comparison changes the data window, "
        "likelihood, and prior together; it does not isolate one component causally.",
        ha="left",
        va="bottom",
        fontsize=8.5,
        color="#4D4D4D",
    )
    fig.subplots_adjust(left=0.12, right=0.98, top=0.81, bottom=0.18)
    _save_figure(fig, output_stem)


def build_summary(final: pd.DataFrame) -> dict[str, object]:
    targets: dict[str, object] = {}
    for target_id in TARGET_ORDER:
        group = final.loc[final["target_id"].eq(target_id)].copy()
        values = group["posterior_slope_median_mV_dec"].to_numpy(float)
        targets[target_id] = {
            "n": int(len(values)),
            "sampler_diagnostics_pass_n": int(group["sampler_diagnostics_pass"].sum()),
            "sampler_diagnostics_failed_records": group.loc[
                ~group["sampler_diagnostics_pass"], "sample_record"
            ].astype(int).tolist(),
            "median_mV_dec": float(np.median(values)),
            "mean_mV_dec": float(np.mean(values)),
            "q1_mV_dec": float(np.quantile(values, 0.25)),
            "q3_mV_dec": float(np.quantile(values, 0.75)),
            "minimum_mV_dec": float(np.min(values)),
            "maximum_mV_dec": float(np.max(values)),
            "count_gt_500_mV_dec": int(np.sum(values > 500)),
        }

    paired = final.pivot(
        index="sample_record", columns="target_id", values="posterior_slope_median_mV_dec"
    )
    difference = paired[PAPER_TARGET] - paired[ETA_TARGET]
    rho, p_value = spearmanr(paired[ETA_TARGET], paired[PAPER_TARGET])
    return {
        "analysis_role": "sensitivity_target_not_canonical",
        "canonical_target_modified": False,
        "final_selection_rule": (
            "attempt 1 for all fits except its seven paper-replication diagnostic "
            "failures; those use the single registered retry with tune=2000 and "
            "target_accept=0.99"
        ),
        "targets": targets,
        "paired_comparison": {
            "n": int(len(paired)),
            "paper_minus_eta015_median_mV_dec": float(np.median(difference)),
            "paper_minus_eta015_mean_mV_dec": float(np.mean(difference)),
            "paper_minus_eta015_q1_mV_dec": float(np.quantile(difference, 0.25)),
            "paper_minus_eta015_q3_mV_dec": float(np.quantile(difference, 0.75)),
            "spearman_rho": float(rho),
            "spearman_p_value_descriptive_only": float(p_value),
        },
    }


def main() -> None:
    args = parse_args()
    final = assemble_final_targets(args.primary_dir, args.retry_dir)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    final.to_csv(output_dir / "uniform_equation2_dual_target_values.csv", index=False)
    summary = build_summary(final)
    (output_dir / "uniform_equation2_dual_target_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    all_values = final["posterior_slope_median_mV_dec"].to_numpy(float)
    limits = (
        float(10 ** (np.log10(all_values.min()) - 0.18)),
        float(10 ** (np.log10(all_values.max()) + 0.18)),
    )
    apply_style()
    for target_id in TARGET_ORDER:
        group = final.loc[final["target_id"].eq(target_id)].copy()
        build_single_kde(
            group,
            target_id,
            output_dir / f"{target_id}_tafel_slope_kde",
            limits,
        )
    build_overlay_kde(
        final,
        output_dir / "uniform_equation2_target_kde_comparison",
        limits,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
