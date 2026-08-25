#!/usr/bin/env python3
"""Plot the candidate contiguous-increase Bayesian target distribution.

The KDE summarizes one posterior median per structurally supported record.
Posterior draws are deliberately not pooled because that would mix
within-record target uncertainty with the between-record distribution.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from scipy.stats import gaussian_kde


EXPECTED_POLICY_ID = "bayesian_first_supported_linear_eta015_contiguous_increase_v3"
EXPECTED_TARGET_NAME = "b_first_supported_apparent_tafel_mV_dec"
FIGURE_STEM = "contiguous_increase_bayesian_tafel_slope_kde"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--targets",
        type=Path,
        required=True,
        help="Candidate target_summary.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for PNG, PDF, KDE data, and metadata.",
    )
    return parser.parse_args()


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 13,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 2,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "xtick.major.width": 1.4,
            "ytick.major.width": 1.4,
            "xtick.major.size": 5,
            "ytick.major.size": 5,
        }
    )


def load_targets(path: Path) -> tuple[pd.DataFrame, np.ndarray, list[int]]:
    frame = pd.read_csv(path)
    required = {
        "policy_id",
        "target_name",
        "sample_record",
        "target_structurally_eligible",
        "posterior_target_median_mV_dec",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if len(frame) != 97 or frame["sample_record"].nunique() != 97:
        raise ValueError("Expected exactly 97 unique source records")
    if set(frame["policy_id"].dropna()) != {EXPECTED_POLICY_ID}:
        raise ValueError("Input does not use the frozen contiguous-increase v3 policy")
    if set(frame["target_name"].dropna()) != {EXPECTED_TARGET_NAME}:
        raise ValueError("Unexpected target name")

    eligible = frame["target_structurally_eligible"].astype(bool)
    values = pd.to_numeric(
        frame.loc[eligible, "posterior_target_median_mV_dec"], errors="raise"
    ).to_numpy(dtype=float)
    if len(values) < 3 or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("KDE requires at least three finite positive target values")
    unsupported = (
        frame.loc[~eligible, "sample_record"].astype(int).sort_values().tolist()
    )
    return frame, values, unsupported


def log_space_kde(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate positive-support density and express it on the raw slope scale."""

    log_values = np.log10(values)
    kde = gaussian_kde(log_values, bw_method="scott")
    lower = 10 ** (log_values.min() - 0.18)
    upper = 10 ** (log_values.max() + 0.18)
    grid = np.geomspace(lower, upper, 900)
    density = kde(np.log10(grid)) / (grid * np.log(10.0))
    return grid, density


def build_figure(
    values: np.ndarray,
    unsupported: list[int],
    output_dir: Path,
) -> dict[str, object]:
    apply_style()
    grid, density = log_space_kde(values)
    median = float(np.median(values))
    q1, q3 = (float(value) for value in np.quantile(values, [0.25, 0.75]))

    fig, ax = plt.subplots(figsize=(8.4, 5.5))
    ax.fill_between(grid, density, color="#3775BA", alpha=0.24, linewidth=0)
    ax.plot(
        grid,
        density,
        color="#0F4D92",
        linewidth=2.5,
        label="Log-space KDE",
    )
    ax.vlines(
        values,
        0,
        density.max() * 0.035,
        color="#4D4D4D",
        alpha=0.34,
        linewidth=0.65,
        label="Record-level posterior medians",
    )
    ax.axvline(
        median,
        color="#B64342",
        linestyle="--",
        linewidth=1.8,
        label=f"Median = {median:.1f} mV dec$^{{-1}}$",
    )

    ax.set_xscale("log")
    ticks = [30, 40, 60, 100, 200, 400, 500]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(25, 550)
    ax.set_ylim(bottom=0)
    ax.set_xlabel(
        "Contiguous-increase Bayesian apparent Tafel slope "
        "(mV dec$^{-1}$)"
    )
    ax.set_ylabel("Probability density")
    ax.set_title(
        "Candidate Bayesian target distribution\n"
        "Strict contiguous current increase at $\\eta \\geq 0.15$ V",
        loc="left",
        fontsize=14,
        fontweight="bold",
        pad=13,
    )
    ax.text(
        0.98,
        0.95,
        f"n = {len(values)}\n"
        f"IQR = {q1:.1f}\u2013{q3:.1f} mV dec$^{{-1}}$\n"
        f"Range = {values.min():.1f}\u2013{values.max():.1f} mV dec$^{{-1}}$",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=10.2,
        color="#3F3F3F",
    )
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.69), fontsize=9.4)
    fig.text(
        0.12,
        0.018,
        "KDE uses one posterior median per supported record; "
        f"Records {', '.join(map(str, unsupported))} are unsupported and excluded.",
        ha="left",
        va="bottom",
        fontsize=8.7,
        color="#4D4D4D",
    )
    fig.subplots_adjust(left=0.12, right=0.98, top=0.82, bottom=0.19)

    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / f"{FIGURE_STEM}.png"
    pdf_path = output_dir / f"{FIGURE_STEM}.pdf"
    fig.savefig(png_path, dpi=300, facecolor="white", bbox_inches="tight")
    fig.savefig(pdf_path, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    pd.DataFrame({"slope_mV_dec": grid, "probability_density": density}).to_csv(
        output_dir / f"{FIGURE_STEM}_data.csv", index=False
    )
    return {
        "policy_id": EXPECTED_POLICY_ID,
        "target_name": EXPECTED_TARGET_NAME,
        "estimand": "between_record_distribution_of_record_level_posterior_medians",
        "kde_method": "scipy_gaussian_kde_scott_bandwidth_on_log10_slope",
        "density_scale": "raw_mV_dec_inverse_after_change_of_variables",
        "source_record_count": 97,
        "included_record_count": int(len(values)),
        "unsupported_records": unsupported,
        "median_mV_dec": median,
        "q1_mV_dec": q1,
        "q3_mV_dec": q3,
        "minimum_mV_dec": float(values.min()),
        "maximum_mV_dec": float(values.max()),
        "png": png_path.name,
        "pdf": pdf_path.name,
    }


def main() -> None:
    args = parse_args()
    _, values, unsupported = load_targets(args.targets)
    metadata = build_figure(values, unsupported, args.output_dir)
    metadata_path = args.output_dir / f"{FIGURE_STEM}_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(args.output_dir / f"{FIGURE_STEM}.png")


if __name__ == "__main__":
    main()
