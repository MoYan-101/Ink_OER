#!/usr/bin/env python3
"""Merge the two allowed Limaye Equation-2 sampling attempts.

Selection is deterministic: retain attempt 1 when it passed diagnostics;
otherwise use attempt 2.  Records that fail both attempts remain explicitly
flagged and are excluded from the converged comparison figures.  A third
automatic seed/attempt is forbidden.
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
from scipy.stats import gaussian_kde, spearmanr


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ATTEMPT1 = (
    ROOT
    / "Tafel_refitting/outputs/"
    "20260723_contiguous_increase_limaye_eq2_sensitivity_v1"
)
DEFAULT_ATTEMPT2 = (
    ROOT
    / "Tafel_refitting/outputs/"
    "20260723_contiguous_increase_limaye_eq2_sensitivity_retry2_v1"
)
DEFAULT_OUTPUT = (
    ROOT
    / "Tafel_refitting/outputs/"
    "20260723_contiguous_increase_limaye_eq2_sensitivity_merged_v1"
)
COMPLETE = "bayesian_sampling_complete"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt1-dir", type=Path, default=DEFAULT_ATTEMPT1)
    parser.add_argument("--attempt2-dir", type=Path, default=DEFAULT_ATTEMPT2)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_attempt(path: Path) -> tuple[pd.DataFrame, dict[str, object]]:
    summary_path = path / "target_summary.csv"
    status_path = path / "completion_status.json"
    if not summary_path.is_file() or not status_path.is_file():
        raise FileNotFoundError(f"Incomplete attempt directory: {path}")
    frame = pd.read_csv(summary_path).sort_values("sample_record").reset_index(
        drop=True
    )
    status = json.loads(status_path.read_text(encoding="utf-8"))
    return frame, status


def merge_attempts(
    attempt1: pd.DataFrame, attempt2: pd.DataFrame
) -> pd.DataFrame:
    if len(attempt1) != 97 or len(attempt2) != 97:
        raise ValueError("Both attempt summaries must retain all 97 audit rows")
    if not attempt1[["sample_record", "curve_id"]].equals(
        attempt2[["sample_record", "curve_id"]]
    ):
        raise ValueError("Attempt record/curve backbones differ")
    merged = attempt1.copy().set_index("sample_record", drop=False)
    merged["selected_sampling_attempt"] = np.where(
        merged["fit_status"].eq(COMPLETE), 1, np.nan
    )
    retry = attempt2.loc[attempt2["fit_status"].eq(COMPLETE)].copy().set_index(
        "sample_record", drop=False
    )
    initial_pass = merged["sampler_diagnostics_pass"].fillna(False).astype(bool)
    for record, row in retry.iterrows():
        if not bool(initial_pass.loc[record]):
            for column in attempt2.columns:
                merged.loc[record, column] = row[column]
            merged.loc[record, "selected_sampling_attempt"] = 2
    complete = merged["fit_status"].eq(COMPLETE)
    converged = complete & merged["sampler_diagnostics_pass"].fillna(False).astype(
        bool
    )
    boundary = merged["posterior_prior_boundary_warning"].fillna(False).astype(bool)
    merged["sensitivity_converged"] = converged
    merged["sensitivity_converged_without_prior_boundary_warning"] = (
        converged & ~boundary
    )
    merged["automatic_retry_count"] = np.where(
        merged["selected_sampling_attempt"].eq(2), 1, 0
    )
    merged["third_automatic_attempt_forbidden"] = True
    return merged.reset_index(drop=True).sort_values("sample_record")


def summarize_scope(frame: pd.DataFrame, mask: pd.Series) -> dict[str, object]:
    selected = frame.loc[mask].copy()
    local = selected["local_linear_median_mV_dec"].to_numpy(dtype=float)
    limaye = selected["posterior_slope_median_mV_dec"].to_numpy(dtype=float)
    delta = limaye - local
    return {
        "record_count": int(len(selected)),
        "local_linear_median_mV_dec": float(np.median(local)),
        "limaye_eq2_median_mV_dec": float(np.median(limaye)),
        "median_paired_delta_eq2_minus_local_mV_dec": float(np.median(delta)),
        "median_absolute_paired_delta_mV_dec": float(np.median(np.abs(delta))),
        "spearman_rho": float(spearmanr(local, limaye).statistic),
        "local_linear_above_500_count": int(np.sum(local > 500)),
        "limaye_eq2_above_500_count": int(np.sum(limaye > 500)),
    }


def positive_kde(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    logged = np.log10(values)
    grid = np.geomspace(
        10 ** (logged.min() - 0.22), 10 ** (logged.max() + 0.22), 900
    )
    density = gaussian_kde(logged, bw_method="scott")(np.log10(grid))
    return grid, density / (grid * np.log(10.0))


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
        }
    )


def write_figures(output: Path, frame: pd.DataFrame) -> None:
    apply_style()
    selected = frame.loc[frame["sensitivity_converged"]].copy()
    local = selected["local_linear_median_mV_dec"].to_numpy(dtype=float)
    limaye = selected["posterior_slope_median_mV_dec"].to_numpy(dtype=float)
    local_grid, local_density = positive_kde(local)
    limaye_grid, limaye_density = positive_kde(limaye)

    fig, ax = plt.subplots(figsize=(8.3, 5.5))
    ax.plot(
        local_grid,
        local_density,
        color="#0F4D92",
        lw=2.5,
        label="Bayesian local line",
    )
    ax.fill_between(local_grid, local_density, color="#3775BA", alpha=0.15)
    ax.plot(
        limaye_grid,
        limaye_density,
        color="#B64342",
        lw=2.5,
        label="Limaye Equation 2",
    )
    ax.fill_between(limaye_grid, limaye_density, color="#E9A6A1", alpha=0.17)
    ax.set_xscale("log")
    ticks = [30, 40, 60, 100, 200, 400, 600]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(20, 700)
    ax.set_xlabel(r"Bayesian Tafel slope (mV dec$^{-1}$)")
    ax.set_ylabel("Probability density")
    ax.set_title(
        "Strict contiguous-increase windows: Bayesian model comparison\n"
        f"Converged paired records (n = {len(selected)})",
        loc="left",
        fontweight="bold",
    )
    ax.legend()
    fig.text(
        0.12,
        0.015,
        "Seven records failed the registered sampler diagnostics after the "
        "single allowed retry and are excluded.",
        fontsize=8.7,
        color="#4D4D4D",
    )
    fig.subplots_adjust(left=0.12, right=0.98, top=0.82, bottom=0.17)
    fig.savefig(output / "converged_local_linear_vs_limaye_eq2_kde.png", dpi=300)
    fig.savefig(output / "converged_local_linear_vs_limaye_eq2_kde.pdf")
    plt.close(fig)

    limit = float(max(local.max(), limaye.max()) * 1.06)
    fig, ax = plt.subplots(figsize=(6.2, 6.0))
    warning = selected[
        "posterior_prior_boundary_warning"
    ].fillna(False).astype(bool)
    ax.scatter(
        local[~warning],
        limaye[~warning],
        s=38,
        alpha=0.76,
        color="#0F4D92",
        label="No prior-boundary warning",
    )
    ax.scatter(
        local[warning],
        limaye[warning],
        s=44,
        alpha=0.85,
        color="#B64342",
        marker="s",
        label="Prior-boundary warning",
    )
    ax.plot([0, limit], [0, limit], color="#767676", ls="--", lw=1.5)
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"Bayesian local-line slope (mV dec$^{-1}$)")
    ax.set_ylabel(r"Limaye Equation-2 slope (mV dec$^{-1}$)")
    ax.set_title(
        f"Paired model-form sensitivity (n = {len(selected)})",
        loc="left",
        fontweight="bold",
    )
    ax.legend(fontsize=9)
    fig.tight_layout(pad=1.6)
    fig.savefig(
        output / "converged_local_linear_vs_limaye_eq2_scatter.png", dpi=300
    )
    fig.savefig(output / "converged_local_linear_vs_limaye_eq2_scatter.pdf")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    attempt1, status1 = load_attempt(args.attempt1_dir.resolve())
    attempt2, status2 = load_attempt(args.attempt2_dir.resolve())
    merged = merge_attempts(attempt1, attempt2)
    merged.to_csv(output / "target_summary.csv", index=False)

    complete = merged["fit_status"].eq(COMPLETE)
    converged = merged["sensitivity_converged"]
    strict = merged["sensitivity_converged_without_prior_boundary_warning"]
    persistent = merged.loc[complete & ~converged, "sample_record"].astype(int).tolist()
    boundary = merged.loc[
        converged
        & merged["posterior_prior_boundary_warning"].fillna(False).astype(bool),
        "sample_record",
    ].astype(int).tolist()
    summary = {
        "analysis_role": "paired_model_form_sensitivity_not_canonical",
        "canonical_target_modified": False,
        "source_records": 97,
        "strict_window_supported_records": 95,
        "unsupported_records": [23, 74],
        "sampling_complete_records": int(complete.sum()),
        "sampler_converged_records_after_two_attempts": int(converged.sum()),
        "persistent_sampler_diagnostic_failure_records": persistent,
        "converged_prior_boundary_warning_records": boundary,
        "converged_without_prior_boundary_warning_records": int(strict.sum()),
        "automatic_sampling_attempt_cap": 2,
        "third_automatic_seed_forbidden": True,
        "all_95_descriptive": summarize_scope(merged, complete),
        "converged_88": summarize_scope(merged, converged),
        "converged_without_prior_boundary_warning": summarize_scope(
            merged, strict
        ),
        "attempt1_status": status1,
        "attempt2_status": status2,
        "source_hashes": {
            "attempt1_target_summary_sha256": sha256_file(
                args.attempt1_dir / "target_summary.csv"
            ),
            "attempt2_target_summary_sha256": sha256_file(
                args.attempt2_dir / "target_summary.csv"
            ),
        },
    }
    (output / "comparison_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    comparison_columns = [
        "sample_record",
        "curve_id",
        "local_linear_median_mV_dec",
        "posterior_slope_median_mV_dec",
        "posterior_slope_hdi_low_mV_dec",
        "posterior_slope_hdi_high_mV_dec",
        "eq2_minus_local_linear_mV_dec",
        "selected_sampling_attempt",
        "sensitivity_converged",
        "posterior_prior_boundary_warning",
    ]
    merged.loc[complete, comparison_columns].to_csv(
        output / "paired_comparison.csv", index=False
    )
    draw_frames = [
        pd.read_csv(path)
        for path in merged.loc[
            converged, "slope_draws_path"
        ].dropna().map(Path)
        if path.is_file()
    ]
    pd.concat(draw_frames, ignore_index=True).to_csv(
        output / "converged_posterior_slope_draws.csv.gz",
        index=False,
        compression="gzip",
    )
    write_figures(output, merged)
    (output / "README.md").write_text(
        f"""# Merged strict-window Limaye Equation-2 sensitivity

This package combines the two allowed sampling attempts. Attempt 1 is retained
when it passed the registered diagnostics; otherwise attempt 2 (2000 tune,
target_accept 0.99) is selected. No third automatic seed is allowed.

- Source records: 97
- Strict-window support: 95
- Unsupported: Records 23 and 74
- Sampler converged after at most two attempts: {int(converged.sum())}/95
- Persistent diagnostic failures: {', '.join(map(str, persistent))}
- Converged without prior-boundary warning: {int(strict.sum())}/95

The main KDE and scatter use the {int(converged.sum())} converged paired
records. The full 95-record descriptive summary is retained in
`comparison_summary.json`, but the seven persistent failures must not be
treated as validated Equation-2 targets.

This remains a model-form sensitivity and does not update `RESULTS/`,
canonical data, ML exports, or the registered output target.
""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
