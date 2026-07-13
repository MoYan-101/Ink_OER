#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from sklearn.manifold import MDS

from knn_tafel_core import (
    ANCHORS,
    GowerBlockDistance,
    HIGH_SLOPE_ASSIGNMENT_THRESHOLD,
    HIGH_SLOPE_THRESHOLD,
    build_effective_blocks,
    prepare_data,
    resolve_weight_profile,
)


OKABE_ITO = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
}

PALETTE = {
    "low_40_60": OKABE_ITO["blue"],
    "120_like": OKABE_ITO["green"],
    "high_gt120": OKABE_ITO["vermillion"],
}
STACKED_REGIME_PALETTE = {
    "low_40_60": "#2F5EA8",
    "120_like": "#5F8DCC",
    "high_gt120": "#91B7E3",
}
REGIME_ORDER = ["low_40_60", "120_like", "high_gt120"]
REGIME_DISPLAY_LABELS = {
    "low_40_60": "Low-slope",
    "120_like": "Near-120-slope",
    "high_gt120": "High-slope",
}
GRAY = "#999999"
LIGHT_GRID = "#E6E6E6"

MAIN_CURATED_FIGURES = {
    "tafel_distribution_anchors.png",
    "tafel_anchor_distance_plot.png",
    "feature_screening_trajectory.png",
    "three_model_accuracy_comparison.png",
    "distance_tuning_accuracy_comparison.png",
    "distance_tuning_candidate_performance.png",
    "knn_confusion_matrix.png",
    "predicted_regime_summary.png",
    "permutation_importance_macro_f1_dotplot.png",
}

SUPPLEMENTARY_CURATED_FIGURES = {
    "grouped_permutation_importance.png",
    "ale_top_features_all_classes.png",
    "ale_top_features_high_gt120.png",
    "confidence_threshold_curve.png",
    "high_confidence_model_comparison.png",
    "mds_gower_map.png",
    "nearest_neighbor_distance_heatmap.png",
    "nearest_neighbor_descriptor_similarity_heatmap.png",
    "solvent_feature_correlation_heatmap.png",
    "catalyst_solvent_regime_heatmap.png",
    "feature_panel_screening_summary.png",
    "three_model_accuracy_comparison_paired_splits.png",
}

DUPLICATE_FIGURES = {
    "flat_vs_optuna_knn_comparison.png": "Duplicate alias of flat_vs_optuna_accuracy_comparison.png.",
}

LOW_INFORMATION_FIGURES = {
    "optuna_candidate_performance.png": "Skipped when optuna_candidates.csv has fewer than two valid candidates.",
    "feature_subset_screening_accuracy.png": "Skipped when feature_subset_screening_summary.csv has fewer than two subsets.",
    "engineered_feature_group_comparison.png": "Skipped when engineered feature deltas are all zero or near zero.",
}


def register_arial_font() -> None:
    for font_path in font_manager.findSystemFonts(fontext="ttf"):
        if "arial" in Path(font_path).name.lower():
            font_manager.fontManager.addfont(font_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Nature-style figures from a KNN Tafel training run directory."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, default=None)
    return parser.parse_args()


def setup_plot_style() -> None:
    register_arial_font()
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.sans-serif": ["Arial"],
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def finish_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ["bottom", "left"]:
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(0.8)
        ax.spines[side].set_color(OKABE_ITO["black"])
    ax.tick_params(width=0.8, length=3, color=OKABE_ITO["black"])


def save_figure(fig: plt.Figure, path: Path) -> None:
    stale_pdf_path = path.with_suffix(".pdf")
    if stale_pdf_path.exists():
        stale_pdf_path.unlink()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scaled_sizes(values: np.ndarray, min_size: float = 28, max_size: float = 150) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if len(values) == 0 or np.nanmax(values) == np.nanmin(values):
        return np.full(len(values), (min_size + max_size) / 2)
    norm = (values - np.nanmin(values)) / (np.nanmax(values) - np.nanmin(values))
    return max_size - norm * (max_size - min_size)


def short_feature_name(name: str, max_len: int = 44) -> str:
    replacements = {
        "nafion_solution_volume_ratio_uL_mgcat": "nafion_vol",
        "conductive_agent_loading_mg_cm2": "cond_loading",
        "conductive_agent_mass_mg": "cond_mass",
        "conductive_agent_type": "cond_type",
        "catalyst_loading_mg_cm2": "cat_loading",
        "catalyst_mass_mg": "cat_mass",
        "total_solvent_volume_uL": "total_solv_ul",
        "ultrasonication_time_min": "ultrasonic_min",
        "V_deionized_water": "V_water",
        "V_isopropanol": "V_IPA",
    }
    shortened = str(name)
    for old, new in replacements.items():
        shortened = shortened.replace(old, new)
    if len(shortened) > max_len:
        shortened = shortened[: max_len - 3] + "..."
    return shortened


FEATURE_PANEL_LABELS = {
    "ink_catalyst": "Catalyst and ink descriptors",
    "ink_catalyst_min_protocol_electrolyte": "Catalyst/ink with minimal protocol descriptors",
    "best11_no_catalyst_type": "Reduced panel without catalyst identity",
    "drop_acetone": "Reduced raw panel without acetone volume",
    "drop_total_solvent": "Reduced raw panel without total solvent volume",
    "drop_total_ultrasonication": "Reduced raw panel without total solvent/sonication",
    "drop_total_acetone_ultrasonication": "Reduced raw experimental panel",
    "drop_total_acetone_ultrasonication_min_protocol_electrolyte": "Minimal experimental descriptor panel",
    "phys_concentration_best11": "Concentration and dilution descriptors",
    "phys_deposition_best11": "Deposited-dose descriptors",
    "phys_transport_best11": "Transport/wetting proxy descriptors",
    "phys_categorical_best11": "Coarse catalyst/additive chemistry descriptors",
    "phys_solvent_composition_best11": "Solvent-composition descriptors",
    "phys_solvent_composition_core_best11": "Core solvent-composition descriptors",
    "phys_solvent_composition_best11_no_raw_volumes": "Solvent-composition descriptors without raw volumes",
    "phys_solvent_composition_core_no_raw_volumes": "Core solvent descriptors without raw volumes",
    "phys_solvent_composition_logratio_best11": "Solvent-ratio descriptors",
    "phys_catalyst_solvent_interaction_best11": "Catalyst-solvent interaction descriptors",
    "phys_catalyst_solvent_interaction_full_best11": "Extended catalyst-solvent interaction descriptors",
    "phys_catalyst_solvent_interaction_no_raw_volumes": "Catalyst-solvent interactions without raw volumes",
    "phys_compact_best11": "Compact physical descriptor panel",
    "phys_compact_drop_total_ultrasonication": "Compact panel without total solvent/sonication",
    "phys_compact_no_raw_solvent_volumes": "Compact chemistry-informed descriptor panel",
}


def feature_panel_label(feature_subset: str, max_len: int = 52) -> str:
    label = FEATURE_PANEL_LABELS.get(str(feature_subset), str(feature_subset).replace("_", " "))
    if len(label) <= max_len:
        return label
    words = label.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if current and len(candidate) > max_len:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return "\n".join(lines[:2])


def feature_panel_category(row: pd.Series) -> str:
    subset = str(row.get("feature_subset", ""))
    groups = str(row.get("engineered_feature_groups", ""))
    if str(row.get("subset_kind", "")) != "physical":
        return "Raw/reduced descriptors"
    if "compact" in subset:
        return "Compact physical panel"
    if "catalyst_solvent_interaction" in groups or "interaction" in subset:
        return "Catalyst-solvent interaction"
    if "solvent_composition" in groups or "solvent_composition" in subset:
        return "Solvent composition"
    return "Single-family physical descriptors"


def load_feature_screening_history(run_dir: Path, csv_dir: Path) -> tuple[pd.DataFrame, str]:
    candidate_paths = [csv_dir / "feature_subset_screening_summary.csv"]
    if run_dir.parent.exists():
        candidate_paths.extend(sorted(run_dir.parent.glob("*/csv/feature_subset_screening_summary.csv")))
    candidate_paths = list(dict.fromkeys(candidate_paths))

    best_summary = pd.DataFrame()
    best_source = ""
    best_score = (-1, -1)
    for path in candidate_paths:
        if not path.exists():
            continue
        try:
            summary = pd.read_csv(path)
        except Exception:
            continue
        required = {"feature_subset", "accuracy_mean", "feature_count"}
        if summary.empty or not required.issubset(summary.columns):
            continue
        unique_count = int(summary["feature_subset"].nunique())
        row_count = int(len(summary))
        score = (unique_count, row_count)
        if score > best_score:
            best_summary = summary.copy()
            best_source = path.parents[1].name if len(path.parents) > 1 else path.parent.name
            best_score = score

    if best_summary.empty:
        return best_summary, best_source
    best_summary["feature_screening_source_run"] = best_source
    return best_summary, best_source


def plot_tafel_distribution(dataset: pd.DataFrame, figure_dir: Path) -> None:
    y = dataset["tafel_slope_mV_dec_resolved"].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(3.8, 3.1))
    ax.hist(
        y,
        bins=18,
        color=OKABE_ITO["sky_blue"],
        edgecolor=OKABE_ITO["black"],
        linewidth=0.3,
        alpha=0.85,
    )
    for anchor in ANCHORS:
        ax.axvline(anchor, color=OKABE_ITO["black"], linewidth=0.8, linestyle="--")
        ax.text(anchor, ax.get_ylim()[1] * 0.96, f"{anchor}", rotation=90, va="top", ha="right")
    if HIGH_SLOPE_ASSIGNMENT_THRESHOLD not in ANCHORS:
        ax.axvline(HIGH_SLOPE_ASSIGNMENT_THRESHOLD, color=OKABE_ITO["vermillion"], linewidth=0.8)
        ax.text(
            HIGH_SLOPE_ASSIGNMENT_THRESHOLD,
            ax.get_ylim()[1] * 0.86,
            f"high > {HIGH_SLOPE_ASSIGNMENT_THRESHOLD:g}",
            rotation=90,
            va="top",
            ha="left",
            color=OKABE_ITO["vermillion"],
        )
    else:
        ax.axvline(HIGH_SLOPE_THRESHOLD, color=OKABE_ITO["vermillion"], linewidth=0.8)
    ax.set_xlabel("Tafel slope (mV dec$^{-1}$)")
    ax.set_ylabel("Records")
    ax.set_title("Reported Tafel slopes")
    finish_axes(ax)
    save_figure(fig, figure_dir / "tafel_distribution_anchors.png")


def scatter_by_regime(ax: plt.Axes, x: np.ndarray, y: np.ndarray, regimes: np.ndarray, sizes=None) -> None:
    for regime in ["low_40_60", "120_like", "high_gt120"]:
        mask = regimes == regime
        if not np.any(mask):
            continue
        ax.scatter(
            x[mask],
            y[mask],
            s=None if sizes is None else np.asarray(sizes)[mask],
            color=PALETTE.get(regime, GRAY),
            edgecolor=OKABE_ITO["black"],
            linewidth=0.3,
            alpha=0.82,
            label=regime,
        )


def plot_anchor_distance(dataset: pd.DataFrame, figure_dir: Path) -> None:
    sorted_df = dataset.sort_values("tafel_slope_mV_dec_resolved").reset_index(drop=True)
    y = sorted_df["tafel_slope_mV_dec_resolved"].to_numpy(dtype=float)
    regimes = sorted_df["hard_regime"].astype(str).to_numpy()
    dmin = sorted_df["dmin"].to_numpy(dtype=float)
    x = np.arange(len(sorted_df))
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    scatter_by_regime(ax, x, y, regimes, scaled_sizes(dmin))
    for anchor in ANCHORS:
        ax.axhline(anchor, color="#BDBDBD", linewidth=0.6, linestyle="--", zorder=0)
    ax.set_xlabel("Samples sorted by measured Tafel slope")
    ax.set_ylabel("Tafel slope (mV dec$^{-1}$)")
    ax.set_title("Anchor-relative Tafel regimes")
    ax.legend(frameon=False, loc="upper left")
    finish_axes(ax)
    save_figure(fig, figure_dir / "tafel_anchor_distance_plot.png")


def plot_mds_map(config: dict, figure_dir: Path) -> None:
    prepared = prepare_data(Path(config["data"]))
    feature_cols = [
        c for c in config["selected_feature_cols"] if c in prepared.typed_df.columns
    ]
    block_weights, feature_weights = resolve_weight_profile("equal")
    distance_model = GowerBlockDistance(
        feature_cols,
        [c for c in prepared.numeric_cols if c in feature_cols],
        [c for c in prepared.categorical_cols if c in feature_cols],
        build_effective_blocks(feature_cols),
        block_weights,
        feature_weights,
    ).fit(prepared.typed_df[feature_cols])
    distances = distance_model.pairwise(prepared.typed_df[feature_cols])
    embedding = MDS(
        n_components=2,
        metric="precomputed",
        n_init=4,
        init="random",
        random_state=int(config.get("random_seed", 42)),
        normalized_stress="auto",
    ).fit_transform(distances)
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    scatter_by_regime(
        ax,
        embedding[:, 0],
        embedding[:, 1],
        prepared.y_regime,
        scaled_sizes(prepared.derived["dmin"].to_numpy(dtype=float), 30, 120),
    )
    ax.set_xlabel("MDS 1")
    ax.set_ylabel("MDS 2")
    ax.set_title("Gower-distance map")
    ax.legend(frameon=False, loc="best")
    finish_axes(ax)
    save_figure(fig, figure_dir / "mds_gower_map.png")


def plot_confusion_matrix(csv_dir: Path, figure_dir: Path) -> None:
    prediction_path = csv_dir / "distance_tuning_selected_predictions.csv"
    if not prediction_path.exists():
        prediction_path = csv_dir / "optuna_selected_predictions.csv"
    predictions = pd.read_csv(prediction_path)
    cm = pd.crosstab(
        predictions["true_regime"],
        predictions["predicted_regime"],
    ).reindex(index=REGIME_ORDER, columns=REGIME_ORDER, fill_value=0)
    values = cm.to_numpy(dtype=float)
    labels = [REGIME_DISPLAY_LABELS[label] for label in REGIME_ORDER]
    fig, ax = plt.subplots(figsize=(3.8, 3.3))
    im = ax.imshow(values, cmap="Blues")
    threshold = float(np.nanmax(values)) * 0.55 if values.size else np.inf
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            color = "white" if values[i, j] > threshold else OKABE_ITO["black"]
            ax.text(
                j,
                i,
                f"{int(values[i, j])}",
                ha="center",
                va="center",
                fontsize=9,
                color=color,
            )
    ax.set_xticks(np.arange(len(labels)), labels=labels, rotation=0, ha="center")
    ax.set_yticks(np.arange(len(labels)), labels=labels)
    ax.tick_params(axis="x", pad=6)
    ax.tick_params(axis="y", labelrotation=90, pad=6)
    for label in ax.get_yticklabels():
        label.set_ha("center")
        label.set_va("center")
        label.set_rotation_mode("anchor")
    ax.set_xlabel("Predicted regime")
    ax.set_ylabel("True regime")
    ax.set_title("Metric-weighted Gower-kNN")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Count")
    finish_axes(ax)
    save_figure(fig, figure_dir / "knn_confusion_matrix.png")


def plot_optuna_candidates(csv_dir: Path, figure_dir: Path) -> None:
    path = csv_dir / "optuna_candidates.csv"
    if not path.exists():
        return
    candidates = pd.read_csv(path)
    valid = candidates.dropna(subset=["accuracy_mean"]).copy()
    if len(valid) < 2:
        return
    valid = valid.sort_values("trial_number")
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.plot(valid["trial_number"], valid["accuracy_mean"], color=OKABE_ITO["black"], linewidth=1.0)
    ax.scatter(valid["trial_number"], valid["accuracy_mean"], color=OKABE_ITO["blue"], s=22)
    best = valid.loc[valid["accuracy_mean"].idxmax()]
    ax.scatter([best["trial_number"]], [best["accuracy_mean"]], color=OKABE_ITO["vermillion"], s=48, zorder=4)
    ax.set_xlabel("Optuna trial")
    ax.set_ylabel("Repeated-CV accuracy")
    ax.set_title("Optuna candidate accuracy")
    ax.grid(axis="y", color=LIGHT_GRID, linewidth=0.4)
    finish_axes(ax)
    save_figure(fig, figure_dir / "optuna_candidate_performance.png")


def plot_distance_tuning_candidates(csv_dir: Path, figure_dir: Path) -> None:
    path = csv_dir / "distance_tuning_candidates.csv"
    if not path.exists():
        return
    candidates = pd.read_csv(path)
    if "accuracy_mean" not in candidates.columns or "trial_number" not in candidates.columns:
        return
    valid = candidates.dropna(subset=["accuracy_mean", "trial_number"]).copy()
    if len(valid) < 2:
        return
    valid = valid.sort_values("trial_number")
    recommended = (
        valid.get("recommended_replacement", pd.Series(False, index=valid.index))
        .astype(str)
        .str.lower()
        .isin({"true", "1", "yes"})
    )
    best = valid.loc[valid["accuracy_mean"].idxmax()]
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    ax.plot(
        valid["trial_number"],
        valid["accuracy_mean"],
        color="#BDBDBD",
        linewidth=0.7,
        zorder=1,
    )
    ax.scatter(
        valid.loc[~recommended, "trial_number"],
        valid.loc[~recommended, "accuracy_mean"],
        color=GRAY,
        edgecolor=OKABE_ITO["black"],
        linewidth=0.2,
        s=18,
        alpha=0.72,
        label="Candidate",
        zorder=2,
    )
    if recommended.any():
        ax.scatter(
            valid.loc[recommended, "trial_number"],
            valid.loc[recommended, "accuracy_mean"],
            color=OKABE_ITO["blue"],
            edgecolor=OKABE_ITO["black"],
            linewidth=0.25,
            s=22,
            alpha=0.85,
            label="Meets replacement rule",
            zorder=3,
        )
    ax.scatter(
        [best["trial_number"]],
        [best["accuracy_mean"]],
        color=OKABE_ITO["vermillion"],
        edgecolor=OKABE_ITO["black"],
        linewidth=0.35,
        s=54,
        label="Best accuracy",
        zorder=4,
    )
    current_best = pd.to_numeric(
        valid.get("current_best_accuracy_mean", pd.Series(dtype=float)),
        errors="coerce",
    ).dropna()
    if not current_best.empty:
        ax.axhline(
            float(current_best.iloc[0]),
            color=OKABE_ITO["black"],
            linewidth=0.8,
            linestyle="--",
            label="Current fixed best",
            zorder=0,
        )
    y_values = valid["accuracy_mean"].to_numpy(dtype=float)
    y_min = max(0.0, float(np.nanmin(y_values)) - 0.025)
    y_max = min(1.0, float(np.nanmax(y_values)) + 0.025)
    if y_max - y_min < 0.12:
        pad = (0.12 - (y_max - y_min)) / 2
        y_min = max(0.0, y_min - pad)
        y_max = min(1.0, y_max + pad)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("Distance-tuning trial")
    ax.set_ylabel("Repeated-CV accuracy")
    ax.set_title("Distance-tuning candidate search")
    ax.grid(axis="y", color=LIGHT_GRID, linewidth=0.4)
    ax.legend(frameon=False, loc="best", fontsize=7)
    finish_axes(ax)
    save_figure(fig, figure_dir / "distance_tuning_candidate_performance.png")


def plot_feature_subset_screening(csv_dir: Path, figure_dir: Path) -> None:
    path = csv_dir / "feature_subset_screening_summary.csv"
    if not path.exists():
        return
    summary = pd.read_csv(path)
    if summary.empty or "accuracy_mean" not in summary.columns:
        return
    if summary["feature_subset"].nunique() < 2:
        return
    summary = summary.sort_values("accuracy_mean", ascending=True).tail(16)
    y = np.arange(len(summary))
    colors = [
        OKABE_ITO["blue"] if kind == "physical" else GRAY
        for kind in summary["subset_kind"].astype(str)
    ]
    fig, ax = plt.subplots(figsize=(6.6, max(3.2, 0.32 * len(summary) + 1.0)))
    ax.errorbar(
        summary["accuracy_mean"],
        y,
        xerr=summary["accuracy_std"] if "accuracy_std" in summary.columns else None,
        fmt="none",
        ecolor="#BDBDBD",
        elinewidth=0.8,
        capsize=2,
        zorder=1,
    )
    ax.scatter(
        summary["accuracy_mean"],
        y,
        s=34,
        color=colors,
        edgecolor=OKABE_ITO["black"],
        linewidth=0.3,
        zorder=2,
    )
    selected_raw = summary.get("selected", pd.Series(False, index=summary.index))
    if pd.api.types.is_bool_dtype(selected_raw):
        selected = selected_raw.fillna(False)
    else:
        selected = selected_raw.astype(str).str.lower().isin({"true", "1", "yes"})
    if selected.any():
        ax.scatter(
            summary.loc[selected, "accuracy_mean"],
            y[selected.to_numpy()],
            s=82,
            facecolors="none",
            edgecolors=OKABE_ITO["vermillion"],
            linewidth=1.1,
            zorder=3,
            label="Selected",
        )
    ax.set_yticks(y, [short_feature_name(x, 48) for x in summary["feature_subset"]])
    ax.set_xlabel("Best repeated-CV accuracy within subset")
    ax.set_title("Feature subset screening")
    ax.grid(axis="x", color=LIGHT_GRID, linewidth=0.4)
    handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=GRAY, markeredgecolor=OKABE_ITO["black"], markersize=6, label="Legacy"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=OKABE_ITO["blue"], markeredgecolor=OKABE_ITO["black"], markersize=6, label="Physical"),
    ]
    if selected.any():
        handles.append(
            plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="none", markeredgecolor=OKABE_ITO["vermillion"], markersize=8, label="Selected")
        )
    ax.legend(handles=handles, frameon=False, loc="lower right")
    finish_axes(ax)
    save_figure(fig, figure_dir / "feature_subset_screening_accuracy.png")


def plot_engineered_feature_group_comparison(csv_dir: Path, figure_dir: Path) -> None:
    path = csv_dir / "engineered_feature_screening_summary.csv"
    if not path.exists():
        return
    summary = pd.read_csv(path)
    if summary.empty or "delta_accuracy_vs_best_legacy" not in summary.columns:
        return
    summary = summary.sort_values("delta_accuracy_vs_best_legacy", ascending=True)
    y = np.arange(len(summary))
    values = summary["delta_accuracy_vs_best_legacy"].astype(float)
    if np.all(np.isclose(values.to_numpy(dtype=float), 0.0, atol=1e-6, equal_nan=True)):
        return
    colors = [OKABE_ITO["blue"] if value > 0 else GRAY for value in values]
    fig, ax = plt.subplots(figsize=(5.6, max(3.0, 0.35 * len(summary) + 0.9)))
    ax.axvline(0, color=OKABE_ITO["black"], linewidth=0.8)
    ax.barh(
        y,
        values,
        color=colors,
        edgecolor=OKABE_ITO["black"],
        linewidth=0.3,
        height=0.68,
    )
    for yi, value in zip(y, values):
        ax.text(
            value + (0.002 if value >= 0 else -0.002),
            yi,
            f"{value:+.3f}",
            va="center",
            ha="left" if value >= 0 else "right",
            fontsize=8,
        )
    ax.set_yticks(
        y,
        [short_feature_name(x, 38) for x in summary["engineered_feature_group"]],
    )
    ax.set_xlabel("Accuracy delta vs best legacy subset")
    ax.set_title("Engineered feature group screening")
    ax.grid(axis="x", color=LIGHT_GRID, linewidth=0.4)
    finish_axes(ax)
    save_figure(fig, figure_dir / "engineered_feature_group_comparison.png")


def plot_feature_screening_workflow(run_dir: Path, csv_dir: Path, figure_dir: Path) -> None:
    summary, _source_run = load_feature_screening_history(run_dir, csv_dir)
    if summary.empty or summary["feature_subset"].nunique() < 2:
        return
    summary = summary.dropna(subset=["accuracy_mean", "feature_count"]).copy()
    if summary.empty:
        return
    summary["feature_count"] = summary["feature_count"].astype(int)
    summary["category"] = summary.apply(feature_panel_category, axis=1)
    summary["display_label"] = summary["feature_subset"].astype(str).apply(feature_panel_label)

    category_colors = {
        "Raw/reduced descriptors": GRAY,
        "Single-family physical descriptors": OKABE_ITO["sky_blue"],
        "Solvent composition": OKABE_ITO["green"],
        "Catalyst-solvent interaction": OKABE_ITO["purple"],
        "Compact physical panel": OKABE_ITO["blue"],
    }
    category_order = [
        "Raw/reduced descriptors",
        "Single-family physical descriptors",
        "Solvent composition",
        "Catalyst-solvent interaction",
        "Compact physical panel",
    ]

    compact_name = "phys_compact_no_raw_solvent_volumes"
    compact_rows = summary.loc[summary["feature_subset"].astype(str).eq(compact_name)]
    compact_row = compact_rows.sort_values("accuracy_mean", ascending=False).head(1)
    best_raw = (
        summary.loc[summary["category"].eq("Raw/reduced descriptors")]
        .sort_values("accuracy_mean", ascending=False)
        .head(1)
    )
    best_engineered = (
        summary.loc[
            summary["category"].isin(
                [
                    "Single-family physical descriptors",
                    "Solvent composition",
                    "Catalyst-solvent interaction",
                ]
            )
        ]
        .sort_values("accuracy_mean", ascending=False)
        .head(1)
    )

    optuna_path = csv_dir / "optuna_selected.csv"
    distance_path = csv_dir / "distance_tuning_selected.csv"
    optuna_row = pd.read_csv(optuna_path).iloc[0] if optuna_path.exists() else None
    distance_row = pd.read_csv(distance_path).iloc[0] if distance_path.exists() else None

    trajectory_rows: list[dict[str, object]] = []
    if not best_raw.empty:
        raw = best_raw.iloc[0]
        trajectory_rows.append(
            {
                "stage": "Best raw/\nreduced panel",
                "accuracy": float(raw["accuracy_mean"]),
                "std": float(raw.get("accuracy_std", np.nan)),
                "feature_count": int(raw["feature_count"]),
                "color": GRAY,
            }
        )
    if not best_engineered.empty:
        engineered = best_engineered.iloc[0]
        trajectory_rows.append(
            {
                "stage": "Best engineered\nfamily panel",
                "accuracy": float(engineered["accuracy_mean"]),
                "std": float(engineered.get("accuracy_std", np.nan)),
                "feature_count": int(engineered["feature_count"]),
                "color": OKABE_ITO["green"],
            }
        )
    if optuna_row is not None:
        trajectory_rows.append(
            {
                "stage": "Selected compact\n24-descriptor panel",
                "accuracy": float(optuna_row["accuracy_mean"]),
                "std": float(optuna_row.get("accuracy_std", np.nan)),
                "feature_count": int(optuna_row.get("feature_count", 24)),
                "color": OKABE_ITO["blue"],
            }
        )
    elif not compact_row.empty:
        compact = compact_row.iloc[0]
        trajectory_rows.append(
            {
                "stage": "Selected compact\n24-descriptor panel",
                "accuracy": float(compact["accuracy_mean"]),
                "std": float(compact.get("accuracy_std", np.nan)),
                "feature_count": int(compact["feature_count"]),
                "color": OKABE_ITO["blue"],
            }
        )
    if distance_row is not None:
        trajectory_rows.append(
            {
                "stage": "Metric-weighted\nsame descriptors",
                "accuracy": float(distance_row["accuracy_mean"]),
                "std": float(distance_row.get("accuracy_std", np.nan)),
                "feature_count": int(distance_row.get("feature_count", 24)),
                "color": OKABE_ITO["vermillion"],
            }
        )

    if trajectory_rows:
        stages = [row["stage"] for row in trajectory_rows]
        x = np.arange(len(stages))
        accuracies = np.array([float(row["accuracy"]) for row in trajectory_rows])
        errors = np.array([float(row["std"]) for row in trajectory_rows])
        colors = [str(row["color"]) for row in trajectory_rows]
        fig, ax = plt.subplots(figsize=(5.8, 2.7))
        ax.plot(x, accuracies, color=OKABE_ITO["black"], linewidth=0.9, zorder=1)
        finite_errors = np.where(np.isfinite(errors), errors, 0.0)
        ax.errorbar(
            x,
            accuracies,
            yerr=finite_errors,
            fmt="none",
            ecolor="#BDBDBD",
            elinewidth=0.8,
            capsize=2,
            zorder=1,
        )
        ax.scatter(
            x,
            accuracies,
            s=58,
            color=colors,
            edgecolor=OKABE_ITO["black"],
            linewidth=0.4,
            zorder=3,
        )
        for xi, row in zip(x, trajectory_rows):
            ax.text(
                xi,
                float(row["accuracy"]) + 0.012,
                f"{float(row['accuracy']):.3f}\n{int(row['feature_count'])} descriptors",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_xticks(x, stages)
        ax.set_xlim(-0.35, len(stages) - 0.65)
        ax.set_ylabel("Cross-validated accuracy")
        lower = max(0.55, np.nanmin(accuracies - finite_errors) - 0.015)
        upper = min(0.82, np.nanmax(accuracies + finite_errors) + 0.035)
        ax.set_ylim(lower, upper)
        ax.grid(axis="y", color=LIGHT_GRID, linewidth=0.4)
        finish_axes(ax)
        save_figure(fig, figure_dir / "feature_screening_trajectory.png")

    screened = summary.loc[summary["category"].isin(category_order)].copy()
    if screened.empty:
        return
    screened["category"] = pd.Categorical(
        screened["category"], categories=category_order, ordered=True
    )
    screened = screened.sort_values(["category", "accuracy_mean"], ascending=[True, True])
    y_base = {category: idx for idx, category in enumerate(category_order)}
    screened["y_base"] = screened["category"].map(y_base).astype(float)
    screened["rank_in_category"] = screened.groupby("category", observed=False).cumcount()
    screened["n_in_category"] = screened.groupby("category", observed=False)["feature_subset"].transform("count")
    screened["y_jitter"] = screened.apply(
        lambda row: 0.0
        if row["n_in_category"] <= 1
        else (row["rank_in_category"] - (row["n_in_category"] - 1) / 2)
        * min(0.12, 0.42 / max(row["n_in_category"] - 1, 1)),
        axis=1,
    )
    screened["y"] = screened["y_base"] + screened["y_jitter"]
    counts = screened["feature_count"].to_numpy(dtype=float)
    if np.nanmax(counts) > np.nanmin(counts):
        point_sizes = 38 + 70 * (counts - np.nanmin(counts)) / (np.nanmax(counts) - np.nanmin(counts))
    else:
        point_sizes = np.full(len(screened), 62.0)

    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    if "accuracy_std" in screened.columns:
        ax.errorbar(
            screened["accuracy_mean"],
            screened["y"],
            xerr=screened["accuracy_std"],
            fmt="none",
            ecolor="#DADADA",
            elinewidth=0.55,
            capsize=1.0,
            alpha=0.35,
            zorder=1,
        )
    for category in category_order:
        sub = screened.loc[screened["category"].astype(str).eq(category)]
        if sub.empty:
            continue
        idx = sub.index
        ax.scatter(
            sub["accuracy_mean"],
            sub["y"],
            s=point_sizes[screened.index.get_indexer(idx)],
            color=category_colors.get(category, GRAY),
            edgecolor=OKABE_ITO["black"],
            linewidth=0.35,
            alpha=0.9,
            zorder=2,
        )
    selected_mask = screened["feature_subset"].astype(str).eq(compact_name)
    if selected_mask.any():
        ax.scatter(
            screened.loc[selected_mask, "accuracy_mean"],
            screened.loc[selected_mask, "y"],
            s=95,
            facecolors="none",
            edgecolors=OKABE_ITO["vermillion"],
            linewidth=1.2,
            zorder=3,
        )
        selected = screened.loc[selected_mask].sort_values("accuracy_mean", ascending=False).iloc[0]
        ax.annotate(
            "Selected compact panel\n24 descriptors",
            xy=(selected["accuracy_mean"], selected["y"]),
            xytext=(8, 10),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=8,
            color=OKABE_ITO["black"],
        )
    ax.set_yticks(np.arange(len(category_order)), category_order)
    ax.set_xlabel("Cross-validated accuracy during feature-panel screening")
    ax.set_ylabel("Descriptor-panel family")
    ax.grid(axis="x", color=LIGHT_GRID, linewidth=0.4)
    size_handles = [
        plt.scatter([], [], s=38, facecolor="white", edgecolor=OKABE_ITO["black"], linewidth=0.35, label="fewer descriptors"),
        plt.scatter([], [], s=108, facecolor="white", edgecolor=OKABE_ITO["black"], linewidth=0.35, label="more descriptors"),
    ]
    ax.legend(
        handles=size_handles,
        frameon=False,
        loc="lower right",
        fontsize=8,
        title="Feature count",
    )
    ax.set_ylim(-0.45, len(category_order) - 0.55)
    ax.set_xlim(0.57, 0.79)
    finish_axes(ax)
    save_figure(fig, figure_dir / "feature_panel_screening_summary.png")


def plot_solvent_feature_correlation(csv_dir: Path, figure_dir: Path) -> None:
    path = csv_dir / "solvent_feature_redundancy_diagnostics.csv"
    if not path.exists():
        return
    data = pd.read_csv(path)
    if data.empty:
        return
    features = sorted(set(data["feature_i"]).union(set(data["feature_j"])))
    if not features:
        return
    matrix = pd.DataFrame(np.nan, index=features, columns=features, dtype=float)
    for _, row in data.iterrows():
        i = row["feature_i"]
        j = row["feature_j"]
        value = row.get("spearman_correlation", np.nan)
        matrix.loc[i, j] = value
        matrix.loc[j, i] = value
    matrix_values = matrix.to_numpy(dtype=float, copy=True)
    np.fill_diagonal(matrix_values, 1.0)
    fig, ax = plt.subplots(figsize=(7.0, 6.2))
    im = ax.imshow(matrix_values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(features)), [short_feature_name(f, 22) for f in features], rotation=60, ha="right")
    ax.set_yticks(np.arange(len(features)), [short_feature_name(f, 26) for f in features])
    ax.set_title("Solvent feature redundancy")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Spearman r")
    finish_axes(ax)
    save_figure(fig, figure_dir / "solvent_feature_correlation_heatmap.png")


def plot_catalyst_solvent_regime_heatmap(csv_dir: Path, figure_dir: Path) -> None:
    path = csv_dir / "catalyst_solvent_interaction_diagnostics.csv"
    if not path.exists():
        return
    data = pd.read_csv(path)
    if data.empty:
        return
    preferred = "catalyst_type_dominant_solvent"
    sub = data.loc[data["interaction_feature"].eq(preferred)].copy()
    if sub.empty:
        sub = data.loc[data["interaction_feature"].eq(data["interaction_feature"].iloc[0])].copy()
    totals = sub.groupby("interaction_value")["total"].max().sort_values(ascending=False)
    values = totals.head(14).index.tolist()
    sub = sub.loc[sub["interaction_value"].isin(values)]
    labels = ["low_40_60", "120_like", "high_gt120"]
    matrix = (
        sub.pivot_table(
            index="interaction_value",
            columns="hard_regime",
            values="fraction",
            aggfunc="max",
            fill_value=0.0,
        )
        .reindex(index=values, columns=labels, fill_value=0.0)
    )
    fig, ax = plt.subplots(figsize=(4.8, max(3.0, 0.32 * len(values) + 1.0)))
    im = ax.imshow(matrix.to_numpy(dtype=float), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(labels)), labels, rotation=25, ha="right")
    ax.set_yticks(np.arange(len(values)), [short_feature_name(v, 34) for v in values])
    ax.set_title("Catalyst/solvent regime fractions")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Fraction")
    finish_axes(ax)
    save_figure(fig, figure_dir / "catalyst_solvent_regime_heatmap.png")


def plot_subset_family_comparison(
    csv_dir: Path,
    figure_dir: Path,
    output_name: str,
    title: str,
    include_terms: list[str],
) -> None:
    path = csv_dir / "feature_subset_screening_summary.csv"
    if not path.exists():
        return
    summary = pd.read_csv(path)
    if summary.empty:
        return
    mask = summary["feature_subset"].astype(str).apply(
        lambda value: any(term in value for term in include_terms)
    )
    sub = summary.loc[mask].sort_values("accuracy_mean", ascending=True)
    if sub.empty:
        return
    y = np.arange(len(sub))
    fig, ax = plt.subplots(figsize=(6.2, max(2.8, 0.35 * len(sub) + 0.8)))
    colors = [OKABE_ITO["blue"] if kind == "physical" else GRAY for kind in sub["subset_kind"]]
    ax.barh(
        y,
        sub["accuracy_mean"],
        color=colors,
        edgecolor=OKABE_ITO["black"],
        linewidth=0.3,
        height=0.68,
    )
    for yi, value in zip(y, sub["accuracy_mean"]):
        ax.text(float(value) + 0.004, yi, f"{float(value):.3f}", va="center", fontsize=8)
    ax.set_yticks(y, [short_feature_name(x, 46) for x in sub["feature_subset"]])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Repeated-CV accuracy")
    ax.set_title(title)
    ax.grid(axis="x", color=LIGHT_GRID, linewidth=0.4)
    finish_axes(ax)
    save_figure(fig, figure_dir / output_name)


def plot_main_vs_high_gt120_comparison(csv_dir: Path, figure_dir: Path) -> None:
    path = csv_dir / "main_vs_high_gt120_comparison.csv"
    if not path.exists():
        return
    data = pd.read_csv(path)
    if data.empty:
        return
    metrics = ["accuracy_mean", "macro_f1_mean", "balanced_accuracy_mean", "high_gt120_recall_mean"]
    labels = ["Accuracy", "Macro-F1", "Balanced acc", "High recall"]
    x = np.arange(len(metrics))
    width = 0.8 / max(1, len(data))
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    colors = [OKABE_ITO["blue"], OKABE_ITO["green"], OKABE_ITO["vermillion"], GRAY]
    for idx, (_, row) in enumerate(data.iterrows()):
        offsets = x - 0.4 + width / 2 + idx * width
        ax.bar(
            offsets,
            [row.get(metric, np.nan) for metric in metrics],
            width=width,
            color=colors[idx % len(colors)],
            edgecolor=OKABE_ITO["black"],
            linewidth=0.3,
            label=str(row["model"]).replace("_", " "),
        )
    ax.set_xticks(x, labels, rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Repeated-CV score")
    ax.set_title("Mainline vs high_gt120 secondary")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", color=LIGHT_GRID, linewidth=0.4)
    finish_axes(ax)
    save_figure(fig, figure_dir / "main_vs_high_gt120_comparison.png")


def plot_high_confidence_model_comparison(csv_dir: Path, figure_dir: Path) -> None:
    path = csv_dir / "high_confidence_model_comparison.csv"
    if not path.exists():
        return
    data = pd.read_csv(path)
    if data.empty:
        return
    fig, ax1 = plt.subplots(figsize=(5.6, 3.4))
    ax2 = ax1.twinx()
    colors = [OKABE_ITO["blue"], OKABE_ITO["green"], OKABE_ITO["vermillion"], GRAY]
    for idx, (model, sub) in enumerate(data.groupby("model", sort=False)):
        sub = sub.sort_values("confidence_threshold")
        color = colors[idx % len(colors)]
        label = str(model).replace("_", " ")
        ax1.plot(
            sub["confidence_threshold"],
            sub["accuracy"],
            color=color,
            marker="o",
            linewidth=1.0,
            markersize=3.5,
            label=f"{label} accuracy",
        )
        ax2.plot(
            sub["confidence_threshold"],
            sub["coverage"],
            color=color,
            marker="s",
            linewidth=0.8,
            markersize=3.0,
            linestyle="--",
            alpha=0.65,
        )
    ax1.set_xlabel("Confidence threshold")
    ax1.set_ylabel("Accepted-sample accuracy")
    ax2.set_ylabel("Coverage")
    ax1.set_ylim(0, 1)
    ax2.set_ylim(0, 1)
    ax1.set_title("High-confidence screening")
    ax1.grid(axis="y", color=LIGHT_GRID, linewidth=0.4)
    ax1.legend(frameon=False, loc="lower left", fontsize=7)
    finish_axes(ax1)
    finish_axes(ax2)
    save_figure(fig, figure_dir / "high_confidence_model_comparison.png")


def plot_flat_vs_optuna(csv_dir: Path, figure_dir: Path) -> None:
    comparison = pd.read_csv(csv_dir / "flat_vs_optuna_comparison.csv")
    flat_scores_path = csv_dir / "flat_knn_repeated_cv_scores.csv"
    optuna_scores_path = csv_dir / "optuna_selected_scores.csv"
    labels = ["Flat KNN", "Optuna ensemble"]
    colors = [GRAY, OKABE_ITO["blue"]]

    if flat_scores_path.exists() and optuna_scores_path.exists():
        flat_scores = pd.read_csv(flat_scores_path)
        optuna_scores = pd.read_csv(optuna_scores_path)
        paired = flat_scores[["repeat", "fold", "accuracy"]].merge(
            optuna_scores[["repeat", "fold", "accuracy"]],
            on=["repeat", "fold"],
            suffixes=("_flat", "_optuna"),
        )
        if not paired.empty:
            fig, ax = plt.subplots(figsize=(4.4, 3.2))
            for _, row in paired.iterrows():
                ax.plot(
                    [0, 1],
                    [row["accuracy_flat"], row["accuracy_optuna"]],
                    color="#BDBDBD",
                    linewidth=0.8,
                    alpha=0.45,
                    zorder=1,
                )
            jitter = ((np.arange(len(paired)) % 9) - 4) * 0.012
            ax.scatter(
                np.zeros(len(paired)) + jitter,
                paired["accuracy_flat"],
                color=colors[0],
                edgecolor=OKABE_ITO["black"],
                linewidth=0.3,
                s=24,
                alpha=0.72,
                zorder=2,
            )
            ax.scatter(
                np.ones(len(paired)) + jitter,
                paired["accuracy_optuna"],
                color=colors[1],
                edgecolor=OKABE_ITO["black"],
                linewidth=0.3,
                s=24,
                alpha=0.72,
                zorder=2,
            )
            means = [
                float(paired["accuracy_flat"].mean()),
                float(paired["accuracy_optuna"].mean()),
            ]
            stds = [
                float(paired["accuracy_flat"].std(ddof=1))
                if len(paired) > 1
                else 0.0,
                float(paired["accuracy_optuna"].std(ddof=1))
                if len(paired) > 1
                else 0.0,
            ]
            ax.errorbar(
                [0, 1],
                means,
                yerr=stds,
                fmt="o",
                color=OKABE_ITO["black"],
                ecolor=OKABE_ITO["black"],
                elinewidth=1.1,
                capsize=4,
                markersize=5,
                zorder=4,
                label="Mean +/- SD",
            )
            for x_pos, mean_value, std_value in zip([0, 1], means, stds):
                ax.text(
                    x_pos,
                    min(0.98, mean_value + std_value + 0.035),
                    f"{mean_value:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    color=OKABE_ITO["black"],
                )
            delta = means[1] - means[0]
            ax.text(
                0.5,
                0.94,
                f"Delta accuracy = {delta:+.3f}",
                ha="center",
                va="top",
                fontsize=9,
                color=OKABE_ITO["black"],
            )
            ax.set_xticks([0, 1], labels)
            ax.set_xlim(-0.35, 1.35)
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("Repeated-CV accuracy")
            ax.set_title("Paired split-level accuracy")
            ax.grid(axis="y", color=LIGHT_GRID, linewidth=0.4)
            finish_axes(ax)
            save_figure(fig, figure_dir / "flat_vs_optuna_accuracy_comparison.png")
            return

    x = np.arange(len(comparison))
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    yerr = comparison["accuracy_std"] if "accuracy_std" in comparison.columns else None
    ax.bar(
        x,
        comparison["accuracy_mean"],
        yerr=yerr,
        color=colors,
        edgecolor=OKABE_ITO["black"],
        linewidth=0.3,
        capsize=2,
    )
    for x_pos, value in zip(x, comparison["accuracy_mean"]):
        ax.text(x_pos, float(value) + 0.035, f"{float(value):.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, labels, rotation=15, ha="right")
    ax.set_ylabel("Repeated-CV accuracy")
    ax.set_title("Baseline vs optimized KNN accuracy")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", color=LIGHT_GRID, linewidth=0.4)
    finish_axes(ax)
    save_figure(fig, figure_dir / "flat_vs_optuna_accuracy_comparison.png")


def plot_distance_tuning_accuracy_comparison(csv_dir: Path, figure_dir: Path) -> None:
    path = csv_dir / "distance_tuning_vs_current_best.csv"
    if not path.exists():
        return
    comparison = pd.read_csv(path)
    if comparison.empty or "accuracy_mean" not in comparison.columns:
        return
    labels = [
        "Fixed best" if model == "current_fixed_best" else "Distance-tuned"
        for model in comparison["model"].astype(str)
    ]
    colors = [GRAY if model == "current_fixed_best" else OKABE_ITO["blue"] for model in comparison["model"].astype(str)]
    x = np.arange(len(comparison))
    means = comparison["accuracy_mean"].to_numpy(dtype=float)
    stds = (
        comparison["accuracy_std"].to_numpy(dtype=float)
        if "accuracy_std" in comparison.columns
        else np.zeros(len(comparison), dtype=float)
    )
    fig, ax = plt.subplots(figsize=(4.1, 3.2))
    ax.errorbar(
        x,
        means,
        yerr=stds,
        fmt="none",
        ecolor=OKABE_ITO["black"],
        elinewidth=1.0,
        capsize=4,
        zorder=1,
    )
    ax.scatter(
        x,
        means,
        color=colors,
        edgecolor=OKABE_ITO["black"],
        linewidth=0.35,
        s=52,
        zorder=2,
    )
    for x_pos, value, std_value in zip(x, means, stds):
        ax.text(
            x_pos,
            float(value) + float(std_value) + 0.012,
            f"{float(value):.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    tuned = comparison.loc[comparison["model"].astype(str) == "distance_tuned_candidate"]
    if not tuned.empty and "recommended_replacement" in tuned.columns:
        recommended = str(tuned.iloc[0]["recommended_replacement"]).lower() in {"true", "1", "yes"}
        note = "Replacement recommended" if recommended else "Keep current best"
        delta = float(tuned.iloc[0].get("accuracy_delta_vs_current_best", np.nan))
        if not np.isfinite(delta):
            current = comparison.loc[comparison["model"].astype(str) == "current_fixed_best"]
            if not current.empty:
                delta = float(tuned.iloc[0]["accuracy_mean"]) - float(current.iloc[0]["accuracy_mean"])
        note = f"{note}\nDelta accuracy = {delta:+.3f}" if np.isfinite(delta) else note
        ax.text(
            0.5,
            0.96,
            note,
            ha="center",
            va="top",
            fontsize=9,
            color=OKABE_ITO["black"],
            transform=ax.transAxes,
        )
    lower = np.nanmin(means - stds)
    upper = np.nanmax(means + stds)
    y_min = max(0.0, float(lower) - 0.035)
    y_max = min(1.0, float(upper) + 0.06)
    if y_max - y_min < 0.16:
        pad = (0.16 - (y_max - y_min)) / 2
        y_min = max(0.0, y_min - pad)
        y_max = min(1.0, y_max + pad)
    ax.set_ylim(y_min, y_max)
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.45, len(comparison) - 0.55)
    ax.set_ylabel("Repeated-CV accuracy")
    ax.set_title("Distance tuning without new features")
    ax.grid(axis="y", color=LIGHT_GRID, linewidth=0.4)
    finish_axes(ax)
    save_figure(fig, figure_dir / "distance_tuning_accuracy_comparison.png")


def plot_three_model_accuracy_comparison(csv_dir: Path, figure_dir: Path) -> None:
    score_specs = [
        ("Gower-kNN\nbaseline", csv_dir / "flat_knn_repeated_cv_scores.csv", GRAY),
        ("Optuna-tuned\nGower-kNN", csv_dir / "optuna_selected_scores.csv", OKABE_ITO["sky_blue"]),
        (
            "Metric-weighted\nGower-kNN",
            csv_dir / "distance_tuning_selected_scores.csv",
            OKABE_ITO["blue"],
        ),
    ]
    frames = []
    for label, path, _color in score_specs:
        if not path.exists():
            return
        scores = pd.read_csv(path)
        required = {"repeat", "fold", "accuracy"}
        if not required.issubset(scores.columns):
            return
        frames.append(scores[["repeat", "fold", "accuracy"]].assign(model=label))
    joined = pd.concat(frames, ignore_index=True).pivot_table(
        index=["repeat", "fold"], columns="model", values="accuracy"
    )
    labels = [label for label, _path, _color in score_specs]
    if not set(labels).issubset(joined.columns):
        return
    joined = joined[labels].dropna()
    if joined.empty:
        return

    x = np.arange(len(labels), dtype=float)
    means = joined.mean(axis=0).to_numpy(dtype=float)
    stds = joined.std(axis=0, ddof=1).to_numpy(dtype=float)
    colors = [color for _label, _path, color in score_specs]

    fig, ax = plt.subplots(figsize=(4.9, 3.2))
    ax.errorbar(
        x,
        means,
        yerr=stds,
        fmt="none",
        ecolor=OKABE_ITO["black"],
        elinewidth=1.0,
        capsize=4,
        zorder=1,
    )
    ax.scatter(
        x,
        means,
        color=colors,
        edgecolor=OKABE_ITO["black"],
        linewidth=0.35,
        s=52,
        zorder=2,
    )
    for x_pos, value, std_value in zip(x, means, stds):
        ax.text(
            x_pos,
            float(value) + float(std_value) + 0.012,
            f"{float(value):.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    for start, end, y_pos in [(0, 1, 0.895), (1, 2, 0.945)]:
        delta = means[end] - means[start]
        ax.plot(
            [x[start], x[start], x[end], x[end]],
            [y_pos - 0.01, y_pos, y_pos, y_pos - 0.01],
            color=OKABE_ITO["black"],
            linewidth=0.8,
            clip_on=False,
        )
        ax.text(
            (x[start] + x[end]) / 2,
            y_pos + 0.006,
            f"{delta:+.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.45, len(labels) - 0.55)
    ax.set_ylim(0.55, 1.0)
    ax.set_ylabel("Cross-validated accuracy")
    ax.grid(axis="y", color=LIGHT_GRID, linewidth=0.4)
    finish_axes(ax)
    save_figure(fig, figure_dir / "three_model_accuracy_comparison.png")

    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for _idx, row in joined.iterrows():
        ax.plot(x, row.to_numpy(dtype=float), color="#BDBDBD", alpha=0.16, linewidth=0.55, zorder=1)
    rng = np.random.default_rng(42)
    for i, (label, _path, color) in enumerate(score_specs):
        y = joined[label].to_numpy(dtype=float)
        jitter = rng.normal(0, 0.018, len(y))
        ax.scatter(
            np.full(len(y), x[i]) + jitter,
            y,
            color=color,
            edgecolor="none",
            s=14,
            alpha=0.42,
            zorder=2,
        )
    ax.errorbar(
        x,
        means,
        yerr=stds,
        fmt="o",
        color=OKABE_ITO["black"],
        ecolor=OKABE_ITO["black"],
        elinewidth=1.0,
        capsize=4,
        markersize=5,
        zorder=4,
    )
    ax.scatter(
        x,
        means,
        color=colors,
        edgecolor=OKABE_ITO["black"],
        linewidth=0.35,
        s=52,
        zorder=5,
    )
    for x_pos, value, std_value in zip(x, means, stds):
        ax.text(
            x_pos,
            float(value) + float(std_value) + 0.012,
            f"{float(value):.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.45, len(labels) - 0.55)
    ax.set_ylim(0.45, 1.0)
    ax.set_ylabel("Cross-validated accuracy")
    ax.set_title("Split-level accuracy")
    ax.grid(axis="y", color=LIGHT_GRID, linewidth=0.4)
    finish_axes(ax)
    save_figure(fig, figure_dir / "three_model_accuracy_comparison_paired_splits.png")


def plot_predicted_regime_summary(csv_dir: Path, figure_dir: Path) -> None:
    prediction_path = csv_dir / "distance_tuning_selected_predictions.csv"
    if not prediction_path.exists():
        prediction_path = csv_dir / "optuna_selected_predictions.csv"
    predictions = pd.read_csv(prediction_path)
    counts = (
        predictions.groupby(["true_regime", "predicted_regime"])
        .size()
        .reset_index(name="count")
    )
    totals = predictions["true_regime"].value_counts().to_dict()
    matrix = np.zeros((len(REGIME_ORDER), len(REGIME_ORDER)), dtype=float)
    for _, row in counts.iterrows():
        if row["true_regime"] in REGIME_ORDER and row["predicted_regime"] in REGIME_ORDER:
            i = REGIME_ORDER.index(row["true_regime"])
            j = REGIME_ORDER.index(row["predicted_regime"])
            matrix[i, j] = row["count"] / totals[row["true_regime"]]
    bottom = np.zeros(len(REGIME_ORDER))
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    display_labels = [REGIME_DISPLAY_LABELS[label] for label in REGIME_ORDER]
    for j, pred_label in enumerate(REGIME_ORDER):
        ax.bar(
            display_labels,
            matrix[:, j],
            bottom=bottom,
            color=STACKED_REGIME_PALETTE[pred_label],
            edgecolor="white",
            linewidth=0.5,
            label=REGIME_DISPLAY_LABELS[pred_label],
            width=0.82,
        )
        bottom += matrix[:, j]
    ax.set_ylim(0, 1)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_ylabel("Fraction of true class")
    ax.set_xlabel("True regime")
    ax.legend(
        frameon=False,
        title="Predicted",
        loc="upper center",
        bbox_to_anchor=(0.5, 1.18),
        ncol=3,
        handlelength=1.0,
        columnspacing=0.7,
        handletextpad=0.35,
        borderaxespad=0.0,
    )
    finish_axes(ax)
    save_figure(fig, figure_dir / "predicted_regime_summary.png")


def plot_permutation_importance(csv_dir: Path, figure_dir: Path) -> None:
    by_split_path = csv_dir / "permutation_importance_by_split.csv"
    summary_path = csv_dir / "permutation_importance_summary.csv"
    if not by_split_path.exists() or not summary_path.exists():
        return
    by_split = pd.read_csv(by_split_path)
    summary = pd.read_csv(summary_path)
    if by_split.empty or summary.empty:
        return
    top = summary.sort_values("mean_importance", ascending=False).head(15).copy()
    top = top.sort_values("mean_importance", ascending=True)
    features = top["feature"].to_list()
    y_pos = np.arange(len(features))
    y_lookup = {feature: idx for idx, feature in enumerate(features)}
    points = by_split.loc[by_split["feature"].isin(features)].copy()
    points["y"] = points["feature"].map(y_lookup).astype(float)
    jitter = ((np.arange(len(points)) % 9) - 4) * 0.018
    points["y_jittered"] = points["y"] + jitter

    fig, ax = plt.subplots(figsize=(7.2, max(3.8, 0.28 * len(features) + 1.1)))
    ax.scatter(
        points["importance"],
        points["y_jittered"],
        s=14,
        color=OKABE_ITO["sky_blue"],
        edgecolor="none",
        alpha=0.38,
        label="Split-level",
    )
    ax.errorbar(
        top["mean_importance"],
        y_pos,
        xerr=top["std_importance"],
        fmt="o",
        color=OKABE_ITO["blue"],
        ecolor=OKABE_ITO["black"],
        elinewidth=0.8,
        capsize=2,
        markersize=5,
        label="Mean +/- SD",
    )
    ax.axvline(0, color=OKABE_ITO["black"], linewidth=0.8)
    ax.set_yticks(y_pos, [short_feature_name(feature) for feature in features])
    ax.set_xlabel("Permutation importance (baseline macro-F1 - permuted macro-F1)")
    ax.set_title("Permutation importance for Tafel-regime classification")
    ax.grid(axis="x", color=LIGHT_GRID, linewidth=0.4)
    ax.legend(frameon=False, loc="lower right")
    finish_axes(ax)
    save_figure(fig, figure_dir / "permutation_importance_macro_f1_dotplot.png")


def plot_grouped_permutation_importance(csv_dir: Path, figure_dir: Path) -> None:
    by_split_path = csv_dir / "grouped_permutation_importance_by_split.csv"
    summary_path = csv_dir / "grouped_permutation_importance_summary.csv"
    if not by_split_path.exists() or not summary_path.exists():
        return
    by_split = pd.read_csv(by_split_path)
    summary = pd.read_csv(summary_path)
    if by_split.empty or summary.empty:
        return
    summary = summary.sort_values("mean_importance", ascending=True)
    groups = summary["feature_group"].to_list()
    y_pos = np.arange(len(groups))
    y_lookup = {group: idx for idx, group in enumerate(groups)}
    points = by_split.loc[by_split["feature_group"].isin(groups)].copy()
    points["y"] = points["feature_group"].map(y_lookup).astype(float)
    jitter = ((np.arange(len(points)) % 9) - 4) * 0.02
    points["y_jittered"] = points["y"] + jitter

    fig, ax = plt.subplots(figsize=(4.6, max(2.8, 0.36 * len(groups) + 1.1)))
    ax.scatter(
        points["importance"],
        points["y_jittered"],
        s=16,
        color=OKABE_ITO["sky_blue"],
        edgecolor="none",
        alpha=0.38,
        label="Split-level",
    )
    ax.errorbar(
        summary["mean_importance"],
        y_pos,
        xerr=summary["std_importance"],
        fmt="o",
        color=OKABE_ITO["green"],
        ecolor=OKABE_ITO["black"],
        elinewidth=0.8,
        capsize=2,
        markersize=5,
        label="Mean +/- SD",
    )
    ax.axvline(0, color=OKABE_ITO["black"], linewidth=0.8)
    ax.set_yticks(y_pos, groups)
    ax.set_xlabel("Grouped permutation importance (macro-F1 decrease)")
    ax.set_title("Grouped permutation importance")
    ax.grid(axis="x", color=LIGHT_GRID, linewidth=0.4)
    ax.legend(frameon=False, loc="lower right")
    finish_axes(ax)
    save_figure(fig, figure_dir / "grouped_permutation_importance.png")


def plot_confidence_threshold_curve(csv_dir: Path, figure_dir: Path) -> None:
    path = csv_dir / "confidence_threshold_curve.csv"
    if not path.exists():
        return
    curve = pd.read_csv(path)
    if curve.empty:
        return
    optuna_repeated = curve.loc[
        curve["model"].astype(str).eq("optuna_weighted_knn_ensemble_repeated_cv")
    ].copy()
    repeated = curve.loc[
        curve["model"].astype(str).str.contains("repeated_cv", na=False)
    ].copy()
    plot_df = optuna_repeated if not optuna_repeated.empty else (
        repeated if not repeated.empty else curve.copy()
    )
    plot_df = plot_df.sort_values("confidence_threshold")

    fig, ax1 = plt.subplots(figsize=(4.6, 3.2))
    ax1.plot(
        plot_df["confidence_threshold"],
        plot_df["accuracy"],
        color=OKABE_ITO["blue"],
        marker="o",
        linewidth=1.1,
        markersize=3.5,
        label="Accuracy",
    )
    ax1.plot(
        plot_df["confidence_threshold"],
        plot_df["macro_f1"],
        color=OKABE_ITO["green"],
        marker="o",
        linewidth=1.1,
        markersize=3.5,
        label="Macro-F1",
    )
    ax1.set_xlabel("Confidence threshold")
    ax1.set_ylabel("Accepted-sample performance")
    ax1.set_ylim(0, 1.02)
    ax1.grid(axis="y", color=LIGHT_GRID, linewidth=0.4)
    finish_axes(ax1)

    ax2 = ax1.twinx()
    ax2.plot(
        plot_df["confidence_threshold"],
        plot_df["coverage"],
        color=OKABE_ITO["vermillion"],
        marker="s",
        linewidth=1.0,
        markersize=3.2,
        label="Coverage",
    )
    ax2.set_ylabel("Coverage")
    ax2.set_ylim(0, 1.02)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_linewidth(0.8)
    ax2.tick_params(width=0.8, length=3, color=OKABE_ITO["black"])

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, frameon=False, loc="lower left")
    ax1.set_title("Confidence-filtered classification")
    save_figure(fig, figure_dir / "confidence_threshold_curve.png")


def subplot_grid(n_items: int) -> tuple[int, int]:
    ncols = 1 if n_items == 1 else 2
    nrows = int(np.ceil(n_items / ncols))
    return nrows, ncols


def plot_ale_curves(csv_dir: Path, figure_dir: Path) -> None:
    curve_path = csv_dir / "ale_curves.csv"
    selected_path = csv_dir / "ale_selected_features.csv"
    if not curve_path.exists():
        return
    curves = pd.read_csv(curve_path)
    if curves.empty:
        return
    if selected_path.exists():
        selected = pd.read_csv(selected_path)
        feature_order = [
            feature for feature in selected["feature"].astype(str).tolist()
            if feature in set(curves["feature"].astype(str))
        ]
    else:
        feature_order = curves["feature"].astype(str).drop_duplicates().tolist()
    if not feature_order:
        return

    high_label = "high_gt120" if "high_gt120" in set(curves["class_label"]) else str(curves["class_label"].iloc[0])
    nrows, ncols = subplot_grid(len(feature_order))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.8 * ncols, 2.8 * nrows), squeeze=False)
    for ax, feature in zip(axes.ravel(), feature_order):
        sub = curves.loc[
            (curves["feature"].astype(str) == feature)
            & (curves["class_label"].astype(str) == high_label)
        ].sort_values("bin_center")
        ax.plot(
            sub["bin_center"],
            sub["ale_value"],
            color=PALETTE.get(high_label, OKABE_ITO["blue"]),
            marker="o",
            linewidth=1.1,
            markersize=3.5,
        )
        ax.axhline(0, color=OKABE_ITO["black"], linewidth=0.8)
        ax.set_xlabel(short_feature_name(feature))
        ax.set_ylabel("Centered ALE")
        ax.set_title(f"{high_label} probability")
        ax.grid(axis="y", color=LIGHT_GRID, linewidth=0.4)
        finish_axes(ax)
    for ax in axes.ravel()[len(feature_order):]:
        ax.axis("off")
    fig.tight_layout()
    save_figure(fig, figure_dir / "ale_top_features_high_gt120.png")

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.8 * ncols, 2.9 * nrows), squeeze=False)
    for ax, feature in zip(axes.ravel(), feature_order):
        feature_curves = curves.loc[curves["feature"].astype(str) == feature]
        for label in ["low_40_60", "120_like", "high_gt120"]:
            sub = feature_curves.loc[
                feature_curves["class_label"].astype(str) == label
            ].sort_values("bin_center")
            if sub.empty:
                continue
            ax.plot(
                sub["bin_center"],
                sub["ale_value"],
                color=PALETTE.get(label, GRAY),
                marker="o",
                linewidth=1.1,
                markersize=3.2,
                label=label,
            )
        ax.axhline(0, color=OKABE_ITO["black"], linewidth=0.8)
        ax.set_xlabel(short_feature_name(feature))
        ax.set_ylabel("Centered ALE")
        ax.set_title("Class probability ALE")
        ax.grid(axis="y", color=LIGHT_GRID, linewidth=0.4)
        finish_axes(ax)
    for ax in axes.ravel()[len(feature_order):]:
        ax.axis("off")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, frameon=False, loc="upper center", ncol=min(3, len(labels)))
        fig.tight_layout(rect=(0, 0, 1, 0.94))
    else:
        fig.tight_layout()
    save_figure(fig, figure_dir / "ale_top_features_all_classes.png")


def short_text(value: object, max_len: int = 28) -> str:
    text = str(value)
    return text if len(text) <= max_len else text[: max_len - 1] + "."


def query_label(row: pd.Series) -> str:
    query_id = str(row["query_id"])
    row_index = str(row["query_row_index"])
    fallback = f"row_{row_index}"
    return query_id if query_id == fallback else f"{query_id} | row {row_index}"


def plot_nearest_neighbor_distance_heatmap(
    csv_dir: Path,
    figure_dir: Path,
    config: dict,
) -> None:
    path = csv_dir / "nearest_neighbors_test.csv"
    if not path.exists():
        return
    neighbors = pd.read_csv(path)
    if neighbors.empty:
        return
    max_queries = int(config.get("neighbor_heatmap_max_queries", 30))
    neighbors["query_label"] = neighbors.apply(query_label, axis=1)
    query_order = neighbors["query_label"].drop_duplicates().head(max_queries).tolist()
    subset = neighbors.loc[neighbors["query_label"].isin(query_order)].copy()
    matrix = subset.pivot_table(
        index="query_label",
        columns="neighbor_rank",
        values="neighbor_distance",
        aggfunc="first",
    ).reindex(query_order)
    matrix = matrix.reindex(sorted(matrix.columns), axis=1)
    if matrix.empty:
        return

    fig_height = max(4.2, 0.28 * len(matrix) + 1.5)
    fig, ax = plt.subplots(figsize=(7.0, fig_height))
    im = ax.imshow(matrix.to_numpy(dtype=float), aspect="auto", cmap="Blues")
    ax.set_xticks(np.arange(matrix.shape[1]), [str(int(col)) for col in matrix.columns])
    ax.set_yticks(
        np.arange(matrix.shape[0]),
        [short_text(label, 34) for label in matrix.index],
    )
    ax.set_xlabel("Neighbor rank")
    ax.set_ylabel("Test query")
    ax.set_title("Nearest-neighbor Gower distance")
    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02)
    cbar.set_label("Gower distance")
    finish_axes(ax)
    save_figure(fig, figure_dir / "nearest_neighbor_distance_heatmap.png")


def plot_nearest_neighbor_similarity_heatmap(
    csv_dir: Path,
    figure_dir: Path,
    config: dict,
) -> None:
    path = csv_dir / "nearest_neighbor_descriptor_similarity.csv"
    if not path.exists():
        return
    similarity = pd.read_csv(path)
    if similarity.empty:
        return
    max_queries = int(config.get("neighbor_heatmap_max_queries", 30))
    similarity["query_label"] = similarity.apply(query_label, axis=1)
    query_order = similarity["query_label"].drop_duplicates().head(max_queries).tolist()
    max_rank = 1
    subset = similarity.loc[
        similarity["query_label"].isin(query_order)
        & (pd.to_numeric(similarity["neighbor_rank"], errors="coerce") <= max_rank)
    ].copy()
    if subset.empty:
        return
    valid_fraction = subset.groupby("feature")["similarity"].apply(lambda x: x.notna().mean())
    keep_features = valid_fraction.loc[valid_fraction >= 0.25].index.to_list()
    subset = subset.loc[subset["feature"].isin(keep_features)].copy()
    if subset.empty:
        return
    subset["pair_label"] = (
        subset["query_label"].map(lambda value: short_text(value, 24))
        + " | r"
        + subset["neighbor_rank"].astype(int).astype(str)
    )
    row_order = subset[["pair_label", "query_label", "neighbor_rank"]].drop_duplicates()
    row_order["query_order"] = row_order["query_label"].map(
        {label: pos for pos, label in enumerate(query_order)}
    )
    row_order = row_order.sort_values(["query_order", "neighbor_rank"])["pair_label"].tolist()
    feature_order = subset["feature"].drop_duplicates().tolist()
    matrix = subset.pivot_table(
        index="pair_label",
        columns="feature",
        values="similarity",
        aggfunc="first",
    ).reindex(row_order)
    matrix = matrix.reindex(feature_order, axis=1)
    if matrix.empty:
        return

    fig_width = max(8.0, 0.58 * len(matrix.columns) + 3.0)
    fig_height = max(4.5, 0.22 * len(matrix) + 1.8)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    cmap = plt.get_cmap("GnBu").copy()
    cmap.set_bad("#eceff4")
    im = ax.imshow(matrix.to_numpy(dtype=float), aspect="auto", cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(
        np.arange(matrix.shape[1]),
        [short_feature_name(col, max_len=30) for col in matrix.columns],
        rotation=55,
        ha="right",
    )
    ax.set_yticks(np.arange(matrix.shape[0]), matrix.index)
    ax.set_xlabel("Descriptor")
    ax.set_ylabel("Query-neighbor pair")
    ax.set_title("Nearest-neighbor descriptor similarity")
    cbar = fig.colorbar(im, ax=ax, fraction=0.026, pad=0.02)
    cbar.set_label("Similarity")
    finish_axes(ax)
    save_figure(fig, figure_dir / "nearest_neighbor_descriptor_similarity_heatmap.png")


def figure_is_low_information(name: str, csv_dir: Path) -> tuple[bool, str]:
    if name == "optuna_candidate_performance.png":
        path = csv_dir / "optuna_candidates.csv"
        if not path.exists():
            return True, "optuna_candidates.csv is missing."
        candidates = pd.read_csv(path)
        if "accuracy_mean" not in candidates.columns:
            return True, "accuracy_mean column is missing from optuna_candidates.csv."
        valid_count = int(candidates.dropna(subset=["accuracy_mean"]).shape[0])
        if valid_count < 2:
            return True, LOW_INFORMATION_FIGURES[name]
    if name == "feature_subset_screening_accuracy.png":
        path = csv_dir / "feature_subset_screening_summary.csv"
        if not path.exists():
            return True, "feature_subset_screening_summary.csv is missing."
        summary = pd.read_csv(path)
        subset_count = int(summary["feature_subset"].nunique()) if "feature_subset" in summary.columns else 0
        if subset_count < 2:
            return True, LOW_INFORMATION_FIGURES[name]
    if name == "engineered_feature_group_comparison.png":
        path = csv_dir / "engineered_feature_screening_summary.csv"
        if not path.exists():
            return True, "engineered_feature_screening_summary.csv is missing."
        summary = pd.read_csv(path)
        if "delta_accuracy_vs_best_legacy" not in summary.columns:
            return True, "Engineered feature delta column is missing."
        values = pd.to_numeric(summary["delta_accuracy_vs_best_legacy"], errors="coerce")
        if values.empty or np.all(np.isclose(values.fillna(0.0).to_numpy(dtype=float), 0.0, atol=1e-6)):
            return True, LOW_INFORMATION_FIGURES[name]
    return False, ""


def classify_current_figure(name: str, csv_dir: Path) -> tuple[str, str]:
    if name in DUPLICATE_FIGURES:
        return "duplicate", DUPLICATE_FIGURES[name]
    low_info, reason = figure_is_low_information(name, csv_dir)
    if low_info:
        return "low_information", reason
    if name in MAIN_CURATED_FIGURES:
        return "canonical_use", "Recommended for main manuscript or core presentation."
    if name in SUPPLEMENTARY_CURATED_FIGURES:
        return "supplementary", "Recommended as supporting diagnostic or supplementary figure."
    return "skip", "Not part of the curated final figure set."


def write_figure_inventory(run_dir: Path, csv_dir: Path) -> pd.DataFrame:
    date_prefix = run_dir.name[:8] if len(run_dir.name) >= 8 and run_dir.name[:8].isdigit() else ""
    pattern = f"{date_prefix}_*" if date_prefix else "*"
    rows = []
    for candidate_dir in sorted(run_dir.parent.glob(pattern)):
        candidate_figure_dir = candidate_dir / "figure"
        if not candidate_figure_dir.exists():
            continue
        for figure_path in sorted(candidate_figure_dir.glob("*.png")):
            if candidate_dir.resolve() == run_dir.resolve():
                status, reason = classify_current_figure(figure_path.name, csv_dir)
            else:
                status = "old_run_only"
                reason = "Figure belongs to a non-canonical run from the same day."
            rows.append(
                {
                    "run_id": candidate_dir.name,
                    "figure": figure_path.name,
                    "status": status,
                    "reason": reason,
                    "path": str(figure_path),
                    "sha256": file_sha256(figure_path),
                    "canonical_run": candidate_dir.resolve() == run_dir.resolve(),
                }
            )
    inventory = pd.DataFrame(rows)
    suffix = date_prefix if date_prefix else run_dir.name
    inventory.to_csv(csv_dir / f"figure_inventory_{suffix}.csv", index=False)
    return inventory


def create_curated_figures(run_dir: Path, csv_dir: Path, figure_dir: Path) -> None:
    curated_dir = run_dir / "figure_curated"
    curated_dir.mkdir(parents=True, exist_ok=True)
    for stale_path in curated_dir.glob("*.png"):
        stale_path.unlink()

    current_figures = sorted(figure_dir.glob("*.png"))
    manifest_rows = []
    for figure_path in current_figures:
        status, reason = classify_current_figure(figure_path.name, csv_dir)
        curated_path = ""
        if status in {"canonical_use", "supplementary"}:
            destination = curated_dir / figure_path.name
            try:
                # The curated view normally lives on the same filesystem as the
                # source figures. A hard link keeps both stable paths without
                # storing a second copy of every PNG. Fall back for cross-device
                # --outdir usage and filesystems that do not support hard links.
                destination.hardlink_to(figure_path)
            except OSError:
                shutil.copy2(figure_path, destination)
            curated_path = str(destination)
        manifest_rows.append(
            {
                "figure": figure_path.name,
                "status": status,
                "reason": reason,
                "source_path": str(figure_path),
                "curated_path": curated_path,
                "sha256": file_sha256(figure_path),
            }
        )

    existing_names = {path.name for path in current_figures}
    for expected in sorted(MAIN_CURATED_FIGURES | SUPPLEMENTARY_CURATED_FIGURES):
        if expected not in existing_names:
            manifest_rows.append(
                {
                    "figure": expected,
                    "status": "missing",
                    "reason": "Expected curated figure was not generated for this run.",
                    "source_path": "",
                    "curated_path": "",
                    "sha256": "",
                }
            )
    manifest = pd.DataFrame(manifest_rows).sort_values(["status", "figure"])
    manifest.to_csv(csv_dir / "figure_manifest.csv", index=False)

    inventory = write_figure_inventory(run_dir, csv_dir)
    print(f"Curated figures written to: {curated_dir}")
    print(f"Figure manifest written to: {csv_dir / 'figure_manifest.csv'}")
    if not inventory.empty:
        date_prefix = run_dir.name[:8] if len(run_dir.name) >= 8 and run_dir.name[:8].isdigit() else run_dir.name
        print(f"Same-day figure inventory written to: {csv_dir / f'figure_inventory_{date_prefix}.csv'}")


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    csv_dir = run_dir / "csv"
    figure_dir = args.outdir.resolve() if args.outdir else run_dir / "figure"
    figure_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads((run_dir / "model_config.json").read_text(encoding="utf-8"))
    dataset = pd.read_csv(csv_dir / "training_dataset.csv")

    setup_plot_style()
    plot_tafel_distribution(dataset, figure_dir)
    plot_anchor_distance(dataset, figure_dir)
    plot_mds_map(config, figure_dir)
    plot_confusion_matrix(csv_dir, figure_dir)
    plot_optuna_candidates(csv_dir, figure_dir)
    plot_distance_tuning_candidates(csv_dir, figure_dir)
    plot_feature_subset_screening(csv_dir, figure_dir)
    plot_engineered_feature_group_comparison(csv_dir, figure_dir)
    plot_feature_screening_workflow(run_dir, csv_dir, figure_dir)
    plot_solvent_feature_correlation(csv_dir, figure_dir)
    plot_catalyst_solvent_regime_heatmap(csv_dir, figure_dir)
    plot_subset_family_comparison(
        csv_dir,
        figure_dir,
        "solvent_redundancy_subset_comparison.png",
        "Solvent redundancy subset comparison",
        ["solvent_composition"],
    )
    plot_subset_family_comparison(
        csv_dir,
        figure_dir,
        "catalyst_solvent_interaction_subset_comparison.png",
        "Catalyst/solvent interaction subset comparison",
        ["catalyst_solvent_interaction"],
    )
    plot_main_vs_high_gt120_comparison(csv_dir, figure_dir)
    plot_high_confidence_model_comparison(csv_dir, figure_dir)
    plot_flat_vs_optuna(csv_dir, figure_dir)
    plot_distance_tuning_accuracy_comparison(csv_dir, figure_dir)
    plot_three_model_accuracy_comparison(csv_dir, figure_dir)
    plot_predicted_regime_summary(csv_dir, figure_dir)
    plot_permutation_importance(csv_dir, figure_dir)
    plot_grouped_permutation_importance(csv_dir, figure_dir)
    plot_confidence_threshold_curve(csv_dir, figure_dir)
    plot_ale_curves(csv_dir, figure_dir)
    plot_nearest_neighbor_distance_heatmap(csv_dir, figure_dir, config)
    plot_nearest_neighbor_similarity_heatmap(csv_dir, figure_dir, config)
    create_curated_figures(run_dir, csv_dir, figure_dir)

    print(f"Figures written to: {figure_dir}")


if __name__ == "__main__":
    main()
