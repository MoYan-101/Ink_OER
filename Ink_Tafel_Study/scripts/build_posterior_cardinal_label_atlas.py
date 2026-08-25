#!/usr/bin/env python3
"""Build a descriptive all-97 atlas of the frozen posterior class labels.

This script does not fit or evaluate a classifier.  It reads the completed
formal ±20% target-label registry, joins the approved target summary, verifies
the four-class probability simplex, and publishes a separate descriptive
atlas so the formal run directory remains unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Final

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

from ink_tafel_study.plot_style import apply_publication_style, save_figure


CLASS_COLUMNS: Final[tuple[str, ...]] = (
    "q_low_30_40_like",
    "q_60_like",
    "q_120_like",
    "q_off_cardinal",
)
CLASS_ORDER: Final[tuple[str, ...]] = (
    "low_30_40_like",
    "60_like",
    "120_like",
    "off_cardinal",
)
CLASS_LABELS: Final[dict[str, str]] = {
    "low_30_40_like": "30/40-like",
    "60_like": "60-like",
    "120_like": "120-like",
    "off_cardinal": "Off-cardinal",
}
CLASS_COLORS: Final[dict[str, str]] = {
    "low_30_40_like": "#0F4D92",
    "60_like": "#42949E",
    "120_like": "#D18F24",
    "off_cardinal": "#6B6B6B",
}
LABEL_SOURCE_RELATIVE: Final[Path] = Path(
    "registry/width_20/hierarchical_soft_labels.csv"
)
TARGET_SOURCE_RELATIVE: Final[Path] = Path("inputs/target_registry.csv")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _save_manual_layout_figure(
    fig: plt.Figure,
    output_base: Path,
    *,
    dpi: int,
) -> list[Path]:
    """Save a figure whose GridSpec/colorbar layout is already explicit."""
    output_base.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for extension in ("png", "pdf"):
        path = output_base.with_suffix(f".{extension}")
        metadata = (
            {"CreationDate": None, "ModDate": None}
            if extension == "pdf"
            else None
        )
        fig.savefig(
            path,
            dpi=dpi,
            bbox_inches="tight",
            facecolor="white",
            metadata=metadata,
        )
        written.append(path)
    plt.close(fig)
    return written


def _label_state(probability: float) -> str:
    if probability >= 0.80:
        return "concentrated_ge_0.80"
    if probability >= 0.50:
        return "modal_majority_0.50_to_0.80"
    return "diffuse_no_class_majority_lt_0.50"


def _read_and_validate(run_dir: Path) -> tuple[pd.DataFrame, dict[str, object]]:
    label_path = run_dir / LABEL_SOURCE_RELATIVE
    target_path = run_dir / TARGET_SOURCE_RELATIVE
    for path in (label_path, target_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    labels = pd.read_csv(label_path)
    targets = pd.read_csv(target_path)

    required_label_columns = {
        "record_id",
        "curve_id",
        "cv_group_id",
        "electrolyte_scope",
        "q_30_like",
        "q_40_like",
        *CLASS_COLUMNS,
        "hierarchical_modal_label",
        "hierarchical_max_probability",
        "hierarchical_entropy",
        "n_draws",
        "n_nonpositive_draws",
    }
    missing_labels = sorted(required_label_columns - set(labels.columns))
    if missing_labels:
        raise ValueError(f"Missing label columns: {missing_labels}")

    required_target_columns = {
        "record_id",
        "curve_id",
        "publication_id",
        "doi",
        "target_value_mV_dec",
        "target_interval_low_mV_dec",
        "target_interval_high_mV_dec",
    }
    missing_targets = sorted(required_target_columns - set(targets.columns))
    if missing_targets:
        raise ValueError(f"Missing target columns: {missing_targets}")

    if len(labels) != 97 or labels["record_id"].nunique() != 97:
        raise ValueError("Expected exactly 97 unique target-label records")
    if set(labels["record_id"]) != set(range(1, 98)):
        raise ValueError("Expected contiguous record_id values 1..97")
    if labels["curve_id"].nunique() != 97:
        raise ValueError("Expected exactly 97 unique curve IDs")
    if labels["cv_group_id"].nunique() != 80:
        raise ValueError("Expected exactly 80 connected groups")
    if not labels["n_draws"].eq(8000).all():
        raise ValueError("Every record must retain exactly 8,000 posterior draws")

    probabilities = labels.loc[:, CLASS_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(probabilities).all():
        raise ValueError("Four-class probabilities must all be finite")
    if np.any(probabilities < -1e-12) or np.any(probabilities > 1.0 + 1e-12):
        raise ValueError("Four-class probabilities must lie in [0, 1]")
    simplex_error = float(np.max(np.abs(probabilities.sum(axis=1) - 1.0)))
    if simplex_error > 1e-10:
        raise ValueError(f"Four-class simplex error is too large: {simplex_error}")

    q_low_error = float(
        np.max(
            np.abs(
                labels["q_low_30_40_like"].to_numpy(dtype=float)
                - labels[["q_30_like", "q_40_like"]]
                .sum(axis=1)
                .to_numpy(dtype=float)
            )
        )
    )
    if q_low_error > 1e-10:
        raise ValueError(f"q_low != q_30 + q_40: max error {q_low_error}")

    modal_from_probabilities = np.asarray(CLASS_ORDER, dtype=object)[
        np.argmax(probabilities, axis=1)
    ]
    modal_from_source = labels["hierarchical_modal_label"].astype(str).to_numpy()
    if not np.array_equal(modal_from_probabilities, modal_from_source):
        raise ValueError("Hierarchical modal labels do not match four-class argmax")

    if targets["record_id"].nunique() != 97:
        raise ValueError("Expected 97 unique target-registry records")
    merged = labels.merge(
        targets[
            [
                "record_id",
                "curve_id",
                "publication_id",
                "doi",
                "target_value_mV_dec",
                "target_interval_low_mV_dec",
                "target_interval_high_mV_dec",
            ]
        ],
        on="record_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_target"),
    )
    if merged["curve_id_target"].isna().any():
        raise ValueError("Target-registry join is incomplete")
    if not merged["curve_id"].astype(str).eq(
        merged["curve_id_target"].astype(str)
    ).all():
        raise ValueError("Curve IDs disagree between label and target registries")

    merged["target_entropy_normalized"] = (
        merged["hierarchical_entropy"].astype(float) / math.log(4.0)
    )
    merged["label_state"] = merged["hierarchical_max_probability"].map(
        _label_state
    )
    merged["modal_class_order"] = pd.Categorical(
        merged["hierarchical_modal_label"],
        categories=CLASS_ORDER,
        ordered=True,
    )
    ordered = merged.sort_values(
        [
            "modal_class_order",
            "hierarchical_max_probability",
            "record_id",
        ],
        ascending=[True, False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    ordered["atlas_sort_order"] = np.arange(1, len(ordered) + 1)

    output_columns = [
        "record_id",
        "curve_id",
        "cv_group_id",
        "electrolyte_scope",
        "publication_id",
        "doi",
        "target_value_mV_dec",
        "target_interval_low_mV_dec",
        "target_interval_high_mV_dec",
        "q_30_like",
        "q_40_like",
        "q_low_30_40_like",
        "q_60_like",
        "q_120_like",
        "q_off_cardinal",
        "hierarchical_modal_label",
        "hierarchical_max_probability",
        "hierarchical_entropy",
        "target_entropy_normalized",
        "label_state",
        "n_draws",
        "n_nonpositive_draws",
        "atlas_sort_order",
    ]
    atlas = ordered.loc[:, output_columns].rename(
        columns={
            "target_value_mV_dec": "target_median_mV_dec",
            "target_interval_low_mV_dec": "target_interval_95_low_mV_dec",
            "target_interval_high_mV_dec": "target_interval_95_high_mV_dec",
            "hierarchical_modal_label": "modal_class",
            "hierarchical_max_probability": "modal_probability",
            "hierarchical_entropy": "target_entropy",
        }
    )

    diagnostics: dict[str, object] = {
        "n_records": int(len(atlas)),
        "n_curves": int(atlas["curve_id"].nunique()),
        "n_connected_groups": int(atlas["cv_group_id"].nunique()),
        "draws_per_record": 8000,
        "probability_simplex_max_abs_error": simplex_error,
        "q_low_identity_max_abs_error": q_low_error,
        "n_modal_probability_ge_0_80": int(
            atlas["modal_probability"].ge(0.80).sum()
        ),
        "n_modal_probability_ge_0_50_lt_0_80": int(
            (
                atlas["modal_probability"].ge(0.50)
                & atlas["modal_probability"].lt(0.80)
            ).sum()
        ),
        "n_modal_probability_lt_0_50": int(
            atlas["modal_probability"].lt(0.50).sum()
        ),
        "median_modal_probability": float(atlas["modal_probability"].median()),
        "label_source_sha256": _sha256(label_path),
        "target_source_sha256": _sha256(target_path),
    }
    return atlas, diagnostics


def _summary_table(atlas: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for class_name, probability_column in zip(
        CLASS_ORDER, CLASS_COLUMNS, strict=True
    ):
        modal_rows = atlas["modal_class"].eq(class_name)
        rows.append(
            {
                "class_name": class_name,
                "display_label": CLASS_LABELS[class_name],
                "modal_record_count": int(modal_rows.sum()),
                "effective_posterior_mass": float(
                    atlas[probability_column].sum()
                ),
                "effective_posterior_mass_share": float(
                    atlas[probability_column].mean()
                ),
                "modal_probability_ge_0_50_count": int(
                    (modal_rows & atlas["modal_probability"].ge(0.50)).sum()
                ),
                "modal_probability_ge_0_80_count": int(
                    (modal_rows & atlas["modal_probability"].ge(0.80)).sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def _plot_label_atlas(atlas: pd.DataFrame, output_base: Path) -> list[Path]:
    apply_publication_style(8)
    probabilities = atlas.loc[:, CLASS_COLUMNS].to_numpy(dtype=float)
    n_records = len(atlas)
    class_index = {
        class_name: index for index, class_name in enumerate(CLASS_ORDER)
    }
    modal_indices = (
        atlas["modal_class"].map(class_index).to_numpy(dtype=int)
    )

    probability_cmap = LinearSegmentedColormap.from_list(
        "posterior_probability_blue",
        ["#FAFCFE", "#D7E5F2", "#86AED3", "#0F4D92"],
    )
    modal_cmap = ListedColormap([CLASS_COLORS[name] for name in CLASS_ORDER])

    fig = plt.figure(figsize=(13.8, 27.5))
    grid = fig.add_gridspec(
        1,
        3,
        width_ratios=(4.0, 0.20, 3.45),
        left=0.15,
        right=0.985,
        top=0.935,
        bottom=0.055,
        wspace=0.035,
    )
    ax_heat = fig.add_subplot(grid[0, 0])
    ax_strip = fig.add_subplot(grid[0, 1], sharey=ax_heat)
    ax_info = fig.add_subplot(grid[0, 2], sharey=ax_heat)

    ax_strip.imshow(
        modal_indices[:, None],
        cmap=modal_cmap,
        vmin=-0.5,
        vmax=len(CLASS_ORDER) - 0.5,
        aspect="auto",
        interpolation="nearest",
    )
    ax_strip.set_xticks([])
    ax_strip.set_yticks([])
    for spine in ax_strip.spines.values():
        spine.set_visible(False)

    image = ax_heat.imshow(
        probabilities,
        cmap=probability_cmap,
        vmin=0.0,
        vmax=1.0,
        aspect="auto",
        interpolation="nearest",
    )
    ax_heat.set_xticks(np.arange(len(CLASS_COLUMNS)))
    ax_heat.set_xticklabels(
        [CLASS_LABELS[name] for name in CLASS_ORDER],
        fontsize=9,
    )
    ax_heat.xaxis.tick_top()
    ax_heat.tick_params(axis="x", length=0, pad=7)
    ax_heat.set_yticks(np.arange(n_records))
    ax_heat.set_yticklabels(
        [
            f"Record {record_id:03d} · {curve_id}"
            for record_id, curve_id in zip(
                atlas["record_id"].astype(int),
                atlas["curve_id"].astype(str),
                strict=True,
            )
        ],
        fontsize=6.6,
    )
    ax_heat.tick_params(axis="y", length=0, pad=4)
    ax_strip.tick_params(
        axis="y",
        left=False,
        right=False,
        labelleft=False,
        labelright=False,
    )
    for spine in ax_heat.spines.values():
        spine.set_visible(False)

    for row_index in range(n_records):
        for column_index in range(len(CLASS_COLUMNS)):
            value = probabilities[row_index, column_index]
            ax_heat.text(
                column_index,
                row_index,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=5.6,
                color="white" if value >= 0.58 else "#202124",
            )
        ax_heat.add_patch(
            Rectangle(
                (modal_indices[row_index] - 0.5, row_index - 0.5),
                1.0,
                1.0,
                fill=False,
                edgecolor="#111111",
                linewidth=0.9,
            )
        )

    start = 0
    for class_name in CLASS_ORDER:
        count = int(atlas["modal_class"].eq(class_name).sum())
        end = start + count
        if end < n_records:
            for axis in (ax_strip, ax_heat, ax_info):
                axis.axhline(end - 0.5, color="#111111", linewidth=1.1)
        middle = (start + end - 1) / 2.0
        strip_text_color = (
            "#111111" if class_name == "120_like" else "#FFFFFF"
        )
        ax_strip.text(
            0,
            middle,
            f"{CLASS_LABELS[class_name]}\n(n={count})",
            ha="center",
            va="center",
            rotation=90,
            color=strip_text_color,
            fontsize=6.2,
            fontweight="bold",
        )
        start = end

    ax_info.set_xlim(0.0, 1.0)
    ax_info.set_ylim(n_records - 0.5, -0.5)
    ax_info.axis("off")
    ax_info.text(
        0.01,
        -1.15,
        "pmax",
        ha="left",
        va="bottom",
        fontsize=8,
        fontweight="bold",
        clip_on=False,
    )
    ax_info.text(
        0.18,
        -1.15,
        r"Posterior median [95% interval], mV dec$^{-1}$",
        ha="left",
        va="bottom",
        fontsize=8,
        fontweight="bold",
        clip_on=False,
    )
    ax_info.text(
        0.88,
        -1.15,
        "State",
        ha="left",
        va="bottom",
        fontsize=8,
        fontweight="bold",
        clip_on=False,
    )
    state_short = {
        "concentrated_ge_0.80": "≥0.80",
        "modal_majority_0.50_to_0.80": "0.50–0.80",
        "diffuse_no_class_majority_lt_0.50": "<0.50",
    }
    for row_index, row in atlas.iterrows():
        ax_info.text(
            0.01,
            row_index,
            f"{row['modal_probability']:.2f}",
            ha="left",
            va="center",
            fontsize=5.8,
            color="#202124",
        )
        ax_info.text(
            0.18,
            row_index,
            (
                f"{row['target_median_mV_dec']:.1f} "
                f"[{row['target_interval_95_low_mV_dec']:.1f}, "
                f"{row['target_interval_95_high_mV_dec']:.1f}]"
            ),
            ha="left",
            va="center",
            fontsize=5.8,
            color="#202124",
        )
        ax_info.text(
            0.88,
            row_index,
            state_short[str(row["label_state"])],
            ha="left",
            va="center",
            fontsize=5.6,
            color="#4D4D4D",
        )

    fig.suptitle(
        "Posterior class membership for all 97 records",
        x=0.15,
        y=0.982,
        ha="left",
        va="top",
        fontsize=16,
        fontweight="bold",
        color="#202124",
    )
    fig.text(
        0.15,
        0.958,
        (
            "Frozen ±20% primary labels. Rows are ordered by modal class and "
            "then by modal probability; the boxed cell is the descriptive "
            "modal label, while training uses the full four-class soft vector."
        ),
        ha="left",
        va="top",
        fontsize=9.2,
        color="#4D4D4D",
    )
    legend_handles = [
        Patch(
            facecolor=CLASS_COLORS[class_name],
            edgecolor="none",
            label=CLASS_LABELS[class_name],
        )
        for class_name in CLASS_ORDER
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.985),
        ncol=4,
        fontsize=8,
        title="Modal-class strip",
        title_fontsize=8,
        frameon=False,
    )
    colorbar = fig.colorbar(
        image,
        ax=[ax_heat, ax_info],
        orientation="horizontal",
        fraction=0.013,
        pad=0.012,
        aspect=55,
    )
    colorbar.set_label("Posterior class probability", fontsize=8)
    colorbar.ax.tick_params(labelsize=7, length=2)
    return _save_manual_layout_figure(
        fig,
        output_base,
        dpi=240,
    )


def _plot_summary(
    summary: pd.DataFrame,
    diagnostics: dict[str, object],
    output_base: Path,
) -> list[Path]:
    apply_publication_style(10)
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12.2, 5.4),
        gridspec_kw={"width_ratios": (1.5, 1.0)},
    )
    ax_classes, ax_states = axes

    y = np.arange(len(summary))
    height = 0.32
    class_colors = [
        CLASS_COLORS[class_name] for class_name in summary["class_name"]
    ]
    modal_bars = ax_classes.barh(
        y - height / 2,
        summary["modal_record_count"],
        height=height,
        color=class_colors,
        edgecolor="#202124",
        linewidth=0.5,
        label="Modal record count",
    )
    mass_bars = ax_classes.barh(
        y + height / 2,
        summary["effective_posterior_mass"],
        height=height,
        color="white",
        edgecolor=class_colors,
        linewidth=1.6,
        hatch="///",
        label="Effective posterior mass",
    )
    ax_classes.set_yticks(y)
    ax_classes.set_yticklabels(summary["display_label"])
    ax_classes.invert_yaxis()
    ax_classes.set_xlim(0, 50)
    ax_classes.set_xlabel("Record-equivalent count")
    ax_classes.set_title("Modal count and fractional posterior mass", loc="left")
    ax_classes.grid(axis="x", color="#E3E3E3", linewidth=0.7)
    ax_classes.set_axisbelow(True)
    ax_classes.legend(loc="lower right")
    for bars, values, prefix in (
        (modal_bars, summary["modal_record_count"], "modal"),
        (mass_bars, summary["effective_posterior_mass"], "mass"),
    ):
        for bar, value in zip(bars, values, strict=True):
            ax_classes.text(
                bar.get_width() + 0.7,
                bar.get_y() + bar.get_height() / 2,
                (
                    f"{prefix} {value:.0f}"
                    if float(value).is_integer()
                    else f"{prefix} {value:.2f}"
                ),
                ha="left",
                va="center",
                fontsize=8,
                color="#202124",
            )
    ax_classes.get_legend().remove()

    state_labels = (
        "pmax ≥ 0.80",
        "0.50 ≤ pmax < 0.80",
        "pmax < 0.50",
    )
    state_counts = np.asarray(
        [
            diagnostics["n_modal_probability_ge_0_80"],
            diagnostics["n_modal_probability_ge_0_50_lt_0_80"],
            diagnostics["n_modal_probability_lt_0_50"],
        ],
        dtype=float,
    )
    state_colors = ("#0F4D92", "#86AED3", "#D7E5F2")
    state_bars = ax_states.barh(
        np.arange(3),
        state_counts,
        color=state_colors,
        edgecolor="#202124",
        linewidth=0.5,
    )
    ax_states.set_yticks(np.arange(3))
    ax_states.set_yticklabels(state_labels)
    ax_states.invert_yaxis()
    ax_states.set_xlim(0, 60)
    ax_states.set_xlabel("Records")
    ax_states.set_title("Modal-label concentration", loc="left")
    ax_states.grid(axis="x", color="#E3E3E3", linewidth=0.7)
    ax_states.set_axisbelow(True)
    for bar, value in zip(state_bars, state_counts, strict=True):
        ax_states.text(
            bar.get_width() + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{int(value)}",
            ha="left",
            va="center",
            fontsize=9,
            color="#202124",
        )

    fig.suptitle(
        "Class-membership summary for 97 records",
        x=0.06,
        y=0.995,
        ha="left",
        va="top",
        fontsize=15,
        fontweight="bold",
        color="#202124",
    )
    fig.text(
        0.06,
        0.94,
        (
            "Frozen ±20% primary labels. Modal counts use the four-class "
            "argmax only for display; effective mass sums each record's "
            "fractional posterior class probability."
        ),
        ha="left",
        va="top",
        fontsize=8.8,
        color="#4D4D4D",
    )
    return save_figure(
        fig,
        output_base,
        formats=("png", "pdf"),
        dpi=300,
    )


def _write_readme(
    output_dir: Path,
    summary: pd.DataFrame,
    diagnostics: dict[str, object],
    run_dir: Path,
) -> Path:
    modal_lists: list[str] = []
    atlas = pd.read_csv(output_dir / "tables/all97_primary_width_soft_labels.csv")
    for class_name in CLASS_ORDER:
        record_ids = (
            atlas.loc[atlas["modal_class"].eq(class_name), "record_id"]
            .astype(int)
            .sort_values()
            .tolist()
        )
        modal_lists.append(
            f"- `{CLASS_LABELS[class_name]}` ({len(record_ids)}): "
            + ", ".join(f"{record_id:03d}" for record_id in record_ids)
        )

    summary_lines = [
        (
            f"- `{row.display_label}`: modal count "
            f"{int(row.modal_record_count)}, effective posterior mass "
            f"{row.effective_posterior_mass:.6f}"
        )
        for row in summary.itertuples(index=False)
    ]
    text = "\n".join(
        [
            "# Posterior cardinal label atlas: all 97 records",
            "",
            "This is a descriptive derivative of the completed formal "
            "posterior-aware classification target registry. It does not "
            "refit a model and does not modify the formal run.",
            "",
            "## Label definition",
            "",
            "- Primary width: linear ±20% classic neighborhoods.",
            "- Active four-class response: "
            "`low_30_40_like / 60_like / 120_like / off_cardinal`.",
            "- `q_low_30_40_like = q_30_like + q_40_like`; the separate "
            "30-versus-40 model remains prohibited by its support gate.",
            "- `modal_class` is the descriptive four-class argmax. The "
            "complete soft vector remains the supervised response.",
            "",
            "## Summary",
            "",
            *summary_lines,
            "",
            f"- `pmax >= 0.80`: "
            f"{diagnostics['n_modal_probability_ge_0_80']}/97.",
            f"- `0.50 <= pmax < 0.80`: "
            f"{diagnostics['n_modal_probability_ge_0_50_lt_0_80']}/97.",
            f"- `pmax < 0.50`: "
            f"{diagnostics['n_modal_probability_lt_0_50']}/97.",
            "",
            "## Descriptive modal-label lists",
            "",
            *modal_lists,
            "",
            "## Files",
            "",
            "- `tables/all97_primary_width_soft_labels.csv`: exact "
            "per-record probabilities, modal display label, target median "
            "and 95% interval.",
            "- `tables/class_membership_summary.csv`: modal counts and "
            "effective posterior mass.",
            "- `figures/all97_primary_width_soft_label_heatmap.{png,pdf}`: "
            "97 x 4 probability atlas.",
            "- `figures/all97_primary_width_label_summary.{png,pdf}`: "
            "class and label-concentration summary.",
            "- `source_binding.json`: source paths, hashes, and QA checks.",
            "- `artifact_manifest.csv`: derived-file hashes.",
            "",
            "## Source boundary",
            "",
            f"- Formal run: `{run_dir}`",
            f"- Label source SHA256: "
            f"`{diagnostics['label_source_sha256']}`",
            f"- Target source SHA256: "
            f"`{diagnostics['target_source_sha256']}`",
            "",
            "These labels describe apparent slope neighborhoods. They are "
            "not mechanisms, unique rate-determining steps, causal effects, "
            "or certainty statements.",
            "",
        ]
    )
    readme_path = output_dir / "README.md"
    readme_path.write_text(text, encoding="utf-8")
    return readme_path


def _write_binding(
    output_dir: Path,
    run_dir: Path,
    diagnostics: dict[str, object],
) -> Path:
    source_files = []
    for relative_path in (LABEL_SOURCE_RELATIVE, TARGET_SOURCE_RELATIVE):
        path = run_dir / relative_path
        source_files.append(
            {
                "path": str(path),
                "sha256": _sha256(path),
                "size_bytes": path.stat().st_size,
            }
        )
    payload = {
        "artifact_id": "posterior_cardinal_label_atlas_all97_20260724",
        "artifact_role": "descriptive_derivative_not_model_fit",
        "formal_run": str(run_dir),
        "generator": {
            "path": str(Path(__file__).resolve()),
            "sha256": _sha256(Path(__file__).resolve()),
        },
        "primary_relative_half_width": 0.20,
        "active_classes": list(CLASS_ORDER),
        "source_files": source_files,
        "qa": diagnostics,
    }
    path = output_dir / "source_binding.json"
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def _write_manifest(output_dir: Path) -> Path:
    manifest_path = output_dir / "artifact_manifest.csv"
    files = sorted(
        path
        for path in output_dir.rglob("*")
        if path.is_file() and path != manifest_path
    )
    rows = [
        {
            "relative_path": str(path.relative_to(output_dir)),
            "size_bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
        for path in files
    ]
    pd.DataFrame(rows).to_csv(manifest_path, index=False)
    return manifest_path


def build_atlas(run_dir: Path, output_dir: Path) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    atlas, diagnostics = _read_and_validate(run_dir)
    summary = _summary_table(atlas)
    atlas_path = tables_dir / "all97_primary_width_soft_labels.csv"
    summary_path = tables_dir / "class_membership_summary.csv"
    atlas.sort_values("record_id", kind="mergesort").to_csv(
        atlas_path,
        index=False,
    )
    summary.to_csv(summary_path, index=False)

    atlas_figures = _plot_label_atlas(
        atlas,
        figures_dir / "all97_primary_width_soft_label_heatmap",
    )
    summary_figures = _plot_summary(
        summary,
        diagnostics,
        figures_dir / "all97_primary_width_label_summary",
    )
    readme_path = _write_readme(
        output_dir,
        summary,
        diagnostics,
        run_dir,
    )
    binding_path = _write_binding(output_dir, run_dir, diagnostics)
    manifest_path = _write_manifest(output_dir)

    return {
        "output_dir": str(output_dir),
        "atlas_table": str(atlas_path),
        "summary_table": str(summary_path),
        "atlas_figures": [str(path) for path in atlas_figures],
        "summary_figures": [str(path) for path in summary_figures],
        "readme": str(readme_path),
        "source_binding": str(binding_path),
        "artifact_manifest": str(manifest_path),
        "qa": diagnostics,
    }


def _parse_args() -> argparse.Namespace:
    repository_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=(
            repository_root
            / "RESULTS/04_WORKBOOKS/posterior_cardinal_all97_v2_20260724"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            repository_root
            / "RESULTS/04_WORKBOOKS/"
            "posterior_cardinal_label_atlas_all97_20260724"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = build_atlas(
        args.run_dir.resolve(),
        args.output_dir.resolve(),
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
