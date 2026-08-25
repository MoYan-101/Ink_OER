"""Render a publication-ready active-model OOF performance figure.

The active endpoint is a posterior-soft three-class target.  This script
therefore compares class probabilities with posterior target masses; it does
not invent a continuous predicted Tafel slope.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap


STUDY_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = STUDY_ROOT.parent
SRC_ROOT = STUDY_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ink_tafel_study.plot_style import PALETTE, apply_publication_style  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402


ACTIVE_ROOT = (
    PROJECT_ROOT / "RESULTS" / "04_MODEL" / "PRESTO_policy_v2_complete"
)
PROBABILITY_DIR = ACTIVE_ROOT / "probability_engine" / "analyses"
POLICY_DIR = ACTIVE_ROOT / "policy_v2" / "analyses"
OUTPUT_BASE = (
    STUDY_ROOT / "docs" / "figures" / "presto_oof_model_performance"
)
RESULTS_PNG = ACTIVE_ROOT / "figures" / "oof_model_performance.png"

ACTIVE_MODEL = "presto_high_gate_direct_gower_conditional"
ACTIVE_POLICY = "presto_policy_only_soft_f05_mean_margin_v2"

CLASS_SPECS = (
    (
        "Low-slope",
        "q_low_60_side",
        "p_low_60_side",
        PALETTE["blue_main"],
    ),
    (
        "Intermediate-slope",
        "q_120_side",
        "p_120_side",
        PALETTE["teal"],
    ),
    (
        "High-slope",
        "q_high_off",
        "p_high_off",
        PALETTE["red_strong"],
    ),
)

Q_COLUMNS = tuple(spec[1] for spec in CLASS_SPECS)
P_COLUMNS = tuple(spec[2] for spec in CLASS_SPECS)
CLASS_LABELS = ("Low", "Intermediate", "High")


def _one_row(frame: pd.DataFrame, column: str, value: str) -> pd.Series:
    selected = frame.loc[frame[column].astype(str).eq(value)]
    if len(selected) != 1:
        raise ValueError(
            f"Expected one row where {column}={value!r}; found {len(selected)}"
        )
    return selected.iloc[0]


def _load_active_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    aggregated = pd.read_csv(PROBABILITY_DIR / "oof_aggregated.csv")
    probability = aggregated.loc[
        aggregated["evaluation_model"].astype(str).eq(ACTIVE_MODEL)
    ].copy()
    probability = probability.sort_values("record_id").reset_index(drop=True)
    if (
        len(probability) != 97
        or probability["record_id"].nunique() != 97
        or probability["cv_group_id"].nunique() != 80
        or not probability["n_repeated_oof"].eq(10).all()
    ):
        raise ValueError("Active record-aggregated OOF probability table is invalid")

    q = probability.loc[:, Q_COLUMNS].to_numpy(float)
    p = probability.loc[:, P_COLUMNS].to_numpy(float)
    if (
        not np.isfinite(q).all()
        or not np.isfinite(p).all()
        or np.any(q < 0)
        or np.any(p < 0)
        or not np.allclose(q.sum(axis=1), 1.0, atol=1.0e-12, rtol=0)
        or not np.allclose(p.sum(axis=1), 1.0, atol=1.0e-12, rtol=0)
    ):
        raise ValueError("Active OOF target or prediction simplex is invalid")

    policy_all = pd.read_csv(POLICY_DIR / "policy_record_aggregated.csv")
    policy = policy_all.loc[
        policy_all["decision_policy"].astype(str).eq(ACTIVE_POLICY)
    ].copy()
    policy = policy.sort_values("record_id").reset_index(drop=True)
    if len(policy) != 97 or policy["record_id"].nunique() != 97:
        raise ValueError("Active policy-v2 record table is invalid")
    if not probability["record_id"].astype(str).equals(
        policy["record_id"].astype(str)
    ):
        raise ValueError("Probability and policy record orders do not align")
    if not np.allclose(
        probability.loc[:, (*Q_COLUMNS, *P_COLUMNS)].to_numpy(float),
        policy.loc[:, (*Q_COLUMNS, *P_COLUMNS)].to_numpy(float),
        atol=1.0e-15,
        rtol=0,
    ):
        raise ValueError("Policy-v2 did not preserve the active probability rows")

    probability_metrics = _one_row(
        pd.read_csv(PROBABILITY_DIR / "aggregate_metrics.csv"),
        "evaluation_model",
        ACTIVE_MODEL,
    )
    policy_metrics = _one_row(
        pd.read_csv(POLICY_DIR / "policy_aggregate_metrics.csv"),
        "decision_policy",
        ACTIVE_POLICY,
    )

    brier_components = np.mean((p - q) ** 2, axis=0)
    if not np.isclose(
        brier_components.sum(),
        float(probability_metrics["multiclass_brier"]),
        atol=1.0e-12,
        rtol=0,
    ):
        raise ValueError("Plotted classwise Brier contributions do not sum")

    return probability, policy, probability_metrics, policy_metrics


def _confusion_matrix(
    probability: pd.DataFrame,
    policy: pd.DataFrame,
    policy_metrics: pd.Series,
) -> np.ndarray:
    q = probability.loc[:, Q_COLUMNS].to_numpy(float)
    target = np.argmax(q, axis=1)
    predicted = policy["predicted_class_index"].to_numpy(int)
    if np.any((predicted < 0) | (predicted > 2)):
        raise ValueError("Policy-v2 contains an invalid predicted class index")
    confusion = np.zeros((3, 3), dtype=int)
    np.add.at(confusion, (target, predicted), 1)
    registered = np.array(
        [
            [
                int(policy_metrics[f"confusion_low_low"]),
                int(policy_metrics[f"confusion_low_120"]),
                int(policy_metrics[f"confusion_low_high"]),
            ],
            [
                int(policy_metrics[f"confusion_120_low"]),
                int(policy_metrics[f"confusion_120_120"]),
                int(policy_metrics[f"confusion_120_high"]),
            ],
            [
                int(policy_metrics[f"confusion_high_low"]),
                int(policy_metrics[f"confusion_high_120"]),
                int(policy_metrics[f"confusion_high_high"]),
            ],
        ],
        dtype=int,
    )
    if not np.array_equal(confusion, registered):
        raise ValueError("Recomputed policy confusion does not match the active metric")
    return confusion


def _style_probability_axis(ax: plt.Axes) -> None:
    ax.plot(
        [0, 1],
        [0, 1],
        linestyle=(0, (4, 3)),
        linewidth=1.2,
        color="#4D4D4D",
        zorder=1,
    )
    ax.set_xlim(-0.035, 1.035)
    ax.set_ylim(-0.035, 1.035)
    ticks = np.linspace(0, 1, 5)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.grid(color="#D9DEE3", linewidth=0.6, alpha=0.75, zorder=0)
    ax.set_axisbelow(True)
    ax.set_aspect("equal", adjustable="box")


def _save(fig: plt.Figure) -> tuple[Path, ...]:
    OUTPUT_BASE.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for extension in ("png", "svg", "pdf"):
        path = OUTPUT_BASE.with_suffix(f".{extension}")
        metadata = (
            {"CreationDate": None, "ModDate": None}
            if extension == "pdf"
            else {"Date": None}
            if extension == "svg"
            else None
        )
        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
            metadata=metadata,
        )
        written.append(path)
    RESULTS_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        RESULTS_PNG,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    written.append(RESULTS_PNG)
    plt.close(fig)
    return tuple(written)


def render() -> tuple[Path, ...]:
    probability, policy, probability_metrics, policy_metrics = (
        _load_active_data()
    )
    confusion = _confusion_matrix(probability, policy, policy_metrics)
    normalized = confusion / confusion.sum(axis=1, keepdims=True)
    high_true_positive = int(confusion[2, 2])
    high_true_total = int(confusion[2, :].sum())
    high_alert_total = int(confusion[:, 2].sum())
    high_false_positive = high_alert_total - high_true_positive
    non_high_total = int(confusion[:2, :].sum())

    apply_publication_style(font_size=9)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.55))
    axes = np.asarray(axes)

    q = probability.loc[:, Q_COLUMNS].to_numpy(float)
    p = probability.loc[:, P_COLUMNS].to_numpy(float)
    for class_index, (title, q_column, p_column, color) in enumerate(
        CLASS_SPECS
    ):
        row, column = divmod(class_index, 2)
        ax = axes[row, column]
        _style_probability_axis(ax)
        ax.scatter(
            probability[q_column],
            probability[p_column],
            s=28,
            alpha=0.58,
            facecolor=color,
            edgecolor="white",
            linewidth=0.45,
            zorder=2,
        )
        component = float(np.mean((p[:, class_index] - q[:, class_index]) ** 2))
        ax.set_title(title, fontsize=11, fontweight="bold", pad=7)
        ax.set_xlabel(r"Posterior target mass, $q_k$")
        ax.set_ylabel(r"OOF predicted probability, $p_k$")
        annotation = f"Brier component = {component:.4f}"
        if class_index == 2:
            high_argmax_count = int(np.sum(np.argmax(p, axis=1) == 2))
            annotation += (
                f"\nmax $p_H$ = {p[:, 2].max():.3f}"
                f"\nargmax High = {high_argmax_count}/97"
            )
        ax.text(
            0.04,
            0.95,
            annotation,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.5,
            color="#272727",
            bbox={
                "boxstyle": "round,pad=0.22",
                "facecolor": "white",
                "edgecolor": "#CFCECE",
                "alpha": 0.9,
            },
            zorder=3,
        )
        ax.text(
            0.74,
            0.69,
            "equality",
            transform=ax.transAxes,
            rotation=45,
            fontsize=7,
            color="#767676",
            ha="center",
            va="center",
        )

    ax = axes[1, 1]
    cmap = LinearSegmentedColormap.from_list(
        "ink_confusion",
        ("#F7FAFC", "#D9EAF5", PALETTE["blue_secondary"], PALETTE["blue_main"]),
    )
    ax.imshow(normalized, cmap=cmap, vmin=0, vmax=1, aspect="equal")
    row_totals = confusion.sum(axis=1)
    ax.set_xticks(range(3), ("Low", "Interm.", "High"))
    ax.set_yticks(
        range(3),
        [f"{label} (n={total})" for label, total in zip(CLASS_LABELS, row_totals)],
    )
    ax.set_xlabel("Policy-v2 prediction")
    ax.set_ylabel("Posterior-modal target")
    ax.set_title(
        "Policy-v2 operational decisions\n"
        f"accuracy {float(policy_metrics['modal_accuracy']):.3f}  ·  "
        f"balanced accuracy {float(policy_metrics['balanced_accuracy']):.3f}  ·  "
        f"macro-F1 {float(policy_metrics['macro_f1']):.3f}",
        fontsize=9.5,
        fontweight="bold",
        pad=7,
    )
    ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 3, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.6)
    ax.tick_params(which="minor", bottom=False, left=False)
    for row in range(3):
        for column in range(3):
            fraction = float(normalized[row, column])
            color = "white" if fraction >= 0.50 else "#172B3A"
            ax.text(
                column,
                row,
                f"{confusion[row, column]}\n({fraction:.0%})",
                ha="center",
                va="center",
                color=color,
                fontsize=9,
                fontweight="bold",
            )
    ax.text(
        0.5,
        -0.20,
        (
            f"High alert: recall {high_true_positive}/{high_true_total}  ·  "
            f"precision {high_true_positive}/{high_alert_total}  ·  "
            f"FPR {high_false_positive}/{non_high_total}"
        ),
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8,
        color="#4D4D4D",
    )
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.9)
        spine.set_color("#767676")

    for label, ax in zip(
        ("a", "b", "c"),
        (axes[0, 0], axes[0, 1], axes[1, 0]),
    ):
        ax.text(
            -0.18,
            1.10,
            label,
            transform=ax.transAxes,
            fontsize=12,
            fontweight="bold",
            ha="left",
            va="top",
        )
    axes[1, 1].text(
        0.025,
        0.975,
        "d",
        transform=axes[1, 1].transAxes,
        fontsize=12,
        fontweight="bold",
        color="white",
        ha="left",
        va="top",
        zorder=5,
    )

    fig.suptitle(
        "Connected-group out-of-fold predictive performance",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.947,
        (
            "Probability engine: posterior-weighted log loss "
            f"{float(probability_metrics['soft_log_loss']):.3f}  ·  "
            f"multiclass Brier {float(probability_metrics['multiclass_brier']):.4f}  ·  "
            "posterior-modal argmax accuracy "
            f"{float(probability_metrics['modal_accuracy']):.3f}"
        ),
        ha="center",
        va="top",
        fontsize=8.5,
        color="#4D4D4D",
    )
    fig.text(
        0.5,
        0.016,
        (
            "Probability engine: record-aggregated connected-group OOF estimates "
            "(97 records; 80 groups; 10 outer-test predictions/record).\n"
            "q integrates 8,000 slope-posterior draws. Policy-v2 metrics are conditional on the globally "
            "selected post-hoc rule; no independent confirmation."
        ),
        ha="center",
        va="bottom",
        fontsize=7.0,
        color="#506273",
    )
    fig.subplots_adjust(
        left=0.105,
        right=0.975,
        bottom=0.145,
        top=0.865,
        wspace=0.34,
        hspace=0.52,
    )
    return _save(fig)


if __name__ == "__main__":
    for output in render():
        print(output)
