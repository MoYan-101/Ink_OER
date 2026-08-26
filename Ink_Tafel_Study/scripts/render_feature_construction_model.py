"""Render the active feature-construction and probability-engine diagram."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "docs" / "figures"
SVG_PATH = OUTPUT_DIR / "presto_feature_construction_model.svg"
PNG_PATH = OUTPUT_DIR / "presto_feature_construction_model.png"

COLORS = {
    "ink": "#172B3A",
    "muted": "#506273",
    "line": "#8A9AA8",
    "context": "#007F6D",
    "context_fill": "#E8F5F2",
    "high": "#0072B2",
    "high_fill": "#E8F3FA",
    "conditional": "#D55E00",
    "conditional_fill": "#FCEFE8",
    "merge": "#7A4E9D",
    "merge_fill": "#F4EDF8",
    "policy_fill": "#F3F5F7",
    "white": "#FFFFFF",
}


def add_box(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    text: str,
    *,
    face: str,
    edge: str,
    fontsize: float = 10.0,
    weight: str = "normal",
    linestyle: str = "solid",
    linewidth: float = 1.5,
    text_color: str | None = None,
    zorder: int = 2,
):
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.012",
        linewidth=linewidth,
        edgecolor=edge,
        facecolor=face,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=weight,
        color=text_color or COLORS["ink"],
        linespacing=1.25,
        zorder=zorder + 1,
    )
    return patch


def add_arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str,
    connectionstyle: str = "arc3,rad=0",
    linestyle: str = "solid",
    linewidth: float = 1.8,
    zorder: int = 3,
):
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=14,
        linewidth=linewidth,
        color=color,
        linestyle=linestyle,
        connectionstyle=connectionstyle,
        shrinkA=2,
        shrinkB=2,
        zorder=zorder,
    )
    ax.add_patch(arrow)
    return arrow


def render() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(16, 9), facecolor=COLORS["white"])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.965,
        "Feature construction and hierarchical probability engine",
        ha="center",
        va="top",
        fontsize=20,
        fontweight="bold",
        color=COLORS["ink"],
    )
    ax.text(
        0.5,
        0.925,
        "Seven shared context descriptors + one branch-specific formulation descriptor",
        ha="center",
        va="top",
        fontsize=11,
        color=COLORS["muted"],
    )

    ax.text(
        0.515,
        0.892,
        "A   High-slope probability",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color=COLORS["high"],
    )
    ax.text(
        0.515,
        0.485,
        "B   Conditional Low / Intermediate allocation",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color=COLORS["conditional"],
    )

    add_box(
        ax,
        0.025,
        0.335,
        0.195,
        0.42,
        "SHARED CONTEXT BLOCK\n\n"
        "Catalyst family\n"
        "Catalyst loading\n"
        "Electrolyte molarity\n"
        "Rotation rate\n"
        "Scan rate\n"
        "iR compensation\n"
        "Electrolyte regime",
        face=COLORS["context_fill"],
        edge=COLORS["context"],
        fontsize=10.2,
        weight="bold",
    )

    add_box(
        ax,
        0.025,
        0.095,
        0.195,
        0.155,
        "FOLD-LOCAL PREPROCESSING\n\n"
        "log transforms • median imputation\n"
        "rare-level pooling • constant removal\n"
        "PCA and Gower ranges fitted on training only",
        face=COLORS["policy_fill"],
        edge=COLORS["line"],
        fontsize=8.8,
        weight="bold",
    )

    add_box(
        ax,
        0.265,
        0.685,
        0.185,
        0.15,
        "COMPOSITE SOLVENT-\nPROPERTY COORDINATE\n\n"
        "surface tension + density\n"
        "+ best-available dielectric\n"
        "→ median • z-score • PCA1",
        face=COLORS["high_fill"],
        edge=COLORS["high"],
        fontsize=9.3,
        weight="bold",
    )

    add_box(
        ax,
        0.485,
        0.65,
        0.19,
        0.22,
        "BLOCK-BALANCED\nGOWER SPACE\n\n"
        "context block = 0.5\n"
        "property block = 0.5\n\n"
        "5-neighbor mean distance\n"
        "(training: exclude same group)",
        face=COLORS["high_fill"],
        edge=COLORS["high"],
        fontsize=9.0,
        weight="bold",
    )

    add_box(
        ax,
        0.715,
        0.695,
        0.125,
        0.145,
        "PRESTO-INSPIRED\nHIGH GATE\n\n"
        "direct input:\n"
        "gower_novelty\n\n"
        "output:  p_H",
        face=COLORS["high"],
        edge=COLORS["high"],
        fontsize=9.2,
        weight="bold",
        text_color=COLORS["white"],
    )

    add_box(
        ax,
        0.265,
        0.25,
        0.185,
        0.15,
        "IONOMER-SOLUTION /\nSOLVENT VOLUME RATIO\n\n"
        "Vionomer stock solution\n"
        "/ ΣVnon-ionomer solvents\n"
        "→ ln(1 + ratio)",
        face=COLORS["conditional_fill"],
        edge=COLORS["conditional"],
        fontsize=9.3,
        weight="bold",
    )

    add_box(
        ax,
        0.485,
        0.205,
        0.19,
        0.235,
        "MULTISCALE DIRECT-GOWER\n\n"
        "context block = 0.5\n"
        "ionomer-ratio block = 0.5\n\n"
        "k = 9, 15, 21, 25, 31, 40\n"
        "six full 3-class vectors\n"
        "averaged equally",
        face=COLORS["conditional_fill"],
        edge=COLORS["conditional"],
        fontsize=9.4,
        weight="bold",
    )

    add_box(
        ax,
        0.715,
        0.255,
        0.125,
        0.145,
        "CONDITIONAL\nALLOCATION\n\n"
        "P(Low | non-High)\n"
        "P(Intermediate |\nnon-High)",
        face=COLORS["conditional"],
        edge=COLORS["conditional"],
        fontsize=9.0,
        weight="bold",
        text_color=COLORS["white"],
    )

    add_box(
        ax,
        0.872,
        0.405,
        0.105,
        0.27,
        "THREE-REGION\nPROBABILITY\n\n"
        "p_H = p_H,gate\n\n"
        "p_L = (1−p_H)c_L\n"
        "p_I = (1−p_H)c_I\n\n"
        "p_L + p_I + p_H = 1",
        face=COLORS["merge_fill"],
        edge=COLORS["merge"],
        fontsize=9.1,
        weight="bold",
    )

    add_box(
        ax,
        0.85,
        0.095,
        0.145,
        0.145,
        "POLICY-v2  |  ACTION INSET\n"
        "outside probability engine\n\n"
        "Same novelty representation\n"
        "Separate High-score refit\n"
        "Probabilities unchanged",
        face=COLORS["policy_fill"],
        edge=COLORS["line"],
        fontsize=7.7,
        weight="bold",
        linestyle="dashed",
    )

    add_arrow(ax, (0.22, 0.64), (0.485, 0.67), color=COLORS["context"], connectionstyle="arc3,rad=-0.04")
    add_arrow(ax, (0.22, 0.43), (0.485, 0.42), color=COLORS["context"], connectionstyle="arc3,rad=0.04")
    add_arrow(ax, (0.45, 0.76), (0.485, 0.76), color=COLORS["high"])
    add_arrow(ax, (0.675, 0.76), (0.715, 0.765), color=COLORS["high"])
    add_arrow(ax, (0.84, 0.765), (0.872, 0.61), color=COLORS["high"], connectionstyle="arc3,rad=0.12")
    add_arrow(ax, (0.45, 0.325), (0.485, 0.325), color=COLORS["conditional"])
    add_arrow(ax, (0.675, 0.325), (0.715, 0.325), color=COLORS["conditional"])
    add_arrow(ax, (0.84, 0.325), (0.872, 0.47), color=COLORS["conditional"], connectionstyle="arc3,rad=-0.12")
    ax.text(
        0.5,
        0.035,
        "One curve–recipe record remains one ML row; posterior draws define the soft target and are never feature rows.",
        ha="center",
        va="center",
        fontsize=9.2,
        color=COLORS["muted"],
    )

    fig.savefig(SVG_PATH, format="svg", facecolor=COLORS["white"], bbox_inches="tight")
    fig.savefig(PNG_PATH, format="png", dpi=300, facecolor=COLORS["white"], bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    render()
