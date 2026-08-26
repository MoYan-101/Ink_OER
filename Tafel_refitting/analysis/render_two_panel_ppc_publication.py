#!/usr/bin/env python3
"""Render publication-only two-panel PPC figures from frozen evidence.

This renderer intentionally does not modify ``RESULTS/01_PPC_REVIEW``.  That
directory is hash-bound human-review evidence.  The new figures reuse the
exact audited/raw and binned deterministic inputs that underlie the frozen
Bayesian target, together with its summary, posterior draws, and selected
region points.  No fitting or posterior sampling is performed here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
FROZEN_TARGET = (
    ROOT
    / "Tafel_refitting/outputs/20260723_bayesian_local_line_formal_target_v2"
)
DETERMINISTIC_SOURCE = (
    ROOT
    / "archive/project_cleanup_pre_presto_policy_v2_complete_20260730"
    / "original_tree/Tafel_refitting/outputs/20260721_112453"
)
ACTIVE_REVIEW = ROOT / "RESULTS/01_PPC_REVIEW"
DEFAULT_OUTPUT = ROOT / "RESULTS/07_PPC_DISPLAY_20260825"

EXPECTED_SOURCE_SHA256 = {
    "csv/binned_curve_points.csv": (
        "a33bd30158dbac07957166ed7b55c161fc2b30a06f0221a3b307cfc849990ea4"
    ),
    "csv/curve_points_audited.csv": (
        "acf1ded51642cb302d6369f4d3ac12f324429f99fb09378964a9174c6ee79964"
    ),
    "csv/curve_manifest.csv": (
        "14aa849ce31c66653189b6c37b39dc26f20a610b4d1df1cffd4215e16825f301"
    ),
}

FIGURE_DPI = 300
FIGURE_SIZE_IN = (12.0, 5.0)
BASE_FONT_SIZE = 12  # Matplotlib default 10 pt + requested 2 pt.
ANNOTATION_FONT_SIZE = 11  # Previous 9 pt + requested 2 pt.
LEGEND_FONT_SIZE = 10  # Previous 8 pt + requested 2 pt.
PANEL_LABEL_FONT_SIZE = 14
FIT_COLOR = "#D62728"
DATA_COLOR = "#8A8A8A"
FIT_REGION_COLOR = "#111111"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative_to_root(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def parse_records(value: str | None) -> set[int] | None:
    if value is None:
        return None
    try:
        records = {int(item.strip()) for item in value.split(",") if item.strip()}
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "--records must be a comma-separated list of integers"
        ) from exc
    if not records:
        raise argparse.ArgumentTypeError("--records cannot be empty")
    return records


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="New publication-only output directory (must not already exist).",
    )
    parser.add_argument(
        "--records",
        type=parse_records,
        default=None,
        help="Optional comma-separated record subset for preview rendering.",
    )
    return parser.parse_args(argv)


def verify_required_sources() -> dict[str, str]:
    hashes: dict[str, str] = {}
    source_hashes = json.loads(
        (FROZEN_TARGET / "source_hashes.json").read_text(encoding="utf-8")
    )
    for relative, expected in EXPECTED_SOURCE_SHA256.items():
        path = DETERMINISTIC_SOURCE / relative
        require(path.is_file(), f"Missing deterministic source: {path}")
        actual = sha256_file(path)
        require(actual == expected, f"Source hash mismatch: {relative}")
        hashes[relative_to_root(path)] = actual
    require(
        source_hashes.get("csv/binned_curve_points.csv")
        == EXPECTED_SOURCE_SHA256["csv/binned_curve_points.csv"],
        "Frozen target is not bound to the recovered deterministic binned points",
    )

    target_manifest = json.loads(
        (FROZEN_TARGET / "artifact_manifest.json").read_text(encoding="utf-8")
    )
    manifest_entries = {
        str(item["path"]): str(item["sha256"])
        for item in target_manifest.get("files", [])
    }
    for relative in (
        "target_summary.csv",
        "posterior_target_draws.csv.gz",
        "selected_region_points.csv.gz",
    ):
        path = FROZEN_TARGET / relative
        require(path.is_file(), f"Missing frozen target input: {path}")
        actual = sha256_file(path)
        require(
            manifest_entries.get(relative) == actual,
            f"Frozen target manifest mismatch: {relative}",
        )
        hashes[relative_to_root(path)] = actual

    active_selection = ACTIVE_REVIEW / "PPC_SELECTION.csv"
    require(active_selection.is_file(), f"Missing active selection: {active_selection}")
    hashes[relative_to_root(active_selection)] = sha256_file(active_selection)
    return hashes


def resolve_arial() -> str:
    path = Path(
        font_manager.findfont(
            font_manager.FontProperties(family="Arial"),
            fallback_to_default=False,
        )
    )
    require(path.is_file(), "Arial could not be resolved by Matplotlib")
    require("arial" in path.name.lower(), f"Resolved font is not Arial: {path}")
    return str(path)


def publication_rcparams() -> dict[str, Any]:
    return {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "font.size": BASE_FONT_SIZE,
        "axes.labelsize": BASE_FONT_SIZE,
        "axes.titlesize": PANEL_LABEL_FONT_SIZE,
        "xtick.labelsize": BASE_FONT_SIZE,
        "ytick.labelsize": BASE_FONT_SIZE,
        "legend.fontsize": LEGEND_FONT_SIZE,
        "axes.linewidth": 1.0,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "savefig.dpi": FIGURE_DPI,
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
    }


def current_axis_labels(manifest_row: pd.Series) -> tuple[str, str]:
    header = str(manifest_row["current_header_raw"])
    if header == "Current (A g^-1_Ir)":
        return (
            r"Current (A g$^{-1}_{\mathrm{Ir}}$)",
            r"log$_{10}$(current / A g$^{-1}_{\mathrm{Ir}}$)",
        )
    require(header == "Current density", f"Unexpected current header: {header}")
    # The audited workbook records the current-density unit as unknown.  Do not
    # silently relabel these curves as mA cm^-2.
    return (
        "Current density (source units)",
        r"log$_{10}$(current density; source units)",
    )


def representative_fit_points(
    selected: pd.DataFrame, summary: pd.Series
) -> pd.DataFrame:
    scores: list[tuple[float, int]] = []
    for replicate, group in selected.groupby("selection_replicate", sort=True):
        eta = pd.to_numeric(group["eta_V"], errors="raise")
        score = abs(float(eta.min()) - float(summary["window_start_eta_median_V"]))
        score += abs(float(eta.max()) - float(summary["window_end_eta_median_V"]))
        scores.append((score, int(replicate)))
    require(bool(scores), "Selected-region evidence has no replicate")
    replicate = min(scores)[1]
    return selected.loc[selected["selection_replicate"].eq(replicate)].copy()


def posterior_fit(
    binned: pd.DataFrame,
    draws: pd.DataFrame,
    display_x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    log_current = pd.to_numeric(binned["log10_current"], errors="raise").to_numpy()
    require(len(log_current) >= 2, "Binned curve has too few points")
    require(len(display_x) >= 2, "Displayed fit region has too few points")
    grid = np.linspace(float(np.min(display_x)), float(np.max(display_x)), 200)
    take = np.linspace(0, len(draws) - 1, min(1600, len(draws)), dtype=int)
    sampled = draws.iloc[take]
    prediction_eta = (
        sampled["intercept_eta_V"].to_numpy(dtype=float)[:, None]
        + sampled["slope_mV_dec"].to_numpy(dtype=float)[:, None]
        / 1000.0
        * (
            grid[None, :]
            - sampled["log_current_center_dec"].to_numpy(dtype=float)[:, None]
        )
    )
    # The representative selected-region points define the displayed support.
    # This avoids drawing beyond the evidence while ensuring the fitted line
    # spans every black point, including the quantization-aware fallback cases.
    potential = prediction_eta + 1.23
    return (
        grid,
        np.quantile(potential, 0.025, axis=0),
        np.median(potential, axis=0),
        np.quantile(potential, 0.975, axis=0),
    )


def style_axis(ax: plt.Axes) -> None:
    ax.set_axisbelow(True)
    ax.grid(True, color="#E6E6E6", linewidth=0.6, alpha=0.75)
    for spine in ax.spines.values():
        spine.set_color("#4D4D4D")
        spine.set_linewidth(1.0)
    ax.tick_params(width=1.0, length=4.0, color="#4D4D4D")


def render_figure(
    *,
    raw: pd.DataFrame,
    binned: pd.DataFrame,
    manifest_row: pd.Series,
    summary: pd.Series,
    draws: pd.DataFrame,
    selected: pd.DataFrame,
    output: Path,
) -> None:
    raw = raw.loc[raw["finite_pair"].astype(bool)].copy()
    raw = raw.sort_values("excel_row", kind="stable")
    binned = binned.sort_values("potential_V", kind="stable")
    display_fit = representative_fit_points(selected, summary)
    display_x = pd.to_numeric(
        display_fit.get("observed_log10_current", display_fit["log10_current"]),
        errors="raise",
    ).to_numpy(dtype=float)
    display_potential = pd.to_numeric(
        display_fit.get("observed_potential_V", display_fit["potential_V"]),
        errors="raise",
    ).to_numpy(dtype=float)
    fit_x, fit_low, fit_median, fit_high = posterior_fit(binned, draws, display_x)
    raw_ylabel, fit_xlabel = current_axis_labels(manifest_row)

    with plt.rc_context(publication_rcparams()):
        fig, axes = plt.subplots(1, 2, figsize=FIGURE_SIZE_IN)
        ax_raw, ax_fit = axes
        for ax in axes:
            style_axis(ax)

        ax_raw.scatter(
            raw["potential_raw"],
            raw["current_raw"],
            s=13,
            color="#555555",
            alpha=0.90,
            linewidths=0,
            label="Digitized LSV",
        )
        ax_raw.set_xlabel("Potential vs. RHE (V)")
        ax_raw.set_ylabel(raw_ylabel)
        ax_raw.legend(loc="upper left", frameon=False)
        ax_raw.margins(x=0.05, y=0.07)

        ax_fit.scatter(
            binned["log10_current"],
            binned["potential_V"],
            s=18,
            facecolors="none",
            edgecolors=DATA_COLOR,
            linewidths=0.8,
            alpha=0.75,
            label="Data",
            zorder=2,
        )
        ax_fit.scatter(
            display_x,
            display_potential,
            s=24,
            color=FIT_REGION_COLOR,
            linewidths=0,
            label="Fit region",
            zorder=4,
        )
        ax_fit.fill_between(
            fit_x,
            fit_low,
            fit_high,
            color=FIT_COLOR,
            alpha=0.14,
            linewidth=0,
            zorder=1,
        )
        ax_fit.plot(
            fit_x,
            fit_median,
            color=FIT_COLOR,
            linewidth=2.0,
            label="Fit",
            zorder=3,
        )
        ax_fit.set_xlabel(fit_xlabel)
        ax_fit.set_ylabel("E vs. RHE (V)")
        annotation = (
            f"b = {float(summary['posterior_target_median_mV_dec']):.1f} "
            f"[{float(summary['posterior_target_hdi_low_mV_dec']):.1f}, "
            f"{float(summary['posterior_target_hdi_high_mV_dec']):.1f}] "
            r"mV dec$^{-1}$"
        )
        ax_fit.text(
            0.025,
            0.975,
            annotation,
            transform=ax_fit.transAxes,
            ha="left",
            va="top",
            fontsize=ANNOTATION_FONT_SIZE,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 2.0},
            zorder=6,
        )
        ax_fit.legend(loc="lower right", frameon=False)
        ax_fit.margins(x=0.05, y=0.07)

        ax_raw.text(
            -0.08,
            1.03,
            "(a)",
            transform=ax_raw.transAxes,
            ha="left",
            va="bottom",
            fontsize=PANEL_LABEL_FONT_SIZE,
            fontweight="bold",
        )
        ax_fit.text(
            -0.08,
            1.03,
            "(b)",
            transform=ax_fit.transAxes,
            ha="left",
            va="bottom",
            fontsize=PANEL_LABEL_FONT_SIZE,
            fontweight="bold",
        )

        # No axes titles are used; panel labels carry the subfigure identity.
        fig.subplots_adjust(left=0.075, right=0.985, bottom=0.16, top=0.92, wspace=0.22)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, format="png", dpi=FIGURE_DPI, facecolor="white")
        plt.close(fig)


def load_evidence() -> dict[str, pd.DataFrame]:
    return {
        "raw": pd.read_csv(DETERMINISTIC_SOURCE / "csv/curve_points_audited.csv"),
        "binned": pd.read_csv(DETERMINISTIC_SOURCE / "csv/binned_curve_points.csv"),
        "manifest": pd.read_csv(DETERMINISTIC_SOURCE / "csv/curve_manifest.csv"),
        "summary": pd.read_csv(FROZEN_TARGET / "target_summary.csv"),
        "draws": pd.read_csv(
            FROZEN_TARGET / "posterior_target_draws.csv.gz", low_memory=False
        ),
        "selected": pd.read_csv(
            FROZEN_TARGET / "selected_region_points.csv.gz", low_memory=False
        ),
        "selection": pd.read_csv(ACTIVE_REVIEW / "PPC_SELECTION.csv"),
    }


def validate_evidence(frames: dict[str, pd.DataFrame]) -> None:
    selection = frames["selection"].copy()
    require(len(selection) == 97, "Active PPC selection must contain 97 records")
    require(
        set(selection["sample_record"].astype(int)) == set(range(1, 98)),
        "Active PPC record ids must be 1..97",
    )
    expected_pairs = set(
        map(
            tuple,
            selection[["curve_id", "sample_record"]]
            .assign(sample_record=lambda x: x["sample_record"].astype(int))
            .to_numpy(),
        )
    )
    for key, curve_column, record_column in (
        ("raw", "curve_id", "sample_record"),
        ("binned", "curve_id", "sample_record"),
        ("manifest", "curve_id", "sample_record"),
        ("summary", "curve_id", "sample_record"),
        ("draws", "curve_id", "sample_record"),
        ("selected", "curve_id_canonical", "sample_record_canonical"),
    ):
        frame = frames[key]
        actual = set(
            map(
                tuple,
                frame[[curve_column, record_column]]
                .drop_duplicates()
                .assign(**{record_column: lambda x: x[record_column].astype(int)})
                .to_numpy(),
            )
        )
        require(actual == expected_pairs, f"Curve/record mapping mismatch: {key}")
    require(len(frames["summary"]) == 97, "Target summary must contain 97 rows")
    require(len(frames["draws"]) == 97 * 8000, "Expected 8,000 draws per record")
    require(
        frames["draws"].groupby("sample_record").size().eq(8000).all(),
        "Posterior draw counts differ by record",
    )


def validate_png(path: Path) -> dict[str, Any]:
    with Image.open(path) as image:
        require(image.format == "PNG", f"Not a PNG: {path}")
        width, height = image.size
        dpi = image.info.get("dpi")
    expected_width = round(FIGURE_SIZE_IN[0] * FIGURE_DPI)
    expected_height = round(FIGURE_SIZE_IN[1] * FIGURE_DPI)
    require(
        (width, height) == (expected_width, expected_height),
        f"Unexpected pixel dimensions for {path.name}: {(width, height)}",
    )
    require(dpi is not None and len(dpi) == 2, f"PNG DPI metadata missing: {path}")
    require(
        all(math.isclose(float(value), FIGURE_DPI, abs_tol=0.2) for value in dpi),
        f"PNG is not 300 dpi: {path.name} -> {dpi}",
    )
    return {
        "path": path.name,
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
        "width_px": width,
        "height_px": height,
        "dpi": [round(float(dpi[0]), 3), round(float(dpi[1]), 3)],
    }


def render_all(
    *,
    output: Path,
    requested_records: set[int] | None,
    source_hashes: dict[str, str],
    arial_path: str,
) -> dict[str, Any]:
    output = output.resolve()
    require(not output.exists(), f"Refusing to overwrite existing output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    frames = load_evidence()
    validate_evidence(frames)
    selection = frames["selection"].copy()
    if requested_records is not None:
        unknown = sorted(requested_records.difference(range(1, 98)))
        require(not unknown, f"Unknown requested records: {unknown}")
        selection = selection.loc[
            selection["sample_record"].astype(int).isin(requested_records)
        ].copy()
    selection = selection.sort_values("sample_record")
    require(len(selection) > 0, "No records selected for rendering")

    temporary = Path(tempfile.mkdtemp(prefix=".ppc_two_panel_", dir=output.parent))
    try:
        manifest_rows: list[dict[str, Any]] = []
        for ordinal, row in enumerate(selection.itertuples(index=False), start=1):
            record = int(row.sample_record)
            curve = str(row.curve_id)
            filename = str(row.ppc_image)
            expected_name = (
                f"record_{record:03d}__curve_{curve}__"
                "bayesian_local_line_regional_ppc.png"
            )
            require(filename == expected_name, f"Unexpected PPC filename: {filename}")
            print(f"[{ordinal:02d}/{len(selection):02d}] rendering {filename}", flush=True)

            raw = frames["raw"].loc[frames["raw"]["curve_id"].astype(str).eq(curve)]
            binned = frames["binned"].loc[
                frames["binned"]["curve_id"].astype(str).eq(curve)
            ]
            manifest_row = frames["manifest"].loc[
                frames["manifest"]["curve_id"].astype(str).eq(curve)
            ].iloc[0]
            summary = frames["summary"].loc[
                frames["summary"]["curve_id"].astype(str).eq(curve)
            ].iloc[0]
            draws = frames["draws"].loc[
                frames["draws"]["curve_id"].astype(str).eq(curve)
            ]
            selected = frames["selected"].loc[
                frames["selected"]["curve_id_canonical"].astype(str).eq(curve)
            ]
            require(len(raw) > 0 and len(binned) > 0, f"Missing curve data: {curve}")
            require(len(draws) == 8000, f"Wrong posterior draw count: {curve}")
            render_figure(
                raw=raw,
                binned=binned,
                manifest_row=manifest_row,
                summary=summary,
                draws=draws,
                selected=selected,
                output=temporary / filename,
            )
            manifest_rows.append(validate_png(temporary / filename))

        png_names = {path.name for path in temporary.glob("*.png")}
        require(
            png_names == set(selection["ppc_image"].astype(str)),
            "Rendered PNG inventory differs from the requested PPC selection",
        )
        require(
            not any(
                path.suffix.lower() in {".pdf", ".svg"}
                for path in temporary.rglob("*")
                if path.is_file()
            ),
            "PDF or SVG output was unexpectedly generated",
        )
        manifest = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "role": "publication_only_display_rerender_not_human_ppc_evidence",
            "active_review_preserved": relative_to_root(ACTIVE_REVIEW),
            "frozen_target": relative_to_root(FROZEN_TARGET),
            "deterministic_source": relative_to_root(DETERMINISTIC_SOURCE),
            "source_sha256": source_hashes,
            "record_count": int(len(selection)),
            "records": selection["sample_record"].astype(int).tolist(),
            "rendering": {
                "font_family": "Arial",
                "arial_path": arial_path,
                "base_font_size_pt": BASE_FONT_SIZE,
                "annotation_font_size_pt": ANNOTATION_FONT_SIZE,
                "legend_font_size_pt": LEGEND_FONT_SIZE,
                "panel_label_font_size_pt": PANEL_LABEL_FONT_SIZE,
                "figure_size_in": list(FIGURE_SIZE_IN),
                "dpi": FIGURE_DPI,
                "formats": ["png"],
                "panels": {
                    "a": "audited finite raw digitized LSV points",
                    "b": "frozen Bayesian local-line posterior fit",
                },
                "axes_titles": False,
                "panel_b_annotation": "b = median [95% interval] mV dec^-1",
                "panel_b_legend": ["Data", "Fit region", "Fit"],
            },
            "files": manifest_rows,
        }
        (temporary / "figure_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(temporary, output)
        return manifest
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    source_hashes = verify_required_sources()
    arial_path = resolve_arial()
    manifest = render_all(
        output=args.output_dir,
        requested_records=args.records,
        source_hashes=source_hashes,
        arial_path=arial_path,
    )
    print(
        json.dumps(
            {
                "status": "pass",
                "output": str(args.output_dir.resolve()),
                "record_count": manifest["record_count"],
                "dpi": FIGURE_DPI,
                "format": "png",
                "font": "Arial",
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
