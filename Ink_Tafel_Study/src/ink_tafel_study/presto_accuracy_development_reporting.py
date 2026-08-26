"""Rebuildable reporting for PRESTO accuracy-development v1.

The reporting layer is intentionally downstream-only: every value is rebuilt
from CSV files already written by the development runner plus the two explicit
active parents.  It never participates in model selection and never writes to
either active parent tree.

The public entry point, :func:`build_accuracy_development_reporting`, creates
publication-style PNG/PDF figures, chart-ready audit tables, an executed
companion notebook, and one canonical portable Data Analytics HTML report.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import sqlite3
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping, Sequence

_REPORTING_CACHE = Path(tempfile.gettempdir()) / "ink-tafel-reporting-cache"
(_REPORTING_CACHE / "matplotlib").mkdir(parents=True, exist_ok=True)
(_REPORTING_CACHE / "xdg").mkdir(parents=True, exist_ok=True)
(_REPORTING_CACHE / "ipython").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_REPORTING_CACHE / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_REPORTING_CACHE / "xdg"))
os.environ.setdefault("IPYTHONDIR", str(_REPORTING_CACHE / "ipython"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

from .plot_style import PALETTE, apply_publication_style, save_figure


CLASS_INTERNAL = ("low_60_side", "120_side", "high_off")
CLASS_DISPLAY = ("Low-slope", "Intermediate-slope", "High-slope")
CLASS_DISPLAY_BY_INTERNAL = dict(zip(CLASS_INTERNAL, CLASS_DISPLAY, strict=True))
CLASS_INDEX = {label: index for index, label in enumerate(CLASS_DISPLAY)}

ACTIVE_PROBABILITY_MODEL = "presto_high_gate_direct_gower_conditional"
ACTIVE_POLICY = "presto_policy_only_soft_f05_mean_margin_v2"
NESTED_ARM = "nested_selected"
FIXED_ARMS = ("H0C0", "H0C1", "H0C2", "H1C0", "H1C1", "H1C2")

ACTIVE_SOFT_LOG_LOSS = 0.819451
ACTIVE_BRIER = 0.272466
ACTIVE_ACCURACY_COUNT = 72
ACTIVE_BALANCED_ACCURACY = 0.577708
ACTIVE_MACRO_F1 = 0.602513

PLUGIN_ROOT = Path(
    "/Users/yan/.codex/plugins/cache/openai-curated-remote/"
    "data-analytics/0.2.8-13ceeea1f599"
)
PORTABLE_BUILDER = (
    PLUGIN_ROOT / "skills" / "build-report" / "scripts" / "deliver_portable_artifact.mjs"
)


class ReportingInputError(RuntimeError):
    """Raised when the saved development outputs cannot support the report."""


@dataclass(frozen=True)
class SourceFile:
    role: str
    path: Path
    logical_path: str


@dataclass(frozen=True)
class ReportingInputs:
    development_probabilities: SourceFile
    outer_selections: SourceFile
    active_probabilities: SourceFile
    active_policy_decisions: SourceFile
    probability_bootstrap_summary: SourceFile | None = None
    policy_bootstrap_summary: SourceFile | None = None
    policy_aggregate_metrics: SourceFile | None = None
    acceptance_criteria: SourceFile | None = None
    conditional_control: SourceFile | None = None


@dataclass(frozen=True)
class PreparedReportingData:
    candidate_metrics: pd.DataFrame
    calibration: pd.DataFrame
    confusion: pd.DataFrame
    class_recall: pd.DataFrame
    selection_stability: pd.DataFrame
    conditional_branch_comparison: pd.DataFrame
    decision_layer_summary: pd.DataFrame
    headline_metrics: pd.DataFrame
    bootstrap_support_summary: pd.DataFrame
    active_probabilities: pd.DataFrame
    nested_probabilities: pd.DataFrame


_PROBABILITY_ALIASES: Mapping[str, tuple[str, ...]] = {
    "q_low_60_side": (
        "q_low_60_side",
        "q_low",
        "target_low",
        "soft_target_low",
        "q_low_slope",
    ),
    "q_120_side": (
        "q_120_side",
        "q_intermediate",
        "target_intermediate",
        "soft_target_intermediate",
        "q_intermediate_slope",
    ),
    "q_high_off": (
        "q_high_off",
        "q_high",
        "target_high",
        "soft_target_high",
        "q_high_slope",
    ),
    "p_low_60_side": (
        "p_low_60_side",
        "p_low",
        "predicted_low",
        "prob_low",
        "p_low_slope",
    ),
    "p_120_side": (
        "p_120_side",
        "p_intermediate",
        "predicted_intermediate",
        "prob_intermediate",
        "p_intermediate_slope",
    ),
    "p_high_off": (
        "p_high_off",
        "p_high",
        "predicted_high_probability",
        "prob_high",
        "p_high_slope",
    ),
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _logical_path(path: Path, root: Path, role: str) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return f"{role}/{path.name}"


def _read_header(path: Path) -> tuple[str, ...]:
    try:
        return tuple(pd.read_csv(path, nrows=0).columns.astype(str))
    except Exception:
        return ()


def _candidate_csvs(root: Path) -> list[Path]:
    paths: list[Path] = []
    analyses = root / "analyses"
    if analyses.is_dir():
        paths.extend(sorted(analyses.glob("*.csv")))
    for path in sorted(root.rglob("*.csv")):
        if path in paths:
            continue
        relative = path.relative_to(root)
        if relative.parts and relative.parts[0] in {"figures", "report", "notebooks"}:
            continue
        paths.append(path)
    return paths


def _has_probability_columns(columns: Sequence[str]) -> bool:
    available = set(columns)
    return all(any(alias in available for alias in aliases) for aliases in _PROBABILITY_ALIASES.values()) and any(
        alias in available for alias in ("record_id", "Record", "record", "sample_id")
    )


def _find_development_probability_file(root: Path) -> Path:
    preferred = (
        "analyses/oof_aggregated.csv",
        "analyses/probability_record_aggregated.csv",
        "analyses/record_aggregated_probabilities.csv",
        "analyses/record_aggregates.csv",
        "analyses/oof_probabilities.csv",
        "outer_predictions/oof_aggregated.csv",
    )
    for relative in preferred:
        path = root / relative
        if path.is_file() and _has_probability_columns(_read_header(path)):
            return path
    ranked: list[tuple[int, Path]] = []
    for path in _candidate_csvs(root):
        columns = _read_header(path)
        if not _has_probability_columns(columns):
            continue
        name = path.name.lower()
        score = 0
        score += 8 if "aggregat" in name else 0
        score += 5 if "oof" in name else 0
        score += 4 if "probab" in name else 0
        score -= 5 if "inner" in name else 0
        score -= 5 if "policy" in name else 0
        ranked.append((score, path))
    if not ranked:
        raise ReportingInputError("No development OOF probability CSV with q/p three-class columns was found")
    return sorted(ranked, key=lambda item: (-item[0], item[1].as_posix()))[0][1]


def _find_outer_selection_file(root: Path) -> Path:
    preferred = (
        "analyses/outer_selections.csv",
        "analyses/outer_probability_selections.csv",
        "analyses/nested_outer_selections.csv",
        "selections/outer_selections.csv",
    )
    for relative in preferred:
        path = root / relative
        if path.is_file():
            return path
    for path in _candidate_csvs(root):
        columns = {column.lower() for column in _read_header(path)}
        if {"repeat", "fold"}.issubset(columns) and any(
            "candidate" in column and ("select" in column or column == "candidate_id")
            for column in columns
        ):
            return path
    raise ReportingInputError("No outer-selection CSV was found for selection-stability reporting")


def _find_probability_bootstrap_summary_file(root: Path) -> Path | None:
    preferred = (
        "analyses/connected_group_bootstrap_summary.csv",
        "analyses/probability_connected_group_bootstrap_summary.csv",
        "analyses/paired_connected_group_bootstrap_summary.csv",
        "analyses/bootstrap_summary.csv",
    )
    for relative in preferred:
        path = root / relative
        if path.is_file():
            return path
    for path in _candidate_csvs(root):
        lowered = path.name.lower()
        if "bootstrap" in lowered and "summary" in lowered and "policy" not in lowered:
            return path
    return None


def _find_policy_bootstrap_summary_file(root: Path) -> Path | None:
    preferred = (
        "analyses/policy_connected_group_bootstrap_summary.csv",
        "analyses/frozen_policy_connected_group_bootstrap_summary.csv",
        "analyses/policy_bootstrap_summary.csv",
    )
    for relative in preferred:
        path = root / relative
        if path.is_file():
            return path
    for path in _candidate_csvs(root):
        lowered = path.name.lower()
        if "policy" in lowered and "bootstrap" in lowered and "summary" in lowered:
            return path
    return None


def _find_policy_aggregate_metrics_file(root: Path) -> Path | None:
    preferred = (
        "analyses/policy_aggregate_metrics.csv",
        "analyses/policy_metrics.csv",
        "analyses/decision_policy_metrics.csv",
    )
    for relative in preferred:
        path = root / relative
        if path.is_file():
            return path
    for path in _candidate_csvs(root):
        lowered = path.name.lower()
        if "policy" in lowered and "metric" in lowered and "bootstrap" not in lowered:
            return path
    return None


def _find_acceptance_criteria_file(root: Path) -> Path | None:
    path = root / "analyses" / "acceptance_criteria.csv"
    return path if path.is_file() else None


def _find_conditional_control_file(root: Path) -> Path | None:
    preferred = (
        "analyses/conditional_branch_metrics.csv",
        "analyses/conditional_control_metrics.csv",
        "analyses/conditional_control_oof.csv",
        "analyses/binary_gower_ionomer_only_control.csv",
    )
    for relative in preferred:
        path = root / relative
        if path.is_file():
            return path
    for path in _candidate_csvs(root):
        lowered = path.name.lower()
        if "conditional" in lowered and "control" in lowered:
            return path
    return None


def discover_reporting_inputs(
    run_dir: str | Path,
    *,
    active_probability_parent: str | Path,
    active_policy_parent: str | Path,
) -> ReportingInputs:
    """Resolve saved CSV inputs without consulting historical default parents."""

    root = Path(run_dir).resolve()
    probability_parent = Path(active_probability_parent).resolve()
    policy_parent = Path(active_policy_parent).resolve()
    active_probability_path = probability_parent / "analyses" / "oof_aggregated.csv"
    active_policy_path = policy_parent / "analyses" / "policy_record_aggregated.csv"
    for role, path in (
        ("active_probability_parent", active_probability_path),
        ("active_policy_parent", active_policy_path),
    ):
        if not path.is_file():
            raise ReportingInputError(f"Required {role} CSV is missing: {path}")

    development_path = _find_development_probability_file(root)
    selection_path = _find_outer_selection_file(root)
    probability_bootstrap_path = _find_probability_bootstrap_summary_file(root)
    policy_bootstrap_path = _find_policy_bootstrap_summary_file(root)
    policy_aggregate_path = _find_policy_aggregate_metrics_file(root)
    acceptance_criteria_path = _find_acceptance_criteria_file(root)
    conditional_control_path = _find_conditional_control_file(root)
    return ReportingInputs(
        development_probabilities=SourceFile(
            "development_run",
            development_path,
            _logical_path(development_path, root, "development_run"),
        ),
        outer_selections=SourceFile(
            "development_run",
            selection_path,
            _logical_path(selection_path, root, "development_run"),
        ),
        active_probabilities=SourceFile(
            "active_probability_parent",
            active_probability_path,
            "active_probability_parent/analyses/oof_aggregated.csv",
        ),
        active_policy_decisions=SourceFile(
            "active_policy_parent",
            active_policy_path,
            "active_policy_parent/analyses/policy_record_aggregated.csv",
        ),
        probability_bootstrap_summary=(
            SourceFile(
                "development_run",
                probability_bootstrap_path,
                _logical_path(probability_bootstrap_path, root, "development_run"),
            )
            if probability_bootstrap_path is not None
            else None
        ),
        policy_bootstrap_summary=(
            SourceFile(
                "development_run",
                policy_bootstrap_path,
                _logical_path(policy_bootstrap_path, root, "development_run"),
            )
            if policy_bootstrap_path is not None
            else None
        ),
        policy_aggregate_metrics=(
            SourceFile(
                "development_run",
                policy_aggregate_path,
                _logical_path(policy_aggregate_path, root, "development_run"),
            )
            if policy_aggregate_path is not None
            else None
        ),
        acceptance_criteria=(
            SourceFile(
                "development_run",
                acceptance_criteria_path,
                _logical_path(acceptance_criteria_path, root, "development_run"),
            )
            if acceptance_criteria_path is not None
            else None
        ),
        conditional_control=(
            SourceFile(
                "development_run",
                conditional_control_path,
                _logical_path(conditional_control_path, root, "development_run"),
            )
            if conditional_control_path is not None
            else None
        ),
    )


def _first_column(frame: pd.DataFrame, aliases: Sequence[str], label: str, *, required: bool = True) -> str | None:
    for column in aliases:
        if column in frame.columns:
            return column
    if required:
        raise ReportingInputError(f"Missing {label}; expected one of {list(aliases)}")
    return None


def _canonical_candidate_id(value: object) -> str:
    text = str(value).strip()
    upper = text.upper()
    match = re.search(r"H[01]C[012]", upper)
    if match:
        return match.group(0)
    lowered = text.lower()
    if "nested" in lowered and "select" in lowered:
        return NESTED_ARM
    if "ionomer" in lowered and "control" in lowered:
        return "ionomer_only_control"
    if lowered == ACTIVE_PROBABILITY_MODEL.lower():
        return "active_probability"
    return text


def _display_candidate(candidate_id: str) -> str:
    if candidate_id == NESTED_ARM:
        return "Nested-selected"
    if candidate_id == "ionomer_only_control":
        return "Ionomer-only control"
    if candidate_id == "active_probability":
        return "Active probability"
    return candidate_id


def _normalize_probability_frame(frame: pd.DataFrame, *, model_hint: str | None = None) -> pd.DataFrame:
    record_column = _first_column(frame, ("record_id", "Record", "record", "sample_id"), "record id")
    group_column = _first_column(
        frame,
        ("cv_group_id", "connected_group", "group_id", "connected_group_id"),
        "connected-group id",
        required=False,
    )
    model_column = _first_column(
        frame,
        ("candidate_id", "evaluation_model", "model", "arm", "probability_model"),
        "candidate/model id",
        required=False,
    )
    normalized = pd.DataFrame()
    normalized["record_id"] = frame[record_column].astype(str)
    normalized["cv_group_id"] = (
        frame[group_column].astype(str) if group_column is not None else normalized["record_id"]
    )
    if model_column is None:
        if model_hint is None:
            raise ReportingInputError("Probability CSV has no candidate/model column and no model hint")
        normalized["candidate_id"] = model_hint
    else:
        normalized["candidate_id"] = frame[model_column].map(_canonical_candidate_id)

    reported_repeat_column = _first_column(
        frame,
        ("n_repeated_oof", "n_outer_test_predictions", "outer_test_prediction_count"),
        "reported repeated-OOF count",
        required=False,
    )
    normalized["reported_n_repeated_oof"] = (
        pd.to_numeric(frame[reported_repeat_column], errors="coerce")
        if reported_repeat_column is not None
        else np.nan
    )

    for canonical, aliases in _PROBABILITY_ALIASES.items():
        column = _first_column(frame, aliases, canonical)
        normalized[canonical] = pd.to_numeric(frame[column], errors="coerce")
    if normalized.loc[:, list(_PROBABILITY_ALIASES)].isna().any().any():
        raise ReportingInputError("Probability CSV contains non-numeric or missing q/p values")
    probabilities = normalized.loc[:, [f"p_{name}" for name in CLASS_INTERNAL]].to_numpy(float)
    targets = normalized.loc[:, [f"q_{name}" for name in CLASS_INTERNAL]].to_numpy(float)
    for name, matrix in (("probability", probabilities), ("target", targets)):
        if not np.isfinite(matrix).all() or np.any(matrix < -1e-12) or np.any(matrix > 1 + 1e-12):
            raise ReportingInputError(f"{name.title()} matrix is non-finite or outside [0, 1]")
        if not np.allclose(matrix.sum(axis=1), 1.0, atol=1e-7, rtol=0.0):
            raise ReportingInputError(f"{name.title()} rows do not sum to one")

    value_columns = [f"q_{name}" for name in CLASS_INTERNAL] + [f"p_{name}" for name in CLASS_INTERNAL]
    aggregate = (
        normalized.groupby(["candidate_id", "record_id"], as_index=False, sort=False)
        .agg(
            cv_group_id=("cv_group_id", "first"),
            **{column: (column, "mean") for column in value_columns},
            observed_oof_rows=("record_id", "size"),
            reported_n_repeated_oof=("reported_n_repeated_oof", "max"),
        )
    )
    # The runner may save either raw split-level rows or one already-aggregated
    # record row carrying ``n_repeated_oof``.  Preserve the stronger count in
    # both representations so smoke (1 repeat) cannot masquerade as the full
    # 10-repeat evaluation and full aggregates do not collapse back to one.
    reported = pd.to_numeric(aggregate.pop("reported_n_repeated_oof"), errors="coerce").fillna(0)
    observed = pd.to_numeric(aggregate.pop("observed_oof_rows"), errors="coerce").fillna(0)
    aggregate["n_repeated_oof"] = np.maximum(reported, observed).astype(int)
    return aggregate


def _filter_active_probabilities(frame: pd.DataFrame) -> pd.DataFrame:
    model_column = _first_column(
        frame,
        ("evaluation_model", "candidate_id", "model", "probability_model"),
        "active probability model",
        required=False,
    )
    if model_column is not None:
        exact = frame[model_column].astype(str).eq(ACTIVE_PROBABILITY_MODEL)
        if exact.any():
            frame = frame.loc[exact].copy()
    normalized = _normalize_probability_frame(frame, model_hint="active_probability")
    if "active_probability" not in set(normalized["candidate_id"]):
        normalized["candidate_id"] = "active_probability"
    if normalized["record_id"].duplicated().any():
        raise ReportingInputError("Active probability rows are not unique after record aggregation")
    return normalized


def _select_nested_probabilities(frame: pd.DataFrame) -> pd.DataFrame:
    exact = frame["candidate_id"].astype(str).eq(NESTED_ARM)
    if not exact.any():
        choices = sorted(set(frame["candidate_id"].astype(str)))
        raise ReportingInputError(f"Development probabilities have no {NESTED_ARM!r} arm; found {choices}")
    selected = frame.loc[exact].copy()
    if selected["record_id"].duplicated().any():
        raise ReportingInputError("Nested-selected probabilities are not unique by record")
    return selected


def _soft_probability_metrics(frame: pd.DataFrame) -> dict[str, float | int]:
    q = frame.loc[:, [f"q_{name}" for name in CLASS_INTERNAL]].to_numpy(float)
    p = frame.loc[:, [f"p_{name}" for name in CLASS_INTERNAL]].to_numpy(float)
    clipped = np.clip(p, 1e-15, 1.0)
    true_modal = np.argmax(q, axis=1)
    predicted_modal = np.argmax(p, axis=1)
    return {
        "n_records": int(len(frame)),
        "soft_log_loss": float(-np.mean(np.sum(q * np.log(clipped), axis=1))),
        "multiclass_brier": float(np.mean(np.sum((p - q) ** 2, axis=1))),
        "probability_argmax_accuracy": float(np.mean(true_modal == predicted_modal)),
        "posterior_expected_argmax_accuracy": float(np.mean(q[np.arange(len(q)), predicted_modal])),
    }


def _candidate_metric_table(development: pd.DataFrame, active: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    permitted = set(FIXED_ARMS) | {NESTED_ARM, "ionomer_only_control"}
    for candidate_id, candidate in development.groupby("candidate_id", sort=False):
        canonical = _canonical_candidate_id(candidate_id)
        if canonical not in permitted:
            continue
        rows.append({"candidate_id": canonical, **_soft_probability_metrics(candidate)})
    active_metrics = _soft_probability_metrics(active)
    if not any(row["candidate_id"] == "H0C0" for row in rows):
        rows.append({"candidate_id": "H0C0", **active_metrics})
    rows.append({"candidate_id": "active_probability", **active_metrics})
    if not any(row["candidate_id"] == NESTED_ARM for row in rows):
        raise ReportingInputError("Nested-selected candidate metrics could not be computed")

    metrics = pd.DataFrame(rows).drop_duplicates("candidate_id", keep="first")
    metrics["display_candidate"] = metrics["candidate_id"].map(_display_candidate)
    metrics["role"] = np.select(
        [
            metrics["candidate_id"].eq("active_probability"),
            metrics["candidate_id"].eq(NESTED_ARM),
            metrics["candidate_id"].eq("ionomer_only_control"),
        ],
        ["Immutable active reference", "Nested-selected", "Non-selectable control"],
        default="Fixed candidate",
    )
    metrics["selection_eligible"] = metrics["candidate_id"].isin(set(FIXED_ARMS) | {NESTED_ARM})
    metrics["active_soft_log_loss"] = float(active_metrics["soft_log_loss"])
    metrics["active_multiclass_brier"] = float(active_metrics["multiclass_brier"])
    metrics["delta_soft_log_loss_vs_active"] = (
        metrics["soft_log_loss"] - metrics["active_soft_log_loss"]
    )
    metrics["delta_brier_vs_active"] = (
        metrics["multiclass_brier"] - metrics["active_multiclass_brier"]
    )
    metrics["rank_soft_log_loss"] = metrics["soft_log_loss"].rank(method="min").astype(int)
    order = {
        candidate: index
        for index, candidate in enumerate(("active_probability", *FIXED_ARMS, NESTED_ARM, "ionomer_only_control"))
    }
    metrics["display_order"] = metrics["candidate_id"].map(order).fillna(999).astype(int)
    return metrics.sort_values(["display_order", "candidate_id"]).reset_index(drop=True)


def _normalize_label(value: object) -> str:
    text = str(value).strip()
    lowered = text.lower().replace("_", "-")
    if lowered in {"0", "low", "low-slope", "low-60-side", "low slope"}:
        return "Low-slope"
    if lowered in {
        "1",
        "intermediate",
        "intermediate-slope",
        "120-side",
        "middle",
        "intermediate slope",
    }:
        return "Intermediate-slope"
    if lowered in {"2", "high", "high-slope", "high-off", "high slope"}:
        return "High-slope"
    if text in CLASS_DISPLAY:
        return text
    raise ReportingInputError(f"Unrecognized class label: {value!r}")


def _modal_target(frame: pd.DataFrame) -> np.ndarray:
    matrix = frame.loc[:, [f"q_{name}" for name in CLASS_INTERNAL]].to_numpy(float)
    return np.asarray(CLASS_DISPLAY, dtype=object)[np.argmax(matrix, axis=1)]


def _calibration_table(active: pd.DataFrame, nested: pd.DataFrame) -> pd.DataFrame:
    aligned = active.merge(
        nested,
        on="record_id",
        how="inner",
        validate="one_to_one",
        suffixes=("_active", "_nested"),
    )
    if len(aligned) != len(nested):
        raise ReportingInputError("Active and nested record sets do not align for calibration")
    rows: list[dict[str, object]] = []
    for _, record in aligned.iterrows():
        for internal, display in zip(CLASS_INTERNAL, CLASS_DISPLAY, strict=True):
            target = float(record[f"q_{internal}_nested"])
            for model, suffix in (("Active", "active"), ("Nested-selected", "nested")):
                predicted = float(record[f"p_{internal}_{suffix}"])
                rows.append(
                    {
                        "record_id": str(record["record_id"]),
                        "cv_group_id": str(record["cv_group_id_nested"]),
                        "class": display,
                        "model": model,
                        "target_probability": target,
                        "predicted_probability": predicted,
                        "absolute_error": abs(predicted - target),
                    }
                )
    return pd.DataFrame(rows)


def _active_policy_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    if "decision_policy" in frame:
        exact = frame["decision_policy"].astype(str).eq(ACTIVE_POLICY)
        if exact.any():
            frame = frame.loc[exact].copy()
    record_column = _first_column(frame, ("record_id", "Record", "record"), "policy record id")
    predicted_column = _first_column(
        frame,
        ("predicted_class", "operational_decision", "decision", "predicted_label"),
        "active policy predicted class",
        required=False,
    )
    if predicted_column is None and "predicted_class_index" not in frame:
        raise ReportingInputError("Active policy CSV has neither predicted_class nor predicted_class_index")
    predicted = (
        frame[predicted_column].map(_normalize_label)
        if predicted_column is not None
        else frame["predicted_class_index"].map({0: "Low-slope", 1: "Intermediate-slope", 2: "High-slope"})
    )
    high_column = _first_column(
        frame,
        ("predicted_high", "high_alert", "alert_high"),
        "active High alert",
        required=False,
    )
    if high_column is None:
        high = predicted.eq("High-slope")
    else:
        raw = frame[high_column]
        high = raw.astype(str).str.lower().isin({"1", "true", "yes"}) if raw.dtype != bool else raw
    result = pd.DataFrame(
        {
            "record_id": frame[record_column].astype(str),
            "active_predicted_class": predicted,
            "predicted_high": np.asarray(high, dtype=bool),
        }
    )
    result = result.drop_duplicates("record_id", keep="first")
    if result["active_predicted_class"].isna().any():
        raise ReportingInputError("Active policy contains unmapped class indices")
    return result


def _decision_tables(
    active_probabilities: pd.DataFrame,
    nested_probabilities: pd.DataFrame,
    active_policy: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    alerts = _active_policy_predictions(active_policy)
    joined = nested_probabilities.merge(alerts, on="record_id", how="inner", validate="one_to_one")
    if len(joined) != len(nested_probabilities):
        raise ReportingInputError("The frozen active High policy does not cover every nested OOF record")
    joined["actual_class"] = _modal_target(joined)
    joined["nested_predicted_class"] = np.where(
        joined["predicted_high"],
        "High-slope",
        np.where(
            joined["p_low_60_side"].to_numpy(float) >= joined["p_120_side"].to_numpy(float),
            "Low-slope",
            "Intermediate-slope",
        ),
    )
    active_targets = active_probabilities.loc[
        active_probabilities["record_id"].isin(set(nested_probabilities["record_id"])),
        ["record_id", *[f"q_{name}" for name in CLASS_INTERNAL]],
    ].copy()
    active_decisions = active_targets.merge(alerts, on="record_id", how="inner", validate="one_to_one")
    active_decisions["actual_class"] = _modal_target(active_decisions)

    records = pd.concat(
        [
            active_decisions.loc[:, ["record_id", "actual_class", "active_predicted_class"]]
            .rename(columns={"active_predicted_class": "predicted_class"})
            .assign(model="Active policy-v2"),
            joined.loc[:, ["record_id", "actual_class", "nested_predicted_class"]]
            .rename(columns={"nested_predicted_class": "predicted_class"})
            .assign(model="Nested-selected + frozen High policy"),
        ],
        ignore_index=True,
    )
    confusion_rows: list[dict[str, object]] = []
    recall_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    for model, model_records in records.groupby("model", sort=False):
        matrix = pd.crosstab(
            pd.Categorical(model_records["actual_class"], categories=CLASS_DISPLAY, ordered=True),
            pd.Categorical(model_records["predicted_class"], categories=CLASS_DISPLAY, ordered=True),
            dropna=False,
        ).reindex(index=CLASS_DISPLAY, columns=CLASS_DISPLAY, fill_value=0)
        counts = matrix.to_numpy(int)
        recalls = np.divide(
            np.diag(counts),
            counts.sum(axis=1),
            out=np.zeros(len(CLASS_DISPLAY), dtype=float),
            where=counts.sum(axis=1) > 0,
        )
        precisions = np.divide(
            np.diag(counts),
            counts.sum(axis=0),
            out=np.zeros(len(CLASS_DISPLAY), dtype=float),
            where=counts.sum(axis=0) > 0,
        )
        f1 = np.divide(
            2 * precisions * recalls,
            precisions + recalls,
            out=np.zeros(len(CLASS_DISPLAY), dtype=float),
            where=(precisions + recalls) > 0,
        )
        for actual_index, actual in enumerate(CLASS_DISPLAY):
            row_total = int(counts[actual_index].sum())
            recall_rows.append(
                {
                    "model": model,
                    "class": actual,
                    "recall": float(recalls[actual_index]),
                    "true_positive_count": int(counts[actual_index, actual_index]),
                    "actual_count": row_total,
                }
            )
            for predicted_index, predicted in enumerate(CLASS_DISPLAY):
                confusion_rows.append(
                    {
                        "model": model,
                        "actual_class": actual,
                        "predicted_class": predicted,
                        "actual_class_index": actual_index,
                        "predicted_class_index": predicted_index,
                        "count": int(counts[actual_index, predicted_index]),
                        "row_fraction": (
                            float(counts[actual_index, predicted_index] / row_total)
                            if row_total
                            else float("nan")
                        ),
                    }
                )
        summary_rows.append(
            {
                "model": model,
                "n_records": int(len(model_records)),
                "correct_count": int(np.trace(counts)),
                "accuracy": float(np.trace(counts) / counts.sum()),
                "balanced_accuracy": float(np.mean(recalls)),
                "macro_f1": float(np.mean(f1)),
            }
        )
    return pd.DataFrame(confusion_rows), pd.DataFrame(recall_rows), pd.DataFrame(summary_rows)


def _selection_stability(frame: pd.DataFrame) -> pd.DataFrame:
    candidate_column = _first_column(
        frame,
        (
            "selected_candidate_id",
            "selected_probability_candidate",
            "selected_architecture",
            "selected_candidate",
            "selected_arm",
            "candidate_id",
        ),
        "selected outer candidate",
        required=False,
    )
    if candidate_column is None:
        possible = [column for column in frame if "select" in column.lower() and "candidate" in column.lower()]
        candidate_column = possible[0] if possible else None
    if candidate_column is None:
        raise ReportingInputError("Outer-selection CSV has no selected-candidate column")
    selected = frame.copy()
    selected_flag = _first_column(
        selected,
        ("selected", "is_selected", "candidate_selected"),
        "selected flag",
        required=False,
    )
    if selected_flag is not None and candidate_column == "candidate_id":
        flags = selected[selected_flag]
        mask = flags.astype(str).str.lower().isin({"1", "true", "yes"}) if flags.dtype != bool else flags
        selected = selected.loc[mask].copy()
    selected["candidate_id"] = selected[candidate_column].map(_canonical_candidate_id)
    counts = selected["candidate_id"].value_counts().reindex(FIXED_ARMS, fill_value=0)
    total = int(counts.sum())
    if total <= 0:
        raise ReportingInputError("Outer-selection CSV contains no eligible candidate selections")
    result = counts.rename("selection_count").reset_index().rename(columns={"index": "candidate_id"})
    result["display_candidate"] = result["candidate_id"].map(_display_candidate)
    result["selection_fraction"] = result["selection_count"] / total
    result["n_outer_splits"] = total
    result["display_order"] = result["candidate_id"].map(
        {candidate: index for index, candidate in enumerate(FIXED_ARMS)}
    )
    return result.sort_values("display_order").reset_index(drop=True)


def _decision_layer_summary(
    policy_metrics: pd.DataFrame,
    outer_selections: pd.DataFrame,
    *,
    primary_rebuilt_metrics: Mapping[str, object] | None = None,
) -> pd.DataFrame:
    """Keep the primary frozen-High comparator separate from sensitivity.

    The sensitivity thresholds are selected inside each outer-training split,
    so the summary reports their distribution instead of pretending there is
    one global operating threshold.
    """

    columns = (
        "decision_layer",
        "evidence_role",
        "candidate_id",
        "decision_policy",
        "n_records",
        "modal_accuracy",
        "balanced_accuracy",
        "macro_f1",
        "posterior_expected_hard_accuracy",
        "predicted_high_count",
        "predicted_high_fraction",
        "modal_high_recall",
        "modal_high_precision",
        "modal_high_false_positive_rate",
        "n_outer_splits",
        "high_threshold_median",
        "high_threshold_min",
        "high_threshold_max",
        "high_threshold_unique_values",
        "intermediate_threshold_median",
        "intermediate_threshold_min",
        "intermediate_threshold_max",
        "intermediate_threshold_unique_values",
        "threshold_interpretation",
    )
    if policy_metrics.empty:
        return pd.DataFrame(columns=columns)
    candidate_column = _first_column(
        policy_metrics,
        ("candidate_id", "evaluation_model", "model"),
        "policy aggregate candidate",
        required=False,
    )
    policy_column = _first_column(
        policy_metrics,
        ("decision_policy", "policy_id", "policy"),
        "policy aggregate decision policy",
        required=False,
    )
    if candidate_column is None or policy_column is None:
        return pd.DataFrame(columns=columns)

    nested = policy_metrics.loc[
        policy_metrics[candidate_column].map(_canonical_candidate_id).eq(NESTED_ARM)
    ].copy()
    policy_tokens = nested[policy_column].map(_comparison_token)
    layer_specs = (
        (
            "primary_frozen_high",
            "primary comparator; frozen policy-v2 High alert",
            "inherited_policy_v2_high_alert",
        ),
        (
            "dual_threshold_sensitivity",
            "strictly nested sensitivity only; excluded from the primary comparator",
            "dual_threshold_nested_sensitivity",
        ),
    )

    high_threshold_column = _first_column(
        outer_selections,
        ("selected_dual_high_threshold", "selected_high_threshold"),
        "selected dual High threshold",
        required=False,
    )
    intermediate_threshold_column = _first_column(
        outer_selections,
        ("selected_dual_intermediate_threshold", "selected_intermediate_threshold"),
        "selected dual Intermediate threshold",
        required=False,
    )

    def threshold_stats(column: str | None) -> dict[str, object]:
        values = (
            pd.to_numeric(outer_selections[column], errors="coerce").dropna().to_numpy(float)
            if column is not None
            else np.asarray([], dtype=float)
        )
        unique = np.unique(values)
        return {
            "median": float(np.median(values)) if len(values) else float("nan"),
            "min": float(np.min(values)) if len(values) else float("nan"),
            "max": float(np.max(values)) if len(values) else float("nan"),
            "unique": ", ".join(f"{value:g}" for value in unique),
        }

    high_stats = threshold_stats(high_threshold_column)
    intermediate_stats = threshold_stats(intermediate_threshold_column)
    rows: list[dict[str, object]] = []
    metric_fields = (
        "n_records",
        "modal_accuracy",
        "balanced_accuracy",
        "macro_f1",
        "posterior_expected_hard_accuracy",
        "predicted_high_count",
        "predicted_high_fraction",
        "modal_high_recall",
        "modal_high_precision",
        "modal_high_false_positive_rate",
    )
    for layer, evidence_role, policy_token in layer_specs:
        matches = nested.loc[policy_tokens.eq(policy_token)]
        if len(matches) > 1:
            raise ReportingInputError(
                f"Ambiguous policy aggregate row for {policy_token!r}: found {len(matches)}"
            )
        if matches.empty:
            continue
        row = matches.iloc[0]
        sensitivity = layer == "dual_threshold_sensitivity"
        metric_values = {
            field: pd.to_numeric(pd.Series([row.get(field, np.nan)]), errors="coerce").iloc[0]
            for field in metric_fields
        }
        if not sensitivity and primary_rebuilt_metrics is not None:
            metric_values.update(
                {
                    field: primary_rebuilt_metrics.get(field, metric_values[field])
                    for field in metric_fields
                }
            )
        record: dict[str, object] = {
            "decision_layer": layer,
            "evidence_role": evidence_role,
            "candidate_id": NESTED_ARM,
            "decision_policy": str(row[policy_column]),
            **metric_values,
            "n_outer_splits": int(len(outer_selections)) if sensitivity else 0,
            "high_threshold_median": high_stats["median"] if sensitivity else float("nan"),
            "high_threshold_min": high_stats["min"] if sensitivity else float("nan"),
            "high_threshold_max": high_stats["max"] if sensitivity else float("nan"),
            "high_threshold_unique_values": high_stats["unique"] if sensitivity else "inherited",
            "intermediate_threshold_median": (
                intermediate_stats["median"] if sensitivity else float("nan")
            ),
            "intermediate_threshold_min": intermediate_stats["min"] if sensitivity else float("nan"),
            "intermediate_threshold_max": intermediate_stats["max"] if sensitivity else float("nan"),
            "intermediate_threshold_unique_values": (
                intermediate_stats["unique"] if sensitivity else "0.5 conditional argmax"
            ),
            "threshold_interpretation": (
                "Fold-specific nested thresholds; medians/ranges summarize outer-training selections"
                if sensitivity
                else "Inherited policy-v2 High score/threshold and mean-margin alert; conditional argmax only"
            ),
        }
        rows.append(record)
    return pd.DataFrame(rows, columns=columns)


def _conditional_metrics_from_probability_rows(frame: pd.DataFrame) -> dict[str, float | int]:
    q_non_high = (
        frame["q_low_60_side"].to_numpy(float)
        + frame["q_120_side"].to_numpy(float)
    )
    p_non_high = (
        frame["p_low_60_side"].to_numpy(float)
        + frame["p_120_side"].to_numpy(float)
    )
    valid = (q_non_high > 0) & (p_non_high > 0)
    if not valid.any() or float(q_non_high[valid].sum()) <= 0:
        raise ReportingInputError("Conditional branch has no positive non-High target mass")
    target_low = frame["q_low_60_side"].to_numpy(float)[valid] / q_non_high[valid]
    predicted_low = frame["p_low_60_side"].to_numpy(float)[valid] / p_non_high[valid]
    predicted_low = np.clip(predicted_low, 1e-15, 1 - 1e-15)
    weights = q_non_high[valid]
    conditional_log_loss = -float(
        np.sum(
            weights
            * (
                target_low * np.log(predicted_low)
                + (1 - target_low) * np.log(1 - predicted_low)
            )
        )
        / np.sum(weights)
    )
    conditional_brier = float(
        np.sum(weights * 2.0 * (predicted_low - target_low) ** 2)
        / np.sum(weights)
    )
    return {
        "conditional_soft_log_loss": conditional_log_loss,
        "conditional_brier": conditional_brier,
        "n_records": int(valid.sum()),
        "excluded_zero_non_high_mass": int((~valid).sum()),
    }


def _conditional_control_metrics(frame: pd.DataFrame) -> dict[str, float | int] | None:
    if frame.empty:
        return None
    label_column = _first_column(
        frame,
        (
            "conditional_branch",
            "conditional_model",
            "branch_id",
            "candidate_id",
            "model",
            "evaluation_model",
            "control_id",
        ),
        "conditional-control label",
        required=False,
    )
    subset = frame.copy()
    if label_column is not None:
        label = subset[label_column].astype(str).str.lower()
        control_mask = label.str.contains("ionomer", regex=False) & (
            label.str.contains("control", regex=False)
            | label.str.contains("only", regex=False)
        )
        if not control_mask.any():
            # A branch-level metrics table is useful only when it contains the
            # explicitly noneligible ionomer-only control.  Falling through to
            # its first row (usually C0) would silently fabricate the control.
            return None
        subset = subset.loc[control_mask].copy()

    loss_column = _first_column(
        subset,
        (
            "conditional_soft_log_loss",
            "conditional_soft_log_loss_weighted_by_q_non_high",
            "soft_log_loss",
        ),
        "conditional-control log loss",
        required=False,
    )
    brier_column = _first_column(
        subset,
        (
            "conditional_brier",
            "conditional_brier_weighted_by_q_non_high",
            "brier",
        ),
        "conditional-control Brier",
        required=False,
    )
    if loss_column is not None and len(subset):
        row = subset.iloc[0]
        loss = pd.to_numeric(pd.Series([row[loss_column]]), errors="coerce").iloc[0]
        brier = (
            pd.to_numeric(pd.Series([row[brier_column]]), errors="coerce").iloc[0]
            if brier_column is not None
            else np.nan
        )
        if pd.notna(loss):
            n_column = _first_column(
                subset,
                (
                    "n_positive_conditional_mass_records",
                    "n_records",
                    "record_count",
                    "n",
                ),
                "conditional-control record count",
                required=False,
            )
            excluded_column = _first_column(
                subset,
                (
                    "n_zero_conditional_mass_records",
                    "excluded_zero_non_high_mass",
                ),
                "conditional-control excluded record count",
                required=False,
            )
            return {
                "conditional_soft_log_loss": float(loss),
                "conditional_brier": float(brier) if pd.notna(brier) else float("nan"),
                "n_records": int(row[n_column]) if n_column is not None and pd.notna(row[n_column]) else 0,
                "excluded_zero_non_high_mass": (
                    int(row[excluded_column])
                    if excluded_column is not None and pd.notna(row[excluded_column])
                    else 0
                ),
            }

    record_column = _first_column(
        subset,
        ("record_id", "Record", "record", "sample_id"),
        "conditional-control record id",
        required=False,
    )
    if record_column is None:
        return None
    q_low_column = _first_column(
        subset,
        ("q_low_60_side", "q_low", "target_low", "soft_target_low"),
        "conditional-control Low target",
        required=False,
    )
    q_intermediate_column = _first_column(
        subset,
        ("q_120_side", "q_intermediate", "target_intermediate", "soft_target_intermediate"),
        "conditional-control Intermediate target",
        required=False,
    )
    q_non_high_column = _first_column(
        subset,
        ("q_non_high", "non_high_mass", "sample_weight", "conditional_sample_weight"),
        "conditional-control non-High weight",
        required=False,
    )
    conditional_target_column = _first_column(
        subset,
        ("conditional_q_low", "target_low_conditional", "q_low_given_non_high"),
        "conditional-control conditional target",
        required=False,
    )
    conditional_prediction_column = _first_column(
        subset,
        (
            "conditional_p_low",
            "p_low_conditional",
            "predicted_low_conditional",
            "p_low_given_non_high",
            "conditional_low_probability",
        ),
        "conditional-control predicted Low probability",
        required=False,
    )
    p_low_column = _first_column(
        subset,
        ("p_low_60_side", "p_low", "prob_low"),
        "conditional-control Low probability",
        required=False,
    )
    p_intermediate_column = _first_column(
        subset,
        ("p_120_side", "p_intermediate", "prob_intermediate"),
        "conditional-control Intermediate probability",
        required=False,
    )
    if conditional_prediction_column is None and (p_low_column is None or p_intermediate_column is None):
        return None
    if conditional_target_column is None and (q_low_column is None or q_intermediate_column is None):
        return None

    working = pd.DataFrame({"record_id": subset[record_column].astype(str)})
    if conditional_target_column is not None:
        working["target_low"] = pd.to_numeric(subset[conditional_target_column], errors="coerce")
    else:
        q_low = pd.to_numeric(subset[q_low_column], errors="coerce")
        q_intermediate = pd.to_numeric(subset[q_intermediate_column], errors="coerce")
        working["target_low"] = q_low / (q_low + q_intermediate)
    if q_non_high_column is not None:
        working["weight"] = pd.to_numeric(subset[q_non_high_column], errors="coerce")
    else:
        q_low = pd.to_numeric(subset[q_low_column], errors="coerce")
        q_intermediate = pd.to_numeric(subset[q_intermediate_column], errors="coerce")
        working["weight"] = q_low + q_intermediate
    if conditional_prediction_column is not None:
        working["predicted_low"] = pd.to_numeric(subset[conditional_prediction_column], errors="coerce")
    else:
        p_low = pd.to_numeric(subset[p_low_column], errors="coerce")
        p_intermediate = pd.to_numeric(subset[p_intermediate_column], errors="coerce")
        working["predicted_low"] = p_low / (p_low + p_intermediate)
    working = (
        working.groupby("record_id", as_index=False)
        .agg(target_low=("target_low", "first"), weight=("weight", "first"), predicted_low=("predicted_low", "mean"))
    )
    target_values = working["target_low"].to_numpy(float)
    predicted_values = working["predicted_low"].to_numpy(float)
    weight_values = working["weight"].to_numpy(float)
    valid = (
        (weight_values > 0)
        & np.isfinite(weight_values)
        & np.isfinite(target_values)
        & np.isfinite(predicted_values)
    )
    if not valid.any():
        return None
    target = working.loc[valid, "target_low"].to_numpy(float)
    predicted = np.clip(working.loc[valid, "predicted_low"].to_numpy(float), 1e-15, 1 - 1e-15)
    weight = working.loc[valid, "weight"].to_numpy(float)
    return {
        "conditional_soft_log_loss": -float(
            np.sum(weight * (target * np.log(predicted) + (1 - target) * np.log(1 - predicted)))
            / np.sum(weight)
        ),
        "conditional_brier": float(np.sum(weight * 2.0 * (predicted - target) ** 2) / np.sum(weight)),
        "n_records": int(valid.sum()),
        "excluded_zero_non_high_mass": int((~valid).sum()),
    }


def _conditional_branch_comparison(
    development: pd.DataFrame,
    control_frame: pd.DataFrame | None,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    labels = {
        "C0": "C0 active conditional",
        "C1": "C1 joint Gower: ionomer + polarity",
        "C2": "C2 Gaussian-MAP soft logistic",
    }
    for conditional_id in ("C0", "C1", "C2"):
        suffix = conditional_id[-1]
        preferred = f"H0C{suffix}"
        fallback = f"H1C{suffix}"
        subset = development.loc[development["candidate_id"].eq(preferred)]
        if subset.empty:
            subset = development.loc[development["candidate_id"].eq(fallback)]
        if subset.empty:
            continue
        rows.append(
            {
                "conditional_branch": conditional_id,
                "display_branch": labels[conditional_id],
                "feature_set": (
                    "active ionomer-ratio conditional features"
                    if conditional_id == "C0"
                    else "context + ionomer ratio + polarity"
                ),
                "selection_eligible": True,
                "control_role": "registered conditional branch",
                "available": True,
                **_conditional_metrics_from_probability_rows(subset),
            }
        )
    control_metrics = _conditional_control_metrics(control_frame) if control_frame is not None else None
    rows.append(
        {
            "conditional_branch": "ionomer_only_control",
            "display_branch": "Binary-Gower ionomer-only control",
            "feature_set": "context + ionomer ratio; no polarity coordinate",
            "selection_eligible": False,
            "control_role": "noneligible binary-reparameterization control",
            "available": control_metrics is not None,
            **(
                control_metrics
                if control_metrics is not None
                else {
                    "conditional_soft_log_loss": float("nan"),
                    "conditional_brier": float("nan"),
                    "n_records": 0,
                    "excluded_zero_non_high_mass": 0,
                }
            ),
        }
    )
    comparison = pd.DataFrame(rows)
    c0 = comparison.loc[comparison["conditional_branch"].eq("C0"), "conditional_soft_log_loss"]
    control = comparison.loc[
        comparison["conditional_branch"].eq("ionomer_only_control")
        & comparison["available"].astype(bool),
        "conditional_soft_log_loss",
    ]
    comparison["delta_conditional_log_loss_vs_C0"] = (
        comparison["conditional_soft_log_loss"] - float(c0.iloc[0])
        if not c0.empty
        else np.nan
    )
    comparison["delta_conditional_log_loss_vs_ionomer_control"] = (
        comparison["conditional_soft_log_loss"] - float(control.iloc[0])
        if not control.empty
        else np.nan
    )
    order = {"C0": 0, "ionomer_only_control": 1, "C1": 2, "C2": 3}
    comparison["display_order"] = comparison["conditional_branch"].map(order)
    return comparison.sort_values("display_order").reset_index(drop=True)


def _comparison_token(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def _bootstrap_support_status(
    probability_frame: pd.DataFrame,
    policy_frame: pd.DataFrame,
) -> tuple[dict[str, object], pd.DataFrame]:
    """Select the two pre-specified bootstrap rows and no substitutes.

    Probability support must come from the ``nested_selected - H0C0`` full
    three-class soft-log-loss contrast.  Accuracy support must come from the
    same candidate contrast under the inherited/frozen policy-v2 High alert.
    Keeping the inputs separate prevents an attractive sensitivity-policy row
    or an unrelated fixed arm from satisfying either half of the declaration.
    """

    status: dict[str, object] = {
        "available": False,
        "probability_bootstrap_row_available": False,
        "policy_bootstrap_row_available": False,
        "accuracy_ci_lower_positive": None,
        "log_loss_ci_upper_negative": None,
        "bootstrap_supported_development_gain": False,
    }
    evidence: list[dict[str, object]] = []

    def exact_row(
        frame: pd.DataFrame,
        *,
        layer: str,
        metric_name: str,
        allowed_comparisons: set[str],
        policy_names: set[str] | None = None,
    ) -> tuple[pd.Series, str, str] | None:
        if frame.empty:
            return None
        metric_column = _first_column(
            frame,
            ("metric", "metric_name", "contrast_metric"),
            f"{layer} bootstrap metric",
            required=False,
        )
        comparison_column = _first_column(
            frame,
            ("comparison", "contrast", "comparison_id"),
            f"{layer} bootstrap comparison",
            required=False,
        )
        candidate_column = _first_column(
            frame,
            ("evaluation_model", "candidate_id", "model", "probability_model"),
            f"{layer} bootstrap candidate",
            required=False,
        )
        low_column = _first_column(
            frame,
            ("ci_low", "ci_lower", "ci95_low", "lower_95", "q025", "bootstrap_ci_low"),
            f"{layer} bootstrap lower CI",
            required=False,
        )
        high_column = _first_column(
            frame,
            ("ci_high", "ci_upper", "ci95_high", "upper_95", "q975", "bootstrap_ci_high"),
            f"{layer} bootstrap upper CI",
            required=False,
        )
        required_columns = (metric_column, comparison_column, candidate_column, low_column, high_column)
        if any(column is None for column in required_columns):
            return None
        mask = (
            frame[metric_column].map(_comparison_token).eq(metric_name)
            & frame[comparison_column].map(_comparison_token).isin(allowed_comparisons)
            & frame[candidate_column].map(_canonical_candidate_id).eq(NESTED_ARM)
        )
        if policy_names is not None:
            policy_column = _first_column(
                frame,
                ("decision_policy", "policy_id", "policy", "evaluation_policy"),
                f"{layer} bootstrap decision policy",
                required=False,
            )
            if policy_column is None:
                return None
            mask &= frame[policy_column].map(_comparison_token).isin(policy_names)
        matched = frame.loc[mask]
        if len(matched) > 1:
            raise ReportingInputError(
                f"Ambiguous {layer} bootstrap support: expected one exact row, found {len(matched)}"
            )
        if matched.empty:
            return None
        return matched.iloc[0], str(low_column), str(high_column)

    probability_match = exact_row(
        probability_frame,
        layer="probability",
        metric_name="delta_full_soft_log_loss",
        allowed_comparisons={
            "nested_selected_minus_h0c0",
            "nested_selected_vs_h0c0",
        },
    )
    policy_match = exact_row(
        policy_frame,
        layer="frozen_primary_policy",
        metric_name="delta_modal_accuracy",
        allowed_comparisons={
            "nested_selected_inherited_policy_v2_high_alert_minus_h0c0_inherited_policy_v2_high_alert",
            "nested_selected_minus_h0c0",
        },
        policy_names={
            "inherited_policy_v2_high_alert",
            _comparison_token(ACTIVE_POLICY),
        },
    )

    def evidence_row(
        match: tuple[pd.Series, str, str],
        *,
        layer: str,
        metric: str,
        decision_policy: str,
        required_direction: str,
    ) -> dict[str, object]:
        row, low_column, high_column = match
        observed_column = next(
            (
                column
                for column in ("observed_delta", "observed_mean", "observed", "point_estimate")
                if column in row.index
            ),
            None,
        )
        low = pd.to_numeric(pd.Series([row[low_column]]), errors="coerce").iloc[0]
        high = pd.to_numeric(pd.Series([row[high_column]]), errors="coerce").iloc[0]
        observed = (
            pd.to_numeric(pd.Series([row[observed_column]]), errors="coerce").iloc[0]
            if observed_column is not None
            else np.nan
        )
        return {
            "evidence_layer": layer,
            "candidate_id": NESTED_ARM,
            "comparator_id": "H0C0",
            "decision_policy": decision_policy,
            "comparison": str(row.get("comparison", "")),
            "metric": metric,
            "observed_delta": float(observed) if pd.notna(observed) else float("nan"),
            "ci95_low": float(low) if pd.notna(low) else float("nan"),
            "ci95_high": float(high) if pd.notna(high) else float("nan"),
            "required_direction": required_direction,
            "n_bootstrap": int(row.get("n_bootstrap", 0)) if pd.notna(row.get("n_bootstrap", np.nan)) else 0,
            "n_records": int(row.get("n_records", 0)) if pd.notna(row.get("n_records", np.nan)) else 0,
            "n_connected_groups": (
                int(row.get("n_connected_groups", 0))
                if pd.notna(row.get("n_connected_groups", np.nan))
                else 0
            ),
        }

    if probability_match is not None:
        probability_evidence = evidence_row(
            probability_match,
            layer="probability",
            metric="delta_full_soft_log_loss",
            decision_policy="not_applicable",
            required_direction="ci95_high < 0",
        )
        status["probability_bootstrap_row_available"] = True
        status["log_loss_ci_upper_negative"] = bool(probability_evidence["ci95_high"] < 0)
        evidence.append(probability_evidence)
    if policy_match is not None:
        policy_evidence = evidence_row(
            policy_match,
            layer="frozen_primary_policy",
            metric="delta_modal_accuracy",
            decision_policy="inherited_policy_v2_high_alert",
            required_direction="ci95_low > 0",
        )
        status["policy_bootstrap_row_available"] = True
        status["accuracy_ci_lower_positive"] = bool(policy_evidence["ci95_low"] > 0)
        evidence.append(policy_evidence)
    status["available"] = bool(
        status["probability_bootstrap_row_available"]
        and status["policy_bootstrap_row_available"]
    )
    status["bootstrap_supported_development_gain"] = bool(
        status["accuracy_ci_lower_positive"] is True
        and status["log_loss_ci_upper_negative"] is True
    )
    columns = (
        "evidence_layer",
        "candidate_id",
        "comparator_id",
        "decision_policy",
        "comparison",
        "metric",
        "observed_delta",
        "ci95_low",
        "ci95_high",
        "required_direction",
        "n_bootstrap",
        "n_records",
        "n_connected_groups",
    )
    return status, pd.DataFrame(evidence, columns=columns)


def _saved_acceptance_state(frame: pd.DataFrame) -> dict[str, object] | None:
    """Read the runner-authored evaluated/pass flags without reinterpreting smoke."""

    if frame.empty or "evaluated" not in frame or "criterion_id" not in frame or "passed" not in frame:
        return None

    def booleans(series: pd.Series) -> pd.Series:
        if pd.api.types.is_bool_dtype(series):
            return series.astype(bool)
        return series.astype(str).str.strip().str.lower().isin({"1", "true", "yes"})

    evaluated_values = booleans(frame["evaluated"])
    if evaluated_values.nunique(dropna=False) != 1:
        raise ReportingInputError("Saved acceptance_criteria.csv has inconsistent evaluated flags")
    evaluated = bool(evaluated_values.iloc[0])
    criteria = frame.assign(
        _criterion=frame["criterion_id"].astype(str),
        _passed=booleans(frame["passed"]),
    ).set_index("_criterion")
    if criteria.index.duplicated().any():
        duplicates = sorted(set(criteria.index[criteria.index.duplicated()].astype(str)))
        raise ReportingInputError(f"Saved acceptance criteria are not unique: {duplicates}")

    def all_passed(names: Sequence[str]) -> bool:
        if not all(name in criteria.index for name in names):
            return False
        return bool(criteria.loc[list(names), "_passed"].all())

    return {
        "acceptance_state_source": "analyses/acceptance_criteria.csv",
        "acceptance_evaluated": evaluated,
        "saved_probability_acceptance": bool(
            evaluated
            and all_passed(("nested_full_soft_log_loss", "nested_multiclass_brier"))
        ),
        "saved_accuracy_acceptance": bool(
            evaluated
            and all_passed(
                (
                    "nested_primary_correct_count",
                    "nested_primary_balanced_accuracy",
                    "nested_primary_macro_f1",
                )
            )
        ),
        "saved_bootstrap_acceptance": bool(
            evaluated
            and all_passed(
                (
                    "nested_primary_accuracy_ci95_low",
                    "nested_full_log_loss_delta_ci95_high",
                )
            )
        ),
    }


def prepare_reporting_data(inputs: ReportingInputs) -> PreparedReportingData:
    development_raw = pd.read_csv(inputs.development_probabilities.path)
    active_raw = pd.read_csv(inputs.active_probabilities.path)
    policy_raw = pd.read_csv(inputs.active_policy_decisions.path)
    selection_raw = pd.read_csv(inputs.outer_selections.path)
    probability_bootstrap = (
        pd.read_csv(inputs.probability_bootstrap_summary.path)
        if inputs.probability_bootstrap_summary is not None
        else pd.DataFrame()
    )
    policy_bootstrap = (
        pd.read_csv(inputs.policy_bootstrap_summary.path)
        if inputs.policy_bootstrap_summary is not None
        else pd.DataFrame()
    )
    policy_aggregate = (
        pd.read_csv(inputs.policy_aggregate_metrics.path)
        if inputs.policy_aggregate_metrics is not None
        else pd.DataFrame()
    )
    acceptance_criteria = (
        pd.read_csv(inputs.acceptance_criteria.path)
        if inputs.acceptance_criteria is not None
        else pd.DataFrame()
    )
    conditional_control = (
        pd.read_csv(inputs.conditional_control.path)
        if inputs.conditional_control is not None
        else None
    )
    development = _normalize_probability_frame(development_raw)
    active = _filter_active_probabilities(active_raw)
    nested = _select_nested_probabilities(development)
    nested_record_ids = set(nested["record_id"])
    active = active.loc[active["record_id"].isin(nested_record_ids)].copy()
    if len(active) != len(nested):
        raise ReportingInputError("The active probability parent does not cover every nested OOF record")
    candidate_metrics = _candidate_metric_table(development, active)
    conditional_comparison = _conditional_branch_comparison(
        development,
        conditional_control,
    )
    calibration = _calibration_table(active, nested)
    confusion, recall, decision_summary = _decision_tables(active, nested, policy_raw)
    selection = _selection_stability(selection_raw)
    nested_metrics = candidate_metrics.loc[candidate_metrics["candidate_id"].eq(NESTED_ARM)].iloc[0]
    nested_decisions = decision_summary.loc[
        decision_summary["model"].eq("Nested-selected + frozen High policy")
    ].iloc[0]
    active_decisions = decision_summary.loc[decision_summary["model"].eq("Active policy-v2")].iloc[0]
    primary_confusion = confusion.loc[
        confusion["model"].eq("Nested-selected + frozen High policy")
    ]
    high_true_positive = int(
        primary_confusion.loc[
            primary_confusion["actual_class"].eq("High-slope")
            & primary_confusion["predicted_class"].eq("High-slope"),
            "count",
        ].sum()
    )
    high_actual = int(
        primary_confusion.loc[primary_confusion["actual_class"].eq("High-slope"), "count"].sum()
    )
    high_predicted = int(
        primary_confusion.loc[primary_confusion["predicted_class"].eq("High-slope"), "count"].sum()
    )
    high_false_positive = high_predicted - high_true_positive
    non_high_actual = int(nested_decisions["n_records"]) - high_actual
    primary_rebuilt_metrics = {
        "n_records": int(nested_decisions["n_records"]),
        "modal_accuracy": float(nested_decisions["accuracy"]),
        "balanced_accuracy": float(nested_decisions["balanced_accuracy"]),
        "macro_f1": float(nested_decisions["macro_f1"]),
        "posterior_expected_hard_accuracy": float("nan"),
        "predicted_high_count": high_predicted,
        "predicted_high_fraction": high_predicted / int(nested_decisions["n_records"]),
        "modal_high_recall": high_true_positive / high_actual if high_actual else float("nan"),
        "modal_high_precision": high_true_positive / high_predicted if high_predicted else float("nan"),
        "modal_high_false_positive_rate": (
            high_false_positive / non_high_actual if non_high_actual else float("nan")
        ),
    }
    decision_layer_summary = _decision_layer_summary(
        policy_aggregate,
        selection_raw,
        primary_rebuilt_metrics=primary_rebuilt_metrics,
    )
    bootstrap_status, bootstrap_support = _bootstrap_support_status(
        probability_bootstrap,
        policy_bootstrap,
    )
    min_repeated_oof = int(nested["n_repeated_oof"].min()) if len(nested) else 0
    max_repeated_oof = int(nested["n_repeated_oof"].max()) if len(nested) else 0
    n_outer_splits = int(selection["n_outer_splits"].iloc[0])
    genuine_outer_oof_complete = bool(
        int(nested_decisions["n_records"]) == 97
        and min_repeated_oof == 10
        and max_repeated_oof == 10
        and n_outer_splits == 50
    )
    saved_acceptance = _saved_acceptance_state(acceptance_criteria)
    acceptance_evaluated = bool(
        saved_acceptance["acceptance_evaluated"]
        if saved_acceptance is not None
        else genuine_outer_oof_complete
    )
    probability_acceptance = bool(
        saved_acceptance["saved_probability_acceptance"]
        if saved_acceptance is not None
        else (
            acceptance_evaluated
            and float(nested_metrics["soft_log_loss"]) < ACTIVE_SOFT_LOG_LOSS
            and float(nested_metrics["multiclass_brier"]) <= ACTIVE_BRIER
        )
    )
    accuracy_acceptance = bool(
        saved_acceptance["saved_accuracy_acceptance"]
        if saved_acceptance is not None
        else (
            acceptance_evaluated
            and int(nested_decisions["correct_count"]) > ACTIVE_ACCURACY_COUNT
            and float(nested_decisions["balanced_accuracy"]) >= ACTIVE_BALANCED_ACCURACY
            and float(nested_decisions["macro_f1"]) >= ACTIVE_MACRO_F1
        )
    )
    bootstrap_status["bootstrap_directional_conditions_met"] = bool(
        bootstrap_status["accuracy_ci_lower_positive"] is True
        and bootstrap_status["log_loss_ci_upper_negative"] is True
    )
    bootstrap_status["bootstrap_supported_development_gain"] = bool(
        acceptance_evaluated
        and bootstrap_status["bootstrap_directional_conditions_met"]
        and (
            bool(saved_acceptance["saved_bootstrap_acceptance"])
            if saved_acceptance is not None
            else True
        )
    )
    acceptance_state_source = (
        str(saved_acceptance["acceptance_state_source"])
        if saved_acceptance is not None
        else "reporting structural completeness fallback"
    )
    headline = pd.DataFrame(
        [
            {
                "n_records": int(nested_decisions["n_records"]),
                "n_outer_splits": n_outer_splits,
                "min_repeated_oof_per_record": min_repeated_oof,
                "max_repeated_oof_per_record": max_repeated_oof,
                "genuine_outer_oof_complete": genuine_outer_oof_complete,
                "acceptance_evaluated": acceptance_evaluated,
                "acceptance_state_source": acceptance_state_source,
                "soft_log_loss": float(nested_metrics["soft_log_loss"]),
                "delta_soft_log_loss_vs_active": float(nested_metrics["delta_soft_log_loss_vs_active"]),
                "multiclass_brier": float(nested_metrics["multiclass_brier"]),
                "delta_brier_vs_active": float(nested_metrics["delta_brier_vs_active"]),
                "accuracy": float(nested_decisions["accuracy"]),
                "accuracy_count": int(nested_decisions["correct_count"]),
                "delta_accuracy_vs_active": float(nested_decisions["accuracy"] - active_decisions["accuracy"]),
                "balanced_accuracy": float(nested_decisions["balanced_accuracy"]),
                "macro_f1": float(nested_decisions["macro_f1"]),
                "probability_acceptance": probability_acceptance,
                "accuracy_acceptance": accuracy_acceptance,
                **bootstrap_status,
            }
        ]
    )
    return PreparedReportingData(
        candidate_metrics=candidate_metrics,
        calibration=calibration,
        confusion=confusion,
        class_recall=recall,
        selection_stability=selection,
        conditional_branch_comparison=conditional_comparison,
        decision_layer_summary=decision_layer_summary,
        headline_metrics=headline,
        bootstrap_support_summary=bootstrap_support,
        active_probabilities=active,
        nested_probabilities=nested,
    )


def _candidate_color(candidate_id: str) -> str:
    if candidate_id == "active_probability":
        return PALETTE["red_strong"]
    if candidate_id == NESTED_ARM:
        return PALETTE["blue_main"]
    if candidate_id == "ionomer_only_control":
        return PALETTE["neutral_dark"]
    return PALETTE["neutral"]


def _plot_candidate_metric_deltas(data: PreparedReportingData, base: Path, formats: Iterable[str], dpi: int) -> list[Path]:
    frame = data.candidate_metrics.sort_values(
        ["delta_soft_log_loss_vs_active", "display_order"], ascending=[False, True]
    ).reset_index(drop=True)
    apply_publication_style(10)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, max(4.8, 0.45 * len(frame) + 1.8)), sharey=True)
    y = np.arange(len(frame))
    colors = [_candidate_color(value) for value in frame["candidate_id"]]
    hatches = ["///" if value == "active_probability" else "" for value in frame["candidate_id"]]
    for axis, column, title, label in (
        (
            axes[0],
            "delta_soft_log_loss_vs_active",
            "Posterior-soft log-loss difference",
            r"$\Delta$ log loss (candidate $-$ active; lower is better)",
        ),
        (
            axes[1],
            "delta_brier_vs_active",
            "Multiclass Brier-score difference",
            r"$\Delta$ Brier (candidate $-$ active; lower is better)",
        ),
    ):
        bars = axis.barh(
            y,
            frame[column].to_numpy(float),
            color=colors,
            edgecolor=PALETTE["neutral_dark"],
            linewidth=0.7,
        )
        for bar, hatch in zip(bars, hatches, strict=True):
            bar.set_hatch(hatch)
        axis.axvline(0, color=PALETTE["neutral_dark"], linewidth=1.2, linestyle="--")
        baseline_positions = np.flatnonzero(frame["candidate_id"].eq("active_probability").to_numpy())
        if len(baseline_positions):
            axis.scatter(
                [0],
                [int(baseline_positions[0])],
                marker="D",
                s=44,
                facecolor=PALETTE["red_strong"],
                edgecolor="white",
                linewidth=0.7,
                zorder=4,
            )
        axis.set_xlabel(label)
        axis.set_title(title)
        axis.grid(axis="x", color="#E8E8E8", linewidth=0.7)
        axis.set_axisbelow(True)
    axes[0].set_yticks(y, frame["display_candidate"])
    axes[1].tick_params(axis="y", labelleft=False)
    fig.suptitle(
        "Development-candidate probability metrics relative to the active PRESTO engine\n"
        "Blue: nested-selected; red hatched: immutable active reference; grey: fixed arms/control",
        y=1.02,
    )
    return save_figure(fig, base, formats=formats, dpi=dpi)


def _plot_target_vs_probability(data: PreparedReportingData, base: Path, formats: Iterable[str], dpi: int) -> list[Path]:
    apply_publication_style(9.5)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), sharex=True, sharey=True)
    for axis, class_label in zip(axes, CLASS_DISPLAY, strict=True):
        subset = data.calibration.loc[data.calibration["class"].eq(class_label)]
        active = subset.loc[subset["model"].eq("Active")]
        nested = subset.loc[subset["model"].eq("Nested-selected")]
        axis.plot([0, 1], [0, 1], color=PALETTE["neutral_dark"], linewidth=1.1, linestyle="--", label="Ideal")
        axis.scatter(
            active["target_probability"],
            active["predicted_probability"],
            s=23,
            facecolors="none",
            edgecolors=PALETTE["red_strong"],
            linewidth=0.8,
            alpha=0.65,
            label="Active",
        )
        axis.scatter(
            nested["target_probability"],
            nested["predicted_probability"],
            s=18,
            color=PALETTE["blue_main"],
            edgecolors="white",
            linewidth=0.25,
            alpha=0.62,
            label="Nested-selected",
        )
        nested_mae = float(nested["absolute_error"].mean())
        axis.set_title(f"{class_label}\nNested mean |p-q| = {nested_mae:.3f}")
        axis.set_xlim(-0.02, 1.02)
        axis.set_ylim(-0.02, 1.02)
        axis.set_aspect("equal", adjustable="box")
        axis.grid(color="#ECECEC", linewidth=0.6)
        axis.set_axisbelow(True)
        axis.set_xlabel("Posterior target mass, q")
    axes[0].set_ylabel("Record-aggregated OOF probability, p")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=3)
    fig.suptitle("Three-class posterior target versus connected-group OOF probability", y=1.16)
    return save_figure(fig, base, formats=formats, dpi=dpi)


def _confusion_matrix(frame: pd.DataFrame, model: str) -> np.ndarray:
    subset = frame.loc[frame["model"].eq(model)]
    return (
        subset.pivot(index="actual_class", columns="predicted_class", values="count")
        .reindex(index=CLASS_DISPLAY, columns=CLASS_DISPLAY, fill_value=0)
        .to_numpy(int)
    )


def _plot_confusion(data: PreparedReportingData, base: Path, formats: Iterable[str], dpi: int) -> list[Path]:
    models = ("Active policy-v2", "Nested-selected + frozen High policy")
    colors = (PALETTE["red_strong"], PALETTE["blue_main"])
    apply_publication_style(9.5)
    fig, axes = plt.subplots(1, 2, figsize=(9.7, 4.5))
    for axis, model, color in zip(axes, models, colors, strict=True):
        matrix = _confusion_matrix(data.confusion, model)
        cmap = LinearSegmentedColormap.from_list(f"{model}-map", ["#FFFFFF", color])
        image = axis.imshow(matrix, cmap=cmap, vmin=0, vmax=max(1, int(matrix.max())), aspect="equal")
        threshold = matrix.max() * 0.55 if matrix.size else 0
        for row in range(3):
            for column in range(3):
                axis.text(
                    column,
                    row,
                    str(int(matrix[row, column])),
                    ha="center",
                    va="center",
                    color="white" if matrix[row, column] > threshold else PALETTE["neutral_dark"],
                    fontweight="bold",
                )
        axis.set_xticks(range(3), ["Low", "Intermediate", "High"], rotation=30, ha="right")
        axis.set_yticks(range(3), ["Low", "Intermediate", "High"])
        axis.set_xlabel("Predicted region")
        axis.set_ylabel("Posterior-modal target region")
        summary = data.headline_metrics.iloc[0]
        accuracy = (
            float(summary["accuracy"]) - float(summary["delta_accuracy_vs_active"])
            if model == "Active policy-v2"
            else float(summary["accuracy"])
        )
        axis.set_title(f"{model}\nAccuracy = {np.trace(matrix)}/{matrix.sum()} ({accuracy:.3f})")
        for spine in axis.spines.values():
            spine.set_visible(False)
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Records")
    fig.suptitle("Active and development frozen-policy confusion matrices", y=1.03)
    return save_figure(fig, base, formats=formats, dpi=dpi)


def _plot_class_recall(data: PreparedReportingData, base: Path, formats: Iterable[str], dpi: int) -> list[Path]:
    pivot = (
        data.class_recall.pivot(index="class", columns="model", values="recall")
        .reindex(CLASS_DISPLAY)
    )
    apply_publication_style(10)
    fig, axis = plt.subplots(figsize=(7.6, 4.7))
    x = np.arange(len(CLASS_DISPLAY))
    width = 0.36
    active = axis.bar(
        x - width / 2,
        pivot["Active policy-v2"],
        width,
        label="Active policy-v2",
        color=PALETTE["red_1"],
        edgecolor=PALETTE["red_strong"],
        linewidth=1.2,
        hatch="///",
    )
    nested = axis.bar(
        x + width / 2,
        pivot["Nested-selected + frozen High policy"],
        width,
        label="Nested-selected + frozen High policy",
        color=PALETTE["blue_main"],
        edgecolor=PALETTE["neutral_dark"],
        linewidth=0.8,
    )
    axis.bar_label(active, fmt="%.2f", padding=3, fontsize=8)
    axis.bar_label(nested, fmt="%.2f", padding=3, fontsize=8)
    axis.set_xticks(x, CLASS_DISPLAY)
    axis.set_ylim(0, 1.08)
    axis.set_ylabel("Recall")
    axis.set_title("Posterior-modal class recall under the frozen High-alert policy")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2)
    axis.grid(axis="y", color="#E8E8E8", linewidth=0.7)
    axis.set_axisbelow(True)
    return save_figure(fig, base, formats=formats, dpi=dpi)


def _plot_selection_stability(data: PreparedReportingData, base: Path, formats: Iterable[str], dpi: int) -> list[Path]:
    frame = data.selection_stability.sort_values("selection_count", ascending=True)
    apply_publication_style(10)
    fig, axis = plt.subplots(figsize=(7.3, 4.8))
    colors = [
        PALETTE["red_strong"] if candidate == "H0C0" else PALETTE["blue_secondary"]
        for candidate in frame["candidate_id"]
    ]
    bars = axis.barh(
        np.arange(len(frame)),
        frame["selection_count"],
        color=colors,
        edgecolor=PALETTE["neutral_dark"],
        linewidth=0.7,
    )
    axis.bar_label(bars, labels=[f"{int(v)} ({p:.0%})" for v, p in zip(frame["selection_count"], frame["selection_fraction"], strict=True)], padding=4, fontsize=8)
    axis.set_yticks(np.arange(len(frame)), frame["display_candidate"])
    axis.set_xlabel("Outer splits selected")
    axis.set_xlim(0, max(1, float(frame["selection_count"].max()) * 1.25))
    axis.set_title(
        f"Nested architecture selection stability across {int(frame['n_outer_splits'].iloc[0])} outer splits"
    )
    axis.grid(axis="x", color="#E8E8E8", linewidth=0.7)
    axis.set_axisbelow(True)
    return save_figure(fig, base, formats=formats, dpi=dpi)


def _source_hash_table(inputs: ReportingInputs) -> pd.DataFrame:
    sources = [
        inputs.development_probabilities,
        inputs.outer_selections,
        inputs.active_probabilities,
        inputs.active_policy_decisions,
    ]
    if inputs.probability_bootstrap_summary is not None:
        sources.append(inputs.probability_bootstrap_summary)
    if inputs.policy_bootstrap_summary is not None:
        sources.append(inputs.policy_bootstrap_summary)
    if inputs.policy_aggregate_metrics is not None:
        sources.append(inputs.policy_aggregate_metrics)
    if inputs.acceptance_criteria is not None:
        sources.append(inputs.acceptance_criteria)
    if inputs.conditional_control is not None:
        sources.append(inputs.conditional_control)
    rows = [
        {
            "source_role": source.role,
            "source_file": source.logical_path,
            "sha256": _sha256_file(source.path),
            "bytes": source.path.stat().st_size,
        }
        for source in sources
    ]
    return pd.DataFrame(rows).sort_values(["source_role", "source_file"]).reset_index(drop=True)


def _write_reporting_data(root: Path, data: PreparedReportingData) -> dict[str, Path]:
    data_dir = root / "report" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "candidate_metric_deltas": data.candidate_metrics,
        "calibration_record_class": data.calibration,
        "confusion_counts": data.confusion,
        "class_recall": data.class_recall,
        "selection_stability": data.selection_stability,
        "conditional_branch_comparison": data.conditional_branch_comparison,
        "decision_layer_summary": data.decision_layer_summary,
        "bootstrap_support_summary": data.bootstrap_support_summary,
        "headline_metrics": data.headline_metrics,
    }
    if not data.bootstrap_support_summary.empty:
        tables["bootstrap_support_summary"] = data.bootstrap_support_summary
    paths: dict[str, Path] = {}
    for name, frame in tables.items():
        path = data_dir / f"{name}.csv"
        frame.to_csv(path, index=False, float_format="%.12g")
        paths[name] = path
    return paths


def _chart_map(root: Path, inputs: ReportingInputs) -> pd.DataFrame:
    development = inputs.development_probabilities.logical_path
    active_probability = inputs.active_probabilities.logical_path
    active_policy = inputs.active_policy_decisions.logical_path
    selections = inputs.outer_selections.logical_path
    conditional_control = (
        inputs.conditional_control.logical_path
        if inputs.conditional_control is not None
        else "conditional control not available"
    )
    rows = [
        {
            "figure_id": "candidate_metric_deltas",
            "report_section": "Probability quality",
            "analytical_question": "How does each registered arm differ from the active probability engine?",
            "family": "Comparison and benchmark",
            "chart_type": "paired horizontal bars",
            "fields": "candidate_id; delta_soft_log_loss_vs_active; delta_brier_vs_active",
            "supported_takeaway": "Whether lower-is-better probability metrics improved relative to active H0C0.",
            "palette_policy": "blue proposed; red active baseline; neutral fixed arms/control; hatch for baseline",
            "source_files": f"{development}; {active_probability}",
            "outputs": "figures/candidate_metric_deltas.png; figures/candidate_metric_deltas.pdf",
        },
        {
            "figure_id": "three_class_target_vs_oof_probability",
            "report_section": "Record-level probability agreement",
            "analytical_question": "Do record-level OOF probabilities track posterior target mass in each class?",
            "family": "Relationship and calibration",
            "chart_type": "three-panel scatter with identity reference",
            "fields": "class; target_probability; predicted_probability; model",
            "supported_takeaway": "Where active and nested-selected probabilities deviate from posterior-soft targets.",
            "palette_policy": "blue proposed; red open baseline; dark neutral identity line",
            "source_files": f"{development}; {active_probability}",
            "outputs": "figures/three_class_target_vs_oof_probability.png; figures/three_class_target_vs_oof_probability.pdf",
        },
        {
            "figure_id": "conditional_branch_control_comparison",
            "report_section": "Probability quality",
            "analytical_question": "Does C1 improve because of binary reparameterization alone or because polarity adds information?",
            "family": "Comparison and control",
            "chart_type": "portable horizontal bar and audit table",
            "fields": "conditional_branch; conditional_soft_log_loss; delta_conditional_log_loss_vs_ionomer_control",
            "supported_takeaway": "Separates the noneligible ionomer-only binary-Gower control from the C1 property increment.",
            "palette_policy": "blue registered branches; neutral noneligible control",
            "source_files": f"{development}; {conditional_control}",
            "outputs": "report/technical_report.html; report/data/conditional_branch_comparison.csv",
        },
        {
            "figure_id": "active_vs_nested_confusion",
            "report_section": "Frozen High-policy decisions",
            "analytical_question": "Which posterior-modal classes are confused before and after updating the conditional branch?",
            "family": "Matrix",
            "chart_type": "side-by-side confusion heatmaps",
            "fields": "actual_class; predicted_class; count; model",
            "supported_takeaway": "Error-route changes while the active High alert remains frozen.",
            "palette_policy": "red sequential baseline; blue sequential proposed; annotated counts",
            "source_files": f"{development}; {active_probability}; {active_policy}",
            "outputs": "figures/active_vs_nested_confusion.png; figures/active_vs_nested_confusion.pdf",
        },
        {
            "figure_id": "class_recall_comparison",
            "report_section": "Frozen High-policy decisions",
            "analytical_question": "Which class-recall changes explain any hard-accuracy movement?",
            "family": "Comparison",
            "chart_type": "grouped bar",
            "fields": "class; recall; model",
            "supported_takeaway": "Class-specific recall trade-offs under a fixed High-alert comparator.",
            "palette_policy": "blue proposed; red hatched baseline; direct values",
            "source_files": f"{development}; {active_policy}",
            "outputs": "figures/class_recall_comparison.png; figures/class_recall_comparison.pdf",
        },
        {
            "figure_id": "outer_selection_stability",
            "report_section": "Selection stability",
            "analytical_question": "How often was each of the six registered architectures selected in outer training?",
            "family": "Ranking",
            "chart_type": "horizontal bar",
            "fields": "candidate_id; selection_count; selection_fraction",
            "supported_takeaway": "Whether the nested selector concentrates on one architecture or remains unstable.",
            "palette_policy": "blue candidates; red active H0C0 reference",
            "source_files": selections,
            "outputs": "figures/outer_selection_stability.png; figures/outer_selection_stability.pdf",
        },
    ]
    return pd.DataFrame(rows)


def generate_publication_figures(
    run_dir: str | Path,
    data: PreparedReportingData,
    inputs: ReportingInputs,
    *,
    formats: Iterable[str] = ("png", "pdf"),
    dpi: int = 300,
) -> tuple[pd.DataFrame, list[Path]]:
    root = Path(run_dir).resolve()
    figure_dir = root / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    generated.extend(_plot_candidate_metric_deltas(data, figure_dir / "candidate_metric_deltas", formats, dpi))
    generated.extend(
        _plot_target_vs_probability(
            data,
            figure_dir / "three_class_target_vs_oof_probability",
            formats,
            dpi,
        )
    )
    generated.extend(_plot_confusion(data, figure_dir / "active_vs_nested_confusion", formats, dpi))
    generated.extend(_plot_class_recall(data, figure_dir / "class_recall_comparison", formats, dpi))
    generated.extend(_plot_selection_stability(data, figure_dir / "outer_selection_stability", formats, dpi))

    chart_map = _chart_map(root, inputs)
    chart_map.to_csv(figure_dir / "chart_map.csv", index=False)
    hashes = _source_hash_table(inputs)
    hashes.to_csv(figure_dir / "figure_input_hashes.csv", index=False)
    return chart_map, generated


def _clean_records(frame: pd.DataFrame) -> list[dict[str, object]]:
    cleaned = frame.copy()
    for column in cleaned:
        if pd.api.types.is_float_dtype(cleaned[column]):
            cleaned[column] = cleaned[column].round(10)
    return json.loads(cleaned.where(pd.notna(cleaned), None).to_json(orient="records"))


def _sqlite_snapshot(
    frames: Mapping[str, pd.DataFrame],
    *,
    queries: Mapping[str, str] | None = None,
) -> tuple[dict[str, list[dict[str, object]]], dict[str, str]]:
    datasets: dict[str, list[dict[str, object]]] = {}
    executed_queries: dict[str, str] = {}
    with sqlite3.connect(":memory:") as connection:
        for name, frame in frames.items():
            frame.to_sql(name, connection, if_exists="replace", index=False)
        query_map = dict(queries) if queries is not None else {
            name: f'SELECT * FROM "{name}"' for name in frames
        }
        for name, query in query_map.items():
            reviewed = pd.read_sql_query(query, connection)
            datasets[name] = _clean_records(reviewed)
            executed_queries[name] = query
    return datasets, executed_queries


def _metric_text(value: float, digits: int = 6) -> str:
    return f"{float(value):.{digits}f}"


def _report_narrative(data: PreparedReportingData) -> dict[str, str]:
    headline = data.headline_metrics.iloc[0]
    evaluated = bool(headline["acceptance_evaluated"])
    probability_status = (
        "met"
        if bool(headline["probability_acceptance"])
        else "did not meet"
        if evaluated
        else "was not evaluated in this smoke/structural run"
    )
    accuracy_status = (
        "met"
        if bool(headline["accuracy_acceptance"])
        else "did not meet"
        if evaluated
        else "was not evaluated in this smoke/structural run"
    )
    bootstrap = (
        "met both directional 95% CI conditions"
        if bool(headline["bootstrap_supported_development_gain"])
        else "was not eligible for a support declaration in this smoke/structural run"
        if not evaluated
        else "did not establish both directional 95% CI conditions"
        if bool(headline["available"])
        else "lacked one or both exact pre-specified evidence rows at report-build time"
    )
    dominant = data.selection_stability.sort_values("selection_count", ascending=False).iloc[0]
    n_records = int(headline["n_records"])
    conditional = data.conditional_branch_comparison
    control_row = conditional.loc[
        conditional["conditional_branch"].eq("ionomer_only_control")
    ].iloc[0]
    c1_rows = conditional.loc[conditional["conditional_branch"].eq("C1")]
    if bool(control_row["available"]) and not c1_rows.empty:
        c1_row = c1_rows.iloc[0]
        conditional_control_text = (
            f"The noneligible ionomer-only binary-Gower control had conditional soft log loss "
            f"**{float(control_row['conditional_soft_log_loss']):.6f}**; C1 (ionomer plus polarity) had "
            f"**{float(c1_row['conditional_soft_log_loss']):.6f}**, a C1-minus-control difference of "
            f"**{float(c1_row['delta_conditional_log_loss_vs_ionomer_control']):+.6f}**. "
            "This contrast separates binary reparameterization from the polarity-coordinate increment, and the control never enters architecture selection."
        )
    else:
        conditional_control_text = (
            "The saved run did not expose a usable ionomer-only conditional-control table. "
            "C0/C1/C2 remain reportable, but binary reparameterization cannot yet be separated from the polarity increment in this report."
        )
    decision_layers = data.decision_layer_summary
    sensitivity_rows = decision_layers.loc[
        decision_layers["decision_layer"].eq("dual_threshold_sensitivity")
    ] if not decision_layers.empty else decision_layers
    if not sensitivity_rows.empty:
        sensitivity = sensitivity_rows.iloc[0]
        sensitivity_text = (
            "## Dual-threshold action layer is a separate sensitivity analysis\n\n"
            f"The strictly nested dual-threshold sensitivity produced modal accuracy "
            f"**{float(sensitivity['modal_accuracy']):.6f}**, balanced accuracy "
            f"**{float(sensitivity['balanced_accuracy']):.6f}**, macro-F1 "
            f"**{float(sensitivity['macro_f1']):.6f}**, High recall "
            f"**{float(sensitivity['modal_high_recall']):.6f}**, and High false-positive rate "
            f"**{float(sensitivity['modal_high_false_positive_rate']):.6f}**. Across "
            f"**{int(sensitivity['n_outer_splits'])}** outer-training splits, the selected High threshold had median "
            f"**{float(sensitivity['high_threshold_median']):g}** "
            f"(range {float(sensitivity['high_threshold_min']):g}–{float(sensitivity['high_threshold_max']):g}) and the conditional Intermediate threshold had median "
            f"**{float(sensitivity['intermediate_threshold_median']):g}** "
            f"(range {float(sensitivity['intermediate_threshold_min']):g}–{float(sensitivity['intermediate_threshold_max']):g}). "
            "These are fold-specific nested thresholds summarized after aggregation. This sensitivity does not replace, tune, or contribute bootstrap evidence to the primary frozen-High comparator."
        )
    else:
        sensitivity_text = (
            "## Dual-threshold action layer is a separate sensitivity analysis\n\n"
            "No usable dual-threshold aggregate metrics were present when the report was built. "
            "The primary frozen-High comparator remains the only hard-decision result shown."
        )
    oof_scope = (
        "full 10 × 5 connected-group outer OOF evaluation"
        if bool(headline["genuine_outer_oof_complete"])
        else (
            f"partial structural run ({int(headline['min_repeated_oof_per_record'])}–"
            f"{int(headline['max_repeated_oof_per_record'])} repeated OOF predictions per record; "
            f"{int(headline['n_outer_splits'])} outer splits)"
        )
    )
    return {
        "summary": (
            "## Technical summary\n\n"
            f"In this {oof_scope}, the nested-selected arm produced posterior-soft log loss "
            f"**{_metric_text(headline['soft_log_loss'])}** and multiclass Brier "
            f"**{_metric_text(headline['multiclass_brier'])}**. Under the frozen policy-v2 High alert, "
            f"the downstream decision was correct for **{int(headline['accuracy_count'])}/{n_records}** records "
            f"(accuracy **{_metric_text(headline['accuracy'])}**, balanced accuracy "
            f"**{_metric_text(headline['balanced_accuracy'])}**, macro-F1 "
            f"**{_metric_text(headline['macro_f1'])}**). The pre-registered probability criterion "
            f"**{probability_status}** its threshold; the hard-accuracy criterion **{accuracy_status}** its threshold. "
            f"The paired connected-group bootstrap {bootstrap}. Acceptance status is read from "
            f"**{headline['acceptance_state_source']}** when available. These are post-hoc development estimates and do not promote a new active model."
        ),
        "probability": (
            "## Probability differences are evaluated against the immutable active engine\n\n"
            "The lower-is-better log-loss and Brier differences use the active PRESTO probability engine as zero. "
            "All six fixed arms remain visible, but only the split-wise nested-selected arm is an unbiased architecture-selection result. "
            "A visually favorable fixed arm must not be declared the winner after inspecting outer OOF results. "
            + conditional_control_text
        ),
        "calibration": (
            "## Record-level target–probability agreement shows where aggregate metrics move\n\n"
            f"Each point is one literature record and one class. The x-axis is posterior target mass and the y-axis is the saved connected-group outer-test aggregate ({int(headline['min_repeated_oof_per_record'])}–{int(headline['max_repeated_oof_per_record'])} predictions per record in this run). "
            "The plots diagnose probability alignment; they are not ordinary fitted-value plots and do not convert posterior draws into additional samples."
        ),
        "decisions": (
            "## Conditional-branch changes are isolated under the frozen High alert\n\n"
            "Both decision summaries inherit the same policy-v2 High score, split threshold, and mean-margin alert. "
            "Only non-High Low-versus-Intermediate assignment changes. Consequently, the comparison targets conditional-branch accuracy while preserving the High-alert operating point."
        ),
        "sensitivity": sensitivity_text,
        "selection": (
            "## Architecture selection stability is measured across outer-training splits\n\n"
            f"The most frequently selected architecture was **{dominant['candidate_id']}**, chosen in "
            f"**{int(dominant['selection_count'])}/{int(dominant['n_outer_splits'])}** outer splits. "
            "Concentration indicates repeatability of the inner objective; dispersion indicates model-selection uncertainty rather than additional sample size."
        ),
        "scope": (
            "## Scope, units, and decision definitions\n\n"
            f"The full evaluation unit is one of 97 Ir/Ru OER literature records; this report contains **{n_records}** record-level OOF aggregates and is classified as a **{oof_scope}**. Connected groups remain indivisible. "
            "Low-slope, Intermediate-slope, and High-slope posterior masses use the frozen boundaries below 84.8528, 84.8528–144.0, and above 144.0 mV dec⁻¹. "
            "Probability metrics use the full posterior-soft vector. Hard metrics use the posterior-modal class and the alert-first operational assignment."
        ),
        "method": (
            "## Model specification and validation design\n\n"
            "The registered probability search crosses two High gates (novelty-only H0; novelty plus signed fold-local solvent-property coordinate H1) with three conditional branches "
            "(active C0; binary multiscale Gower with ionomer ratio and polarity C1; strongly regularized Gaussian-MAP soft logistic C2). "
            "All imputing, scaling, category handling, property-coordinate construction, distance calculation, and hyperparameter selection occur within the corresponding inner or outer training fold. "
            "Each outer split selects one of six combinations by three-class posterior-soft log loss, then Brier, conditional loss, complexity, and candidate ID."
        ),
        "limitations": (
            "## Limitations, uncertainty, and robustness\n\n"
            "This run reuses the same 97 records and therefore cannot add independent information. Model and threshold searches can redistribute error but cannot eliminate label uncertainty or literature heterogeneity. "
            "Panel-d accuracy is reported because it is operationally interpretable, but it is not the probability architecture-selection objective. "
            "The dual-threshold action layer is a strictly nested sensitivity analysis, not the primary comparator. A development gain is called bootstrap-supported only when the accuracy-difference 95% CI is entirely above zero and the log-loss-difference 95% CI is entirely below zero."
        ),
        "next": (
            "## Recommended next steps\n\n"
            "- Retain this package as development evidence; do not change `CURRENT_MODEL.yaml`, the manuscript headline, or the active hash-bound trees.\n"
            "- Inspect recurring Low/Intermediate error routes and split-level architecture choices before proposing any follow-up model change.\n"
            "- Require an explicitly registered confirmation run before considering promotion, even if the numerical acceptance criteria are met."
        ),
        "questions": (
            "## Further questions\n\n"
            "- Does any apparent improvement persist across catalyst family, connected-group size, and posterior-uncertainty strata?\n"
            "- Are selection changes driven by the signed polarity coordinate or by binary conditional reparameterization?\n"
            "- Which records change Low/Intermediate assignment consistently across repeats rather than only near the 0.5 conditional threshold?"
        ),
    }


def _artifact_source(
    source_id: str,
    label: str,
    source_file: str,
    query: str,
    generated_at: str,
    *,
    table_used: str,
) -> dict[str, object]:
    return {
        "id": source_id,
        "label": label,
        "path": f"report/data/{source_file}.csv",
        "query": {
            "engine": "sqlite",
            "language": "sql",
            "sql": query,
            "description": f"Selects the reviewed {label.lower()} rows from the saved reporting view.",
            "executed_at": generated_at,
            "tables_used": [table_used],
            "filters": ["PRESTO accuracy-development v1 saved outputs only"],
            "metric_definitions": [
                "Soft log loss is the mean posterior cross-entropy across 97 record-level probability vectors.",
                "Multiclass Brier is the mean summed squared difference between predicted and posterior target probabilities.",
                "Hard accuracy uses posterior-modal targets and alert-first three-class decisions.",
            ],
        },
    }


def build_portable_artifact(
    run_dir: str | Path,
    data: PreparedReportingData,
    *,
    generated_at: str | None = None,
) -> Path:
    root = Path(run_dir).resolve()
    report_dir = root / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    generated_at = generated_at or _utc_now()

    source_frames: dict[str, pd.DataFrame] = {
        "candidate_metric_deltas": data.candidate_metrics.drop(columns=["display_order"], errors="ignore"),
        "headline_metrics": data.headline_metrics,
        "class_recall": data.class_recall,
        "selection_stability": data.selection_stability.drop(columns=["display_order"], errors="ignore"),
        "conditional_branch_comparison": data.conditional_branch_comparison.drop(
            columns=["display_order"], errors="ignore"
        ),
        "decision_layer_summary": data.decision_layer_summary,
        "bootstrap_support_summary": data.bootstrap_support_summary,
        "calibration_record_class": data.calibration,
        "confusion_counts": data.confusion,
    }
    queries: dict[str, str] = {
        "candidate_metric_deltas": 'SELECT * FROM "candidate_metric_deltas"',
        "headline_metrics": 'SELECT * FROM "headline_metrics"',
        "class_recall": 'SELECT * FROM "class_recall"',
        "selection_stability": 'SELECT * FROM "selection_stability"',
        "conditional_branch_comparison": 'SELECT * FROM "conditional_branch_comparison"',
        "decision_layer_summary": 'SELECT * FROM "decision_layer_summary"',
        "bootstrap_support_summary": 'SELECT * FROM "bootstrap_support_summary"',
        "calibration_low": (
            'SELECT * FROM "calibration_record_class" WHERE "class" = \'Low-slope\''
        ),
        "calibration_intermediate": (
            'SELECT * FROM "calibration_record_class" WHERE "class" = \'Intermediate-slope\''
        ),
        "calibration_high": (
            'SELECT * FROM "calibration_record_class" WHERE "class" = \'High-slope\''
        ),
        "confusion_active": (
            'SELECT * FROM "confusion_counts" WHERE "model" = \'Active policy-v2\''
        ),
        "confusion_nested": (
            'SELECT * FROM "confusion_counts" '
            'WHERE "model" = \'Nested-selected + frozen High policy\''
        ),
    }
    source_file_by_dataset = {
        "candidate_metric_deltas": "candidate_metric_deltas",
        "headline_metrics": "headline_metrics",
        "class_recall": "class_recall",
        "selection_stability": "selection_stability",
        "conditional_branch_comparison": "conditional_branch_comparison",
        "decision_layer_summary": "decision_layer_summary",
        "bootstrap_support_summary": "bootstrap_support_summary",
        "calibration_low": "calibration_record_class",
        "calibration_intermediate": "calibration_record_class",
        "calibration_high": "calibration_record_class",
        "confusion_active": "confusion_counts",
        "confusion_nested": "confusion_counts",
    }
    datasets, queries = _sqlite_snapshot(source_frames, queries=queries)
    sources = [
        _artifact_source(
            name,
            name.replace("_", " ").title(),
            source_file_by_dataset[name],
            queries[name],
            generated_at,
            table_used=source_file_by_dataset[name],
        )
        for name in queries
    ]
    manifest_sources = [
        {"id": source["id"], "label": source["label"], "path": source["path"]}
        for source in sources
    ]
    narrative = _report_narrative(data)
    title = "PRESTO accuracy-development v1"

    cards = [
        {
            "id": "log_loss_card",
            "description": "Posterior-soft cross-entropy for nested-selected OOF probabilities.",
            "dataset": "headline_metrics",
            "sourceId": "headline_metrics",
            "metrics": [
                {"label": "Soft log loss", "field": "soft_log_loss", "format": "number"},
                {"label": "Δ vs active", "field": "delta_soft_log_loss_vs_active", "format": "number", "signed": True},
            ],
        },
        {
            "id": "brier_card",
            "description": "Mean summed three-class squared probability error.",
            "dataset": "headline_metrics",
            "sourceId": "headline_metrics",
            "metrics": [
                {"label": "Multiclass Brier", "field": "multiclass_brier", "format": "number"},
                {"label": "Δ vs active", "field": "delta_brier_vs_active", "format": "number", "signed": True},
            ],
        },
        {
            "id": "accuracy_card",
            "description": "Posterior-modal downstream accuracy under the frozen High alert.",
            "dataset": "headline_metrics",
            "sourceId": "headline_metrics",
            "metrics": [
                {"label": "Frozen-policy accuracy", "field": "accuracy", "format": "percent"},
                {"label": "Δ vs active", "field": "delta_accuracy_vs_active", "format": "percent", "signed": True},
            ],
        },
        {
            "id": "balanced_accuracy_card",
            "description": "Unweighted mean of Low, Intermediate, and High class recall.",
            "dataset": "headline_metrics",
            "sourceId": "headline_metrics",
            "metrics": [
                {"label": "Balanced accuracy", "field": "balanced_accuracy", "format": "percent"},
            ],
        },
        {
            "id": "macro_f1_card",
            "description": "Unweighted mean of the three class-specific F1 scores.",
            "dataset": "headline_metrics",
            "sourceId": "headline_metrics",
            "metrics": [
                {"label": "Macro-F1", "field": "macro_f1", "format": "percent"},
            ],
        },
    ]

    charts: list[dict[str, object]] = [
        {
            "id": "candidate_log_loss_delta",
            "title": "Candidate soft log-loss difference from active",
            "subtitle": "Candidate minus active; values below zero favor the candidate.",
            "showDescription": True,
            "intent": "comparison",
            "question": "Which registered probability architectures reduce posterior-soft log loss?",
            "rationale": "Horizontal bars preserve the six compact candidate identifiers and the zero benchmark.",
            "comparisonContext": {"baseline": "Immutable active probability parent", "unit": "log-loss difference"},
            "type": "horizontalBar",
            "dataset": "candidate_metric_deltas",
            "sourceId": "candidate_metric_deltas",
            "encodings": {
                "x": {"field": "display_candidate", "type": "nominal", "label": "Candidate"},
                "y": {"field": "delta_soft_log_loss_vs_active", "type": "quantitative", "label": "Δ log loss"},
                "tooltip": [
                    {"field": "soft_log_loss", "type": "quantitative", "label": "Soft log loss"},
                    {"field": "multiclass_brier", "type": "quantitative", "label": "Brier"},
                    {"field": "role", "type": "text", "label": "Role"},
                ],
            },
            "palette": {"kind": "semantic", "name": "proposed-vs-baseline"},
            "referenceLines": [{"axis": "y", "value": 0, "label": "Active", "color": "neutral", "lineStyle": "dashed"}],
            "layout": "full",
        },
        {
            "id": "candidate_brier_delta",
            "title": "Candidate multiclass Brier difference from active",
            "subtitle": "Candidate minus active; values below zero favor the candidate.",
            "showDescription": True,
            "intent": "comparison",
            "question": "Which registered probability architectures reduce multiclass Brier error?",
            "rationale": "A second aligned benchmark chart avoids combining different probability metrics on one axis.",
            "comparisonContext": {"baseline": "Immutable active probability parent", "unit": "Brier-score difference"},
            "type": "horizontalBar",
            "dataset": "candidate_metric_deltas",
            "sourceId": "candidate_metric_deltas",
            "encodings": {
                "x": {"field": "display_candidate", "type": "nominal", "label": "Candidate"},
                "y": {"field": "delta_brier_vs_active", "type": "quantitative", "label": "Δ Brier"},
            },
            "palette": {"kind": "semantic", "name": "proposed-vs-baseline"},
            "referenceLines": [{"axis": "y", "value": 0, "label": "Active", "color": "neutral", "lineStyle": "dashed"}],
            "layout": "full",
        },
        {
            "id": "conditional_control_chart",
            "title": "Conditional Low-versus-Intermediate soft log loss",
            "subtitle": "The ionomer-only binary-Gower control is noneligible and isolates binary reparameterization from polarity.",
            "showDescription": True,
            "intent": "comparison",
            "question": "Does the polarity coordinate add conditional predictive information beyond binary reparameterization?",
            "rationale": "A compact branch-level bar chart keeps the noneligible control visually distinct from the selector arms.",
            "comparisonContext": {
                "baseline": "C0 active conditional branch",
                "unit": "non-High-mass-weighted conditional soft log loss",
            },
            "type": "horizontalBar",
            "dataset": "conditional_branch_comparison",
            "sourceId": "conditional_branch_comparison",
            "encodings": {
                "x": {"field": "display_branch", "type": "nominal", "label": "Conditional branch"},
                "y": {
                    "field": "conditional_soft_log_loss",
                    "type": "quantitative",
                    "label": "Conditional soft log loss",
                },
                "tooltip": [
                    {"field": "control_role", "type": "text", "label": "Evidence role"},
                    {
                        "field": "delta_conditional_log_loss_vs_ionomer_control",
                        "type": "quantitative",
                        "label": "Δ vs ionomer-only control",
                    },
                    {"field": "n_records", "type": "quantitative", "label": "Records"},
                ],
            },
            "palette": {"kind": "semantic", "name": "proposed-vs-control"},
            "labels": {"values": "all"},
            "layout": "full",
        },
    ]
    for class_label, suffix in zip(CLASS_DISPLAY, ("low", "intermediate", "high"), strict=True):
        charts.append(
            {
                "id": f"calibration_{suffix}_chart",
                "title": f"{class_label} target mass and OOF probability",
                "subtitle": "Each point is one record; active and nested-selected share the same posterior target.",
                "showDescription": True,
                "intent": "relationship",
                "question": f"How closely do {class_label.lower()} probabilities track posterior target mass?",
                "rationale": "A record-grain scatter retains dispersion that calibration bins would hide at n=97.",
                "comparisonContext": {"grain": "literature record", "unit": "probability"},
                "type": "scatter",
                "dataset": f"calibration_{suffix}",
                "sourceId": f"calibration_{suffix}",
                "encodings": {
                    "x": {"field": "target_probability", "type": "quantitative", "label": "Posterior target mass"},
                    "y": {"field": "predicted_probability", "type": "quantitative", "label": "OOF probability"},
                    "color": {"field": "model", "type": "nominal", "label": "Model"},
                    "label": {"field": "record_id", "type": "text", "label": "Record"},
                    "tooltip": [
                        {"field": "record_id", "type": "text", "label": "Record"},
                        {"field": "absolute_error", "type": "quantitative", "label": "|p-q|"},
                    ],
                },
                "palette": {"kind": "semantic", "name": "actual-vs-forecast"},
                "legend": {"position": "bottom", "title": "Probability engine"},
                "layout": "full",
            }
        )
    for model, suffix in (
        ("Active policy-v2", "active"),
        ("Nested-selected + frozen High policy", "nested"),
    ):
        charts.append(
            {
                "id": f"confusion_{suffix}_chart",
                "title": f"{model} confusion counts",
                "subtitle": "Stacked predicted regions within each posterior-modal target region.",
                "showDescription": True,
                "intent": "composition",
                "question": f"How are true regions assigned by {model}?",
                "rationale": "Stacked counts preserve the confusion composition in the portable native chart contract.",
                "comparisonContext": {"denominator": "97 literature records", "grain": "record"},
                "type": "stackedBar",
                "dataset": f"confusion_{suffix}",
                "sourceId": f"confusion_{suffix}",
                "encodings": {
                    "x": {"field": "actual_class", "type": "nominal", "label": "Posterior-modal target"},
                    "y": {"field": "count", "type": "quantitative", "label": "Records"},
                    "color": {"field": "predicted_class", "type": "nominal", "label": "Predicted region"},
                },
                "palette": {"kind": "categorical", "name": "three-slope-regions"},
                "legend": {"position": "bottom", "title": "Predicted region"},
                "labels": {"values": "all"},
                "layout": "full",
            }
        )
    charts.extend(
        [
            {
                "id": "class_recall_chart",
                "title": "Class recall under the frozen High-alert policy",
                "subtitle": "Active policy-v2 versus nested-selected conditional probabilities.",
                "showDescription": True,
                "intent": "comparison",
                "question": "Which class-recall changes account for hard-decision performance?",
                "rationale": "Grouped class bars expose trade-offs hidden by aggregate accuracy.",
                "comparisonContext": {"denominator": "posterior-modal records in each class", "unit": "recall"},
                "type": "bar",
                "dataset": "class_recall",
                "sourceId": "class_recall",
                "encodings": {
                    "x": {"field": "class", "type": "nominal", "label": "Target region"},
                    "y": {"field": "recall", "type": "quantitative", "format": "percent", "label": "Recall"},
                    "color": {"field": "model", "type": "nominal", "label": "Decision model"},
                    "tooltip": [
                        {"field": "true_positive_count", "type": "quantitative", "label": "Correct"},
                        {"field": "actual_count", "type": "quantitative", "label": "Actual records"},
                    ],
                },
                "palette": {"kind": "semantic", "name": "actual-vs-forecast"},
                "legend": {"position": "bottom", "title": "Decision model"},
                "labels": {"values": "all"},
                "layout": "full",
            },
            {
                "id": "selection_stability_chart",
                "title": "Outer-split probability architecture selections",
                "subtitle": "Counts across genuine outer-training split selectors; six registered candidates only.",
                "showDescription": True,
                "intent": "comparison",
                "question": "How stable is architecture selection across connected-group outer splits?",
                "rationale": "Horizontal bars make concentration and zero-selection candidates immediately visible.",
                "comparisonContext": {"denominator": "outer splits", "unit": "selection count"},
                "type": "horizontalBar",
                "dataset": "selection_stability",
                "sourceId": "selection_stability",
                "encodings": {
                    "x": {"field": "display_candidate", "type": "nominal", "label": "Candidate"},
                    "y": {"field": "selection_count", "type": "quantitative", "label": "Outer splits selected"},
                    "tooltip": [
                        {"field": "selection_fraction", "type": "quantitative", "format": "percent", "label": "Selection fraction"},
                        {"field": "n_outer_splits", "type": "quantitative", "label": "Outer splits"},
                    ],
                },
                "palette": {"kind": "sequential", "name": "blue"},
                "labels": {"values": "all"},
                "layout": "full",
            },
        ]
    )

    tables = [
        {
            "id": "candidate_metrics_table",
            "title": "Registered candidate probability metrics",
            "subtitle": "Record-aggregated genuine OOF metrics; lower log loss and Brier are better.",
            "showDescription": True,
            "dataset": "candidate_metric_deltas",
            "sourceId": "candidate_metric_deltas",
            "density": "comfortable",
            "defaultSort": {"field": "soft_log_loss", "direction": "asc"},
            "columns": [
                {"field": "display_candidate", "label": "Candidate", "type": "text"},
                {"field": "role", "label": "Evidence role", "type": "text"},
                {"field": "soft_log_loss", "label": "Soft log loss", "format": "number", "type": "number"},
                {"field": "delta_soft_log_loss_vs_active", "label": "Δ log loss", "format": "number", "type": "number", "movement": True},
                {"field": "multiclass_brier", "label": "Brier", "format": "number", "type": "number"},
                {"field": "delta_brier_vs_active", "label": "Δ Brier", "format": "number", "type": "number", "movement": True},
            ],
            "layout": "full",
        },
        {
            "id": "conditional_control_table",
            "title": "Conditional-branch and ionomer-only control metrics",
            "subtitle": "The control is reported for attribution only and was excluded from the six-arm selector.",
            "showDescription": True,
            "dataset": "conditional_branch_comparison",
            "sourceId": "conditional_branch_comparison",
            "density": "comfortable",
            "defaultSort": {"field": "conditional_soft_log_loss", "direction": "asc"},
            "columns": [
                {"field": "display_branch", "label": "Branch", "type": "text"},
                {"field": "control_role", "label": "Evidence role", "type": "text"},
                {
                    "field": "conditional_soft_log_loss",
                    "label": "Conditional log loss",
                    "format": "number",
                    "type": "number",
                },
                {
                    "field": "conditional_brier",
                    "label": "Conditional Brier",
                    "format": "number",
                    "type": "number",
                },
                {
                    "field": "delta_conditional_log_loss_vs_ionomer_control",
                    "label": "Δ log loss vs control",
                    "format": "number",
                    "type": "number",
                    "movement": True,
                },
                {"field": "selection_eligible", "label": "Selector-eligible", "type": "text"},
            ],
            "layout": "full",
        },
        {
            "id": "decision_layer_summary_table",
            "title": "Primary decision comparator and dual-threshold sensitivity",
            "subtitle": "The sensitivity is strictly nested and remains separate from the frozen-High primary comparator; threshold values summarize outer-training selections.",
            "showDescription": True,
            "dataset": "decision_layer_summary",
            "sourceId": "decision_layer_summary",
            "density": "comfortable",
            "columns": [
                {"field": "decision_layer", "label": "Decision layer", "type": "text"},
                {"field": "evidence_role", "label": "Evidence role", "type": "text"},
                {"field": "modal_accuracy", "label": "Modal accuracy", "format": "percent", "type": "number"},
                {"field": "balanced_accuracy", "label": "Balanced accuracy", "format": "percent", "type": "number"},
                {"field": "macro_f1", "label": "Macro-F1", "format": "percent", "type": "number"},
                {"field": "modal_high_recall", "label": "High recall", "format": "percent", "type": "number"},
                {"field": "modal_high_false_positive_rate", "label": "High FPR", "format": "percent", "type": "number"},
                {"field": "high_threshold_median", "label": "Median High threshold", "format": "number", "type": "number"},
                {"field": "intermediate_threshold_median", "label": "Median Intermediate threshold", "format": "number", "type": "number"},
                {"field": "threshold_interpretation", "label": "Threshold interpretation", "type": "text"},
            ],
            "layout": "full",
        },
        {
            "id": "bootstrap_support_table",
            "title": "Exact bootstrap evidence used for the support declaration",
            "subtitle": "Only nested-selected minus H0C0 full soft log loss and frozen-primary-policy modal accuracy are eligible.",
            "showDescription": True,
            "dataset": "bootstrap_support_summary",
            "sourceId": "bootstrap_support_summary",
            "density": "comfortable",
            "columns": [
                {"field": "evidence_layer", "label": "Evidence layer", "type": "text"},
                {"field": "candidate_id", "label": "Candidate", "type": "text"},
                {"field": "comparator_id", "label": "Comparator", "type": "text"},
                {"field": "decision_policy", "label": "Decision policy", "type": "text"},
                {"field": "metric", "label": "Metric", "type": "text"},
                {"field": "observed_delta", "label": "Observed Δ", "format": "number", "type": "number"},
                {"field": "ci95_low", "label": "95% CI low", "format": "number", "type": "number"},
                {"field": "ci95_high", "label": "95% CI high", "format": "number", "type": "number"},
                {"field": "required_direction", "label": "Support condition", "type": "text"},
            ],
            "layout": "full",
        },
    ]

    blocks: list[dict[str, object]] = [
        {"id": "report_title", "type": "markdown", "body": f"# {title}"},
        {"id": "technical_summary", "type": "markdown", "body": narrative["summary"]},
        {
            "id": "headline_metric_strip",
            "type": "metric-strip",
            "cardIds": ["log_loss_card", "brier_card", "accuracy_card", "balanced_accuracy_card", "macro_f1_card"],
        },
        {"id": "bootstrap_support_table_block", "type": "table", "tableId": "bootstrap_support_table"},
        {"id": "probability_section", "type": "markdown", "body": narrative["probability"]},
        {"id": "log_loss_chart_block", "type": "chart", "chartId": "candidate_log_loss_delta"},
        {"id": "brier_chart_block", "type": "chart", "chartId": "candidate_brier_delta"},
        {"id": "candidate_table_block", "type": "table", "tableId": "candidate_metrics_table"},
        {"id": "conditional_control_chart_block", "type": "chart", "chartId": "conditional_control_chart"},
        {"id": "conditional_control_table_block", "type": "table", "tableId": "conditional_control_table"},
        {"id": "calibration_section", "type": "markdown", "body": narrative["calibration"]},
        {"id": "calibration_low_block", "type": "chart", "chartId": "calibration_low_chart"},
        {"id": "calibration_intermediate_block", "type": "chart", "chartId": "calibration_intermediate_chart"},
        {"id": "calibration_high_block", "type": "chart", "chartId": "calibration_high_chart"},
        {"id": "decision_section", "type": "markdown", "body": narrative["decisions"]},
        {"id": "confusion_active_block", "type": "chart", "chartId": "confusion_active_chart"},
        {"id": "confusion_nested_block", "type": "chart", "chartId": "confusion_nested_chart"},
        {"id": "class_recall_block", "type": "chart", "chartId": "class_recall_chart"},
        {"id": "sensitivity_section", "type": "markdown", "body": narrative["sensitivity"]},
        {"id": "decision_layer_summary_table_block", "type": "table", "tableId": "decision_layer_summary_table"},
        {"id": "selection_section", "type": "markdown", "body": narrative["selection"]},
        {"id": "selection_chart_block", "type": "chart", "chartId": "selection_stability_chart"},
        {"id": "scope_section", "type": "markdown", "body": narrative["scope"]},
        {"id": "method_section", "type": "markdown", "body": narrative["method"]},
        {"id": "limitations_section", "type": "markdown", "body": narrative["limitations"]},
        {"id": "next_steps_section", "type": "markdown", "body": narrative["next"]},
        {"id": "questions_section", "type": "markdown", "body": narrative["questions"]},
    ]
    artifact = {
        "surface": "report",
        "manifest": {
            "version": 1,
            "surface": "report",
            "title": title,
            "description": "Technical development report for the nested PRESTO accuracy search.",
            "generatedAt": generated_at,
            "cards": cards,
            "charts": charts,
            "tables": tables,
            "sources": manifest_sources,
            "blocks": blocks,
        },
        "snapshot": {
            "version": 1,
            "generatedAt": generated_at,
            "status": "ready",
            "datasets": datasets,
        },
        "sources": sources,
        "package_info": {
            "analysis": "presto_accuracy_development_v1",
            "evidence_role": "post_hoc_development_only",
        },
    }
    # Keep the canonical input at the run root.  All declared file sources are
    # then children such as report/data/*.csv; the portable builder rejects
    # parent-traversing or machine-local source paths by design.
    path = root / "artifact.json"
    path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def deliver_portable_report(
    artifact_path: str | Path,
    *,
    output_path: str | Path | None = None,
    plugin_root: str | Path = PLUGIN_ROOT,
) -> tuple[Path, dict[str, object]]:
    artifact = Path(artifact_path).resolve()
    output = Path(output_path).resolve() if output_path is not None else artifact.with_name("report.html")
    builder = Path(plugin_root).resolve() / "skills" / "build-report" / "scripts" / "deliver_portable_artifact.mjs"
    if not builder.is_file():
        raise ReportingInputError(f"Portable report builder is unavailable: {builder}")
    completed = subprocess.run(
        ["node", str(builder), "--input", str(artifact), "--output", str(output)],
        cwd=artifact.parent,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        message = (completed.stderr or completed.stdout).strip()
        raise ReportingInputError(f"Portable report delivery failed: {message[-4000:]}")
    stdout = completed.stdout.strip()
    try:
        receipt = json.loads(stdout)
    except json.JSONDecodeError:
        receipt = {"raw_stdout": stdout, "stages": {"verification": "unknown"}}
    receipt["portable_builder"] = {
        "absolute_path": str(builder),
        "sha256": _sha256_file(builder),
        "bytes": builder.stat().st_size,
    }
    receipt_path = output.parent / "portable_report_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if not output.is_file() or output.stat().st_size == 0:
        raise ReportingInputError("Portable builder returned success without a non-empty report.html")
    return output, receipt


def create_executed_companion_notebook(
    run_dir: str | Path,
    data: PreparedReportingData,
    *,
    timeout_seconds: int = 180,
) -> Path:
    try:
        import nbformat
        from nbclient import NotebookClient
    except ImportError as exc:  # pragma: no cover - environment-specific fallback
        raise ReportingInputError("nbformat and nbclient are required for the executed companion notebook") from exc

    root = Path(run_dir).resolve()
    notebook_dir = root / "notebooks"
    notebook_dir.mkdir(parents=True, exist_ok=True)
    notebook_path = notebook_dir / "presto_accuracy_development_v1_companion.ipynb"
    headline = data.headline_metrics.iloc[0]
    evaluated = bool(headline["acceptance_evaluated"])
    probability_status = (
        "met" if bool(headline["probability_acceptance"])
        else "did not meet" if evaluated
        else "was not evaluated in this smoke/structural run"
    )
    accuracy_status = (
        "met" if bool(headline["accuracy_acceptance"])
        else "did not meet" if evaluated
        else "was not evaluated in this smoke/structural run"
    )
    notebook = nbformat.v4.new_notebook(
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "analysis_id": "presto_accuracy_development_v1",
        }
    )
    notebook.cells = [
        nbformat.v4.new_markdown_cell("# PRESTO accuracy-development v1 — companion notebook"),
        nbformat.v4.new_markdown_cell(
            "## tl;dr\n\n"
            f"The nested-selected arm returned soft log loss **{float(headline['soft_log_loss']):.6f}**, "
            f"Brier **{float(headline['multiclass_brier']):.6f}**, and frozen-policy accuracy "
            f"**{int(headline['accuracy_count'])}/{int(headline['n_records'])}**. The probability criterion **{probability_status}** its threshold; "
            f"the hard-accuracy criterion **{accuracy_status}** its threshold. This notebook is a post-hoc development companion, not model promotion evidence."
        ),
        nbformat.v4.new_markdown_cell(
            "## Context & Methods\n\n"
            "The notebook reads only report-ready CSVs generated from saved connected-group outer-test predictions; the headline explicitly distinguishes full from smoke runs. "
            "Posterior draws remain target uncertainty within each record and are never expanded into extra ML rows.\n\n"
            "### Key Assumptions\n\n"
            "- The active probability and policy parent hashes were validated by the core runner.\n"
            "- The High alert is frozen for the primary hard-decision comparison.\n"
            "- Fixed-arm metrics are descriptive; only `nested_selected` represents split-wise architecture selection."
        ),
        nbformat.v4.new_code_cell(
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "from IPython.display import Image, display\n\n"
            "RUN_DIR = Path.cwd()\n"
            "REPORT_DATA = RUN_DIR / 'report' / 'data'\n"
            "FIGURES = RUN_DIR / 'figures'\n"
            "assert REPORT_DATA.is_dir() and FIGURES.is_dir()\n"
            "print(f'Run directory: {RUN_DIR}')"
        ),
        nbformat.v4.new_markdown_cell("## Data\n\n### 1. Load bounded reporting views"),
        nbformat.v4.new_code_cell(
            "candidate_metrics = pd.read_csv(REPORT_DATA / 'candidate_metric_deltas.csv')\n"
            "calibration = pd.read_csv(REPORT_DATA / 'calibration_record_class.csv')\n"
            "confusion = pd.read_csv(REPORT_DATA / 'confusion_counts.csv')\n"
            "class_recall = pd.read_csv(REPORT_DATA / 'class_recall.csv')\n"
            "selection = pd.read_csv(REPORT_DATA / 'selection_stability.csv')\n"
            "conditional = pd.read_csv(REPORT_DATA / 'conditional_branch_comparison.csv')\n"
            "decision_layers = pd.read_csv(REPORT_DATA / 'decision_layer_summary.csv')\n"
            "headline = pd.read_csv(REPORT_DATA / 'headline_metrics.csv')\n"
            "qa = {\n"
            "    'candidate_rows': len(candidate_metrics),\n"
            "    'calibration_records': calibration['record_id'].nunique(),\n"
            "    'calibration_classes': calibration['class'].nunique(),\n"
            "    'decision_models': confusion['model'].nunique(),\n"
            "    'outer_selections': int(selection['selection_count'].sum()),\n"
            "}\n"
            "display(pd.DataFrame([qa]))\n"
            "display(conditional[[\n"
            "    'display_branch', 'control_role', 'conditional_soft_log_loss',\n"
            "    'delta_conditional_log_loss_vs_ionomer_control'\n"
            "]])\n"
            "display(decision_layers)\n"
            "assert qa['calibration_classes'] == 3 and qa['decision_models'] == 2"
        ),
        nbformat.v4.new_markdown_cell(
            "## Results\n\n### 2. Compare registered probability candidates\n\n"
            "![Candidate probability-metric deltas](../figures/candidate_metric_deltas.png)"
        ),
        nbformat.v4.new_code_cell(
            "display(candidate_metrics[[\n"
            "    'display_candidate', 'role', 'soft_log_loss',\n"
            "    'delta_soft_log_loss_vs_active', 'multiclass_brier', 'delta_brier_vs_active'\n"
            "]].sort_values('soft_log_loss').reset_index(drop=True))\n"
            "display(Image(filename=str(FIGURES / 'candidate_metric_deltas.png'), width=950))"
        ),
        nbformat.v4.new_markdown_cell(
            "### 3. Inspect probability agreement and frozen-policy decisions\n\n"
            "![Three-class target versus OOF probability](../figures/three_class_target_vs_oof_probability.png)\n\n"
            "![Active versus nested confusion](../figures/active_vs_nested_confusion.png)"
        ),
        nbformat.v4.new_code_cell(
            "display(Image(filename=str(FIGURES / 'three_class_target_vs_oof_probability.png'), width=1050))\n"
            "display(Image(filename=str(FIGURES / 'active_vs_nested_confusion.png'), width=850))\n"
            "display(class_recall.sort_values(['class', 'model']).reset_index(drop=True))"
        ),
        nbformat.v4.new_markdown_cell(
            "### 4. Keep dual-threshold sensitivity separate from the primary comparator\n\n"
            "The table reports sensitivity metrics and the distribution of fold-specific thresholds. It does not contribute to the frozen-High primary comparison or its bootstrap declaration."
        ),
        nbformat.v4.new_code_cell(
            "display(decision_layers[[\n"
            "    'decision_layer', 'evidence_role', 'modal_accuracy', 'balanced_accuracy',\n"
            "    'macro_f1', 'modal_high_recall', 'modal_high_false_positive_rate',\n"
            "    'high_threshold_median', 'high_threshold_min', 'high_threshold_max',\n"
            "    'intermediate_threshold_median', 'intermediate_threshold_min',\n"
            "    'intermediate_threshold_max'\n"
            "]])\n"
            "assert (decision_layers.loc[\n"
            "    decision_layers['decision_layer'].eq('dual_threshold_sensitivity'), 'evidence_role'\n"
            "].str.contains('sensitivity', case=False)).all()"
        ),
        nbformat.v4.new_markdown_cell(
            "### 5. Audit architecture-selection stability\n\n"
            "![Outer-selection stability](../figures/outer_selection_stability.png)"
        ),
        nbformat.v4.new_code_cell(
            "display(selection[['candidate_id', 'selection_count', 'selection_fraction']])\n"
            "display(Image(filename=str(FIGURES / 'outer_selection_stability.png'), width=700))\n"
            "assert int(selection['selection_count'].sum()) == int(selection['n_outer_splits'].iloc[0])"
        ),
        nbformat.v4.new_markdown_cell(
            "## Takeaways\n\n"
            "- Probability quality and downstream hard accuracy are separate evaluation layers.\n"
            "- The frozen High alert makes Low/Intermediate reassignment the only source of primary decision changes.\n"
            "- Selection frequency is a stability diagnostic, not an extra performance sample.\n"
            "- Results remain post-hoc development evidence regardless of whether numerical thresholds are crossed."
        ),
    ]
    client = NotebookClient(
        notebook,
        timeout=timeout_seconds,
        kernel_name="python3",
        resources={"metadata": {"path": str(root)}},
        allow_errors=False,
    )
    execution_engine = "nbclient"
    try:
        executed = client.execute()
    except PermissionError:
        # Restricted CI/sandbox environments can forbid the localhost sockets
        # used by a Jupyter kernel.  Because this notebook is generated from
        # trusted, bounded cells, execute those cells sequentially in the
        # current interpreter and record stream outputs.  Assertions and any
        # other exception still fail the build.
        execution_engine = "in_process_restricted_environment_fallback"
        namespace: dict[str, object] = {"__name__": "__main__"}
        execution_count = 0
        original_directory = Path.cwd()
        try:
            os.chdir(root)
            for cell in notebook.cells:
                if cell.cell_type != "code":
                    continue
                execution_count += 1
                stdout = io.StringIO()
                stderr = io.StringIO()
                with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                    exec(
                        compile(cell.source, f"{notebook_path.name}:cell-{execution_count}", "exec"),
                        namespace,
                    )
                cell.execution_count = execution_count
                cell.outputs = []
                if stdout.getvalue():
                    cell.outputs.append(nbformat.v4.new_output("stream", name="stdout", text=stdout.getvalue()))
                if stderr.getvalue():
                    cell.outputs.append(nbformat.v4.new_output("stream", name="stderr", text=stderr.getvalue()))
        finally:
            os.chdir(original_directory)
        executed = notebook
    executed.metadata["execution_status"] = {
        "status": "passed",
        "executed_at": _utc_now(),
        "working_directory": ".",
        "engine": execution_engine,
    }
    nbformat.write(executed, notebook_path)
    if any(cell.cell_type == "code" and cell.execution_count is None for cell in executed.cells):
        raise ReportingInputError("Companion notebook contains an unexecuted code cell")
    return notebook_path


def _output_manifest(root: Path, outputs: Sequence[Path]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in sorted({Path(path).resolve() for path in outputs if Path(path).is_file()}):
        rows.append(
            {
                "path": path.relative_to(root).as_posix(),
                "sha256": _sha256_file(path),
                "bytes": path.stat().st_size,
            }
        )
    return rows


def build_accuracy_development_reporting(
    run_dir: str | Path,
    *,
    active_probability_parent: str | Path,
    active_policy_parent: str | Path,
    formats: Iterable[str] = ("png", "pdf"),
    dpi: int = 300,
    build_html: bool = True,
    execute_notebook: bool = True,
    plugin_root: str | Path = PLUGIN_ROOT,
) -> dict[str, object]:
    """Build all reporting artifacts from saved CSV outputs.

    The function is safe to call after the core runner finishes writing its
    analysis CSVs.  It writes only beneath ``run_dir/figures``,
    ``run_dir/report``, and ``run_dir/notebooks``.
    """

    root = Path(run_dir).resolve()
    if not root.is_dir():
        raise ReportingInputError(f"Run directory does not exist: {root}")
    inputs = discover_reporting_inputs(
        root,
        active_probability_parent=active_probability_parent,
        active_policy_parent=active_policy_parent,
    )
    data = prepare_reporting_data(inputs)
    report_data_paths = _write_reporting_data(root, data)
    chart_map, figure_paths = generate_publication_figures(
        root,
        data,
        inputs,
        formats=formats,
        dpi=dpi,
    )
    artifact_path = build_portable_artifact(root, data)
    html_path: Path | None = None
    receipt: dict[str, object] = {}
    if build_html:
        html_path, receipt = deliver_portable_report(
            artifact_path,
            output_path=root / "report" / "technical_report.html",
            plugin_root=plugin_root,
        )
    notebook_path = (
        create_executed_companion_notebook(root, data)
        if execute_notebook
        else None
    )

    input_hashes_path = root / "figures" / "figure_input_hashes.csv"
    chart_map_path = root / "figures" / "chart_map.csv"
    outputs: list[Path] = [
        *figure_paths,
        *report_data_paths.values(),
        input_hashes_path,
        chart_map_path,
        artifact_path,
    ]
    if html_path is not None:
        outputs.extend([html_path, html_path.parent / "portable_report_receipt.json"])
    if notebook_path is not None:
        outputs.append(notebook_path)
    headline = json.loads(data.headline_metrics.to_json(orient="records"))[0]
    builder_path = (
        Path(plugin_root).resolve()
        / "skills"
        / "build-report"
        / "scripts"
        / "deliver_portable_artifact.mjs"
    )
    builder_provenance = {
        "absolute_path": str(builder_path),
        "sha256": _sha256_file(builder_path) if builder_path.is_file() else None,
        "bytes": builder_path.stat().st_size if builder_path.is_file() else None,
    }
    qa = {
        "analysis_id": "presto_accuracy_development_v1",
        "generated_at": _utc_now(),
        "report_delivery_mode": "html" if build_html else "artifact_json_only",
        "technical_audience": True,
        "post_hoc_development_only": True,
        "n_publication_figures": len({path.stem for path in figure_paths}),
        "figure_formats": sorted({path.suffix.lstrip(".") for path in figure_paths}),
        "dpi": int(dpi),
        "chart_map_rows": int(len(chart_map)),
        "notebook_execution": "passed" if notebook_path is not None else "not_requested",
        "portable_report_verification": receipt.get("stages", {}).get("verification") if receipt else None,
        "portable_builder": builder_provenance,
        "headline_metrics": headline,
        "inputs": _source_hash_table(inputs).to_dict(orient="records"),
        "outputs": _output_manifest(root, outputs),
    }
    qa_path = root / "report" / "reporting_qa.json"
    qa_path.write_text(json.dumps(qa, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return qa


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Rebuild PRESTO accuracy-development v1 figures and report")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--active-probability-parent", required=True, type=Path)
    parser.add_argument("--active-policy-parent", required=True, type=Path)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--no-html", action="store_true")
    parser.add_argument("--no-notebook", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    result = build_accuracy_development_reporting(
        args.run_dir,
        active_probability_parent=args.active_probability_parent,
        active_policy_parent=args.active_policy_parent,
        dpi=args.dpi,
        build_html=not args.no_html,
        execute_notebook=not args.no_notebook,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "PreparedReportingData",
    "ReportingInputError",
    "ReportingInputs",
    "SourceFile",
    "build_accuracy_development_reporting",
    "build_portable_artifact",
    "create_executed_companion_notebook",
    "deliver_portable_report",
    "discover_reporting_inputs",
    "generate_publication_figures",
    "prepare_reporting_data",
]
