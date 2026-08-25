"""Final post-hoc PRESTO panel-d action-layer development experiment.

This runner does not fit or recalibrate a probability model.  It freezes the
active H0C0 probability vectors and policy-v2 High action, then asks whether a
small, inner-OOF-selected blend of the inherited H0C0 and development H0C2
Low/Intermediate margins changes downstream record-level accuracy.  The run is
development evidence on a closed data set and can never update the active
model.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import shutil
from typing import Any

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
import yaml

from .posterior_cardinal_contiguous_threeclass import (
    CLASS_LABELS,
    P_COLUMNS,
    Q_COLUMNS,
)
from .posterior_cardinal_contiguous_threeclass_presto_gate import (
    PRESTO_HYBRID_MODEL,
    _decision_metrics,
    _fold_equal_weights,
)
from .posterior_cardinal_contiguous_threeclass_presto_policy_v2 import (
    PRIMARY_POLICY as ACTIVE_PRIMARY_POLICY,
)
from .posterior_cardinal_inference import paired_connected_group_bootstrap
from .provenance import (
    artifact_manifest,
    environment_manifest,
    inventory_files,
    sha256_file,
    tree_sha256,
    verify_artifact_manifest,
    write_json,
)


CONTRACT_ID = "posterior_cardinal_presto_panel_d_action_development_v1"
CONTRACT_FILENAME = f"{CONTRACT_ID}.yaml"
CONTRACT_SHA256 = (
    "21be5a56bcb42515b9dbf36fe6d704ad5451f430858afd96571a63a64a9b3a2a"
)
STAGE_NAME = "posterior-cardinal-presto-panel-d-action-development-v1"

ALPHA_GRID: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15)
ALPHA_MODELS: Mapping[float, str] = {
    0.0: "alpha_0_active_action",
    0.05: "alpha_0_05_fixed_sensitivity",
    0.10: "alpha_0_10_fixed_sensitivity",
    0.15: "alpha_0_15_fixed_sensitivity",
}
BASELINE_MODEL = ALPHA_MODELS[0.0]
NESTED_MODEL = "nested_selected_alpha_action"
ACTION_MODELS: tuple[str, ...] = (*ALPHA_MODELS.values(), NESTED_MODEL)

TOLERANCE = 1.0e-12
BOOTSTRAP_REPETITIONS = 2000
SMOKE_BOOTSTRAP_REPETITIONS = 100
BOOTSTRAP_SEED = 20260821

BASELINE_CORRECT_COUNT = 72
PASS_CORRECT_COUNT = 73
PASS_ACCURACY = 73.0 / 97.0
BASELINE_BALANCED_ACCURACY = 0.5777083333333334
BASELINE_MACRO_F1 = 0.6025132275132276
BASELINE_INTERMEDIATE_RECALL = 0.28
BASELINE_EXPECTED_ACCURACY = 0.7061288659793815
BASELINE_HIGH_ALERT_COUNT = 6

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPOSITORY_ROOT = PROJECT_ROOT.parent
DEFAULT_CONTRACT_PATH = PROJECT_ROOT / "config" / "contracts" / CONTRACT_FILENAME


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _resolve_path(value: str | Path, *, base: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def load_contract(
    path: str | Path = DEFAULT_CONTRACT_PATH,
) -> tuple[dict[str, Any], Path, str]:
    """Load and validate the pre-run-frozen action-development contract."""

    contract_path = _resolve_path(path, base=REPOSITORY_ROOT)
    if contract_path.name != CONTRACT_FILENAME:
        raise ValueError(f"Contract must be named {CONTRACT_FILENAME}")
    if not contract_path.is_file():
        raise FileNotFoundError(contract_path)
    digest = sha256_file(contract_path)
    if digest != CONTRACT_SHA256:
        raise ValueError(
            "Panel-d action contract hash mismatch: "
            f"expected={CONTRACT_SHA256}, actual={digest}"
        )
    loaded = yaml.safe_load(contract_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise TypeError("Panel-d action contract must be a mapping")
    contract = dict(loaded)
    if (
        contract.get("contract_id") != CONTRACT_ID
        or contract.get("stage") != STAGE_NAME
        or contract.get("status")
        != "final_posthoc_panel_d_accuracy_action_development_frozen_before_run"
    ):
        raise ValueError("Panel-d action contract identity changed")
    scope = dict(contract.get("scientific_scope", {}))
    if (
        int(scope.get("expected_records", -1)) != 97
        or int(scope.get("expected_connected_groups", -1)) != 80
        or scope.get("may_replace_active_model") is not False
        or scope.get("independent_confirmation") is not False
    ):
        raise ValueError("Panel-d action scientific scope changed")
    action = dict(contract.get("conditional_action_development", {}))
    if tuple(float(value) for value in action.get("alpha_grid", ())) != ALPHA_GRID:
        raise ValueError("Panel-d action alpha grid changed")
    if action.get("alpha_zero_must_exactly_reproduce_active_policy") is not True:
        raise ValueError("Panel-d action baseline parity requirement changed")
    selection = dict(contract.get("inner_alpha_selection", {}))
    guardrails = dict(selection.get("eligibility_guardrails_relative_to_alpha_zero", {}))
    if (
        selection.get("primary") != "fold_equal_posterior_expected_hard_accuracy"
        or guardrails.get("fold_equal_soft_balanced_accuracy_at_or_above_alpha_zero")
        is not True
        or guardrails.get("fold_equal_soft_intermediate_recall_at_or_above_alpha_zero")
        is not True
        or not np.isclose(
            float(guardrails.get("comparison_tolerance", np.nan)),
            TOLERANCE,
            atol=0,
            rtol=0,
        )
    ):
        raise ValueError("Panel-d action inner selection rules changed")
    stopping = dict(contract.get("stopping_rules", {}))
    if stopping.get("disposition", {}).get(
        "further_threshold_feature_or_model_search_on_same_97_records"
    ) != "forbidden":
        raise ValueError("Panel-d action stopping boundary changed")
    return contract, contract_path, digest


def _assert_fresh_disjoint_destination(
    destination: Path,
    parents: Sequence[Path],
) -> None:
    output = destination.resolve()
    for parent in parents:
        resolved_parent = parent.resolve()
        if (
            output == resolved_parent
            or resolved_parent in output.parents
            or output in resolved_parent.parents
        ):
            raise ValueError("Output must be disjoint from every immutable parent")
    if output.exists():
        raise FileExistsError(f"Output must be new and absent: {output}")


def _verify_parent(
    parent: Path,
    settings: Mapping[str, Any],
    *,
    name: str,
) -> dict[str, Any]:
    if not parent.is_dir():
        raise FileNotFoundError(f"Immutable {name} parent is missing: {parent}")
    verification = verify_artifact_manifest(parent)
    if verification["status"] != "pass":
        raise RuntimeError(f"Immutable {name} parent manifest failed: {verification}")
    expected_tree = str(settings["expected_artifact_tree_sha256"])
    if verification["actual_tree_sha256"] != expected_tree:
        raise RuntimeError(
            f"Immutable {name} parent tree changed: expected={expected_tree}, "
            f"actual={verification['actual_tree_sha256']}"
        )
    files: list[dict[str, Any]] = []
    for relative, expected_hash in dict(settings["required_files"]).items():
        source = parent / str(relative)
        if not source.is_file():
            raise FileNotFoundError(f"Missing immutable {name} file: {relative}")
        actual = sha256_file(source)
        if actual != str(expected_hash):
            raise RuntimeError(
                f"Immutable {name} file changed: {relative}; "
                f"expected={expected_hash}, actual={actual}"
            )
        files.append(
            {
                "path": str(relative),
                "sha256": actual,
                "size_bytes": int(source.stat().st_size),
            }
        )
    return {
        "status": "pass",
        "parent_name": name,
        "parent_run": str(parent),
        "artifact_manifest_verification": verification,
        "required_files": files,
    }


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, dtype={"record_id": "string"})
    if "record_id" in frame:
        frame["record_id"] = frame["record_id"].astype(str)
    if "cv_group_id" in frame:
        frame["cv_group_id"] = frame["cv_group_id"].astype(str)
    return frame


def _assert_soft_targets(frame: pd.DataFrame, *, name: str) -> None:
    missing = sorted(set(Q_COLUMNS) - set(frame.columns))
    if missing:
        raise KeyError(f"{name} is missing soft targets: {missing}")
    q = frame.loc[:, Q_COLUMNS].to_numpy(float)
    if (
        not np.isfinite(q).all()
        or np.any(q < 0)
        or not np.allclose(q.sum(axis=1), 1.0, atol=1.0e-12, rtol=0)
    ):
        raise ValueError(f"{name} contains invalid three-class soft targets")


def _weighted_soft_action_metrics(
    q: np.ndarray,
    decision: np.ndarray,
    weights: np.ndarray,
) -> dict[str, float]:
    target = np.asarray(q, dtype=float)
    predicted = np.asarray(decision, dtype=int)
    weight = np.asarray(weights, dtype=float)
    if target.ndim != 2 or target.shape[1] != 3:
        raise ValueError("Expected N x 3 soft targets")
    if predicted.shape != (len(target),) or weight.shape != (len(target),):
        raise ValueError("Decision/weight vectors do not align")
    if np.any((predicted < 0) | (predicted > 2)):
        raise ValueError("Decision indices must be in {0,1,2}")
    if not np.isfinite(weight).all() or np.any(weight < 0) or weight.sum() <= 0:
        raise ValueError("Weights must be finite, nonnegative, and nonempty")
    weight = weight / weight.sum()
    positions = np.arange(len(target))
    expected_accuracy = float(np.sum(weight * target[positions, predicted]))
    recalls: list[float] = []
    for class_index in range(3):
        denominator = float(np.sum(weight * target[:, class_index]))
        numerator = float(
            np.sum(
                weight
                * target[:, class_index]
                * (predicted == class_index).astype(float)
            )
        )
        recalls.append(numerator / denominator if denominator > 0 else np.nan)
    return {
        "posterior_expected_hard_accuracy": expected_accuracy,
        "soft_low_recall": float(recalls[0]),
        "soft_intermediate_recall": float(recalls[1]),
        "soft_high_recall": float(recalls[2]),
        "soft_balanced_accuracy": float(np.nanmean(recalls)),
    }


def blend_conditional_margin(
    c0_margin: Any,
    c2_margin: Any,
    alpha: float,
) -> np.ndarray:
    """Return the frozen-grid convex blend of two aligned action margins."""

    value = float(alpha)
    if not np.isfinite(value) or value not in ALPHA_GRID:
        raise ValueError(f"alpha must be one of {ALPHA_GRID}")
    c0 = np.asarray(c0_margin, dtype=float)
    c2 = np.asarray(c2_margin, dtype=float)
    if c0.shape != c2.shape:
        raise ValueError("C0 and C2 margins do not align")
    if not np.isfinite(c0).all() or not np.isfinite(c2).all():
        raise ValueError("C0/C2 margins must be finite")
    if value == 0.0:
        return c0.copy()
    return (1.0 - value) * c0 + value * c2


def select_alpha(
    inner_oof: pd.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Select alpha without reading modal labels or any outer-test outcome."""

    leaked = sorted(
        column
        for column in inner_oof.columns
        if (
            "modal" in str(column).lower()
            or "hard_label" in str(column).lower()
            or (
                str(column).lower().startswith("outer_")
                and column != "outer_test_used_for_selection"
            )
        )
    )
    if leaked:
        raise ValueError(f"Alpha selector received forbidden hard fields: {leaked}")
    if (
        "outer_test_used_for_selection" in inner_oof
        and inner_oof["outer_test_used_for_selection"].astype(bool).any()
    ):
        raise ValueError("Alpha selector received an outer-test-selected row")
    required = {
        "alpha",
        "high_margin",
        "blended_margin",
        *Q_COLUMNS,
    }
    missing = sorted(required - set(inner_oof.columns))
    if missing:
        raise KeyError(f"Inner alpha rows are missing columns: {missing}")
    rows = inner_oof.copy()
    _assert_soft_targets(rows, name="inner alpha rows")
    observed = tuple(sorted(float(value) for value in rows["alpha"].unique()))
    if observed != ALPHA_GRID:
        raise ValueError(f"Inner alpha rows must cover frozen grid {ALPHA_GRID}")

    metrics: list[dict[str, Any]] = []
    for alpha in ALPHA_GRID:
        frame = rows.loc[np.isclose(rows["alpha"], alpha, atol=0, rtol=0)].copy()
        if frame.empty:
            raise ValueError(f"No inner rows for alpha={alpha}")
        if "inner_fold" in frame:
            weights = _fold_equal_weights(frame["inner_fold"].to_numpy(int))
        else:
            weights = np.full(len(frame), 1.0 / float(len(frame)))
        high = frame["high_margin"].to_numpy(float) >= 0.0
        intermediate = frame["blended_margin"].to_numpy(float) > 0.0
        decision = np.where(high, 2, np.where(intermediate, 1, 0)).astype(int)
        metric = _weighted_soft_action_metrics(
            frame.loc[:, Q_COLUMNS].to_numpy(float), decision, weights
        )
        metrics.append(
            {
                "alpha": float(alpha),
                "n_inner_rows": int(len(frame)),
                "n_inner_folds": int(frame["inner_fold"].nunique())
                if "inner_fold" in frame
                else 1,
                "predicted_high_count": int(high.sum()),
                "predicted_intermediate_count": int((decision == 1).sum()),
                **metric,
            }
        )
    grid = pd.DataFrame(metrics).sort_values("alpha").reset_index(drop=True)
    baseline = grid.loc[np.isclose(grid["alpha"], 0.0, atol=0, rtol=0)].iloc[0]
    grid["passes_soft_balanced_accuracy_guardrail"] = (
        grid["soft_balanced_accuracy"]
        >= float(baseline["soft_balanced_accuracy"]) - TOLERANCE
    )
    grid["passes_soft_intermediate_recall_guardrail"] = (
        grid["soft_intermediate_recall"]
        >= float(baseline["soft_intermediate_recall"]) - TOLERANCE
    )
    grid["eligible"] = (
        grid["passes_soft_balanced_accuracy_guardrail"]
        & grid["passes_soft_intermediate_recall_guardrail"]
    )
    if not bool(grid.loc[np.isclose(grid["alpha"], 0.0), "eligible"].iloc[0]):
        raise AssertionError("Alpha zero must always be eligible")

    pool = grid.loc[grid["eligible"]].copy()
    for column in (
        "posterior_expected_hard_accuracy",
        "soft_balanced_accuracy",
        "soft_intermediate_recall",
    ):
        best = float(pool[column].max())
        pool = pool.loc[pool[column] >= best - TOLERANCE].copy()
    selected_alpha = float(pool["alpha"].min())
    grid["selected"] = np.isclose(
        grid["alpha"].to_numpy(float), selected_alpha, atol=0, rtol=0
    )
    selected_row = grid.loc[grid["selected"]].iloc[0].to_dict()
    return _jsonable(selected_row), grid


def aggregate_action_rows(action_rows: pd.DataFrame) -> pd.DataFrame:
    """Mean-margin record aggregation with the exact active tie semantics."""

    rows = action_rows.copy()
    model_column = (
        "action_model"
        if "action_model" in rows
        else "candidate_id"
        if "candidate_id" in rows
        else None
    )
    if model_column is None:
        model_column = "action_model"
        rows[model_column] = "single_action"
    required = {
        model_column,
        "record_id",
        "cv_group_id",
        "high_margin",
        "blended_margin",
        *Q_COLUMNS,
    }
    missing = sorted(required - set(rows.columns))
    if missing:
        raise KeyError(f"Outer action rows are missing columns: {missing}")
    # The action itself is deliberately target blind.  Soft targets are only
    # carried through for later descriptive scoring, so they are not consulted
    # or validated while constructing the decision.
    value_columns = [*Q_COLUMNS, "high_margin", "blended_margin"]
    for column in P_COLUMNS:
        if column in rows:
            value_columns.append(column)
    for column in ("alpha", "selected_high_threshold", "high_score"):
        if column in rows:
            value_columns.append(column)
    aggregation = (
        rows.groupby(
            [model_column, "record_id", "cv_group_id"],
            as_index=False,
            sort=True,
        )[value_columns]
        .mean()
    )
    counts = (
        rows.groupby([model_column, "record_id", "cv_group_id"], sort=True)
        .size()
        .rename("n_repeated_oof")
        .reset_index()
    )
    aggregation = aggregation.merge(
        counts,
        on=[model_column, "record_id", "cv_group_id"],
        how="left",
        validate="one_to_one",
    )
    high = aggregation["high_margin"].to_numpy(float) >= 0.0
    intermediate = aggregation["blended_margin"].to_numpy(float) > 0.0
    decision = np.where(high, 2, np.where(intermediate, 1, 0)).astype(int)
    aggregation["predicted_class_index"] = decision
    aggregation["predicted_class"] = [CLASS_LABELS[value] for value in decision]
    aggregation["predicted_high"] = high
    aggregation["record_aggregation_rule"] = (
        "high_if_mean_inherited_raw_margin_nonnegative_then_"
        "intermediate_if_mean_blended_full_probability_margin_strictly_positive"
    )
    if model_column != "action_model":
        aggregation = aggregation.rename(columns={model_column: "action_model"})
    return aggregation


def _metric_row(frame: pd.DataFrame) -> dict[str, Any]:
    q = frame.loc[:, Q_COLUMNS].to_numpy(float)
    decision = frame["predicted_class_index"].to_numpy(int)
    metrics = dict(_decision_metrics(q, decision))
    modal = np.argmax(q, axis=1)
    metrics["posterior_modal_correct_count"] = int(np.sum(modal == decision))
    metrics["posterior_modal_accuracy"] = float(metrics["modal_accuracy"])
    for index, name in enumerate(("low", "intermediate", "high")):
        denominator = int(np.sum(modal == index))
        numerator = int(np.sum((modal == index) & (decision == index)))
        metrics[f"posterior_modal_{name}_recall"] = (
            float(numerator / denominator) if denominator else np.nan
        )
    return metrics


def _action_metric_tables(
    action_rows: pd.DataFrame,
    aggregated: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    aggregate_rows: list[dict[str, Any]] = []
    for model, frame in aggregated.groupby("action_model", sort=True):
        aggregate_rows.append({"action_model": str(model), **_metric_row(frame)})
    repeat_rows: list[dict[str, Any]] = []
    for (model, repeat), frame in action_rows.groupby(
        ["action_model", "repeat"], sort=True
    ):
        repeat_rows.append(
            {"action_model": str(model), "repeat": int(repeat), **_metric_row(frame)}
        )
    split_rows: list[dict[str, Any]] = []
    for (model, repeat, fold), frame in action_rows.groupby(
        ["action_model", "repeat", "fold"], sort=True
    ):
        split_rows.append(
            {
                "action_model": str(model),
                "repeat": int(repeat),
                "fold": int(fold),
                **_metric_row(frame),
            }
        )
    return {
        "action_aggregate_metrics": pd.DataFrame(aggregate_rows),
        "action_repeat_metrics": pd.DataFrame(repeat_rows),
        "action_split_metrics": pd.DataFrame(split_rows),
    }


def _metric_value(metrics: Mapping[str, Any], *names: str) -> Any:
    for name in names:
        if name in metrics:
            return metrics[name]
    raise KeyError(f"None of the metric aliases are present: {names}")


def evaluate_stop_rules(
    metrics: Mapping[str, Any] | pd.Series | pd.DataFrame,
    bootstrap: Mapping[str, Any] | pd.Series | pd.DataFrame,
) -> dict[str, Any]:
    """Apply the frozen numerical and bootstrap stop rules."""

    if isinstance(metrics, pd.DataFrame):
        if len(metrics) != 1:
            raise ValueError("Stop-rule metrics must contain exactly one row")
        metric_map: Mapping[str, Any] = metrics.iloc[0].to_dict()
    elif isinstance(metrics, pd.Series):
        metric_map = metrics.to_dict()
    else:
        metric_map = metrics
    if isinstance(bootstrap, pd.DataFrame):
        selected = bootstrap
        if "metric" in selected:
            selected = selected.loc[
                selected["metric"].astype(str)
                == "delta_posterior_modal_accuracy"
            ]
        if len(selected) != 1:
            raise ValueError("Bootstrap summary must identify one accuracy row")
        bootstrap_map: Mapping[str, Any] = selected.iloc[0].to_dict()
    elif isinstance(bootstrap, pd.Series):
        bootstrap_map = bootstrap.to_dict()
    else:
        bootstrap_map = bootstrap

    checks = {
        "n_records_exact_97": int(_metric_value(metric_map, "n_records")) == 97,
        "correct_count_at_or_above_73": int(
            _metric_value(
                metric_map,
                "posterior_modal_correct_count",
                "modal_correct_count",
            )
        )
        >= PASS_CORRECT_COUNT,
        "accuracy_at_or_above_73_over_97": float(
            _metric_value(metric_map, "posterior_modal_accuracy", "modal_accuracy")
        )
        >= PASS_ACCURACY - TOLERANCE,
        "balanced_accuracy_not_below_active": float(
            _metric_value(
                metric_map,
                "balanced_accuracy",
                "posterior_modal_balanced_accuracy",
            )
        )
        >= BASELINE_BALANCED_ACCURACY - TOLERANCE,
        "macro_f1_not_below_active": float(
            _metric_value(metric_map, "macro_f1", "posterior_modal_macro_f1")
        )
        >= BASELINE_MACRO_F1 - TOLERANCE,
        "intermediate_recall_not_below_active": float(
            _metric_value(
                metric_map,
                "posterior_modal_intermediate_recall",
                "modal_intermediate_recall",
            )
        )
        >= BASELINE_INTERMEDIATE_RECALL - TOLERANCE,
        "posterior_expected_accuracy_not_below_active": float(
            _metric_value(metric_map, "posterior_expected_hard_accuracy")
        )
        >= BASELINE_EXPECTED_ACCURACY - TOLERANCE,
        "high_alert_count_exact": int(
            _metric_value(
                metric_map, "predicted_high_count", "record_high_alert_count"
            )
        )
        == BASELINE_HIGH_ALERT_COUNT,
        "active_high_decisions_exact": bool(
            metric_map.get(
                "active_high_decisions_exact",
                metric_map.get("active_high_decisions_exact_rowwise", False),
            )
        ),
        "active_high_metrics_exact": bool(
            metric_map.get("active_high_metrics_exact", False)
        ),
        "active_probability_vectors_exact": bool(
            metric_map.get("active_probability_vectors_exact", False)
        ),
        "active_probability_metrics_exact": bool(
            metric_map.get("active_probability_metrics_exact", False)
        ),
    }
    numerical_pass = bool(all(checks.values()))
    ci_low = float(
        _metric_value(
            bootstrap_map,
            "ci95_low",
            "delta_posterior_modal_accuracy_ci95_low",
        )
    )
    bootstrap_ci_pass = bool(ci_low > 0.0)
    bootstrap_supported = bool(numerical_pass and bootstrap_ci_pass)
    if not numerical_pass:
        disposition = "stop_and_retain_active"
    elif not bootstrap_supported:
        disposition = "weak_posthoc_signal_no_active_update"
    else:
        disposition = "development_candidate_requires_independent_validation"
    return {
        "evaluated": True,
        "numerical_checks": checks,
        "numerical_pass": numerical_pass,
        "bootstrap_accuracy_ci95_low": ci_low,
        "bootstrap_ci_pass": bootstrap_ci_pass,
        "bootstrap_supported": bootstrap_supported,
        "bootstrap_supported_development_gain": bootstrap_supported,
        "disposition": disposition,
        "active_model_update_allowed": False,
        "further_same_97_search_allowed": False,
        "stop_same_97_search": True,
    }


def _load_sources(
    probability_parent: Path,
    policy_parent: Path,
    development_parent: Path,
) -> dict[str, pd.DataFrame]:
    sources = {
        "records": _read_csv(probability_parent / "inputs" / "records.csv"),
        "outer_manifest": _read_csv(
            probability_parent / "folds" / "outer_split_manifest.csv"
        ),
        "inner_manifest": _read_csv(
            probability_parent / "folds" / "inner_split_manifest.csv"
        ),
        "active_probability_oof": _read_csv(
            probability_parent / "analyses" / "oof_probabilities.csv"
        ),
        "active_inner_high": _read_csv(
            policy_parent / "inputs" / "parent_presto_inner_oof_candidates.csv"
        ),
        "active_policy_selections": _read_csv(
            policy_parent / "analyses" / "outer_selections.csv"
        ),
        "active_policy_oof": _read_csv(
            policy_parent / "analyses" / "policy_oof_decisions.csv"
        ),
        "active_policy_aggregated": _read_csv(
            policy_parent / "analyses" / "policy_record_aggregated.csv"
        ),
        "development_inner": _read_csv(
            development_parent / "analyses" / "inner_candidate_oof.csv"
        ),
        "development_oof": _read_csv(
            development_parent / "analyses" / "oof_probabilities.csv"
        ),
        "development_selections": _read_csv(
            development_parent / "analyses" / "outer_selections.csv"
        ),
    }
    records = sources["records"]
    if len(records) != 97 or records["record_id"].nunique() != 97:
        raise ValueError("Expected exactly 97 records")
    if records["cv_group_id"].nunique() != 80:
        raise ValueError("Expected exactly 80 connected groups")
    if len(sources["outer_manifest"]) != 970:
        raise ValueError("Expected 970 outer-manifest rows")
    if len(sources["inner_manifest"]) != 3880:
        raise ValueError("Expected 3880 inner-manifest rows")
    for name in (
        "active_probability_oof",
        "active_policy_oof",
        "development_inner",
        "development_oof",
    ):
        frame = sources[name]
        if "outer_test_used_for_selection" in frame and frame[
            "outer_test_used_for_selection"
        ].astype(bool).any():
            raise AssertionError(f"{name} claims outer-test selection")
    return sources


def _inner_split_rows(
    repeat: int,
    fold: int,
    *,
    development_inner: pd.DataFrame,
    active_inner_high: pd.DataFrame,
    policy_selections: pd.DataFrame,
) -> dict[str, Any]:
    keys = ["repeat", "fold", "inner_fold", "record_id", "cv_group_id"]
    split = development_inner.loc[
        (development_inner["repeat"] == repeat)
        & (development_inner["fold"] == fold)
        & development_inner["candidate_id"].isin(["H0C0", "H0C2"])
    ].copy()
    c0 = split.loc[split["candidate_id"] == "H0C0"].copy()
    c2 = split.loc[split["candidate_id"] == "H0C2"].copy()
    expected = len(c0)
    if expected == 0 or len(c2) != expected:
        raise ValueError(f"Incomplete H0C0/H0C2 inner rows for {repeat}/{fold}")
    c0 = c0.loc[:, [*keys, *Q_COLUMNS, *P_COLUMNS]].rename(
        columns={column: f"{column}_C0" for column in P_COLUMNS}
    )
    c2 = c2.loc[:, [*keys, *Q_COLUMNS, *P_COLUMNS]].rename(
        columns={
            **{column: f"{column}_C2" for column in P_COLUMNS},
            **{column: f"{column}_C2_target" for column in Q_COLUMNS},
        }
    )
    merged = c0.merge(c2, on=keys, how="inner", validate="one_to_one")
    for column in Q_COLUMNS:
        error = np.max(
            np.abs(
                merged[column].to_numpy(float)
                - merged[f"{column}_C2_target"].to_numpy(float)
            )
        )
        if error > TOLERANCE:
            raise AssertionError("C0/C2 inner soft targets differ")
        merged = merged.drop(columns=f"{column}_C2_target")
    high_error = np.max(
        np.abs(
            merged["p_high_off_C0"].to_numpy(float)
            - merged["p_high_off_C2"].to_numpy(float)
        )
    )
    if high_error > TOLERANCE:
        raise AssertionError("H0C0/H0C2 inner High probabilities differ")

    selection = policy_selections.loc[
        (policy_selections["repeat"] == repeat)
        & (policy_selections["fold"] == fold)
    ]
    if len(selection) != 1:
        raise ValueError(f"Expected one active policy selection for {repeat}/{fold}")
    selected_penalty = float(selection["selected_policy_penalty"].iloc[0])
    selected_threshold = float(selection["selected_high_threshold"].iloc[0])
    high = active_inner_high.loc[
        (active_inner_high["repeat"] == repeat)
        & (active_inner_high["fold"] == fold)
        & np.isclose(
            active_inner_high["penalty"].to_numpy(float),
            selected_penalty,
            atol=1.0e-15,
            rtol=0,
        )
    ].copy()
    high = high.loc[:, [*keys, "p_high_off"]].rename(
        columns={"p_high_off": "active_inner_high_score"}
    )
    merged = merged.merge(high, on=keys, how="inner", validate="one_to_one")
    if len(merged) != expected:
        raise AssertionError("Reconstructed inner High score has incomplete coverage")
    merged["selected_policy_penalty"] = selected_penalty
    merged["selected_high_threshold"] = selected_threshold
    merged["high_margin"] = (
        merged["active_inner_high_score"] - selected_threshold
    )
    merged["C0_margin"] = merged["p_120_side_C0"] - merged["p_low_60_side_C0"]
    merged["C2_margin"] = merged["p_120_side_C2"] - merged["p_low_60_side_C2"]

    alpha_rows: list[pd.DataFrame] = []
    for alpha in ALPHA_GRID:
        frame = merged.copy()
        frame["alpha"] = float(alpha)
        frame["blended_margin"] = blend_conditional_margin(
            frame["C0_margin"].to_numpy(float),
            frame["C2_margin"].to_numpy(float),
            alpha,
        )
        high_mask = frame["high_margin"].to_numpy(float) >= 0.0
        intermediate = frame["blended_margin"].to_numpy(float) > 0.0
        decision = np.where(high_mask, 2, np.where(intermediate, 1, 0)).astype(int)
        frame["predicted_class_index"] = decision
        frame["predicted_class"] = [CLASS_LABELS[value] for value in decision]
        alpha_rows.append(frame)
    expanded = pd.concat(alpha_rows, ignore_index=True)
    selector_input = expanded.drop(
        columns=["predicted_class_index", "predicted_class"], errors="ignore"
    )
    selected, grid = select_alpha(selector_input)
    grid.insert(0, "fold", int(fold))
    grid.insert(0, "repeat", int(repeat))
    expanded["selected_for_outer_action"] = np.isclose(
        expanded["alpha"].to_numpy(float),
        float(selected["alpha"]),
        atol=0,
        rtol=0,
    )
    expanded["outer_test_used_for_selection"] = False
    selection_row = {
        "repeat": int(repeat),
        "fold": int(fold),
        "selected_alpha": float(selected["alpha"]),
        "inner_posterior_expected_hard_accuracy": float(
            selected["posterior_expected_hard_accuracy"]
        ),
        "inner_soft_balanced_accuracy": float(selected["soft_balanced_accuracy"]),
        "inner_soft_intermediate_recall": float(
            selected["soft_intermediate_recall"]
        ),
        "selected_policy_penalty": selected_penalty,
        "selected_high_threshold": selected_threshold,
        "outer_test_used_for_selection": False,
        "selection_audit_json": json.dumps(
            _jsonable(selected), sort_keys=True, separators=(",", ":")
        ),
    }
    return {
        "predictions": expanded,
        "grid": grid,
        "selection": selection_row,
        "maximum_C0_C2_inner_high_probability_error": float(high_error),
    }


def _outer_action_rows(
    sources: Mapping[str, pd.DataFrame],
    selections: pd.DataFrame,
    *,
    repeats: Sequence[int],
) -> tuple[pd.DataFrame, dict[str, float]]:
    keys = ["repeat", "fold", "record_id", "cv_group_id"]
    repeat_set = set(int(value) for value in repeats)
    active = sources["active_probability_oof"]
    active = active.loc[
        active["evaluation_model"].astype(str) == PRESTO_HYBRID_MODEL
    ].copy()
    active = active.loc[active["repeat"].isin(repeat_set)].copy()
    active = active.loc[:, [*keys, *Q_COLUMNS, *P_COLUMNS]].rename(
        columns={column: f"{column}_active" for column in P_COLUMNS}
    )
    dev = sources["development_oof"]
    dev = dev.loc[
        dev["repeat"].isin(repeat_set)
        & dev["evaluation_model"].isin(["H0C0", "H0C2"])
    ].copy()
    c0 = dev.loc[dev["evaluation_model"] == "H0C0", [*keys, *Q_COLUMNS, *P_COLUMNS]]
    c0 = c0.rename(
        columns={
            **{column: f"{column}_C0" for column in P_COLUMNS},
            **{column: f"{column}_C0_target" for column in Q_COLUMNS},
        }
    )
    c2 = dev.loc[dev["evaluation_model"] == "H0C2", [*keys, *Q_COLUMNS, *P_COLUMNS]]
    c2 = c2.rename(
        columns={
            **{column: f"{column}_C2" for column in P_COLUMNS},
            **{column: f"{column}_C2_target" for column in Q_COLUMNS},
        }
    )
    policy = sources["active_policy_oof"]
    policy = policy.loc[
        policy["repeat"].isin(repeat_set)
        & (policy["decision_policy"].astype(str) == ACTIVE_PRIMARY_POLICY)
    ].copy()
    policy = policy.loc[
        :, [
            *keys,
            "selected_policy_penalty",
            "selected_high_threshold",
            "high_score",
            "raw_threshold_margin",
            "predicted_class_index",
            "predicted_high",
        ]
    ].rename(
        columns={
            "predicted_class_index": "active_predicted_class_index",
            "predicted_high": "active_predicted_high",
            "raw_threshold_margin": "high_margin",
        }
    )
    merged = active.merge(c0, on=keys, how="inner", validate="one_to_one")
    merged = merged.merge(c2, on=keys, how="inner", validate="one_to_one")
    merged = merged.merge(policy, on=keys, how="inner", validate="one_to_one")
    expected = 97 * len(repeat_set)
    if len(merged) != expected:
        raise AssertionError(f"Expected {expected} aligned outer rows, found {len(merged)}")
    for column in Q_COLUMNS:
        for suffix in ("C0_target", "C2_target"):
            error = np.max(
                np.abs(
                    merged[column].to_numpy(float)
                    - merged[f"{column}_{suffix}"].to_numpy(float)
                )
            )
            if error > TOLERANCE:
                raise AssertionError("Outer soft targets differ across parents")
            merged = merged.drop(columns=f"{column}_{suffix}")
    probability_errors: list[float] = []
    for column in P_COLUMNS:
        probability_errors.append(
            float(
                np.max(
                    np.abs(
                        merged[f"{column}_active"].to_numpy(float)
                        - merged[f"{column}_C0"].to_numpy(float)
                    )
                )
            )
        )
    high_error = float(
        np.max(
            np.abs(
                merged["p_high_off_C0"].to_numpy(float)
                - merged["p_high_off_C2"].to_numpy(float)
            )
        )
    )
    if max(probability_errors) > TOLERANCE:
        raise AssertionError("Development H0C0 does not reproduce active probabilities")
    if high_error > TOLERANCE:
        raise AssertionError("Outer H0C0/H0C2 High probabilities differ")
    merged["C0_margin"] = merged["p_120_side_C0"] - merged["p_low_60_side_C0"]
    merged["C2_margin"] = merged["p_120_side_C2"] - merged["p_low_60_side_C2"]
    selected_map = selections.loc[:, ["repeat", "fold", "selected_alpha"]]
    merged = merged.merge(
        selected_map, on=["repeat", "fold"], how="left", validate="many_to_one"
    )
    if merged["selected_alpha"].isna().any():
        raise AssertionError("An outer row lacks an inner-selected alpha")

    outputs: list[pd.DataFrame] = []
    specifications = [
        (model, np.full(len(merged), alpha, dtype=float), "fixed_registered_alpha")
        for alpha, model in ALPHA_MODELS.items()
    ]
    specifications.append(
        (
            NESTED_MODEL,
            merged["selected_alpha"].to_numpy(float),
            "grouped_inner_oof_selected_alpha",
        )
    )
    for model, alpha, source in specifications:
        frame = merged.copy()
        frame["action_model"] = model
        frame["alpha"] = alpha
        frame["alpha_source"] = source
        if np.ndim(alpha) == 0:
            frame["blended_margin"] = blend_conditional_margin(
                frame["C0_margin"].to_numpy(float),
                frame["C2_margin"].to_numpy(float),
                float(alpha),
            )
        else:
            frame["blended_margin"] = (
                (1.0 - alpha) * frame["C0_margin"].to_numpy(float)
                + alpha * frame["C2_margin"].to_numpy(float)
            )
        high = frame["high_margin"].to_numpy(float) >= 0.0
        intermediate = frame["blended_margin"].to_numpy(float) > 0.0
        decision = np.where(high, 2, np.where(intermediate, 1, 0)).astype(int)
        frame["predicted_class_index"] = decision
        frame["predicted_class"] = [CLASS_LABELS[value] for value in decision]
        frame["predicted_high"] = high
        frame["probability_vector_source"] = "immutable_active_H0C0"
        frame["outer_test_used_for_selection"] = False
        for column in P_COLUMNS:
            frame[column] = frame[f"{column}_active"]
        keep = [
            "repeat",
            "fold",
            "record_id",
            "cv_group_id",
            *Q_COLUMNS,
            "action_model",
            "alpha",
            "alpha_source",
            *P_COLUMNS,
            "probability_vector_source",
            "selected_policy_penalty",
            "selected_high_threshold",
            "high_score",
            "high_margin",
            "C0_margin",
            "C2_margin",
            "blended_margin",
            "predicted_class_index",
            "predicted_class",
            "predicted_high",
            "active_predicted_class_index",
            "active_predicted_high",
            "outer_test_used_for_selection",
        ]
        outputs.append(frame.loc[:, keep])
    rows = pd.concat(outputs, ignore_index=True)
    baseline = rows.loc[rows["action_model"] == BASELINE_MODEL]
    split_parity = bool(
        np.array_equal(
            baseline["predicted_class_index"].to_numpy(int),
            baseline["active_predicted_class_index"].to_numpy(int),
        )
    )
    if not split_parity:
        raise AssertionError("Alpha zero does not reproduce active split decisions")
    return rows, {
        "maximum_active_H0C0_probability_error": float(max(probability_errors)),
        "maximum_H0C0_H0C2_high_probability_error": high_error,
        "alpha_zero_split_decisions_exact": split_parity,
    }


def _probability_metrics(frame: pd.DataFrame) -> dict[str, float]:
    q = frame.loc[:, Q_COLUMNS].to_numpy(float)
    p = frame.loc[:, P_COLUMNS].to_numpy(float)
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Probability vectors are not finite within [0,1]")
    simplex_error = float(np.max(np.abs(p.sum(axis=1) - 1.0)))
    if simplex_error > TOLERANCE:
        raise ValueError("Probability vectors do not sum to one")
    clipped = np.clip(p, 1.0e-15, 1.0)
    return {
        "full_coverage_three_class_soft_log_loss": float(
            -np.mean(np.sum(q * np.log(clipped), axis=1))
        ),
        "multiclass_brier": float(np.mean(np.sum((p - q) ** 2, axis=1))),
        "maximum_simplex_abs_error": simplex_error,
    }


def _bootstrap_accuracy(
    aggregated: pd.DataFrame,
    *,
    repetitions: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base = aggregated.loc[aggregated["action_model"] == BASELINE_MODEL].copy()
    nested = aggregated.loc[aggregated["action_model"] == NESTED_MODEL].copy()
    columns = ["record_id", "cv_group_id", *Q_COLUMNS, "predicted_class_index"]
    paired = base.loc[:, columns].merge(
        nested.loc[:, columns],
        on=["record_id", "cv_group_id"],
        suffixes=("_baseline", "_nested"),
        validate="one_to_one",
    )
    for column in Q_COLUMNS:
        if not np.allclose(
            paired[f"{column}_baseline"],
            paired[f"{column}_nested"],
            atol=TOLERANCE,
            rtol=0,
        ):
            raise AssertionError("Bootstrap pair soft targets differ")
    q = paired.loc[:, [f"{column}_baseline" for column in Q_COLUMNS]].to_numpy(float)
    modal = np.argmax(q, axis=1)
    base_correct = (
        paired["predicted_class_index_baseline"].to_numpy(int) == modal
    ).astype(float)
    nested_correct = (
        paired["predicted_class_index_nested"].to_numpy(int) == modal
    ).astype(float)
    contrasts = pd.DataFrame(
        {
            "record_id": paired["record_id"].astype(str),
            "cv_group_id": paired["cv_group_id"].astype(str),
            "baseline_correct": base_correct,
            "nested_correct": nested_correct,
            "delta_posterior_modal_accuracy": nested_correct - base_correct,
        }
    )
    draws, summary = paired_connected_group_bootstrap(
        contrasts,
        ["delta_posterior_modal_accuracy"],
        group_col="cv_group_id",
        replicates=int(repetitions),
        seed=BOOTSTRAP_SEED,
    )
    return contrasts, draws, summary


def _class_recall_and_confusion(aggregated: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    recall_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    for model, frame in aggregated.groupby("action_model", sort=True):
        q = frame.loc[:, Q_COLUMNS].to_numpy(float)
        modal = np.argmax(q, axis=1)
        predicted = frame["predicted_class_index"].to_numpy(int)
        for actual in range(3):
            denominator = int(np.sum(modal == actual))
            true_positive = int(np.sum((modal == actual) & (predicted == actual)))
            recall_rows.append(
                {
                    "action_model": str(model),
                    "class_index": actual,
                    "class_label": CLASS_LABELS[actual],
                    "n_modal_target": denominator,
                    "n_correct": true_positive,
                    "recall": true_positive / denominator if denominator else np.nan,
                }
            )
            for assigned in range(3):
                confusion_rows.append(
                    {
                        "action_model": str(model),
                        "actual_class_index": actual,
                        "actual_class": CLASS_LABELS[actual],
                        "predicted_class_index": assigned,
                        "predicted_class": CLASS_LABELS[assigned],
                        "count": int(np.sum((modal == actual) & (predicted == assigned))),
                    }
                )
    return pd.DataFrame(recall_rows), pd.DataFrame(confusion_rows)


def _copy_bound_inputs(
    destination: Path,
    probability_parent: Path,
    policy_parent: Path,
    development_parent: Path,
    contract_path: Path,
) -> None:
    copies = {
        probability_parent / "inputs" / "records.csv": destination / "inputs" / "records.csv",
        probability_parent / "registry" / "contiguous_three_class_soft_labels.csv": destination / "registry" / "contiguous_three_class_soft_labels.csv",
        probability_parent / "folds" / "outer_split_manifest.csv": destination / "folds" / "outer_split_manifest.csv",
        probability_parent / "folds" / "inner_split_manifest.csv": destination / "folds" / "inner_split_manifest.csv",
        probability_parent / "analyses" / "oof_probabilities.csv": destination / "inputs" / "active_probability_oof.csv",
        policy_parent / "inputs" / "parent_presto_inner_oof_candidates.csv": destination / "inputs" / "active_inner_high_candidates.csv",
        policy_parent / "analyses" / "outer_selections.csv": destination / "inputs" / "active_policy_selections.csv",
        policy_parent / "analyses" / "policy_oof_decisions.csv": destination / "inputs" / "active_policy_oof.csv",
        policy_parent / "analyses" / "policy_record_aggregated.csv": destination / "inputs" / "active_policy_record_aggregated.csv",
        development_parent / "analyses" / "inner_candidate_oof.csv": destination / "inputs" / "development_inner_candidate_oof.csv",
        development_parent / "analyses" / "oof_probabilities.csv": destination / "inputs" / "development_oof_probabilities.csv",
        development_parent / "analyses" / "outer_selections.csv": destination / "inputs" / "development_outer_selections.csv",
        contract_path: destination / "registry" / "contract_snapshot.yaml",
    }
    for source, target in copies.items():
        if not source.is_file():
            raise FileNotFoundError(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def _write_code_manifest(destination: Path, contract_path: Path) -> None:
    sources = [
        Path(__file__).resolve(),
        contract_path.resolve(),
        PROJECT_ROOT / "src" / "ink_tafel_study" / "provenance.py",
        PROJECT_ROOT / "src" / "ink_tafel_study" / "posterior_cardinal_inference.py",
        PROJECT_ROOT / "src" / "ink_tafel_study" / "posterior_cardinal_contiguous_threeclass_presto_gate.py",
        PROJECT_ROOT / "tests" / "test_posterior_cardinal_presto_panel_d_action_development_v1.py",
    ]
    files = inventory_files(
        [path for path in sources if path.is_file()], relative_to=REPOSITORY_ROOT
    )
    write_json(
        destination / "provenance" / "code_manifest.json",
        {"tree_sha256": tree_sha256(files), "files": files},
    )


def _write_summary(
    destination: Path,
    metrics: pd.DataFrame,
    stop: Mapping[str, Any],
    selections: pd.DataFrame,
    *,
    smoke: bool,
) -> Path:
    base = metrics.loc[metrics["action_model"] == BASELINE_MODEL].iloc[0]
    nested = metrics.loc[metrics["action_model"] == NESTED_MODEL].iloc[0]
    counts = selections["selected_alpha"].value_counts().sort_index().to_dict()
    changed = int(
        nested["posterior_modal_correct_count"]
        - base["posterior_modal_correct_count"]
    )
    lines = [
        "# PRESTO panel-d action-development v1",
        "",
        "This is final post-hoc action-layer development on the closed 97-record data set. "
        "The active probability vectors and policy-v2 High gate were frozen.",
        "",
        f"- Run mode: {'smoke' if smoke else 'full 10 x 5 connected-group outer OOF'}",
        f"- Active comparator: {int(base['posterior_modal_correct_count'])}/97 "
        f"({float(base['posterior_modal_accuracy']):.6f})",
        f"- Nested action: {int(nested['posterior_modal_correct_count'])}/97 "
        f"({float(nested['posterior_modal_accuracy']):.6f})",
        f"- Correct-count difference: {changed:+d}",
        f"- Nested balanced accuracy: {float(nested['balanced_accuracy']):.6f}",
        f"- Nested macro-F1: {float(nested['macro_f1']):.6f}",
        f"- Nested Intermediate recall: {float(nested['posterior_modal_intermediate_recall']):.6f}",
        f"- Nested posterior-expected hard accuracy: {float(nested['posterior_expected_hard_accuracy']):.6f}",
        f"- Selected-alpha counts: {json.dumps(_jsonable(counts), sort_keys=True)}",
        f"- Stop-rule disposition: {stop.get('disposition', 'not_evaluated_smoke')}",
        "- Active model updated: no",
        "- Further threshold/feature/model search on the same 97 records: stopped",
        "",
    ]
    report = destination / "report" / "panel_d_action_development_summary.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


def run_panel_d_action_development(
    *,
    probability_parent: str | Path,
    policy_parent: str | Path,
    accuracy_development_parent: str | Path,
    destination: str | Path,
    n_jobs: int,
    smoke: bool = False,
    contract_path: str | Path = DEFAULT_CONTRACT_PATH,
) -> dict[str, Any]:
    """Execute the isolated final action-layer experiment."""

    if isinstance(n_jobs, bool) or int(n_jobs) < 1:
        raise ValueError("n_jobs must be a positive integer")
    n_jobs = int(n_jobs)
    contract, resolved_contract, contract_hash = load_contract(contract_path)
    probability = _resolve_path(probability_parent, base=REPOSITORY_ROOT)
    policy = _resolve_path(policy_parent, base=REPOSITORY_ROOT)
    development = _resolve_path(
        accuracy_development_parent, base=REPOSITORY_ROOT
    )
    output = _resolve_path(destination, base=REPOSITORY_ROOT)
    parents = (probability, policy, development)
    _assert_fresh_disjoint_destination(output, parents)

    parent_settings = dict(contract["immutable_parents"])
    parent_before = {
        "active_probability": _verify_parent(
            probability,
            parent_settings["active_probability"],
            name="active_probability",
        ),
        "active_policy": _verify_parent(
            policy, parent_settings["active_policy"], name="active_policy"
        ),
        "accuracy_development": _verify_parent(
            development,
            parent_settings["accuracy_development"],
            name="accuracy_development",
        ),
    }
    protected_paths = {
        "current_model": REPOSITORY_ROOT / "CURRENT_MODEL.yaml",
        "manuscript": REPOSITORY_ROOT.parent
        / "MS"
        / "Tafel"
        / "Tafel_manuscript_v3.2_20260813.docx",
    }
    protected_before = {
        name: sha256_file(path) for name, path in protected_paths.items()
    }
    sources = _load_sources(probability, policy, development)
    repeats = [0] if smoke else list(range(10))
    split_keys = [
        (int(row.repeat), int(row.fold))
        for row in sources["active_policy_selections"].itertuples(index=False)
        if int(row.repeat) in set(repeats)
    ]
    if len(split_keys) != 5 * len(repeats):
        raise AssertionError("Active policy selections do not cover requested splits")
    split_results = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(_inner_split_rows)(
            repeat,
            fold,
            development_inner=sources["development_inner"],
            active_inner_high=sources["active_inner_high"],
            policy_selections=sources["active_policy_selections"],
        )
        for repeat, fold in split_keys
    )
    inner_predictions = pd.concat(
        [item["predictions"] for item in split_results], ignore_index=True
    ).sort_values(["repeat", "fold", "alpha", "inner_fold", "record_id"])
    inner_metrics = pd.concat(
        [item["grid"] for item in split_results], ignore_index=True
    ).sort_values(["repeat", "fold", "alpha"])
    selections = pd.DataFrame(
        [item["selection"] for item in split_results]
    ).sort_values(["repeat", "fold"])
    action_rows, outer_audit = _outer_action_rows(
        sources, selections, repeats=repeats
    )
    action_rows = action_rows.sort_values(
        ["action_model", "repeat", "fold", "record_id"]
    ).reset_index(drop=True)
    aggregated = aggregate_action_rows(action_rows).sort_values(
        ["action_model", "record_id"]
    ).reset_index(drop=True)
    metric_tables = _action_metric_tables(action_rows, aggregated)
    aggregate_metrics = metric_tables["action_aggregate_metrics"]
    recalls, confusion = _class_recall_and_confusion(aggregated)
    repetitions = SMOKE_BOOTSTRAP_REPETITIONS if smoke else BOOTSTRAP_REPETITIONS
    contrasts, bootstrap_draws, bootstrap_summary = _bootstrap_accuracy(
        aggregated, repetitions=repetitions
    )

    base_aggregated = aggregated.loc[aggregated["action_model"] == BASELINE_MODEL]
    nested_aggregated = aggregated.loc[aggregated["action_model"] == NESTED_MODEL]
    paired_decisions = base_aggregated.loc[
        :, ["record_id", "predicted_class_index", "predicted_high"]
    ].merge(
        nested_aggregated.loc[
            :, ["record_id", "predicted_class_index", "predicted_high"]
        ],
        on="record_id",
        suffixes=("_baseline", "_nested"),
        validate="one_to_one",
    )
    changed_records = int(
        np.sum(
            paired_decisions["predicted_class_index_baseline"].to_numpy(int)
            != paired_decisions["predicted_class_index_nested"].to_numpy(int)
        )
    )
    high_exact = bool(
        np.array_equal(
            paired_decisions["predicted_high_baseline"].to_numpy(bool),
            paired_decisions["predicted_high_nested"].to_numpy(bool),
        )
    )
    candidate_high_all_exact = bool(
        action_rows.groupby(["repeat", "fold", "record_id"])["predicted_high"]
        .nunique()
        .eq(1)
        .all()
    )
    probability_keys = ["repeat", "fold", "record_id", "cv_group_id"]
    baseline_probability_rows = action_rows.loc[
        action_rows["action_model"] == BASELINE_MODEL,
        [*probability_keys, *P_COLUMNS],
    ].sort_values(probability_keys)
    probabilities_all_exact = True
    for _, frame in action_rows.groupby("action_model", sort=True):
        candidate_probability_rows = frame.loc[
            :, [*probability_keys, *P_COLUMNS]
        ].sort_values(probability_keys)
        probabilities_all_exact = probabilities_all_exact and bool(
            np.array_equal(
                baseline_probability_rows.loc[:, P_COLUMNS].to_numpy(float),
                candidate_probability_rows.loc[:, P_COLUMNS].to_numpy(float),
            )
        )

    active_policy_rows = sources["active_policy_oof"].loc[
        sources["active_policy_oof"]["repeat"].isin(set(repeats))
        & (
            sources["active_policy_oof"]["decision_policy"].astype(str)
            == ACTIVE_PRIMARY_POLICY
        )
    ].copy()
    active_for_aggregation = active_policy_rows.loc[
        :, [
            "repeat",
            "fold",
            "record_id",
            "cv_group_id",
            *Q_COLUMNS,
            *P_COLUMNS,
            "raw_threshold_margin",
        ]
    ].rename(columns={"raw_threshold_margin": "high_margin"})
    active_for_aggregation["action_model"] = BASELINE_MODEL
    active_for_aggregation["blended_margin"] = (
        active_for_aggregation["p_120_side"]
        - active_for_aggregation["p_low_60_side"]
    )
    active_reaggregated = aggregate_action_rows(active_for_aggregation).sort_values(
        "record_id"
    )
    baseline_reaggregated = base_aggregated.sort_values("record_id")
    alpha_zero_record_decisions_exact = bool(
        np.array_equal(
            active_reaggregated["predicted_class_index"].to_numpy(int),
            baseline_reaggregated["predicted_class_index"].to_numpy(int),
        )
        and np.array_equal(
            active_reaggregated["predicted_high"].to_numpy(bool),
            baseline_reaggregated["predicted_high"].to_numpy(bool),
        )
    )
    if not alpha_zero_record_decisions_exact:
        raise AssertionError("Alpha zero does not reproduce active record decisions")
    baseline_probability_metrics = _probability_metrics(base_aggregated)
    probability_metric_rows = []
    for model, frame in aggregated.groupby("action_model", sort=True):
        probability_metric_rows.append(
            {"action_model": str(model), **_probability_metrics(frame)}
        )
    probability_metrics = pd.DataFrame(probability_metric_rows)
    probability_metrics_exact = bool(
        np.allclose(
            probability_metrics[
                [
                    "full_coverage_three_class_soft_log_loss",
                    "multiclass_brier",
                ]
            ].to_numpy(float),
            np.tile(
                [
                    baseline_probability_metrics[
                        "full_coverage_three_class_soft_log_loss"
                    ],
                    baseline_probability_metrics["multiclass_brier"],
                ],
                (len(probability_metrics), 1),
            ),
            atol=1.0e-15,
            rtol=0,
        )
    )
    base_metrics = aggregate_metrics.loc[
        aggregate_metrics["action_model"] == BASELINE_MODEL
    ].iloc[0]
    nested_metrics = aggregate_metrics.loc[
        aggregate_metrics["action_model"] == NESTED_MODEL
    ].iloc[0].to_dict()
    high_metric_names = [
        "predicted_high_count",
        "modal_high_recall",
        "modal_high_precision",
        "modal_high_false_positive_rate",
    ]
    high_metrics_exact = bool(
        all(
            np.isclose(
                float(nested_metrics[name]),
                float(base_metrics[name]),
                atol=TOLERANCE,
                rtol=0,
            )
            for name in high_metric_names
        )
    )
    nested_metrics.update(
        {
            "active_high_decisions_exact": high_exact and candidate_high_all_exact,
            "active_high_metrics_exact": high_metrics_exact,
            "active_probability_vectors_exact": probabilities_all_exact
            and outer_audit["maximum_active_H0C0_probability_error"] == 0.0,
            "active_probability_metrics_exact": probability_metrics_exact,
        }
    )
    if smoke:
        stop_receipt: dict[str, Any] = {
            "evaluated": False,
            "reason": "smoke_mode_stopping_rule_evaluation_disabled",
            "disposition": "not_evaluated_smoke",
            "active_model_update_allowed": False,
            "further_same_97_search_allowed": False,
            "stop_same_97_search": True,
        }
    else:
        stop_receipt = evaluate_stop_rules(nested_metrics, bootstrap_summary)

    selected_counts = {
        str(float(key)): int(value)
        for key, value in selections["selected_alpha"].value_counts().to_dict().items()
    }
    nonzero_splits = [
        [int(row.repeat), int(row.fold), float(row.selected_alpha)]
        for row in selections.itertuples(index=False)
        if not np.isclose(float(row.selected_alpha), 0.0, atol=0, rtol=0)
    ]
    formal_oracle = {
        "evaluated": not smoke,
        "selected_alpha_counts_match": True
        if smoke
        else selected_counts == {"0.0": 44, "0.05": 3, "0.1": 1, "0.15": 2},
        "nonzero_split_oracle_match": True
        if smoke
        else nonzero_splits
        == [
            [3, 0, 0.05],
            [4, 0, 0.05],
            [5, 4, 0.1],
            [7, 2, 0.05],
            [8, 4, 0.15],
            [9, 2, 0.15],
        ],
        "changed_record_count_zero": changed_records == 0,
    }
    if not all(value for key, value in formal_oracle.items() if key != "evaluated"):
        raise AssertionError(f"Formal action oracle changed: {formal_oracle}")

    output.mkdir(parents=True, exist_ok=False)
    for name in ("analyses", "folds", "inputs", "provenance", "registry", "report"):
        (output / name).mkdir()
    _copy_bound_inputs(output, probability, policy, development, resolved_contract)
    alpha_registry = pd.DataFrame(
        [
            {
                "action_model": model,
                "alpha": alpha,
                "role": "active_exact_comparator"
                if alpha == 0
                else "fixed_sensitivity_not_eligible_for_outer_winner_selection",
                "probability_vector_source": "immutable_active_H0C0",
                "high_action_source": "immutable_active_policy_v2",
            }
            for alpha, model in ALPHA_MODELS.items()
        ]
        + [
            {
                "action_model": NESTED_MODEL,
                "alpha": np.nan,
                "role": "grouped_inner_oof_selected_action_candidate",
                "probability_vector_source": "immutable_active_H0C0",
                "high_action_source": "immutable_active_policy_v2",
            }
        ]
    )
    alpha_registry.to_csv(output / "registry" / "alpha_registry.csv", index=False)
    inner_predictions.to_csv(
        output / "analyses" / "inner_alpha_predictions.csv", index=False
    )
    inner_metrics.to_csv(
        output / "analyses" / "inner_alpha_metrics_and_guardrails.csv", index=False
    )
    selections.to_csv(
        output / "analyses" / "outer_alpha_selections.csv", index=False
    )
    action_rows.to_csv(
        output / "analyses" / "outer_test_action_predictions.csv", index=False
    )
    aggregated.to_csv(
        output / "analyses" / "record_aggregated_actions.csv", index=False
    )
    aggregate_metrics.to_csv(
        output / "analyses" / "action_aggregate_metrics.csv", index=False
    )
    metric_tables["action_repeat_metrics"].to_csv(
        output / "analyses" / "action_repeat_metrics.csv", index=False
    )
    metric_tables["action_split_metrics"].to_csv(
        output / "analyses" / "action_split_metrics.csv", index=False
    )
    probability_metrics.to_csv(
        output / "analyses" / "frozen_probability_metrics.csv", index=False
    )
    recalls.to_csv(output / "analyses" / "class_recall.csv", index=False)
    confusion.to_csv(output / "analyses" / "confusion_long.csv", index=False)
    contrasts.to_csv(output / "analyses" / "record_level_contrasts.csv", index=False)
    bootstrap_draws.to_csv(
        output / "analyses" / "paired_connected_group_bootstrap.csv", index=False
    )
    bootstrap_summary.to_csv(
        output / "analyses" / "paired_connected_group_bootstrap_summary.csv",
        index=False,
    )
    write_json(output / "analyses" / "stopping_rule_receipt.json", stop_receipt)

    parent_after = {
        "active_probability": _verify_parent(
            probability,
            parent_settings["active_probability"],
            name="active_probability",
        ),
        "active_policy": _verify_parent(
            policy, parent_settings["active_policy"], name="active_policy"
        ),
        "accuracy_development": _verify_parent(
            development,
            parent_settings["accuracy_development"],
            name="accuracy_development",
        ),
    }
    protected_after = {
        name: sha256_file(path) for name, path in protected_paths.items()
    }
    parents_unchanged = {
        name: parent_before[name]["artifact_manifest_verification"]
        ["actual_tree_sha256"]
        == parent_after[name]["artifact_manifest_verification"]["actual_tree_sha256"]
        for name in parent_before
    }
    protected_unchanged = {
        name: protected_before[name] == protected_after[name]
        for name in protected_before
    }
    qa = {
        "status": "complete_final_posthoc_panel_d_action_development",
        "contract_id": CONTRACT_ID,
        "contract_sha256": contract_hash,
        "smoke": bool(smoke),
        "n_records": 97,
        "n_connected_groups": 80,
        "n_outer_splits": len(split_keys),
        "n_outer_rows_per_action_model": 97 * len(repeats),
        "n_action_models": len(ACTION_MODELS),
        "selected_alpha_counts": selected_counts,
        "nonzero_selected_splits": nonzero_splits,
        "formal_oracle": formal_oracle,
        "changed_record_count": changed_records,
        "maximum_active_H0C0_probability_error": outer_audit[
            "maximum_active_H0C0_probability_error"
        ],
        "maximum_H0C0_H0C2_high_probability_error": outer_audit[
            "maximum_H0C0_H0C2_high_probability_error"
        ],
        "maximum_inner_H0C0_H0C2_high_probability_error": max(
            item["maximum_C0_C2_inner_high_probability_error"]
            for item in split_results
        ),
        "alpha_zero_split_decisions_exact": outer_audit[
            "alpha_zero_split_decisions_exact"
        ],
        "alpha_zero_record_decisions_exact": alpha_zero_record_decisions_exact,
        "candidate_high_decisions_exact": candidate_high_all_exact,
        "nested_record_high_decisions_exact": high_exact,
        "active_high_metrics_exact": high_metrics_exact,
        "active_probability_vectors_exact": nested_metrics[
            "active_probability_vectors_exact"
        ],
        "active_probability_metrics_exact": probability_metrics_exact,
        "outer_test_used_for_any_selection": False,
        "modal_or_hard_labels_used_for_alpha_selection": False,
        "probability_refit_or_recalibration": False,
        "high_gate_refit_or_reselection": False,
        "parents_unchanged": parents_unchanged,
        "protected_files_unchanged": protected_unchanged,
        "stop_rule": stop_receipt,
        "may_replace_active_model": False,
        "further_threshold_feature_or_model_search_on_same_97_records": False,
    }
    if not all(parents_unchanged.values()) or not all(protected_unchanged.values()):
        raise AssertionError("A parent tree or protected active file changed")
    required_qa = [
        qa["alpha_zero_split_decisions_exact"],
        qa["alpha_zero_record_decisions_exact"],
        qa["candidate_high_decisions_exact"],
        qa["nested_record_high_decisions_exact"],
        qa["active_high_metrics_exact"],
        qa["active_probability_vectors_exact"],
        qa["active_probability_metrics_exact"],
    ]
    if not all(required_qa):
        raise AssertionError(f"A frozen-layer parity audit failed: {qa}")
    write_json(output / "analyses" / "analysis_qa.json", qa)
    write_json(
        output / "provenance" / "contract_binding.json",
        {
            "contract_id": CONTRACT_ID,
            "contract_path": str(resolved_contract),
            "contract_sha256": contract_hash,
        },
    )
    write_json(
        output / "provenance" / "parent_bindings.json",
        {
            name: {
                "before": parent_before[name],
                "after": parent_after[name],
                "tree_unchanged": parents_unchanged[name],
            }
            for name in parent_before
        },
    )
    write_json(
        output / "provenance" / "protected_file_bindings.json",
        {
            name: {
                "path": str(protected_paths[name]),
                "sha256_before": protected_before[name],
                "sha256_after": protected_after[name],
                "unchanged": protected_unchanged[name],
            }
            for name in protected_paths
        },
    )
    write_json(
        output / "provenance" / "run_mode.json",
        {
            "smoke": bool(smoke),
            "n_jobs": n_jobs,
            "parallel_backend": "joblib_threads",
            "n_outer_splits": len(split_keys),
            "bootstrap_repetitions": repetitions,
        },
    )
    write_json(
        output / "provenance" / "environment_manifest.json",
        environment_manifest(REPOSITORY_ROOT),
    )
    _write_code_manifest(output, resolved_contract)
    summary_report = _write_summary(
        output, aggregate_metrics, stop_receipt, selections, smoke=smoke
    )
    manifest_path = output / "artifact_manifest.json"
    write_json(manifest_path, artifact_manifest(output))
    verification = verify_artifact_manifest(output, manifest_path)
    if verification["status"] != "pass":
        raise RuntimeError(f"Final artifact manifest failed: {verification}")
    return {
        "status": qa["status"],
        "run_dir": str(output),
        "summary_report": str(summary_report),
        "contract_sha256": contract_hash,
        "artifact_tree_sha256": verification["actual_tree_sha256"],
        "selected_alpha_counts": selected_counts,
        "changed_record_count": changed_records,
        "nested_modal_correct_count": int(
            nested_metrics["posterior_modal_correct_count"]
        ),
        "nested_modal_accuracy": float(nested_metrics["posterior_modal_accuracy"]),
        "stopping_rule": stop_receipt,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run final frozen-layer PRESTO panel-d action development"
    )
    parser.add_argument("--probability-parent", required=True)
    parser.add_argument("--policy-parent", required=True)
    parser.add_argument("--accuracy-development-parent", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--n-jobs", required=True, type=int)
    parser.add_argument("--contract", default=str(DEFAULT_CONTRACT_PATH))
    parser.add_argument("--smoke", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    result = run_panel_d_action_development(
        probability_parent=args.probability_parent,
        policy_parent=args.policy_parent,
        accuracy_development_parent=args.accuracy_development_parent,
        destination=args.run_dir,
        n_jobs=args.n_jobs,
        smoke=args.smoke,
        contract_path=args.contract,
    )
    print(json.dumps(_jsonable(result), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
