"""Post-hoc PRESTO accuracy-development experiment on the closed 97 records.

The runner evaluates the six predeclared ``H0/H1 x C0/C1/C2`` probability
architectures and one split-wise ``nested_selected`` stream.  It is deliberately
isolated from the immutable active probability and policy artifacts.  H0, C0,
and the primary High-alert decisions are inherited from those artifacts so that
``H0C0`` is an exact replay comparator.  Every new fitted operation is confined
to the relevant grouped training fold.

This is development evidence after the active outer OOF results were inspected;
it is not independent confirmation and cannot update ``CURRENT_MODEL.yaml``.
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

from .cardinal_metrics import normalize_probabilities
from .cardinal_models import SoftGowerKNeighborsClassifier
from .cardinal_reduced_models import GaussianMAPSoftmaxClassifier
from .feature_association_features import (
    AssociationFeatureBuilder,
    CONTEXT_SOURCES,
    ENGINEERED_FEATURE_SOURCES,
    IONOMER_RATIO_FEATURE,
    POLARITY_FEATURE,
)
from .models import GowerKNeighborsRegressor
from .posterior_cardinal_contiguous_threeclass import (
    CLASS_LABELS,
    P_COLUMNS,
    Q_COLUMNS,
    _manifest_inner_splits,
    _metric_tables,
    aggregate_contiguous_oof,
)
from .posterior_cardinal_contiguous_threeclass_presto_gate import (
    PENALTY_GRID,
    PRESTO_HYBRID_MODEL,
    _decision_metrics,
    _fit_presto,
    _fold_equal_weights,
)
from .posterior_cardinal_contiguous_threeclass_presto_policy_v2 import (
    PRIMARY_POLICY as ACTIVE_PRIMARY_POLICY,
)
from .posterior_cardinal_inference import paired_connected_group_bootstrap
from .presto_ordinal import SoftFusedContinuationRatioClassifier
from .provenance import (
    artifact_manifest,
    environment_manifest,
    inventory_files,
    sha256_file,
    tree_sha256,
    verify_artifact_manifest,
    write_json,
)
from .threeclass_sensitivity_models import probability_matrix_audit


CONTRACT_ID = "posterior_cardinal_presto_accuracy_development_v1"
CONTRACT_FILENAME = f"{CONTRACT_ID}.yaml"
CONTRACT_SHA256 = "ba9f5f50939c576482020c469ddc78def60bb228e7b7a5e845a73cd04778afae"
STAGE_NAME = "posterior-cardinal-presto-accuracy-development-v1"

H0 = "H0"
H1 = "H1"
C0 = "C0"
C1 = "C1"
C2 = "C2"
FIXED_ARMS: tuple[str, ...] = (
    "H0C0",
    "H0C1",
    "H0C2",
    "H1C0",
    "H1C1",
    "H1C2",
)
NESTED_MODEL = "nested_selected"
MAIN_MODELS: tuple[str, ...] = (*FIXED_ARMS, NESTED_MODEL)
IONOMER_CONTROL = "C1_ionomer_only_control"

HIGH_FEATURE_NAMES: Mapping[str, str] = {
    H0: "novelty_only",
    H1: "novelty_plus_signed_polarity",
}
CONDITIONAL_MODEL_NAMES: Mapping[str, str] = {
    C0: "inherited_active_direct_gower_conditional",
    C1: "joint_property_binary_multiscale_gower",
    C2: "joint_property_gaussian_map_soft_logistic",
}
COMPLEXITY_RANK: Mapping[str, int] = {
    "H0C0": 0,
    "H0C1": 1,
    "H0C2": 2,
    "H1C0": 1,
    "H1C1": 2,
    "H1C2": 3,
}

GOWER_NEIGHBORS: tuple[int, ...] = (9, 15, 21, 25, 31, 40)
MAP_PRIOR_SCALES: tuple[float, ...] = (0.25, 0.5, 1.0)
HIGH_THRESHOLDS: tuple[float, ...] = (
    0.03,
    0.05,
    0.075,
    0.10,
    0.125,
    0.15,
    0.175,
    0.20,
    0.225,
    0.25,
    0.275,
    0.30,
    0.35,
    0.40,
    0.50,
    0.75,
    1.00,
)
INTERMEDIATE_THRESHOLDS: tuple[float, ...] = (
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
)
EXPECTED_HIGH_FPR_CAP = 0.20
RARE_MIN_FREQUENCY = 3
NOVELTY_NEIGHBORS = 5
DISTANCE_POWER = 1.0
EPSILON = 1.0e-12
ENTROPY_THRESHOLD = 0.90
BOOTSTRAP_REPETITIONS = 2000
SMOKE_BOOTSTRAP_REPETITIONS = 100
BOOTSTRAP_SEED = 20260821
TIE_TOLERANCE = 1.0e-12
ACCEPTANCE_SOFT_LOG_LOSS = 0.819451
ACCEPTANCE_BRIER = 0.272466
ACCEPTANCE_CORRECT_COUNT = 72
ACCEPTANCE_BALANCED_ACCURACY = 0.577708
ACCEPTANCE_MACRO_F1 = 0.602513

PRIMARY_DECISION_POLICY = "inherited_policy_v2_high_alert"
DUAL_THRESHOLD_POLICY = "dual_threshold_nested_sensitivity"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPOSITORY_ROOT = PROJECT_ROOT.parent
DEFAULT_CONTRACT_PATH = (
    PROJECT_ROOT / "config" / "contracts" / CONTRACT_FILENAME
)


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
    """Load and strictly validate the frozen development contract."""

    contract_path = _resolve_path(path, base=REPOSITORY_ROOT)
    if contract_path.name != CONTRACT_FILENAME:
        raise ValueError(f"Contract must be named {CONTRACT_FILENAME}")
    if not contract_path.is_file():
        raise FileNotFoundError(contract_path)
    digest = sha256_file(contract_path)
    if CONTRACT_SHA256.startswith("__"):
        raise RuntimeError("Accuracy-development contract hash is not frozen")
    if digest != CONTRACT_SHA256:
        raise ValueError(
            "Accuracy-development contract hash mismatch: "
            f"expected={CONTRACT_SHA256}, actual={digest}"
        )
    loaded = yaml.safe_load(contract_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise TypeError("Accuracy-development contract must be a mapping")
    contract = dict(loaded)
    if (
        contract.get("contract_id") != CONTRACT_ID
        or contract.get("stage") != STAGE_NAME
        or contract.get("status")
        != "posthoc_accuracy_development_frozen_before_packaged_run"
    ):
        raise ValueError("Accuracy-development contract identity changed")
    scope = dict(contract.get("scientific_scope", {}))
    if (
        int(scope.get("expected_records", -1)) != 97
        or int(scope.get("expected_connected_groups", -1)) != 80
        or scope.get("independent_confirmation") is not False
        or scope.get("scientifically_releasable") is not False
        or scope.get("may_replace_active_model") is not False
    ):
        raise ValueError("Accuracy-development scientific scope changed")
    architectures = dict(contract.get("candidate_architectures", {}))
    if (
        tuple(architectures.get("fixed_arms", ())) != FIXED_ARMS
        or architectures.get("adaptive_output") != NESTED_MODEL
        or {
            str(key): int(value)
            for key, value in dict(
                architectures.get("complexity_rank", {})
            ).items()
        }
        != dict(COMPLEXITY_RANK)
    ):
        raise ValueError("Accuracy-development architecture registry changed")
    high = dict(contract.get("high_gate", {}))
    conditional = dict(contract.get("conditional_branch", {}))
    dual = dict(contract.get("dual_threshold_sensitivity", {}))
    acceptance = dict(contract.get("acceptance_criteria", {}))
    probability_acceptance = dict(acceptance.get("primary_probability", {}))
    policy_acceptance = dict(
        acceptance.get("primary_frozen_high_policy", {})
    )
    if (
        tuple(float(value) for value in high.get("penalty_grid", ()))
        != PENALTY_GRID
        or tuple(
            int(value)
            for value in dict(conditional.get("C1", {})).get(
                "neighbors", ()
            )
        )
        != GOWER_NEIGHBORS
        or tuple(
            float(value)
            for value in dict(conditional.get("C2", {})).get(
                "feature_prior_scale_grid", ()
            )
        )
        != MAP_PRIOR_SCALES
        or tuple(
            float(value)
            for value in dual.get("high_threshold_grid", ())
        )
        != HIGH_THRESHOLDS
        or tuple(
            float(value)
            for value in dual.get(
                "intermediate_conditional_threshold_grid", ()
            )
        )
        != INTERMEDIATE_THRESHOLDS
        or float(
            probability_acceptance.get(
                "full_soft_log_loss_strictly_below", np.nan
            )
        )
        != ACCEPTANCE_SOFT_LOG_LOSS
        or float(
            probability_acceptance.get(
                "multiclass_brier_at_or_below", np.nan
            )
        )
        != ACCEPTANCE_BRIER
        or int(
            policy_acceptance.get(
                "modal_correct_count_strictly_above", -1
            )
        )
        != ACCEPTANCE_CORRECT_COUNT
        or float(
            policy_acceptance.get(
                "balanced_accuracy_at_or_above", np.nan
            )
        )
        != ACCEPTANCE_BALANCED_ACCURACY
        or float(
            policy_acceptance.get("macro_f1_at_or_above", np.nan)
        )
        != ACCEPTANCE_MACRO_F1
    ):
        raise ValueError("Accuracy-development candidate grids changed")
    return contract, contract_path, digest


def _assert_fresh_disjoint_destination(
    destination: Path,
    probability_parent: Path,
    policy_parent: Path,
) -> None:
    output = destination.resolve()
    parents = (probability_parent.resolve(), policy_parent.resolve())
    for parent in parents:
        if output == parent or parent in output.parents or output in parent.parents:
            raise ValueError(
                "Accuracy-development output must be disjoint from both parents"
            )
    if output.exists():
        raise FileExistsError(
            f"Accuracy-development output must be new and absent: {output}"
        )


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
        "parent_name": str(name),
        "parent_run": str(parent),
        "artifact_manifest_verification": verification,
        "required_files": files,
    }


def _indexed(frame: pd.DataFrame, *, name: str) -> pd.DataFrame:
    output = frame.copy()
    if "record_id" not in output:
        raise KeyError(f"{name} is missing record_id")
    output["record_id"] = output["record_id"].astype(str)
    if output["record_id"].duplicated().any():
        raise ValueError(f"{name} contains duplicate record IDs")
    return output.set_index("record_id", drop=False)


def validate_fold_manifest(
    records: pd.DataFrame,
    outer: pd.DataFrame,
    inner: pd.DataFrame,
) -> dict[str, Any]:
    """Validate exact record coverage and connected-group containment."""

    required_records = {"record_id", "cv_group_id"}
    if not required_records.issubset(records):
        raise KeyError("Records are missing record_id or cv_group_id")
    records_check = records.loc[:, ["record_id", "cv_group_id"]].copy()
    records_check["record_id"] = records_check["record_id"].astype(str)
    records_check["cv_group_id"] = records_check["cv_group_id"].astype(str)
    if len(records_check) != 97 or records_check["record_id"].nunique() != 97:
        raise ValueError("Expected exactly 97 unique records")
    if records_check["cv_group_id"].nunique() != 80:
        raise ValueError("Expected exactly 80 connected groups")
    outer_check = outer.copy()
    inner_check = inner.copy()
    for frame in (outer_check, inner_check):
        frame["record_id"] = frame["record_id"].astype(str)
        frame["cv_group_id"] = frame["cv_group_id"].astype(str)
    if len(outer_check) != 970:
        raise ValueError("Outer manifest must contain 970 rows")
    if len(inner_check) != 3880:
        raise ValueError("Inner manifest must contain 3880 rows")
    if outer_check.groupby(["repeat", "record_id"]).size().ne(1).any():
        raise ValueError("Outer manifest does not cover each record once per repeat")
    if (
        outer_check.groupby(["repeat", "cv_group_id"])["fold"]
        .nunique()
        .gt(1)
        .any()
    ):
        raise ValueError("A connected group crosses an outer fold")
    if (
        inner_check.groupby(
            ["outer_repeat", "outer_fold", "cv_group_id"]
        )["inner_fold"]
        .nunique()
        .gt(1)
        .any()
    ):
        raise ValueError("A connected group crosses an inner fold")
    expected_ids = set(records_check["record_id"])
    if set(outer_check["record_id"]) != expected_ids:
        raise ValueError("Outer manifest record IDs differ from records")
    return {
        "status": "pass",
        "n_records": 97,
        "n_connected_groups": 80,
        "n_outer_rows": 970,
        "n_inner_rows": 3880,
        "n_outer_repeats": int(outer_check["repeat"].nunique()),
        "n_outer_folds": int(outer_check["fold"].nunique()),
        "n_inner_folds": int(inner_check["inner_fold"].nunique()),
        "connected_group_containment": True,
    }


def conditional_target_weights(
    q: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return two-class conditional soft targets, non-High weights, and mask."""

    target = np.asarray(q, dtype=float)
    if (
        target.ndim != 2
        or target.shape[1] != 3
        or not np.isfinite(target).all()
        or np.any(target < 0)
        or not np.allclose(target.sum(axis=1), 1.0, atol=1.0e-12, rtol=0)
    ):
        raise ValueError("Expected a finite normalized N x 3 soft target matrix")
    weights = target[:, :2].sum(axis=1)
    positive = weights > 0
    conditional = np.divide(
        target[:, :2],
        weights[:, None],
        out=np.full((len(target), 2), 0.5, dtype=float),
        where=weights[:, None] > 0,
    )
    return conditional, weights, positive


def _frames_equal(left: pd.Series, right: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(
        right
    ):
        return bool(
            np.allclose(
                pd.to_numeric(left, errors="coerce").to_numpy(float),
                pd.to_numeric(right, errors="coerce").to_numpy(float),
                atol=1.0e-12,
                rtol=0,
                equal_nan=True,
            )
        )
    return bool(
        left.astype("string").fillna("__MISSING__").equals(
            right.astype("string").fillna("__MISSING__")
        )
    )


def build_joint_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    conditional_weights: Any,
    *,
    include_polarity: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Fit the conditional feature representation on positive-weight rows.

    The immutable one-increment association-panel registry is not changed.
    Instead, the ionomer and polarity builders are fitted independently on the
    same filtered training rows and their common context transforms are checked
    for identity before the signed polarity coordinate is appended.
    """

    if not isinstance(X_train, pd.DataFrame) or not isinstance(
        X_test, pd.DataFrame
    ):
        raise TypeError("X_train and X_test must be pandas DataFrames")
    weights = np.asarray(conditional_weights, dtype=float).reshape(-1)
    if weights.shape != (len(X_train),):
        raise ValueError("conditional_weights do not align with X_train")
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("conditional_weights must be finite and nonnegative")
    positive = weights > 0
    if int(np.sum(positive)) < 2:
        raise ValueError("At least two positive conditional-weight rows are needed")
    filtered = X_train.iloc[np.flatnonzero(positive)].reset_index(drop=True)

    ionomer_builder = AssociationFeatureBuilder(
        "context_plus_ionomer_ratio",
        rare_min_frequency=RARE_MIN_FREQUENCY,
    ).fit(filtered)
    train = ionomer_builder.transform(filtered).reset_index(drop=True)
    test = ionomer_builder.transform(X_test).reset_index(drop=True)
    blocks = ionomer_builder.get_blocks_out()
    context = list(blocks.get("context", ()))
    formulation = [
        name
        for block, names in blocks.items()
        if block != "context"
        for name in names
    ]
    source_columns = list(ionomer_builder.feature_names_in_.astype(str))
    property_audit: dict[str, Any] | None = None

    if include_polarity:
        property_builder = AssociationFeatureBuilder(
            "context_plus_polarity",
            rare_min_frequency=RARE_MIN_FREQUENCY,
        ).fit(filtered)
        property_train = property_builder.transform(filtered).reset_index(
            drop=True
        )
        property_test = property_builder.transform(X_test).reset_index(drop=True)
        shared = sorted(
            (set(train.columns) & set(property_train.columns))
            - {IONOMER_RATIO_FEATURE, POLARITY_FEATURE}
        )
        for name in shared:
            if not _frames_equal(train[name], property_train[name]) or not _frames_equal(
                test[name], property_test[name]
            ):
                raise AssertionError(
                    f"Independent fold-local context transforms differ for {name}"
                )
        if POLARITY_FEATURE not in property_train:
            raise ValueError(
                "The fold-local polarity coordinate is constant or unavailable"
            )
        train[POLARITY_FEATURE] = property_train[POLARITY_FEATURE].to_numpy(
            float
        )
        test[POLARITY_FEATURE] = property_test[POLARITY_FEATURE].to_numpy(float)
        formulation.append(POLARITY_FEATURE)
        source_columns.extend(
            name
            for name in property_builder.feature_names_in_.astype(str)
            if name not in source_columns
        )
        property_audit = {
            "property_medians": property_builder.property_medians_.tolist(),
            "property_scaler_mean": property_builder.property_scaler_.mean_.tolist(),
            "property_scaler_scale": property_builder.property_scaler_.scale_.tolist(),
            "property_pca_components": (
                property_builder.property_pca_.components_.tolist()
            ),
            "property_pca_sign": float(property_builder.property_pca_sign_),
            "signed_dielectric_loading": float(
                property_builder.property_pca_.components_[0, -1]
                * property_builder.property_pca_sign_
            ),
        }
        if property_audit["signed_dielectric_loading"] < -1.0e-15:
            raise AssertionError("Property-coordinate sign anchor is reversed")

    if not context or not formulation:
        raise ValueError("Joint conditional context/formulation blocks are empty")
    if len(formulation) != (2 if include_polarity else 1):
        raise ValueError(
            "Required conditional formulation features did not survive the fold"
        )
    engineered_blocks = {
        "context": tuple(context),
        "formulation_joint": tuple(formulation),
    }
    flattened = [name for names in engineered_blocks.values() for name in names]
    if set(flattened) != set(train.columns) or len(flattened) != len(
        set(flattened)
    ):
        raise AssertionError("Joint feature blocks are not exhaustive and disjoint")
    numeric = tuple(train.select_dtypes(include=[np.number]).columns.astype(str))
    categorical = tuple(name for name in train.columns if name not in numeric)
    if list(train.columns) != list(test.columns):
        raise AssertionError("Joint train/test engineered columns differ")
    if not np.isfinite(train.loc[:, list(numeric)].to_numpy(float)).all():
        raise ValueError("Joint training numeric features are non-finite")
    if not np.isfinite(test.loc[:, list(numeric)].to_numpy(float)).all():
        raise ValueError("Joint test numeric features are non-finite")
    audit = {
        "status": "complete",
        "include_polarity": bool(include_polarity),
        "n_train_records_before_zero_weight_filter": int(len(X_train)),
        "n_zero_weight_records_excluded_before_feature_fit": int(
            np.sum(~positive)
        ),
        "zero_weight_records_excluded_before_feature_fit": True,
        "n_train_records": int(len(train)),
        "n_test_records": int(len(test)),
        "source_columns": source_columns,
        "engineered_feature_names": list(map(str, train.columns)),
        "numeric_features": list(numeric),
        "categorical_features": list(categorical),
        "blocks": {
            block: list(map(str, names))
            for block, names in engineered_blocks.items()
        },
        "block_weights": {"context": 0.5, "formulation_joint": 0.5},
        "property": property_audit,
        "feature_engineering_fit_scope": (
            "positive_conditional_weight_training_rows_only"
        ),
        "posterior_argmax_used": False,
    }
    return train, test, audit


def _k_smallest_mean(distances: np.ndarray, k: int) -> np.ndarray:
    values = np.asarray(distances, dtype=float)
    if values.ndim != 2 or values.shape[1] < int(k):
        raise ValueError("Not enough external records for Gower novelty")
    selected = np.partition(values, int(k) - 1, axis=1)[:, : int(k)]
    if not np.isfinite(selected).all():
        raise ValueError("Gower novelty contains no finite external neighbor")
    return np.mean(selected, axis=1)


def build_high_features(
    X_train: pd.DataFrame,
    train_groups: Sequence[str],
    X_test: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
]:
    """Build H0 and H1 from one fold-local polarity builder."""

    groups = np.asarray(list(map(str, train_groups)), dtype=object)
    if groups.shape != (len(X_train),):
        raise ValueError("Training groups do not align with High features")
    builder = AssociationFeatureBuilder(
        "context_plus_polarity",
        rare_min_frequency=RARE_MIN_FREQUENCY,
    ).fit(X_train)
    engineered_train = builder.transform(X_train).reset_index(drop=True)
    engineered_test = builder.transform(X_test).reset_index(drop=True)
    if POLARITY_FEATURE not in engineered_train:
        raise ValueError("Signed polarity coordinate did not survive this fold")
    distance_model = GowerKNeighborsRegressor(
        n_neighbors=1,
        distance_power=1.0,
        numeric_features=builder.numeric_columns_out_,
        categorical_features=builder.categorical_columns_out_,
        blocks=builder.get_blocks_out(),
        epsilon=EPSILON,
    ).fit(engineered_train, np.zeros(len(engineered_train), dtype=float))
    train_distances = distance_model._pairwise_distances(engineered_train)
    train_distances[groups[:, None] == groups[None, :]] = np.inf
    test_distances = distance_model._pairwise_distances(engineered_test)
    train_novelty = _k_smallest_mean(train_distances, NOVELTY_NEIGHBORS)
    test_novelty = _k_smallest_mean(test_distances, NOVELTY_NEIGHBORS)
    train_polarity = engineered_train[POLARITY_FEATURE].to_numpy(float)
    test_polarity = engineered_test[POLARITY_FEATURE].to_numpy(float)
    h0_train = pd.DataFrame({"gower_novelty": train_novelty})
    h0_test = pd.DataFrame({"gower_novelty": test_novelty})
    h1_train = pd.DataFrame(
        {
            "gower_novelty": train_novelty,
            POLARITY_FEATURE: train_polarity,
        }
    )
    h1_test = pd.DataFrame(
        {
            "gower_novelty": test_novelty,
            POLARITY_FEATURE: test_polarity,
        }
    )
    audit = {
        "status": "complete",
        "builder_panel": "context_plus_polarity",
        "one_builder_used_for_novelty_and_signed_coordinate": True,
        "novelty_neighbors": NOVELTY_NEIGHBORS,
        "same_connected_group_excluded_from_training_novelty": True,
        "source_columns": list(builder.feature_names_in_.astype(str)),
        "engineered_feature_names": list(
            builder.get_feature_names_out().astype(str)
        ),
        "H0_numeric_features": ["gower_novelty"],
        "H1_numeric_features": ["gower_novelty", POLARITY_FEATURE],
        "property_medians": builder.property_medians_.tolist(),
        "property_scaler_mean": builder.property_scaler_.mean_.tolist(),
        "property_scaler_scale": builder.property_scaler_.scale_.tolist(),
        "property_pca_components": builder.property_pca_.components_.tolist(),
        "property_pca_sign": float(builder.property_pca_sign_),
        "signed_dielectric_loading": float(
            builder.property_pca_.components_[0, -1]
            * builder.property_pca_sign_
        ),
        "training_novelty_minimum": float(np.min(train_novelty)),
        "training_novelty_maximum": float(np.max(train_novelty)),
        "test_novelty_minimum": float(np.min(test_novelty)),
        "test_novelty_maximum": float(np.max(test_novelty)),
        "feature_engineering_fit_scope": "supplied_training_rows_only",
    }
    if audit["signed_dielectric_loading"] < -1.0e-15:
        raise AssertionError("High-feature property sign anchor is reversed")
    return h0_train, h0_test, h1_train, h1_test, audit


def combine_hybrid(p_high: Any, conditional: Any) -> np.ndarray:
    """Compose an unconditional High probability with a Low/I conditional."""

    high = np.asarray(p_high, dtype=float).reshape(-1)
    conditional_probability = np.asarray(conditional, dtype=float)
    if conditional_probability.shape != (len(high), 2):
        raise ValueError("conditional must be N x 2 and align with p_high")
    if (
        not np.isfinite(high).all()
        or np.any(high < 0)
        or np.any(high > 1)
        or not np.isfinite(conditional_probability).all()
        or np.any(conditional_probability < 0)
        or not np.allclose(
            conditional_probability.sum(axis=1),
            1.0,
            atol=1.0e-12,
            rtol=0,
        )
    ):
        raise ValueError("High or conditional probabilities are invalid")
    output = np.column_stack(
        [
            (1.0 - high) * conditional_probability[:, 0],
            (1.0 - high) * conditional_probability[:, 1],
            high,
        ]
    )
    probability_matrix_audit(output)
    return output


def _fit_conditional_gower(
    train_features: pd.DataFrame,
    targets: np.ndarray,
    weights: np.ndarray,
    test_features: pd.DataFrame,
    feature_audit: Mapping[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    numeric = tuple(map(str, feature_audit["numeric_features"]))
    categorical = tuple(map(str, feature_audit["categorical_features"]))
    blocks = {
        str(block): tuple(map(str, names))
        for block, names in dict(feature_audit["blocks"]).items()
    }
    component_predictions: dict[int, np.ndarray] = {}
    for count in GOWER_NEIGHBORS:
        estimator = SoftGowerKNeighborsClassifier(
            numeric_columns=numeric,
            categorical_columns=categorical,
            class_names=CLASS_LABELS[:2],
            blocks=blocks,
            block_weights={"context": 0.5, "formulation_joint": 0.5},
            feature_weights=None,
            n_neighbors=int(count),
            distance_power=DISTANCE_POWER,
            epsilon=EPSILON,
            neighbor_mode="knn",
            bandwidth=1.0,
        ).fit(train_features, targets, sample_weight=weights)
        component_predictions[int(count)] = estimator.predict_proba(
            test_features
        )
    prediction = np.mean(
        np.stack(
            [component_predictions[count] for count in GOWER_NEIGHBORS],
            axis=0,
        ),
        axis=0,
    )
    prediction = normalize_probabilities(prediction)
    return prediction, {
        "status": "complete",
        "estimator": "direct_binary_multiscale_soft_gower",
        "neighbors": list(GOWER_NEIGHBORS),
        "component_weights": {
            str(count): float(1.0 / len(GOWER_NEIGHBORS))
            for count in GOWER_NEIGHBORS
        },
        "distance_power": DISTANCE_POWER,
        "epsilon": EPSILON,
        "block_weights": {"context": 0.5, "formulation_joint": 0.5},
        "n_train_records": int(len(train_features)),
        "n_test_records": int(len(test_features)),
        "total_sample_weight": float(np.sum(weights)),
        "probability_audit": probability_matrix_audit(prediction),
        "posterior_argmax_used": False,
    }


def _fit_conditional_map(
    train_features: pd.DataFrame,
    targets: np.ndarray,
    weights: np.ndarray,
    test_features: pd.DataFrame,
    feature_audit: Mapping[str, Any],
    *,
    feature_prior_scale: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    estimator = GaussianMAPSoftmaxClassifier(
        numeric_columns=tuple(map(str, feature_audit["numeric_features"])),
        categorical_columns=tuple(
            map(str, feature_audit["categorical_features"])
        ),
        class_names=CLASS_LABELS[:2],
        feature_prior_scale=float(feature_prior_scale),
        intercept_prior_scale=5.0,
        max_iter=1000,
        tolerance=1.0e-8,
    ).fit(train_features, targets, sample_weight=weights)
    if estimator.fit_status_ != "complete":
        raise RuntimeError(
            "Gaussian-MAP conditional optimizer did not converge: "
            f"{estimator.optimization_audit_}"
        )
    prediction = estimator.predict_proba(test_features)
    probability_matrix_audit(prediction)
    return prediction, {
        "status": "complete",
        "estimator": "gaussian_map_soft_binary_logistic",
        "feature_prior_scale": float(feature_prior_scale),
        "intercept_prior_scale": 5.0,
        "n_train_records": int(len(train_features)),
        "n_test_records": int(len(test_features)),
        "total_sample_weight": float(np.sum(weights)),
        "optimization": _jsonable(estimator.optimization_audit_),
        "probability_audit": probability_matrix_audit(prediction),
        "posterior_argmax_used": False,
    }


def _fit_high_gate(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    *,
    penalty: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit PRESTO with a dynamic one- or two-coordinate numeric panel."""

    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("High-gate train/test columns differ")
    numeric = tuple(map(str, X_train.columns))
    if numeric not in {
        ("gower_novelty",),
        ("gower_novelty", POLARITY_FEATURE),
    }:
        raise ValueError(f"Unexpected High-gate numeric panel: {numeric}")
    estimator = SoftFusedContinuationRatioClassifier(
        numeric_columns=numeric,
        categorical_columns=(),
        class_names=CLASS_LABELS,
        penalty=float(penalty),
        ridge=1.0e-6,
        l1_smoothing=1.0e-6,
        max_iter=2000,
        tolerance=1.0e-9,
    ).fit(X_train, y_train)
    if estimator.fit_status_ != "complete":
        raise RuntimeError(
            "Dynamic PRESTO candidate did not converge: "
            f"{estimator.optimization_audit_}"
        )
    prediction = estimator.predict_proba(X_test)
    probability_matrix_audit(prediction)
    audit = dict(estimator.optimization_audit_)
    audit.update(
        {
            "numeric_columns": list(numeric),
            "penalty": float(penalty),
            "posterior_argmax_used": False,
        }
    )
    return prediction, audit


def _safe_log_loss(
    q: np.ndarray,
    p: np.ndarray,
    weights: np.ndarray,
) -> float:
    prediction = np.clip(np.asarray(p, dtype=float), 1.0e-15, 1.0)
    target = np.asarray(q, dtype=float)
    sample = np.asarray(weights, dtype=float)
    return -float(
        np.sum(sample[:, None] * target * np.log(prediction))
        / np.sum(sample)
    )


def _weighted_brier(
    q: np.ndarray,
    p: np.ndarray,
    weights: np.ndarray,
) -> float:
    error = np.sum(np.square(np.asarray(p, dtype=float) - np.asarray(q, dtype=float)), axis=1)
    return float(np.average(error, weights=np.asarray(weights, dtype=float)))


def _conditional_prediction(probabilities: np.ndarray) -> np.ndarray:
    p = np.asarray(probabilities, dtype=float)
    non_high = p[:, :2].sum(axis=1)
    return np.divide(
        p[:, :2],
        non_high[:, None],
        out=np.full((len(p), 2), 0.5, dtype=float),
        where=non_high[:, None] > 0,
    )


def _inner_probability_metrics(frame: pd.DataFrame) -> dict[str, float]:
    weights = _fold_equal_weights(frame["inner_fold"].to_numpy(int))
    q = frame.loc[:, Q_COLUMNS].to_numpy(float)
    p = frame.loc[:, P_COLUMNS].to_numpy(float)
    q_conditional, q_non_high, positive = conditional_target_weights(q)
    p_conditional = _conditional_prediction(p)
    conditional_weights = weights * q_non_high
    if not np.any(conditional_weights > 0):
        raise ValueError("Inner candidate has no conditional target mass")
    return {
        "full_soft_log_loss": _safe_log_loss(q, p, weights),
        "multiclass_brier": _weighted_brier(q, p, weights),
        "conditional_soft_log_loss": _safe_log_loss(
            q_conditional[positive],
            p_conditional[positive],
            conditional_weights[positive],
        ),
        "conditional_brier": _weighted_brier(
            q_conditional[positive],
            p_conditional[positive],
            conditional_weights[positive],
        ),
    }


def _inner_conditional_metrics(frame: pd.DataFrame) -> dict[str, float]:
    required = {
        "inner_fold",
        *Q_COLUMNS,
        "p_conditional_low",
        "p_conditional_intermediate",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f"Conditional inner OOF is missing columns: {missing}")
    fold_weights = _fold_equal_weights(frame["inner_fold"].to_numpy(int))
    q = frame.loc[:, Q_COLUMNS].to_numpy(float)
    q_conditional, q_non_high, positive = conditional_target_weights(q)
    p_conditional = frame.loc[
        :, ["p_conditional_low", "p_conditional_intermediate"]
    ].to_numpy(float)
    probability_matrix_audit(p_conditional)
    weights = fold_weights * q_non_high
    return {
        "conditional_soft_log_loss": _safe_log_loss(
            q_conditional[positive],
            p_conditional[positive],
            weights[positive],
        ),
        "conditional_brier": _weighted_brier(
            q_conditional[positive],
            p_conditional[positive],
            weights[positive],
        ),
    }


def _select_high_penalty(
    candidate_oof: pd.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for penalty, frame in candidate_oof.groupby("penalty", sort=True):
        weights = _fold_equal_weights(frame["inner_fold"].to_numpy(int))
        q_high = frame["q_high_off"].to_numpy(float)
        p_high = np.clip(
            frame["p_high_off"].to_numpy(float), 1.0e-15, 1.0 - 1.0e-15
        )
        high_loss = -float(
            np.sum(
                weights
                * (
                    q_high * np.log(p_high)
                    + (1.0 - q_high) * np.log(1.0 - p_high)
                )
            )
            / np.sum(weights)
        )
        rows.append(
            {
                "penalty": float(penalty),
                "high_bernoulli_soft_log_loss": high_loss,
                "high_brier": float(
                    np.average(np.square(p_high - q_high), weights=weights)
                ),
                "fit_failures": int(
                    frame.get("fit_failed", pd.Series(False, index=frame.index))
                    .astype(bool)
                    .sum()
                ),
            }
        )
    metrics = pd.DataFrame(rows)
    valid = metrics.loc[metrics["fit_failures"].eq(0)].copy()
    if valid.empty:
        raise RuntimeError("All High-gate penalty candidates failed")
    selected = valid.sort_values(
        ["high_bernoulli_soft_log_loss", "high_brier", "penalty"],
        ascending=[True, True, False],
        kind="stable",
    ).iloc[0]
    metrics["selected"] = np.isclose(
        metrics["penalty"].to_numpy(float),
        float(selected["penalty"]),
        atol=0,
        rtol=0,
    )
    return _jsonable(selected.to_dict()), metrics


def _select_map_scale(
    candidate_oof: pd.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for scale, frame in candidate_oof.groupby("feature_prior_scale", sort=True):
        metrics = _inner_conditional_metrics(frame)
        rows.append(
            {
                "feature_prior_scale": float(scale),
                "conditional_soft_log_loss": metrics[
                    "conditional_soft_log_loss"
                ],
                "conditional_brier": metrics["conditional_brier"],
                "fit_failures": int(
                    frame.get("fit_failed", pd.Series(False, index=frame.index))
                    .astype(bool)
                    .sum()
                ),
            }
        )
    table = pd.DataFrame(rows)
    valid = table.loc[table["fit_failures"].eq(0)].copy()
    if valid.empty:
        raise RuntimeError("All Gaussian-MAP prior-scale candidates failed")
    selected = valid.sort_values(
        [
            "conditional_soft_log_loss",
            "conditional_brier",
            "feature_prior_scale",
        ],
        ascending=[True, True, True],
        kind="stable",
    ).iloc[0]
    table["selected"] = np.isclose(
        table["feature_prior_scale"].to_numpy(float),
        float(selected["feature_prior_scale"]),
        atol=0,
        rtol=0,
    )
    return _jsonable(selected.to_dict()), table


def select_architecture(metrics: pd.DataFrame) -> dict[str, Any]:
    """Select one fixed arm without reading outer or modal labels."""

    required = {
        "candidate_id",
        "full_soft_log_loss",
        "multiclass_brier",
        "conditional_soft_log_loss",
        "complexity_rank",
        "fit_failures",
    }
    missing = sorted(required - set(metrics.columns))
    if missing:
        raise KeyError(f"Architecture metrics are missing columns: {missing}")
    if (
        "outer_test_used_for_selection" in metrics
        and metrics["outer_test_used_for_selection"].astype(bool).any()
    ):
        raise ValueError("Architecture selection received outer-test information")
    forbidden_tokens = (
        "modal",
        "hard_label",
        "outer_label",
        "outer_target",
        "true_class",
        "balanced_accuracy",
        "macro_f1",
        "confusion",
        "correct",
    )
    forbidden = [
        name
        for name in metrics
        if any(token in str(name).lower() for token in forbidden_tokens)
    ]
    if forbidden:
        raise ValueError(
            f"Architecture selection cannot receive modal columns: {forbidden}"
        )
    frame = metrics.copy()
    frame = frame.loc[frame["fit_failures"].astype(int).eq(0)].copy()
    if frame.empty:
        raise RuntimeError("No valid architecture candidate remains")
    if not set(frame["candidate_id"].astype(str)).issubset(set(FIXED_ARMS)):
        raise ValueError("Architecture selection received a non-fixed candidate")
    selected = frame.sort_values(
        [
            "full_soft_log_loss",
            "multiclass_brier",
            "conditional_soft_log_loss",
            "complexity_rank",
            "candidate_id",
        ],
        ascending=[True, True, True, True, True],
        kind="stable",
    ).iloc[0]
    return _jsonable(selected.to_dict())


def select_dual_thresholds(
    inner_oof: pd.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Jointly select architecture and High/I thresholds on inner OOF."""

    required = {
        "candidate_id",
        "inner_fold",
        *Q_COLUMNS,
        *P_COLUMNS,
    }
    missing = sorted(required - set(inner_oof.columns))
    if missing:
        raise KeyError(f"Dual-threshold input is missing columns: {missing}")
    if (
        "outer_test_used_for_selection" in inner_oof
        and inner_oof["outer_test_used_for_selection"].astype(bool).any()
    ):
        raise ValueError("Dual-threshold selection received outer-test information")
    forbidden_tokens = (
        "modal",
        "hard_label",
        "outer_label",
        "outer_target",
        "true_class",
        "balanced_accuracy",
        "macro_f1",
        "confusion",
        "correct",
    )
    forbidden = [
        name
        for name in inner_oof
        if any(token in str(name).lower() for token in forbidden_tokens)
    ]
    if forbidden:
        raise ValueError(
            f"Dual-threshold selection cannot receive modal columns: {forbidden}"
        )
    rows: list[dict[str, Any]] = []
    candidate_ids = tuple(sorted(inner_oof["candidate_id"].astype(str).unique()))
    if candidate_ids != (NESTED_MODEL,):
        raise ValueError(
            "Dual thresholds must operate only on the probability-objective "
            "nested_selected architecture"
        )
    for candidate_id, frame in inner_oof.groupby("candidate_id", sort=True):
        weights = _fold_equal_weights(frame["inner_fold"].to_numpy(int))
        q = frame.loc[:, Q_COLUMNS].to_numpy(float)
        p = frame.loc[:, P_COLUMNS].to_numpy(float)
        conditional_intermediate = _conditional_prediction(p)[:, 1]
        for high_threshold in HIGH_THRESHOLDS:
            predicted_high = p[:, 2] >= float(high_threshold)
            high_fp = float(
                np.sum(weights * (1.0 - q[:, 2]) * predicted_high)
            )
            high_tn = float(
                np.sum(weights * (1.0 - q[:, 2]) * (~predicted_high))
            )
            high_fpr = high_fp / (high_fp + high_tn)
            for intermediate_threshold in INTERMEDIATE_THRESHOLDS:
                decision = np.zeros(len(frame), dtype=int)
                decision[
                    (~predicted_high)
                    & (
                        conditional_intermediate
                        >= float(intermediate_threshold)
                    )
                ] = 1
                decision[predicted_high] = 2
                positions = np.arange(len(frame))
                expected_accuracy = float(
                    np.sum(weights * q[positions, decision])
                    / np.sum(weights)
                )
                recalls: list[float] = []
                for class_index in range(3):
                    denominator = float(
                        np.sum(weights * q[:, class_index])
                    )
                    numerator = float(
                        np.sum(
                            weights
                            * q[:, class_index]
                            * (decision == class_index)
                        )
                    )
                    recalls.append(
                        numerator / denominator if denominator > 0 else 0.0
                    )
                rows.append(
                    {
                        "candidate_id": str(candidate_id),
                        "selected_high_threshold": float(high_threshold),
                        "selected_intermediate_threshold": float(
                            intermediate_threshold
                        ),
                        "posterior_expected_hard_accuracy": expected_accuracy,
                        "soft_balanced_accuracy": float(np.mean(recalls)),
                        "soft_high_recall": float(recalls[2]),
                        "soft_high_false_positive_rate": float(high_fpr),
                        "passes_expected_fpr_cap": bool(
                            high_fpr
                            <= EXPECTED_HIGH_FPR_CAP + TIE_TOLERANCE
                        ),
                    }
                )
    grid = pd.DataFrame(rows)
    eligible = grid.loc[grid["passes_expected_fpr_cap"]].copy()
    if eligible.empty:
        raise RuntimeError("No dual-threshold candidate satisfies the High FPR cap")
    selected = eligible.sort_values(
        [
            "posterior_expected_hard_accuracy",
            "soft_balanced_accuracy",
            "soft_high_recall",
            "soft_high_false_positive_rate",
            "selected_high_threshold",
            "selected_intermediate_threshold",
            "candidate_id",
        ],
        ascending=[False, False, False, True, False, False, True],
        kind="stable",
    ).iloc[0]
    grid["selected"] = (
        grid["candidate_id"].astype(str).eq(str(selected["candidate_id"]))
        & np.isclose(
            grid["selected_high_threshold"].to_numpy(float),
            float(selected["selected_high_threshold"]),
            atol=0,
            rtol=0,
        )
        & np.isclose(
            grid["selected_intermediate_threshold"].to_numpy(float),
            float(selected["selected_intermediate_threshold"]),
            atol=0,
            rtol=0,
        )
    )
    if int(grid["selected"].sum()) != 1:
        raise AssertionError("Dual-threshold selector did not choose exactly one row")
    return _jsonable(selected.to_dict()), grid


def aggregate_mean_margins(policy_oof: pd.DataFrame) -> pd.DataFrame:
    """Aggregate split thresholds through mean probability-minus-threshold margins."""

    required = {
        "record_id",
        "cv_group_id",
        "candidate_id",
        "decision_policy",
        *Q_COLUMNS,
        *P_COLUMNS,
        "selected_high_threshold",
        "high_score",
        "high_margin",
        "conditional_intermediate_probability",
        "selected_intermediate_threshold",
        "intermediate_margin",
    }
    missing = sorted(required - set(policy_oof.columns))
    if missing:
        raise KeyError(f"Mean-margin input is missing columns: {missing}")
    aggregation = (
        policy_oof.groupby(
            ["candidate_id", "decision_policy", "record_id", "cv_group_id"],
            as_index=False,
            sort=True,
        )
        .agg(
            {
                **{column: "mean" for column in Q_COLUMNS},
                **{column: "mean" for column in P_COLUMNS},
                "selected_high_threshold": "mean",
                "high_score": "mean",
                "high_margin": "mean",
                "conditional_intermediate_probability": "mean",
                "selected_intermediate_threshold": "mean",
                "intermediate_margin": "mean",
            }
        )
    )
    high = aggregation["high_margin"].to_numpy(float) >= 0.0
    intermediate = (
        (~high) & (aggregation["intermediate_margin"].to_numpy(float) >= 0.0)
    )
    decision = np.zeros(len(aggregation), dtype=int)
    decision[intermediate] = 1
    decision[high] = 2
    aggregation["record_aggregation_rule"] = (
        "high_if_mean_pHigh_minus_tHigh_nonnegative_then_"
        "intermediate_if_mean_pIntermediateConditional_minus_tIntermediate_"
        "nonnegative"
    )
    aggregation["predicted_class_index"] = decision
    aggregation["predicted_class"] = [
        CLASS_LABELS[int(value)] for value in decision
    ]
    aggregation["predicted_high"] = high
    return aggregation


def validate_oof(
    frame: pd.DataFrame,
    expected_models: Sequence[str] = MAIN_MODELS,
    expected_repeats: int = 10,
    outer_manifest: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Validate model coverage, probability simplex, and OOF uniqueness."""

    model_column = (
        "evaluation_model" if "evaluation_model" in frame else "candidate_id"
    )
    required = {
        model_column,
        "repeat",
        "fold",
        "record_id",
        "cv_group_id",
        *Q_COLUMNS,
        *P_COLUMNS,
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f"OOF table is missing columns: {missing}")
    expected = tuple(map(str, expected_models))
    observed = tuple(sorted(frame[model_column].astype(str).unique()))
    if set(observed) != set(expected):
        raise ValueError(
            f"OOF models changed: expected={sorted(expected)}, observed={list(observed)}"
        )
    if frame.duplicated(
        [model_column, "repeat", "fold", "record_id"]
    ).any():
        raise ValueError("OOF model/split/record keys are not unique")
    if frame.groupby(
        [model_column, "repeat", "record_id"], sort=False
    ).size().ne(1).any():
        raise ValueError(
            "Each model/record must have exactly one genuine outer-test row "
            "per repeat"
        )
    expected_rows = 97 * int(expected_repeats) * len(expected)
    if len(frame) != expected_rows:
        raise ValueError(
            f"OOF row count changed: expected={expected_rows}, actual={len(frame)}"
        )
    coverage = frame.groupby([model_column, "record_id"])["repeat"].nunique()
    if frame.groupby(model_column)["record_id"].nunique().ne(97).any():
        raise ValueError("Every OOF model must cover exactly 97 record IDs")
    if frame.groupby([model_column, "repeat"])["record_id"].nunique().ne(97).any():
        raise ValueError("Every OOF model/repeat must cover all 97 records")
    if not coverage.eq(int(expected_repeats)).all():
        raise ValueError("OOF repeat coverage changed")
    manifest_exact = outer_manifest is not None
    if outer_manifest is not None:
        manifest = outer_manifest.loc[
            :, ["repeat", "fold", "record_id", "cv_group_id"]
        ].copy()
        manifest["record_id"] = manifest["record_id"].astype(str)
        manifest["cv_group_id"] = manifest["cv_group_id"].astype(str)
        manifest = manifest.sort_values(
            ["repeat", "record_id"], kind="stable"
        ).reset_index(drop=True)
        if manifest.duplicated(["repeat", "record_id"]).any():
            raise ValueError("Outer manifest is not unique by repeat/record")
        for model, model_frame in frame.groupby(model_column, sort=False):
            observed_rows = model_frame.loc[
                :, ["repeat", "fold", "record_id", "cv_group_id"]
            ].copy()
            observed_rows["record_id"] = observed_rows["record_id"].astype(str)
            observed_rows["cv_group_id"] = observed_rows["cv_group_id"].astype(str)
            observed_rows = observed_rows.sort_values(
                ["repeat", "record_id"], kind="stable"
            ).reset_index(drop=True)
            try:
                pd.testing.assert_frame_equal(
                    observed_rows,
                    manifest,
                    check_dtype=False,
                    check_exact=True,
                )
            except AssertionError as error:
                raise ValueError(
                    f"OOF rows for {model} do not exactly replay the outer "
                    "test manifest"
                ) from error
    probability_audit = probability_matrix_audit(
        frame.loc[:, P_COLUMNS].to_numpy(float)
    )
    return {
        "status": "pass",
        "model_column": model_column,
        "models": list(expected),
        "n_rows": int(len(frame)),
        "expected_repeats": int(expected_repeats),
        "exactly_one_outer_test_prediction_per_model_record_repeat": True,
        "outer_manifest_exact": bool(manifest_exact),
        "probability_audit": probability_audit,
    }


def _candidate_registry() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for candidate_id in FIXED_ARMS:
        high_id = candidate_id[:2]
        conditional_id = candidate_id[2:]
        rows.append(
            {
                "candidate_id": candidate_id,
                "candidate_type": "fixed_probability_architecture",
                "high_feature_set": HIGH_FEATURE_NAMES[high_id],
                "conditional_model": CONDITIONAL_MODEL_NAMES[conditional_id],
                "eligible_for_architecture_selection": True,
                "complexity_rank": int(COMPLEXITY_RANK[candidate_id]),
                "analysis_role": (
                    "exact_active_probability_comparator"
                    if candidate_id == "H0C0"
                    else "fixed_development_candidate"
                ),
            }
        )
    rows.append(
        {
            "candidate_id": NESTED_MODEL,
            "candidate_type": "nested_probability_architecture",
            "high_feature_set": "selected_inside_outer_training",
            "conditional_model": "selected_inside_outer_training",
            "eligible_for_architecture_selection": False,
            "complexity_rank": -1,
            "analysis_role": "primary_probability_objective_adaptive_output",
        }
    )
    rows.append(
        {
            "candidate_id": IONOMER_CONTROL,
            "candidate_type": "conditional_control",
            "high_feature_set": "not_applicable",
            "conditional_model": "binary_multiscale_gower_ionomer_only",
            "eligible_for_architecture_selection": False,
            "complexity_rank": -1,
            "analysis_role": "noneligible_reparameterization_control",
        }
    )
    return pd.DataFrame(rows)


def candidate_registry() -> pd.DataFrame:
    """Return the immutable candidate registry used by the packaged runner."""

    return _candidate_registry().copy()


def _feature_registry() -> pd.DataFrame:
    """Describe every coordinate fitted or inherited by the experiment.

    This registry is descriptive only.  It does not extend the frozen
    association-panel registry and is never read by a model or selector.
    """

    rows: list[dict[str, Any]] = []
    for source in CONTEXT_SOURCES:
        rows.append(
            {
                "feature_id": str(source),
                "feature_family": "context",
                "raw_source_columns": str(source),
                "construction": (
                    "AssociationFeatureBuilder fold-local context transform: "
                    "numeric imputation or categorical pooling, followed by "
                    "constant-feature removal"
                ),
                "fit_scope": "corresponding inner or outer training fold",
                "conditional_zero_mass_excluded_before_fit": True,
                "high_gate_use": "H1 novelty-distance context",
                "conditional_use": "C1; C2; ionomer-only control",
                "gower_block": "context",
                "gower_block_weight": 0.5,
                "within_block_weight": "equal over surviving context features",
                "registry_role": "predictor",
            }
        )
    rows.extend(
        [
            {
                "feature_id": IONOMER_RATIO_FEATURE,
                "feature_family": "formulation",
                "raw_source_columns": ";".join(
                    ENGINEERED_FEATURE_SOURCES[IONOMER_RATIO_FEATURE]
                ),
                "construction": "log1p of the nonnegative ionomer-to-solvent ratio",
                "fit_scope": (
                    "separate AssociationFeatureBuilder fitted on positive "
                    "non-High-mass training rows"
                ),
                "conditional_zero_mass_excluded_before_fit": True,
                "high_gate_use": "none",
                "conditional_use": "C1; C2; ionomer-only control",
                "gower_block": "formulation_joint",
                "gower_block_weight": 0.5,
                "within_block_weight": (
                    "0.5 in C1; 1.0 in ionomer-only control; not applicable to C2"
                ),
                "registry_role": "predictor",
            },
            {
                "feature_id": POLARITY_FEATURE,
                "feature_family": "formulation_property",
                "raw_source_columns": ";".join(
                    ENGINEERED_FEATURE_SOURCES[POLARITY_FEATURE]
                ),
                "construction": (
                    "training-fold median imputation, standardization, "
                    "one-component PCA, sign anchored to a nonnegative "
                    "dielectric loading"
                ),
                "fit_scope": (
                    "separately fitted within each High-gate and conditional "
                    "inner or outer training fold"
                ),
                "conditional_zero_mass_excluded_before_fit": True,
                "high_gate_use": "H1 signed coordinate and novelty distance",
                "conditional_use": "C1; C2",
                "gower_block": "formulation_joint",
                "gower_block_weight": 0.5,
                "within_block_weight": "0.5 in C1; not applicable to C2",
                "registry_role": "predictor",
            },
            {
                "feature_id": "gower_novelty",
                "feature_family": "derived_high_gate",
                "raw_source_columns": (
                    "fold-local context_plus_polarity engineered coordinates"
                ),
                "construction": (
                    "mean Gower distance to five nearest training records; "
                    "same connected group excluded for training-row novelty"
                ),
                "fit_scope": "corresponding inner or outer High-gate training fold",
                "conditional_zero_mass_excluded_before_fit": False,
                "high_gate_use": "H0 inherited novelty; H1 newly fitted novelty",
                "conditional_use": "none",
                "gower_block": "not_applicable",
                "gower_block_weight": np.nan,
                "within_block_weight": "not_applicable",
                "registry_role": "predictor",
            },
        ]
    )
    registry = pd.DataFrame(rows)
    if registry["feature_id"].duplicated().any():
        raise AssertionError("Feature-construction registry IDs are not unique")
    return registry


def feature_registry() -> pd.DataFrame:
    """Return the descriptive feature-construction registry."""

    return _feature_registry().copy()


def _load_parent_tables(
    probability_parent: Path,
    policy_parent: Path,
) -> dict[str, pd.DataFrame]:
    paths = {
        "records": probability_parent / "inputs" / "records.csv",
        "labels": probability_parent
        / "registry"
        / "contiguous_three_class_soft_labels.csv",
        "outer": probability_parent / "folds" / "outer_split_manifest.csv",
        "inner": probability_parent / "folds" / "inner_split_manifest.csv",
        "probability_oof": probability_parent
        / "analyses"
        / "oof_probabilities.csv",
        "presto_inner": probability_parent
        / "analyses"
        / "presto_inner_oof_candidates.csv",
        "direct_inner": probability_parent
        / "analyses"
        / "direct_gower_inner_oof.csv",
        "probability_selections": probability_parent
        / "analyses"
        / "outer_selections.csv",
        "policy_oof": policy_parent / "analyses" / "policy_oof_decisions.csv",
        "policy_selections": policy_parent
        / "analyses"
        / "outer_selections.csv",
    }
    tables = {name: pd.read_csv(path) for name, path in paths.items()}
    for name, frame in tables.items():
        if "record_id" in frame:
            frame["record_id"] = frame["record_id"].astype(str)
        if "cv_group_id" in frame:
            frame["cv_group_id"] = frame["cv_group_id"].astype(str)
    validate_fold_manifest(tables["records"], tables["outer"], tables["inner"])
    labels = tables["labels"]
    q = labels.loc[:, Q_COLUMNS].to_numpy(float)
    if (
        len(labels) != 97
        or labels["record_id"].nunique() != 97
        or not np.isfinite(q).all()
        or np.any(q < 0)
        or not np.allclose(q.sum(axis=1), 1.0, atol=1.0e-12, rtol=0)
    ):
        raise ValueError("Immutable parent soft labels are invalid")

    probability_oof = tables["probability_oof"]
    hybrid = probability_oof.loc[
        probability_oof["evaluation_model"].astype(str).eq(PRESTO_HYBRID_MODEL)
    ].copy()
    if (
        len(hybrid) != 970
        or hybrid.duplicated(["repeat", "fold", "record_id"]).any()
    ):
        raise ValueError("Inherited hybrid OOF coverage changed")
    probability_matrix_audit(hybrid.loc[:, P_COLUMNS].to_numpy(float))

    presto_inner = tables["presto_inner"]
    if (
        len(presto_inner) != 3880 * len(PENALTY_GRID)
        or set(np.round(presto_inner["penalty"].unique(), 12))
        != set(np.round(PENALTY_GRID, 12))
    ):
        raise ValueError("Inherited H0 inner candidates changed")
    direct_inner = tables["direct_inner"]
    if (
        len(direct_inner) != 3880
        or direct_inner.duplicated(
            ["repeat", "fold", "inner_fold", "record_id"]
        ).any()
    ):
        raise ValueError("Inherited C0 inner OOF coverage changed")

    policy = tables["policy_oof"].loc[
        tables["policy_oof"]["decision_policy"]
        .astype(str)
        .eq(ACTIVE_PRIMARY_POLICY)
    ].copy()
    if len(policy) != 970 or policy.duplicated(
        ["repeat", "fold", "record_id"]
    ).any():
        raise ValueError("Inherited active primary-policy coverage changed")
    if policy["outer_test_used_for_selection"].astype(bool).any():
        raise ValueError("Inherited active policy contains outer-test selection")
    tables["hybrid"] = hybrid
    tables["active_policy"] = policy
    return tables


def _selected_rows(
    frame: pd.DataFrame,
    *,
    repeat: int,
    fold: int,
    record_ids: Sequence[str] | None = None,
) -> pd.DataFrame:
    selected = frame.loc[
        frame["repeat"].eq(int(repeat)) & frame["fold"].eq(int(fold))
    ].copy()
    if record_ids is not None:
        ordered = list(map(str, record_ids))
        selected = selected.set_index("record_id").loc[ordered].reset_index()
    return selected


def _conditional_rows_from_threeclass(
    frame: pd.DataFrame,
    *,
    conditional_model: str,
    feature_prior_scale: float | None = None,
    fit_failed: bool = False,
) -> pd.DataFrame:
    probability = frame.loc[:, P_COLUMNS].to_numpy(float)
    conditional = _conditional_prediction(probability)
    output = frame.loc[
        :,
        [
            "repeat",
            "fold",
            "inner_fold",
            "record_id",
            "cv_group_id",
            *Q_COLUMNS,
        ],
    ].copy()
    output["conditional_model"] = str(conditional_model)
    output["feature_prior_scale"] = feature_prior_scale
    output["p_conditional_low"] = conditional[:, 0]
    output["p_conditional_intermediate"] = conditional[:, 1]
    output["fit_failed"] = bool(fit_failed)
    output["outer_test_used_for_selection"] = False
    return output


def _append_conditional_predictions(
    rows: list[dict[str, Any]],
    *,
    repeat: int,
    fold: int,
    inner_fold: int,
    record_ids: Sequence[str],
    labels_by_id: pd.DataFrame,
    conditional_model: str,
    prediction: np.ndarray,
    feature_prior_scale: float | None = None,
    fit_failed: bool = False,
    failure_message: str = "",
) -> None:
    probability_matrix_audit(prediction)
    for index, record_id in enumerate(map(str, record_ids)):
        identity = labels_by_id.loc[record_id]
        rows.append(
            {
                "repeat": int(repeat),
                "fold": int(fold),
                "inner_fold": int(inner_fold),
                "record_id": str(record_id),
                "cv_group_id": str(identity["cv_group_id"]),
                **{column: float(identity[column]) for column in Q_COLUMNS},
                "conditional_model": str(conditional_model),
                "feature_prior_scale": feature_prior_scale,
                "p_conditional_low": float(prediction[index, 0]),
                "p_conditional_intermediate": float(prediction[index, 1]),
                "fit_failed": bool(fit_failed),
                "failure_message": str(failure_message),
                "outer_test_used_for_selection": False,
            }
        )


def _combine_inner_arm(
    high: pd.DataFrame,
    conditional: pd.DataFrame,
    *,
    candidate_id: str,
) -> pd.DataFrame:
    keys = [
        "repeat",
        "fold",
        "inner_fold",
        "record_id",
        "cv_group_id",
    ]
    merged = high.merge(
        conditional,
        on=keys,
        suffixes=("_high", "_conditional"),
        validate="one_to_one",
    )
    q_high_source = merged.loc[
        :, [f"{column}_high" for column in Q_COLUMNS]
    ].to_numpy(float)
    q_conditional_source = merged.loc[
        :, [f"{column}_conditional" for column in Q_COLUMNS]
    ].to_numpy(float)
    if not np.allclose(
        q_high_source, q_conditional_source, atol=0, rtol=0
    ):
        raise AssertionError("High and conditional inner targets differ")
    conditional_probability = merged.loc[
        :, ["p_conditional_low", "p_conditional_intermediate"]
    ].to_numpy(float)
    probability = combine_hybrid(
        merged["p_high_off"].to_numpy(float), conditional_probability
    )
    output = merged.loc[:, keys].copy()
    output.loc[:, Q_COLUMNS] = q_high_source
    output["candidate_id"] = str(candidate_id)
    output["high_feature_set"] = HIGH_FEATURE_NAMES[candidate_id[:2]]
    output["conditional_model"] = CONDITIONAL_MODEL_NAMES[candidate_id[2:]]
    for index, column in enumerate(P_COLUMNS):
        output[column] = probability[:, index]
    output["fit_failed"] = (
        merged.get("fit_failed_high", pd.Series(False, index=merged.index))
        .astype(bool)
        .to_numpy()
        | merged.get(
            "fit_failed_conditional", pd.Series(False, index=merged.index)
        )
        .astype(bool)
        .to_numpy()
    )
    output["outer_test_used_for_selection"] = False
    return output


def _inner_oof_development(
    records_by_id: pd.DataFrame,
    labels_by_id: pd.DataFrame,
    inner_manifest: pd.DataFrame,
    inherited_h0_candidates: pd.DataFrame,
    inherited_c0_inner: pd.DataFrame,
    inherited_probability_selections: pd.DataFrame,
    *,
    repeat: int,
    fold: int,
    outer_train_ids: Sequence[str],
) -> dict[str, Any]:
    ordered = list(map(str, outer_train_ids))
    splits = _manifest_inner_splits(
        ordered,
        inner_manifest,
        repeat=int(repeat),
        fold=int(fold),
    )
    h1_rows: list[dict[str, Any]] = []
    conditional_rows: list[dict[str, Any]] = []
    high_feature_audits: list[dict[str, Any]] = []
    conditional_feature_audits: list[dict[str, Any]] = []
    optimizer_audits: list[dict[str, Any]] = []

    for train_ids, validation_ids, inner_fold in splits:
        train_groups = (
            records_by_id.loc[train_ids, "cv_group_id"].astype(str).tolist()
        )
        validation_groups = set(
            records_by_id.loc[validation_ids, "cv_group_id"].astype(str)
        )
        if set(train_groups) & validation_groups:
            raise AssertionError("A connected group crosses an inner fold")
        X_train = records_by_id.loc[train_ids].reset_index(drop=True)
        X_validation = records_by_id.loc[validation_ids].reset_index(drop=True)
        y_train = labels_by_id.loc[train_ids, Q_COLUMNS].to_numpy(float)

        _, _, h1_train, h1_validation, high_feature_audit = (
            build_high_features(X_train, train_groups, X_validation)
        )
        high_feature_audit.update(
            {
                "repeat": int(repeat),
                "fold": int(fold),
                "inner_fold": int(inner_fold),
                "n_train": int(len(train_ids)),
                "n_validation": int(len(validation_ids)),
            }
        )
        high_feature_audits.append(high_feature_audit)
        for penalty in PENALTY_GRID:
            failed = False
            failure_message = ""
            try:
                prediction, optimizer = _fit_high_gate(
                    h1_train,
                    y_train,
                    h1_validation,
                    penalty=float(penalty),
                )
            except (RuntimeError, ValueError) as error:
                failed = True
                failure_message = str(error)
                prediction = normalize_probabilities(
                    np.repeat(
                        y_train.mean(axis=0)[None, :],
                        len(validation_ids),
                        axis=0,
                    )
                )
                optimizer = {
                    "success": False,
                    "fallback": "inner_training_soft_prior_for_invalid_H1",
                    "message": failure_message,
                }
            optimizer_audits.append(
                {
                    "repeat": int(repeat),
                    "fold": int(fold),
                    "inner_fold": int(inner_fold),
                    "high_feature_id": H1,
                    "penalty": float(penalty),
                    **_jsonable(optimizer),
                }
            )
            for index, record_id in enumerate(validation_ids):
                identity = labels_by_id.loc[record_id]
                h1_rows.append(
                    {
                        "repeat": int(repeat),
                        "fold": int(fold),
                        "inner_fold": int(inner_fold),
                        "record_id": str(record_id),
                        "cv_group_id": str(identity["cv_group_id"]),
                        "high_feature_id": H1,
                        "penalty": float(penalty),
                        "fit_failed": bool(failed),
                        "failure_message": failure_message,
                        **{
                            column: float(identity[column])
                            for column in Q_COLUMNS
                        },
                        **{
                            column: float(prediction[index, class_index])
                            for class_index, column in enumerate(P_COLUMNS)
                        },
                        "outer_test_used_for_selection": False,
                    }
                )

        conditional_targets, conditional_weights, positive = (
            conditional_target_weights(y_train)
        )
        joint_train, joint_validation, joint_audit = build_joint_features(
            X_train,
            X_validation,
            conditional_weights,
            include_polarity=True,
        )
        joint_audit.update(
            {
                "repeat": int(repeat),
                "fold": int(fold),
                "inner_fold": int(inner_fold),
                "feature_set": "context_plus_ionomer_plus_polarity",
            }
        )
        conditional_feature_audits.append(joint_audit)
        conditional_train_targets = conditional_targets[positive]
        conditional_train_weights = conditional_weights[positive]
        c1_prediction, c1_audit = _fit_conditional_gower(
            joint_train,
            conditional_train_targets,
            conditional_train_weights,
            joint_validation,
            joint_audit,
        )
        optimizer_audits.append(
            {
                "repeat": int(repeat),
                "fold": int(fold),
                "inner_fold": int(inner_fold),
                "conditional_model": C1,
                "audit": _jsonable(c1_audit),
            }
        )
        _append_conditional_predictions(
            conditional_rows,
            repeat=repeat,
            fold=fold,
            inner_fold=inner_fold,
            record_ids=validation_ids,
            labels_by_id=labels_by_id,
            conditional_model=C1,
            prediction=c1_prediction,
        )

        for scale in MAP_PRIOR_SCALES:
            failed = False
            failure_message = ""
            try:
                c2_prediction, c2_audit = _fit_conditional_map(
                    joint_train,
                    conditional_train_targets,
                    conditional_train_weights,
                    joint_validation,
                    joint_audit,
                    feature_prior_scale=float(scale),
                )
            except (RuntimeError, ValueError) as error:
                failed = True
                failure_message = str(error)
                prior = np.average(
                    conditional_train_targets,
                    axis=0,
                    weights=conditional_train_weights,
                )
                c2_prediction = np.repeat(
                    prior[None, :], len(validation_ids), axis=0
                )
                c2_audit = {
                    "success": False,
                    "fallback": "inner_training_conditional_soft_prior",
                    "message": failure_message,
                }
            optimizer_audits.append(
                {
                    "repeat": int(repeat),
                    "fold": int(fold),
                    "inner_fold": int(inner_fold),
                    "conditional_model": C2,
                    "feature_prior_scale": float(scale),
                    "audit": _jsonable(c2_audit),
                }
            )
            _append_conditional_predictions(
                conditional_rows,
                repeat=repeat,
                fold=fold,
                inner_fold=inner_fold,
                record_ids=validation_ids,
                labels_by_id=labels_by_id,
                conditional_model=C2,
                prediction=c2_prediction,
                feature_prior_scale=float(scale),
                fit_failed=failed,
                failure_message=failure_message,
            )

        ionomer_train, ionomer_validation, ionomer_audit = build_joint_features(
            X_train,
            X_validation,
            conditional_weights,
            include_polarity=False,
        )
        ionomer_audit.update(
            {
                "repeat": int(repeat),
                "fold": int(fold),
                "inner_fold": int(inner_fold),
                "feature_set": "context_plus_ionomer_only_control",
            }
        )
        conditional_feature_audits.append(ionomer_audit)
        control_prediction, control_audit = _fit_conditional_gower(
            ionomer_train,
            conditional_train_targets,
            conditional_train_weights,
            ionomer_validation,
            ionomer_audit,
        )
        optimizer_audits.append(
            {
                "repeat": int(repeat),
                "fold": int(fold),
                "inner_fold": int(inner_fold),
                "conditional_model": IONOMER_CONTROL,
                "audit": _jsonable(control_audit),
            }
        )
        _append_conditional_predictions(
            conditional_rows,
            repeat=repeat,
            fold=fold,
            inner_fold=inner_fold,
            record_ids=validation_ids,
            labels_by_id=labels_by_id,
            conditional_model=IONOMER_CONTROL,
            prediction=control_prediction,
        )

    h0_candidates = inherited_h0_candidates.loc[
        inherited_h0_candidates["repeat"].eq(int(repeat))
        & inherited_h0_candidates["fold"].eq(int(fold))
    ].copy()
    h0_candidates["high_feature_id"] = H0
    h0_candidates["outer_test_used_for_selection"] = False
    h1_candidates = pd.DataFrame(h1_rows)
    expected_candidate_rows = len(ordered) * len(PENALTY_GRID)
    if len(h0_candidates) != expected_candidate_rows or len(
        h1_candidates
    ) != expected_candidate_rows:
        raise AssertionError("High inner candidate coverage changed")
    h0_selected, h0_penalty_metrics = _select_high_penalty(h0_candidates)
    h1_selected, h1_penalty_metrics = _select_high_penalty(h1_candidates)
    active_selection = inherited_probability_selections.loc[
        inherited_probability_selections["repeat"].eq(int(repeat))
        & inherited_probability_selections["fold"].eq(int(fold))
    ]
    if len(active_selection) != 1 or not np.isclose(
        float(h0_selected["penalty"]),
        float(active_selection.iloc[0]["selected_penalty"]),
        atol=0,
        rtol=0,
    ):
        raise AssertionError("Locked H0 penalty selection no longer matches parent")
    h0_selected_oof = h0_candidates.loc[
        np.isclose(
            h0_candidates["penalty"].to_numpy(float),
            float(h0_selected["penalty"]),
            atol=0,
            rtol=0,
        )
    ].copy()
    h1_selected_oof = h1_candidates.loc[
        np.isclose(
            h1_candidates["penalty"].to_numpy(float),
            float(h1_selected["penalty"]),
            atol=0,
            rtol=0,
        )
    ].copy()

    c0_parent = inherited_c0_inner.loc[
        inherited_c0_inner["repeat"].eq(int(repeat))
        & inherited_c0_inner["fold"].eq(int(fold))
    ].copy()
    c0_rows = _conditional_rows_from_threeclass(
        c0_parent,
        conditional_model=C0,
    )
    new_conditional = pd.DataFrame(conditional_rows)
    c2_all = new_conditional.loc[
        new_conditional["conditional_model"].eq(C2)
    ].copy()
    c2_selected, c2_scale_metrics = _select_map_scale(c2_all)
    conditional_selected = {
        C0: c0_rows,
        C1: new_conditional.loc[
            new_conditional["conditional_model"].eq(C1)
        ].copy(),
        C2: c2_all.loc[
            np.isclose(
                c2_all["feature_prior_scale"].to_numpy(float),
                float(c2_selected["feature_prior_scale"]),
                atol=0,
                rtol=0,
            )
        ].copy(),
    }
    for name, frame in conditional_selected.items():
        if len(frame) != len(ordered):
            raise AssertionError(f"{name} inner conditional coverage changed")

    high_selected = {H0: h0_selected_oof, H1: h1_selected_oof}
    arm_frames: list[pd.DataFrame] = []
    for candidate_id in FIXED_ARMS:
        arm_frames.append(
            _combine_inner_arm(
                high_selected[candidate_id[:2]],
                conditional_selected[candidate_id[2:]],
                candidate_id=candidate_id,
            )
        )
    arm_oof = pd.concat(arm_frames, ignore_index=True)
    architecture_rows: list[dict[str, Any]] = []
    for candidate_id, frame in arm_oof.groupby("candidate_id", sort=True):
        architecture_rows.append(
            {
                "candidate_id": str(candidate_id),
                **_inner_probability_metrics(frame),
                "complexity_rank": int(COMPLEXITY_RANK[str(candidate_id)]),
                "fit_failures": int(frame["fit_failed"].astype(bool).sum()),
                "outer_test_used_for_selection": False,
            }
        )
    architecture_metrics = pd.DataFrame(architecture_rows)
    selected_architecture = select_architecture(architecture_metrics)
    selected_id = str(selected_architecture["candidate_id"])
    nested_inner = arm_oof.loc[
        arm_oof["candidate_id"].eq(selected_id)
    ].copy()
    nested_inner["source_candidate_id"] = selected_id
    nested_inner["candidate_id"] = NESTED_MODEL
    dual_selected, dual_grid = select_dual_thresholds(nested_inner)

    high_penalty_metrics = pd.concat(
        [
            h0_penalty_metrics.assign(high_feature_id=H0),
            h1_penalty_metrics.assign(high_feature_id=H1),
        ],
        ignore_index=True,
    )
    high_candidate_oof = pd.concat(
        [h0_candidates, h1_candidates], ignore_index=True, sort=False
    )
    all_conditional = pd.concat(
        [c0_rows, new_conditional], ignore_index=True, sort=False
    )
    return {
        "selected_H0_penalty": float(h0_selected["penalty"]),
        "selected_H1_penalty": float(h1_selected["penalty"]),
        "selected_C2_feature_prior_scale": float(
            c2_selected["feature_prior_scale"]
        ),
        "selected_architecture": selected_architecture,
        "selected_dual_thresholds": dual_selected,
        "inner_arm_oof": arm_oof,
        "nested_inner_oof": nested_inner,
        "high_candidate_oof": high_candidate_oof,
        "conditional_candidate_oof": all_conditional,
        "high_penalty_metrics": high_penalty_metrics,
        "C2_scale_metrics": c2_scale_metrics,
        "architecture_metrics": architecture_metrics,
        "dual_threshold_grid": dual_grid,
        "high_feature_audits": high_feature_audits,
        "conditional_feature_audits": conditional_feature_audits,
        "optimizer_audits": optimizer_audits,
    }


def _run_outer_split(
    records_by_id: pd.DataFrame,
    labels_by_id: pd.DataFrame,
    inner_manifest: pd.DataFrame,
    inherited_h0_candidates: pd.DataFrame,
    inherited_c0_inner: pd.DataFrame,
    inherited_probability_selections: pd.DataFrame,
    inherited_hybrid: pd.DataFrame,
    inherited_policy: pd.DataFrame,
    *,
    repeat: int,
    fold: int,
    test_ids: Sequence[str],
) -> dict[str, Any]:
    ordered_ids = records_by_id.index.astype(str).tolist()
    test = list(map(str, test_ids))
    test_set = set(test)
    train = [record_id for record_id in ordered_ids if record_id not in test_set]
    if len(train) + len(test) != len(ordered_ids) or set(train) & test_set:
        raise AssertionError("Outer partition is invalid")
    train_groups = set(records_by_id.loc[train, "cv_group_id"].astype(str))
    test_groups = set(records_by_id.loc[test, "cv_group_id"].astype(str))
    if train_groups & test_groups:
        raise AssertionError("A connected group crosses an outer fold")

    development = _inner_oof_development(
        records_by_id,
        labels_by_id,
        inner_manifest,
        inherited_h0_candidates,
        inherited_c0_inner,
        inherited_probability_selections,
        repeat=int(repeat),
        fold=int(fold),
        outer_train_ids=train,
    )
    X_train = records_by_id.loc[train].reset_index(drop=True)
    X_test = records_by_id.loc[test].reset_index(drop=True)
    y_train = labels_by_id.loc[train, Q_COLUMNS].to_numpy(float)
    train_group_list = (
        records_by_id.loc[train, "cv_group_id"].astype(str).tolist()
    )

    _, _, h1_train, h1_test, high_feature_audit = build_high_features(
        X_train, train_group_list, X_test
    )
    h1_probability, h1_optimizer = _fit_high_gate(
        h1_train,
        y_train,
        h1_test,
        penalty=float(development["selected_H1_penalty"]),
    )
    parent_hybrid = _selected_rows(
        inherited_hybrid,
        repeat=repeat,
        fold=fold,
        record_ids=test,
    )
    parent_probability = parent_hybrid.loc[:, P_COLUMNS].to_numpy(float)
    h_probabilities = {
        H0: parent_probability[:, 2].copy(),
        H1: h1_probability[:, 2].copy(),
    }

    conditional_targets, conditional_weights, positive = (
        conditional_target_weights(y_train)
    )
    joint_train, joint_test, joint_audit = build_joint_features(
        X_train,
        X_test,
        conditional_weights,
        include_polarity=True,
    )
    c1_prediction, c1_audit = _fit_conditional_gower(
        joint_train,
        conditional_targets[positive],
        conditional_weights[positive],
        joint_test,
        joint_audit,
    )
    c2_prediction, c2_audit = _fit_conditional_map(
        joint_train,
        conditional_targets[positive],
        conditional_weights[positive],
        joint_test,
        joint_audit,
        feature_prior_scale=float(
            development["selected_C2_feature_prior_scale"]
        ),
    )
    c0_prediction = _conditional_prediction(parent_probability)
    conditional_probabilities = {
        C0: c0_prediction,
        C1: c1_prediction,
        C2: c2_prediction,
    }

    ionomer_train, ionomer_test, ionomer_audit = build_joint_features(
        X_train,
        X_test,
        conditional_weights,
        include_polarity=False,
    )
    control_prediction, control_audit = _fit_conditional_gower(
        ionomer_train,
        conditional_targets[positive],
        conditional_weights[positive],
        ionomer_test,
        ionomer_audit,
    )

    arm_probabilities: dict[str, np.ndarray] = {}
    for candidate_id in FIXED_ARMS:
        if candidate_id == "H0C0":
            probability = parent_probability.copy()
        else:
            probability = combine_hybrid(
                h_probabilities[candidate_id[:2]],
                conditional_probabilities[candidate_id[2:]],
            )
        arm_probabilities[candidate_id] = probability
    selected_source = str(
        development["selected_architecture"]["candidate_id"]
    )
    arm_probabilities[NESTED_MODEL] = arm_probabilities[
        selected_source
    ].copy()

    probability_rows: list[dict[str, Any]] = []
    for index, record_id in enumerate(test):
        identity = labels_by_id.loc[record_id]
        common = {
            "repeat": int(repeat),
            "fold": int(fold),
            "record_id": str(record_id),
            "cv_group_id": str(identity["cv_group_id"]),
            **{column: float(identity[column]) for column in Q_COLUMNS},
        }
        for candidate_id in MAIN_MODELS:
            source_id = (
                selected_source if candidate_id == NESTED_MODEL else candidate_id
            )
            prediction = arm_probabilities[candidate_id]
            probability_rows.append(
                {
                    **common,
                    "evaluation_model": str(candidate_id),
                    "candidate_id": str(candidate_id),
                    "source_candidate_id": str(source_id),
                    "high_feature_set": HIGH_FEATURE_NAMES[source_id[:2]],
                    "conditional_model": CONDITIONAL_MODEL_NAMES[source_id[2:]],
                    "selected_high_penalty": float(
                        development[
                            "selected_H0_penalty"
                            if source_id.startswith(H0)
                            else "selected_H1_penalty"
                        ]
                    ),
                    "selected_C2_feature_prior_scale": (
                        float(development["selected_C2_feature_prior_scale"])
                        if source_id.endswith(C2)
                        else np.nan
                    ),
                    **{
                        column: float(prediction[index, class_index])
                        for class_index, column in enumerate(P_COLUMNS)
                    },
                    "outer_test_used_for_selection": False,
                }
            )
    probability_oof = pd.DataFrame(probability_rows)
    probability_matrix_audit(probability_oof.loc[:, P_COLUMNS].to_numpy(float))

    control_rows: list[dict[str, Any]] = []
    for index, record_id in enumerate(test):
        identity = labels_by_id.loc[record_id]
        control_rows.append(
            {
                "repeat": int(repeat),
                "fold": int(fold),
                "record_id": str(record_id),
                "cv_group_id": str(identity["cv_group_id"]),
                **{column: float(identity[column]) for column in Q_COLUMNS},
                "conditional_model": IONOMER_CONTROL,
                "p_conditional_low": float(control_prediction[index, 0]),
                "p_conditional_intermediate": float(
                    control_prediction[index, 1]
                ),
                "eligible_for_architecture_selection": False,
                "outer_test_used_for_selection": False,
            }
        )
    control_oof = pd.DataFrame(control_rows)

    active_policy = _selected_rows(
        inherited_policy,
        repeat=repeat,
        fold=fold,
        record_ids=test,
    )
    inherited_high = active_policy["predicted_high"].astype(bool).to_numpy()
    inherited_high_score = active_policy["high_score"].to_numpy(float)
    inherited_high_threshold = active_policy[
        "selected_high_threshold"
    ].to_numpy(float)
    inherited_high_margin = active_policy["raw_threshold_margin"].to_numpy(
        float
    )
    primary_policy_rows: list[dict[str, Any]] = []
    for candidate_id in MAIN_MODELS:
        probability = arm_probabilities[candidate_id]
        conditional_intermediate = _conditional_prediction(probability)[:, 1]
        decision = np.argmax(probability[:, :2], axis=1)
        decision[inherited_high] = 2
        for index, record_id in enumerate(test):
            identity = labels_by_id.loc[record_id]
            primary_policy_rows.append(
                {
                    "repeat": int(repeat),
                    "fold": int(fold),
                    "record_id": str(record_id),
                    "cv_group_id": str(identity["cv_group_id"]),
                    **{
                        column: float(identity[column])
                        for column in Q_COLUMNS
                    },
                    "candidate_id": str(candidate_id),
                    "decision_policy": PRIMARY_DECISION_POLICY,
                    **{
                        column: float(probability[index, class_index])
                        for class_index, column in enumerate(P_COLUMNS)
                    },
                    "selected_high_threshold": float(
                        inherited_high_threshold[index]
                    ),
                    "high_score": float(inherited_high_score[index]),
                    "high_margin": float(inherited_high_margin[index]),
                    "conditional_intermediate_probability": float(
                        conditional_intermediate[index]
                    ),
                    "selected_intermediate_threshold": 0.5,
                    "intermediate_margin": float(
                        conditional_intermediate[index] - 0.5
                    ),
                    "predicted_class_index": int(decision[index]),
                    "predicted_class": str(CLASS_LABELS[int(decision[index])]),
                    "predicted_high": bool(inherited_high[index]),
                    "outer_test_used_for_selection": False,
                }
            )

    dual_selection = development["selected_dual_thresholds"]
    dual_probability = arm_probabilities[NESTED_MODEL]
    dual_high_threshold = float(dual_selection["selected_high_threshold"])
    dual_intermediate_threshold = float(
        dual_selection["selected_intermediate_threshold"]
    )
    dual_conditional_intermediate = _conditional_prediction(dual_probability)[
        :, 1
    ]
    dual_high_margin = dual_probability[:, 2] - dual_high_threshold
    dual_intermediate_margin = (
        dual_conditional_intermediate - dual_intermediate_threshold
    )
    dual_high = dual_high_margin >= 0
    dual_decision = np.zeros(len(test), dtype=int)
    dual_decision[(~dual_high) & (dual_intermediate_margin >= 0)] = 1
    dual_decision[dual_high] = 2
    dual_rows: list[dict[str, Any]] = []
    for index, record_id in enumerate(test):
        identity = labels_by_id.loc[record_id]
        dual_rows.append(
            {
                "repeat": int(repeat),
                "fold": int(fold),
                "record_id": str(record_id),
                "cv_group_id": str(identity["cv_group_id"]),
                **{column: float(identity[column]) for column in Q_COLUMNS},
                "candidate_id": NESTED_MODEL,
                "decision_policy": DUAL_THRESHOLD_POLICY,
                **{
                    column: float(dual_probability[index, class_index])
                    for class_index, column in enumerate(P_COLUMNS)
                },
                "selected_high_threshold": dual_high_threshold,
                "high_score": float(dual_probability[index, 2]),
                "high_margin": float(dual_high_margin[index]),
                "conditional_intermediate_probability": float(
                    dual_conditional_intermediate[index]
                ),
                "selected_intermediate_threshold": dual_intermediate_threshold,
                "intermediate_margin": float(
                    dual_intermediate_margin[index]
                ),
                "predicted_class_index": int(dual_decision[index]),
                "predicted_class": str(
                    CLASS_LABELS[int(dual_decision[index])]
                ),
                "predicted_high": bool(dual_high[index]),
                "outer_test_used_for_selection": False,
            }
        )

    primary_policy_oof = pd.DataFrame(primary_policy_rows)
    dual_policy_oof = pd.DataFrame(dual_rows)
    h0c0_policy = primary_policy_oof.loc[
        primary_policy_oof["candidate_id"].eq("H0C0")
    ].set_index("record_id")
    active_indexed = active_policy.set_index("record_id")
    if not np.array_equal(
        h0c0_policy.loc[test, "predicted_class_index"].to_numpy(int),
        active_indexed.loc[test, "predicted_class_index"].to_numpy(int),
    ):
        raise AssertionError("H0C0 no longer reproduces active split decisions")

    selection_row = {
        "repeat": int(repeat),
        "fold": int(fold),
        "selected_H0_penalty": float(development["selected_H0_penalty"]),
        "selected_H1_penalty": float(development["selected_H1_penalty"]),
        "selected_C2_feature_prior_scale": float(
            development["selected_C2_feature_prior_scale"]
        ),
        "selected_architecture": selected_source,
        "selected_architecture_full_soft_log_loss": float(
            development["selected_architecture"]["full_soft_log_loss"]
        ),
        "selected_architecture_multiclass_brier": float(
            development["selected_architecture"]["multiclass_brier"]
        ),
        "selected_architecture_conditional_soft_log_loss": float(
            development["selected_architecture"][
                "conditional_soft_log_loss"
            ]
        ),
        "selected_dual_high_threshold": dual_high_threshold,
        "selected_dual_intermediate_threshold": dual_intermediate_threshold,
        "dual_inner_posterior_expected_hard_accuracy": float(
            dual_selection["posterior_expected_hard_accuracy"]
        ),
        "outer_test_used_for_selection": False,
        "selection_audit_json": json.dumps(
            {
                "probability_architecture": development[
                    "selected_architecture"
                ],
                "dual_thresholds": dual_selection,
            },
            sort_keys=True,
        ),
    }
    h0c0_probability = probability_oof.loc[
        probability_oof["evaluation_model"].eq("H0C0"), P_COLUMNS
    ].to_numpy(float)
    maximum_h0c0_error = float(
        np.max(np.abs(h0c0_probability - parent_probability))
    )
    audit = {
        "repeat": int(repeat),
        "fold": int(fold),
        "train_record_ids": train,
        "test_record_ids": test,
        "selection": selection_row,
        "maximum_H0C0_probability_error": maximum_h0c0_error,
        "maximum_inherited_policy_margin_error": 0.0,
        "outer_high_features": high_feature_audit,
        "outer_joint_conditional_features": joint_audit,
        "outer_ionomer_control_features": ionomer_audit,
        "outer_H1_optimizer": h1_optimizer,
        "outer_C1_fit": c1_audit,
        "outer_C2_fit": c2_audit,
        "outer_ionomer_control_fit": control_audit,
        "inner_high_features": development["high_feature_audits"],
        "inner_conditional_features": development[
            "conditional_feature_audits"
        ],
        "inner_optimizers": development["optimizer_audits"],
    }
    return {
        "probability_oof": probability_oof,
        "primary_policy_oof": primary_policy_oof,
        "dual_policy_oof": dual_policy_oof,
        "control_oof": control_oof,
        "selection": pd.DataFrame([selection_row]),
        "inner_arm_oof": development["inner_arm_oof"],
        "nested_inner_oof": development["nested_inner_oof"],
        "high_candidate_oof": development["high_candidate_oof"],
        "conditional_candidate_oof": development[
            "conditional_candidate_oof"
        ],
        "high_penalty_metrics": development["high_penalty_metrics"].assign(
            repeat=int(repeat), fold=int(fold)
        ),
        "C2_scale_metrics": development["C2_scale_metrics"].assign(
            repeat=int(repeat), fold=int(fold)
        ),
        "architecture_metrics": development["architecture_metrics"].assign(
            repeat=int(repeat), fold=int(fold)
        ),
        "dual_threshold_grid": development["dual_threshold_grid"].assign(
            repeat=int(repeat), fold=int(fold)
        ),
        "audit": audit,
    }


def _aggregate_primary_policy(policy_oof: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the frozen-High primary policy without consulting labels."""

    required = {
        "candidate_id",
        "decision_policy",
        "record_id",
        "cv_group_id",
        *Q_COLUMNS,
        *P_COLUMNS,
        "selected_high_threshold",
        "high_score",
        "high_margin",
        "conditional_intermediate_probability",
        "selected_intermediate_threshold",
        "intermediate_margin",
        "predicted_high",
    }
    missing = sorted(required - set(policy_oof.columns))
    if missing:
        raise KeyError(f"Primary policy OOF is missing columns: {missing}")
    aggregation = (
        policy_oof.groupby(
            ["candidate_id", "decision_policy", "record_id", "cv_group_id"],
            as_index=False,
            sort=True,
        )
        .agg(
            {
                **{column: "mean" for column in Q_COLUMNS},
                **{column: "mean" for column in P_COLUMNS},
                "selected_high_threshold": "mean",
                "high_score": "mean",
                "high_margin": "mean",
                "conditional_intermediate_probability": "mean",
                "selected_intermediate_threshold": "mean",
                "intermediate_margin": "mean",
                "predicted_high": "mean",
            }
        )
        .rename(columns={"predicted_high": "predicted_high_vote_fraction"})
    )
    high = aggregation["high_margin"].to_numpy(float) >= 0.0
    decision = np.argmax(
        aggregation.loc[:, P_COLUMNS[:2]].to_numpy(float), axis=1
    )
    decision[high] = 2
    aggregation["record_aggregation_rule"] = (
        "high_if_mean_inherited_raw_margin_nonnegative_then_"
        "argmax_mean_candidate_low_intermediate_probabilities"
    )
    aggregation["predicted_class_index"] = decision
    aggregation["predicted_class"] = [
        CLASS_LABELS[int(value)] for value in decision
    ]
    aggregation["predicted_high"] = high
    return aggregation


def _policy_metric_tables(
    policy_oof: pd.DataFrame,
    aggregated: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Return split, repeat, and record-aggregated policy metrics."""

    key_columns = ["candidate_id", "decision_policy"]
    aggregate_rows: list[dict[str, Any]] = []
    for keys, frame in aggregated.groupby(key_columns, sort=True):
        candidate_id, decision_policy = map(str, keys)
        aggregate_rows.append(
            {
                "candidate_id": candidate_id,
                "decision_policy": decision_policy,
                "record_aggregation_rule": str(
                    frame["record_aggregation_rule"].iloc[0]
                ),
                "n_connected_groups": int(
                    frame["cv_group_id"].astype(str).nunique()
                ),
                **_decision_metrics(
                    frame.loc[:, Q_COLUMNS].to_numpy(float),
                    frame["predicted_class_index"].to_numpy(int),
                ),
            }
        )
    repeat_rows: list[dict[str, Any]] = []
    for keys, frame in policy_oof.groupby(
        [*key_columns, "repeat"], sort=True
    ):
        candidate_id, decision_policy, repeat = keys
        repeat_rows.append(
            {
                "candidate_id": str(candidate_id),
                "decision_policy": str(decision_policy),
                "repeat": int(repeat),
                **_decision_metrics(
                    frame.loc[:, Q_COLUMNS].to_numpy(float),
                    frame["predicted_class_index"].to_numpy(int),
                ),
            }
        )
    split_rows: list[dict[str, Any]] = []
    for keys, frame in policy_oof.groupby(
        [*key_columns, "repeat", "fold"], sort=True
    ):
        candidate_id, decision_policy, repeat, fold = keys
        split_rows.append(
            {
                "candidate_id": str(candidate_id),
                "decision_policy": str(decision_policy),
                "repeat": int(repeat),
                "fold": int(fold),
                **_decision_metrics(
                    frame.loc[:, Q_COLUMNS].to_numpy(float),
                    frame["predicted_class_index"].to_numpy(int),
                ),
            }
        )
    return {
        "policy_aggregate_metrics": pd.DataFrame(aggregate_rows),
        "policy_repeat_metrics": pd.DataFrame(repeat_rows),
        "policy_split_metrics": pd.DataFrame(split_rows),
    }


def _aggregate_conditional_control(
    control_oof: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate and score the noneligible ionomer-only control."""

    aggregated = (
        control_oof.groupby(
            ["conditional_model", "record_id", "cv_group_id"],
            as_index=False,
            sort=True,
        )
        .agg(
            **{column: (column, "mean") for column in Q_COLUMNS},
            p_conditional_low=("p_conditional_low", "mean"),
            p_conditional_intermediate=(
                "p_conditional_intermediate",
                "mean",
            ),
            n_repeated_oof=("repeat", "nunique"),
        )
    )
    probability = normalize_probabilities(
        aggregated.loc[
            :, ["p_conditional_low", "p_conditional_intermediate"]
        ].to_numpy(float)
    )
    aggregated.loc[
        :, ["p_conditional_low", "p_conditional_intermediate"]
    ] = probability
    q = aggregated.loc[:, Q_COLUMNS].to_numpy(float)
    conditional, weights, positive = conditional_target_weights(q)
    prediction = probability
    modal_target = np.argmax(conditional[positive], axis=1)
    modal_prediction = np.argmax(prediction[positive], axis=1)
    positions = np.arange(int(np.sum(positive)))
    metrics = pd.DataFrame(
        [
            {
                "conditional_model": IONOMER_CONTROL,
                "eligible_for_architecture_selection": False,
                "n_records": int(len(aggregated)),
                "n_positive_conditional_mass_records": int(np.sum(positive)),
                "n_zero_conditional_mass_records": int(np.sum(~positive)),
                "conditional_soft_log_loss_weighted_by_q_non_high": (
                    _safe_log_loss(
                        conditional[positive],
                        prediction[positive],
                        weights[positive],
                    )
                ),
                "conditional_brier_weighted_by_q_non_high": _weighted_brier(
                    conditional[positive],
                    prediction[positive],
                    weights[positive],
                ),
                "conditional_modal_accuracy_descriptive": float(
                    np.mean(modal_target == modal_prediction)
                ),
                "conditional_posterior_expected_accuracy": float(
                    np.average(
                        conditional[positive][positions, modal_prediction],
                        weights=weights[positive],
                    )
                ),
            }
        ]
    )
    return aggregated, metrics


def _conditional_branch_evaluation(
    probability_oof: pd.DataFrame,
    control_oof: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Score C0/C1/C2 beside the ineligible ionomer-only control."""

    branch_rows: list[pd.DataFrame] = []
    for candidate_id, conditional_model in (
        ("H0C0", C0),
        ("H0C1", C1),
        ("H0C2", C2),
    ):
        source = probability_oof.loc[
            probability_oof["evaluation_model"].astype(str).eq(candidate_id)
        ].copy()
        conditional = _conditional_prediction(
            source.loc[:, P_COLUMNS].to_numpy(float)
        )
        output = source.loc[
            :,
            [
                "repeat",
                "fold",
                "record_id",
                "cv_group_id",
                *Q_COLUMNS,
            ],
        ].copy()
        output["conditional_model"] = conditional_model
        output["source_candidate_id"] = candidate_id
        output["eligible_for_architecture_selection"] = True
        output["p_conditional_low"] = conditional[:, 0]
        output["p_conditional_intermediate"] = conditional[:, 1]
        output["outer_test_used_for_selection"] = False
        branch_rows.append(output)
    control = control_oof.copy()
    control["source_candidate_id"] = IONOMER_CONTROL
    branch_oof = pd.concat([*branch_rows, control], ignore_index=True, sort=False)
    if branch_oof.duplicated(
        ["conditional_model", "repeat", "fold", "record_id"]
    ).any():
        raise AssertionError("Conditional branch OOF keys are not unique")
    aggregated = (
        branch_oof.groupby(
            [
                "conditional_model",
                "source_candidate_id",
                "eligible_for_architecture_selection",
                "record_id",
                "cv_group_id",
            ],
            as_index=False,
            sort=True,
        )
        .agg(
            **{column: (column, "mean") for column in Q_COLUMNS},
            p_conditional_low=("p_conditional_low", "mean"),
            p_conditional_intermediate=(
                "p_conditional_intermediate",
                "mean",
            ),
            n_repeated_oof=("repeat", "nunique"),
        )
    )
    aggregated.loc[
        :, ["p_conditional_low", "p_conditional_intermediate"]
    ] = normalize_probabilities(
        aggregated.loc[
            :, ["p_conditional_low", "p_conditional_intermediate"]
        ].to_numpy(float)
    )
    metric_rows: list[dict[str, Any]] = []
    for keys, frame in aggregated.groupby(
        [
            "conditional_model",
            "source_candidate_id",
            "eligible_for_architecture_selection",
        ],
        sort=True,
    ):
        conditional_model, source_candidate_id, eligible = keys
        q = frame.loc[:, Q_COLUMNS].to_numpy(float)
        target, weights, positive = conditional_target_weights(q)
        prediction = frame.loc[
            :, ["p_conditional_low", "p_conditional_intermediate"]
        ].to_numpy(float)
        probability_matrix_audit(prediction)
        target_modal = np.argmax(target[positive], axis=1)
        predicted_modal = np.argmax(prediction[positive], axis=1)
        positions = np.arange(int(np.sum(positive)))
        metric_rows.append(
            {
                "conditional_model": str(conditional_model),
                "source_candidate_id": str(source_candidate_id),
                "eligible_for_architecture_selection": bool(eligible),
                "n_records": int(len(frame)),
                "n_connected_groups": int(
                    frame["cv_group_id"].astype(str).nunique()
                ),
                "n_positive_conditional_mass_records": int(np.sum(positive)),
                "n_zero_conditional_mass_records": int(np.sum(~positive)),
                "conditional_soft_log_loss_weighted_by_q_non_high": (
                    _safe_log_loss(
                        target[positive],
                        prediction[positive],
                        weights[positive],
                    )
                ),
                "conditional_brier_weighted_by_q_non_high": _weighted_brier(
                    target[positive],
                    prediction[positive],
                    weights[positive],
                ),
                "conditional_modal_accuracy_descriptive": float(
                    np.mean(target_modal == predicted_modal)
                ),
                "conditional_posterior_expected_accuracy": float(
                    np.average(
                        target[positive][positions, predicted_modal],
                        weights=weights[positive],
                    )
                ),
            }
        )
    metrics = pd.DataFrame(metric_rows)
    expected_models = {C0, C1, C2, IONOMER_CONTROL}
    if set(metrics["conditional_model"].astype(str)) != expected_models:
        raise AssertionError("Conditional evaluation registry changed")
    return branch_oof, aggregated, metrics


def _probability_record_contrasts(
    aggregated: pd.DataFrame,
) -> pd.DataFrame:
    """Build paired record contributions relative to exact H0C0."""

    comparator = aggregated.loc[
        aggregated["evaluation_model"].astype(str).eq("H0C0")
    ].copy()
    if len(comparator) != 97:
        raise ValueError("Probability contrast requires 97 H0C0 records")
    rows: list[pd.DataFrame] = []
    for model, focal in aggregated.groupby("evaluation_model", sort=True):
        model_id = str(model)
        if model_id == "H0C0":
            continue
        merged = focal.merge(
            comparator,
            on=["record_id", "cv_group_id"],
            suffixes=("_focal", "_H0C0"),
            validate="one_to_one",
        )
        q = merged.loc[
            :, [f"{column}_focal" for column in Q_COLUMNS]
        ].to_numpy(float)
        q_reference = merged.loc[
            :, [f"{column}_H0C0" for column in Q_COLUMNS]
        ].to_numpy(float)
        if not np.allclose(q, q_reference, atol=0, rtol=0):
            raise AssertionError("Probability contrast targets differ")
        p_focal = merged.loc[
            :, [f"{column}_focal" for column in P_COLUMNS]
        ].to_numpy(float)
        p_comparator = merged.loc[
            :, [f"{column}_H0C0" for column in P_COLUMNS]
        ].to_numpy(float)
        q_conditional, q_non_high, _ = conditional_target_weights(q)
        p_focal_conditional = _conditional_prediction(p_focal)
        p_comparator_conditional = _conditional_prediction(p_comparator)
        q_non_high_mean = float(np.mean(q_non_high))
        conditional_factor = np.divide(
            q_non_high,
            q_non_high_mean,
            out=np.zeros_like(q_non_high),
            where=q_non_high_mean > 0,
        )
        full_focal = -np.sum(
            q * np.log(np.clip(p_focal, 1.0e-15, 1.0)), axis=1
        )
        full_comparator = -np.sum(
            q * np.log(np.clip(p_comparator, 1.0e-15, 1.0)), axis=1
        )
        conditional_focal = -np.sum(
            q_conditional
            * np.log(np.clip(p_focal_conditional, 1.0e-15, 1.0)),
            axis=1,
        )
        conditional_comparator = -np.sum(
            q_conditional
            * np.log(np.clip(p_comparator_conditional, 1.0e-15, 1.0)),
            axis=1,
        )
        target_modal = np.argmax(q, axis=1)
        focal_modal = np.argmax(p_focal, axis=1)
        comparator_modal = np.argmax(p_comparator, axis=1)
        contribution = merged.loc[:, ["record_id", "cv_group_id"]].copy()
        contribution.insert(0, "comparison", f"{model_id}_minus_H0C0")
        contribution.insert(0, "evaluation_model", model_id)
        contribution["delta_full_soft_log_loss"] = (
            full_focal - full_comparator
        )
        contribution["delta_multiclass_brier"] = np.sum(
            np.square(p_focal - q) - np.square(p_comparator - q), axis=1
        )
        contribution["delta_conditional_soft_log_loss"] = (
            conditional_factor * (conditional_focal - conditional_comparator)
        )
        contribution["delta_modal_accuracy"] = (
            (focal_modal == target_modal).astype(float)
            - (comparator_modal == target_modal).astype(float)
        )
        positions = np.arange(len(q))
        contribution["delta_posterior_expected_hard_accuracy"] = (
            q[positions, focal_modal] - q[positions, comparator_modal]
        )
        rows.append(contribution)
    return pd.concat(rows, ignore_index=True)


def _probability_bootstrap(
    contrasts: pd.DataFrame,
    *,
    repetitions: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_columns = (
        "delta_full_soft_log_loss",
        "delta_multiclass_brier",
        "delta_conditional_soft_log_loss",
        "delta_modal_accuracy",
        "delta_posterior_expected_hard_accuracy",
    )
    draws: list[pd.DataFrame] = []
    summaries: list[pd.DataFrame] = []
    for model, frame in contrasts.groupby("evaluation_model", sort=True):
        model_id = str(model)
        model_draws, model_summary = paired_connected_group_bootstrap(
            frame,
            metric_columns,
            group_col="cv_group_id",
            replicates=int(repetitions),
            seed=BOOTSTRAP_SEED,
        )
        model_draws.insert(0, "comparison", f"{model_id}_minus_H0C0")
        model_draws.insert(0, "evaluation_model", model_id)
        model_summary.insert(0, "comparison", f"{model_id}_minus_H0C0")
        model_summary.insert(0, "evaluation_model", model_id)
        summaries.append(model_summary)
        draws.append(model_draws)
    return pd.concat(draws, ignore_index=True), pd.concat(
        summaries, ignore_index=True
    )


def _policy_bootstrap(
    aggregated: pd.DataFrame,
    *,
    repetitions: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paired connected-group bootstrap for nonlinear decision metrics."""

    comparator = aggregated.loc[
        aggregated["candidate_id"].astype(str).eq("H0C0")
        & aggregated["decision_policy"].astype(str).eq(
            PRIMARY_DECISION_POLICY
        )
    ].copy()
    if len(comparator) != 97:
        raise ValueError("Policy bootstrap requires 97 primary H0C0 records")
    metric_names = (
        "modal_accuracy",
        "balanced_accuracy",
        "macro_f1",
        "posterior_expected_hard_accuracy",
        "modal_high_recall",
        "modal_high_precision",
        "modal_high_false_positive_rate",
        "posterior_expected_high_recall",
        "posterior_expected_high_precision",
        "posterior_expected_high_false_positive_rate",
        "predicted_high_fraction",
    )
    draws_all: list[pd.DataFrame] = []
    summaries: list[dict[str, Any]] = []
    for keys, focal in aggregated.groupby(
        ["candidate_id", "decision_policy"], sort=True
    ):
        candidate_id, decision_policy = map(str, keys)
        if (
            candidate_id == "H0C0"
            and decision_policy == PRIMARY_DECISION_POLICY
        ):
            continue
        merged = focal.merge(
            comparator,
            on=["record_id", "cv_group_id"],
            suffixes=("_focal", "_H0C0"),
            validate="one_to_one",
        )
        if len(merged) != 97:
            raise ValueError("Policy bootstrap pairing lost records")
        q = merged.loc[
            :, [f"{column}_focal" for column in Q_COLUMNS]
        ].to_numpy(float)
        q_reference = merged.loc[
            :, [f"{column}_H0C0" for column in Q_COLUMNS]
        ].to_numpy(float)
        if not np.allclose(q, q_reference, atol=0, rtol=0):
            raise AssertionError("Policy bootstrap targets differ")
        focal_decision = merged["predicted_class_index_focal"].to_numpy(int)
        comparator_decision = merged[
            "predicted_class_index_H0C0"
        ].to_numpy(int)
        groups = merged["cv_group_id"].astype(str).to_numpy()
        unique_groups = np.asarray(sorted(set(groups)), dtype=object)
        if len(unique_groups) != 80:
            raise ValueError("Policy bootstrap requires 80 connected groups")
        lookup = {
            group: np.flatnonzero(groups == group) for group in unique_groups
        }
        focal_observed = _decision_metrics(q, focal_decision)
        comparator_observed = _decision_metrics(q, comparator_decision)
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        comparison = (
            f"{candidate_id}__{decision_policy}_minus_"
            f"H0C0__{PRIMARY_DECISION_POLICY}"
        )
        rows: list[dict[str, Any]] = []
        for replicate in range(int(repetitions)):
            sampled = rng.choice(
                unique_groups, size=len(unique_groups), replace=True
            )
            indices = np.concatenate([lookup[str(group)] for group in sampled])
            focal_metrics = _decision_metrics(
                q[indices], focal_decision[indices]
            )
            comparator_metrics = _decision_metrics(
                q[indices], comparator_decision[indices]
            )
            rows.append(
                {
                    "candidate_id": candidate_id,
                    "decision_policy": decision_policy,
                    "comparison": comparison,
                    "replicate": int(replicate),
                    "n_sampled_groups": int(len(unique_groups)),
                    "n_sampled_records": int(len(indices)),
                    **{
                        f"delta_{name}": float(focal_metrics[name])
                        - float(comparator_metrics[name])
                        for name in metric_names
                    },
                }
            )
        model_draws = pd.DataFrame(rows)
        draws_all.append(model_draws)
        for name in metric_names:
            values = model_draws[f"delta_{name}"].to_numpy(float)
            finite = values[np.isfinite(values)]
            if not len(finite):
                raise RuntimeError(
                    f"No finite policy bootstrap draws for {comparison}/{name}"
                )
            summaries.append(
                {
                    "candidate_id": candidate_id,
                    "decision_policy": decision_policy,
                    "comparison": comparison,
                    "metric": f"delta_{name}",
                    "observed_delta": float(focal_observed[name])
                    - float(comparator_observed[name]),
                    "bootstrap_mean": float(np.mean(finite)),
                    "bootstrap_median": float(np.median(finite)),
                    "ci95_low": float(np.quantile(finite, 0.025)),
                    "ci95_high": float(np.quantile(finite, 0.975)),
                    "probability_below_zero": float(np.mean(finite < 0.0)),
                    "probability_above_zero": float(np.mean(finite > 0.0)),
                    "n_bootstrap": int(repetitions),
                    "n_valid_bootstrap": int(len(finite)),
                    "n_records": int(len(merged)),
                    "n_connected_groups": int(len(unique_groups)),
                }
            )
    return pd.concat(draws_all, ignore_index=True), pd.DataFrame(summaries)


def _acceptance_audit(
    probability_metrics: pd.DataFrame,
    policy_metrics: pd.DataFrame,
    probability_bootstrap_summary: pd.DataFrame,
    policy_bootstrap_summary: pd.DataFrame,
    *,
    smoke: bool,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Evaluate the frozen development criteria without selecting a model."""

    nested_probability = probability_metrics.loc[
        probability_metrics["evaluation_model"].astype(str).eq(NESTED_MODEL)
    ]
    baseline_probability = probability_metrics.loc[
        probability_metrics["evaluation_model"].astype(str).eq("H0C0")
    ]
    nested_policy = policy_metrics.loc[
        policy_metrics["candidate_id"].astype(str).eq(NESTED_MODEL)
        & policy_metrics["decision_policy"].astype(str).eq(
            PRIMARY_DECISION_POLICY
        )
    ]
    baseline_policy = policy_metrics.loc[
        policy_metrics["candidate_id"].astype(str).eq("H0C0")
        & policy_metrics["decision_policy"].astype(str).eq(
            PRIMARY_DECISION_POLICY
        )
    ]
    if any(
        len(frame) != 1
        for frame in (
            nested_probability,
            baseline_probability,
            nested_policy,
            baseline_policy,
        )
    ):
        raise AssertionError("Acceptance metrics are not uniquely identified")
    nested_probability_row = nested_probability.iloc[0]
    baseline_probability_row = baseline_probability.iloc[0]
    nested_policy_row = nested_policy.iloc[0]
    baseline_policy_row = baseline_policy.iloc[0]

    probability_ci = probability_bootstrap_summary.loc[
        probability_bootstrap_summary["evaluation_model"]
        .astype(str)
        .eq(NESTED_MODEL)
        & probability_bootstrap_summary["metric"]
        .astype(str)
        .eq("delta_full_soft_log_loss")
    ]
    policy_ci = policy_bootstrap_summary.loc[
        policy_bootstrap_summary["candidate_id"]
        .astype(str)
        .eq(NESTED_MODEL)
        & policy_bootstrap_summary["decision_policy"]
        .astype(str)
        .eq(PRIMARY_DECISION_POLICY)
        & policy_bootstrap_summary["metric"]
        .astype(str)
        .eq("delta_modal_accuracy")
    ]
    if len(probability_ci) != 1 or len(policy_ci) != 1:
        raise AssertionError(
            "Bootstrap acceptance evidence is not uniquely bound to "
            "nested_selected versus H0C0"
        )

    log_loss = float(
        nested_probability_row["full_coverage_three_class_soft_log_loss"]
    )
    brier = float(
        nested_probability_row[
            "multiclass_brier_mean_sum_squared_error"
        ]
    )
    baseline_log_loss = float(
        baseline_probability_row[
            "full_coverage_three_class_soft_log_loss"
        ]
    )
    baseline_brier = float(
        baseline_probability_row[
            "multiclass_brier_mean_sum_squared_error"
        ]
    )
    correct_count = int(
        sum(
            int(nested_policy_row[column])
            for column in (
                "confusion_low_low",
                "confusion_120_120",
                "confusion_high_high",
            )
        )
    )
    baseline_correct_count = int(
        sum(
            int(baseline_policy_row[column])
            for column in (
                "confusion_low_low",
                "confusion_120_120",
                "confusion_high_high",
            )
        )
    )
    balanced_accuracy = float(nested_policy_row["balanced_accuracy"])
    macro_f1 = float(nested_policy_row["macro_f1"])
    probability_ci_high = float(probability_ci.iloc[0]["ci95_high"])
    accuracy_ci_low = float(policy_ci.iloc[0]["ci95_low"])
    evaluated = not bool(smoke)
    probability_pass = bool(
        evaluated
        and log_loss < ACCEPTANCE_SOFT_LOG_LOSS
        and brier <= ACCEPTANCE_BRIER
    )
    accuracy_pass = bool(
        evaluated
        and correct_count > ACCEPTANCE_CORRECT_COUNT
        and balanced_accuracy >= ACCEPTANCE_BALANCED_ACCURACY
        and macro_f1 >= ACCEPTANCE_MACRO_F1
    )
    bootstrap_pass = bool(
        evaluated and accuracy_ci_low > 0.0 and probability_ci_high < 0.0
    )
    rows = [
        {
            "criterion_id": "nested_full_soft_log_loss",
            "observed": log_loss,
            "comparator_observed": baseline_log_loss,
            "operator": "strictly_below",
            "threshold": ACCEPTANCE_SOFT_LOG_LOSS,
            "evaluated": evaluated,
            "passed": bool(evaluated and log_loss < ACCEPTANCE_SOFT_LOG_LOSS),
            "evidence_source": "aggregate_metrics.csv",
        },
        {
            "criterion_id": "nested_multiclass_brier",
            "observed": brier,
            "comparator_observed": baseline_brier,
            "operator": "at_or_below",
            "threshold": ACCEPTANCE_BRIER,
            "evaluated": evaluated,
            "passed": bool(evaluated and brier <= ACCEPTANCE_BRIER),
            "evidence_source": "aggregate_metrics.csv",
        },
        {
            "criterion_id": "nested_primary_correct_count",
            "observed": correct_count,
            "comparator_observed": baseline_correct_count,
            "operator": "strictly_above",
            "threshold": ACCEPTANCE_CORRECT_COUNT,
            "evaluated": evaluated,
            "passed": bool(
                evaluated and correct_count > ACCEPTANCE_CORRECT_COUNT
            ),
            "evidence_source": "policy_aggregate_metrics.csv",
        },
        {
            "criterion_id": "nested_primary_balanced_accuracy",
            "observed": balanced_accuracy,
            "comparator_observed": float(
                baseline_policy_row["balanced_accuracy"]
            ),
            "operator": "at_or_above",
            "threshold": ACCEPTANCE_BALANCED_ACCURACY,
            "evaluated": evaluated,
            "passed": bool(
                evaluated
                and balanced_accuracy >= ACCEPTANCE_BALANCED_ACCURACY
            ),
            "evidence_source": "policy_aggregate_metrics.csv",
        },
        {
            "criterion_id": "nested_primary_macro_f1",
            "observed": macro_f1,
            "comparator_observed": float(baseline_policy_row["macro_f1"]),
            "operator": "at_or_above",
            "threshold": ACCEPTANCE_MACRO_F1,
            "evaluated": evaluated,
            "passed": bool(evaluated and macro_f1 >= ACCEPTANCE_MACRO_F1),
            "evidence_source": "policy_aggregate_metrics.csv",
        },
        {
            "criterion_id": "nested_primary_accuracy_ci95_low",
            "observed": accuracy_ci_low,
            "comparator_observed": 0.0,
            "operator": "strictly_above",
            "threshold": 0.0,
            "evaluated": evaluated,
            "passed": bool(evaluated and accuracy_ci_low > 0.0),
            "evidence_source": (
                "policy_connected_group_bootstrap_summary.csv"
            ),
        },
        {
            "criterion_id": "nested_full_log_loss_delta_ci95_high",
            "observed": probability_ci_high,
            "comparator_observed": 0.0,
            "operator": "strictly_below",
            "threshold": 0.0,
            "evaluated": evaluated,
            "passed": bool(evaluated and probability_ci_high < 0.0),
            "evidence_source": "connected_group_bootstrap_summary.csv",
        },
    ]
    audit = {
        "evaluated": evaluated,
        "evaluation_scope": (
            "full_10x5_connected_group_outer_oof"
            if evaluated
            else "smoke_structure_only_not_evaluated"
        ),
        "candidate": NESTED_MODEL,
        "comparator": "H0C0",
        "probability_acceptance": probability_pass,
        "accuracy_acceptance": accuracy_pass,
        "bootstrap_accuracy_metric": (
            "primary_frozen_high_policy_delta_modal_accuracy"
        ),
        "bootstrap_log_loss_metric": "delta_full_soft_log_loss",
        "bootstrap_accuracy_ci95_low": accuracy_ci_low,
        "bootstrap_log_loss_ci95_high": probability_ci_high,
        "bootstrap_supported_development_gain": bootstrap_pass,
        "run_complete_regardless_of_improvement": True,
        "may_promote_active_model": False,
    }
    return audit, pd.DataFrame(rows)


def _error_routes(aggregated_policy: pd.DataFrame) -> pd.DataFrame:
    frame = aggregated_policy.copy()
    q = frame.loc[:, Q_COLUMNS].to_numpy(float)
    frame["target_modal_class_index"] = np.argmax(q, axis=1)
    frame["target_modal_class"] = [
        CLASS_LABELS[int(value)]
        for value in frame["target_modal_class_index"].to_numpy(int)
    ]
    frame["correct"] = frame["target_modal_class_index"].eq(
        frame["predicted_class_index"]
    )
    frame["posterior_mass_assigned_to_decision"] = q[
        np.arange(len(frame)), frame["predicted_class_index"].to_numpy(int)
    ]
    return (
        frame.groupby(
            [
                "candidate_id",
                "decision_policy",
                "target_modal_class",
                "predicted_class",
                "correct",
            ],
            as_index=False,
            sort=True,
        )
        .agg(
            n_records=("record_id", "size"),
            n_connected_groups=("cv_group_id", "nunique"),
            mean_posterior_mass_assigned_to_decision=(
                "posterior_mass_assigned_to_decision",
                "mean",
            ),
        )
    )


def _copy_bound_inputs(
    destination: Path,
    probability_parent: Path,
    policy_parent: Path,
    contract_path: Path,
) -> None:
    copies = {
        probability_parent / "inputs" / "records.csv": (
            destination / "inputs" / "records.csv"
        ),
        probability_parent
        / "registry"
        / "contiguous_three_class_soft_labels.csv": (
            destination
            / "registry"
            / "contiguous_three_class_soft_labels.csv"
        ),
        probability_parent / "folds" / "outer_split_manifest.csv": (
            destination / "folds" / "outer_split_manifest.csv"
        ),
        probability_parent / "folds" / "inner_split_manifest.csv": (
            destination / "folds" / "inner_split_manifest.csv"
        ),
        probability_parent / "analyses" / "oof_probabilities.csv": (
            destination / "inputs" / "probability_parent_oof.csv"
        ),
        probability_parent
        / "analyses"
        / "presto_inner_oof_candidates.csv": (
            destination / "inputs" / "probability_parent_H0_inner_oof.csv"
        ),
        probability_parent / "analyses" / "direct_gower_inner_oof.csv": (
            destination / "inputs" / "probability_parent_C0_inner_oof.csv"
        ),
        probability_parent / "analyses" / "outer_selections.csv": (
            destination / "inputs" / "probability_parent_selections.csv"
        ),
        policy_parent / "analyses" / "policy_oof_decisions.csv": (
            destination / "inputs" / "policy_parent_oof.csv"
        ),
        policy_parent / "analyses" / "outer_selections.csv": (
            destination / "inputs" / "policy_parent_selections.csv"
        ),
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
        PROJECT_ROOT
        / "src"
        / "ink_tafel_study"
        / "posterior_cardinal_contiguous_threeclass.py",
        PROJECT_ROOT
        / "src"
        / "ink_tafel_study"
        / "posterior_cardinal_contiguous_threeclass_presto_gate.py",
        PROJECT_ROOT
        / "src"
        / "ink_tafel_study"
        / "posterior_cardinal_contiguous_threeclass_presto_policy_v2.py",
        PROJECT_ROOT
        / "src"
        / "ink_tafel_study"
        / "feature_association_features.py",
        PROJECT_ROOT / "src" / "ink_tafel_study" / "cardinal_models.py",
        PROJECT_ROOT
        / "src"
        / "ink_tafel_study"
        / "cardinal_reduced_models.py",
        PROJECT_ROOT / "src" / "ink_tafel_study" / "presto_ordinal.py",
        PROJECT_ROOT
        / "src"
        / "ink_tafel_study"
        / "posterior_cardinal_inference.py",
        PROJECT_ROOT
        / "src"
        / "ink_tafel_study"
        / "presto_accuracy_development_reporting.py",
        PROJECT_ROOT / "src" / "ink_tafel_study" / "plot_style.py",
        PROJECT_ROOT / "src" / "ink_tafel_study" / "provenance.py",
        PROJECT_ROOT
        / "tests"
        / "test_posterior_cardinal_presto_accuracy_development_v1.py",
    ]
    files = inventory_files(sources, relative_to=REPOSITORY_ROOT)
    write_json(
        destination / "provenance" / "code_manifest.json",
        {"tree_sha256": tree_sha256(files), "files": files},
    )


def _write_report(
    destination: Path,
    probability_metrics: pd.DataFrame,
    policy_metrics: pd.DataFrame,
    bootstrap_summary: pd.DataFrame,
    qa: Mapping[str, Any],
) -> Path:
    report = destination / "report" / "accuracy_development_summary.md"
    selected = probability_metrics.loc[
        probability_metrics["evaluation_model"].isin(
            ["H0C0", NESTED_MODEL]
        )
    ].copy()
    policy_selected = policy_metrics.loc[
        (
            policy_metrics["candidate_id"].isin(["H0C0", NESTED_MODEL])
        )
    ].copy()
    probability_columns = [
        "evaluation_model",
        "full_coverage_three_class_soft_log_loss",
        "multiclass_brier_mean_sum_squared_error",
        "conditional_soft_log_loss_weighted_by_q_non_high",
        "modal_accuracy",
    ]
    probability_columns = [
        name for name in probability_columns if name in selected.columns
    ]
    policy_columns = [
        "candidate_id",
        "decision_policy",
        "modal_accuracy",
        "balanced_accuracy",
        "macro_f1",
        "posterior_expected_hard_accuracy",
        "predicted_high_count",
    ]
    lines = [
        "# PRESTO accuracy-development v1",
        "",
        (
            "This is post-hoc development evidence on the closed 97-record "
            "dataset. It is not independent confirmation and cannot replace "
            "the active model."
        ),
        "",
        "## Probability comparison",
        "",
        selected.loc[:, probability_columns].to_csv(index=False).strip(),
        "",
        "## Decision-policy comparison",
        "",
        policy_selected.loc[:, policy_columns].to_csv(index=False).strip(),
        "",
        "## Inference boundary",
        "",
        (
            f"Connected-group bootstrap rows: {len(bootstrap_summary)}; "
            f"replicates per comparison: {qa['bootstrap_repetitions']}."
        ),
        "",
        "All model, penalty, and threshold selection was confined to grouped "
        "outer-training data. The method family itself was proposed after "
        "review of the closed outer results, so global post-selection remains.",
        "",
    ]
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


def run_accuracy_development(
    probability_parent: str | Path,
    policy_parent: str | Path,
    destination: str | Path,
    *,
    n_jobs: int,
    smoke: bool = False,
    contract_path: str | Path = DEFAULT_CONTRACT_PATH,
) -> dict[str, Any]:
    """Run the isolated nested accuracy-development experiment."""

    if isinstance(n_jobs, bool) or int(n_jobs) < 1:
        raise ValueError("n_jobs must be a positive integer")
    contract, resolved_contract, contract_hash = load_contract(contract_path)
    probability_source = _resolve_path(probability_parent, base=Path.cwd())
    policy_source = _resolve_path(policy_parent, base=Path.cwd())
    output = _resolve_path(destination, base=Path.cwd())
    if probability_source == policy_source:
        raise ValueError("Probability and policy parents must be distinct")
    _assert_fresh_disjoint_destination(
        output, probability_source, policy_source
    )
    parents = dict(contract["immutable_parents"])
    probability_before = _verify_parent(
        probability_source,
        dict(parents["probability"]),
        name="probability",
    )
    policy_before = _verify_parent(
        policy_source,
        dict(parents["policy"]),
        name="policy",
    )
    tables = _load_parent_tables(probability_source, policy_source)
    records = tables["records"].copy()
    labels_with_group = tables["labels"].drop(
        columns=["cv_group_id"], errors="ignore"
    ).merge(
        records.loc[:, ["record_id", "cv_group_id"]],
        on="record_id",
        how="left",
        validate="one_to_one",
    )
    records_by_id = _indexed(records, name="records")
    labels_by_id = _indexed(labels_with_group, name="labels")

    selected_manifest = tables["outer"].copy()
    if smoke:
        first_repeat = int(selected_manifest["repeat"].min())
        selected_manifest = selected_manifest.loc[
            selected_manifest["repeat"].eq(first_repeat)
        ].copy()
    split_groups = [
        (int(repeat), int(fold), frame["record_id"].astype(str).tolist())
        for (repeat, fold), frame in selected_manifest.groupby(
            ["repeat", "fold"], sort=True
        )
    ]
    expected_splits = 5 if smoke else 50
    if len(split_groups) != expected_splits:
        raise AssertionError(
            f"Outer split count changed: expected={expected_splits}, "
            f"actual={len(split_groups)}"
        )
    results = Parallel(n_jobs=int(n_jobs), prefer="threads")(
        delayed(_run_outer_split)(
            records_by_id,
            labels_by_id,
            tables["inner"],
            tables["presto_inner"],
            tables["direct_inner"],
            tables["probability_selections"],
            tables["hybrid"],
            tables["active_policy"],
            repeat=repeat,
            fold=fold,
            test_ids=test_ids,
        )
        for repeat, fold, test_ids in split_groups
    )

    def concatenate(name: str) -> pd.DataFrame:
        return pd.concat(
            [result[name] for result in results],
            ignore_index=True,
            sort=False,
        )

    probability_oof = concatenate("probability_oof")
    primary_policy_oof = concatenate("primary_policy_oof")
    dual_policy_oof = concatenate("dual_policy_oof")
    policy_oof = pd.concat(
        [primary_policy_oof, dual_policy_oof],
        ignore_index=True,
        sort=False,
    )
    control_oof = concatenate("control_oof")
    outer_selections = concatenate("selection").sort_values(
        ["repeat", "fold"], kind="stable"
    )
    inner_arm_oof = concatenate("inner_arm_oof")
    nested_inner_oof = concatenate("nested_inner_oof")
    high_candidate_oof = concatenate("high_candidate_oof")
    conditional_candidate_oof = concatenate("conditional_candidate_oof")
    high_penalty_metrics = concatenate("high_penalty_metrics")
    c2_scale_metrics = concatenate("C2_scale_metrics")
    architecture_metrics = concatenate("architecture_metrics")
    dual_threshold_grid = concatenate("dual_threshold_grid")
    outer_audits = [result["audit"] for result in results]

    expected_repeats = 1 if smoke else 10
    oof_validation = validate_oof(
        probability_oof,
        expected_models=MAIN_MODELS,
        expected_repeats=expected_repeats,
        outer_manifest=selected_manifest,
    )
    if probability_oof["outer_test_used_for_selection"].astype(bool).any():
        raise AssertionError("Probability outer-test selection flag became true")
    if policy_oof["outer_test_used_for_selection"].astype(bool).any():
        raise AssertionError("Policy outer-test selection flag became true")
    if outer_selections["outer_test_used_for_selection"].astype(bool).any():
        raise AssertionError("Selection outer-test flag became true")

    aggregated_probability = aggregate_contiguous_oof(probability_oof)
    probability_tables = _metric_tables(
        probability_oof,
        aggregated_probability,
        entropy_threshold=ENTROPY_THRESHOLD,
    )
    primary_aggregated = _aggregate_primary_policy(primary_policy_oof)
    dual_aggregated = aggregate_mean_margins(dual_policy_oof)
    aggregated_policy = pd.concat(
        [primary_aggregated, dual_aggregated],
        ignore_index=True,
        sort=False,
    )
    policy_tables = _policy_metric_tables(policy_oof, aggregated_policy)
    (
        conditional_branch_oof,
        conditional_branch_aggregated,
        conditional_branch_metrics,
    ) = _conditional_branch_evaluation(
        probability_oof,
        control_oof,
    )
    control_aggregated = conditional_branch_aggregated.loc[
        conditional_branch_aggregated["conditional_model"].eq(
            IONOMER_CONTROL
        )
    ].copy()
    control_metrics = conditional_branch_metrics.loc[
        conditional_branch_metrics["conditional_model"].eq(IONOMER_CONTROL)
    ].copy()
    error_routes = _error_routes(aggregated_policy)
    record_contrasts = _probability_record_contrasts(
        aggregated_probability
    )
    repetitions = (
        SMOKE_BOOTSTRAP_REPETITIONS if smoke else BOOTSTRAP_REPETITIONS
    )
    probability_bootstrap, probability_bootstrap_summary = (
        _probability_bootstrap(record_contrasts, repetitions=repetitions)
    )
    policy_bootstrap, policy_bootstrap_summary = _policy_bootstrap(
        aggregated_policy, repetitions=repetitions
    )
    aggregate_probability_metrics = probability_tables["aggregate_metrics"]
    aggregate_policy_metrics = policy_tables["policy_aggregate_metrics"]
    acceptance_audit, acceptance_table = _acceptance_audit(
        aggregate_probability_metrics,
        aggregate_policy_metrics,
        probability_bootstrap_summary,
        policy_bootstrap_summary,
        smoke=smoke,
    )

    parent_probability = tables["hybrid"].merge(
        selected_manifest.loc[:, ["repeat", "fold", "record_id"]],
        on=["repeat", "fold", "record_id"],
        how="inner",
        validate="one_to_one",
    )
    h0c0 = probability_oof.loc[
        probability_oof["evaluation_model"].eq("H0C0")
    ].copy()
    parity = h0c0.merge(
        parent_probability,
        on=["repeat", "fold", "record_id", "cv_group_id"],
        suffixes=("_development", "_parent"),
        validate="one_to_one",
    )
    if len(parity) != len(selected_manifest):
        raise AssertionError("H0C0 comparator pairing lost OOF rows")
    maximum_h0c0_probability_error = float(
        np.max(
            np.abs(
                parity.loc[
                    :, [f"{column}_development" for column in P_COLUMNS]
                ].to_numpy(float)
                - parity.loc[
                    :, [f"{column}_parent" for column in P_COLUMNS]
                ].to_numpy(float)
            ),
            initial=0.0,
        )
    )
    if maximum_h0c0_probability_error > 1.0e-12:
        raise AssertionError("H0C0 probabilities no longer replay the parent")

    parent_policy = tables["active_policy"].merge(
        selected_manifest.loc[:, ["repeat", "fold", "record_id"]],
        on=["repeat", "fold", "record_id"],
        how="inner",
        validate="one_to_one",
    )
    h0c0_policy = primary_policy_oof.loc[
        primary_policy_oof["candidate_id"].eq("H0C0")
    ].copy()
    policy_parity = h0c0_policy.merge(
        parent_policy,
        on=["repeat", "fold", "record_id", "cv_group_id"],
        suffixes=("_development", "_parent"),
        validate="one_to_one",
    )
    if len(policy_parity) != len(selected_manifest):
        raise AssertionError("H0C0 policy comparator pairing lost OOF rows")
    margin_error = float(
        np.max(
            np.abs(
                policy_parity["high_margin"].to_numpy(float)
                - policy_parity["raw_threshold_margin"].to_numpy(float)
            ),
            initial=0.0,
        )
    )
    high_score_error = float(
        np.max(
            np.abs(
                policy_parity["high_score_development"].to_numpy(float)
                - policy_parity["high_score_parent"].to_numpy(float)
            ),
            initial=0.0,
        )
    )
    high_threshold_error = float(
        np.max(
            np.abs(
                policy_parity[
                    "selected_high_threshold_development"
                ].to_numpy(float)
                - policy_parity[
                    "selected_high_threshold_parent"
                ].to_numpy(float)
            ),
            initial=0.0,
        )
    )
    high_flags_exact = np.array_equal(
        policy_parity["predicted_high_development"]
        .astype(bool)
        .to_numpy(),
        policy_parity["predicted_high_parent"].astype(bool).to_numpy(),
    )
    if (
        margin_error != 0.0
        or high_score_error != 0.0
        or high_threshold_error != 0.0
        or not high_flags_exact
        or not np.array_equal(
            policy_parity[
                "predicted_class_index_development"
            ].to_numpy(int),
            policy_parity["predicted_class_index_parent"].to_numpy(int),
        )
    ):
        raise AssertionError("H0C0 policy no longer exactly replays the parent")

    probability_after = _verify_parent(
        probability_source,
        dict(parents["probability"]),
        name="probability",
    )
    policy_after = _verify_parent(
        policy_source,
        dict(parents["policy"]),
        name="policy",
    )
    probability_parent_unchanged = (
        probability_before["artifact_manifest_verification"][
            "actual_tree_sha256"
        ]
        == probability_after["artifact_manifest_verification"][
            "actual_tree_sha256"
        ]
    )
    policy_parent_unchanged = (
        policy_before["artifact_manifest_verification"]["actual_tree_sha256"]
        == policy_after["artifact_manifest_verification"][
            "actual_tree_sha256"
        ]
    )
    if not probability_parent_unchanged or not policy_parent_unchanged:
        raise AssertionError("An immutable parent changed during development")

    output.mkdir(parents=True)
    for name in ("inputs", "registry", "folds", "analyses", "provenance", "report"):
        (output / name).mkdir()
    _copy_bound_inputs(
        output, probability_source, policy_source, resolved_contract
    )
    _candidate_registry().to_csv(
        output / "registry" / "candidate_registry.csv", index=False
    )
    _feature_registry().to_csv(
        output / "registry" / "feature_construction_registry.csv",
        index=False,
    )
    frames = {
        "oof_probabilities": probability_oof,
        "oof_aggregated": aggregated_probability,
        "policy_oof_decisions": policy_oof,
        "policy_record_aggregated": aggregated_policy,
        "conditional_control_oof": control_oof,
        "conditional_control_aggregated": control_aggregated,
        "conditional_control_metrics": control_metrics,
        "conditional_branch_oof": conditional_branch_oof,
        "conditional_branch_aggregated": conditional_branch_aggregated,
        "conditional_branch_metrics": conditional_branch_metrics,
        "inner_candidate_oof": inner_arm_oof,
        "nested_selected_inner_oof": nested_inner_oof,
        "inner_high_candidate_oof": high_candidate_oof,
        "inner_conditional_candidate_oof": conditional_candidate_oof,
        "inner_candidate_metrics": architecture_metrics,
        "high_penalty_inner_metrics": high_penalty_metrics,
        "C2_scale_inner_metrics": c2_scale_metrics,
        "dual_threshold_inner_grid": dual_threshold_grid,
        "outer_selections": outer_selections,
        "error_routes": error_routes,
        "record_level_contrasts": record_contrasts,
        "connected_group_bootstrap": probability_bootstrap,
        "connected_group_bootstrap_summary": probability_bootstrap_summary,
        "policy_connected_group_bootstrap": policy_bootstrap,
        "policy_connected_group_bootstrap_summary": policy_bootstrap_summary,
        "acceptance_criteria": acceptance_table,
        **probability_tables,
        **policy_tables,
    }
    for name, frame in frames.items():
        frame.to_csv(output / "analyses" / f"{name}.csv", index=False)
    write_json(
        output / "analyses" / "outer_fit_audits.json",
        _jsonable(outer_audits),
    )

    selected_counts = {
        str(key): int(value)
        for key, value in outer_selections[
            "selected_architecture"
        ].value_counts().sort_index().items()
    }
    zero_mass_records = int(
        np.sum(
            labels_by_id.loc[:, Q_COLUMNS[:2]].to_numpy(float).sum(axis=1)
            <= 0.0
        )
    )
    nested_probability_metric = aggregate_probability_metrics.loc[
        aggregate_probability_metrics["evaluation_model"].eq(NESTED_MODEL)
    ].iloc[0]
    h0c0_probability_metric = aggregate_probability_metrics.loc[
        aggregate_probability_metrics["evaluation_model"].eq("H0C0")
    ].iloc[0]
    nested_primary_policy_metric = aggregate_policy_metrics.loc[
        aggregate_policy_metrics["candidate_id"].eq(NESTED_MODEL)
        & aggregate_policy_metrics["decision_policy"].eq(
            PRIMARY_DECISION_POLICY
        )
    ].iloc[0]
    h0c0_primary_policy_metric = aggregate_policy_metrics.loc[
        aggregate_policy_metrics["candidate_id"].eq("H0C0")
        & aggregate_policy_metrics["decision_policy"].eq(
            PRIMARY_DECISION_POLICY
        )
    ].iloc[0]
    qa = {
        "status": (
            "complete_smoke"
            if smoke
            else "complete_posthoc_accuracy_development"
        ),
        "contract_id": CONTRACT_ID,
        "contract_sha256": contract_hash,
        "analysis_role": "posthoc_adaptive_accuracy_development_sensitivity",
        "scientifically_releasable": False,
        "independent_confirmation": False,
        "may_replace_active_model": False,
        "global_method_family_proposed_after_closed_outer_results_seen": True,
        "nested_cv_does_not_remove_global_postselection": True,
        "n_records": int(len(records)),
        "n_connected_groups": int(records["cv_group_id"].nunique()),
        "connected_group_containment": True,
        "n_outer_splits": int(len(split_groups)),
        "n_probability_oof_rows": int(len(probability_oof)),
        "probability_oof_rows_per_model": {
            str(key): int(value)
            for key, value in probability_oof.groupby(
                "evaluation_model", sort=True
            ).size().items()
        },
        "genuine_outer_test_predictions_per_record_per_model": int(
            expected_repeats
        ),
        "n_primary_policy_oof_rows": int(len(primary_policy_oof)),
        "n_dual_policy_oof_rows": int(len(dual_policy_oof)),
        "n_control_oof_rows": int(len(control_oof)),
        "probability_oof_validation": oof_validation,
        "expected_models": list(MAIN_MODELS),
        "fixed_architectures": list(FIXED_ARMS),
        "nested_selected_unique_per_outer_split": bool(
            outer_selections.groupby(["repeat", "fold"])[
                "selected_architecture"
            ].size().eq(1).all()
        ),
        "selected_architecture_counts": selected_counts,
        "dual_threshold_architecture_source": NESTED_MODEL,
        "hard_utility_reselected_architecture": False,
        "outer_test_used_for_any_selection": False,
        "modal_or_hard_labels_used_for_any_selection": False,
        "posterior_argmax_used_for_training_or_selection": False,
        "zero_conditional_mass_records_in_registry": zero_mass_records,
        "zero_conditional_mass_rows_excluded_before_conditional_feature_fit": True,
        "ionomer_only_control_eligible_for_selection": False,
        "maximum_H0C0_probability_error": maximum_h0c0_probability_error,
        "maximum_inherited_high_margin_error": margin_error,
        "maximum_inherited_high_score_error": high_score_error,
        "maximum_inherited_high_threshold_error": high_threshold_error,
        "inherited_high_flags_exact": high_flags_exact,
        "H0C0_split_policy_decisions_exact_to_parent": True,
        "probability_parent_verified_before": probability_before["status"]
        == "pass",
        "probability_parent_verified_after": probability_after["status"]
        == "pass",
        "probability_parent_tree_unchanged": probability_parent_unchanged,
        "policy_parent_verified_before": policy_before["status"] == "pass",
        "policy_parent_verified_after": policy_after["status"] == "pass",
        "policy_parent_tree_unchanged": policy_parent_unchanged,
        "bootstrap_repetitions": int(repetitions),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_unit": "connected_group",
        "acceptance": acceptance_audit,
        "nested_full_soft_log_loss": float(
            nested_probability_metric[
                "full_coverage_three_class_soft_log_loss"
            ]
        ),
        "H0C0_full_soft_log_loss": float(
            h0c0_probability_metric[
                "full_coverage_three_class_soft_log_loss"
            ]
        ),
        "nested_primary_modal_accuracy": float(
            nested_primary_policy_metric["modal_accuracy"]
        ),
        "H0C0_primary_modal_accuracy": float(
            h0c0_primary_policy_metric["modal_accuracy"]
        ),
    }
    write_json(output / "analyses" / "analysis_qa.json", _jsonable(qa))
    report = _write_report(
        output,
        aggregate_probability_metrics,
        aggregate_policy_metrics,
        probability_bootstrap_summary,
        qa,
    )
    write_json(
        output / "report" / "validation_report.json",
        {
            "overall_assessment": (
                "structural_smoke_only"
                if smoke
                else "posthoc_development_not_independent_confirmation"
            ),
            "scientifically_releasable": False,
            "independent_confirmation": False,
            "may_replace_active_model": False,
            "H0C0_exact_replay": bool(
                maximum_h0c0_probability_error <= 1.0e-12
                and margin_error == 0.0
            ),
            "selection_leakage_detected": False,
            "qa": _jsonable(qa),
            "report": str(report),
        },
    )
    from .presto_accuracy_development_reporting import (
        build_accuracy_development_reporting,
    )

    reporting_qa = build_accuracy_development_reporting(
        output,
        active_probability_parent=probability_source,
        active_policy_parent=policy_source,
        formats=("png", "pdf"),
        dpi=300,
        build_html=True,
        execute_notebook=True,
    )
    technical_report = output / "report" / "technical_report.html"
    companion_notebook = (
        output
        / "notebooks"
        / "presto_accuracy_development_v1_companion.ipynb"
    )
    receipt_path = output / "report" / "portable_report_receipt.json"
    if not technical_report.is_file() or not companion_notebook.is_file():
        raise RuntimeError("Required technical report or notebook is missing")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    stages = dict(receipt.get("stages", {}))
    if (
        stages.get("validation") != "passed"
        or stages.get("package") != "passed"
    ):
        raise RuntimeError(
            f"Portable report validation/package failed: {stages}"
        )
    if reporting_qa.get("notebook_execution") != "passed":
        raise RuntimeError("Companion notebook execution did not pass")
    if int(reporting_qa.get("n_publication_figures", -1)) != 5:
        raise RuntimeError("Publication-figure family count changed")
    reporting_headline = dict(reporting_qa.get("headline_metrics", {}))
    if (
        bool(reporting_headline.get("acceptance_evaluated"))
        != bool(acceptance_audit["evaluated"])
        or bool(reporting_headline.get("probability_acceptance"))
        != bool(acceptance_audit["probability_acceptance"])
        or bool(reporting_headline.get("accuracy_acceptance"))
        != bool(acceptance_audit["accuracy_acceptance"])
        or bool(
            reporting_headline.get(
                "bootstrap_supported_development_gain"
            )
        )
        != bool(acceptance_audit["bootstrap_supported_development_gain"])
    ):
        raise AssertionError(
            "Reporting acceptance status differs from the runner audit"
        )

    probability_after = _verify_parent(
        probability_source,
        dict(parents["probability"]),
        name="probability",
    )
    policy_after = _verify_parent(
        policy_source,
        dict(parents["policy"]),
        name="policy",
    )
    probability_parent_unchanged = (
        probability_before["artifact_manifest_verification"][
            "actual_tree_sha256"
        ]
        == probability_after["artifact_manifest_verification"][
            "actual_tree_sha256"
        ]
    )
    policy_parent_unchanged = (
        policy_before["artifact_manifest_verification"][
            "actual_tree_sha256"
        ]
        == policy_after["artifact_manifest_verification"][
            "actual_tree_sha256"
        ]
    )
    if not probability_parent_unchanged or not policy_parent_unchanged:
        raise AssertionError(
            "An immutable parent changed during reporting or packaging"
        )
    qa.update(
        {
            "probability_parent_verified_after": True,
            "probability_parent_tree_unchanged": True,
            "policy_parent_verified_after": True,
            "policy_parent_tree_unchanged": True,
            "reporting": {
                "status": "pass",
                "n_publication_figures": int(
                    reporting_qa["n_publication_figures"]
                ),
                "figure_formats": list(reporting_qa["figure_formats"]),
                "dpi": int(reporting_qa["dpi"]),
                "portable_report_validation": stages["validation"],
                "portable_report_package": stages["package"],
                "portable_report_verification": stages.get("verification"),
                "notebook_execution": reporting_qa[
                    "notebook_execution"
                ],
                "technical_report": str(technical_report),
                "companion_notebook": str(companion_notebook),
            },
        }
    )
    write_json(output / "analyses" / "analysis_qa.json", _jsonable(qa))
    write_json(
        output / "report" / "validation_report.json",
        {
            "overall_assessment": (
                "structural_smoke_only"
                if smoke
                else "posthoc_development_not_independent_confirmation"
            ),
            "scientifically_releasable": False,
            "independent_confirmation": False,
            "may_replace_active_model": False,
            "H0C0_exact_replay": bool(
                maximum_h0c0_probability_error == 0.0
                and margin_error == 0.0
                and high_score_error == 0.0
                and high_threshold_error == 0.0
                and high_flags_exact
            ),
            "selection_leakage_detected": False,
            "qa": _jsonable(qa),
            "summary_report": str(report),
            "technical_report": str(technical_report),
            "companion_notebook": str(companion_notebook),
        },
    )
    _write_code_manifest(output, resolved_contract)
    write_json(
        output / "provenance" / "environment_manifest.json",
        environment_manifest(REPOSITORY_ROOT),
    )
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
            "probability": {
                "before": probability_before,
                "after": probability_after,
                "tree_unchanged": probability_parent_unchanged,
            },
            "policy": {
                "before": policy_before,
                "after": policy_after,
                "tree_unchanged": policy_parent_unchanged,
            },
        },
    )
    write_json(
        output / "provenance" / "run_mode.json",
        {
            "smoke": bool(smoke),
            "n_jobs": int(n_jobs),
            "parallel_backend": "joblib_threads",
            "n_outer_splits": int(len(split_groups)),
            "bootstrap_repetitions": int(repetitions),
        },
    )
    manifest_path = output / "artifact_manifest.json"
    write_json(manifest_path, artifact_manifest(output))
    verification = verify_artifact_manifest(output, manifest_path)
    if verification["status"] != "pass":
        raise RuntimeError(
            f"Accuracy-development artifact manifest failed: {verification}"
        )
    return {
        "status": qa["status"],
        "run_dir": str(output),
        "summary_report": str(report),
        "technical_report": str(technical_report),
        "companion_notebook": str(companion_notebook),
        "contract_sha256": contract_hash,
        "maximum_H0C0_probability_error": maximum_h0c0_probability_error,
        "maximum_inherited_high_margin_error": margin_error,
        "nested_full_soft_log_loss": qa["nested_full_soft_log_loss"],
        "nested_primary_modal_accuracy": qa[
            "nested_primary_modal_accuracy"
        ],
        "acceptance": acceptance_audit,
        "artifact_tree_sha256": verification["actual_tree_sha256"],
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run isolated PRESTO H0/H1 x C0/C1/C2 accuracy development"
        )
    )
    parser.add_argument("--probability-parent", required=True)
    parser.add_argument("--policy-parent", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--n-jobs", required=True, type=int)
    parser.add_argument("--contract", default=str(DEFAULT_CONTRACT_PATH))
    parser.add_argument("--smoke", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    result = run_accuracy_development(
        probability_parent=args.probability_parent,
        policy_parent=args.policy_parent,
        destination=args.run_dir,
        n_jobs=args.n_jobs,
        smoke=args.smoke,
        contract_path=args.contract,
    )
    print(json.dumps(_jsonable(result), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
