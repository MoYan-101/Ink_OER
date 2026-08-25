from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import ink_tafel_study.posterior_cardinal_presto_accuracy_development_v1 as stage
from ink_tafel_study.feature_association_features import (
    FROZEN_ASSOCIATION_PANELS,
)
from ink_tafel_study.posterior_cardinal_inference import (
    paired_connected_group_bootstrap,
)
from ink_tafel_study.provenance import (
    sha256_file,
    verify_artifact_manifest,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
ACTIVE_MODEL_ROOT = (
    REPOSITORY_ROOT
    / "RESULTS"
    / "04_MODEL"
    / "PRESTO_policy_v2_complete"
)
PROBABILITY_PARENT = ACTIVE_MODEL_ROOT / "probability_engine"
POLICY_PARENT = ACTIVE_MODEL_ROOT / "policy_v2"

FIXED_CANDIDATES = {
    "H0C0",
    "H0C1",
    "H0C2",
    "H1C0",
    "H1C1",
    "H1C2",
}
EXPECTED_MODELS = (*sorted(FIXED_CANDIDATES), "nested_selected")
NONELIGIBLE_CONTROL = "C1_ionomer_only_control"
Q_COLUMNS = ("q_low_60_side", "q_120_side", "q_high_off")
P_COLUMNS = ("p_low_60_side", "p_120_side", "p_high_off")


def _active_records_and_labels() -> tuple[pd.DataFrame, pd.DataFrame]:
    records = pd.read_csv(PROBABILITY_PARENT / "inputs" / "records.csv")
    labels = pd.read_csv(
        PROBABILITY_PARENT
        / "registry"
        / "contiguous_three_class_soft_labels.csv"
    )
    records["record_id"] = records["record_id"].astype(str)
    labels["record_id"] = labels["record_id"].astype(str)
    return records, labels


def test_contract_is_hash_bound_and_candidate_registry_is_finite() -> None:
    contract, path, digest = stage.load_contract()

    assert digest == stage.CONTRACT_SHA256
    assert sha256_file(path) == stage.CONTRACT_SHA256
    assert contract["contract_id"] == stage.CONTRACT_ID
    assert contract["scientific_scope"]["expected_records"] == 97
    assert contract["scientific_scope"]["expected_connected_groups"] == 80
    assert contract["scientific_scope"]["independent_confirmation"] is False
    assert contract["scientific_scope"]["scientifically_releasable"] is False
    assert contract["development_boundary"][
        "candidates_were_proposed_after_reviewing_closed_outer_oof"
    ] is True
    assert contract["development_boundary"][
        "nested_cv_does_not_remove_global_postselection"
    ] is True

    architecture_contract = contract["candidate_architectures"]
    assert tuple(architecture_contract["fixed_arms"]) == stage.FIXED_ARMS
    assert architecture_contract["adaptive_output"] == stage.NESTED_MODEL
    assert architecture_contract["complexity_rank"] == dict(
        stage.COMPLEXITY_RANK
    )
    registry = stage.candidate_registry()
    required = {
        "candidate_id",
        "candidate_type",
        "high_feature_set",
        "conditional_model",
        "eligible_for_architecture_selection",
        "complexity_rank",
        "analysis_role",
    }
    assert required.issubset(registry.columns)
    assert registry["candidate_id"].is_unique
    assert FIXED_CANDIDATES.issubset(set(registry["candidate_id"]))
    assert NONELIGIBLE_CONTROL in set(registry["candidate_id"])
    eligible = registry.loc[
        registry["eligible_for_architecture_selection"].astype(bool),
        "candidate_id",
    ]
    assert set(eligible) == FIXED_CANDIDATES
    assert contract["nested_architecture_selection"][
        "hard_or_modal_labels_used"
    ] is False
    acceptance = contract["acceptance_criteria"]
    assert acceptance["primary_probability"][
        "full_soft_log_loss_strictly_below"
    ] == stage.ACCEPTANCE_SOFT_LOG_LOSS
    assert acceptance["primary_frozen_high_policy"][
        "modal_correct_count_strictly_above"
    ] == stage.ACCEPTANCE_CORRECT_COUNT
    assert acceptance["bootstrap_supported_development_gain"][
        "probability_and_accuracy_rows_must_not_come_from_different_candidates"
    ] is True
    assert contract["validation"][
        "outer_test_used_for_feature_model_penalty_or_threshold_selection"
    ] is False


def test_conditional_targets_weights_and_zero_mass_exclusion() -> None:
    q = np.asarray(
        [
            [0.70, 0.30, 0.00],
            [0.00, 0.00, 1.00],
            [0.20, 0.30, 0.50],
            [0.00, 0.25, 0.75],
        ],
        dtype=float,
    )

    conditional, weights, positive = stage.conditional_target_weights(q)

    assert np.array_equal(weights, np.asarray([1.0, 0.0, 0.5, 0.25]))
    assert np.array_equal(positive, np.asarray([True, False, True, True]))
    assert conditional.shape[0] == len(q)
    if conditional.ndim == 1:
        assert np.allclose(conditional[positive], [0.70, 0.40, 0.00])
    else:
        assert conditional.shape == (4, 2)
        assert np.allclose(
            conditional[positive],
            [[0.70, 0.30], [0.40, 0.60], [0.00, 1.00]],
        )
        assert np.allclose(conditional[positive].sum(axis=1), 1.0)
    assert np.isfinite(conditional).all()


def test_joint_builder_adds_ionomer_and_signed_polarity_locally() -> None:
    records, labels = _active_records_and_labels()
    frame = records.merge(
        labels.loc[:, ["record_id", *Q_COLUMNS]],
        on="record_id",
        validate="one_to_one",
    )
    train = frame.iloc[:32].reset_index(drop=True)
    test = frame.iloc[32:42].reset_index(drop=True)
    _, conditional_weights, _ = stage.conditional_target_weights(
        train.loc[:, Q_COLUMNS].to_numpy(float)
    )
    frozen_before = tuple(FROZEN_ASSOCIATION_PANELS)

    engineered_train, engineered_test, audit = stage.build_joint_features(
        train,
        test,
        conditional_weights,
        include_polarity=True,
    )

    assert tuple(FROZEN_ASSOCIATION_PANELS) == frozen_before
    assert "context_plus_ionomer_ratio_and_polarity" not in (
        FROZEN_ASSOCIATION_PANELS
    )
    assert {
        "log1p_ionomer_to_solvent_ratio",
        "solvent_polarity_coordinate",
    }.issubset(engineered_train.columns)
    assert tuple(engineered_train.columns) == tuple(engineered_test.columns)
    assert len(engineered_test) == len(test)
    assert np.isfinite(
        engineered_train.select_dtypes(include=[np.number]).to_numpy(float)
    ).all()
    assert np.isfinite(
        engineered_test.select_dtypes(include=[np.number]).to_numpy(float)
    ).all()
    assert audit["feature_engineering_fit_scope"] == (
        "positive_conditional_weight_training_rows_only"
    )
    assert audit["property"]["signed_dielectric_loading"] >= 0.0


def test_joint_builder_excludes_zero_conditional_mass_before_fitting() -> None:
    records, _ = _active_records_and_labels()
    train = records.iloc[:24].reset_index(drop=True)
    test = records.iloc[24:30].reset_index(drop=True)
    weights = np.ones(len(train), dtype=float)
    weights[0] = 0.0

    contaminated = train.copy()
    contaminated.loc[0, "ionomer_to_solvent_ratio"] = 1.0e12
    contaminated.loc[
        0,
        "solvent_mixture_property_proxy_dielectric_constant_best_available",
    ] = 1.0e12
    first_train, first_test, first_audit = stage.build_joint_features(
        contaminated,
        test,
        weights,
        include_polarity=True,
    )
    second_train, second_test, second_audit = stage.build_joint_features(
        train.iloc[1:].reset_index(drop=True),
        test,
        np.ones(len(train) - 1, dtype=float),
        include_polarity=True,
    )

    pd.testing.assert_frame_equal(
        first_train.reset_index(drop=True),
        second_train.reset_index(drop=True),
    )
    pd.testing.assert_frame_equal(
        first_test.reset_index(drop=True),
        second_test.reset_index(drop=True),
    )
    assert first_audit["n_zero_weight_records_excluded_before_feature_fit"] == 1
    assert second_audit["n_zero_weight_records_excluded_before_feature_fit"] == 0


def test_high_feature_builder_distinguishes_h0_and_h1() -> None:
    records, _ = _active_records_and_labels()
    train = records.iloc[:36].reset_index(drop=True)
    test = records.iloc[36:44].reset_index(drop=True)
    train_groups = train["cv_group_id"].astype(str).tolist()

    h0_train, h0_test, h1_train, h1_test, audit = (
        stage.build_high_features(train, train_groups, test)
    )

    assert tuple(h0_train.columns) == ("gower_novelty",)
    assert tuple(h0_test.columns) == ("gower_novelty",)
    assert tuple(h1_train.columns) == (
        "gower_novelty",
        "solvent_polarity_coordinate",
    )
    assert tuple(h1_test.columns) == tuple(h1_train.columns)
    assert np.array_equal(
        h0_train["gower_novelty"].to_numpy(float),
        h1_train["gower_novelty"].to_numpy(float),
    )
    assert np.array_equal(
        h0_test["gower_novelty"].to_numpy(float),
        h1_test["gower_novelty"].to_numpy(float),
    )
    assert audit["same_connected_group_excluded_from_training_novelty"] is True
    assert audit["H1_numeric_features"] == [
        "gower_novelty",
        "solvent_polarity_coordinate",
    ]
    assert audit["signed_dielectric_loading"] >= 0.0


def test_hybrid_is_a_simplex_and_preserves_both_branch_identities() -> None:
    p_high = np.asarray([0.20, 0.80, 0.00], dtype=float)
    conditional = np.asarray(
        [[0.75, 0.25], [0.25, 0.75], [0.40, 0.60]],
        dtype=float,
    )

    hybrid = stage.combine_hybrid(p_high, conditional)

    assert hybrid.shape == (3, 3)
    assert np.isfinite(hybrid).all()
    assert (hybrid >= 0).all()
    assert np.allclose(hybrid.sum(axis=1), 1.0)
    assert np.array_equal(hybrid[:, 2], p_high)
    recovered = hybrid[:, :2] / hybrid[:, :2].sum(axis=1, keepdims=True)
    assert np.allclose(recovered, conditional)


def test_architecture_selector_uses_registered_tie_breaks() -> None:
    rows = pd.DataFrame(
        [
            {
                "candidate_id": "H1C2",
                "full_soft_log_loss": 0.80,
                "multiclass_brier": 0.30,
                "conditional_soft_log_loss": 0.50,
                "complexity_rank": 4,
                "fit_failures": 0,
            },
            {
                "candidate_id": "H1C1",
                "full_soft_log_loss": 0.80,
                "multiclass_brier": 0.30,
                "conditional_soft_log_loss": 0.50,
                "complexity_rank": 3,
                "fit_failures": 0,
            },
            {
                "candidate_id": "H0C2",
                "full_soft_log_loss": 0.80,
                "multiclass_brier": 0.30,
                "conditional_soft_log_loss": 0.50,
                "complexity_rank": 3,
                "fit_failures": 0,
            },
            {
                "candidate_id": "H0C0",
                "full_soft_log_loss": 0.81,
                "multiclass_brier": 0.20,
                "conditional_soft_log_loss": 0.40,
                "complexity_rank": 1,
                "fit_failures": 0,
            },
        ]
    )

    selected = stage.select_architecture(rows)

    assert selected["candidate_id"] == "H0C2"


@pytest.mark.parametrize(
    ("left_updates", "right_updates", "expected"),
    [
        ({"multiclass_brier": 0.29}, {}, "H0C1"),
        (
            {"conditional_soft_log_loss": 0.49},
            {},
            "H0C1",
        ),
        ({"complexity_rank": 1}, {}, "H0C1"),
        ({}, {}, "H0C1"),
    ],
)
def test_architecture_selector_applies_each_tie_break_in_order(
    left_updates: dict[str, float],
    right_updates: dict[str, float],
    expected: str,
) -> None:
    common: dict[str, float | int] = {
        "full_soft_log_loss": 0.80,
        "multiclass_brier": 0.30,
        "conditional_soft_log_loss": 0.50,
        "complexity_rank": 2,
        "fit_failures": 0,
    }
    left = {"candidate_id": "H0C1", **common, **left_updates}
    right = {"candidate_id": "H0C2", **common, **right_updates}

    selected = stage.select_architecture(pd.DataFrame([right, left]))

    assert selected["candidate_id"] == expected


def test_branch_hyperparameter_selectors_use_conservative_ties() -> None:
    high_rows: list[dict[str, object]] = []
    q_high = [0.1, 0.2, 0.8, 0.9]
    p_high = [0.2, 0.2, 0.8, 0.8]
    for penalty in (0.003, 0.03):
        for inner_fold, (target, prediction) in enumerate(
            zip(q_high, p_high, strict=True)
        ):
            high_rows.append(
                {
                    "penalty": penalty,
                    "inner_fold": inner_fold,
                    "q_high_off": target,
                    "p_high_off": prediction,
                    "fit_failed": False,
                }
            )
    high_selected, high_grid = stage._select_high_penalty(
        pd.DataFrame(high_rows)
    )
    assert high_selected["penalty"] == 0.03
    assert high_grid["selected"].sum() == 1

    map_rows: list[dict[str, object]] = []
    targets = np.asarray(
        [
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
            [0.7, 0.2, 0.1],
        ]
    )
    predictions = 0.9 * targets + 0.1 / 3.0
    for scale in (0.25, 1.0):
        for inner_fold, (target, prediction) in enumerate(
            zip(targets, predictions, strict=True)
        ):
            conditional_prediction = prediction[:2] / prediction[:2].sum()
            map_rows.append(
                {
                    "feature_prior_scale": scale,
                    "inner_fold": inner_fold,
                    **dict(zip(Q_COLUMNS, target, strict=True)),
                    "p_conditional_low": conditional_prediction[0],
                    "p_conditional_intermediate": conditional_prediction[1],
                    "fit_failed": False,
                }
            )
    map_selected, map_grid = stage._select_map_scale(pd.DataFrame(map_rows))
    assert map_selected["feature_prior_scale"] == 0.25
    assert map_grid["selected"].sum() == 1


def test_architecture_selector_fails_closed_on_failures_or_outer_modal_fields() -> None:
    valid = pd.DataFrame(
        [
            {
                "candidate_id": "H0C0",
                "full_soft_log_loss": 0.80,
                "multiclass_brier": 0.30,
                "conditional_soft_log_loss": 0.50,
                "complexity_rank": 1,
                "fit_failures": 0,
            }
        ]
    )
    failed = valid.copy()
    failed["fit_failures"] = 1
    with pytest.raises((RuntimeError, ValueError)):
        stage.select_architecture(failed)

    for forbidden in ("outer_modal_accuracy", "posterior_modal_label"):
        contaminated = valid.assign(**{forbidden: [1.0]})
        with pytest.raises((KeyError, ValueError)):
            stage.select_architecture(contaminated)

    outer_selected = valid.assign(outer_test_used_for_selection=True)
    with pytest.raises(ValueError, match="outer"):
        stage.select_architecture(outer_selected)


def test_dual_threshold_selector_enforces_cap_and_conservative_ties() -> None:
    inner_oof = pd.DataFrame(
        {
            "candidate_id": ["nested_selected"] * 6,
            "inner_fold": [0, 0, 1, 1, 2, 3],
            "q_low_60_side": [0.9, 0.8, 0.2, 0.1, 0.1, 0.0],
            "q_120_side": [0.1, 0.2, 0.8, 0.9, 0.1, 0.0],
            "q_high_off": [0.0, 0.0, 0.0, 0.0, 0.8, 1.0],
            # Every registered High threshold and Intermediate threshold
            # produces the same all-Low decision. The deterministic final
            # tie-break must therefore choose the two highest thresholds.
            "p_low_60_side": [0.891] * 6,
            "p_120_side": [0.099] * 6,
            "p_high_off": [0.010] * 6,
        }
    )

    selected, grid = stage.select_dual_thresholds(inner_oof)

    assert selected["selected_high_threshold"] == max(stage.HIGH_THRESHOLDS)
    assert selected["selected_intermediate_threshold"] == max(
        stage.INTERMEDIATE_THRESHOLDS
    )
    assert selected["soft_high_false_positive_rate"] <= (
        stage.EXPECTED_HIGH_FPR_CAP
    )
    assert grid["selected"].sum() == 1
    assert grid.loc[grid["selected"], "passes_expected_fpr_cap"].all()


def test_dual_thresholds_cannot_reselect_a_fixed_arm_or_read_hard_accuracy() -> None:
    inner_oof = pd.DataFrame(
        {
            "candidate_id": ["nested_selected"] * 4,
            "inner_fold": [0, 1, 2, 3],
            "q_low_60_side": [0.8, 0.1, 0.1, 0.0],
            "q_120_side": [0.1, 0.8, 0.1, 0.0],
            "q_high_off": [0.1, 0.1, 0.8, 1.0],
            "p_low_60_side": [0.7, 0.2, 0.1, 0.1],
            "p_120_side": [0.2, 0.7, 0.1, 0.1],
            "p_high_off": [0.1, 0.1, 0.8, 0.8],
        }
    )
    fixed_arm = inner_oof.assign(candidate_id="H1C2")
    with pytest.raises(ValueError, match="nested_selected|probability-selected"):
        stage.select_dual_thresholds(fixed_arm)

    mixed_architectures = pd.concat(
        [inner_oof, inner_oof.assign(candidate_id="H0C0")],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="nested_selected|probability-selected"):
        stage.select_dual_thresholds(mixed_architectures)

    contaminated = inner_oof.assign(modal_accuracy=1.0)
    with pytest.raises((KeyError, ValueError), match="modal|hard|required"):
        stage.select_dual_thresholds(contaminated)

    outer_selected = inner_oof.assign(outer_test_used_for_selection=True)
    with pytest.raises(ValueError, match="outer"):
        stage.select_dual_thresholds(outer_selected)


def _policy_rows_for_mean_margin() -> pd.DataFrame:
    specifications = {
        "high": [(0.60, 0.50, 0.40, 0.50), (0.45, 0.50, 0.40, 0.50)],
        "intermediate": [
            (0.10, 0.20, 0.65, 0.50),
            (0.10, 0.20, 0.75, 0.50),
        ],
        "low": [(0.10, 0.20, 0.40, 0.50), (0.10, 0.20, 0.55, 0.60)],
    }
    target = {
        "high": (0.05, 0.05, 0.90),
        "intermediate": (0.10, 0.80, 0.10),
        "low": (0.90, 0.05, 0.05),
    }
    rows: list[dict[str, object]] = []
    for record_id, repeat_values in specifications.items():
        for repeat, (p_high, t_high, conditional_i, t_i) in enumerate(
            repeat_values
        ):
            non_high = 1.0 - p_high
            p_intermediate = non_high * conditional_i
            p_low = non_high - p_intermediate
            q_low, q_intermediate, q_high = target[record_id]
            high_margin = p_high - t_high
            intermediate_margin = conditional_i - t_i
            predicted = (
                2
                if high_margin >= 0
                else 1
                if intermediate_margin >= 0
                else 0
            )
            rows.append(
                {
                    "repeat": repeat,
                    "fold": repeat,
                    "record_id": record_id,
                    "cv_group_id": f"g_{record_id}",
                    "q_low_60_side": q_low,
                    "q_120_side": q_intermediate,
                    "q_high_off": q_high,
                    "candidate_id": "nested_selected",
                    "decision_policy": "dual_threshold_nested_sensitivity",
                    "p_low_60_side": p_low,
                    "p_120_side": p_intermediate,
                    "p_high_off": p_high,
                    "selected_high_threshold": t_high,
                    "high_score": p_high,
                    "high_margin": high_margin,
                    "conditional_intermediate_probability": conditional_i,
                    "selected_intermediate_threshold": t_i,
                    "intermediate_margin": intermediate_margin,
                    "predicted_class_index": predicted,
                    "predicted_class": ("low_60_side", "120_side", "high_off")[
                        predicted
                    ],
                    "predicted_high": predicted == 2,
                    "outer_test_used_for_selection": False,
                }
            )
    return pd.DataFrame(rows)


def test_mean_margin_aggregation_is_target_blind_and_hierarchical() -> None:
    rows = _policy_rows_for_mean_margin()
    aggregated = stage.aggregate_mean_margins(rows)
    changed_targets = rows.copy()
    changed_targets.loc[:, Q_COLUMNS] = changed_targets.loc[
        :, Q_COLUMNS[::-1]
    ].to_numpy(float)
    aggregated_changed_targets = stage.aggregate_mean_margins(changed_targets)

    expected = {"high": 2, "intermediate": 1, "low": 0}
    actual = aggregated.set_index("record_id")["predicted_class_index"].to_dict()
    assert actual == expected
    left = aggregated.sort_values("record_id")[
        ["record_id", "predicted_class_index", "predicted_high"]
    ].reset_index(drop=True)
    right = aggregated_changed_targets.sort_values("record_id")[
        ["record_id", "predicted_class_index", "predicted_high"]
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right)
    assert aggregated["record_aggregation_rule"].eq(
        "high_if_mean_pHigh_minus_tHigh_nonnegative_then_"
        "intermediate_if_mean_pIntermediateConditional_minus_tIntermediate_"
        "nonnegative"
    ).all()


def test_fold_manifest_validation_detects_connected_group_crossing() -> None:
    records = pd.read_csv(PROBABILITY_PARENT / "inputs" / "records.csv")
    outer = pd.read_csv(PROBABILITY_PARENT / "folds" / "outer_split_manifest.csv")
    inner = pd.read_csv(PROBABILITY_PARENT / "folds" / "inner_split_manifest.csv")

    audit = stage.validate_fold_manifest(records, outer, inner)
    assert audit["status"] == "pass"
    assert audit["n_records"] == 97
    assert audit["n_connected_groups"] == 80
    assert audit["connected_group_containment"] is True

    repeated_group = (
        outer.loc[outer["repeat"].eq(outer["repeat"].min())]
        .groupby("cv_group_id")
        .filter(lambda frame: len(frame) > 1)["cv_group_id"]
        .iloc[0]
    )
    contaminated = outer.copy()
    selected = contaminated["repeat"].eq(contaminated["repeat"].min()) & (
        contaminated["cv_group_id"].astype(str).eq(str(repeated_group))
    )
    position = contaminated.index[selected][0]
    original_fold = int(contaminated.loc[position, "fold"])
    contaminated.loc[position, "fold"] = (original_fold + 1) % 5
    with pytest.raises(ValueError, match="group|connected"):
        stage.validate_fold_manifest(records, contaminated, inner)


def _valid_small_oof() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    targets = (
        (0.8, 0.1, 0.1),
        (0.1, 0.8, 0.1),
        (0.1, 0.1, 0.8),
    )
    for model_index, model in enumerate(("m1", "m2")):
        for repeat in range(2):
            for record_index in range(97):
                record_id = f"r{record_index + 1:03d}"
                target = targets[record_index % len(targets)]
                prediction = np.asarray(target, dtype=float) * (
                    0.90 - 0.05 * model_index
                ) + np.asarray([1 / 3, 1 / 3, 1 / 3]) * (
                    0.10 + 0.05 * model_index
                )
                rows.append(
                    {
                        "evaluation_model": model,
                        "repeat": repeat,
                        "fold": record_index % 5,
                        "record_id": record_id,
                        "cv_group_id": f"g{record_index + 1}",
                        **dict(zip(Q_COLUMNS, target, strict=True)),
                        **dict(zip(P_COLUMNS, prediction, strict=True)),
                        "outer_test_used_for_selection": False,
                    }
                )
    return pd.DataFrame(rows)


def test_oof_validator_checks_probability_and_complete_repeat_coverage() -> None:
    valid = _valid_small_oof()
    audit = stage.validate_oof(valid, ("m1", "m2"), expected_repeats=2)
    assert audit["status"] == "pass"
    assert audit["models"] == ["m1", "m2"]
    assert audit["n_rows"] == 388
    assert audit["probability_audit"]["maximum_simplex_abs_error"] <= 1.0e-12

    duplicate = pd.concat([valid, valid.iloc[[0]]], ignore_index=True)
    with pytest.raises((AssertionError, ValueError)):
        stage.validate_oof(duplicate, ("m1", "m2"), expected_repeats=2)

    cross_fold_duplicate = valid.copy()
    source = cross_fold_duplicate.index[
        cross_fold_duplicate["evaluation_model"].eq("m1")
        & cross_fold_duplicate["repeat"].eq(0)
        & cross_fold_duplicate["record_id"].eq("r097")
    ][0]
    cross_fold_duplicate.loc[source, "record_id"] = "r001"
    cross_fold_duplicate.loc[source, "cv_group_id"] = "g1"
    with pytest.raises(ValueError, match="exactly one|97|cover"):
        stage.validate_oof(
            cross_fold_duplicate,
            ("m1", "m2"),
            expected_repeats=2,
        )

    invalid_probability = valid.copy()
    invalid_probability.loc[0, "p_high_off"] += 0.2
    with pytest.raises((AssertionError, ValueError)):
        stage.validate_oof(
            invalid_probability,
            ("m1", "m2"),
            expected_repeats=2,
        )

    missing = valid.drop(index=valid.index[-1]).reset_index(drop=True)
    with pytest.raises((AssertionError, ValueError)):
        stage.validate_oof(missing, ("m1", "m2"), expected_repeats=2)


def test_paired_connected_group_bootstrap_is_deterministic() -> None:
    deltas = pd.DataFrame(
        {
            "cv_group_id": ["g1", "g1", "g2", "g3", "g4", "g4"],
            "delta_soft_log_loss": [0.1, -0.2, 0.3, -0.1, 0.2, 0.4],
            "delta_modal_accuracy": [1.0, 0.0, -1.0, 0.0, 1.0, 1.0],
        }
    )

    first_draws, first_summary = paired_connected_group_bootstrap(
        deltas,
        ["delta_soft_log_loss", "delta_modal_accuracy"],
        replicates=50,
        seed=20260821,
    )
    second_draws, second_summary = paired_connected_group_bootstrap(
        deltas,
        ["delta_soft_log_loss", "delta_modal_accuracy"],
        replicates=50,
        seed=20260821,
    )

    pd.testing.assert_frame_equal(first_draws, second_draws)
    pd.testing.assert_frame_equal(first_summary, second_summary)
    assert first_summary["n_connected_groups"].eq(4).all()


def _read_identity_columns(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["record_id"] = result["record_id"].astype(str)
    result["cv_group_id"] = result["cv_group_id"].astype(str)
    return result


def _assert_h0c0_parent_parity(destination: Path) -> None:
    parent_probability = _read_identity_columns(
        pd.read_csv(PROBABILITY_PARENT / "analyses" / "oof_probabilities.csv")
    )
    parent_probability = parent_probability.loc[
        parent_probability["evaluation_model"].eq(stage.PRESTO_HYBRID_MODEL)
        & parent_probability["repeat"].eq(0)
    ].copy()
    developed_probability = _read_identity_columns(
        pd.read_csv(destination / "analyses" / "oof_probabilities.csv")
    )
    developed_probability = developed_probability.loc[
        developed_probability["evaluation_model"].eq("H0C0")
    ].copy()
    keys = ["repeat", "fold", "record_id", "cv_group_id"]
    parent_probability = parent_probability.sort_values(keys).reset_index(
        drop=True
    )
    developed_probability = developed_probability.sort_values(
        keys
    ).reset_index(drop=True)

    assert len(parent_probability) == len(developed_probability) == 97
    pd.testing.assert_frame_equal(
        parent_probability.loc[:, keys],
        developed_probability.loc[:, keys],
    )
    assert np.array_equal(
        parent_probability.loc[:, P_COLUMNS].to_numpy(float),
        developed_probability.loc[:, P_COLUMNS].to_numpy(float),
    )

    parent_policy = _read_identity_columns(
        pd.read_csv(POLICY_PARENT / "analyses" / "policy_oof_decisions.csv")
    )
    parent_policy = parent_policy.loc[
        parent_policy["decision_policy"].eq(stage.ACTIVE_PRIMARY_POLICY)
        & parent_policy["repeat"].eq(0)
    ].copy()
    developed_policy = _read_identity_columns(
        pd.read_csv(destination / "analyses" / "policy_oof_decisions.csv")
    )
    developed_policy = developed_policy.loc[
        developed_policy["candidate_id"].eq("H0C0")
        & developed_policy["decision_policy"].eq(
            stage.PRIMARY_DECISION_POLICY
        )
    ].copy()
    parent_policy = parent_policy.sort_values(keys).reset_index(drop=True)
    developed_policy = developed_policy.sort_values(keys).reset_index(
        drop=True
    )

    assert len(parent_policy) == len(developed_policy) == 97
    assert np.array_equal(
        parent_policy["raw_threshold_margin"].to_numpy(float),
        developed_policy["high_margin"].to_numpy(float),
    )
    assert np.array_equal(
        parent_policy["selected_high_threshold"].to_numpy(float),
        developed_policy["selected_high_threshold"].to_numpy(float),
    )
    assert np.array_equal(
        parent_policy["high_score"].to_numpy(float),
        developed_policy["high_score"].to_numpy(float),
    )
    assert np.array_equal(
        parent_policy["predicted_high"].astype(bool).to_numpy(),
        developed_policy["predicted_high"].astype(bool).to_numpy(),
    )
    assert np.array_equal(
        parent_policy["predicted_class_index"].to_numpy(int),
        developed_policy["predicted_class_index"].to_numpy(int),
    )


def test_smoke_is_manifested_parent_immutable_and_n_jobs_deterministic(
    tmp_path: Path,
) -> None:
    probability_before = verify_artifact_manifest(PROBABILITY_PARENT)
    policy_before = verify_artifact_manifest(POLICY_PARENT)
    assert probability_before["status"] == "pass"
    assert policy_before["status"] == "pass"

    serial = tmp_path / "accuracy_development_smoke_nj1"
    parallel = tmp_path / "accuracy_development_smoke_nj2"
    serial_result = stage.run_accuracy_development(
        probability_parent=PROBABILITY_PARENT,
        policy_parent=POLICY_PARENT,
        destination=serial,
        n_jobs=1,
        smoke=True,
    )
    parallel_result = stage.run_accuracy_development(
        probability_parent=PROBABILITY_PARENT,
        policy_parent=POLICY_PARENT,
        destination=parallel,
        n_jobs=2,
        smoke=True,
    )

    assert serial_result["status"] == "complete_smoke"
    assert parallel_result["status"] == "complete_smoke"
    assert verify_artifact_manifest(serial)["status"] == "pass"
    assert verify_artifact_manifest(parallel)["status"] == "pass"

    for destination in (serial, parallel):
        assert (destination / "artifact.json").is_file()
        assert (destination / "report" / "technical_report.html").stat().st_size > 0
        assert (
            destination
            / "notebooks"
            / "presto_accuracy_development_v1_companion.ipynb"
        ).is_file()
        for stem in (
            "candidate_metric_deltas",
            "three_class_target_vs_oof_probability",
            "active_vs_nested_confusion",
            "class_recall_comparison",
            "outer_selection_stability",
        ):
            assert (destination / "figures" / f"{stem}.png").is_file()
            assert (destination / "figures" / f"{stem}.pdf").is_file()
        receipt = json.loads(
            (
                destination / "report" / "portable_report_receipt.json"
            ).read_text(encoding="utf-8")
        )
        assert receipt["stages"]["validation"] == "passed"
        assert receipt["stages"]["package"] == "passed"
        assert len(receipt["portable_builder"]["sha256"]) == 64
        notebook = json.loads(
            (
                destination
                / "notebooks"
                / "presto_accuracy_development_v1_companion.ipynb"
            ).read_text(encoding="utf-8")
        )
        code_cells = [
            cell for cell in notebook["cells"] if cell["cell_type"] == "code"
        ]
        assert code_cells
        assert all(cell.get("execution_count") is not None for cell in code_cells)
        assert notebook["metadata"]["execution_status"]["status"] == "passed"

    serial_csv = {
        path.name: sha256_file(path)
        for path in sorted((serial / "analyses").glob("*.csv"))
    }
    parallel_csv = {
        path.name: sha256_file(path)
        for path in sorted((parallel / "analyses").glob("*.csv"))
    }
    assert len(serial_csv) >= 30
    assert serial_csv == parallel_csv

    qa = json.loads(
        (parallel / "analyses" / "analysis_qa.json").read_text(
            encoding="utf-8"
        )
    )
    assert qa["status"] == "complete_smoke"
    assert qa["scientifically_releasable"] is False
    assert qa["independent_confirmation"] is False
    assert qa["may_replace_active_model"] is False
    assert qa[
        "global_method_family_proposed_after_closed_outer_results_seen"
    ] is True
    assert qa["nested_cv_does_not_remove_global_postselection"] is True
    assert qa["n_records"] == 97
    assert qa["n_connected_groups"] == 80
    assert qa["n_outer_splits"] == 5
    assert qa["connected_group_containment"] is True
    assert qa["expected_models"] == list(stage.MAIN_MODELS)
    assert qa["nested_selected_unique_per_outer_split"] is True
    assert qa["hard_utility_reselected_architecture"] is False
    assert qa["dual_threshold_architecture_source"] == stage.NESTED_MODEL
    assert qa["outer_test_used_for_any_selection"] is False
    assert qa["modal_or_hard_labels_used_for_any_selection"] is False
    assert qa["posterior_argmax_used_for_training_or_selection"] is False
    assert qa[
        "zero_conditional_mass_rows_excluded_before_conditional_feature_fit"
    ] is True
    assert qa["ionomer_only_control_eligible_for_selection"] is False
    assert qa["maximum_H0C0_probability_error"] == 0.0
    assert qa["maximum_inherited_high_margin_error"] == 0.0
    assert qa["maximum_inherited_high_score_error"] == 0.0
    assert qa["maximum_inherited_high_threshold_error"] == 0.0
    assert qa["inherited_high_flags_exact"] is True
    assert qa["H0C0_split_policy_decisions_exact_to_parent"] is True
    assert qa["acceptance"]["evaluated"] is False
    assert qa["acceptance"]["bootstrap_supported_development_gain"] is False
    assert qa["reporting"]["status"] == "pass"
    assert qa["reporting"]["n_publication_figures"] == 5
    assert qa["reporting"]["notebook_execution"] == "passed"
    assert qa["probability_oof_validation"]["outer_manifest_exact"] is True
    assert qa["probability_oof_validation"][
        "exactly_one_outer_test_prediction_per_model_record_repeat"
    ] is True
    for key in (
        "probability_parent_verified_before",
        "probability_parent_verified_after",
        "probability_parent_tree_unchanged",
        "policy_parent_verified_before",
        "policy_parent_verified_after",
        "policy_parent_tree_unchanged",
    ):
        assert qa[key] is True

    registry = pd.read_csv(parallel / "registry" / "candidate_registry.csv")
    assert set(registry["candidate_id"]) == {
        *FIXED_CANDIDATES,
        stage.NESTED_MODEL,
        NONELIGIBLE_CONTROL,
    }
    feature_registry = pd.read_csv(
        parallel / "registry" / "feature_construction_registry.csv"
    )
    assert feature_registry["feature_id"].is_unique
    property_row = feature_registry.loc[
        feature_registry["feature_id"].eq(stage.POLARITY_FEATURE)
    ].iloc[0]
    ionomer_row = feature_registry.loc[
        feature_registry["feature_id"].eq(stage.IONOMER_RATIO_FEATURE)
    ].iloc[0]
    assert "H1" in property_row["high_gate_use"]
    assert "C1; C2" in property_row["conditional_use"]
    assert ionomer_row["high_gate_use"] == "none"
    assert "C1; C2" in ionomer_row["conditional_use"]
    acceptance = pd.read_csv(parallel / "analyses" / "acceptance_criteria.csv")
    assert acceptance["evaluated"].astype(str).str.lower().eq("false").all()
    oof = pd.read_csv(parallel / "analyses" / "oof_probabilities.csv")
    assert set(oof["evaluation_model"]) == set(stage.MAIN_MODELS)
    assert NONELIGIBLE_CONTROL not in set(oof["evaluation_model"])
    assert oof.groupby("evaluation_model").size().eq(97).all()
    assert not oof["outer_test_used_for_selection"].astype(bool).any()
    policy = pd.read_csv(parallel / "analyses" / "policy_oof_decisions.csv")
    dual = policy.loc[
        policy["decision_policy"].eq(stage.DUAL_THRESHOLD_POLICY)
    ]
    assert set(dual["candidate_id"]) == {stage.NESTED_MODEL}
    assert len(dual) == 97
    assert not policy["outer_test_used_for_selection"].astype(bool).any()
    _assert_h0c0_parent_parity(parallel)

    probability_after = verify_artifact_manifest(PROBABILITY_PARENT)
    policy_after = verify_artifact_manifest(POLICY_PARENT)
    assert probability_after["status"] == "pass"
    assert policy_after["status"] == "pass"
    assert probability_before["actual_tree_sha256"] == (
        probability_after["actual_tree_sha256"]
    )
    assert policy_before["actual_tree_sha256"] == (
        policy_after["actual_tree_sha256"]
    )
