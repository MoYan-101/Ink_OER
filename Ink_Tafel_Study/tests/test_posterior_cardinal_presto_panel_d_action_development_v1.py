from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import ink_tafel_study.posterior_cardinal_presto_panel_d_action_development_v1 as stage
from ink_tafel_study.provenance import sha256_file, verify_artifact_manifest


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
ACTIVE_MODEL_ROOT = (
    REPOSITORY_ROOT / "RESULTS" / "04_MODEL" / "PRESTO_policy_v2_complete"
)
PROBABILITY_PARENT = ACTIVE_MODEL_ROOT / "probability_engine"
POLICY_PARENT = ACTIVE_MODEL_ROOT / "policy_v2"
ACCURACY_PARENT = (
    REPOSITORY_ROOT
    / "Ink_Tafel_Study"
    / "outputs"
    / "model_development"
    / "presto_accuracy_development_v1_20260821"
)

ALPHA_GRID = (0.0, 0.05, 0.10, 0.15)
Q_COLUMNS = ("q_low_60_side", "q_120_side", "q_high_off")
P_COLUMNS = ("p_low_60_side", "p_120_side", "p_high_off")
ACTIVE_POLICY = "presto_policy_only_soft_f05_mean_margin_v2"


def test_contract_is_hash_bound_final_and_action_only() -> None:
    contract, path, digest = stage.load_contract()

    assert digest == stage.CONTRACT_SHA256
    assert sha256_file(path) == stage.CONTRACT_SHA256
    assert contract["contract_id"] == stage.CONTRACT_ID
    assert contract["scientific_scope"]["expected_records"] == 97
    assert contract["scientific_scope"]["expected_connected_groups"] == 80
    assert contract["scientific_scope"]["may_replace_active_model"] is False
    assert contract["scientific_scope"][
        "may_modify_active_probability_engine"
    ] is False
    assert contract["scientific_scope"][
        "may_modify_active_high_policy"
    ] is False

    probability = contract["frozen_probability_layer"]
    assert probability["source_model"] == "H0C0"
    assert probability["probability_refit_or_recalibration"] == "forbidden"
    assert probability["probability_vectors_must_match_active_parent_exactly"]
    assert probability["blended_margin_is_not_a_probability_vector"]

    high = contract["frozen_high_action"]
    assert high["high_score_refit_or_reselection"] == "forbidden"
    assert high["high_threshold_refit_or_reselection"] == "forbidden"
    assert high["expected_record_high_alerts"] == 6
    assert high["record_high_rule"].endswith("at_or_above_zero")

    action = contract["conditional_action_development"]
    assert tuple(float(value) for value in action["alpha_grid"]) == ALPHA_GRID
    assert action["C2_role"] == "boundary_ranking_signal_only"
    assert action["C2_probability_model_promotion"] == "forbidden"
    assert action["alpha_zero_must_exactly_reproduce_active_policy"]
    assert action["fixed_nonzero_alpha_outer_oof_winner_selection"] == (
        "forbidden"
    )
    assert action["alpha_grid_expansion_after_outer_oof"] == "forbidden"
    assert action["intermediate_if_blended_margin_strictly_above_zero"]

    selector = contract["inner_alpha_selection"]
    assert selector["primary"] == (
        "fold_equal_posterior_expected_hard_accuracy"
    )
    assert selector["hard_or_modal_labels_used"] is False
    assert selector["outer_test_rows_or_metrics_used"] is False
    guards = selector["eligibility_guardrails_relative_to_alpha_zero"]
    assert guards[
        "fold_equal_soft_balanced_accuracy_at_or_above_alpha_zero"
    ]
    assert guards[
        "fold_equal_soft_intermediate_recall_at_or_above_alpha_zero"
    ]
    assert tuple(selector["tiebreaks"])[-1] == "smaller_alpha"

    stopping = contract["stopping_rules"]
    assert stopping["numerical_development_pass"][
        "posterior_modal_correct_count_at_or_above"
    ] == 73
    assert stopping["bootstrap_supported_development_gain"][
        "paired_connected_group_bootstrap_ci95_low_strictly_above"
    ] == 0.0
    assert stopping["disposition"][
        "further_threshold_feature_or_model_search_on_same_97_records"
    ] == "forbidden"
    assert contract["development_boundary"][
        "this_is_the_final_same_dataset_action_search"
    ]


def test_all_three_immutable_parent_manifests_and_required_sources_pass() -> None:
    assert verify_artifact_manifest(PROBABILITY_PARENT)["status"] == "pass"
    assert verify_artifact_manifest(POLICY_PARENT)["status"] == "pass"
    assert verify_artifact_manifest(ACCURACY_PARENT)["status"] == "pass"

    contract, _, _ = stage.load_contract()
    paths = {
        "active_probability": PROBABILITY_PARENT,
        "active_policy": POLICY_PARENT,
        "accuracy_development": ACCURACY_PARENT,
    }
    for parent_name, parent_path in paths.items():
        required = contract["immutable_parents"][parent_name]["required_files"]
        for relative, expected_digest in required.items():
            assert sha256_file(parent_path / relative) == expected_digest


def test_accuracy_parent_has_exact_h0c0_parity_and_shared_h0_high_gate() -> None:
    active = pd.read_csv(
        PROBABILITY_PARENT / "analyses" / "oof_probabilities.csv"
    )
    active = active.loc[
        active["evaluation_model"].eq(
            "presto_high_gate_direct_gower_conditional"
        )
    ].copy()
    developed = pd.read_csv(ACCURACY_PARENT / "analyses" / "oof_probabilities.csv")
    h0c0 = developed.loc[developed["evaluation_model"].eq("H0C0")].copy()
    h0c2 = developed.loc[developed["evaluation_model"].eq("H0C2")].copy()
    keys = ["repeat", "fold", "record_id", "cv_group_id"]
    active = active.sort_values(keys).reset_index(drop=True)
    h0c0 = h0c0.sort_values(keys).reset_index(drop=True)
    h0c2 = h0c2.sort_values(keys).reset_index(drop=True)

    assert len(active) == len(h0c0) == len(h0c2) == 970
    pd.testing.assert_frame_equal(active.loc[:, keys], h0c0.loc[:, keys])
    assert np.array_equal(
        active.loc[:, P_COLUMNS].to_numpy(float),
        h0c0.loc[:, P_COLUMNS].to_numpy(float),
    )
    pd.testing.assert_frame_equal(h0c0.loc[:, keys], h0c2.loc[:, keys])
    assert np.array_equal(
        h0c0["p_high_off"].to_numpy(float),
        h0c2["p_high_off"].to_numpy(float),
    )

    inner = pd.read_csv(ACCURACY_PARENT / "analyses" / "inner_candidate_oof.csv")
    inner0 = inner.loc[inner["candidate_id"].eq("H0C0")].sort_values(
        ["repeat", "fold", "inner_fold", "record_id"]
    )
    inner2 = inner.loc[inner["candidate_id"].eq("H0C2")].sort_values(
        ["repeat", "fold", "inner_fold", "record_id"]
    )
    assert len(inner0) == len(inner2) == 3880
    assert np.array_equal(
        inner0["p_high_off"].to_numpy(float),
        inner2["p_high_off"].to_numpy(float),
    )


def test_blend_is_baseline_anchored_finite_and_grid_limited() -> None:
    c0 = np.asarray([-0.30, 0.00, 0.20, 0.80], dtype=float)
    c2 = np.asarray([0.90, -0.40, 0.40, -0.20], dtype=float)

    baseline = stage.blend_conditional_margin(c0, c2, 0.0)
    blended = stage.blend_conditional_margin(c0, c2, 0.15)

    assert np.array_equal(baseline, c0)
    assert np.allclose(blended, 0.85 * c0 + 0.15 * c2)
    assert np.isfinite(blended).all()
    for invalid in (-0.05, 0.20, np.nan):
        with pytest.raises((AssertionError, ValueError)):
            stage.blend_conditional_margin(c0, c2, invalid)


def _selector_rows() -> pd.DataFrame:
    # Alpha 0 yields L, I, H, L.  Alpha .05 changes every non-High row to I,
    # lowering full soft balanced accuracy; alpha .10 changes the true-I row
    # to L, lowering soft Intermediate recall.  Alpha .15 ties alpha 0 and
    # must lose the conservative final tie-break.
    targets = np.asarray(
        [
            [0.90, 0.10, 0.00],
            [0.10, 0.90, 0.00],
            [0.10, 0.10, 0.80],
            [0.80, 0.20, 0.00],
        ],
        dtype=float,
    )
    high_margin = np.asarray([-0.2, -0.2, 0.1, -0.2], dtype=float)
    margins = {
        0.0: np.asarray([-0.3, 0.3, -0.2, -0.3]),
        0.05: np.asarray([0.3, 0.3, -0.2, 0.3]),
        0.10: np.asarray([-0.3, -0.3, -0.2, -0.3]),
        0.15: np.asarray([-0.3, 0.3, -0.2, -0.3]),
    }
    rows: list[dict[str, object]] = []
    for alpha in ALPHA_GRID:
        for index in range(4):
            rows.append(
                {
                    "repeat": 0,
                    "fold": 0,
                    "inner_fold": index,
                    "record_id": f"r{index + 1}",
                    "cv_group_id": f"g{index + 1}",
                    **dict(zip(Q_COLUMNS, targets[index], strict=True)),
                    "alpha": alpha,
                    "high_margin": high_margin[index],
                    "blended_margin": margins[alpha][index],
                    "outer_test_used_for_selection": False,
                }
            )
    return pd.DataFrame(rows)


def test_selector_uses_full_soft_objective_guardrails_and_smaller_alpha() -> None:
    selected, grid = stage.select_alpha(_selector_rows())

    assert float(selected["alpha"]) == 0.0
    assert grid["selected"].sum() == 1
    assert set(np.round(grid["alpha"].to_numpy(float), 12)) == set(ALPHA_GRID)
    assert {
        "posterior_expected_hard_accuracy",
        "soft_balanced_accuracy",
        "soft_intermediate_recall",
        "passes_soft_balanced_accuracy_guardrail",
        "passes_soft_intermediate_recall_guardrail",
        "eligible",
        "selected",
    }.issubset(grid.columns)

    by_alpha = grid.set_index("alpha")
    assert not bool(
        by_alpha.loc[0.05, "passes_soft_balanced_accuracy_guardrail"]
    )
    assert bool(
        by_alpha.loc[0.05, "passes_soft_intermediate_recall_guardrail"]
    )
    assert not bool(
        by_alpha.loc[0.10, "passes_soft_intermediate_recall_guardrail"]
    )
    assert bool(by_alpha.loc[0.15, "eligible"])
    assert np.isclose(
        by_alpha.loc[0.0, "posterior_expected_hard_accuracy"],
        by_alpha.loc[0.15, "posterior_expected_hard_accuracy"],
    )

    # The positive High margin contributes qHigh=0.8 to the complete
    # three-class expected-accuracy objective; it is not dropped as a
    # conditional-only constant.
    assert np.isclose(
        by_alpha.loc[0.0, "posterior_expected_hard_accuracy"],
        (0.90 + 0.90 + 0.80 + 0.80) / 4.0,
    )


def test_selector_weights_inner_folds_equally_when_fold_sizes_differ() -> None:
    rows: list[dict[str, object]] = []
    # Fold 0 has one perfectly classified Low row. Fold 1 has three
    # misclassified Intermediate rows. Fold-equal accuracy is therefore 0.5;
    # record-equal accuracy would be 0.25.
    targets = [(0, (1.0, 0.0, 0.0))] + [
        (1, (0.0, 1.0, 0.0)) for _ in range(3)
    ]
    for alpha in ALPHA_GRID:
        for index, (inner_fold, target) in enumerate(targets):
            rows.append(
                {
                    "inner_fold": inner_fold,
                    "record_id": f"r{index}",
                    "cv_group_id": f"g{index}",
                    **dict(zip(Q_COLUMNS, target, strict=True)),
                    "alpha": alpha,
                    "high_margin": -1.0,
                    "blended_margin": -1.0,
                    "outer_test_used_for_selection": False,
                }
            )
    _, grid = stage.select_alpha(pd.DataFrame(rows))
    assert np.allclose(grid["posterior_expected_hard_accuracy"], 0.5)


def test_selector_fails_closed_on_modal_or_outer_test_information() -> None:
    valid = _selector_rows()
    for forbidden in (
        "posterior_modal_label",
        "modal_accuracy",
        "outer_modal_correct",
    ):
        with pytest.raises((KeyError, ValueError), match="modal|outer|hard"):
            stage.select_alpha(valid.assign(**{forbidden: "forbidden"}))

    contaminated = valid.copy()
    contaminated.loc[0, "outer_test_used_for_selection"] = True
    with pytest.raises((AssertionError, ValueError), match="outer"):
        stage.select_alpha(contaminated)

    missing_alpha = valid.loc[~np.isclose(valid["alpha"], 0.15)].copy()
    with pytest.raises((AssertionError, ValueError), match="alpha|grid"):
        stage.select_alpha(missing_alpha)


def _aggregation_rows() -> pd.DataFrame:
    specifications = {
        "high": [(0.10, -0.50), (-0.05, 0.50)],
        "intermediate": [(-0.20, 0.10), (-0.10, 0.20)],
        # Mean Low/Intermediate margin is exactly zero.  Strict >0 is
        # required to match np.argmax's Low-first tie handling.
        "low_tie": [(-0.20, 0.10), (-0.10, -0.10)],
    }
    targets = {
        "high": (0.05, 0.05, 0.90),
        "intermediate": (0.10, 0.80, 0.10),
        "low_tie": (0.80, 0.10, 0.10),
    }
    rows: list[dict[str, object]] = []
    for record_id, values in specifications.items():
        for repeat, (high_margin, blended_margin) in enumerate(values):
            rows.append(
                {
                    "repeat": repeat,
                    "fold": repeat,
                    "record_id": record_id,
                    "cv_group_id": f"g_{record_id}",
                    **dict(zip(Q_COLUMNS, targets[record_id], strict=True)),
                    "selected_alpha": 0.05,
                    "high_margin": high_margin,
                    "blended_margin": blended_margin,
                    "outer_test_used_for_selection": False,
                }
            )
    return pd.DataFrame(rows)


def test_record_aggregation_is_target_blind_high_first_and_low_on_tie() -> None:
    rows = _aggregation_rows()
    aggregated = stage.aggregate_action_rows(rows)
    changed_targets = rows.copy()
    changed_targets.loc[:, Q_COLUMNS] = changed_targets.loc[
        :, Q_COLUMNS[::-1]
    ].to_numpy(float)
    changed = stage.aggregate_action_rows(changed_targets)

    actual = aggregated.set_index("record_id")[
        "predicted_class_index"
    ].to_dict()
    assert actual == {"high": 2, "intermediate": 1, "low_tie": 0}
    left = aggregated.sort_values("record_id")[
        ["record_id", "predicted_class_index", "predicted_high"]
    ].reset_index(drop=True)
    right = changed.sort_values("record_id")[
        ["record_id", "predicted_class_index", "predicted_high"]
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right)


def _passing_metrics() -> dict[str, object]:
    return {
        "n_records": 97,
        "posterior_modal_correct_count": 73,
        "posterior_modal_accuracy": 73.0 / 97.0,
        "posterior_modal_balanced_accuracy": 0.58,
        "posterior_modal_macro_f1": 0.61,
        "posterior_modal_intermediate_recall": 0.28,
        "posterior_expected_hard_accuracy": 0.71,
        "record_high_alert_count": 6,
        "active_high_decisions_exact_rowwise": True,
        "active_high_metrics_exact": True,
        "active_probability_vectors_exact": True,
        "active_probability_metrics_exact": True,
    }


def test_stop_rule_has_three_precommitted_dispositions() -> None:
    passing = _passing_metrics()
    supported = stage.evaluate_stop_rules(
        passing,
        {"delta_posterior_modal_accuracy_ci95_low": 0.001},
    )
    assert supported["numerical_pass"] is True
    assert supported["bootstrap_supported"] is True
    assert supported["disposition"] == (
        "development_candidate_requires_independent_validation"
    )

    unsupported = stage.evaluate_stop_rules(
        passing,
        {"delta_posterior_modal_accuracy_ci95_low": 0.0},
    )
    assert unsupported["numerical_pass"] is True
    assert unsupported["bootstrap_supported"] is False
    assert unsupported["disposition"] == (
        "weak_posthoc_signal_no_active_update"
    )

    failed = dict(passing)
    failed["posterior_modal_correct_count"] = 72
    failed["posterior_modal_accuracy"] = 72.0 / 97.0
    stopped = stage.evaluate_stop_rules(
        failed,
        {"delta_posterior_modal_accuracy_ci95_low": 0.01},
    )
    assert stopped["numerical_pass"] is False
    assert stopped["bootstrap_ci_pass"] is True
    assert stopped["bootstrap_supported"] is False
    assert stopped["bootstrap_supported_development_gain"] is False
    assert stopped["disposition"] == "stop_and_retain_active"


def test_baseline_expected_accuracy_tolerance_does_not_fail_exact_parity() -> None:
    metrics = _passing_metrics()
    metrics.update(
        {
            "posterior_modal_correct_count": 73,
            "posterior_modal_accuracy": 73.0 / 97.0,
            "posterior_modal_balanced_accuracy": 0.5777083333333334
            - 5.0e-13,
            "posterior_modal_macro_f1": 0.6025132275132276 - 5.0e-13,
            "posterior_expected_hard_accuracy": 0.7061288659793815
            - 5.0e-13,
        }
    )
    receipt = stage.evaluate_stop_rules(
        metrics,
        {"delta_posterior_modal_accuracy_ci95_low": 0.001},
    )
    assert receipt["numerical_pass"] is True
