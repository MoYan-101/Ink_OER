#!/usr/bin/env python3
"""Build a non-primary audit of hard labels and accuracy-inflation routes.

This script does not fit or select a new supervised model.  It reads the
completed all-97 posterior-aware classification package and produces:

* one auditable hard-label row for every record, with posterior uncertainty;
* label-stability summaries across the frozen +/-15/20/25% widths;
* soft-posterior-weighted descriptive feature profiles;
* explicit positive controls showing how task redefinition, target leakage,
  target-dependent filtering, and record-level random splitting can create
  apparently high hard accuracy.

The outputs are diagnostic only.  They do not replace the registered all-97,
connected-group, four-class soft-label endpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from ink_tafel_study.cardinal_labels import (
    HIERARCHICAL_CLASS_LABELS,
    HIERARCHICAL_SOFT_LABEL_COLUMNS,
    derive_hierarchical_soft_labels,
    derive_posterior_soft_labels,
)


CLASS_LABELS = list(HIERARCHICAL_CLASS_LABELS)
Q_COLUMNS = list(HIERARCHICAL_SOFT_LABEL_COLUMNS)
P_COLUMNS = [column.replace("q_", "p_", 1) for column in Q_COLUMNS]
CLASS_DISPLAY = {
    "low_30_40_like": "low 30/40-like",
    "60_like": "60-like",
    "120_like": "120-like",
    "off_cardinal": "off-cardinal",
}
WIDTHS = (15, 20, 25)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalized_entropy(probabilities: np.ndarray) -> np.ndarray:
    terms = np.zeros_like(probabilities, dtype=float)
    positive = probabilities > 0
    terms[positive] = (
        probabilities[positive] * np.log(probabilities[positive])
    )
    return -terms.sum(axis=1) / math.log(probabilities.shape[1])


def _weighted_quantile(
    values: np.ndarray, weights: np.ndarray, quantile: float
) -> float:
    mask = (
        np.isfinite(values)
        & np.isfinite(weights)
        & (weights >= 0)
    )
    values = values[mask]
    weights = weights[mask]
    if not len(values) or float(weights.sum()) <= 0:
        return float("nan")
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    sorted_weights = weights[order]
    cumulative = np.cumsum(sorted_weights)
    cutoff = float(quantile) * float(sorted_weights.sum())
    position = int(np.searchsorted(cumulative, cutoff, side="left"))
    return float(sorted_values[min(position, len(sorted_values) - 1)])


def _format_records(record_ids: Iterable[int]) -> str:
    return ",".join(str(int(value)) for value in record_ids)


def _classify_single_values(
    values: pd.Series, mapping: pd.DataFrame, width: float
) -> pd.DataFrame:
    one_draw = pd.DataFrame(
        {
            "sample_record": mapping["sample_record"].to_numpy(),
            "primary_slope_mV_dec": pd.to_numeric(
                values, errors="raise"
            ).to_numpy(float),
        }
    )
    raw = derive_posterior_soft_labels(
        one_draw,
        mapping,
        relative_half_width=width,
        expected_draws_per_record=1,
    )
    return derive_hierarchical_soft_labels(raw)


def _derive_labels_from_draws(
    draws: pd.DataFrame, mapping: pd.DataFrame, width: float
) -> pd.DataFrame:
    raw = derive_posterior_soft_labels(
        draws,
        mapping,
        relative_half_width=width,
        expected_draws_per_record=8000,
    )
    return derive_hierarchical_soft_labels(raw)


def _label_summary(
    labels_by_width: dict[int, pd.DataFrame]
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for width in WIDTHS:
        frame = labels_by_width[width]
        probabilities = frame[Q_COLUMNS].to_numpy(float)
        for class_name, q_column in zip(CLASS_LABELS, Q_COLUMNS):
            modal = (
                frame["hierarchical_modal_label"].astype(str) == class_name
            )
            rows.append(
                {
                    "width_percent": width,
                    "class_name": class_name,
                    "class_display": CLASS_DISPLAY[class_name],
                    "modal_record_count": int(modal.sum()),
                    "modal_group_count": int(
                        frame.loc[modal, "cv_group_id"].nunique()
                    ),
                    "effective_posterior_mass": float(frame[q_column].sum()),
                    "mean_modal_pmax": (
                        float(
                            frame.loc[
                                modal, "hierarchical_max_probability"
                            ].mean()
                        )
                        if modal.any()
                        else float("nan")
                    ),
                    "pmax_ge_0_8_count": int(
                        (
                            modal
                            & (
                                frame["hierarchical_max_probability"]
                                >= 0.8
                            )
                        ).sum()
                    ),
                    "all_record_oracle_expected_accuracy": float(
                        probabilities.max(axis=1).mean()
                    ),
                }
            )
    return pd.DataFrame(rows)


def _replicate_stability(
    draws: pd.DataFrame,
    mapping: pd.DataFrame,
    pooled_labels: pd.DataFrame,
) -> pd.DataFrame:
    pooled = pooled_labels.set_index("record_id")[
        "hierarchical_modal_label"
    ].astype(str)
    replicate_rows: list[pd.DataFrame] = []
    for replicate in sorted(
        pd.to_numeric(
            draws["selection_replicate"], errors="raise"
        ).unique()
    ):
        subset = draws.loc[
            pd.to_numeric(
                draws["selection_replicate"], errors="raise"
            )
            == replicate
        ]
        available_records = set(subset["sample_record"].tolist())
        replicate_mapping = mapping.loc[
            mapping["sample_record"].isin(available_records)
        ].copy()
        raw = derive_posterior_soft_labels(
            subset,
            replicate_mapping,
            relative_half_width=0.20,
        )
        hierarchical = derive_hierarchical_soft_labels(raw)
        replicate_rows.append(
            hierarchical.loc[
                :, ["record_id", "hierarchical_modal_label"]
            ].assign(selection_replicate=int(replicate))
        )
    stacked = pd.concat(replicate_rows, ignore_index=True)
    stacked["pooled_modal_label"] = stacked["record_id"].map(pooled)
    stacked["agrees_with_pooled"] = (
        stacked["hierarchical_modal_label"].astype(str)
        == stacked["pooled_modal_label"].astype(str)
    )
    return (
        stacked.groupby("record_id", as_index=False)
        .agg(
            available_selection_replicates=(
                "selection_replicate",
                "nunique",
            ),
            replicate_modal_agreement_fraction=(
                "agrees_with_pooled",
                "mean",
            ),
        )
        .sort_values("record_id", kind="stable")
        .reset_index(drop=True)
    )


def _numeric_feature_profiles(
    records: pd.DataFrame, labels: pd.DataFrame
) -> pd.DataFrame:
    numeric_features = (
        (
            "catalyst_loading_mg_cm2_selected",
            "Catalyst loading",
            "mg cm-2",
            "context",
        ),
        (
            "electrolyte_molarity_M",
            "Electrolyte molarity",
            "M",
            "context",
        ),
        ("rpm", "Rotation rate", "rpm", "context"),
        ("scan_rate_mV_s", "Scan rate", "mV s-1", "context"),
        (
            "catalyst_concentration_mg_mL",
            "Catalyst concentration",
            "mg mL-1",
            "formal_increment_source",
        ),
        (
            "ionomer_to_solvent_ratio",
            "Ionomer / solvent ratio",
            "ratio",
            "formal_increment_source",
        ),
        (
            "solvent_fraction_water",
            "Water fraction",
            "fraction",
            "formal_pooled_source",
        ),
        (
            "solvent_fraction_ethanol",
            "Ethanol fraction",
            "fraction",
            "formal_pooled_source",
        ),
        (
            "solvent_fraction_isopropanol",
            "Isopropanol fraction",
            "fraction",
            "formal_pooled_source",
        ),
        (
            "solvent_mixture_property_proxy_viscosity_mPa_s",
            "Viscosity proxy",
            "mPa s",
            "formal_increment_source",
        ),
        (
            "solvent_mixture_property_proxy_surface_tension_mN_m",
            "Surface tension proxy",
            "mN m-1",
            "formal_pooled_source",
        ),
        (
            "solvent_mixture_property_proxy_density_kg_m3",
            "Density proxy",
            "kg m-3",
            "formal_pooled_source",
        ),
        (
            (
                "solvent_mixture_property_proxy_"
                "dielectric_constant_best_available"
            ),
            "Best-available dielectric proxy",
            "relative permittivity",
            "formal_pooled_source",
        ),
    )
    joined = records.merge(
        labels.loc[:, ["record_id", *Q_COLUMNS]],
        on="record_id",
        how="inner",
        validate="one_to_one",
    )
    rows: list[dict[str, object]] = []
    for field, display, unit, role in numeric_features:
        values = pd.to_numeric(joined[field], errors="coerce").to_numpy(float)
        observed = np.isfinite(values)
        overall_median = (
            float(np.median(values[observed]))
            if observed.any()
            else float("nan")
        )
        for class_name, q_column in zip(CLASS_LABELS, Q_COLUMNS):
            weights = joined[q_column].to_numpy(float)
            observed_weight = float(weights[observed].sum())
            total_weight = float(weights.sum())
            rows.append(
                {
                    "feature_name": field,
                    "feature_display": display,
                    "unit": unit,
                    "feature_role": role,
                    "class_name": class_name,
                    "class_display": CLASS_DISPLAY[class_name],
                    "class_effective_mass": total_weight,
                    "observed_record_count": int(observed.sum()),
                    "weighted_observed_coverage": (
                        observed_weight / total_weight
                        if total_weight > 0
                        else float("nan")
                    ),
                    "weighted_q25": _weighted_quantile(
                        values, weights, 0.25
                    ),
                    "weighted_median": _weighted_quantile(
                        values, weights, 0.50
                    ),
                    "weighted_q75": _weighted_quantile(
                        values, weights, 0.75
                    ),
                    "overall_observed_median": overall_median,
                }
            )
    return pd.DataFrame(rows)


def _categorical_feature_profiles(
    records: pd.DataFrame, labels: pd.DataFrame
) -> pd.DataFrame:
    frame = records.copy()
    active = frame["catalyst_active_material_type"].astype(str)
    frame["catalyst_family_profile"] = np.where(
        active.eq("RuO2"), "RuO2", "IrO2_plus_Ir"
    )
    frame["conductive_agent_profile"] = np.where(
        pd.to_numeric(
            frame["conductive_agent_present"], errors="coerce"
        ).fillna(0)
        > 0,
        "present",
        "absent",
    )
    categorical_features = (
        (
            "catalyst_family_profile",
            "Catalyst family",
            "context",
        ),
        (
            "ir_correction_status",
            "Reviewed iR status",
            "context",
        ),
        ("electrolyte_scope", "Electrolyte scope", "context"),
        (
            "conductive_agent_profile",
            "Conductive agent",
            "sensitivity_only",
        ),
    )
    joined = frame.merge(
        labels.loc[:, ["record_id", *Q_COLUMNS]],
        on="record_id",
        how="inner",
        validate="one_to_one",
    )
    rows: list[dict[str, object]] = []
    for field, display, role in categorical_features:
        values = (
            joined[field]
            .where(joined[field].notna(), "__MISSING__")
            .astype(str)
        )
        for category in sorted(values.unique()):
            category_mask = values.eq(category).to_numpy()
            record_count = int(category_mask.sum())
            group_count = int(
                joined.loc[category_mask, "cv_group_id"].nunique()
            )
            for class_name, q_column in zip(CLASS_LABELS, Q_COLUMNS):
                weights = joined[q_column].to_numpy(float)
                total_weight = float(weights.sum())
                expected_mass = float(weights[category_mask].sum())
                rows.append(
                    {
                        "feature_name": field,
                        "feature_display": display,
                        "feature_role": role,
                        "category": category,
                        "record_count": record_count,
                        "connected_group_count": group_count,
                        "class_name": class_name,
                        "class_display": CLASS_DISPLAY[class_name],
                        "class_effective_mass": total_weight,
                        "category_expected_mass": expected_mass,
                        "within_class_share": (
                            expected_mass / total_weight
                            if total_weight > 0
                            else float("nan")
                        ),
                    }
                )
    return pd.DataFrame(rows)


def _profile_chart_data(
    categorical_profiles: pd.DataFrame,
) -> pd.DataFrame:
    ir_categories = set(
        categorical_profiles.loc[
            categorical_profiles["feature_name"].eq(
                "ir_correction_status"
            ),
            "category",
        ].astype(str)
    )
    ir_category = (
        "not_corrected"
        if "not_corrected" in ir_categories
        else "not_reported_or_unverifiable"
    )
    ir_label = (
        "iR not compensated"
        if ir_category == "not_corrected"
        else "iR not reported / unverifiable"
    )
    selected = {
        ("catalyst_family_profile", "IrO2_plus_Ir"): (
            "IrO2+Ir share"
        ),
        ("ir_correction_status", ir_category): ir_label,
        ("conductive_agent_profile", "present"): (
            "Conductive agent present"
        ),
        ("electrolyte_scope", "alkaline"): "Alkaline scope",
    }
    rows: list[pd.DataFrame] = []
    for (feature, category), indicator in selected.items():
        subset = categorical_profiles.loc[
            (categorical_profiles["feature_name"] == feature)
            & (categorical_profiles["category"] == category)
        ].copy()
        subset["profile_indicator"] = indicator
        rows.append(subset)
    return pd.concat(rows, ignore_index=True).loc[
        :,
        [
            "profile_indicator",
            "class_name",
            "class_display",
            "within_class_share",
            "category_expected_mass",
            "class_effective_mass",
            "record_count",
            "connected_group_count",
        ],
    ]


def _random_split_audit(
    labels: pd.DataFrame, n_splits: int = 2000
) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = labels["hierarchical_modal_label"].astype(str).to_numpy()
    groups = labels["cv_group_id"].astype(str).to_numpy()
    splitter = StratifiedShuffleSplit(
        n_splits=n_splits,
        test_size=0.20,
        random_state=20260724,
    )
    rows: list[dict[str, object]] = []
    for split_index, (train, test) in enumerate(
        splitter.split(np.zeros(len(y)), y)
    ):
        train_groups = set(groups[train])
        test_group_set = set(groups[test])
        overlap_groups = train_groups & test_group_set
        leaked = np.asarray(
            [group in train_groups for group in groups[test]], dtype=bool
        )
        train_majority = Counter(y[train]).most_common(1)[0][0]
        predictions: list[str] = []
        for record_position in test:
            same_group_train = train[groups[train] == groups[record_position]]
            if len(same_group_train):
                predictions.append(
                    Counter(y[same_group_train]).most_common(1)[0][0]
                )
            else:
                predictions.append(train_majority)
        accuracy = float(
            np.mean(np.asarray(predictions, dtype=object) == y[test])
        )
        rows.append(
            {
                "split_index": split_index,
                "train_records": int(len(train)),
                "test_records": int(len(test)),
                "overlapping_connected_groups": int(len(overlap_groups)),
                "test_records_from_seen_groups": int(leaked.sum()),
                "test_seen_group_fraction": float(leaked.mean()),
                "invalid_group_memorizer_accuracy": accuracy,
            }
        )
    details = pd.DataFrame(rows)
    summary = pd.DataFrame(
        [
            {
                "splits": int(len(details)),
                "test_fraction": 0.20,
                "probability_any_connected_group_overlap": float(
                    (details["overlapping_connected_groups"] > 0).mean()
                ),
                "mean_test_seen_group_fraction": float(
                    details["test_seen_group_fraction"].mean()
                ),
                "test_seen_group_fraction_q025": float(
                    details["test_seen_group_fraction"].quantile(0.025)
                ),
                "test_seen_group_fraction_q975": float(
                    details["test_seen_group_fraction"].quantile(0.975)
                ),
                "median_invalid_group_memorizer_accuracy": float(
                    details["invalid_group_memorizer_accuracy"].median()
                ),
                "maximum_invalid_group_memorizer_accuracy": float(
                    details["invalid_group_memorizer_accuracy"].max()
                ),
                "splits_at_or_above_0_70": int(
                    (
                        details["invalid_group_memorizer_accuracy"] >= 0.70
                    ).sum()
                ),
            }
        ]
    )
    return details, summary


def _task_redefinition_audit(
    labels: pd.DataFrame,
    context_oof: pd.DataFrame,
    random_summary: pd.DataFrame,
    median_mapping: pd.DataFrame,
) -> pd.DataFrame:
    q = labels[Q_COLUMNS].to_numpy(float)
    y_modal = np.argmax(q, axis=1)
    p = context_oof[P_COLUMNS].to_numpy(float)
    p_modal = np.argmax(p, axis=1)
    pmax = q.max(axis=1)

    q_cardinal = 1.0 - labels["q_off_cardinal"].to_numpy(float)
    binary_hard = q_cardinal >= 0.5
    binary_majority_hard = float(
        max(binary_hard.mean(), 1.0 - binary_hard.mean())
    )
    binary_constant_expected = float(
        max(q_cardinal.mean(), 1.0 - q_cardinal.mean())
    )

    q_incoherent = (
        labels["q_60_like"].to_numpy(float)
        + labels["q_off_cardinal"].to_numpy(float)
    )
    merged_probabilities = np.column_stack(
        [
            labels["q_low_30_40_like"].to_numpy(float),
            q_incoherent,
            labels["q_120_like"].to_numpy(float),
        ]
    )
    merged_modal = np.argmax(merged_probabilities, axis=1)
    merged_majority = int(
        pd.Series(merged_modal).value_counts().max()
    ) / len(merged_modal)
    merged_constant_expected = float(q_incoherent.mean())

    target_easy_08 = pmax >= 0.8
    target_easy_09 = pmax >= 0.9
    always_off_code = CLASS_LABELS.index("off_cardinal")

    predicted_entropy = _normalized_entropy(p)
    model_accepted = predicted_entropy <= 0.90
    target_easy_08_count = int(target_easy_08.sum())
    target_easy_09_count = int(target_easy_09.sum())
    target_easy_08_off_count = int(
        (y_modal[target_easy_08] == always_off_code).sum()
    )
    target_easy_09_off_count = int(
        (y_modal[target_easy_09] == always_off_code).sum()
    )
    model_accepted_count = int(model_accepted.sum())
    model_accepted_correct = int(
        (y_modal[model_accepted] == p_modal[model_accepted]).sum()
    )

    median_agreement = float(
        (
            median_mapping["hierarchical_modal_label"].astype(str).to_numpy()
            == labels["hierarchical_modal_label"].astype(str).to_numpy()
        ).mean()
    )

    rows = [
        {
            "scenario": "Registered four-class context model",
            "route_type": "valid_primary",
            "task_definition": "all 97; four soft classes; connected-group OOF",
            "hard_accuracy": float(np.mean(y_modal == p_modal)),
            "posterior_expected_accuracy": float(
                np.take_along_axis(q, p_modal[:, None], axis=1).mean()
            ),
            "coverage_fraction": 1.0,
            "reaches_0_70": False,
            "interpretation": (
                "Valid primary comparison; does not approach 0.70."
            ),
        },
        {
            "scenario": "Four-class posterior oracle ceiling",
            "route_type": "uncertainty_ceiling",
            "task_definition": (
                "all 97; best possible class choice if each posterior vector "
                "were known"
            ),
            "hard_accuracy": float("nan"),
            "posterior_expected_accuracy": float(q.max(axis=1).mean()),
            "coverage_fraction": 1.0,
            "reaches_0_70": False,
            "interpretation": (
                "Target uncertainty alone keeps the expected ceiling below "
                "0.70."
            ),
        },
        {
            "scenario": "Binary always-cardinal baseline",
            "route_type": "changed_endpoint",
            "task_definition": "cardinal versus off-cardinal",
            "hard_accuracy": binary_majority_hard,
            "posterior_expected_accuracy": binary_constant_expected,
            "coverage_fraction": 1.0,
            "reaches_0_70": binary_majority_hard >= 0.70,
            "interpretation": (
                "Exceeds 0.70 without features because the hard classes are "
                "79:18; it is a majority baseline, not learned skill."
            ),
        },
        {
            "scenario": "Incoherent three-class majority baseline",
            "route_type": "post_hoc_label_merge",
            "task_definition": "low | (60 + off) | 120",
            "hard_accuracy": merged_majority,
            "posterior_expected_accuracy": merged_constant_expected,
            "coverage_fraction": 1.0,
            "reaches_0_70": merged_majority >= 0.70,
            "interpretation": (
                "Combines a classic 60-like region with off-cardinal; reaches "
                "0.70 only by destroying the intended scientific contrast."
            ),
        },
        {
            "scenario": "Target-posterior argmax as a predictor",
            "route_type": "direct_target_leakage",
            "task_definition": "original hard labels reconstructed from q",
            "hard_accuracy": 1.0,
            "posterior_expected_accuracy": float("nan"),
            "coverage_fraction": 1.0,
            "reaches_0_70": True,
            "interpretation": (
                "Exact identity: the hard label is defined as argmax(q)."
            ),
        },
        {
            "scenario": "Target median threshold rule",
            "route_type": "target_leakage",
            "task_definition": (
                "posterior target median mapped through the class bands"
            ),
            "hard_accuracy": median_agreement,
            "posterior_expected_accuracy": float("nan"),
            "coverage_fraction": 1.0,
            "reaches_0_70": median_agreement >= 0.70,
            "interpretation": (
                "Uses a target-derived field; high agreement is label "
                "reconstruction, not prediction from formulation."
            ),
        },
        {
            "scenario": "Target-confidence subset, always off",
            "route_type": "target_dependent_filter",
            "task_definition": "only records with posterior pmax >= 0.80",
            "hard_accuracy": float(
                np.mean(y_modal[target_easy_08] == always_off_code)
            ),
            "posterior_expected_accuracy": float(
                labels.loc[
                    target_easy_08, "q_off_cardinal"
                ].mean()
            ),
            "coverage_fraction": float(target_easy_08.mean()),
            "reaches_0_70": True,
            "interpretation": (
                f"Keeps {target_easy_08_count} records, "
                f"{target_easy_08_off_count} of them off-cardinal; the "
                "subset is selected using the response."
            ),
        },
        {
            "scenario": "Target-confidence subset, always off (pmax >= 0.90)",
            "route_type": "target_dependent_filter",
            "task_definition": "only records with posterior pmax >= 0.90",
            "hard_accuracy": float(
                np.mean(y_modal[target_easy_09] == always_off_code)
            ),
            "posterior_expected_accuracy": float(
                labels.loc[
                    target_easy_09, "q_off_cardinal"
                ].mean()
            ),
            "coverage_fraction": float(target_easy_09.mean()),
            "reaches_0_70": True,
            "interpretation": (
                f"Keeps {target_easy_09_count}/97 records, "
                f"{target_easy_09_off_count} of them off-cardinal."
            ),
        },
        {
            "scenario": "Registered context model on target pmax >= 0.80",
            "route_type": "target_dependent_filter",
            "task_definition": (
                "existing OOF predictions restricted by target confidence"
            ),
            "hard_accuracy": float(
                np.mean(
                    y_modal[target_easy_08]
                    == p_modal[target_easy_08]
                )
            ),
            "posterior_expected_accuracy": float(
                np.take_along_axis(
                    q[target_easy_08],
                    p_modal[target_easy_08, None],
                    axis=1,
                ).mean()
            ),
            "coverage_fraction": float(target_easy_08.mean()),
            "reaches_0_70": False,
            "interpretation": (
                "Even target-confident records do not make the fixed context "
                "model accurate; filtering alone is not a predictive fix."
            ),
        },
        {
            "scenario": "Predictive-entropy acceptance at 0.90",
            "route_type": "selective_prediction",
            "task_definition": (
                "existing context predictions with normalized entropy <= 0.90"
            ),
            "hard_accuracy": (
                float(np.mean(y_modal[model_accepted] == p_modal[model_accepted]))
                if model_accepted.any()
                else float("nan")
            ),
            "posterior_expected_accuracy": (
                float(
                    np.take_along_axis(
                        q[model_accepted],
                        p_modal[model_accepted, None],
                        axis=1,
                    ).mean()
                )
                if model_accepted.any()
                else float("nan")
            ),
            "coverage_fraction": float(model_accepted.mean()),
            "reaches_0_70": False,
            "interpretation": (
                f"{model_accepted_count}/97 predictions are accepted and "
                f"{model_accepted_correct} are hard-label correct."
            ),
        },
        {
            "scenario": "Best of 2,000 random record splits",
            "route_type": "group_leakage_and_split_cherry_pick",
            "task_definition": (
                "20% random test; invalid connected-group memorizer"
            ),
            "hard_accuracy": float(
                random_summary[
                    "maximum_invalid_group_memorizer_accuracy"
                ].iloc[0]
            ),
            "posterior_expected_accuracy": float("nan"),
            "coverage_fraction": 20 / 97,
            "reaches_0_70": True,
            "interpretation": (
                "A cherry-picked small split reaches 0.75; the median is 0.50 "
                "and connected groups leak across train/test."
            ),
        },
    ]
    return pd.DataFrame(rows)


def _historical_accuracy_summary(
    repo_root: Path,
    formal_root: Path,
) -> pd.DataFrame:
    formal_metrics = pd.read_csv(formal_root / "analyses/aggregate_metrics.csv")
    formal_15 = formal_metrics.loc[
        formal_metrics["width_id"].eq("width_15")
    ]
    historical_width = pd.read_csv(
        repo_root
        / (
            "RESULTS/04_WORKBOOKS/"
            "cardinal_hierarchical_width_sensitivity_20260723/"
            "all_analysis_metrics.csv"
        )
    )
    all97_width25 = historical_width.loc[
        historical_width["relative_half_width"].eq(0.25)
        & historical_width["scope"].eq("all")
    ]
    alkaline_width25 = historical_width.loc[
        historical_width["relative_half_width"].eq(0.25)
        & historical_width["scope"].eq("alkaline")
    ]
    ir_metrics = pd.read_csv(
        repo_root
        / (
            "RESULTS/04_WORKBOOKS/"
            "cardinal_fixed_stack_hierarchical_20260724/"
            "analyses/catalyst_type_strata/IrO2_plus_Ir/"
            "aggregate_metrics.csv"
        )
    )
    broad_search = pd.read_csv(
        repo_root
        / (
            "RESULTS/04_WORKBOOKS/"
            "cardinal_feature_catalyst_development_20260724/"
            "analyses/primary_feature_search_alkaline/"
            "aggregate_metrics.csv"
        )
    )
    early_broad = pd.read_csv(
        repo_root
        / (
            "RESULTS/04_WORKBOOKS/"
            "cardinal_soft_classification_20260723/"
            "all_analysis_metrics.csv"
        )
    )
    return pd.DataFrame(
        [
            {
                "analysis": f"{formal_root.name} width 15 all97",
                "population_records": 97,
                "metric": "modal_accuracy",
                "maximum_record_aggregated_value": float(
                    formal_15["modal_accuracy"].max()
                ),
                "comparable_to_primary": False,
                "reason": "label-width sensitivity, not width-20 primary",
            },
            {
                "analysis": "Historical width 25 all97",
                "population_records": 97,
                "metric": "hierarchical_balanced_accuracy",
                "maximum_record_aggregated_value": float(
                    all97_width25[
                        "hierarchical_balanced_accuracy"
                    ].max()
                ),
                "comparable_to_primary": False,
                "reason": "historical contract and different label width",
            },
            {
                "analysis": "Historical width 25 alkaline",
                "population_records": 90,
                "metric": "hierarchical_balanced_accuracy",
                "maximum_record_aggregated_value": float(
                    alkaline_width25[
                        "hierarchical_balanced_accuracy"
                    ].max()
                ),
                "comparable_to_primary": False,
                "reason": "subset and different label width",
            },
            {
                "analysis": "Historical IrO2+Ir fixed stack",
                "population_records": 43,
                "metric": "hierarchical_balanced_accuracy",
                "maximum_record_aggregated_value": float(
                    ir_metrics["hierarchical_balanced_accuracy"].max()
                ),
                "comparable_to_primary": False,
                "reason": "catalyst-family subset",
            },
            {
                "analysis": "Historical broad feature search alkaline",
                "population_records": 90,
                "metric": "hierarchical_balanced_accuracy",
                "maximum_record_aggregated_value": float(
                    broad_search["hierarchical_balanced_accuracy"].max()
                ),
                "comparable_to_primary": False,
                "reason": "historical subset and feature search",
            },
            {
                "analysis": "Early context-plus-ink alkaline",
                "population_records": 90,
                "metric": "collapsed_balanced_accuracy",
                "maximum_record_aggregated_value": float(
                    early_broad["collapsed_balanced_accuracy"].max()
                ),
                "comparable_to_primary": False,
                "reason": "superseded five-class development",
            },
        ]
    )


def build(
    repo_root: Path,
    output_dir: Path,
    *,
    formal_root: Path,
    reduction_root: Path,
) -> None:
    source_paths = {
        "records": formal_root / "inputs/records.csv",
        "targets": formal_root / "inputs/target_registry.csv",
        "draws": formal_root / "inputs/posterior_slope_draws.csv.gz",
        "oof_aggregated": formal_root / "analyses/oof_aggregated.csv",
        "aggregate_metrics": formal_root / "analyses/aggregate_metrics.csv",
        "feature_definitions": (
            formal_root
            / "inputs/reduced_feature_registry/engineered_feature_definitions.csv"
        ),
        "feature_support": (
            reduction_root / "audits/feature_support_audit.csv"
        ),
    }
    source_paths.update(
        {
            f"labels_width_{width}": (
                formal_root
                / (
                    f"registry/width_{width}/"
                    "hierarchical_soft_labels.csv"
                )
            )
            for width in WIDTHS
        }
    )
    for name, path in source_paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing source {name}: {path}")

    records = (
        pd.read_csv(source_paths["records"])
        .sort_values("record_id", kind="stable")
        .reset_index(drop=True)
    )
    targets = (
        pd.read_csv(source_paths["targets"])
        .sort_values("record_id", kind="stable")
        .reset_index(drop=True)
    )
    draws = pd.read_csv(source_paths["draws"])
    labels_by_width = {
        width: (
            pd.read_csv(source_paths[f"labels_width_{width}"])
            .sort_values("record_id", kind="stable")
            .reset_index(drop=True)
        )
        for width in WIDTHS
    }
    labels20 = labels_by_width[20]

    if (
        len(records) != 97
        or records["record_id"].nunique() != 97
        or records["cv_group_id"].nunique() != 80
    ):
        raise AssertionError("Expected 97 records and 80 connected groups")
    if len(draws) != 776000:
        raise AssertionError("Expected exactly 776,000 posterior draws")

    mapping_columns = [
        "record_id",
        "sample_record",
        "curve_id",
        "cv_group_id",
        "electrolyte_scope",
    ]
    mapping = labels20.loc[:, mapping_columns].copy()

    recomputed_by_width: dict[int, pd.DataFrame] = {}
    maximum_label_probability_difference = 0.0
    for width in WIDTHS:
        recomputed = _derive_labels_from_draws(
            draws, mapping, width / 100.0
        )
        recomputed_by_width[width] = recomputed
        formal = labels_by_width[width]
        maximum_label_probability_difference = max(
            maximum_label_probability_difference,
            float(
                np.max(
                    np.abs(
                        recomputed[Q_COLUMNS].to_numpy(float)
                        - formal[Q_COLUMNS].to_numpy(float)
                    )
                )
            ),
        )
        if not np.array_equal(
            recomputed["hierarchical_modal_label"].astype(str).to_numpy(),
            formal["hierarchical_modal_label"].astype(str).to_numpy(),
        ):
            raise AssertionError(
                f"Recomputed width-{width} modal labels differ"
            )

    draw_medians = (
        draws.groupby("sample_record", as_index=False)[
            "primary_slope_mV_dec"
        ]
        .median()
        .sort_values("sample_record", kind="stable")
    )
    median_check = targets.loc[
        :, ["sample_record", "target_value_mV_dec"]
    ].merge(
        draw_medians,
        on="sample_record",
        how="inner",
        validate="one_to_one",
    )
    maximum_target_median_difference = float(
        np.max(
            np.abs(
                median_check["target_value_mV_dec"].to_numpy(float)
                - median_check["primary_slope_mV_dec"].to_numpy(float)
            )
        )
    )

    median_mapping_by_width = {
        width: _classify_single_values(
            targets["target_value_mV_dec"],
            mapping,
            width / 100.0,
        )
        for width in WIDTHS
    }
    replicate_stability = _replicate_stability(
        draws, mapping, labels20
    )

    context_oof_all = pd.read_csv(source_paths["oof_aggregated"])
    context_oof = (
        context_oof_all.loc[
            context_oof_all["width_id"].eq("width_20")
            & context_oof_all["panel"].eq("context_core")
            & context_oof_all["model_family"].eq(
                "two_stage_gaussian_prior_MAP"
            )
        ]
        .sort_values("record_id", kind="stable")
        .reset_index(drop=True)
    )
    if len(context_oof) != 97:
        raise AssertionError("Expected 97 aggregated context OOF rows")

    record_audit = labels20.loc[
        :,
        [
            "record_id",
            "sample_record",
            "curve_id",
            "cv_group_id",
            "electrolyte_scope",
            "q_30_like",
            "q_40_like",
            *Q_COLUMNS,
            "hierarchical_modal_label",
            "hierarchical_max_probability",
            "hierarchical_entropy",
        ],
    ].copy()
    record_audit = record_audit.merge(
        targets.loc[
            :,
            [
                "record_id",
                "target_value_mV_dec",
                "target_interval_low_mV_dec",
                "target_interval_high_mV_dec",
                "quantization_aware_fallback_used",
            ],
        ],
        on="record_id",
        how="left",
        validate="one_to_one",
    )
    for width in WIDTHS:
        record_audit[f"modal_label_width_{width}"] = labels_by_width[
            width
        ]["hierarchical_modal_label"].astype(str).to_numpy()
        record_audit[f"median_rule_label_width_{width}"] = (
            median_mapping_by_width[width][
                "hierarchical_modal_label"
            ]
            .astype(str)
            .to_numpy()
        )
    record_audit["modal_label_stable_all_widths"] = (
        record_audit["modal_label_width_15"]
        == record_audit["modal_label_width_20"]
    ) & (
        record_audit["modal_label_width_20"]
        == record_audit["modal_label_width_25"]
    )
    record_audit["median_rule_stable_all_widths"] = (
        record_audit["median_rule_label_width_15"]
        == record_audit["median_rule_label_width_20"]
    ) & (
        record_audit["median_rule_label_width_20"]
        == record_audit["median_rule_label_width_25"]
    )
    record_audit["median_rule_agrees_with_posterior_modal_width_20"] = (
        record_audit["median_rule_label_width_20"]
        == record_audit["hierarchical_modal_label"]
    )
    record_audit["target_normalized_entropy"] = (
        record_audit["hierarchical_entropy"].to_numpy(float)
        / math.log(4)
    )
    record_audit["confidence_bin"] = pd.cut(
        record_audit["hierarchical_max_probability"],
        bins=[-np.inf, 0.5, 0.8, np.inf],
        right=False,
        labels=["<0.5", "0.5-<0.8", ">=0.8"],
    ).astype(str)
    record_audit = record_audit.merge(
        replicate_stability,
        on="record_id",
        how="left",
        validate="one_to_one",
    )
    context_probabilities = context_oof[P_COLUMNS].to_numpy(float)
    context_q = context_oof[Q_COLUMNS].to_numpy(float)
    context_predicted_codes = np.argmax(context_probabilities, axis=1)
    context_target_codes = np.argmax(context_q, axis=1)
    record_audit["context_oof_predicted_label"] = [
        CLASS_LABELS[index] for index in context_predicted_codes
    ]
    record_audit["context_oof_max_probability"] = (
        context_probabilities.max(axis=1)
    )
    record_audit["context_oof_normalized_entropy"] = _normalized_entropy(
        context_probabilities
    )
    record_audit["context_oof_hard_correct"] = (
        context_predicted_codes == context_target_codes
    )
    record_audit["context_oof_expected_accuracy_contribution"] = (
        np.take_along_axis(
            context_q, context_predicted_codes[:, None], axis=1
        )[:, 0]
    )

    profile_fields = [
        "record_id",
        "catalyst_active_material_type",
        "catalyst_loading_mg_cm2_selected",
        "electrolyte_molarity_M",
        "rpm",
        "scan_rate_mV_s",
        "ir_correction_status",
        "catalyst_concentration_mg_mL",
        "ionomer_to_solvent_ratio",
        "solvent_fraction_water",
        "solvent_fraction_ethanol",
        "solvent_fraction_isopropanol",
        "solvent_mixture_property_proxy_viscosity_mPa_s",
        "solvent_mixture_property_proxy_surface_tension_mN_m",
        "solvent_mixture_property_proxy_density_kg_m3",
        (
            "solvent_mixture_property_proxy_"
            "dielectric_constant_best_available"
        ),
        "conductive_agent_present",
    ]
    record_audit = record_audit.merge(
        records.loc[:, profile_fields],
        on="record_id",
        how="left",
        validate="one_to_one",
    )

    label_summary = _label_summary(labels_by_width)
    label_width_records = record_audit.loc[
        :,
        [
            "record_id",
            "curve_id",
            "modal_label_width_15",
            "modal_label_width_20",
            "modal_label_width_25",
            "modal_label_stable_all_widths",
            "median_rule_label_width_15",
            "median_rule_label_width_20",
            "median_rule_label_width_25",
            "median_rule_stable_all_widths",
        ],
    ].copy()

    confidence_counts = (
        record_audit.groupby(
            ["hierarchical_modal_label", "confidence_bin"],
            observed=False,
        )
        .size()
        .rename("record_count")
        .reset_index()
    )
    confidence_counts["class_display"] = confidence_counts[
        "hierarchical_modal_label"
    ].map(CLASS_DISPLAY)

    numeric_profiles = _numeric_feature_profiles(records, labels20)
    categorical_profiles = _categorical_feature_profiles(records, labels20)
    profile_chart = _profile_chart_data(categorical_profiles)
    random_details, random_summary = _random_split_audit(labels20)
    task_audit = _task_redefinition_audit(
        labels20,
        context_oof,
        random_summary,
        median_mapping_by_width[20],
    )
    historical_summary = _historical_accuracy_summary(
        repo_root,
        formal_root,
    )

    feature_support = pd.read_csv(source_paths["feature_support"])
    registered_formulation = feature_support.loc[
        feature_support["logical_feature"].isin(
            [
                "catalyst_concentration",
                "ionomer_to_solvent_ratio",
                "solvent_composition",
                "solvent_viscosity",
                "solvent_polarity",
                "conductive_agent",
            ]
        )
    ]
    maximum_formulation_within_group_variable_groups = int(
        registered_formulation[
            "n_within_group_variable_groups"
        ].max()
    )

    output_dir.mkdir(parents=True, exist_ok=False)
    tables_dir = output_dir / "tables"
    tables_dir.mkdir()
    outputs = {
        "record_hard_label_audit.csv": record_audit,
        "label_summary.csv": label_summary,
        "label_width_record_audit.csv": label_width_records,
        "hard_label_confidence_counts.csv": confidence_counts,
        "numeric_soft_weighted_feature_profiles.csv": numeric_profiles,
        "categorical_soft_weighted_feature_profiles.csv": (
            categorical_profiles
        ),
        "feature_profile_chart_data.csv": profile_chart,
        "random_split_group_leakage_details.csv": random_details,
        "random_split_group_leakage_summary.csv": random_summary,
        "task_redefinition_accuracy_audit.csv": task_audit,
        "historical_accuracy_summary.csv": historical_summary,
    }
    for filename, frame in outputs.items():
        frame.to_csv(tables_dir / filename, index=False)

    probabilities = labels20[Q_COLUMNS].to_numpy(float)
    pairwise_width_agreement = {
        f"{left}_vs_{right}": int(
            (
                labels_by_width[left]["hierarchical_modal_label"].astype(str)
                == labels_by_width[right][
                    "hierarchical_modal_label"
                ].astype(str)
            ).sum()
        )
        for left, right in ((15, 20), (20, 25), (15, 25))
    }
    qa = {
        "artifact_role": (
            "diagnostic_only_not_a_new_supervised_model_or_primary_result"
        ),
        "records": 97,
        "connected_groups": 80,
        "posterior_draws": int(len(draws)),
        "draws_per_record": int(
            draws.groupby("sample_record").size().iloc[0]
        ),
        "maximum_recomputed_soft_probability_absolute_difference": (
            maximum_label_probability_difference
        ),
        "maximum_target_median_absolute_difference_mV_dec": (
            maximum_target_median_difference
        ),
        "width_20_modal_counts": (
            labels20["hierarchical_modal_label"]
            .value_counts()
            .reindex(CLASS_LABELS, fill_value=0)
            .astype(int)
            .to_dict()
        ),
        "width_20_effective_class_mass": {
            class_name: float(labels20[q_column].sum())
            for class_name, q_column in zip(CLASS_LABELS, Q_COLUMNS)
        },
        "width_20_oracle_posterior_expected_accuracy": float(
            probabilities.max(axis=1).mean()
        ),
        "width_20_median_pmax": float(
            labels20["hierarchical_max_probability"].median()
        ),
        "width_20_pmax_below_0_5_count": int(
            (labels20["hierarchical_max_probability"] < 0.5).sum()
        ),
        "width_20_pmax_at_least_0_8_count": int(
            (labels20["hierarchical_max_probability"] >= 0.8).sum()
        ),
        "width_20_mean_normalized_target_entropy": float(
            _normalized_entropy(probabilities).mean()
        ),
        "width_20_independent_draw_same_class_probability": float(
            np.square(probabilities).sum(axis=1).mean()
        ),
        "records_modal_stable_across_all_widths": int(
            record_audit["modal_label_stable_all_widths"].sum()
        ),
        "pairwise_modal_width_agreement_counts": pairwise_width_agreement,
        "records_median_rule_stable_across_all_widths": int(
            record_audit["median_rule_stable_all_widths"].sum()
        ),
        "posterior_median_rule_agreement_with_modal_width_20": int(
            record_audit[
                "median_rule_agrees_with_posterior_modal_width_20"
            ].sum()
        ),
        "mean_selection_replicate_modal_agreement_fraction": float(
            record_audit[
                "replicate_modal_agreement_fraction"
            ].mean()
        ),
        "records_all_selection_replicates_agree": int(
            (
                record_audit[
                    "replicate_modal_agreement_fraction"
                ]
                == 1.0
            ).sum()
        ),
        "records_at_least_80pct_selection_replicate_agreement": int(
            (
                record_audit[
                    "replicate_modal_agreement_fraction"
                ]
                >= 0.8
            ).sum()
        ),
        "maximum_registered_formulation_within_group_variable_groups": (
            maximum_formulation_within_group_variable_groups
        ),
        "source_sha256": {
            name: _sha256(path) for name, path in source_paths.items()
        },
    }
    if maximum_formulation_within_group_variable_groups != 0:
        raise AssertionError(
            "Expected zero within-group variable groups for all registered "
            "formulation descriptors"
        )
    (output_dir / "qa_summary.json").write_text(
        json.dumps(qa, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    readme = f"""# Cardinal accuracy and hard-label diagnostic

This is a diagnostic-only derivative of the completed formal all-97
posterior-aware classification. It does not fit a new supervised model and
does not alter the formal stopping decision.

## Bottom line

- No label-construction error was found. Recomputed posterior probabilities
  agree with the frozen tables to a maximum absolute difference of
  `{maximum_label_probability_difference:.3g}`.
- The width-20 posterior-modal hard-label counts are
  `{qa["width_20_modal_counts"]}`.
- Only `{qa["width_20_pmax_at_least_0_8_count"]}/97` records have maximum
  class probability at least 0.8, while
  `{qa["width_20_pmax_below_0_5_count"]}/97` have no class probability of
  0.5 or more.
- The uncertainty-respecting four-class oracle expected accuracy is
  `{qa["width_20_oracle_posterior_expected_accuracy"]:.6f}`, below 0.70.
- Binary or post-hoc merged hard labels can exceed 0.70 through class
  imbalance alone. Target-derived fields can reconstruct labels at 0.95-1.00.
  Those are changed endpoints or leakage controls, not formulation prediction.
- Every registered formulation descriptor has zero connected groups with
  within-group variation. The class profiles are therefore between-group
  descriptions only.

## Files

- `report.html`: optional self-contained report generated from these tables by
  `Ink_Tafel_Study/scripts/build_cardinal_diagnostic_report.py`.
- `artifact.json`: canonical report manifest and bounded snapshot used to
  package `report.html`.
- `tables/record_hard_label_audit.csv`: all 97 records, four q values,
  posterior-modal hard label, confidence, width stability, target median,
  existing context OOF prediction, and selected raw profile fields.
- `tables/task_redefinition_accuracy_audit.csv`: side-by-side valid and
  invalid routes to apparent hard accuracy.
- `tables/numeric_soft_weighted_feature_profiles.csv`: class-weighted
  quartiles in raw physical units, without descriptive imputation.
- `tables/categorical_soft_weighted_feature_profiles.csv`: expected class
  mass and within-class shares.
- `tables/random_split_group_leakage_summary.csv`: deterministic 2,000-split
  leakage audit.

Hard labels are posterior argmax decisions under equal 0-1 misclassification
costs. They are not independent ground truth and must be accompanied by the
posterior probabilities and uncertainty diagnostics.
"""
    (output_dir / "README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--formal-run",
        type=Path,
        default=Path(
            "RESULTS/04_WORKBOOKS/"
            "posterior_cardinal_all97_v2_20260724"
        ),
    )
    parser.add_argument(
        "--reduction-run",
        type=Path,
        default=Path(
            "RESULTS/04_WORKBOOKS/"
            "posterior_feature_reduction_all97_20260724"
        ),
    )
    args = parser.parse_args()
    repo_root = args.repo_root.resolve()
    output_dir = (
        args.output_dir
        if args.output_dir.is_absolute()
        else (repo_root / args.output_dir)
    )
    formal_root = (
        args.formal_run
        if args.formal_run.is_absolute()
        else repo_root / args.formal_run
    ).resolve()
    reduction_root = (
        args.reduction_run
        if args.reduction_run.is_absolute()
        else repo_root / args.reduction_run
    ).resolve()
    build(
        repo_root,
        output_dir.resolve(),
        formal_root=formal_root,
        reduction_root=reduction_root,
    )


if __name__ == "__main__":
    main()
