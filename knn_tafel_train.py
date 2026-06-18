#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import textwrap

import numpy as np
import pandas as pd

from knn_tafel_core import (
    DEFAULT_ALE_BINS,
    DEFAULT_ALE_TOP_N,
    DEFAULT_BASELINE_FEATURE_SUBSET,
    DEFAULT_CONFIDENCE_THRESHOLDS,
    DEFAULT_DECISION_THRESHOLD_GRID,
    DEFAULT_DISTANCE_TUNING_ACCURACY_IMPROVEMENT_MIN,
    DEFAULT_DISTANCE_TUNING_BALANCED_ACCURACY_DROP_MAX,
    DEFAULT_DISTANCE_TUNING_HIGH_RECALL_DROP_MAX,
    DEFAULT_DISTANCE_TUNING_MACRO_F1_DROP_MAX,
    DEFAULT_DISTANCE_TUNING_TRIALS,
    DEFAULT_ENSEMBLE_MEMBER_POOL,
    DEFAULT_HIGH_RECALL_MIN,
    DEFAULT_HIGH_GT120_ACCURACY_DROP_MAX,
    DEFAULT_HIGH_GT120_RECALL_MIN,
    DEFAULT_HIGH_GT120_THRESHOLD_GRID,
    DEFAULT_K_SELECTION_METRIC,
    DEFAULT_LOOP_ENSEMBLE_MAX_MEMBERS,
    DEFAULT_LOOP_ENSEMBLE_MIN_MEMBERS,
    DEFAULT_NEIGHBOR_EXPLANATION_K,
    DEFAULT_NEIGHBOR_HEATMAP_MAX_QUERIES,
    DEFAULT_OPTUNA_FEATURE_SUBSETS,
    DEFAULT_PERMUTATION_REPEATS,
    HIGH_SLOPE_ASSIGNMENT_THRESHOLD,
    HIGH_SLOPE_BOUNDARY_TOLERANCE,
    HIGH_SLOPE_THRESHOLD,
    HIGH_FOCUS_CLASS,
    MAINLINE_FEATURE_SUBSET,
    MAINLINE_SELECTED_MEMBERS,
    MAINLINE_THRESHOLD_MODE,
    OUTER_N_SPLITS,
    OUTER_REPEATS,
    RANDOM_SEED,
    apply_feature_subset,
    build_nearest_neighbor_descriptor_similarity,
    classification_report_frame,
    confidence_threshold_summary,
    confusion_matrix_frame,
    catalyst_solvent_interaction_diagnostics_frame,
    fixed_train_test_predictions_and_neighbors,
    engineered_feature_screening_summary,
    feature_subset_screening_summary,
    make_training_dataset,
    prepare_data,
    parse_float_list,
    parse_str_list,
    physical_feature_definitions_frame,
    physical_feature_diagnostics_frame,
    run_flat_knn_cv,
    run_ale_analysis,
    run_distance_tuning_search,
    run_ensemble_cv,
    run_optuna_ensemble_search,
    run_permutation_importance,
    solvent_feature_redundancy_diagnostics_frame,
    resolve_knn_ensemble_members,
    selected_engineered_features_frame,
    selected_model_feature_union,
    summarize_candidate,
    summarize_scores,
)


FIXED_MAIN_FEATURE_SUBSET = "phys_compact_no_raw_solvent_volumes"
FIXED_MAIN_ENSEMBLE_MEMBERS = "active_equal,active_solvent_volumes_x0p5"
FIXED_MAIN_ENSEMBLE_MEMBER_WEIGHTS = "equal"
FIXED_MAIN_THRESHOLD_MODE = "argmax"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train the optimized KNN Tafel-regime workflow: flat Gower-KNN baseline "
            "plus Optuna-optimized weighted KNN ensemble."
        )
    )
    parser.add_argument("--data", type=Path, default=Path("Data/Data_ink_0523.csv"))
    parser.add_argument("--sheet", default=None, help="Excel sheet name/index. Ignored for CSV.")
    parser.add_argument("--outdir", type=Path, default=Path("outputs/knn_tafel_anchor"))
    parser.add_argument("--outer-folds", type=int, default=OUTER_N_SPLITS)
    parser.add_argument("--outer-repeats", type=int, default=OUTER_REPEATS)
    parser.add_argument("--optuna-trials", type=int, default=50)
    parser.add_argument(
        "--use-fixed-main-model",
        action="store_true",
        help=(
            "Skip main Optuna search and evaluate the fixed previously selected "
            "Optuna KNN ensemble parameters."
        ),
    )
    parser.add_argument(
        "--fixed-feature-subset",
        default=FIXED_MAIN_FEATURE_SUBSET,
        help="Feature subset used when --use-fixed-main-model is set.",
    )
    parser.add_argument(
        "--fixed-ensemble-members",
        default=FIXED_MAIN_ENSEMBLE_MEMBERS,
        help="Comma-separated ensemble members used when --use-fixed-main-model is set.",
    )
    parser.add_argument(
        "--fixed-ensemble-member-weights",
        default=FIXED_MAIN_ENSEMBLE_MEMBER_WEIGHTS,
        help="Use 'equal' or comma-separated member=weight pairs for the fixed model.",
    )
    parser.add_argument(
        "--fixed-threshold-mode",
        choices=["argmax", "threshold_tuned"],
        default=FIXED_MAIN_THRESHOLD_MODE,
        help="Prediction rule used when --use-fixed-main-model is set.",
    )
    parser.add_argument(
        "--distance-tuning-search",
        action="store_true",
        help="Tune distance weights/modes on the fixed main feature set without adding features.",
    )
    parser.add_argument(
        "--distance-tuning-trials",
        type=int,
        default=DEFAULT_DISTANCE_TUNING_TRIALS,
        help="Optuna trials for distance tuning.",
    )
    parser.add_argument(
        "--distance-tuning-feature-subset",
        default=FIXED_MAIN_FEATURE_SUBSET,
        help="Feature subset used for distance tuning.",
    )
    parser.add_argument(
        "--distance-tuning-ensemble-members",
        default=FIXED_MAIN_ENSEMBLE_MEMBERS,
        help="Comma-separated ensemble members used for distance tuning.",
    )
    parser.add_argument(
        "--distance-tuning-accuracy-improvement-min",
        type=float,
        default=DEFAULT_DISTANCE_TUNING_ACCURACY_IMPROVEMENT_MIN,
        help="Minimum accuracy gain required before recommending distance-tuned replacement.",
    )
    parser.add_argument(
        "--distance-tuning-macro-f1-drop-max",
        type=float,
        default=DEFAULT_DISTANCE_TUNING_MACRO_F1_DROP_MAX,
        help="Maximum macro-F1 drop allowed before recommending distance-tuned replacement.",
    )
    parser.add_argument(
        "--distance-tuning-balanced-accuracy-drop-max",
        type=float,
        default=DEFAULT_DISTANCE_TUNING_BALANCED_ACCURACY_DROP_MAX,
        help="Maximum balanced-accuracy drop allowed before recommending replacement.",
    )
    parser.add_argument(
        "--distance-tuning-high-recall-drop-max",
        type=float,
        default=DEFAULT_DISTANCE_TUNING_HIGH_RECALL_DROP_MAX,
        help="Maximum high_gt120 recall drop allowed before recommending replacement.",
    )
    parser.add_argument(
        "--permutation-repeats",
        type=int,
        default=DEFAULT_PERMUTATION_REPEATS,
        help="Permutation repeats per feature per split. Use 0 to skip.",
    )
    parser.add_argument(
        "--ale-top-n",
        type=int,
        default=DEFAULT_ALE_TOP_N,
        help="Number of top numeric features to explain with ALE curves. Use 0 to skip.",
    )
    parser.add_argument(
        "--ale-bins",
        type=int,
        default=DEFAULT_ALE_BINS,
        help="Quantile bins per numeric feature for ALE curves.",
    )
    parser.add_argument(
        "--neighbor-heatmap-max-queries",
        type=int,
        default=DEFAULT_NEIGHBOR_HEATMAP_MAX_QUERIES,
        help="Maximum query rows shown by nearest-neighbor heatmap figures.",
    )
    parser.add_argument(
        "--neighbor-explanation-k",
        type=int,
        default=DEFAULT_NEIGHBOR_EXPLANATION_K,
        help="Minimum number of nearest training neighbors saved per test query.",
    )
    parser.add_argument(
        "--high-recall-min",
        type=float,
        default=DEFAULT_HIGH_RECALL_MIN,
        help="Minimum inner-CV high_gt120 recall used when tuning class thresholds.",
    )
    parser.add_argument(
        "--confidence-thresholds",
        default=",".join(str(x) for x in DEFAULT_CONFIDENCE_THRESHOLDS),
        help="Comma-separated confidence thresholds for coverage/performance summary.",
    )
    parser.add_argument(
        "--run-high-gt120-optimization",
        action="store_true",
        help="Run a secondary high_gt120-focused Optuna branch without replacing the main accuracy model.",
    )
    parser.add_argument(
        "--high-gt120-optuna-trials",
        type=int,
        default=50,
        help="Optuna trials for the secondary high_gt120-focused branch.",
    )
    parser.add_argument(
        "--high-gt120-recall-min",
        type=float,
        default=DEFAULT_HIGH_GT120_RECALL_MIN,
        help="Minimum high_gt120 recall used by the secondary high-focused branch.",
    )
    parser.add_argument(
        "--high-gt120-accuracy-drop-max",
        type=float,
        default=DEFAULT_HIGH_GT120_ACCURACY_DROP_MAX,
        help="Maximum allowed accuracy drop relative to the mainline control for high branch ranking.",
    )
    parser.add_argument(
        "--high-gt120-threshold-grid",
        default=",".join(str(x) for x in DEFAULT_HIGH_GT120_THRESHOLD_GRID),
        help="Comma-separated threshold grid for high_gt120-focused class-threshold tuning.",
    )
    parser.add_argument(
        "--high-gt120-feature-subsets",
        default=MAINLINE_FEATURE_SUBSET,
        help="Comma-separated feature subset names for secondary high_gt120 optimization.",
    )
    parser.add_argument("--random-seed", type=int, default=RANDOM_SEED)
    return parser.parse_args()


def create_run_directories(base_outdir: Path) -> tuple[Path, Path, Path]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = base_outdir / timestamp
    suffix = 1
    while run_dir.exists():
        run_dir = base_outdir / f"{timestamp}_{suffix:02d}"
        suffix += 1
    csv_dir = run_dir / "csv"
    figure_dir = run_dir / "figure"
    csv_dir.mkdir(parents=True, exist_ok=False)
    figure_dir.mkdir(parents=True, exist_ok=False)
    return run_dir, csv_dir, figure_dir


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    return df.to_markdown(index=False)


def summary_row(model_name: str, summary: pd.DataFrame) -> dict[str, float | str]:
    row = summary.iloc[0] if not summary.empty else pd.Series(dtype=float)
    return {
        "model": model_name,
        "accuracy_mean": row.get("accuracy_mean", np.nan),
        "accuracy_std": row.get("accuracy_std", np.nan),
        "macro_f1_mean": row.get("macro_f1_mean", np.nan),
        "macro_f1_std": row.get("macro_f1_std", np.nan),
        "balanced_accuracy_mean": row.get("balanced_accuracy_mean", np.nan),
        "balanced_accuracy_std": row.get("balanced_accuracy_std", np.nan),
        f"{HIGH_FOCUS_CLASS}_recall_mean": row.get(
            f"{HIGH_FOCUS_CLASS}_recall_mean", np.nan
        ),
        f"{HIGH_FOCUS_CLASS}_f1_mean": row.get(f"{HIGH_FOCUS_CLASS}_f1_mean", np.nan),
    }


def selected_row_summary(model_name: str, selected_row: pd.Series) -> dict[str, float | str]:
    return {
        "model": model_name,
        "accuracy_mean": selected_row.get("accuracy_mean", np.nan),
        "accuracy_std": selected_row.get("accuracy_std", np.nan),
        "macro_f1_mean": selected_row.get("macro_f1_mean", np.nan),
        "macro_f1_std": selected_row.get("macro_f1_std", np.nan),
        "balanced_accuracy_mean": selected_row.get("balanced_accuracy_mean", np.nan),
        "balanced_accuracy_std": selected_row.get("balanced_accuracy_std", np.nan),
        f"{HIGH_FOCUS_CLASS}_recall_mean": selected_row.get(
            f"{HIGH_FOCUS_CLASS}_recall_mean", np.nan
        ),
        f"{HIGH_FOCUS_CLASS}_f1_mean": selected_row.get(
            f"{HIGH_FOCUS_CLASS}_f1_mean", np.nan
        ),
    }


def parse_member_weights_text(text: str, member_names: list[str]) -> dict[str, float]:
    if not text or str(text).strip().lower() == "equal":
        return {}
    valid = set(member_names)
    weights: dict[str, float] = {}
    for item in str(text).split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(
                "--fixed-ensemble-member-weights must be 'equal' or member=weight pairs."
            )
        name, raw_value = [part.strip() for part in item.split("=", 1)]
        if name not in valid:
            raise ValueError(f"Weight provided for unknown fixed ensemble member: {name}")
        weights[name] = float(raw_value)
    return weights


def write_summary_report(
    run_dir: Path,
    data_path: Path,
    target_col: str,
    feature_cols: list[str],
    labels: list[str],
    flat_summary: pd.DataFrame,
    optuna_selected: pd.DataFrame,
    optuna_selected_scores: pd.DataFrame,
    optuna_selected_predictions: pd.DataFrame,
    optuna_report: pd.DataFrame,
    optuna_cm: pd.DataFrame,
    ale_selected_features: pd.DataFrame,
    feature_subset_summary: pd.DataFrame,
    engineered_feature_summary: pd.DataFrame,
    selected_engineered_features: pd.DataFrame,
    mainline_summary: pd.DataFrame,
    mainline_vs_selected: pd.DataFrame,
    high_selected: pd.DataFrame,
    main_vs_high: pd.DataFrame,
    high_confidence_comparison: pd.DataFrame,
    distance_tuning_selected: pd.DataFrame,
    distance_tuning_vs_current_best: pd.DataFrame,
) -> None:
    selected_row = optuna_selected.iloc[0]
    comparison = pd.DataFrame(
        [
            {
                "model": "flat_gower_knn_baseline",
                "accuracy_mean": flat_summary.iloc[0].get("accuracy_mean", np.nan),
                "accuracy_std": flat_summary.iloc[0].get("accuracy_std", np.nan),
                "macro_f1_mean": flat_summary.iloc[0].get("macro_f1_mean", np.nan),
                "macro_f1_std": flat_summary.iloc[0].get("macro_f1_std", np.nan),
                "balanced_accuracy_mean": flat_summary.iloc[0].get(
                    "balanced_accuracy_mean", np.nan
                ),
                "balanced_accuracy_std": flat_summary.iloc[0].get(
                    "balanced_accuracy_std", np.nan
                ),
            },
            {
                "model": "optuna_optimized_weighted_knn_ensemble",
                "accuracy_mean": selected_row.get("accuracy_mean", np.nan),
                "accuracy_std": selected_row.get("accuracy_std", np.nan),
                "macro_f1_mean": selected_row.get("macro_f1_mean", np.nan),
                "macro_f1_std": selected_row.get("macro_f1_std", np.nan),
                "balanced_accuracy_mean": selected_row.get(
                    "balanced_accuracy_mean", np.nan
                ),
                "balanced_accuracy_std": selected_row.get(
                    "balanced_accuracy_std", np.nan
                ),
            },
        ]
    )
    physical_section = "No physical feature screening rows were generated."
    if not feature_subset_summary.empty:
        best_legacy = feature_subset_summary.loc[
            feature_subset_summary["subset_kind"] == "legacy"
        ].head(1)
        best_physical = feature_subset_summary.loc[
            feature_subset_summary["subset_kind"] == "physical"
        ].head(1)
        if not best_legacy.empty and not best_physical.empty:
            legacy_row = best_legacy.iloc[0]
            physical_row = best_physical.iloc[0]
            accuracy_delta = (
                float(physical_row["accuracy_mean"]) - float(legacy_row["accuracy_mean"])
            )
            macro_delta = (
                float(physical_row["macro_f1_mean"]) - float(legacy_row["macro_f1_mean"])
            )
            improvement_note = (
                "The best physical subset exceeded the best legacy subset by accuracy."
                if accuracy_delta > 0
                else "The best physical subset did not exceed the best legacy subset by accuracy."
            )
            compact = pd.DataFrame(
                [
                    {
                        "category": "best_legacy",
                        "feature_subset": legacy_row["feature_subset"],
                        "accuracy_mean": legacy_row["accuracy_mean"],
                        "macro_f1_mean": legacy_row["macro_f1_mean"],
                        "balanced_accuracy_mean": legacy_row[
                            "balanced_accuracy_mean"
                        ],
                    },
                    {
                        "category": "best_physical",
                        "feature_subset": physical_row["feature_subset"],
                        "accuracy_mean": physical_row["accuracy_mean"],
                        "macro_f1_mean": physical_row["macro_f1_mean"],
                        "balanced_accuracy_mean": physical_row[
                            "balanced_accuracy_mean"
                        ],
                    },
                ]
            )
            physical_section = f"""Best legacy subset: `{legacy_row["feature_subset"]}`.
Best physical subset: `{physical_row["feature_subset"]}`.
Accuracy delta physical-minus-legacy: `{accuracy_delta:+.4f}`.
Macro-F1 delta physical-minus-legacy: `{macro_delta:+.4f}`.
{improvement_note}

{markdown_table(compact)}

Engineered feature group summary:
{markdown_table(engineered_feature_summary)}

Selected engineered features:
{markdown_table(selected_engineered_features)}
"""
    distance_tuning_section = "Distance tuning was not run."
    if not distance_tuning_selected.empty:
        tuned = distance_tuning_selected.iloc[0]
        recommended = bool(tuned.get("recommended_replacement", False))
        recommendation = (
            "The distance-tuned candidate meets the replacement standard."
            if recommended
            else "The distance-tuned candidate does not meet the replacement standard; keep the current fixed best as the main model."
        )
        distance_tuning_section = f"""Target-aware categorical distance is fitted only on each CV training fold; test labels are never used to construct categorical distances.

{recommendation}

{markdown_table(distance_tuning_vs_current_best)}

Selected distance-tuning candidate:
{markdown_table(distance_tuning_selected)}
"""
    text = f"""# Optimized KNN Tafel-Regime Classification

## Main Claim
The primary model is an **Optuna-optimized weighted KNN ensemble** selected by maximizing repeated-CV accuracy for the merged 3-class Tafel-regime task. The flat equal-weight Gower-KNN is retained as a baseline/reference. Macro-F1, balanced accuracy, and high-slope-regime metrics are retained as secondary checks.

## Data And Features
- Source: `{data_path}`
- Target column: `{target_col}`
- Regime scheme: `merged_low_3class`
- Descriptor variant: `ink_catalyst` plus optional minimal protocol/electrolyte subsets in Optuna search
- Baseline feature subset: `{DEFAULT_BASELINE_FEATURE_SUBSET}`
- Base descriptor count: `{len(feature_cols)}`
- Base descriptors: `{", ".join(feature_cols)}`
- Class labels: `{", ".join(labels)}`
- High-regime assignment cutoff: `b > {HIGH_SLOPE_ASSIGNMENT_THRESHOLD:g} mV dec^-1`
- Boundary handling: `{HIGH_SLOPE_THRESHOLD:g} < b <= {HIGH_SLOPE_ASSIGNMENT_THRESHOLD:g}` is retained as `120_like`
- Inner K selection metric: `{DEFAULT_K_SELECTION_METRIC}`
- High-slope recall constraint during threshold tuning: `{selected_row.get("high_recall_min", 0.0)}`
- Main-model selection source: `{selected_row.get("selection_source", "optuna_search")}`

## Selected Optuna Model
{markdown_table(optuna_selected)}

## Baseline Vs Optimized Model
{markdown_table(comparison)}

## Distance Tuning Without New Features
{distance_tuning_section}

## Mainline Solvent-Composition Control
The fixed mainline control is `{MAINLINE_FEATURE_SUBSET}` with members `{", ".join(MAINLINE_SELECTED_MEMBERS)}` and `{MAINLINE_THRESHOLD_MODE}` prediction. It is evaluated every run and kept separate from the Optuna-selected accuracy model.

{markdown_table(mainline_vs_selected)}

## Physical Feature Expansion
{physical_section}

## High_gt120 Secondary Optimization
The high_gt120 branch is a secondary/sensitivity analysis. It does not replace the full-coverage accuracy-selected main model.

{markdown_table(high_selected)}

{markdown_table(main_vs_high)}

## High-Confidence Screening
Confidence-filtered performance is a coverage/performance tradeoff and is not a replacement for full-coverage accuracy.

{markdown_table(high_confidence_comparison)}

## Selected Model Fold Scores
{markdown_table(optuna_selected_scores)}

## Aggregated Selected Model Classification Report
{markdown_table(optuna_report)}

## Aggregated Selected Model Confusion Matrix
{markdown_table(optuna_cm.reset_index().rename(columns={"index": "true_label"}))}

## Explanation Outputs
- Permutation importance uses macro-F1 decrease and is saved under `csv/permutation_importance_*`.
- ALE curves are computed for top numeric features from permutation importance and saved as `csv/ale_curves.csv`.
- Nearest-neighbor explanation heatmaps are generated from `csv/nearest_neighbors_test.csv` and `csv/nearest_neighbor_descriptor_similarity.csv`.
- Confidence-filtered performance is saved as `csv/confidence_threshold_curve.csv`.
- ALE features: `{", ".join(ale_selected_features["feature"].astype(str).tolist()) if not ale_selected_features.empty else "none"}`

## Interpretation Note
The reported main model performance is the best repeated-CV accuracy candidate selected inside the Optuna tuning loop. This is intended for the manuscript claim of a tuned KNN classifier. Flat Gower-KNN remains the baseline/reference, while macro-F1 and balanced accuracy should be reported as secondary metrics.
"""
    (run_dir / "summary_report.md").write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    run_dir, csv_dir, _ = create_run_directories(args.outdir.resolve())
    confidence_thresholds = parse_float_list(
        args.confidence_thresholds, DEFAULT_CONFIDENCE_THRESHOLDS
    )
    high_gt120_threshold_grid = parse_float_list(
        args.high_gt120_threshold_grid, DEFAULT_HIGH_GT120_THRESHOLD_GRID
    )
    high_gt120_feature_subsets = parse_str_list(
        args.high_gt120_feature_subsets, [MAINLINE_FEATURE_SUBSET]
    )

    prepared = prepare_data(args.data, args.sheet)
    dataset = make_training_dataset(prepared)
    dataset.to_csv(csv_dir / "training_dataset.csv", index=False)
    physical_feature_definitions_frame().to_csv(
        csv_dir / "physical_feature_definitions.csv", index=False
    )
    physical_feature_diagnostics_frame(prepared.raw_df).to_csv(
        csv_dir / "physical_feature_diagnostics.csv", index=False
    )
    solvent_feature_redundancy_diagnostics_frame(prepared.raw_df).to_csv(
        csv_dir / "solvent_feature_redundancy_diagnostics.csv", index=False
    )
    catalyst_solvent_interaction_diagnostics_frame(
        prepared.raw_df, prepared.y_regime
    ).to_csv(csv_dir / "catalyst_solvent_interaction_diagnostics.csv", index=False)

    baseline_features = apply_feature_subset(
        DEFAULT_BASELINE_FEATURE_SUBSET,
        prepared.base_feature_cols,
        list(prepared.typed_df.columns),
    )
    flat_scores, flat_predictions = run_flat_knn_cv(
        prepared.typed_df,
        prepared.y_regime,
        prepared.y_tafel,
        baseline_features,
        prepared.numeric_cols,
        prepared.categorical_cols,
        prepared.labels,
        args.outer_folds,
        args.outer_repeats,
        args.random_seed,
    )
    flat_summary = summarize_scores(flat_scores)
    flat_scores.to_csv(csv_dir / "flat_knn_repeated_cv_scores.csv", index=False)
    flat_predictions.to_csv(csv_dir / "flat_knn_repeated_cv_predictions.csv", index=False)
    flat_summary.to_csv(csv_dir / "flat_knn_repeated_cv_summary.csv", index=False)

    mainline_active_features = apply_feature_subset(
        MAINLINE_FEATURE_SUBSET,
        prepared.base_feature_cols,
        list(prepared.typed_df.columns),
    )
    mainline_members = resolve_knn_ensemble_members(
        MAINLINE_SELECTED_MEMBERS,
        mainline_active_features,
        prepared.base_feature_cols,
        list(prepared.typed_df.columns),
        prepared.numeric_cols,
        prepared.categorical_cols,
    )
    (
        mainline_scores,
        mainline_predictions,
        mainline_member_fits,
        mainline_thresholds,
    ) = run_ensemble_cv(
        prepared.typed_df,
        prepared.y_regime,
        prepared.y_tafel,
        mainline_members,
        prepared.labels,
        args.outer_folds,
        args.outer_repeats,
        args.random_seed,
        member_weights={},
        threshold_tuning=MAINLINE_THRESHOLD_MODE == "threshold_tuned",
        threshold_grid=DEFAULT_DECISION_THRESHOLD_GRID,
        high_recall_min=0.0,
    )
    mainline_scores["model"] = "mainline_solvent_composition_knn"
    mainline_predictions["model"] = "mainline_solvent_composition_knn"
    mainline_summary = summarize_scores(mainline_scores)
    mainline_scores.to_csv(csv_dir / "mainline_control_scores.csv", index=False)
    mainline_predictions.to_csv(csv_dir / "mainline_control_predictions.csv", index=False)
    mainline_member_fits.to_csv(csv_dir / "mainline_control_member_fits.csv", index=False)
    if not mainline_thresholds.empty:
        mainline_thresholds.to_csv(csv_dir / "mainline_control_thresholds.csv", index=False)

    if args.use_fixed_main_model:
        fixed_feature_subset = str(args.fixed_feature_subset)
        fixed_member_names = parse_str_list(
            args.fixed_ensemble_members,
            parse_str_list(FIXED_MAIN_ENSEMBLE_MEMBERS, []),
        )
        fixed_member_weights = parse_member_weights_text(
            args.fixed_ensemble_member_weights, fixed_member_names
        )
        fixed_active_features = apply_feature_subset(
            fixed_feature_subset,
            prepared.base_feature_cols,
            list(prepared.typed_df.columns),
        )
        fixed_member_configs = resolve_knn_ensemble_members(
            fixed_member_names,
            fixed_active_features,
            prepared.base_feature_cols,
            list(prepared.typed_df.columns),
            prepared.numeric_cols,
            prepared.categorical_cols,
        )
        (
            optuna_selected_scores,
            optuna_selected_predictions,
            optuna_selected_member_fits,
            optuna_selected_thresholds,
        ) = run_ensemble_cv(
            prepared.typed_df,
            prepared.y_regime,
            prepared.y_tafel,
            fixed_member_configs,
            prepared.labels,
            args.outer_folds,
            args.outer_repeats,
            args.random_seed,
            member_weights=fixed_member_weights,
            threshold_tuning=args.fixed_threshold_mode == "threshold_tuned",
            threshold_grid=DEFAULT_DECISION_THRESHOLD_GRID,
            high_recall_min=args.high_recall_min,
        )
        fixed_weight_mode = "equal" if not fixed_member_weights else "manual"
        selected_row = summarize_candidate(
            optuna_selected_scores,
            fixed_feature_subset,
            fixed_active_features,
            fixed_member_names,
            fixed_weight_mode,
            args.fixed_threshold_mode,
            fixed_member_weights,
            trial_number=-1,
            repaired=False,
            high_recall_min=args.high_recall_min,
            selection_objective="accuracy",
        )
        selected_row["selection_source"] = "fixed_previous_optuna_parameters"
        optuna_candidates = pd.DataFrame([selected_row])
        optuna_selected = pd.DataFrame([selected_row])
    else:
        (
            optuna_candidates,
            optuna_selected,
            optuna_selected_scores,
            optuna_selected_predictions,
            optuna_selected_member_fits,
            optuna_selected_thresholds,
        ) = run_optuna_ensemble_search(
            prepared,
            n_splits=args.outer_folds,
            n_repeats=args.outer_repeats,
            n_trials=args.optuna_trials,
            random_seed=args.random_seed,
            feature_subset_pool=DEFAULT_OPTUNA_FEATURE_SUBSETS,
            member_pool=DEFAULT_ENSEMBLE_MEMBER_POOL,
            min_members=DEFAULT_LOOP_ENSEMBLE_MIN_MEMBERS,
            max_members=DEFAULT_LOOP_ENSEMBLE_MAX_MEMBERS,
            threshold_grid=DEFAULT_DECISION_THRESHOLD_GRID,
            high_recall_min=args.high_recall_min,
        )
    optuna_candidates.to_csv(csv_dir / "optuna_candidates.csv", index=False)
    optuna_selected.to_csv(csv_dir / "optuna_selected.csv", index=False)
    optuna_selected_scores.to_csv(csv_dir / "optuna_selected_scores.csv", index=False)
    optuna_selected_predictions.to_csv(
        csv_dir / "optuna_selected_predictions.csv", index=False
    )
    optuna_selected_member_fits.to_csv(
        csv_dir / "optuna_selected_member_fits.csv", index=False
    )
    if not optuna_selected_thresholds.empty:
        optuna_selected_thresholds.to_csv(
            csv_dir / "optuna_selected_thresholds.csv", index=False
        )

    selected = optuna_selected.iloc[0]
    feature_subset_summary = feature_subset_screening_summary(
        optuna_candidates,
        prepared,
        str(selected["candidate_id"]),
    )
    engineered_feature_summary = engineered_feature_screening_summary(
        feature_subset_summary
    )
    if not feature_subset_summary.empty:
        feature_subset_summary.to_csv(
            csv_dir / "feature_subset_screening_summary.csv", index=False
        )
    if not engineered_feature_summary.empty:
        engineered_feature_summary.to_csv(
            csv_dir / "engineered_feature_screening_summary.csv", index=False
        )
    selected_feature_subset = str(selected["feature_subset"])
    selected_members = [
        name.strip()
        for name in str(selected["ensemble_members"]).split(",")
        if name.strip()
    ]
    selected_weights: dict[str, float] = {}
    if str(selected["ensemble_member_weights"]) != "equal":
        for item in str(selected["ensemble_member_weights"]).split(","):
            if "=" in item:
                name, raw_value = [part.strip() for part in item.split("=", 1)]
                selected_weights[name] = float(raw_value)
    threshold_tuning = str(selected["ensemble_threshold_mode"]) == "threshold_tuned"
    selected_active_features = apply_feature_subset(
        selected_feature_subset,
        prepared.base_feature_cols,
        list(prepared.typed_df.columns),
    )
    selected_member_configs = resolve_knn_ensemble_members(
        selected_members,
        selected_active_features,
        prepared.base_feature_cols,
        list(prepared.typed_df.columns),
        prepared.numeric_cols,
        prepared.categorical_cols,
    )
    selected_feature_cols = selected_model_feature_union(
        selected_member_configs, prepared.base_feature_cols
    )
    selected_engineered_features = selected_engineered_features_frame(
        selected_feature_cols
    )
    selected_engineered_features.to_csv(
        csv_dir / "selected_engineered_features.csv", index=False
    )
    mainline_vs_selected = pd.DataFrame(
        [
            summary_row("mainline_solvent_composition_knn", mainline_summary),
            selected_row_summary("selected_accuracy_optuna_knn", selected),
        ]
    )
    mainline_vs_selected.to_csv(
        csv_dir / "mainline_vs_selected_comparison.csv", index=False
    )

    distance_tuning_candidates = pd.DataFrame()
    distance_tuning_selected = pd.DataFrame()
    distance_tuning_scores = pd.DataFrame()
    distance_tuning_predictions = pd.DataFrame()
    distance_tuning_member_fits = pd.DataFrame()
    distance_tuning_thresholds = pd.DataFrame()
    distance_tuning_vs_current_best = pd.DataFrame()
    if args.distance_tuning_search:
        distance_member_names = parse_str_list(
            args.distance_tuning_ensemble_members,
            parse_str_list(FIXED_MAIN_ENSEMBLE_MEMBERS, []),
        )
        (
            distance_tuning_candidates,
            distance_tuning_selected,
            distance_tuning_scores,
            distance_tuning_predictions,
            distance_tuning_member_fits,
            distance_tuning_thresholds,
            distance_tuning_vs_current_best,
        ) = run_distance_tuning_search(
            prepared,
            selected,
            n_splits=args.outer_folds,
            n_repeats=args.outer_repeats,
            n_trials=args.distance_tuning_trials,
            random_seed=args.random_seed,
            feature_subset=str(args.distance_tuning_feature_subset),
            member_names=distance_member_names,
            threshold_grid=DEFAULT_DECISION_THRESHOLD_GRID,
            accuracy_improvement_min=args.distance_tuning_accuracy_improvement_min,
            macro_f1_drop_max=args.distance_tuning_macro_f1_drop_max,
            balanced_accuracy_drop_max=args.distance_tuning_balanced_accuracy_drop_max,
            high_recall_drop_max=args.distance_tuning_high_recall_drop_max,
        )
        distance_tuning_candidates.to_csv(
            csv_dir / "distance_tuning_candidates.csv", index=False
        )
        distance_tuning_selected.to_csv(
            csv_dir / "distance_tuning_selected.csv", index=False
        )
        distance_tuning_scores.to_csv(
            csv_dir / "distance_tuning_selected_scores.csv", index=False
        )
        distance_tuning_predictions.to_csv(
            csv_dir / "distance_tuning_selected_predictions.csv", index=False
        )
        distance_tuning_member_fits.to_csv(
            csv_dir / "distance_tuning_selected_member_fits.csv", index=False
        )
        if not distance_tuning_thresholds.empty:
            distance_tuning_thresholds.to_csv(
                csv_dir / "distance_tuning_thresholds.csv", index=False
            )
        distance_tuning_vs_current_best.to_csv(
            csv_dir / "distance_tuning_vs_current_best.csv", index=False
        )

    high_gt120_candidates = pd.DataFrame()
    high_gt120_selected = pd.DataFrame()
    high_gt120_scores = pd.DataFrame()
    high_gt120_predictions = pd.DataFrame()
    high_gt120_member_fits = pd.DataFrame()
    high_gt120_thresholds = pd.DataFrame()
    high_gt120_report = pd.DataFrame()
    high_gt120_cm = pd.DataFrame()
    main_vs_high_gt120 = pd.DataFrame()
    if args.run_high_gt120_optimization:
        reference_accuracy = float(mainline_summary.iloc[0].get("accuracy_mean", np.nan))
        (
            high_gt120_candidates,
            high_gt120_selected,
            high_gt120_scores,
            high_gt120_predictions,
            high_gt120_member_fits,
            high_gt120_thresholds,
        ) = run_optuna_ensemble_search(
            prepared,
            n_splits=args.outer_folds,
            n_repeats=args.outer_repeats,
            n_trials=args.high_gt120_optuna_trials,
            random_seed=args.random_seed + 7919,
            feature_subset_pool=high_gt120_feature_subsets,
            member_pool=DEFAULT_ENSEMBLE_MEMBER_POOL,
            min_members=DEFAULT_LOOP_ENSEMBLE_MIN_MEMBERS,
            max_members=DEFAULT_LOOP_ENSEMBLE_MAX_MEMBERS,
            threshold_grid=high_gt120_threshold_grid,
            high_recall_min=args.high_gt120_recall_min,
            selection_objective="high_gt120",
            reference_accuracy=reference_accuracy,
            accuracy_drop_max=args.high_gt120_accuracy_drop_max,
            threshold_modes=["threshold_tuned"],
            threshold_selection_mode="high_gt120",
        )
        high_gt120_candidates.to_csv(
            csv_dir / "high_gt120_optuna_candidates.csv", index=False
        )
        high_gt120_selected.to_csv(csv_dir / "high_gt120_selected.csv", index=False)
        high_gt120_scores.to_csv(csv_dir / "high_gt120_selected_scores.csv", index=False)
        high_gt120_predictions.to_csv(
            csv_dir / "high_gt120_selected_predictions.csv", index=False
        )
        high_gt120_member_fits.to_csv(
            csv_dir / "high_gt120_selected_member_fits.csv", index=False
        )
        if not high_gt120_thresholds.empty:
            high_gt120_thresholds.to_csv(
                csv_dir / "high_gt120_selected_thresholds.csv", index=False
            )
        high_gt120_report = classification_report_frame(
            high_gt120_predictions["true_regime"].to_numpy(),
            high_gt120_predictions["predicted_regime"].to_numpy(),
            prepared.labels,
        )
        high_gt120_cm = confusion_matrix_frame(
            high_gt120_predictions["true_regime"].to_numpy(),
            high_gt120_predictions["predicted_regime"].to_numpy(),
            prepared.labels,
        )
        high_gt120_report.to_csv(
            csv_dir / "high_gt120_classification_report.csv", index=False
        )
        high_gt120_cm.to_csv(csv_dir / "high_gt120_confusion_matrix.csv")
        high_row = high_gt120_selected.iloc[0]
        main_vs_high_gt120 = pd.DataFrame(
            [
                summary_row("mainline_solvent_composition_knn", mainline_summary),
                selected_row_summary("selected_accuracy_optuna_knn", selected),
                selected_row_summary("high_gt120_secondary_knn", high_row),
            ]
        )
        main_vs_high_gt120.to_csv(
            csv_dir / "main_vs_high_gt120_comparison.csv", index=False
        )
    fixed_predictions, nearest_neighbors = fixed_train_test_predictions_and_neighbors(
        prepared,
        selected_feature_subset,
        selected_members,
        selected_weights,
        threshold_tuning,
        DEFAULT_DECISION_THRESHOLD_GRID,
        args.random_seed,
        neighbor_explanation_k=args.neighbor_explanation_k,
        high_recall_min=args.high_recall_min,
    )
    fixed_predictions.to_csv(csv_dir / "test_predictions.csv", index=False)
    nearest_neighbors.to_csv(csv_dir / "nearest_neighbors_test.csv", index=False)
    nearest_neighbor_similarity = build_nearest_neighbor_descriptor_similarity(
        prepared,
        nearest_neighbors,
        selected_feature_cols,
    )
    if not nearest_neighbor_similarity.empty:
        nearest_neighbor_similarity.to_csv(
            csv_dir / "nearest_neighbor_descriptor_similarity.csv", index=False
        )

    (
        permutation_by_split,
        permutation_summary,
        grouped_permutation_by_split,
        grouped_permutation_summary,
    ) = run_permutation_importance(
        prepared,
        selected_feature_subset,
        selected_members,
        selected_weights,
        threshold_tuning,
        DEFAULT_DECISION_THRESHOLD_GRID,
        args.high_recall_min,
        args.outer_folds,
        args.outer_repeats,
        args.permutation_repeats,
        args.random_seed,
    )
    if not permutation_by_split.empty:
        split_cols = [
            "split",
            "repeat",
            "model",
            "feature",
            "permutation_repeat",
            "baseline_macro_f1",
            "permuted_macro_f1",
            "importance",
        ]
        permutation_by_split[split_cols + [c for c in permutation_by_split.columns if c not in split_cols]].to_csv(
            csv_dir / "permutation_importance_by_split.csv", index=False
        )
        permutation_summary.to_csv(
            csv_dir / "permutation_importance_summary.csv", index=False
        )
    if not grouped_permutation_by_split.empty:
        grouped_permutation_by_split.to_csv(
            csv_dir / "grouped_permutation_importance_by_split.csv", index=False
        )
        grouped_permutation_summary.to_csv(
            csv_dir / "grouped_permutation_importance_summary.csv", index=False
        )

    ale_curves, ale_selected_features = run_ale_analysis(
        prepared,
        selected_feature_subset,
        selected_members,
        selected_weights,
        permutation_summary if not permutation_summary.empty else None,
        args.ale_top_n,
        args.ale_bins,
        args.random_seed,
    )
    if not ale_selected_features.empty:
        ale_selected_features.to_csv(csv_dir / "ale_selected_features.csv", index=False)
    if not ale_curves.empty:
        ale_curves.to_csv(csv_dir / "ale_curves.csv", index=False)

    confidence_repeated = confidence_threshold_summary(
        optuna_selected_predictions,
        prepared.labels,
        confidence_thresholds,
        "optuna_weighted_knn_ensemble_repeated_cv",
    )
    confidence_flat = confidence_threshold_summary(
        flat_predictions,
        prepared.labels,
        confidence_thresholds,
        "flat_gower_knn_repeated_cv",
    )
    confidence_fixed = confidence_threshold_summary(
        fixed_predictions,
        prepared.labels,
        confidence_thresholds,
        "optuna_weighted_knn_ensemble_fixed_test",
    )
    confidence_mainline = confidence_threshold_summary(
        mainline_predictions,
        prepared.labels,
        confidence_thresholds,
        "mainline_solvent_composition_knn_repeated_cv",
    )
    confidence_high = confidence_threshold_summary(
        high_gt120_predictions,
        prepared.labels,
        confidence_thresholds,
        "high_gt120_secondary_knn_repeated_cv",
    )
    confidence_summary = pd.concat(
        [
            confidence_repeated,
            confidence_flat,
            confidence_fixed,
            confidence_mainline,
            confidence_high,
        ],
        ignore_index=True,
    )
    if not confidence_summary.empty:
        confidence_summary.to_csv(csv_dir / "confidence_threshold_curve.csv", index=False)
        high_confidence_comparison = confidence_summary.loc[
            confidence_summary["model"].isin(
                [
                    "optuna_weighted_knn_ensemble_repeated_cv",
                    "mainline_solvent_composition_knn_repeated_cv",
                    "high_gt120_secondary_knn_repeated_cv",
                ]
            )
        ].copy()
        high_confidence_comparison.to_csv(
            csv_dir / "high_confidence_model_comparison.csv", index=False
        )
    else:
        high_confidence_comparison = pd.DataFrame()

    optuna_report = classification_report_frame(
        optuna_selected_predictions["true_regime"].to_numpy(),
        optuna_selected_predictions["predicted_regime"].to_numpy(),
        prepared.labels,
    )
    optuna_cm = confusion_matrix_frame(
        optuna_selected_predictions["true_regime"].to_numpy(),
        optuna_selected_predictions["predicted_regime"].to_numpy(),
        prepared.labels,
    )
    optuna_report.to_csv(csv_dir / "optuna_selected_classification_report.csv", index=False)
    optuna_cm.to_csv(csv_dir / "optuna_selected_confusion_matrix.csv")

    comparison = pd.DataFrame(
        [
            {
                "model": "flat_gower_knn_baseline",
                "accuracy_mean": flat_summary.iloc[0].get("accuracy_mean", np.nan),
                "accuracy_std": flat_summary.iloc[0].get("accuracy_std", np.nan),
                "macro_f1_mean": flat_summary.iloc[0].get("macro_f1_mean", np.nan),
                "macro_f1_std": flat_summary.iloc[0].get("macro_f1_std", np.nan),
                "balanced_accuracy_mean": flat_summary.iloc[0].get(
                    "balanced_accuracy_mean", np.nan
                ),
                "balanced_accuracy_std": flat_summary.iloc[0].get(
                    "balanced_accuracy_std", np.nan
                ),
            },
            {
                "model": "optuna_optimized_weighted_knn_ensemble",
                "accuracy_mean": selected.get("accuracy_mean", np.nan),
                "accuracy_std": selected.get("accuracy_std", np.nan),
                "macro_f1_mean": selected.get("macro_f1_mean", np.nan),
                "macro_f1_std": selected.get("macro_f1_std", np.nan),
                "balanced_accuracy_mean": selected.get("balanced_accuracy_mean", np.nan),
                "balanced_accuracy_std": selected.get("balanced_accuracy_std", np.nan),
            },
        ]
    )
    comparison.to_csv(csv_dir / "flat_vs_optuna_comparison.csv", index=False)

    model_config = {
        "workflow": "optimized_knn_tafel_regime",
        "data": str(args.data),
        "target_col": prepared.target_col,
        "regime_scheme": "merged_low_3class",
        "high_slope_anchor_mV_dec": HIGH_SLOPE_THRESHOLD,
        "high_slope_boundary_tolerance_mV_dec": HIGH_SLOPE_BOUNDARY_TOLERANCE,
        "high_slope_assignment_rule": (
            f"anchor4 high class if b > {HIGH_SLOPE_ASSIGNMENT_THRESHOLD:g} mV dec^-1; "
            f"{HIGH_SLOPE_THRESHOLD:g} < b <= {HIGH_SLOPE_ASSIGNMENT_THRESHOLD:g} remains 120_like"
        ),
        "high_slope_assignment_threshold_mV_dec": HIGH_SLOPE_ASSIGNMENT_THRESHOLD,
        "descriptor_variant": "ink_catalyst_with_optional_min_protocol_electrolyte",
        "baseline_model": "flat_equal_weight_gower_knn",
        "baseline_feature_subset": DEFAULT_BASELINE_FEATURE_SUBSET,
        "baseline_feature_cols": baseline_features,
        "primary_model": "optuna_optimized_weighted_knn_ensemble",
        "main_model_selection_source": (
            "fixed_previous_optuna_parameters"
            if args.use_fixed_main_model
            else "optuna_search"
        ),
        "use_fixed_main_model": bool(args.use_fixed_main_model),
        "selected_candidate_id": selected["candidate_id"],
        "selected_feature_subset": selected_feature_subset,
        "selected_feature_cols": selected_feature_cols,
        "selected_engineered_features": selected_engineered_features[
            "feature"
        ].astype(str).tolist()
        if not selected_engineered_features.empty
        else [],
        "selected_ensemble_members": selected_members,
        "selected_ensemble_member_weights": selected_weights or "equal",
        "selected_ensemble_threshold_mode": selected["ensemble_threshold_mode"],
        "mainline_control_model": {
            "feature_subset": MAINLINE_FEATURE_SUBSET,
            "selected_members": MAINLINE_SELECTED_MEMBERS,
            "threshold_mode": MAINLINE_THRESHOLD_MODE,
            "accuracy_mean": float(mainline_summary.iloc[0].get("accuracy_mean", np.nan)),
            "macro_f1_mean": float(mainline_summary.iloc[0].get("macro_f1_mean", np.nan)),
            "balanced_accuracy_mean": float(
                mainline_summary.iloc[0].get("balanced_accuracy_mean", np.nan)
            ),
            f"{HIGH_FOCUS_CLASS}_recall_mean": float(
                mainline_summary.iloc[0].get(f"{HIGH_FOCUS_CLASS}_recall_mean", np.nan)
            ),
        },
        "high_gt120_secondary_model": (
            {
                "enabled": True,
                "feature_subset": str(high_gt120_selected.iloc[0].get("feature_subset")),
                "candidate_id": str(high_gt120_selected.iloc[0].get("candidate_id")),
                "accuracy_mean": float(high_gt120_selected.iloc[0].get("accuracy_mean", np.nan)),
                "macro_f1_mean": float(high_gt120_selected.iloc[0].get("macro_f1_mean", np.nan)),
                "balanced_accuracy_mean": float(
                    high_gt120_selected.iloc[0].get("balanced_accuracy_mean", np.nan)
                ),
                f"{HIGH_FOCUS_CLASS}_recall_mean": float(
                    high_gt120_selected.iloc[0].get(
                        f"{HIGH_FOCUS_CLASS}_recall_mean", np.nan
                    )
                ),
                f"{HIGH_FOCUS_CLASS}_f1_mean": float(
                    high_gt120_selected.iloc[0].get(f"{HIGH_FOCUS_CLASS}_f1_mean", np.nan)
                ),
                "recall_min": args.high_gt120_recall_min,
                "accuracy_drop_max": args.high_gt120_accuracy_drop_max,
                "threshold_grid": high_gt120_threshold_grid,
                "feature_subset_pool": high_gt120_feature_subsets,
            }
            if not high_gt120_selected.empty
            else {"enabled": False}
        ),
        "distance_tuning_without_new_features": (
            {
                "enabled": True,
                "trials": args.distance_tuning_trials,
                "feature_subset": str(distance_tuning_selected.iloc[0].get("feature_subset")),
                "candidate_id": str(distance_tuning_selected.iloc[0].get("candidate_id")),
                "categorical_distance_mode": str(
                    distance_tuning_selected.iloc[0].get("categorical_distance_mode")
                ),
                "distance_group_weights": str(
                    distance_tuning_selected.iloc[0].get("distance_group_weights")
                ),
                "ensemble_member_weights": str(
                    distance_tuning_selected.iloc[0].get("ensemble_member_weights")
                ),
                "threshold_mode": str(
                    distance_tuning_selected.iloc[0].get("ensemble_threshold_mode")
                ),
                "accuracy_mean": float(
                    distance_tuning_selected.iloc[0].get("accuracy_mean", np.nan)
                ),
                "accuracy_delta_vs_current_best": float(
                    distance_tuning_selected.iloc[0].get(
                        "accuracy_delta_vs_current_best", np.nan
                    )
                ),
                "distance_tuning_constraints_met": bool(
                    distance_tuning_selected.iloc[0].get(
                        "distance_tuning_constraints_met", False
                    )
                ),
                "recommended_replacement": bool(
                    distance_tuning_selected.iloc[0].get("recommended_replacement", False)
                ),
            }
            if not distance_tuning_selected.empty
            else {"enabled": False}
        ),
        "labels": prepared.labels,
        "outer_folds": args.outer_folds,
        "outer_repeats": args.outer_repeats,
        "optuna_trials": args.optuna_trials,
        "k_selection_metric": DEFAULT_K_SELECTION_METRIC,
        "high_recall_min": args.high_recall_min,
        "confidence_thresholds": confidence_thresholds,
        "permutation_repeats": args.permutation_repeats,
        "permutation_importance_metric": "baseline_macro_f1 - permuted_macro_f1",
        "ale_top_n": args.ale_top_n,
        "ale_bins": args.ale_bins,
        "ale_features": (
            ale_selected_features["feature"].astype(str).tolist()
            if not ale_selected_features.empty
            else []
        ),
        "neighbor_heatmap_max_queries": args.neighbor_heatmap_max_queries,
        "neighbor_explanation_k": args.neighbor_explanation_k,
        "random_seed": args.random_seed,
        "main_metric": "accuracy",
        "main_metric_source": (
            "Fixed previous Optuna-selected parameters repeated-CV accuracy"
            if args.use_fixed_main_model
            else "Optuna tuning-loop repeated-CV accuracy"
        ),
    }
    (run_dir / "model_config.json").write_text(
        json.dumps(model_config, indent=2), encoding="utf-8"
    )

    write_summary_report(
        run_dir,
        args.data,
        prepared.target_col,
        prepared.base_feature_cols,
        prepared.labels,
        flat_summary,
        optuna_selected,
        optuna_selected_scores,
        optuna_selected_predictions,
        optuna_report,
        optuna_cm,
        ale_selected_features,
        feature_subset_summary,
        engineered_feature_summary,
        selected_engineered_features,
        mainline_summary,
        mainline_vs_selected,
        high_gt120_selected,
        main_vs_high_gt120,
        high_confidence_comparison,
        distance_tuning_selected,
        distance_tuning_vs_current_best,
    )

    print(
        textwrap.dedent(
            f"""
            Run directory: {run_dir}
            Main model: Optuna-optimized weighted KNN ensemble
            Selected candidate: {selected['candidate_id']}
            Main accuracy: {float(selected['accuracy_mean']):.4f} +/- {float(selected['accuracy_std']):.4f}
            Main macro-F1: {float(selected['macro_f1_mean']):.4f} +/- {float(selected['macro_f1_std']):.4f}
            High_gt120 recall: {float(selected.get('high_gt120_recall_mean', float('nan'))):.4f}
            High_gt120 recall constraint: {float(args.high_recall_min):.2f}
            Flat baseline accuracy: {float(flat_summary.iloc[0]['accuracy_mean']):.4f} +/- {float(flat_summary.iloc[0]['accuracy_std']):.4f}
            Flat baseline macro-F1: {float(flat_summary.iloc[0]['macro_f1_mean']):.4f}
            CSV directory: {csv_dir}
            """
        ).strip()
    )


if __name__ == "__main__":
    main()
