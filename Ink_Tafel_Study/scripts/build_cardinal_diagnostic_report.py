#!/usr/bin/env python3
"""Build the canonical Data Analytics artifact for the cardinal diagnostic."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


GENERATED_AT = "2026-07-24T00:00:00+09:00"
TITLE = "四分类标签、准确率与特征画像审计"
CLASS_ORDER = [
    "low 30/40-like",
    "60-like",
    "120-like",
    "off-cardinal",
]
CLASS_DISPLAY = {
    "low_30_40_like": "low 30/40-like",
    "60_like": "60-like",
    "120_like": "120-like",
    "off_cardinal": "off-cardinal",
}


def _records(frame: pd.DataFrame) -> list[dict[str, object]]:
    """Return JSON-safe records with NaN represented as null."""

    return json.loads(frame.to_json(orient="records", force_ascii=False))


def _source(
    source_id: str,
    label: str,
    path: str,
    description: str,
) -> dict[str, object]:
    if path.endswith(".csv"):
        sql = f"SELECT * FROM read_csv_auto('{path}')"
    elif path.endswith(".json"):
        sql = f"SELECT * FROM read_json_auto('{path}')"
    else:
        sql = None
    source: dict[str, object] = {
        "id": source_id,
        "label": label,
        "path": path,
    }
    if sql is not None:
        source["query"] = {
            "id": f"{source_id}-20260724",
            "engine": "duckdb",
            "language": "sql",
            "sql": sql,
            "description": description,
            "executed_at": GENERATED_AT,
            "tables_used": [path],
            "filters": [
                "population: all 97 records",
                "primary labels: linear ±20% classic bands unless noted",
            ],
        }
    return source


def _metric_card(
    card_id: str,
    metric_id: str,
    label: str,
    description: str,
    *,
    format_name: str,
) -> dict[str, object]:
    return {
        "id": card_id,
        "dataset": "headline_metrics",
        "sourceId": "source_qa",
        "filter": {"metric_id": metric_id},
        "description": description,
        "metrics": [
            {
                "label": label,
                "field": "value",
                "format": format_name,
            }
        ],
    }


def build(diagnostic_dir: Path, output_path: Path) -> None:
    tables = diagnostic_dir / "tables"
    qa = json.loads((diagnostic_dir / "qa_summary.json").read_text())
    task = pd.read_csv(tables / "task_redefinition_accuracy_audit.csv")
    label_summary = pd.read_csv(tables / "label_summary.csv")
    record_audit = pd.read_csv(tables / "record_hard_label_audit.csv")
    feature_chart = pd.read_csv(tables / "feature_profile_chart_data.csv")
    numeric_profiles = pd.read_csv(
        tables / "numeric_soft_weighted_feature_profiles.csv"
    )
    historical = pd.read_csv(tables / "historical_accuracy_summary.csv")
    diagnostic_base = (
        "RESULTS/04_WORKBOOKS/" + diagnostic_dir.name + "/"
    )

    def task_value(scenario: str, field: str) -> float:
        return float(
            task.loc[task["scenario"].eq(scenario), field].iloc[0]
        )

    valid_modal_accuracy = task_value(
        "Registered four-class context model", "hard_accuracy"
    )
    valid_expected_accuracy = task_value(
        "Registered four-class context model",
        "posterior_expected_accuracy",
    )
    oracle_expected_accuracy = float(
        qa["width_20_oracle_posterior_expected_accuracy"]
    )
    binary_majority_accuracy = task_value(
        "Binary always-cardinal baseline", "hard_accuracy"
    )
    binary_expected_accuracy = task_value(
        "Binary always-cardinal baseline",
        "posterior_expected_accuracy",
    )
    merged_majority_accuracy = task_value(
        "Incoherent three-class majority baseline", "hard_accuracy"
    )
    median_leakage_accuracy = task_value(
        "Target median threshold rule", "hard_accuracy"
    )
    random_split_maximum = task_value(
        "Best of 2,000 random record splits", "hard_accuracy"
    )
    target_confident_count = int(
        qa["width_20_pmax_at_least_0_8_count"]
    )
    target_below_half_count = int(
        qa["width_20_pmax_below_0_5_count"]
    )
    width_stable_count = int(
        qa["records_modal_stable_across_all_widths"]
    )
    same_draw_class_probability = float(
        qa["width_20_independent_draw_same_class_probability"]
    )
    replicate_agreement = float(
        qa["mean_selection_replicate_modal_agreement_fraction"]
    )

    def profile_share(indicator: str, class_name: str) -> float:
        return float(
            feature_chart.loc[
                feature_chart["profile_indicator"].eq(indicator)
                & feature_chart["class_name"].eq(class_name),
                "within_class_share",
            ].iloc[0]
        )

    ir_indicator = next(
        value
        for value in feature_chart["profile_indicator"].astype(str).unique()
        if value.startswith("iR ")
    )
    ir_120_share = profile_share(ir_indicator, "120_like")
    conductive_off_share = profile_share(
        "Conductive agent present", "off_cardinal"
    )
    ir_low_share = profile_share("IrO2+Ir share", "low_30_40_like")
    ir_60_share = profile_share("IrO2+Ir share", "60_like")
    historical_maximum = float(
        historical["maximum_record_aggregated_value"].max()
    )

    headline_metrics = pd.DataFrame(
        [
            {
                "metric_id": "valid_modal_accuracy",
                "value": float(
                    valid_modal_accuracy
                ),
            },
            {
                "metric_id": "oracle_expected_accuracy",
                "value": float(
                    oracle_expected_accuracy
                ),
            },
            {
                "metric_id": "high_confidence_records",
                "value": int(
                    target_confident_count
                ),
            },
            {
                "metric_id": "width_stable_records",
                "value": int(
                    width_stable_count
                ),
            },
        ]
    )

    route_labels = {
        "Registered four-class context model": "有效四分类 context",
        "Four-class posterior oracle ceiling": "四分类后验 oracle",
        "Binary always-cardinal baseline": "二分类多数基线",
        "Incoherent three-class majority baseline": "事后三分类多数基线",
        "Target-posterior argmax as a predictor": "q 直接泄漏",
        "Target median threshold rule": "目标中位数泄漏",
        "Target-confidence subset, always off": "筛 pmax≥0.8 后多数基线",
        "Best of 2,000 random record splits": "随机拆分择优",
    }
    route_groups = {
        "valid_primary": "正式原任务",
        "uncertainty_ceiling": "不确定性上限",
        "changed_endpoint": "改任务/改样本",
        "post_hoc_label_merge": "改任务/改样本",
        "target_dependent_filter": "改任务/改样本",
        "direct_target_leakage": "泄漏/挑拆分",
        "target_leakage": "泄漏/挑拆分",
        "group_leakage_and_split_cherry_pick": "泄漏/挑拆分",
    }
    plotted_scenarios = list(route_labels)
    accuracy_routes = task.loc[
        task["scenario"].isin(plotted_scenarios)
    ].copy()
    accuracy_routes["route_label"] = accuracy_routes["scenario"].map(
        route_labels
    )
    accuracy_routes["route_group"] = accuracy_routes["route_type"].map(
        route_groups
    )
    accuracy_routes["reported_accuracy"] = accuracy_routes[
        "hard_accuracy"
    ].where(
        accuracy_routes["hard_accuracy"].notna(),
        accuracy_routes["posterior_expected_accuracy"],
    )
    accuracy_routes["metric_basis"] = np.where(
        accuracy_routes["scenario"].eq(
            "Four-class posterior oracle ceiling"
        ),
        "posterior-expected ceiling",
        "hard accuracy",
    )
    accuracy_routes["coverage_percent"] = (
        accuracy_routes["coverage_fraction"] * 100
    )
    accuracy_routes = accuracy_routes.loc[
        :,
        [
            "route_label",
            "route_group",
            "reported_accuracy",
            "metric_basis",
            "coverage_fraction",
            "coverage_percent",
            "interpretation",
        ],
    ]

    class_composition = label_summary.loc[
        label_summary["width_percent"].eq(20)
    ].copy()
    modal_rows = class_composition.loc[
        :,
        ["class_name", "class_display", "modal_record_count"],
    ].rename(columns={"modal_record_count": "value"})
    modal_rows["measure"] = "modal record count"
    mass_rows = class_composition.loc[
        :,
        ["class_name", "class_display", "effective_posterior_mass"],
    ].rename(columns={"effective_posterior_mass": "value"})
    mass_rows["measure"] = "effective posterior mass"
    class_composition_long = pd.concat(
        [modal_rows, mass_rows], ignore_index=True
    )

    width_counts = label_summary.loc[
        :,
        [
            "width_percent",
            "class_name",
            "class_display",
            "modal_record_count",
            "effective_posterior_mass",
        ],
    ].copy()
    width_counts["width_display"] = (
        "±" + width_counts["width_percent"].astype(int).astype(str) + "%"
    )

    record_view = record_audit.loc[
        :,
        [
            "record_id",
            "curve_id",
            "hierarchical_modal_label",
            "hierarchical_max_probability",
            "confidence_bin",
            "q_low_30_40_like",
            "q_60_like",
            "q_120_like",
            "q_off_cardinal",
            "target_value_mV_dec",
            "target_interval_low_mV_dec",
            "target_interval_high_mV_dec",
            "modal_label_stable_all_widths",
            "replicate_modal_agreement_fraction",
            "context_oof_predicted_label",
            "context_oof_hard_correct",
            "quantization_aware_fallback_used",
        ],
    ].copy()
    record_view["hard_label"] = record_view[
        "hierarchical_modal_label"
    ].map(CLASS_DISPLAY)
    record_view["context_prediction"] = record_view[
        "context_oof_predicted_label"
    ].map(CLASS_DISPLAY)
    record_view["target_interval_mV_dec"] = (
        record_view["target_interval_low_mV_dec"].map(
            lambda value: f"{value:.1f}"
        )
        + "–"
        + record_view["target_interval_high_mV_dec"].map(
            lambda value: f"{value:.1f}"
        )
    )
    record_view["width_stable"] = np.where(
        record_view["modal_label_stable_all_widths"],
        "是",
        "否",
    )
    record_view["context_correct"] = np.where(
        record_view["context_oof_hard_correct"],
        "是",
        "否",
    )
    record_view["fallback"] = np.where(
        record_view["quantization_aware_fallback_used"],
        "是",
        "否",
    )
    record_view = record_view.loc[
        :,
        [
            "record_id",
            "curve_id",
            "hard_label",
            "hierarchical_max_probability",
            "confidence_bin",
            "q_low_30_40_like",
            "q_60_like",
            "q_120_like",
            "q_off_cardinal",
            "target_value_mV_dec",
            "target_interval_mV_dec",
            "width_stable",
            "replicate_modal_agreement_fraction",
            "context_prediction",
            "context_correct",
            "fallback",
        ],
    ]

    numeric_profile_view = numeric_profiles.loc[
        :,
        [
            "feature_display",
            "unit",
            "feature_role",
            "class_name",
            "class_display",
            "weighted_q25",
            "weighted_median",
            "weighted_q75",
            "weighted_observed_coverage",
        ],
    ].copy()

    task_view = task.copy()
    task_view["hard_accuracy_display"] = task_view["hard_accuracy"]
    task_view["posterior_expected_accuracy_display"] = task_view[
        "posterior_expected_accuracy"
    ]
    task_view["coverage_display"] = task_view["coverage_fraction"]
    task_view["reaches_0_70_display"] = np.where(
        task_view["reaches_0_70"], "是", "否"
    )

    sources = [
        _source(
            "source_qa",
            "诊断 QA 摘要",
            (
                diagnostic_base + "qa_summary.json"
            ),
            (
                "从正式后验 draws、宽度标签表和现有 OOF 预测重算的 "
                "all-97 标签质量与一致性摘要。"
            ),
        ),
        _source(
            "source_task_audit",
            "准确率路线审计",
            (
                diagnostic_base
                + "tables/task_redefinition_accuracy_audit.csv"
            ),
            (
                "并列记录正式原任务、标签合并、筛样、目标泄漏和随机 "
                "拆分择优所产生的不同准确率口径。"
            ),
        ),
        _source(
            "source_label_summary",
            "后验标签汇总",
            (
                diagnostic_base + "tables/label_summary.csv"
            ),
            "按 ±15%、±20%、±25% 宽度汇总 modal 计数与后验有效质量。",
        ),
        _source(
            "source_record_audit",
            "97 条记录 hard-label 审计",
            (
                diagnostic_base + "tables/record_hard_label_audit.csv"
            ),
            (
                "每条记录的四类后验概率、posterior argmax hard label、"
                "置信度、宽度稳定性与已有 context OOF 预测。"
            ),
        ),
        _source(
            "source_feature_chart",
            "类别软权重特征画像",
            (
                diagnostic_base + "tables/feature_profile_chart_data.csv"
            ),
            (
                "以 q_ik 为权重计算各类别内的描述性分类特征占比；"
                "不是因果或预测效应估计。"
            ),
        ),
        _source(
            "source_numeric_profiles",
            "数值特征软权重分布",
            (
                diagnostic_base
                + "tables/numeric_soft_weighted_feature_profiles.csv"
            ),
            (
                "以 q_ik 为权重计算原始物理单位下的类别内 Q25、"
                "中位数和 Q75，不作描述性插补。"
            ),
        ),
        _source(
            "source_historical",
            "历史聚合准确率审计",
            (
                diagnostic_base + "tables/historical_accuracy_summary.csv"
            ),
            (
                "核对正式和历史分类产物中的记录聚合表现，排除单折、"
                "子集和不同标签宽度数字的混用。"
            ),
        ),
        _source(
            "source_script",
            "诊断生成脚本",
            (
                "Ink_Tafel_Study/scripts/"
                "build_cardinal_accuracy_diagnostic.py"
            ),
            (
                "重算标签、生成软权重画像并执行 2,000 次随机拆分"
                "连接组泄漏正对照。"
            ),
        ),
    ]

    manifest = {
        "version": 1,
        "surface": "report",
        "title": TITLE,
        "description": (
            "全 97 条记录的 hard-label 质量、准确率膨胀路径和软权重"
            "类别特征画像。"
        ),
        "generatedAt": GENERATED_AT,
        "sources": sources,
        "cards": [
            _metric_card(
                "card_valid_accuracy",
                "valid_modal_accuracy",
                "正式四分类 modal accuracy",
                "全 97、连接组 OOF 的 context_core 描述性 hard accuracy。",
                format_name="percent",
            ),
            _metric_card(
                "card_oracle",
                "oracle_expected_accuracy",
                "四分类后验 expected oracle",
                "已知每条后验向量时的最佳类别决策期望准确率。",
                format_name="percent",
            ),
            _metric_card(
                "card_high_confidence",
                "high_confidence_records",
                "pmax ≥ 0.8 的记录数",
                "四类后验中最大概率至少 0.8。",
                format_name="number",
            ),
            _metric_card(
                "card_width_stable",
                "width_stable_records",
                "三种宽度 hard label 均稳定",
                "posterior modal label 在 ±15%、±20%、±25% 完全一致。",
                format_name="number",
            ),
        ],
        "charts": [
            {
                "id": "chart_accuracy_routes",
                "title": "不同路线报告出的准确率",
                "subtitle": (
                    "达到 0.7 的路线均改变了任务、样本或使用了泄漏；"
                    "各条口径不能互换。"
                ),
                "type": "bar",
                "dataset": "accuracy_routes",
                "sourceId": "source_task_audit",
                "valueFormat": "percent",
                "encodings": {
                    "x": {
                        "field": "route_label",
                        "type": "nominal",
                        "label": "路线",
                    },
                    "y": {
                        "field": "reported_accuracy",
                        "type": "quantitative",
                        "label": "报告准确率",
                    },
                    "color": {
                        "field": "route_group",
                        "type": "nominal",
                        "label": "证据类型",
                    },
                    "tooltip": [
                        {
                            "field": "metric_basis",
                            "type": "nominal",
                            "label": "口径",
                        },
                        {
                            "field": "coverage_fraction",
                            "type": "quantitative",
                            "label": "覆盖率",
                            "format": "percent",
                        },
                    ],
                },
            },
            {
                "id": "chart_class_composition",
                "title": "±20% 四类标签构成",
                "subtitle": (
                    "Modal record 数与后验有效质量不同，hard label 会"
                    "隐藏类别不确定性。"
                ),
                "type": "bar",
                "dataset": "class_composition",
                "sourceId": "source_label_summary",
                "valueFormat": "number",
                "encodings": {
                    "x": {
                        "field": "class_display",
                        "type": "nominal",
                        "label": "类别",
                    },
                    "y": {
                        "field": "value",
                        "type": "quantitative",
                        "label": "记录数或有效质量",
                    },
                    "color": {
                        "field": "measure",
                        "type": "nominal",
                        "label": "统计量",
                    },
                },
            },
            {
                "id": "chart_width_counts",
                "title": "标签宽度敏感性",
                "subtitle": (
                    "放宽经典邻域后 off-cardinal 大量转入 60-like 或 "
                    f"120-like；只有 {width_stable_count}/97 三种宽度"
                    "完全稳定。"
                ),
                "type": "bar",
                "dataset": "width_counts",
                "sourceId": "source_label_summary",
                "valueFormat": "number",
                "encodings": {
                    "x": {
                        "field": "class_display",
                        "type": "nominal",
                        "label": "类别",
                    },
                    "y": {
                        "field": "modal_record_count",
                        "type": "quantitative",
                        "label": "Modal record 数",
                    },
                    "color": {
                        "field": "width_display",
                        "type": "nominal",
                        "label": "经典带宽",
                    },
                },
            },
            {
                "id": "chart_feature_profiles",
                "title": "后验软权重类别画像",
                "subtitle": (
                    "显示类别构成差异，不代表可迁移预测能力；四类都以"
                    "碱性记录为主。"
                ),
                "type": "bar",
                "dataset": "feature_profiles",
                "sourceId": "source_feature_chart",
                "valueFormat": "percent",
                "encodings": {
                    "x": {
                        "field": "profile_indicator",
                        "type": "nominal",
                        "label": "画像指标",
                    },
                    "y": {
                        "field": "within_class_share",
                        "type": "quantitative",
                        "label": "类别内后验加权占比",
                    },
                    "color": {
                        "field": "class_display",
                        "type": "nominal",
                        "label": "类别",
                    },
                },
            },
        ],
        "tables": [
            {
                "id": "table_task_audit",
                "title": "准确率路线明细",
                "subtitle": (
                    "同一行内的数值可解释；不同行可能对应不同任务、"
                    "覆盖率或指标口径。"
                ),
                "dataset": "task_audit",
                "sourceId": "source_task_audit",
                "defaultSort": {
                    "field": "hard_accuracy_display",
                    "direction": "desc",
                },
                "columns": [
                    {
                        "field": "scenario",
                        "label": "路线",
                        "type": "text",
                    },
                    {
                        "field": "route_type",
                        "label": "类型",
                        "type": "text",
                    },
                    {
                        "field": "hard_accuracy_display",
                        "label": "Hard accuracy",
                        "format": "percent",
                    },
                    {
                        "field": "posterior_expected_accuracy_display",
                        "label": "Posterior-expected accuracy",
                        "format": "percent",
                    },
                    {
                        "field": "coverage_display",
                        "label": "覆盖率",
                        "format": "percent",
                    },
                    {
                        "field": "reaches_0_70_display",
                        "label": "≥0.7",
                        "type": "text",
                    },
                    {
                        "field": "interpretation",
                        "label": "解释",
                        "type": "text",
                    },
                ],
            },
            {
                "id": "table_record_audit",
                "title": "97 条记录的 posterior-modal hard label",
                "subtitle": (
                    "Hard label 与 q、pmax、区间和宽度稳定性同时展示。"
                ),
                "dataset": "record_audit",
                "sourceId": "source_record_audit",
                "defaultSort": {
                    "field": "record_id",
                    "direction": "asc",
                },
                "columns": [
                    {
                        "field": "record_id",
                        "label": "Record",
                        "format": "number",
                    },
                    {
                        "field": "curve_id",
                        "label": "Curve",
                        "type": "text",
                    },
                    {
                        "field": "hard_label",
                        "label": "Hard label",
                        "type": "text",
                    },
                    {
                        "field": "hierarchical_max_probability",
                        "label": "pmax",
                        "format": "percent",
                    },
                    {
                        "field": "confidence_bin",
                        "label": "置信度档",
                        "type": "text",
                    },
                    {
                        "field": "q_low_30_40_like",
                        "label": "q low",
                        "format": "percent",
                    },
                    {
                        "field": "q_60_like",
                        "label": "q 60",
                        "format": "percent",
                    },
                    {
                        "field": "q_120_like",
                        "label": "q 120",
                        "format": "percent",
                    },
                    {
                        "field": "q_off_cardinal",
                        "label": "q off",
                        "format": "percent",
                    },
                    {
                        "field": "target_value_mV_dec",
                        "label": "Target median",
                        "format": "number",
                        "unit": "mV dec-1",
                    },
                    {
                        "field": "target_interval_mV_dec",
                        "label": "95% interval",
                        "type": "text",
                    },
                    {
                        "field": "width_stable",
                        "label": "宽度稳定",
                        "type": "text",
                    },
                    {
                        "field": "replicate_modal_agreement_fraction",
                        "label": "选择重复一致率",
                        "format": "percent",
                    },
                    {
                        "field": "context_prediction",
                        "label": "Context OOF",
                        "type": "text",
                    },
                    {
                        "field": "context_correct",
                        "label": "Hard 命中",
                        "type": "text",
                    },
                    {
                        "field": "fallback",
                        "label": "PAVA fallback",
                        "type": "text",
                    },
                ],
            },
            {
                "id": "table_numeric_profiles",
                "title": "数值特征的后验软权重分布",
                "subtitle": (
                    "原始物理单位下的 Q25 / 中位数 / Q75；描述阶段不"
                    "插补缺失值。"
                ),
                "dataset": "numeric_profiles",
                "sourceId": "source_numeric_profiles",
                "defaultSort": {
                    "field": "feature_display",
                    "direction": "asc",
                },
                "columns": [
                    {
                        "field": "feature_display",
                        "label": "特征",
                        "type": "text",
                    },
                    {
                        "field": "class_display",
                        "label": "类别",
                        "type": "text",
                    },
                    {
                        "field": "weighted_q25",
                        "label": "Q25",
                        "format": "number",
                    },
                    {
                        "field": "weighted_median",
                        "label": "加权中位数",
                        "format": "number",
                    },
                    {
                        "field": "weighted_q75",
                        "label": "Q75",
                        "format": "number",
                    },
                    {
                        "field": "unit",
                        "label": "单位",
                        "type": "text",
                    },
                    {
                        "field": "weighted_observed_coverage",
                        "label": "观测覆盖率",
                        "format": "percent",
                    },
                    {
                        "field": "feature_role",
                        "label": "注册角色",
                        "type": "text",
                    },
                ],
            },
            {
                "id": "table_historical",
                "title": "历史记录聚合分类结果",
                "subtitle": (
                    "历史单折曾出现 ≥0.7，但相应记录聚合结果均远低于"
                    " 0.7。"
                ),
                "dataset": "historical_accuracy",
                "sourceId": "source_historical",
                "defaultSort": {
                    "field": "maximum_record_aggregated_value",
                    "direction": "desc",
                },
                "columns": [
                    {
                        "field": "analysis",
                        "label": "分析",
                        "type": "text",
                    },
                    {
                        "field": "population_records",
                        "label": "N",
                        "format": "number",
                    },
                    {
                        "field": "metric",
                        "label": "指标",
                        "type": "text",
                    },
                    {
                        "field": "maximum_record_aggregated_value",
                        "label": "最高聚合值",
                        "format": "percent",
                    },
                    {
                        "field": "reason",
                        "label": "不可替代正式结果的原因",
                        "type": "text",
                    },
                ],
            },
        ],
        "blocks": [
            {
                "id": "title",
                "type": "markdown",
                "body": f"# {TITLE}",
            },
            {
                "id": "technical_summary",
                "type": "markdown",
                "body": (
                    "## 技术结论\n\n"
                    "**原四分类任务没有可信的 0.7 路径。** 正式 "
                    f"context_core 的全覆盖 modal accuracy 为 "
                    f"{valid_modal_accuracy:.1%}，posterior-expected hard "
                    f"accuracy 为 {valid_expected_accuracy:.1%}；即使知道"
                    "每条记录的完整后验，四分类 expected oracle 也只有 "
                    f"{oracle_expected_accuracy:.1%}。\n\n"
                    "可以制造超过 0.7 的数字：二分类多数基线为 "
                    f"{binary_majority_accuracy:.1%}，"
                    "目标概率直接泄漏为 100%，目标中位数阈值映射为 "
                    f"{median_leakage_accuracy:.1%}，挑选随机拆分可到 "
                    f"{random_split_maximum:.1%}。这些数字分别来自"
                    "改任务、泄漏或挑拆分，不能解释为配方特征有 0.7 的"
                    "连接组外预测能力。"
                ),
            },
            {
                "id": "headline_metrics",
                "type": "metric-strip",
                "cardIds": [
                    "card_valid_accuracy",
                    "card_oracle",
                    "card_high_confidence",
                    "card_width_stable",
                ],
            },
            {
                "id": "accuracy_routes_narrative",
                "type": "markdown",
                "sourceId": "source_task_audit",
                "body": (
                    "## 0.7 是怎样被制造出来的\n\n"
                    "下图把正式原任务与正对照放在一起。**只有 "
                    f"{valid_modal_accuracy:.1%} 的正式四分类 context "
                    "行是原问题的模型表现。** 二分类 "
                    f"{binary_majority_accuracy:.1%} 不需要任何 feature；"
                    f"三分类 {merged_majority_accuracy:.1%} 把 "
                    "60-like 与 off-cardinal 事后合并；筛 `pmax≥0.8` "
                    f"只保留 {target_confident_count}/97；随机拆分的 "
                    f"{random_split_maximum:.1%} 是 2,000 个小测试集"
                    "中挑出的最大值。图用于识别膨胀路径，柱高之间不能"
                    "当作同一 estimand 比较。"
                ),
            },
            {
                "id": "accuracy_routes_chart",
                "type": "chart",
                "chartId": "chart_accuracy_routes",
            },
            {
                "id": "accuracy_routes_table",
                "type": "table",
                "tableId": "table_task_audit",
            },
            {
                "id": "label_quality_narrative",
                "type": "markdown",
                "sourceId": "source_qa",
                "body": (
                    "## Hard label 存在，但不是独立真值\n\n"
                    "如果必须给每条记录一个标签，等代价 0–1 损失下应"
                    "使用四类 posterior argmax。±20% 下计数为 "
                    "12 / 43 / 16 / 26；但只有 "
                    f"{target_confident_count}/97 的 `pmax≥0.8`，"
                    f"{target_below_half_count}/97 连 0.5 都不到。两次"
                    "独立后验 draw 落入同一类的平均概率只有 "
                    f"{same_draw_class_probability:.1%}。因此 hard label "
                    "是后验的"
                    "压缩决策，不是额外测得的 ground truth。"
                ),
            },
            {
                "id": "class_composition_chart",
                "type": "chart",
                "chartId": "chart_class_composition",
            },
            {
                "id": "width_stability_narrative",
                "type": "markdown",
                "sourceId": "source_qa",
                "body": (
                    "## 主要不稳定来自经典带宽与 off 边界\n\n"
                    "后验概率从 776,000 个 draws 重算，与冻结标签表的"
                    "最大绝对差为 1.0e-16，没有发现标签实现错误。"
                    f"不过只有 {width_stable_count}/97 的 "
                    "posterior-modal label 在 "
                    "±15%、±20%、±25% 三种宽度完全一致；多数变化是"
                    " off 与 60/120 之间切换。选择扰动重复的 modal "
                    "与 pooled modal 平均一致率为 "
                    f"{replicate_agreement:.1%}，说明“获胜"
                    "类别可复现”与“后验质量集中”是两件事。"
                ),
            },
            {
                "id": "width_counts_chart",
                "type": "chart",
                "chartId": "chart_width_counts",
            },
            {
                "id": "record_table_narrative",
                "type": "markdown",
                "body": (
                    "## 97 条记录的标签明细\n\n"
                    "下表给出每条记录的 hard label、四个 q、pmax、"
                    "目标中位数/区间、宽度稳定性及已有 context OOF "
                    "预测。`pmax<0.5` 应标记为 ambiguous；不要只导出"
                    " hard label 后丢弃 q。"
                ),
            },
            {
                "id": "record_table",
                "type": "table",
                "tableId": "table_record_audit",
            },
            {
                "id": "feature_profile_narrative",
                "type": "markdown",
                "body": (
                    "## 各标签下的共同特征：只能作组间画像\n\n"
                    "这里不用 hard label 分组，而让每条记录按四个 q "
                    "分数贡献。按本次修订，120-like 的 iR 未补偿占比为 "
                    f"{ir_120_share:.1%}，off-cardinal 的导电剂存在占比"
                    f"为 {conductive_off_share:.1%}，low/60 的 IrO2+Ir "
                    f"占比分别为 {ir_low_share:.1%}/{ir_60_share:.1%}。"
                    "同时四类都以碱性记录为主。**这些是描述性构成，不"
                    "是验证通过的预测特征。**"
                ),
            },
            {
                "id": "feature_profile_chart",
                "type": "chart",
                "chartId": "chart_feature_profiles",
            },
            {
                "id": "numeric_profile_narrative",
                "type": "markdown",
                "sourceId": "source_numeric_profiles",
                "body": (
                    "## 连续特征分布大量重叠\n\n"
                    "原始单位下的软权重中位数非常接近：催化剂浓度约 "
                    "4.88–5.00 mg mL⁻¹，ionomer/solvent ratio 约 "
                    "0.025–0.0417，viscosity proxy 约 1.84–1.86 "
                    "mPa s。下表保留 Q25–Q75 与覆盖率，避免把一个"
                    "中位数差异解释成可泛化规律。"
                ),
            },
            {
                "id": "numeric_profile_table",
                "type": "table",
                "tableId": "table_numeric_profiles",
            },
            {
                "id": "scope_methods",
                "type": "markdown",
                "body": (
                    "## 数据、指标与方法\n\n"
                    "- 人群：全部 97 条记录、80 个 publication/lab/"
                    "recipe connected groups；主标签宽度为线性 ±20%。\n"
                    "- Hard label：四类 posterior argmax；训练与主评分"
                    "仍使用四个 soft q，而非 argmax。\n"
                    "- 正式评估：10×5 connected-group outer CV，先按"
                    " record 聚合重复 OOF；主指标是 full-coverage soft "
                    "log loss，hard accuracy 仅描述。\n"
                    "- 类别画像：数值特征以 q_ik 计算加权 Q25/中位数/"
                    "Q75；类别特征以 q_ik 计算 expected mass 和类内"
                    "占比；不作描述性缺失插补。\n"
                    "- 随机拆分正对照：2,000 次分层 80/20 record split，"
                    "仅用于量化 connected-group 泄漏与挑拆分，不是新"
                    "模型结果。"
                ),
            },
            {
                "id": "limitations",
                "type": "markdown",
                "body": (
                    "## 限制与稳健性\n\n"
                    "所有注册配方描述符在 connected group 内的变化组"
                    "数都是 0，因此画像差异完全是组间差异，可能混合"
                    " publication、lab、catalyst 与 recipe 背景。正式"
                    "六个单特征增量均未通过 soft-log-loss 释放门。历史"
                    "单折虽出现过 ≥0.7，记录聚合的历史结果最高仅为"
                    f" {historical_maximum:.3f}（且对应不同标签宽度、"
                    "子集或历史合同），"
                    "不能替代 ±20% 全 97 正式结果。"
                ),
            },
            {
                "id": "historical_table",
                "type": "table",
                "tableId": "table_historical",
            },
            {
                "id": "recommendations",
                "type": "markdown",
                "body": (
                    "## 决策建议\n\n"
                    "1. 原四分类问题保持现有结论：没有达到 0.7，也没有"
                    "证据支持通过增减注册 feature 来突破。\n"
                    "2. 对外若需要单一标签，使用 posterior argmax，但"
                    "必须同时发布 q、pmax、entropy，并把 `pmax<0.5` "
                    "标为 ambiguous。\n"
                    "3. 若确实存在一个独立的“cardinal vs off”决策需求，"
                    "应把它另行注册为二分类 soft endpoint，并与 "
                    f"{binary_majority_accuracy:.1%} hard majority "
                    f"baseline 及 {binary_expected_accuracy:.1%} soft "
                    "expected "
                    "baseline 比较；不能把它称为原四分类达到 0.7。\n"
                    "4. 不把 slope median、posterior q、target interval、"
                    "same-curve slope 或 group id 放进 feature；这些只"
                    "能作为 leakage positive control。"
                ),
            },
            {
                "id": "further_questions",
                "type": "markdown",
                "body": (
                    "## 仍需由决策语义回答的问题\n\n"
                    "数据层面已没有未尝试的合法 feature 搜索可以把原"
                    "任务推到 0.7。真正剩下的问题是：你的下游决策究竟"
                    "需要四个 slope neighborhood，还是只需要一个有"
                    "明确用途的 cardinal/off gate？只有先确定这个决策"
                    "语义，二分类结果才可能有实际价值。"
                ),
            },
        ],
    }

    snapshot = {
        "version": 1,
        "generatedAt": GENERATED_AT,
        "status": "ready",
        "datasets": {
            "headline_metrics": _records(headline_metrics),
            "accuracy_routes": _records(accuracy_routes),
            "class_composition": _records(class_composition_long),
            "width_counts": _records(width_counts),
            "feature_profiles": _records(feature_chart),
            "record_audit": _records(record_view),
            "numeric_profiles": _records(numeric_profile_view),
            "task_audit": _records(task_view),
            "historical_accuracy": _records(historical),
        },
    }
    artifact = {
        "surface": "report",
        "manifest": manifest,
        "snapshot": snapshot,
        "sources": sources,
        "package_info": {
            "artifact_role": (
                "diagnostic_only_not_primary_model_result"
            ),
            "analysis_date": "2026-07-24",
        },
    }
    output_path.write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostic-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.diagnostic_dir.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
