from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


REGIME_COLUMNS = ["q_low_40_60", "q_120_like", "q_high_gt120"]


def _argmax_regime(row: pd.Series) -> str:
    values = {column.removeprefix("q_"): row.get(column, np.nan) for column in REGIME_COLUMNS}
    finite = {key: value for key, value in values.items() if np.isfinite(value)}
    return max(finite, key=finite.get) if finite else "unknown"


def aggregate_sample_candidates(
    master: pd.DataFrame, curve_summary: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for sample_record, group in curve_summary.groupby("sample_record", sort=True):
        group = group.sort_values("curve_variant")
        fit_success = group["fit_status"].eq("success")
        potential_dependent = group["potential_dependent_supported"].fillna(False)
        eligible = group["label_eligible"].fillna(False)
        slopes = pd.to_numeric(group.get("refit_tafel_slope_mV_dec"), errors="coerce")
        candidate = np.nan
        ci_low = np.nan
        ci_high = np.nan
        label = "unknown"
        if not fit_success.all():
            status = "one_or_more_curve_fits_failed"
        elif potential_dependent.any():
            status = "potential_dependent_no_single_scalar"
        elif len(group) == 1 and bool(eligible.iloc[0]) and np.isfinite(slopes.iloc[0]):
            status = "eligible_single_curve"
            candidate = float(slopes.iloc[0])
            ci_low = float(group.iloc[0].get("refit_slope_ci_low_mV_dec", np.nan))
            ci_high = float(group.iloc[0].get("refit_slope_ci_high_mV_dec", np.nan))
            label = _argmax_regime(group.iloc[0])
        elif len(group) > 1 and eligible.all() and slopes.notna().all():
            labels = [_argmax_regime(row) for _, row in group.iterrows()]
            relative_difference = float((slopes.max() - slopes.min()) / np.median(slopes))
            if len(set(labels)) == 1 and relative_difference <= 0.25:
                status = "eligible_multiple_curves_agree"
                candidate = float(np.median(slopes))
                ci_low = float(
                    pd.to_numeric(group["refit_slope_ci_low_mV_dec"], errors="coerce").min()
                )
                ci_high = float(
                    pd.to_numeric(group["refit_slope_ci_high_mV_dec"], errors="coerce").max()
                )
                label = labels[0]
            else:
                status = "multiple_curves_disagree"
        else:
            status = "ambiguous_or_unreliable_single_regime"

        rows.append(
            {
                "sample_record": int(sample_record),
                "n_curves": len(group),
                "curve_ids": ";".join(group["curve_id"].astype(str)),
                "refit_candidate_status": status,
                "refit_candidate_mV_dec": candidate,
                "refit_candidate_ci_low_mV_dec": ci_low,
                "refit_candidate_ci_high_mV_dec": ci_high,
                "refit_candidate_regime": label,
                "any_potential_dependent_curve": bool(potential_dependent.any()),
                "all_curve_fits_successful": bool(fit_success.all()),
                "all_curves_label_eligible": bool(eligible.all()),
            }
        )
    candidates = pd.DataFrame(rows)
    master_copy = master.copy()
    master_copy["sample_record"] = pd.to_numeric(
        master_copy["sample_record"], errors="raise"
    ).astype(int)
    candidate_dataset = master_copy.merge(
        candidates, on="sample_record", how="left", validate="one_to_one"
    )
    return candidates, candidate_dataset


def _fmt_number(value: Any, digits: int = 2) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "NA"
    return f"{number:.{digits}f}" if np.isfinite(number) else "NA"


def write_summary_report(
    output_path: Path,
    *,
    run_metadata: dict[str, Any],
    manifest: pd.DataFrame,
    curve_summary: pd.DataFrame,
    sample_candidates: pd.DataFrame,
) -> None:
    n_curves = len(curve_summary)
    n_samples = curve_summary["sample_record"].nunique()
    success = int(curve_summary["fit_status"].eq("success").sum())
    excluded = int(curve_summary["fit_status"].eq("excluded_by_qc").sum())
    errors = n_curves - success - excluded
    potential_dependent = int(
        curve_summary["potential_dependent_supported"].fillna(False).sum()
    )
    plateau_parameterized = int(
        curve_summary.get(
            "observation_parameterization",
            pd.Series("none", index=curve_summary.index),
        )
        .eq("limiting_current_plateau")
        .sum()
    )
    plateau_identified = int(
        curve_summary.get(
            "selected_plateau_identified",
            pd.Series(False, index=curve_summary.index),
        )
        .fillna(False)
        .sum()
    )
    label_eligible = int(curve_summary["label_eligible"].fillna(False).sum())
    leading_censored_counts = pd.to_numeric(
        curve_summary.get(
            "n_leading_left_censored",
            pd.Series(0, index=curve_summary.index),
        ),
        errors="coerce",
    ).fillna(0)
    post_positive_counts = pd.to_numeric(
        curve_summary.get(
            "n_nonpositive_after_first_reliable_positive",
            pd.Series(0, index=curve_summary.index),
        ),
        errors="coerce",
    ).fillna(0)
    post_numeric_counts = pd.to_numeric(
        curve_summary.get(
            "n_nonpositive_after_first_numeric_positive",
            pd.Series(0, index=curve_summary.index),
        ),
        errors="coerce",
    ).fillna(0)
    pre_reliable_positive_counts = pd.to_numeric(
        curve_summary.get(
            "n_pre_reliable_positive_points",
            pd.Series(0, index=curve_summary.index),
        ),
        errors="coerce",
    ).fillna(0)
    leading_censored_curves = int(leading_censored_counts.gt(0).sum())
    leading_censored_points = int(leading_censored_counts.sum())
    post_positive_failures = int(post_positive_counts.gt(0).sum())
    pre_reliable_crossing_curves = int(post_numeric_counts.gt(0).sum())
    pre_reliable_positive_points = int(pre_reliable_positive_counts.sum())
    monotonicity_failures = int(
        curve_summary["fit_exclusion_reason"]
        .fillna("")
        .astype(str)
        .str.contains("insufficient_positive_region_monotonicity", regex=False)
        .sum()
    )
    monotonicity_reviews = int(
        curve_summary["qc_flags"]
        .fillna("")
        .astype(str)
        .str.contains("positive_region_monotonicity_manual_review", regex=False)
        .sum()
    )
    candidate_eligible = int(sample_candidates["refit_candidate_mV_dec"].notna().sum())
    fitted_structures = curve_summary.loc[
        curve_summary["fit_status"].eq("success"),
        ["kinetic_structure", "observation_parameterization"],
    ].copy()
    structure_counts = (
        fitted_structures.value_counts(sort=False).sort_index()
        if len(fitted_structures)
        else pd.Series(dtype=int)
    )
    nonpositive_curves = int(
        ((manifest["n_zero_current"] + manifest["n_negative_current"]) > 0).sum()
    )
    nonpositive_points = int(
        (manifest["n_zero_current"] + manifest["n_negative_current"]).sum()
    )
    nonfinite_points = int(manifest["n_nonfinite_pairs"].sum())
    source_path = run_metadata["inputs"]["workbook"]
    master_path = run_metadata["inputs"]["canonical_csv"]
    if run_metadata.get("input_hash_verification_bypassed", False):
        hash_verification_note = (
            "警告：本次运行显式绕过了预注册输入 SHA256 门禁；结果只能用于映射复核，"
            "不能作为正式重拟合结果。"
        )
    else:
        hash_verification_note = (
            "位置映射只在输入 SHA256 与预注册哈希一致时运行，本次未绕过该门禁。"
        )

    lines = [
        "# OER Tafel 重拟合技术报告",
        "",
        "## 技术摘要",
        "",
        f"本次运行分析了 **{n_curves} 条曲线 / {n_samples} 个样本**。"
        f"成功完成 {success} 条，QC 排除 {excluded} 条，运行错误 {errors} 条。",
        "",
        f"共有 **{potential_dependent} 条曲线**同时通过 BIC、连续电位区块交叉验证和"
        "moving-block bootstrap，被标记为“与最佳恒定斜率结构不相容”。"
        f"该标记是未做跨 {n_curves} 条曲线 multiplicity/null-calibration 的探索性 screening 证据，"
        "不等同于已经证明机理转换，也不排除未建模的低电流 floor 形状。",
        "",
        f"共有 **{label_eligible} 条曲线**达到单标量标签可靠性门槛；在样本级别，"
        f"{candidate_eligible}/{n_samples} 个样本生成了可供人工审核的 refit candidate。"
        "原始 `y_tafel_slope_mV_dec` 未被覆盖。",
        "",
        f"选中 branch 中有 **{leading_censored_curves} 条曲线 / "
        f"{leading_censored_points} 个低电位前导非正点**被标记为疑似左删失。"
        "该状态本身不再按点数比例降级曲线。",
        "",
        f"有 **{post_positive_failures} 条曲线**因首次可靠正电流区建立后再次出现非正值而排除；"
        f"另有 **{monotonicity_failures} 条曲线**因正电流区 Spearman 方向不为正而排除。"
        f"有 {monotonicity_reviews} 条正相关较弱的曲线仅标记人工复核，不自动否决。",
        "",
        f"有 {pre_reliable_crossing_curves} 条曲线在可靠正区建立前出现数值正/非正交错，"
        f"共 {pre_reliable_positive_points} 个前导小正值点；这些点属于低电位 onset/量化区，"
        "不进入正式 log-current 拟合，也不会仅因数值符号抖动否决曲线。",
        "",
        "## 数据粒度与质量",
        "",
        f"输入为 `{source_path}`，曲线级唯一键是 `curve_id`；sr042_v1 和 sr042_v2 "
        "分别绑定 canonical record 42 和 43。"
        f"样本元数据来自 `{master_path}`。{hash_verification_note}",
        "",
        f"共发现 {nonpositive_points} 个非正电流点，分布于 {nonpositive_curves} 条曲线；"
        f"另有 {nonfinite_points} 个非有限点。它们不会取绝对值、不会添加 epsilon。"
        "可靠正区之前的非正值可记为疑似左删失并退出 log-current 拟合；"
        "只有在一个连续正值 run 已通过点数、跨度、log 跨度和单调性门禁后再次出现非正值，才是曲线级 QC 失败。",
        "",
        "当前数据没有逐曲线实测检测限，因此这里只记录左删失状态，并用最小正电流作绘图位置代理；"
        "它不是经仪器验证的 LOD，也没有进入正式 censored likelihood。原 35% 电位位置门禁已删除，"
        "20% 非正点比例只保留为描述性指标。",
        "",
        "密集数字化点先按采集顺序选择一个单调电位分支，再以等电位宽度聚合。"
        "每个 bin 使用中位数 log-current 且权重相同，以降低数字化密度造成的伪重复。",
        "",
        "## 模型比较结果",
        "",
    ]
    structure_labels = {
        ("constant", "none"): "恒定斜率；无平台参数化",
        (
            "constant",
            "limiting_current_plateau",
        ): "恒定斜率 + 极限电流平台参数化",
        (
            "potential_dependent",
            "limiting_current_plateau",
        ): "电位依赖斜率 + 极限电流平台参数化",
    }
    for structure, count in structure_counts.items():
        kinetic_structure, observation_parameterization = structure
        label = structure_labels.get(
            (str(kinetic_structure), str(observation_parameterization)),
            f"{kinetic_structure}; {observation_parameterization}",
        )
        lines.append(f"- {label}: {int(count)} 条曲线")
    lines.extend(
        [
            "",
            "主分析现在只有一个连续 Tafel 模型族、两个动力学结构（恒定斜率或电位依赖斜率）"
            "和两个观测参数化（无平台项或极限电流平台项）；实际参与选择的组合共 3 个。"
            "它们使用相同的有效 bins 和 Student-t 误差模型。论文的 raw-point Gaussian/SSE "
            "结果仍作为复现比较保存，但不参与正式选模。",
            "",
            f"共有 {plateau_parameterized} 条曲线选中带平台项的参数化，其中 "
            f"{plateau_identified} 条通过当前平台识别门槛；参数化本身不等同于平台已被数据识别。",
            "",
            "低电流常数 floor 不参与主分析，因为当前数据没有独立 blank/background 测量，"
            "仅凭曲线拟合不能把低电流弯曲识别为物理背景电流。旧技术键仍只为历史结果读取和"
            "预先声明的敏感性检查保留。",
            "",
            "电位依赖结构必须胜过两个恒定斜率结构中最强的 BIC 和 blocked-CV 基准。"
            "只有在下列条件全部成立时才会被选中："
            "ΔBIC≥6、blocked-CV MAE 至少改善 10%、"
            "变化点两侧覆盖足够、在该结构条件下的 bootstrap 斜率比变化证据≥0.90、"
            "bootstrap 成功率≥0.80。该概率不是每次 bootstrap 重新选模后的 model-selection probability。",
            "此外，斜率、change point、平台和误差尺度等关键参数不得撞优化边界，"
            "bootstrap 中对应边界命中率不得超过 20%。",
            "",
            "## 给 KNN 的使用边界",
            "",
            "`sample_refit_candidates.csv` 是待审核候选标签，不是对活动训练 CSV 的替换。"
            "potential-dependent、bootstrap 不稳定或 regime 概率不足 0.80 的曲线不会生成单一 hard label。",
            "",
            "对于双区间曲线，应使用 low/high slope 及各自类别概率；若旧 KNN 必须使用一个标量，"
            "只能保留论文兼容 slope 作为敏感性分析，并显式排除其作为无误差 ground truth。",
            "",
            "## 重要限制",
            "",
            "- 工作簿的电位表头未写单位；本流程根据 1.02–2.06 的数值范围和 OER 图轴语境推定为 V，"
            "因此 mV/dec 在逐条对照原图轴单位前仍是待验证结果。",
            "- 工作簿没有电位参比、明确的电流密度单位或 iR-correction 状态；常数电流单位缩放不影响 slope，"
            "但限制了绝对 change potential、intercept 和 limiting current 的跨文献比较。",
            "- 数字化连续曲线不是独立观测；区块 bootstrap 只是在现有信息下保留局部相关性的近似。",
            "- potential dependence 仍可能来自 iR、气泡、薄膜传输、背景或表面重构，不能仅凭拟合命名为机理变化。",
            f"- 当前 null 测试是固定合成曲线的回归测试，尚未对 {n_curves} 次复杂模型筛查做 parametric-bootstrap 假阳性率校准或多重性校正；"
            "因此阳性数量必须称为 exploratory screening flags。",
            "- 本报告中的 bootstrap 区间是频率学不确定性区间，不是 posterior credible interval；"
            "正式贝叶斯确认应使用 `tafel-refit bayes` 并检查 R-hat、ESS、divergence 和 PPC。",
            "",
            "## 运行信息",
            "",
            f"- 模式：`{run_metadata['mode']}`",
            f"- 随机种子：`{run_metadata['random_seed']}`",
            f"- bootstrap repetitions：`{run_metadata['bootstrap_repetitions']}`",
            f"- workbook SHA256：`{run_metadata['inputs']['workbook_sha256']}`",
            f"- canonical CSV SHA256：`{run_metadata['inputs']['canonical_sha256']}`",
            f"- Git commit：`{run_metadata.get('git', {}).get('commit') or 'unavailable'}`",
            f"- Git dirty：`{run_metadata.get('git', {}).get('dirty')}`；"
            f"workflow tracked：`{run_metadata.get('git', {}).get('workflow_files_tracked')}`",
            f"- workflow tree SHA256：`{run_metadata.get('workflow_tree_sha256')}`",
            f"- workflow files changed during run："
            f"`{run_metadata.get('workflow_files_changed_during_run')}`",
            f"- input files changed during run："
            f"`{run_metadata.get('input_files_changed_during_run')}`；"
            f"hash verification bypassed："
            f"`{run_metadata.get('input_hash_verification_bypassed')}`",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
