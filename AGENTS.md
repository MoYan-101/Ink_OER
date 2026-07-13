# KNN Tafel 工作区指南（供 Codex / Agents 查阅）

最后核对：2026-07-14

本文件描述这个目录的真实执行链、数据和模型语义、产物约定、验证方式、已知风险与维护边界。后续 Codex 在改代码、重跑实验或解释结果前，应先阅读本文件，再查看本次任务涉及的源文件和具体 run 的 `model_config.json`。

## 目录

- [1. 快速定位](#1-快速定位)
- [2. 事实来源与权威边界](#2-事实来源与权威边界)
- [3. 文件与目录职责](#3-文件与目录职责)
- [4. 端到端执行流程](#4-端到端执行流程)
- [5. 数据准备与标签规则](#5-数据准备与标签规则)
- [6. 特征、Gower 距离与 kNN](#6-特征gower-距离与-knn)
- [7. 模型分支与评估层次](#7-模型分支与评估层次)
- [8. 解释、诊断与可视化](#8-解释诊断与可视化)
- [9. 配置与常用命令](#9-配置与常用命令)
- [10. 输出目录与文件语义](#10-输出目录与文件语义)
- [11. 修改与验证规范](#11-修改与验证规范)
- [12. 已知不足与优先级](#12-已知不足与优先级)
- [13. 瘦身与归档策略](#13-瘦身与归档策略)
- [14. 尚待确认的研究决策](#14-尚待确认的研究决策)

## 1. 快速定位

### 1.1 一句话概括

这是一个面向 97 条催化剂墨水配方记录的研究型评估与制图工作流：从配方描述符构造三类表观 OER Tafel-slope regime，使用 block-weighted Gower 距离、distance-weighted kNN 和概率集成进行重复交叉验证、参数搜索和解释分析。

它目前是“模型开发/评估工作流”，不是可直接部署的新样本推理包。

### 1.2 真实主链

```text
./run.sh
  ├─ 读取 config/knn_tafel.env（调用前设置的环境变量优先）
  ├─ knn_tafel_train.py
  │   ├─ knn_tafel_core.prepare_data()
  │   ├─ flat baseline
  │   ├─ fixed mainline control
  │   ├─ Optuna 主搜索，或固定历史参数复评
  │   ├─ 可选 distance tuning
  │   ├─ 可选 high_gt120 专项搜索
  │   ├─ permutation / ALE / confidence / neighbor diagnostics
  │   └─ 写入 timestamp run
  └─ knn_tafel_visualize.py
      ├─ 从该 run 的 CSV 生成 figure/
      ├─ 生成 figure_curated/ 精选视图
      └─ 写 figure manifest / inventory
```

不要把以下内容误认为主入口：

- `knn_tafel_anchor.py` 已弃用，会打印迁移说明并以状态码 2 退出。
- `Data_preprocessing/ink_loader.py` 是辅助/旧数据接口，当前 `run.sh` 和训练代码都不导入它。
- `Data/Data for refitting/` 中的工作簿没有自动接入当前训练链。

### 1.3 开工前最小阅读集

按任务选择：

1. 所有任务：本文件、`README.md`、`config/knn_tafel.env`。
2. 训练结果解释：目标 run 下的 `model_config.json`、`summary_report.md` 和相关 CSV。
3. 模型逻辑修改：`knn_tafel_train.py` 与 `knn_tafel_core.py` 中对应函数。
4. 图片修改：`knn_tafel_visualize.py`、目标 run 的 `csv/figure_manifest.csv`。
5. 历史最终结果：`backups/final/backup_manifest.md`，必要时校验 checksums。

## 2. 事实来源与权威边界

| 问题 | 事实来源 | 说明 |
|---|---|---|
| 当前一键运行做什么 | `run.sh` + `config/knn_tafel.env` | 环境变量可覆盖配置；直接运行 Python 不会读取 env 配置 |
| 当前训练代码 | 根目录三个 `knn_tafel_*.py` 源文件 | `backups/` 中同名代码是历史快照，不应编辑 |
| 当前默认数据 | `Data/Data_ink_0523.csv` | 97 行、42 列；配置和 README 均指向它 |
| 某次 run 实际用了什么 | 该 run 的 `model_config.json` | 不要只根据目录时间或全局配置推断历史 run |
| 某次 run 的自动摘要 | 该 run 的 `summary_report.md` | 是代码生成的叙述，不是独立验证报告 |
| 2026-05-27 冻结最终快照 | `backups/final/` | 有 manifest 与 SHA256；保持只读 |
| 最终数据/特征说明 | `final_training_dataset_and_features.md` | 描述历史固定最终模型，不等于当前默认配置 |
| 论文方法与 SI | `Methods/`、`Tafel_OER_SI_0617_v2.pdf` | 研究文档，不控制运行时行为 |

关键歧义：当前配置 `USE_FIXED_MAIN_MODEL=0`，会重新搜索，并且默认开启 `high_gt120` 次级搜索；冻结 final 则是历史固定/距离调优结果。除非用户明确指定，不要把“当前默认新搜索”“mainline control”“selected primary”“distance-tuned final”混称为同一个主模型。

这个目录当前不是 Git 仓库。任何不可逆修改前先确认是否已经新增版本控制；若仍无 Git，保守处理原始数据、研究文档和 `backups/final/`。

## 3. 文件与目录职责

### 3.1 活跃代码与配置

| 路径 | 职责 | 维护提示 |
|---|---|---|
| `run.sh` | 加载配置、拼训练命令、捕获新 run 路径、串联可视化 | 保留训练 stdout 中 `Run directory:` 协议；shell fallback 默认值与 env 配置有重复 |
| `config/knn_tafel.env` | 一键运行的有效默认策略 | 修改默认实验设计时同步 README/本文件；不要假设 argparse 默认相同 |
| `knn_tafel_train.py` | CLI、各模型分支编排、CSV/config/report 写出 | 输出 schema 改动必须同步可视化 |
| `knn_tafel_core.py` | 特征、标签、距离、CV、Optuna、解释核心实现 | 约 3600 行单体模块，修改需做定向测试和 smoke test |
| `knn_tafel_visualize.py` | 从完整 run 生成、分类和精选图片 | 有跨 run 读取历史 screening 的逻辑，解释图片前必须核查来源 |
| `knn_tafel_anchor.py` | 旧入口迁移提示 | 不用于运行；除非清理兼容入口，否则保持提示语准确 |
| `requirements.txt` | Python 3.12.13 验证过的直接依赖版本 | 包含主流程所需 Optuna/tabulate，以及辅助分析所需 SciPy |

### 3.2 数据

| 路径 | 状态 |
|---|---|
| `Data/Data_ink_0523.csv` | 当前唯一默认训练 CSV；含行、出版物与 Tafel 来源元数据；不要无记录地原位覆盖 |
| `Data/ink_properties.xlsx` | 辅助物性工作簿；当前训练不直接读取 |
| `Data/Data for refitting/*.xlsx` | 新/历史重拟合工作簿；尚无可执行血缘接入主线 |
| `Data_preprocessing/ink_loader.py` | 旧 Excel/ink CSV 清洗 API；独立于当前 core loader |

2026-07-14 瘦身时，逐字冗余的 `Data/Data_ink_Tafel.csv` 已移除：它与 `Data_ink_0523.csv` 的 35 个共有列完全一致，只少 `y_overpotential_10mA_mV`，且没有代码引用。

### 3.3 结果、归档与文档

| 路径 | 状态 |
|---|---|
| `outputs/knn_tafel_anchor/<timestamp>/` | 可重建运行产物；不要默认“最新目录就是最佳模型” |
| `backups/final/` | 冻结 canonical snapshot；只读、可做完整性校验 |
| `backups/best_*`、`backups/superseded/` | 历史模型开发快照；有科研追溯价值，但不是活跃源代码 |
| `Methods/` | Word 版方法和描述符字典 |
| `final_training_dataset_and_features.md` | 历史最终训练集与特征说明 |
| `Tafel_OER_SI_0617_v2.pdf` | SI 参考文件 |

## 4. 端到端执行流程

### 4.1 Shell 编排

`run.sh` 的顺序如下：

1. 记录调用前已设置的环境变量。
2. `source` `CONFIG_FILE`（默认 `config/knn_tafel.env`）。
3. 恢复调用前变量，使一次性环境变量覆盖配置。
4. 若配置的 Python 不可执行，依次回退到 `.venv/bin/python` 和 `python3`。
5. 组装 `knn_tafel_train.py` 参数；三个布尔分支转成显式 CLI flag。
6. 用 `tee` 捕获训练日志。
7. 从最后一个 `Run directory:` 行解析输出路径。
8. 若 `RUN_VISUALIZATION=1`，对该 run 调用 `knn_tafel_visualize.py`。

维护约束：改变训练结束日志、路径打印格式或 shell 解析规则时，必须端到端验证 `run.sh`，否则训练可能成功而可视化阶段找不到 run。

### 4.2 训练阶段表

| 阶段 | 主要入口 | 是否总运行 | 核心产物 |
|---|---|---:|---|
| 创建 timestamp 目录 | `create_run_directories()` | 是 | `csv/`、`figure/`；数据校验前就会创建 |
| 数据准备 | `prepare_data()` | 是 | 内存中的 `PreparedData`、`training_dataset.csv` |
| 数据/物理诊断 | `*_diagnostics_frame()` | 是 | definitions、missing/redundancy/interaction CSV |
| flat baseline | `run_flat_knn_cv()` | 是 | baseline scores/predictions/summary |
| mainline control | `run_ensemble_cv()` | 是 | mainline scores/predictions/member fits |
| primary selected | `run_optuna_ensemble_search()` 或固定分支 | 是 | optuna candidates/selected/scores/predictions |
| distance tuning | `run_distance_tuning_search()` | 配置开启时 | `distance_tuning_*` |
| high_gt120 专项 | 再次调用 `run_optuna_ensemble_search()` | 配置开启时 | `high_gt120_*` |
| 邻居解释 | `fixed_train_test_predictions_and_neighbors()` | 是 | `test_predictions.csv`、nearest-neighbor CSV |
| permutation / ALE | `run_permutation_importance()`、`run_ale_analysis()` | 参数大于 0 时有内容 | importance/ALE CSV |
| 汇总与配置 | report/config writers | 是 | `summary_report.md`、`model_config.json` |

注意：训练在读取/校验数据之前创建 run 目录。失败后可能遗留空目录或半成品，不能把“目录存在”当作成功；完整 run 至少应有 `model_config.json`、`summary_report.md` 和核心 CSV。

### 4.3 可视化阶段

可视化读取 `model_config.json` 和 `csv/training_dataset.csv`，依次尝试生成分布、anchor、MDS、混淆矩阵、搜索轨迹、重要性、ALE、confidence 和邻居热图。部分函数在输入 CSV 不存在时直接跳过，因此“可视化脚本退出 0”不代表每张预期图都存在；最终以 `figure_manifest.csv` 中的 `status` 为准。

`figure_curated/` 中的精选图优先用硬链接指向 `figure/` 的源图，跨设备或不支持硬链接时回退到复制。不要把同 inode 视为数据损坏。

## 5. 数据准备与标签规则

### 5.1 当前数据快照

- 文件：`Data/Data_ink_0523.csv`
- 形状：97 行 × 42 列（36 个原有列 + 6 个 provenance 元数据列）
- Tafel 目标：`y_tafel_slope_mV_dec`，97 行均非空
- 辅助输出：`y_overpotential_10mA_mV`，不在模型允许特征列表中
- 元数据：`sample_record`、`publication_id`、`doi`、`paper_name`、`source_year`、`tafel_slope_source`
- Tafel 来源：`reported=68`、`reconstructed=29`
- 文献覆盖：92 行有 DOI/题名，对应 88 个已解析 `publication_id`；5 行保持空白，禁止猜测补齐
- prepare 后可用 base descriptors：77（68 numeric、9 categorical）
- 类别：`low_40_60=60`、`120_like=21`、`high_gt120=16`

### 5.2 `prepare_data()` 顺序

1. `read_table()` 读取 CSV/TXT 或普通表头 Excel。
2. `resolve_target_col()` 从已知别名解析 Tafel slope。
3. 目标强制转数值，删除目标缺失行。
4. 缺失 `conductive_agent_type` 统一为 `none`。
5. `add_physical_derived_features()` 创建浓度、剂量、溶剂组成、传输代理、log loading、粗粒度催化剂类别与交互项。
6. 只从硬编码允许列表中取实际存在列；数据里新增列不会自动成为特征。
7. `infer_feature_types()`：原 dtype 为 numeric，或非空值至少 95% 可转数值时，视为 numeric；否则 categorical。
8. 构造 hard regime、anchor distances 和仅供导出的 soft labels。

### 5.3 标签规则

常量位于 `knn_tafel_core.py`：

- anchors：40、60、120 mV dec⁻¹
- boundary tolerance：2 mV dec⁻¹
- `b > 122` → `high_gt120`
- `b <= 122` → 距 40/60/120 最近的 anchor 类
- `40_like` 与 `60_like` 最终合并为 `low_40_60`
- `120 < b <= 122` 仍为 `120_like`

`q40/q60/q120` 使用 sigma=15 的高斯 soft assignment，只写入 `training_dataset.csv`；当前 kNN 训练使用 hard regime，不使用 soft labels。

### 5.4 数据质量警报

当前预测列中存在 4 组完全相同的配方描述符，共涉及 10 行；其中一组的 Tafel 值为 146.4 与 85.0，跨越不同 regime。row-level CV 可能把完全相同的配方拆到 train/test 两侧。后续新增 group split 时，应至少用规范化配方哈希分组；更理想的是恢复 DOI/paper/sample ID。

## 6. 特征、Gower 距离与 kNN

### 6.1 特征集合

特征来源和子集都硬编码在 `knn_tafel_core.py`：

- 基础 ink/catalyst 描述符
- 可选最小 protocol/electrolyte 描述符
- 既有物理属性
- 派生浓度、沉积、溶剂组成、transport、loading 与 categorical features
- `FEATURE_SUBSETS` 定义搜索/固定模型可选 panel
- `BLOCKS`、`BLOCK_WEIGHTS`、`WEIGHT_PROFILES` 定义距离结构
- `KNN_ENSEMBLE_MEMBER_CONFIGS` 定义 ensemble member

修改任何一个集合时，要同时检查：空 panel、重复特征、numeric/categorical 列、member 的有效特征、figure label 和历史固定模型兼容性。

当前 `BLOCKS` 不是互斥分区：`solvent_composition` 与 `ink` 等 block 有重叠列，而 `build_effective_blocks()` 的 `assigned` 只用于最后构造 `other`，不会从后续 block 排除已分配特征。审计复算中，`phys_solvent_composition_best11` 的 23 个特征形成 35 次 block 归属，其中 12 个被重复计入；历史固定 24-feature panel 也有 5 个重复。若这是有意的层级加权，必须输出每列最终有效总权重并改进命名；若不是，应让 block 互斥并加断言。

### 6.2 `GowerBlockDistance`

核心语义：

1. numeric 差值除以该训练折的 `max-min`；范围为 0 或全缺失时跳过。
2. categorical 默认 exact match；可选 target-distribution distance 只在训练数据上拟合类别 profile。
3. 某一对样本只要一侧缺失，该特征对被跳过。
4. 先在 block 内按 feature weight 平均，再按 block weight 跨 block 平均。
5. 若一对样本没有任何可比特征，距离返回 1.0。

这避免了全局预处理泄漏，但不同样本对的距离可能基于不同特征集合，距离可比性会受 missingness pattern 影响。

### 6.3 kNN 与 ensemble

- k grid：`[1, 3, 5, 7, 9, 11, 15, 21, 31]`，超出训练样本数的 k 被剔除。
- 每个外层训练折内再用最多 5-fold CV，以 accuracy 选择 k。
- sklearn `KNeighborsClassifier(metric="precomputed", weights="distance")`。
- ensemble 对 member 的对齐类别概率做加权平均，再归一化。
- `argmax` 直接选最大概率；`threshold_tuned` 用外层训练数据的 inner OOF probability 调类别阈值。

## 7. 模型分支与评估层次

### 7.1 必须区分的模型名称

| 名称 | 当前含义 |
|---|---|
| Flat baseline | `drop_total_acetone_ultrasonication` panel、equal Gower、单 kNN；当前实际 11 个特征 |
| Mainline control | `phys_solvent_composition_best11`、两个固定 members、equal ensemble、argmax；名称含 best11 但当前实际 panel 大于 11 |
| Primary selected | 默认 Optuna 选择 feature subset、member、weight mode、threshold mode；也可固定历史参数复评 |
| Distance-tuned | 在指定 panel/members 上搜索 block weights、categorical mode、member weights、threshold mode |
| high_gt120 secondary | 以高类 F1/recall 和 accuracy floor 排名的次级敏感性分支，不应自动取代 primary |

### 7.2 当前配置的有效默认值

- `DATA_PATH=Data/Data_ink_0523.csv`
- `OUTER_FOLDS=5`
- `OUTER_REPEATS=10`
- `OPTUNA_TRIALS=50`
- `USE_FIXED_MAIN_MODEL=0`
- `RUN_DISTANCE_TUNING=0`
- `RUN_HIGH_GT120_OPTIMIZATION=1`
- `HIGH_GT120_OPTUNA_TRIALS=50`
- `HIGH_RECALL_MIN=0.0`
- `PERMUTATION_REPEATS=5`
- `ALE_TOP_N=4`、`ALE_BINS=6`
- `RANDOM_SEED=42`
- `RUN_VISUALIZATION=1`

这是昂贵的开发搜索，不是 smoke test，也不是冻结 final 的默认复现命令。

### 7.3 CV 层次

已有的嵌套：

- 外层 repeated StratifiedKFold 评估候选。
- 每个外层训练折内选择 k。
- threshold 模式在每个外层训练折内用 OOF probability 选阈值。

尚未严格嵌套的层次：Optuna 用同一组所谓 outer-test fold 的均值评价每个候选，又从这些候选中挑最优并报告相同分数。因此 selected model 的 repeated-CV accuracy 存在 selection-induced optimistic bias；不能描述为严格 nested-CV 的无偏泛化估计。

## 8. 解释、诊断与可视化

### 8.1 解释产物

- `fixed_train_test_predictions_and_neighbors()`：取固定 seed 的 5-fold splitter 第一个 fold，生成预测和最近邻。
- permutation importance：在外层测试折置换，定义为 baseline macro-F1 减去 permuted macro-F1；同时做 feature 和 grouped importance。
- ALE：按 permutation 排名选 numeric features，再在全数据拟合模型计算曲线。
- confidence curves：按最大 kNN 类别概率过滤，汇总 coverage 与 performance。
- MDS / heatmaps / distribution plots：由可视化脚本从 run 配置与 CSV 重建。

### 8.2 不可误读的名称

- `test_predictions.csv` 不是独立外部测试集，只是固定首折的解释性 holdout；函数参数 `test_size` 当前未生效。
- repeated-CV classification report 中，10 repeats 会把 97 个样本计为 support=970；这是重复预测计数，不是 970 个独立样本。
- kNN 的最大类别概率没有校准。高 confidence 的高 accuracy 是 coverage/performance 描述，不是经校准的可靠性保证。
- ALE 是全数据解释结果，不应当作独立验证证据。

### 8.3 可视化来源风险

当前实现有以下行为，解释图片前必须核查：

1. `load_feature_screening_history()` 可能搜索同级历史 run，并选择 subset 信息更丰富的 summary；当前 run 的 screening 图可能混入旧 run 数据。
2. 若存在 distance prediction CSV，混淆矩阵可能优先画 distance 结果，即使 replacement flag 没有通过。
3. MDS 会按 `model_config.json` 中的数据路径重新读取原数据，并使用 equal profile，不完全等同于 selected distance model。
4. 某些 feature-trajectory label 带历史固定 panel 语义，未必适用于任意 Optuna selected panel。
5. `figure_inventory_<date>.csv` 会枚举同日兄弟 run，因此包含 `old_run_only` 行是预期行为。

## 9. 配置与常用命令

### 9.1 重建环境

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
.venv/bin/pip check
```

`.venv/` 是可重建本地环境，不属于项目内容。

### 9.2 完整当前默认运行

```bash
./run.sh
```

不要为了普通代码核验运行该命令；50-trial 主搜索、50-trial high 分支和 5×10 repeated CV 成本很高。

### 9.3 推荐 smoke test

```bash
USE_FIXED_MAIN_MODEL=1 \
OUTER_FOLDS=3 \
OUTER_REPEATS=1 \
PERMUTATION_REPEATS=0 \
ALE_TOP_N=0 \
RUN_DISTANCE_TUNING=0 \
RUN_HIGH_GT120_OPTIMIZATION=0 \
RUN_VISUALIZATION=0 \
./run.sh
```

若本次改动涉及绘图，把 `RUN_VISUALIZATION=1`，并核查 manifest 和至少一张生成图。

### 9.4 一次性覆盖配置

```bash
OPTUNA_TRIALS=5 OUTER_REPEATS=2 RUN_HIGH_GT120_OPTIMIZATION=0 ./run.sh
```

`CONFIG_FILE=/path/to/other.env ./run.sh` 可切换配置。所有 shell 环境变量都应视为字符串；布尔开关当前只把精确值 `1` 视为开启。

### 9.5 直接训练与仅重画

直接运行训练会使用 argparse 默认值，不会加载 `config/knn_tafel.env`：

```bash
.venv/bin/python knn_tafel_train.py --help
```

仅重画：

```bash
.venv/bin/python knn_tafel_visualize.py \
  --run-dir outputs/knn_tafel_anchor/<timestamp>
```

### 9.6 冻结 final 完整性与历史复现

完整性校验（从工作区根目录执行）：

```bash
shasum -a 256 -c backups/final/backup_file_checksums.sha256
```

历史 manifest 给出的 final 搜索复现方式为：

```bash
USE_FIXED_MAIN_MODEL=1 \
RUN_DISTANCE_TUNING=1 \
DISTANCE_TUNING_TRIALS=100 \
OUTER_REPEATS=10 \
PERMUTATION_REPEATS=5 \
ALE_TOP_N=4 \
RUN_HIGH_GT120_OPTIMIZATION=0 \
./run.sh
```

这仍会重新运行随机化评估/搜索，成本高；若只是查阅已冻结结果，直接读 `backups/final/best_run/`。

## 10. 输出目录与文件语义

### 10.1 标准结构

```text
outputs/knn_tafel_anchor/YYYYMMDD_HHMMSS/
├── model_config.json
├── summary_report.md
├── csv/
│   ├── training_dataset.csv
│   ├── flat_knn_repeated_cv_*.csv
│   ├── mainline_control_*.csv
│   ├── optuna_*.csv
│   ├── distance_tuning_*.csv       # 条件生成
│   ├── high_gt120_*.csv            # 条件生成
│   ├── permutation_*.csv           # repeats > 0
│   ├── ale_*.csv                   # top_n > 0 且有有效 numeric feature
│   ├── confidence_*.csv
│   └── figure_{manifest,inventory*}.csv
├── figure/
└── figure_curated/
```

### 10.2 关键文件

| 文件 | 正确解释 |
|---|---|
| `model_config.json` | 本次运行实际选项和 selected model 摘要；数据路径当前可能是相对路径，未记录输入 hash 或包版本 |
| `summary_report.md` | 自动生成的可读摘要；应与 CSV 交叉核对 |
| `training_dataset.csv` | prepare 后数据加 `row_index`、hard/anchor/soft label；可能包含原始辅助输出，不等于部署输入 schema |
| `*_scores.csv` | split-level 指标，均值/SD 应以 split/repeat 相关性为前提解释 |
| `*_predictions.csv` | OOF 或固定首折预测；先看 `repeat`、`fold` 和 `row_index` 再聚合 |
| `optuna_candidates.csv` | 搜索过的候选；失败 trial 可能有 error/NaN |
| `optuna_selected.csv` | 基于搜索评价分数选出的候选，不是独立最外层复评 |
| `test_predictions.csv` | 固定首折解释集，不是外部 test set |
| `nearest_neighbors_test.csv` | 最高权重 member 的邻居说明，不代表整个 ensemble 的唯一决策依据 |
| `figure_manifest.csv` | 当前图的 canonical/supplementary/duplicate/low-information/missing 分类 |
| `figure_inventory_<date>.csv` | 当前及同日兄弟 run 的图清单，可能含绝对路径 |

不要用空目录、某一张 PNG 或单个 summary 行判断 run 完整性。至少核对 config、selected row、scores、predictions 和 manifest。

## 11. 修改与验证规范

### 11.1 通用规则

1. 不要编辑 `backups/final/`；历史快照中的代码也不是补丁目标。
2. 不要在无逐行校验和版本说明的情况下覆盖 `Data/Data_ink_0523.csv`。改变测量/重构数值时应使用新文件名；仅补充 provenance 元数据时可保留文件名，但必须证明原有字段逐值不变并同步 README。
3. 不要把输出目录中的 `training_dataset.csv` 反向当作未经处理的原始输入。
4. 不要根据目录时间自动选择“最佳 run”；按任务指定 run，并读取其 config/summary。
5. 任何标签边界、特征 panel、distance、CV 或模型选择逻辑的变化，都可能使旧结果不可比；新建 run，不要原位重写历史 run。
6. 修改 CSV 列名/条件产物时，同步训练、可视化、summary、manifest 和本文件。
7. 保持 random seed 显式；若要比较模型，使用完全相同的 split 定义并保存 paired comparison。

### 11.2 最低验证矩阵

只改文档：

- 检查路径、命令、配置值和 Markdown 目录链接。

改 shell/config：

```bash
bash -n run.sh
```

再做 smoke test，确认 stdout 能被解析出 run directory。

改 Python 语法/导入：

```bash
.venv/bin/python -m py_compile \
  knn_tafel_core.py knn_tafel_train.py knn_tafel_visualize.py
.venv/bin/python knn_tafel_train.py --help >/dev/null
.venv/bin/python knn_tafel_visualize.py --help >/dev/null
```

改数据准备/标签：

- 断言 97 行和类分布是否预期变化。
- 检查 target/auxiliary outputs 没有进入 feature list。
- 检查派生特征有限值、缺失率与单位。

改距离/CV/搜索：

- 为 toy data 做定向函数测试：对称性、对角线 0、missing、constant numeric、unknown category、group weights。
- 跑固定模型 smoke，避免用单 trial Optuna 的随机候选做回归基准。
- 对比同 seed 的 split-level scores，而不是只看最终均值。

改可视化：

- 对一个完整 run 仅重画。
- 检查 `figure_manifest.csv`。
- 确认图用的是预期模型分支和当前 run 数据。
- 至少人工查看受影响 PNG；脚本成功不足以证明语义正确。

### 11.3 结果陈述边界

未经新增严格验证，不要使用以下表述：

- “独立测试集准确率”描述 `test_predictions.csv`
- “严格 nested CV 泛化性能”描述当前 Optuna selected score
- “970 个样本”描述 10-repeat pooled predictions
- “校准置信度”描述 kNN 最大类别概率
- “当前默认模型”指代冻结 final，或反过来

## 12. 已知不足与优先级

### 12.1 P0：影响科研结论

1. **Optuna 候选选择与性能报告复用同一 outer folds。** 当前 k/threshold 有内层 CV，但 feature/member/weight/mode 选择没有再套独立最外层 CV。应改成真正 nested CV，或用 development/locked evaluation 划分。
2. **虽已恢复来源字段，但仍没有 paper/source grouped CV。** 当前训练仍只做 row-level stratification。应采用 `publication_id` 的 `StratifiedGroupKFold` 或 leave-paper-out；5 条未解析来源需预先规定分组策略。
3. **存在完全相同 predictor 的跨折风险。** 10 行落在 4 个重复配方组，且至少一组标签跨 regime。group key 至少应包含规范化配方哈希。
4. **固定“test”并非外部测试。** 它只是第一个 5-fold split，且 `test_size` 参数未使用。应重命名为 explanation holdout，或提供真正锁定的外部 test set。
5. **block 重叠造成隐式重复加权。** 同一溶剂/ink 特征可在多个 block 中重复进入距离，distance-tuning group weight 的科学含义因此不清楚。应明确选择“互斥 block”或“显式层级权重”，保存每列有效权重并重新做消融验证。
6. **类别不平衡但默认以 accuracy 选模。** 类别为 60/21/16，`HIGH_RECALL_MIN=0.0`，且没有多数类/DummyClassifier 基线。至少始终报告 60/97=0.6186 的多数类基线，并优先预注册 macro-F1/balanced accuracy 或高类最低召回约束。
7. **权威模型不唯一。** 当前 default search、固定 mainline、历史 selected 和 distance-tuned final 并存。应由研究负责人指定 manuscript canonical model/version。

### 12.2 P1：复现与解释风险

1. **数据血缘仍未自动化。** 发布 CSV 已披露 DOI、出版物分组和 reported/reconstructed 标记，但 0619/0702/0703 工作簿尚未通过受测脚本一键生成默认 CSV。
2. **run provenance 不完整。** `model_config.json` 没有输入 SHA256、Python/包版本、源码 commit；目录本身也没有 Git。
3. **相对数据路径脆弱。** 归档移动后 MDS 重读可能失败或读到后来修改的数据。应把所需数据快照/hash 与 run 绑定。
4. **图片可能跨 run 混源。** screening history 会读兄弟 run；应显式记录 source run 或默认禁止跨 run。
5. **图片的模型语义可能不一致。** distance confusion matrix、equal-profile MDS 和历史 panel label 需与 selected/replacement 状态对齐。
6. **pooled repeated-CV report 重复计样本。** 应先按 `row_index` 聚合 OOF probability，或清楚标注 repeated predictions。
7. **概率未校准。** confidence threshold 曲线应视为探索性；若用于筛选决策，需要 nested calibration/evaluation。
8. **missing-aware 距离的分母随样本对变化。** 应增加 missingness sensitivity analysis 或明确 minimum-overlap 规则。
9. **部分派生缺失语义不稳。** 当前数据有 36 行至少缺一个 predictor；某些派生列只在整列全缺时回退，溶剂 fraction 的缺失还可能被按 0 解释，混淆“未知”和“确定不存在”。应逐行回填、保留 missing indicator，并对 0/unknown 分开编码。
10. **命名 feature subset 会静默少列。** `apply_feature_subset()` 与 available columns 取交集但不报告 required missing columns；同名固定模型可能因输入 schema 不同而改变。论文/冻结模型应采用严格 schema，输出 requested/present/missing 清单并在缺关键列时失败。

依赖缺失/未锁定问题已于 2026-07-14 缓解：`requirements.txt` 已加入并锁定 Optuna、tabulate、SciPy 等当前验证版本。但还没有自动化 fresh-venv CI 来持续证明可重建。

### 12.3 P2：工程维护风险

1. 没有 `tests/`、输入 schema、CI 或正式 smoke-test 脚本。
2. `knn_tafel_core.py` 和可视化文件过大，数据、模型、解释和报表职责耦合。
3. 配置默认值在 env、shell fallback、argparse 三处重复，且部分值不一致。
4. 失败前已创建 run 目录，容易留下半成品。
5. 没有序列化最终 estimator/distance state，也没有 new-sample prediction CLI。
6. Gower pairwise 是 Python 双层样本循环再遍历 blocks/features，数据扩大后性能会快速恶化。
7. `Data_preprocessing/ink_loader.py` 与 core 的数据准备形成两套未统一接口。
8. 若保留弃用 `knn_tafel_anchor.py`，需持续维护迁移提示；否则应在一次明确的 breaking cleanup 中删除。

## 13. 瘦身与归档策略

### 13.1 2026-07-14 已执行

- 移除本地 `.venv/`，保留锁定 requirements 供重建。
- 移除所有 `__pycache__/`、`.pyc` 和 `.DS_Store`。
- 移除 3 个经逐文件 SHA256 证实与解包目录一致的重复 ZIP；保留解包历史目录。
- 删除与较新 run 结果相同的 `20260713_221236`；保留 `20260713_221333`。
- 删除旧 `Data_ink_0521` preprocessing outputs 和已失效的导出脚本；保留 loader 源码。
- 删除两个被 manifest 称为 pointer、实际却为空的 `backups/current_best_*` 目录。
- 删除无代码引用、与 active CSV 共有内容完全一致的 `Data/Data_ink_Tafel.csv`。
- 精选图改为优先硬链接，避免未来每个 run 再复制一套 PNG。
- 新增 `.gitignore`，防止环境、缓存、输出和备份在未来初始化 Git 后误入版本库。

### 13.2 后续保留规则

1. 原始/重拟合数据、论文文档、`Methods/`、`backups/final/` 不按普通缓存删除。
2. 同一验证目的的重复 run 只保留一个；删除前比较 `model_config.json`、核心 CSV 和 hashes。
3. 每个实验阶段指定一个 canonical run；其余 run 可保留 config/summary/关键 CSV，批量图可重建。
4. 不同时保留内容完全相同的 ZIP 和解包目录。需要传输时临时打包，传输后校验再删除一份。
5. `figure/` 是源图；`figure_curated/` 是视图。默认用硬链接或 manifest，不制造重复字节。
6. `.venv/`、cache、OS metadata 一律视为可重建本地状态。
7. 历史源码应由 Git commit/tag 管理；未引入 Git 前，不再擅自压缩/删除旧模型目录。

### 13.3 安全清理检查

清理前：

- 确认目录是否已成为 Git 仓库。
- 记录 `du -sh` 和待删除路径。
- 对 ZIP/目录、重复 run 做 hash 或 `diff -qr`。
- 避免删除当前用户指定的 run。

清理后：

- `rg --files -uu` 检查主文件仍在。
- 校验 `backups/final` checksums。
- 重建环境后跑 `pip check`、syntax/import check 和 smoke test。
- 报告释放空间和保留的 canonical artifacts。

## 14. 尚待确认的研究决策

只有在任务触及对应范围时才向用户确认，不要阻塞无关维护：

1. manuscript 权威模型是 24-feature fixed model、distance-tuned result，还是当前 default search 的新结果？
2. 0619/0703 重拟合数据是否应替换 0523 目标？0702 是否只是中间版本？
3. 5 条 bibliographic metadata 缺失记录能否从权威来源补齐？在此之前 source-grouped evaluation 如何处理这些记录？
4. `test_predictions.csv` 是否仅用于邻居解释，还是历史上被当作正式测试结果？
5. 新 run 的 screening 图是否允许引用历史 run？若允许，应如何在 figure caption/manifest 中披露？
6. 是否需要把最终工作流升级为可保存、加载并预测新墨水配方的 inference package？
