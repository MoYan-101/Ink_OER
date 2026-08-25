# Ink formulation–Tafel paper workflow

Last synchronized: 2026-08-15 (Asia/Tokyo)

## Paper analysis chain

```text
Literature formulation/experiment records
+ digitized polarization curves
+ source-backed solvent properties
                         |
                         v
        97 records / 88 papers / 80 connected groups
                         |
                         v
 first-supported Bayesian Student-t local-line Tafel fitting
 16 coordinate/window perturbations; 8,000 pooled draws per curve
                         |
                         v
 posterior-soft classes: <84.85 / 84.85-144 / >144 mV dec-1
                         |
                         v
 10 x 5 connected-group outer CV + 4-fold grouped inner CV
                         |
                         v
 PRESTO High gate + direct-Gower Low/Intermediate conditional branch
                         |
                         v
             post-hoc policy-v2 High-slope alert
                         |
                         v
       OOF metrics -> permutation reliance -> ALE
                         |
                         v
                 report -> manuscript
```

One curve/recipe record is one analysis sample. Posterior draws represent
within-record target uncertainty and are never expanded into additional ML
rows.

## 1. Source evidence and cohort

| Role | Canonical path |
|---|---|
| Formulation and experiment registry | `Data/Data_0718.xlsx` |
| Digitized polarization curves | `Data/Data for refitting/Tafel_fitting_0703.xlsx` |
| Solvent-property registries | `Ink_Tafel_Study/config/property_*.csv` and `Ink_Tafel_Study/config/authoritative_property_measurements.csv` |
| Processed 97-record snapshot | `Data/canonical_97_ir_compensation_corrected_v2_20260724/` |
| Integrated records, targets, and groups | `Ink_Tafel_Study/outputs/current_97_ir_compensation_corrected_v2_20260724/` |

The analysis unit is fixed at 97 curve/recipe records from 88 papers. Shared
publication, verified laboratory, and identical-recipe relations connect them
into 80 indivisible groups. The duplicate curve `sr050` is retired in the
97-record binding.

## 2. Bayesian apparent-Tafel target

The paper response is the first-supported local derivative
`d eta / d log10(current)` from a robust Bayesian Student-t line.

For each curve, the selector:

1. starts at `eta >= 0.15 V`;
2. scans from low to high potential without using the fitted slope or later
   classification result;
3. requires the registered minimum bins, distinct current levels, current
   span, potential span, monotonic progression, rank correlation, and blocked
   linearity support;
4. fits the first supported interval with the same Student-t local-line
   estimand;
5. repeats selection and fitting under 16 coordinate/window perturbations;
6. pools 8,000 posterior slope draws for the record.

Ninety-five curves use the strict support selector. Records 23 and 74 use the
registered quantization-aware PAVA support construction and then the same
local-line estimand. Human PPC decisions are recorded in
`RESULTS/01_PPC_REVIEW/ppc_review.csv`; all 97 current PPCs are approved.

The frozen target evidence is:
`Tafel_refitting/outputs/20260723_bayesian_local_line_formal_target_v2/`.

## 3. Posterior-soft three-region endpoint

Each record's 8,000 draws are integrated into one probability vector:

| Paper label | Internal field | Boundary (mV dec-1) |
|---|---|---:|
| Low-slope | `low_60_side` | `< 84.8528137423857` |
| Intermediate-slope | `120_side` | `84.8528137423857` to `144.0` |
| High-slope | `high_off` | `> 144.0` |

Model fitting and soft metrics use the complete vector. Posterior-modal labels
are used for the reported hard-decision summaries.

## 4. Connected-group validation

- Outer evaluation: 10 repeats of five connected-group folds.
- Inner selection: four connected-group folds within each outer-training set.
- Fold-local operations: imputation, category handling, transformations,
  property PCA, distance scaling, component fitting, penalties, and
  split-specific alert thresholds.
- Aggregation: each record receives 10 outer-test predictions; repeated OOF is
  aggregated by record before connected-group inference.

This distinguishes two selection levels. Split-specific penalties and
thresholds use only outer-training/inner-OOF data. The final policy-v2 choice
of F0.5 utility and mean-margin repeat aggregation was made after inspecting
the closed outer-OOF results; policy-v2 metrics are therefore conditional OOF
development estimates for the selected rule.

## 5. Hierarchical probability engine

The engine uses nine logical paper-level inputs: seven catalyst/measurement
context inputs and two formulation inputs.

### PRESTO High branch

The High-slope branch combines context, a fold-local solvent-property
coordinate, five-neighbor Gower novelty, and a PRESTO-inspired fused
continuation-ratio estimator to produce unconditional High-slope probability.

### Direct-Gower conditional branch

Among non-High records, context plus the ionomer-solution-to-solvent volume
ratio enter a multiscale direct-Gower estimator for conditional
Low-versus-Intermediate probability.

### Three-region probability

The unconditional High probability and conditional Low/Intermediate
probabilities are combined into one three-component simplex. The immutable
probability artifact is
`RESULTS/04_MODEL/PRESTO_policy_v2_complete/probability_engine/`.

## 6. Post-hoc policy-v2 alert

Policy-v2 is an action layer over the inherited probabilities; it does not
refit or recalibrate them. Within each outer-training set, grouped inner OOF
selects a penalty and threshold using posterior-weighted F0.5 with an expected
High-slope FPR cap of 0.20. Across the 10 repeats, a non-negative mean
`raw score - selected threshold` margin triggers the High-slope alert.
Non-alert records take the larger conditional Low/Intermediate probability.

The immutable policy artifact is
`RESULTS/04_MODEL/PRESTO_policy_v2_complete/policy_v2/`.

## 7. OOF results used in the paper

| Layer | Metric | Value |
|---|---|---:|
| Probability engine | posterior-weighted log loss | 0.819451 |
| Probability engine | multiclass Brier score | 0.272466 |
| Probability engine | posterior-modal accuracy | 0.711340 |
| High-slope alert | recall | 0.500000 (4/8) |
| High-slope alert | precision | 0.666667 (4/6) |
| High-slope alert | false-positive rate | 0.022472 (2/89) |
| Downstream three-region decision | accuracy | 0.742268 (72/97) |
| Downstream three-region decision | balanced accuracy | 0.577708 |
| Downstream three-region decision | macro-F1 | 0.602513 |

The probability metrics, binary alert metrics, and downstream three-class
metrics are separate evaluation layers and should retain those labels in the
manuscript and tables.

## 8. Interpretation and reporting

Interpretation follows the evaluation chain:

1. record-aggregated OOF predictions and operating metrics;
2. stage-aware outer-test permutation reliance for each of the nine logical
   inputs;
3. cross-fitted ALE for the two continuous formulation coordinates;
4. source-backed technical report and manuscript figures.

Canonical outputs:

- `RESULTS/05_Feature_importance/feature_importance_summary.csv`;
- `RESULTS/05_Feature_importance/figures/` and `tables/`;
- `RESULTS/06_REPORT/report.html`;
- `../MS/Tafel/Tafel_manuscript_v3.2_20260813.docx`.

## 9. Validation and safe reruns

Read-only active-state validation:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python validate_active_project.py
```

Focused active implementation tests:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=Ink_Tafel_Study/src \
.venv/bin/python -m pytest -p no:cacheprovider -q \
  Ink_Tafel_Study/tests/test_presto_ordinal.py \
  Ink_Tafel_Study/tests/test_posterior_cardinal_contiguous_threeclass_presto_policy_v2.py
```

Policy replay must write to a new directory and explicitly identify the
relocated probability parent:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=Ink_Tafel_Study/src \
.venv/bin/python -m \
  ink_tafel_study.posterior_cardinal_contiguous_threeclass_presto_policy_v2 \
  --parent-run RESULTS/04_MODEL/PRESTO_policy_v2_complete/probability_engine \
  --run-dir /private/tmp/presto_policy_v2_audit \
  --n-jobs 4
```

The active feature-importance directories are publication artifacts. For a
fresh audit, pass a separate `--output-dir` rather than overwriting them.

## 10. History and archive boundary

The current active paths are listed in `CURRENT_MODEL.yaml` and
`WORKSPACE_MAP.md`. Analysis evolution is summarized in
`Ink_Tafel_Study/docs/ANALYSIS_HISTORY.md`. Dated snapshots remain under
`archive/`; they are provenance and sensitivity evidence, not alternate
inputs to the current paper tables.
