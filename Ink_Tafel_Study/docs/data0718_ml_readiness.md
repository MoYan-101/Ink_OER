# Canonical 97-record ML readiness

> Role note (2026-08-15): this document records the data-readiness decision and
> earlier endpoint outcomes. The current paper model and interpretation chain
> are defined in `../../WORKFLOW.md` and `../../CURRENT_MODEL.yaml`.

Policy verified: 2026-07-24

Active iR semantic revision: 2026-07-24 (`DATA0718-IR-SEM-001`)

## Decision

The active iR-corrected canonical Bayesian local-line dataset is formally
evaluation-ready. All 97 records have a supported target, Mo approved all
97/97 current PPCs on 2026-07-23, and the review is hash-bound to the current
evidence. The rebound `curate` and `refit` stages report:

```text
formal_evaluation_ready = true
n_named_ppc_review_complete = 97
n_formal_ppc_approved = 97
formal_evaluation_blockers = []
```

The formal all-97 posterior-aware v4 classification remains archived negative
evidence with stopping decision
`negative_stop_no_augmented_panel_beats_prior`. It is an earlier endpoint in
the analysis history. The current contiguous three-region paper chain is
defined by `CURRENT_MODEL.yaml` and `WORKFLOW.md`.

## One active dataset

`Data/canonical_97_ir_compensation_corrected_v2_20260724/` is the sole active
canonical modeling source:

- `master.csv`: 97 complete audit-rich records.
- `ml_ready.csv`: 97-row Bayesian local-line export.
- `target_registry.csv`: 97 rows and one active target,
  `b_bayesian_local_line_mV_dec`.
- `posterior_slope_draws.csv.gz`: 776,000 draws, 8,000 per record.
- `bayesian_audit.csv`: target, selection, calibration, and PPC bindings.
- `feature_registry.csv` and `panel_schema.csv`: predictor definitions.

Its workflow-bound active source is
`Ink_Tafel_Study/outputs/current_97_ir_compensation_corrected_v2_20260724/`.
The electrolyte distribution is 90 alkaline, 5 acidic, and 2 neutral.

The active iR model feature is binary: 38 `corrected` and 59
`not_corrected`. Source evidence remains separate: 38 Sheet2 values are `是`,
18 are `否`, 40 begin with `未报告`, and Record 28 retains the raw
`无法核实（全文不可访问）` and `unverifiable` evidence state. Consequently,
the 59 model-level `not_corrected` records must not be described as all
literature-reported non-corrections. Record 28 is `not_corrected` only for
modeling, with decision basis
`user_confirmed_unverifiable_record_means_not_corrected`.

The active derived evidence paths are:

- Feature reduction:
  `RESULTS/04_WORKBOOKS/posterior_feature_reduction_all97_ir_compensation_corrected_v2_20260724/`
- Formal classification:
  `RESULTS/04_WORKBOOKS/posterior_cardinal_all97_v4_ir_compensation_corrected_20260724/`
- Accuracy/label diagnostic:
  `RESULTS/04_WORKBOOKS/posterior_cardinal_accuracy_diagnostic_all97_ir_compensation_corrected_20260724/`

The frozen v4 contract is
`Ink_Tafel_Study/config/contracts/posterior_cardinal_all97_v4.yaml`, SHA256
`dd93d316610201f4b03e676710b5315075b9728b77f3102da2df4d41c82dd8fe`.
The completed v2 three-state-iR run is superseded history; v3 is interrupted
audit history.

## Target

The sole active response is a robust Bayesian local-line apparent slope fitted
in the lowest-potential supported increasing-current interval at
`eta >= 0.15 V`.

| Selection route | Records | Target available |
|---|---:|---:|
| Strict observed-current progression | 95 | 95 |
| Quantization-aware PAVA fallback | Records 23 and 74 | 2 |
| Total | 97 | 97 |

The fallback uses the same local-line estimand. Selected-model kinetic slopes,
Equation 2, fixed-current slopes, and exact-2 mA diagnostics are not active ML
responses.

## Predictor and validation policy

- Context includes catalyst, selected catalyst loading, electrolyte,
  measurement conditions, and binary iR compensation status.
- Ink panels contain registered formulation descriptors.
- Imputation, encoding, scaling, tuning, and model selection occur only inside
  grouped inner CV.
- The formal posterior-cardinal primary population is all 97 records in 80
  connected groups.
- The study is associational/predictive. Unverified laboratory assignments
  prevent a definitive lab-held-out claim.

## Completed formal result

At the primary ±20% definition, the fold-local prior soft log loss/Brier was
`1.336442/0.200127`; `context_core` was `1.341612/0.204016`. The
context-minus-prior log-loss delta was `0.005169`, 95% connected-group
bootstrap CI `[-0.012846, 0.023826]`. Context did not beat the prior, none of
the six formal single-feature increments passed, and no adjusted probability
curve was released.

Primary context modal accuracy was `0.247423`, posterior-expected hard
accuracy was `0.304528`, and the posterior-expected oracle ceiling was
`0.586126`. Ninety-six of 97 context predictions exceeded the `0.90`
uncertainty threshold. Do not substitute a random-split benchmark, a favorable
subset, or a target-derived feature for the registered connected-group
soft-label analysis.
