# Ink formulation–Tafel agent guide

不要恭维用户；始终实事求是，尊重客观事实。

Last synchronized: 2026-08-15 (Asia/Tokyo)

## Project purpose

This repository supports the Ink formulation–Tafel paper. The canonical
scientific chain is `WORKFLOW.md`; do not recast the repository as a standalone
ML product.

```text
source records + digitized curves + solvent properties
-> Bayesian apparent-Tafel posterior
-> posterior-soft Low / Intermediate / High regions
-> connected-group nested CV
-> PRESTO High gate + direct-Gower conditional branch
-> post-hoc policy-v2 alert
-> OOF metrics -> permutation reliance -> ALE -> paper
```

## Source of truth by question

| Question | Authority |
|---|---|
| Which analysis is current? | `CURRENT_MODEL.yaml` |
| What is the paper workflow? | `WORKFLOW.md` |
| What numbers and hashes were produced? | active artifact plus its QA/manifest |
| What method and evidence role was registered? | the corresponding contract in `Ink_Tafel_Study/config/contracts/` |
| What language is currently in the paper? | `../MS/Tafel/Tafel_manuscript_v3.2_20260813.docx` |

The manuscript must agree with the first four sources; historical protocols do
not override the active pointer.

## Canonical paths

| Stage | Path |
|---|---|
| Formulation/experiment source | `Data/Data_0718.xlsx` |
| Digitized curves | `Data/Data for refitting/Tafel_fitting_0703.xlsx` |
| Solvent-property evidence | `Ink_Tafel_Study/config/property_*.csv` |
| Processed 97-record snapshot | `Data/canonical_97_ir_compensation_corrected_v2_20260724/` |
| Integrated records/targets/groups | `Ink_Tafel_Study/outputs/current_97_ir_compensation_corrected_v2_20260724/` |
| Bayesian target evidence | `Tafel_refitting/outputs/20260723_bayesian_local_line_formal_target_v2/` |
| Human PPC review | `RESULTS/01_PPC_REVIEW/ppc_review.csv` |
| Probability engine and policy | `RESULTS/04_MODEL/PRESTO_policy_v2_complete/` |
| Permutation reliance and ALE | `RESULTS/05_Feature_importance/` |
| Technical report | `RESULTS/06_REPORT/report.html` |
| Manuscript | `../MS/Tafel/Tafel_manuscript_v3.2_20260813.docx` |
| Historical evidence | `archive/` and `../MS/Tafel/archive/` |

## Fixed analysis facts

- 97 records from 88 papers form 80 connected groups.
- The active registry has 97 curves; retired duplicate `sr050` is not a 98th
  record.
- Each record has 8,000 posterior slope draws from 16 coordinate/window
  perturbations; one record remains one analysis sample.
- The response is the first-supported Bayesian Student-t local-line apparent
  slope. Records 23 and 74 use the registered PAVA support construction and
  the same estimand.
- The three paper labels are Low-slope `<84.8528`, Intermediate-slope
  `84.8528-144.0`, and High-slope `>144.0 mV dec-1`.
- Validation is 10 x 5 connected-group outer CV with four grouped inner folds.
- The probability engine is PRESTO High gate plus direct-Gower conditional
  Low/Intermediate assignment.
- Policy-v2 is a post-hoc action layer. Split-level penalty/threshold choices
  use inner OOF; F0.5 utility and mean-margin aggregation were chosen after
  inspecting the closed outer-OOF results.

## Reporting rules

Keep three result layers distinct:

1. probability quality: log loss, Brier, and probability argmax summaries;
2. binary High-slope alert: recall, precision, and FPR;
3. downstream alert-first three-class decision: accuracy, balanced accuracy,
   and macro-F1.

For policy-v2, describe the reported operating metrics as record-aggregated
connected-group OOF development estimates conditional on the selected policy.
Do not relabel 0.742 as binary-alert accuracy: it is downstream three-class
accuracy. The corresponding alert counts are recall 4/8, precision 4/6, and
FPR 2/89.

Use paper labels Low-slope, Intermediate-slope, and High-slope in prose.
Internal fields `low_60_side`, `120_side`, and `high_off` are implementation
names and should be mapped once, not used as the manuscript vocabulary.

## Write and archive boundaries

- Do not edit the two immutable trees under
  `RESULTS/04_MODEL/PRESTO_policy_v2_complete/`; their expected hashes are in
  `CURRENT_MODEL.yaml`.
- Do not edit completed target artifacts, artifact manifests, contract files,
  or hash-bound PPC evidence.
- Only a named human reviewer may edit `ppc_approved`, `ppc_reviewer`,
  `ppc_review_date`, or `ppc_review_note` in the active PPC review table.
- Do not combine predictions, posterior draws, PPC decisions, or metrics from
  different dated packages.
- Do not promote an archived analysis into the paper mainline without an
  explicit change to `CURRENT_MODEL.yaml` and `WORKFLOW.md`.
- Write reruns to a new output directory. Publication directories in
  `RESULTS/` are not scratch space.
- Do not use `git clean`, `git reset`, or the tracked/untracked state to decide
  scientific relevance; much of the active lineage is currently untracked.

## Entry points and checks

Read-only active validation:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python validate_active_project.py
```

Focused active tests:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=Ink_Tafel_Study/src \
.venv/bin/python -m pytest -p no:cacheprovider -q \
  Ink_Tafel_Study/tests/test_presto_ordinal.py \
  Ink_Tafel_Study/tests/test_posterior_cardinal_contiguous_threeclass_presto_policy_v2.py
```

The frozen policy contract retains its historical default parent path. Any
policy replay must explicitly pass
`--parent-run RESULTS/04_MODEL/PRESTO_policy_v2_complete/probability_engine`
and a new `--run-dir`.

`Tafel_refitting/run.sh` is preserved as generator history, but its original
hash-bound inputs are no longer all at the live paths. Use the frozen target
artifact as the current paper source; do not present the default shell command
as a complete current reproduction.

Full analysis history is in `Ink_Tafel_Study/docs/ANALYSIS_HISTORY.md`.
