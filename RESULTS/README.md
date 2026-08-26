# Current paper results

`RESULTS/` contains the active target evidence, the
`PRESTO_policy_v2_complete` paper analysis, and its individual-feature
interpretation.
All alternative model runs are recoverable under
`archive/project_cleanup_pre_presto_policy_v2_complete_20260730/`.

## Directory map

- `01_PPC_REVIEW/`: 97 hash-bound Bayesian local-line PPC PNGs and the human
  review table. Mo approved 97/97 on 2026-07-23.
- `02_TAFEL_CURVE_QC/`: 97 deterministic curve-QC PNGs and compact tables.
- `03_TARGET_COMPARISON/`: all-97 target distribution and the 68-record
  literature comparison; PNG is the only retained image format.
- `04_MODEL/PRESTO_policy_v2_complete/`: current probability engine and
  policy-v2 artifacts.
- `05_Feature_importance/`: nine model inputs evaluated one-by-one by
  stage-aware outer-test permutation reliance, plus cross-fitted ALE response
  shapes for the two continuous formulation inputs.
- `06_REPORT/`: concise source-backed HTML report and its artifact source.
- `Data/`: two 97-row human-readable exports.

## Evidence roles

The probability engine, binary High-slope alert, and downstream alert-first
three-class decision are separate result layers. Policy-v2's F0.5 utility and
mean-margin aggregation were selected after inspection of the closed
outer-OOF results, so its operating metrics are conditional on that selected
rule. See `../WORKFLOW.md` for the complete sequence and metric labels.

The current `RESULTS/` tree permits only PNG raster images. PDFs and SVGs from
earlier publications remain intact in the cleanup archive.
