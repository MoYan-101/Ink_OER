# Data map

The data are deliberately separated by role. Frozen source paths are retained
to preserve hashes and reproducibility; this README provides the clear
raw/processed distinction without renaming those inputs.

## Raw source data

- `Data_0718.xlsx`: 97 formulation and experimental records from 88
  publications.
- `Data for refitting/Tafel_fitting_0703.xlsx`: legacy digitized Tafel-curve
  sheets; duplicate `sr050` is retired when mapped to the 97-record registry.
- `Data_ink_0523.csv`: legacy formulation-table provenance, not the active ML
  table.
- `../Ink_Tafel_Study/config/property_*.csv` and
  `../Ink_Tafel_Study/config/authoritative_property_measurements.csv`: solvent
  property registries.

Raw files are preserved as source evidence. Do not overwrite them during
cleaning; Record 35's raw `200000` value, for example, is retained while the
reviewed 200 uL correction is recorded downstream.

## Processed active data

- `canonical_97_ir_compensation_corrected_v2_20260724/`: the sole active
  canonical snapshot for ML; 97 records and 776,000 posterior slope draws.
- `../Ink_Tafel_Study/outputs/current_97_ir_compensation_corrected_v2_20260724/`:
  integrated records, targets, QA, and provenance used by the final model.
- `../Tafel_refitting/outputs/20260723_bayesian_local_line_formal_target_v2/`:
  formal machine evidence for the Bayesian local-line target.
- `../RESULTS/Data/`: two compact 97-row human-readable exports.

The active iR predictor has exactly two states: 38 `corrected` and 59
`not_corrected`. Raw reporting evidence remains separate.

## Supporting registries and provenance

- `provenance/`: reviewed source workbooks formerly mixed with model results.
- `orthogonal_kinetics/`: empty import-contract templates, not observed study
  data and not predictors in the final model.

The superseded three-state-iR canonical snapshot is recoverable under
`archive/project_cleanup_pre_presto_policy_v2_complete_20260730/`.

