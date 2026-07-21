# Canonical 97-record ML readiness

Verified: 2026-07-19

## Decision

The dataset and code are structurally ready for ML. The only remaining gate for
formal performance evaluation is named human PPC review (currently 0/97).

## One active dataset

`Data/canonical_97/` is the sole modeling source:

- `master.csv`: 97 complete audit-rich records.
- `ml_ready.csv`: 97-row best-available training export.
- `target_registry.csv`: 291 rows, three registered targets per record.
- `posterior_draws_at_2mA.csv.gz`: uncertainty draws for the 89 supported exact
  2 mA targets.
- `feature_registry.csv` and `panel_schema.csv`: predictor definitions.

The electrolyte distribution is 90 alkaline, 5 acidic, and 2 neutral. iR status
is complete as a three-state categorical variable: 38 reported corrected, 18
reported not corrected, and 41 not reported/unverifiable. Best-available
dielectric is present for 97/97 records; 31 values carry an estimate flag.

## Targets

| Target | Eligible | Alkaline eligible |
|---|---:|---:|
| Exact 2 mA local latent-kinetic slope | 89 | 84 |
| Low-potential/low-current slope | 91 | 85 |
| Reliable single-regime slope | 65 | 60 |

The compact `ml_ready.csv` uses the exact 2 mA target where supported (89 rows)
and a clearly flagged eligible single-regime fallback for the remaining 8 rows.
Formal registered comparisons still evaluate targets separately and use the
exact-2 mA alkaline analysis as primary.

## Predictor and validation policy

- Context includes catalyst, selected catalyst loading, electrolyte,
  measurement conditions, and three-state iR status.
- Ink panels contain nonredundant formulation descriptors.
- Features above 40% missing are dropped from primary analysis; 20–40% missing
  features are sensitivity-only.
- Imputation, encoding, scaling, tuning, and model selection occur only inside
  inner grouped CV.
- The study is associational/predictive; unverified lab assignments prevent a
  definitive lab-held-out claim.

## Next step

Complete `RESULTS/01_PPC_REVIEW/ppc_review.csv`, update its registered SHA256 in
`Ink_Tafel_Study/config/study.yaml`, rerun `refit` in
`Ink_Tafel_Study/outputs/current_97`, verify 97/97 approval and target counts
89/91/65, then run `evaluate` and `report`.
