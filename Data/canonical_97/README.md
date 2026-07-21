# Canonical 97-record dataset

This is the only active data source for modeling. It contains 97 unique records and 97 unique curves, including record 42 = sr042_v1 and record 43 = sr042_v2.

- `master.csv`: complete, audit-rich canonical data.
- `ml_ready.csv`: compact 97-row best-available training export.
- `target_registry.csv`: all three registered Bayesian target definitions.
- `bayesian_targets.csv`: one-row-per-record exact-2 mA evidence summary.
- `posterior_draws_at_2mA.csv.gz`: draw-level uncertainty for 89 supported exact-2 mA targets.
- `feature_registry.csv` and `panel_schema.csv`: registered predictor policy.

Formal evaluation remains blocked only by named manual PPC review.
