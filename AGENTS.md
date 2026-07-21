# Ink formulation–Tafel workspace guide

Last verified: 2026-07-19 (Asia/Tokyo)

## Canonical state

- The entire active workflow uses 97 records / 97 curves.
- `Data/canonical_97/` is the only active modeling dataset.
- `Data/canonical_97/ml_ready.csv` is the compact 97-row ML export.
- `Ink_Tafel_Study/outputs/current_97/` is the only retained study run.
- `sr050` is the confirmed duplicate and is retired; do not recreate a 98th
  active record or curve.
- Record 35 uses the reviewed 200 uL value under correction
  `DATA0718-CORR-001`; the source `200000` entry is treated as a typographical
  error and remains preserved in the source-raw field.
- Deterministic refitting binds the raw workbook to the same canonical IDs and
  validates 97/97 curves as fit-eligible.
- Named human PPC review is the only remaining blocker before formal ML
  evaluation; it is currently 0/97 complete.

## Human review

`RESULTS/01_PPC_REVIEW/ready/` contains 97 materialized images. In
`RESULTS/01_PPC_REVIEW/ppc_review.csv`, edit only:

```text
ppc_approved
ppc_reviewer
ppc_review_date
ppc_review_note
```

Use a named human reviewer and ISO-8601 date. Do not let an AI self-approve
PPCs. After review, update the registered review SHA256 in
`Ink_Tafel_Study/config/study.yaml` and rerun `refit`.

Human-facing PPC and QC image names follow
`record_NNN__curve_<curve_id>__<artifact>.png`. `record_NNN` is the canonical
1–97 record; `curve_id` is an immutable evidence key. In particular,
Record 42 = `sr042_v1` and Record 43 = `sr042_v2`.

## Active workflow

```bash
./Ink_Tafel_Study/run.sh curate --run-dir Ink_Tafel_Study/outputs/current_97
./Ink_Tafel_Study/run.sh refit --run-dir Ink_Tafel_Study/outputs/current_97
./Ink_Tafel_Study/run.sh evaluate --run-dir Ink_Tafel_Study/outputs/current_97
./Ink_Tafel_Study/run.sh report --run-dir Ink_Tafel_Study/outputs/current_97
```

Target counts are 89 exact-2 mA, 91 low-potential/low-current, and 65 reliable
single-regime. The exact-2 mA alkaline primary count is 84.

## Exact-2 mA target flow

`Data/canonical_97/target_registry.csv` is authoritative for target membership.
For the primary row, require all of:

```text
target_name == b_refit_at_2mA_mV_dec
target_eligible == True
posterior_target_supported == True
```

This gives 89/97 supported Bayesian targets. Do not use
`bayesian_primary_provisional_eligible` to recreate this cohort: that legacy
field still contains the retired categorical-regime gate and returns 83 rather
than 89 records. Categorical regime classification is audit-only for a
continuously supported exact-2 mA target.

The registered Bayesian calculation is:

1. Fit the QC-selected curve with the selected complete Bayesian model.
2. Within observed support, invert the complete model at total current density
   2 mA cm^-2; never extrapolate to reach the target.
3. At that inferred potential, evaluate the local latent-kinetic
   `dE/dlog10(j_kinetic)` for each synchronous posterior draw whose inversion
   is supported inside the observed range.
4. Require at least 0.80 posterior-draw support, discard unsupported draws
   without extrapolation, and store the supported-draw posterior median and
   interval as the exact-2 mA target.

In `Data/canonical_97/posterior_draws_at_2mA.csv.gz`,
`local_slope_mV_dec` and `kinetic_slope_mV_dec` are identical and represent the
registered Bayesian target. `apparent_slope_mV_dec` is the derivative of the
complete modeled observation curve, is diagnostic only, and is not the raw
local apparent-slope comparator defined below.

## Raw-observation local comparator

Keep the Bayesian target unchanged. For an observation-facing comparison at
2 mA cm^-2, fit a separate ordinary least-squares slope directly to the
QC-selected digitized observations using this fixed rule:

1. Use only original points marked `used_for_log_fit` by
   `Tafel_refitting/src/tafel_refit/preprocess.py`.
2. Require the current-density axis and require 2 mA cm^-2 to be bracketed by
   observed points; do not convert the four `A g^-1_Ir` curves.
3. Select the log-symmetric 1--4 mA cm^-2 window around 2 mA cm^-2.
4. Collapse exact duplicate current levels to their median observed potential
   so pixel duplicates are not given extra regression weight.
5. Require at least three unique current levels and at least 0.30 decade of
   actual log-current span in the window.
6. Fit `potential_raw ~ log10(current_raw)`; report `1000 * slope` as the raw
   local apparent slope in mV dec^-1.

For 93 curves the workbook header says only `Current density`; the mA cm^-2
scale is the reviewed workflow interpretation and is not encoded in that
header. The remaining four curves explicitly use `A g^-1_Ir` and must not be
silently converted or treated as current density.

This comparator is available for 91/97 records. Raw-local support is absent for
Records 23 and 74 because 2 mA cm^-2 lies above the observed current range, and
for Records 45--48 because their current unit is `A g^-1_Ir`. Records 50 and 91
have a raw-local fit but insufficient Bayesian exact-2 mA posterior support.
Therefore the paired Bayesian-versus-raw comparison contains 89/97 records.
The registered 91-record low-potential target is a different target; its equal
count must not be confused with the 91 raw-local fits.

Do not post-hoc delete weak local regressions. In the current comparison,
Records 4, 25, 31, and 70 have raw-local OLS R^2 below 0.90 and are retained
with a visual quality flag. Current paired diagnostics are Spearman rho 0.743,
median raw/Bayesian ratio 1.046, and median absolute relative difference 17.6%.
These values describe agreement only and do not redefine the ML target.

The reproducible comparison is:

```bash
MPLCONFIGDIR=/private/tmp/codex-mpl-cache \
  .venv/bin/python Ink_Tafel_Study/scripts/plot_latent_vs_apparent_2mA.py
```

Its only figure output is
`RESULTS/03_TARGET_COMPARISON/latent_vs_apparent_slope_at_2mA.png`.
The `latent_vs_apparent` script and PNG names are retained legacy filenames;
their current contents compare Bayesian kinetic-like slopes with raw local OLS
slopes, not with posterior `apparent_slope_mV_dec`.

## Fixed-current plan

- The planned fixed-current grid is 1, 2, 5, and 10 mA cm^-2.
- The 2 mA cm^-2 Bayesian kinetic-like target is the only current primary.
- The 1, 5, and 10 mA cm^-2 targets are deferred until the 2 mA ML workflow
  runs successfully; do not silently add them to the primary analysis.
- The raw local apparent slope is a comparator/sensitivity outcome, not a
  replacement for the Bayesian primary target.

## Scientific boundaries

- Exact-2 mA uses complete-model bracket inversion followed by the local latent
  kinetic slope; no extrapolation is permitted.
- Categorical regime probability does not block a supported continuous exact-2
  mA target.
- iR is the reviewed three-state field: 38 corrected, 18 reported not
  corrected, 41 not reported/unverifiable. Keep these three states separate in
  the primary analysis; do not recode unreported/unverifiable as uncorrected.
- Best-available dielectric is present for 97/97 records; 31 values are marked
  as estimates.
- Acidic and neutral records remain in the canonical dataset. The registered
  exact-2 mA alkaline cohort (84 records) is primary; other electrolyte scopes
  are retained for secondary/generalization analyses rather than dropped from
  the 97-row export.
- The primary comparison is paired `context_plus_ink - context` MAE on
  identical connected-group outer folds.
- The work is associational/predictive, not causal or mechanistic proof.
- Unknown labs are not pooled; results are not definitive lab-held-out
  validation until lab assignments are verified.
- Smoke metrics are structural diagnostics only.

## Validation

```bash
PYTHONPATH=Ink_Tafel_Study/src .venv/bin/python -m pytest -q Ink_Tafel_Study/tests
.venv/bin/python -m py_compile Ink_Tafel_Study/src/ink_tafel_study/*.py
bash -n Ink_Tafel_Study/run.sh

cd Tafel_refitting
PYTHONPATH=src ../.venv/bin/python -m pytest -q tests
../.venv/bin/python -m py_compile src/tafel_refit/*.py
bash -n run.sh
```

Post-cleanup baseline: 105 active Ink-study tests pass, 16 legacy-input tests
are explicitly skipped because their approved source artifacts were retired,
and all 21 Tafel-refitting tests pass. Both Python compilation checks and both
shell syntax checks pass.

Do not overwrite raw workbooks. Results must remain self-contained and must not
depend on deleted timestamped run directories.
