# Preregistered study protocol

Frozen data/schema version: 2026-07-19 (`study.version: 3.2.0`)

Data0718 amendment: the reviewed `Data_0718.xlsx` integration package replaces
the legacy formulation table for modeling. The amendment applies the
user-confirmed `sr042_v1 -> record 42`, `sr042_v2 -> record 43` mapping, removes
duplicate `sr050` from the modeling grain, carries the three-state literature
iR review into context, and uses the 97/97 best-available dielectric proxy with
an explicit 31-record estimate indicator. Immutable curve-level Bayesian
evidence is reused by `curve_id` and hash; no source posterior is edited.

Property-comparison amendment: 2026-07-17, adopted before any formal outer
results were generated. The amendment corrects the property-panel reference so
that a property increment cannot also introduce non-solvent ink-amount terms.
It does not change the primary `context_plus_ink - context` estimand, targets,
folds, model families, or selection procedure.

Curve-QC amendment: 2026-07-18, adopted before registered outer evaluation.
On the selected acquisition branch ordered by increasing potential, contiguous
positive-current runs are tested using the registered minimum-bin,
potential-span, log-current-span, and positive-Spearman gates. The first run
passing every gate establishes the reliable positive-current region; a
nonpositive point after that run begins excludes the curve. Before reliable
onset, nonpositive points are recorded as left-censored status and isolated
small positive runs are recorded as pre-reliable onset; neither enters the
log-current fit. Because curve-specific detection limits are unavailable, this
status is not treated as a formally modeled censored likelihood. Weak positive rank
association (`0 < rho < 0.9`) is review-only. This amendment removes the former
35%-of-potential-position rejection and the 20% nonpositive-fraction demotion;
the fraction remains descriptive. The QC amendment changes the eligible curve
set and therefore requires a new deterministic refit, new workflow-bound NUTS
evidence, and new named PPC review before registered evaluation.

## Scientific question

The estimand is the change in out-of-group prediction error when ink features
are added to a model that already contains catalyst, electrode/loading,
electrolyte, rotation, and scan-rate context. The primary contrast is paired on
the same outer folds:

```text
MAE(context_plus_ink) - MAE(context)
```

A negative value favors incremental ink information. The unit of uncertainty
is the connected publication/laboratory/recipe group, not an individual
repeated OOF prediction.

This design estimates association and transferability. It does not identify a
causal ink effect, intrinsic kinetics, or reaction mechanism from literature
data alone.

## Population and targets

- Primary population: records measured in KOH or NaOH (90/97 source records).
- Sensitivity population: all 97 records (5 acidic and 2 neutral records added).
- Primary response: the complete selected model, including background and
  plateau terms, is bracket-inverted to locate the potential at which total
  fitted current reaches exactly 2.0 mA cm^-2. The inversion is allowed only
  within observed current and potential support. The response is the local
  latent-kinetic `dE/dlog10(j_kinetic)` at that potential. The complete-model
  apparent `dE/dlog10(j_total)` is retained as a diagnostic only.
- Sensitivity A: reliable single-regime slope or the low-potential/low-current
  branch for a potential-dependent curve.
- Sensitivity B: reliable single-regime Bayesian slopes only.

The response is fitted as `log10(slope)` and prediction errors are reported on
the original mV dec^-1 scale. Boundaries at 90 and 122 mV dec^-1 are used only
to summarize posterior probabilities; they are not ML labels.

For a two-regime curve, “low branch” is defined by potential/current ordering,
never by selecting the numerically smaller fitted slope.

## Data provenance and exclusions

The active formulation source is `Data_0718.xlsx`, consumed through the
hash-validated Data0718 integration package. Raw workbook values are preserved
alongside normalized values and decisions. For record 35, the workbook's
`200000 uL` value remains in the audit field and the user-confirmed curated
value is `200 uL`; the source workbook is not overwritten. The former
`Data_ink_cleansed_0520_v3.xlsx` and `Data_ink_0523.csv` inputs remain frozen
legacy comparison sources and never provide active predictors.

iR is a three-state categorical context feature:
`reported_corrected`, `reported_not_corrected`, and
`not_reported_or_unverifiable` (38/18/41 records). The sparse numerical
compensation fraction is sensitivity-only because 73/97 values are missing.
The workflow performs no inferred correction and does not describe any target
as an iR-free intrinsic slope.

Curves that fail QC, remain unreliable/ambiguous, or disagree across variants
remain in registries with a named exclusion reason. A target unsupported by the
selected curve model is not propagated.

## Feature panels

Panels are fixed before evaluating new outer-fold results:

1. `dummy`
2. `catalyst_only`
3. `ink_only`
4. `conditions_only`
5. `context`
6. `context_plus_ink_amounts` (context plus all non-solvent ink amounts)
7. `context_plus_ink`
8. `context_plus_ink_process`
9. `context_plus_property_proxy_core` (viscosity, surface tension, density)
10. `context_plus_property_proxy_4p_source_backed` (strict dielectric complete cases)
11. `context_plus_property_proxy_4p_estimated` (legacy panel ID for the active
    best-available dielectric value plus its estimate indicator)

The primary ink representation contains one coordinate for each physical
quantity: catalyst concentration, ionomer concentration, Nafion/solvent ratio,
conductive-agent presence/dose, and nonredundant solvent-composition
coordinates. The context includes active catalyst identity/support, selected
catalyst loading, electrolyte identity/molarity, rotation, scan rate, and the
three-state iR field. Solvent
property proxies replace composition coordinates; they are never included
together. Proxies are not claimed to be measured catalyst/Nafion ink
properties. The strict four-property comparison fits its own
`context_plus_ink_amounts` reference on exactly the same complete-case records.
The best-available dielectric panel is enabled only for the explicit versioned
status `eligible_user_approved_with_estimate_indicator`. It contains 66 strict
values and 31 estimates, plus a 0/1 estimate flag. This approval does not claim
that estimates are measured or that the earlier Bruggeman validation threshold
passed; unrecognized status values still fail closed. Drying method,
temperature, and time are dropped from modeling because their primary-scope
missing ratios are 72--92%. Sonication time (24% missing) appears only in the
process sensitivity panel, with imputation learned inside inner grouped CV.

The amended property contrasts answer two different questions and must not be
combined:

1. Property increment: each core/strict property panel is compared with
   `context_plus_ink_amounts`, so catalyst/electrochemical context and catalyst
   concentration, Nafion/solvent ratio, and conductive-agent presence/dose are
   held fixed. Complete-case and surface-exclusion companions use the identical
   retained records and saved outer/inner fold assignments.
2. Representation: `context_plus_property_proxy_core` is compared with
   `context_plus_ink` on identical records/folds. This asks whether viscosity,
   surface tension, and density proxies predict better than raw solvent
   composition coordinates; it is not an incremental property-effect estimate.

The two IPA/water surface-tension proxies whose target mole fractions are
approximately 0.5561 and 0.8087 carry the explicit
`eligible_source_backed_medium_confidence` status. Whenever the core property
panel is evaluated, the workflow automatically repeats that comparison after
excluding all records mapped to those two compositions. Its
`context_plus_ink_amounts` reference uses the identical excluded-record subset
and the same saved outer and inner fold assignments.

## Models and selection

Registered candidates are mean/median dummy regression, Bayesian Ridge,
distance-weighted Gower kNN, and shallow/minimum-leaf Extra Trees. Gower blocks
are mutually exclusive. Hyperparameters, imputation, encoding, scaling, and any
distance weights are learned only within inner training folds. If models are
within one standard error, the structurally simplest is selected.

## Validation

- Group: connected component formed by publication, verified laboratory, and
  recipe hash. Unknown laboratories are not collapsed into one group.
- Outer evaluation: saved 10 x 5-fold shuffled grouped splits.
- Inner selection: 4-fold grouped CV.
- Primary metric: MAE; secondary metrics: RMSE, median absolute error,
  Spearman correlation, and R².
- Repeated OOF values are first aggregated per record. Uncertainty is then
  estimated with 2,000 connected-group bootstrap replicates.
- Target sensitivity uses 100 synchronized posterior/functional draws where
  available.
- 2024+ is a historical backtest, not an untouched test set. Literature added
  after the 2026-07-16 freeze is the prospective validation set.

## Interpretation gate

Importance, ablation, solvent-substitution effects, ALE-like summaries, and
neighbor cases may be discussed as mechanistic hypotheses only when direction
is stable across targets, group splits, and model families and is not driven by
one laboratory, catalyst, or electrolyte. Otherwise the result is explicitly
exploratory or negative.

The registered importance diagnostic jointly permutes each mutually exclusive
block, and separately masks that block using the estimator's fitted missingness
policy (train-fold imputation for additive/tree pipelines; block omission for
missing-aware Gower distance), on the outer
test fold only. The outer-test response is used only for the post-hoc MAE
change; no importance result enters selection. Stability requires the three
alkaline targets, all registered model families, repeated-split direction, and
supported laboratory/catalyst/electrolyte strata. Unverified laboratory IDs
make the laboratory component not estimable and therefore prevent a full gate
pass. Composition-conserving solvent substitutions are released only after the
solvent block passes every component. Neighbor cases require Gower kNN to be
the unique one-SE selection in every complete primary outer-training fold.

For the amended property analysis, the registered importance panel is
`context_plus_property_proxy_4p_estimated`, the historical name of the
best-available panel. The viscosity, surface-tension, density, and dielectric
proxies remain a correlated property representation; the estimate indicator
is reported separately. Any separately reported
single-property permutation is only a conditional prediction sensitivity in
the presence of correlated proxies; it is not a marginal, causal, or
mechanistic property effect.
