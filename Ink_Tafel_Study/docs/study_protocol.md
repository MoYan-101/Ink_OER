# Historical protocol and amendments

> Role note (2026-08-15): this file preserves the target protocol and the
> sequence of later analysis amendments. It is not the current paper
> navigation document. Use `../../WORKFLOW.md` for the current scientific
> chain and `../config/contracts/README.md` for contract roles.

Active target/schema amendment: 2026-07-23 (`study.version: 7.0.0`)

Active iR semantic revision: 2026-07-24 (`DATA0718-IR-SEM-001`)

The unique response is `b_bayesian_local_line_mV_dec`. Starting at
`eta = E_RHE - 1.23 V >= 0.15 V`, the primary selector finds the
lowest-potential interval with a positive entry current step, strictly
positive adjacent unperturbed current steps, and the frozen information and
linearity support. It fits one robust Bayesian Student-t local line
`eta ~ log10(current)` and pools equal draws across 16
coordinate/window-selection replicates.

If the strict selector has no supported interval, the only registered fallback
forms pool-adjacent-violators blocks from unperturbed current, gives each block
one equal-weight representative, requires a positive block-to-block entry, and
fits the same Bayesian local-line estimand. This calibrated fallback applies
to Records 23 and 74. Selected-model and Equation-2 values cannot be
substituted. No interpolation, extrapolation, or hard slope cap is allowed.

Data0718 amendment: the reviewed `Data_0718.xlsx` integration package replaces
the legacy formulation table for modeling. The amendment applies the
user-confirmed `sr042_v1 -> record 42`, `sr042_v2 -> record 43` mapping, removes
duplicate `sr050` from the modeling grain, carries the source literature iR
evidence audit alongside the user-confirmed binary model status
`corrected/not_corrected`, and uses the 97/97 best-available dielectric proxy
with an explicit 31-record estimate indicator. Immutable curve-level Bayesian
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

The record-level label is the pooled posterior median with a 95% draw interval.
Exact-2 mA functionals and complete-curve selected-model branches are archived
diagnostics and are excluded from labels, eligibility, fallback, uncertainty
scoring, and readiness gates.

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
- Primary response: Bayesian local-line target for all 97 curves. Ninety-five
  use strict observed progression; Records 23 and 74 use the registered
  quantization-aware fallback. The primary population is the 90 alkaline
  records.
- Sensitivity A: the same response across all 97 electrolyte scopes.
- Archived diagnostic only: the former exact-2 mA complete-model bracket
  inversion. It is absent from the active eta015 package and cannot alter an
  ML cohort.

The registered continuous response is fitted as `log10(slope)` and prediction
errors are reported on the original mV dec^-1 scale. The former 90/122
mV dec^-1 posterior-summary boundaries are archived and are not active ML
labels.

## Data provenance and exclusions

The active formulation source is `Data_0718.xlsx`, consumed through the
hash-validated Data0718 integration package. The active canonical snapshot and
workflow binding are
`Data/canonical_97_ir_compensation_corrected_v2_20260724/` and
`Ink_Tafel_Study/outputs/current_97_ir_compensation_corrected_v2_20260724/`.
Raw workbook values are preserved alongside normalized values and decisions.
For record 35, the workbook's `200000 uL` value remains in the audit field and
the user-confirmed curated value is `200 uL`; the source workbook is not
overwritten. The former `Data_ink_cleansed_0520_v3.xlsx` and
`Data_ink_0523.csv` inputs remain frozen legacy comparison sources and never
provide active predictors.

The active iR model feature is binary: 38 records are `corrected` and 59 are
`not_corrected`. This model status remains separate from the source evidence
audit: Sheet2 contains 38 `是`, 18 `否`, 40 values beginning with `未报告`,
and Record 28 with raw `无法核实（全文不可访问）`/`unverifiable`. The 59
`not_corrected` records must therefore not be described as 59
literature-reported non-corrections. Record 28 has model status
`not_corrected` only under the explicit decision basis
`user_confirmed_unverifiable_record_means_not_corrected`; its raw unverifiable
evidence state is preserved. The sparse numerical compensation fraction is
sensitivity-only because 73/97 values are missing. The workflow performs no
numerical iR correction and does not describe any target as an iR-free
intrinsic slope.

Curves that fail upstream QC remain in registries with a named exclusion
reason. Complete-curve model identity does not define the Bayesian local-line
target.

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

The primary ink representation contains catalyst concentration, ionomer
concentration, Nafion/solvent ratio, conductive-agent presence/dose, and all
five solvent fractions (acetone, water, ethanol, isopropanol, and methanol).
Methanol was added by explicit user amendment on 2026-07-22 after the initial
formal outer results. The five fractions are sum-constrained, so this full
composition representation intentionally retains one linearly dependent
coordinate. The context includes active catalyst identity/support, selected
catalyst loading, electrolyte identity/molarity, rotation, scan rate, and the
binary iR compensation-status field. Solvent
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

## Posterior-aware cardinal-classification amendment (2026-07-23)

After the Bayesian local-line target and all 97 PPC decisions were complete,
an independent exploratory `cardinal-classify` stage was added. It does not
retroactively replace the registered continuous-response evaluation and
cannot write inside `outputs/current_97`.

Each record's 8,000 posterior draws define descriptive soft probabilities for
linear neighborhoods around 30, 40, 60, and 120 mV dec^-1 plus
`off_cardinal`. Draws in overlapping bands are assigned to the nearest anchor
in log-slope space. Finite nonpositive draws are off-cardinal; nonfinite draws
fail. The posterior vector is a target-uncertainty summary, not a set of
independent training observations. The primary definition is ±20%; ±15%,
±20%, and ±25% are each evaluated through complete nested training as a label
definition sensitivity.

The supervised target is `low_30_40_like`, `60_like`, `120_like`, and
`off_cardinal`, with `q_low_30_40_like = q_30_like + q_40_like`. The estimator
first predicts cardinal versus off-cardinal and then the ordered conditional
`low/60/120` distribution. Candidate families are the training-fold class
prior, posterior-soft ordinal logistic, soft multinomial logistic, soft Gower
kNN, and shallow multi-output soft Extra Trees. The ordinal candidate applies
only to the conditional `low/60/120` stage because off-cardinal is not an
ordered slope region. The tree receives one row per record, so its
minimum-leaf constraint is record-level rather than pseudo-row-level. All
estimators consume posterior probability vectors through probability-weighted
objectives, direct multi-output fitting, or neighbor averaging.

The original `q_30_like` and `q_40_like` remain in the registry for
description and audit. A separate 30-versus-40 model is permitted only if its
frozen posterior-support gate passes in the alkaline population: each
subclass must contribute at least 5.0 effective posterior records and be
conditionally modal within at least 5 connected groups. The current evidence
fails that gate, so no separate low-subclass model is trained and no
independent 30-like predictive conclusion is allowed.

The primary population remains the 90 alkaline records; all 97 are a
generalization sensitivity. Outer 10 x 5 and inner 4-fold splits preserve
connected groups while balancing posterior class mass directly. The primary
metric is combined four-class soft log loss; multiclass Brier, gate and
conditional scores, conditional RPS, and `hierarchical_*` hard metrics are
secondary.

The primary scientific contrast remains `context_plus_ink` versus `context`
on identical folds. Its delta is augmented minus reference, so negative soft
log loss favors ink descriptors. Process and property panels are
sensitivities, and property coordinates replace rather than duplicate solvent
fractions. Their predeclared paired contrasts are process minus ink, property
minus non-solvent ink amounts, and property representation minus fractions,
using identical folds and connected-group bootstrap at the primary ±20%
definition. Clustering is outside this stage. The ±15% and ±25% definitions
rerun the complete primary `context` versus `context_plus_ink` analysis for
both the alkaline and all-97 populations. They are sensitivities and cannot
override the ±20% primary decision or select the final pipeline. Absolute log
loss is not compared across widths because label entropy and class mass
change; interpretation is restricted to within-width paired deltas and their
bootstrap intervals.

The stage authenticates 11 required formal-source files against frozen byte
hashes before copying them. It also requires the decompressed formal
posterior-draw CSV to match the canonical aggregate whose compressed byte hash
is recorded in target QA. Copied inputs are rehashed after validation and
again after modeling. A current-state before/after tree hash then verifies that
the formal source was not mutated during the run.

Outputs may be interpreted only as associations with apparent Tafel-slope
regions. They cannot identify a reaction mechanism or unique
rate-determining step.

Run the independent stage from the workspace root:

```bash
./Ink_Tafel_Study/run.sh cardinal-classify \
  --source-run Ink_Tafel_Study/outputs/current_97 \
  --run-dir RESULTS/04_WORKBOOKS/cardinal_hierarchical_width_sensitivity_20260723 \
  --n-jobs 4
```

## Historical all-97 reduced-panel posterior-cardinal v2 amendment (2026-07-24)

The first completed all-97 `posterior-cardinal-classify` run used the now
superseded three-state iR model representation. It remains historical evidence
and does not retrospectively change the meaning of the 2026-07-23
`cardinal-classify` artifacts. Its frozen contract and completed run are:

```text
config/contracts/posterior_cardinal_all97_v2.yaml
RESULTS/04_WORKBOOKS/posterior_cardinal_all97_v2_20260724/
```

The contract SHA256 is
`dc9888d54f2271ffd9f10267277480bbc57c98f57052bcf020a6b85de1b841b8`.
Version 2 froze `rare_min_frequency = 3` and deterministic threaded execution
after structural smoke and before any completed formal fit. Incomplete v1
attempts are archived under `archive/posterior_cardinal_attempts_20260724/`
and do not contribute scientific evidence.

All 97 records and 80 connected groups form the sole primary population.
Each record contributes one four-component soft response derived from its
8,000 posterior draws; draws and soft classes are never expanded into
pseudo-records. The response is
`low_30_40_like/60_like/120_like/off_cardinal`, with ±20% primary bands and
±15%/±25% label sensitivities. A shared 10 x 5 connected-group outer manifest
and four-fold grouped-inner manifests are used across all panels, models, and
widths. Each width receives a complete refit of preprocessing and models.

The release-controlling estimator is a two-stage Gaussian-prior MAP soft
logistic model. Its binary gate predicts cardinal versus off-cardinal, and
its conditional weighted softmax predicts `low/60/120`. This is deterministic
posterior-mode estimation, not MCMC or a full Bayesian coefficient posterior.
Soft Gower kNN is a predeclared secondary estimator. Hard/modal labels cannot
train, split, weight, tune, select, or release any model.

The completed run passed hash, population, grouping, fold-local preprocessing,
source immutability, and artifact QA. It contains 49,470 split-level OOF
prediction rows and 4,947 record-aggregated rows across eight panels, two
model families, and three widths.

At the primary ±20% definition:

- the fold-local prior had soft log loss/Brier
  `1.336442/0.200127`;
- primary `context_core` had `1.336841/0.201512`;
- context-minus-prior log loss was `0.000398`, 95% connected-group bootstrap
  CI `[-0.017114, 0.017799]`;
- all six formal augmented-minus-context deltas were positive and no
  augmented panel beat the prior;
- no formal feature passed the baseline, paired-CI, Holm, repeat-direction,
  and Brier release policy, so width consistency was not evaluated for
  release;
- the stopping decision was
  `negative_stop_no_augmented_panel_beats_prior`, with zero adjusted
  probability curves authorized or released.

Context modal accuracy was `0.268041`; the highest formal primary MAP modal
accuracy was `0.309278` for polarity. The secondary formal Gower maximum was
`0.360825` for ionomer/solvent ratio, and sensitivity-only conductive-agent
Gower reached `0.391753`. These are descriptive diagnostics only. Context
posterior-expected hard accuracy was `0.317432`; the posterior-expected oracle
ceiling was `0.586126`, so a target of `0.700` was mathematically impossible
under the uncertainty-respecting response definition. Mean context predictive
entropy was `0.957602`, and 96/97 records exceeded the `0.90` uncertainty
threshold.

The completed invocation, retained for provenance, was:

```bash
./Ink_Tafel_Study/run.sh posterior-cardinal-classify \
  --source-run Ink_Tafel_Study/outputs/current_97 \
  --run-dir RESULTS/04_WORKBOOKS/posterior_cardinal_all97_v2_20260724 \
  --n-jobs 4
```

The completed directory must not be overwritten. Reproduction runs from the
workspace root, retains the v2 contract, and changes only `--run-dir` to a new
or empty output directory. Results are
out-of-connected-group predictive associations, not causal formulation
effects, mechanisms, or unique rate-determining steps.

## Active iR-corrected all-97 posterior-cardinal v4 amendment (2026-07-24)

The active forward classification result incorporates the user-confirmed iR
semantics and is bound to:

```text
config/contracts/posterior_cardinal_all97_v4.yaml
Data/canonical_97_ir_compensation_corrected_v2_20260724/
Ink_Tafel_Study/outputs/current_97_ir_compensation_corrected_v2_20260724/
RESULTS/04_WORKBOOKS/posterior_feature_reduction_all97_ir_compensation_corrected_v2_20260724/
RESULTS/04_WORKBOOKS/posterior_cardinal_all97_v4_ir_compensation_corrected_20260724/
RESULTS/04_WORKBOOKS/posterior_cardinal_accuracy_diagnostic_all97_ir_compensation_corrected_20260724/
```

The v4 contract SHA256 is
`dd93d316610201f4b03e676710b5315075b9728b77f3102da2df4d41c82dd8fe`.
The completed v2 three-state-iR run is superseded history. The v3 attempt is
interrupted audit history and is not a scientific result. Version 4 corrects
the Record 28 audit-only confirmation flag; Record 28 already had model status
`not_corrected` in v3, so the v3-to-v4 change does not alter the scientific
predictor, target, posterior draws, groups, folds, or estimator.

At the primary ±20% definition, the fold-local prior had soft log loss/Brier
`1.336442/0.200127`, while primary `context_core` had
`1.341612/0.204016`. The observed context-minus-prior log-loss delta was
`0.005169`, with 95% connected-group bootstrap CI
`[-0.012846, 0.023826]`; context did not beat the prior. None of the six formal
single-feature increments passed the frozen baseline and incremental release
gates, and no adjusted probability curve was authorized or released. The
stopping decision remains `negative_stop_no_augmented_panel_beats_prior`.

Primary context modal accuracy was `0.247423`, and posterior-expected hard
accuracy was `0.304528`. The uncertainty-respecting posterior-expected oracle
ceiling remains `0.586126`, so `0.700` remains unattainable for this response
definition. Ninety-six of 97 primary context predictions exceeded the
prospective `0.90` normalized-entropy uncertainty threshold.

The completed active invocation was:

```bash
./Ink_Tafel_Study/run.sh posterior-cardinal-classify \
  --source-run Ink_Tafel_Study/outputs/current_97_ir_compensation_corrected_v2_20260724 \
  --run-dir RESULTS/04_WORKBOOKS/posterior_cardinal_all97_v4_ir_compensation_corrected_20260724 \
  --n-jobs 4
```

This v4 directory is immutable. Any reproduction must use a new or empty run
directory and preserve the same source and contract bindings.

## Cardinal feature/catalyst development amendment (2026-07-24)

The independent `cardinal-develop` stage fixes the ±20% hierarchical soft
target and no longer performs a joint recipe/model search as its active
analysis.

### Fixed Ir-family incremental comparison

The active comparison is restricted to alkaline `IrO2_plus_Ir` and exactly two
predeclared recipes:

1. `context_log`, the transformed electrochemical/measurement context;
2. `legacy_safe_compact`, which adds logged recorded ink descriptors plus
   water/organic balance, ethanol/isopropanol balance, and solvent entropy.

The single metallic-Ir record is included in `IrO2_plus_Ir` by the user's
2026-07-24 direction, while its original identity remains persisted. This
family merge does not assert the same phase, support, source, or catalyst
batch. Both recipes reuse identical 10 x 5 connected-group outer folds and
four-fold connected-group inner assignments. No target in an outer-test fold
may choose the recipe, feature set, or stacking weight.

Each recipe contains only a soft Gower kNN component and a soft multinomial
logistic component. Within every outer-training set, both components generate
one connected-group inner-OOF probability vector for every training record.
One bounded convex weight is fitted by soft log loss on those inner-OOF
probabilities. The two components are then refitted on the complete
outer-training set and combined with that frozen weight for outer-test
prediction. There is no Optuna search, joint recipe selector, Extra Trees,
CatBoost, XGBoost, SMOTE, or deep-learning candidate in this active analysis.

Composition zero replacement, median imputation, rare-level pooling,
constant-feature removal, scaling, and encoding are fitted separately inside
each training fold. Gower blocks remain disjoint. Raw solvent
identity/volume and all target/curve/fit/posterior/slope fields remain
prohibited. Acetone and methanol contribute only through the pooled compact
coordinates because connected-group support is inadequate for separate
interpreted effects.

### Pooled Ru/Ir partial pooling

A secondary analysis pools alkaline RuO2 and `IrO2_plus_Ir`. Both fixed
recipes reuse one pooled connected-group outer/inner manifest. Its two-stage
hierarchical Gaussian-prior softmax model shares global intercepts and feature
coefficients, while catalyst-family intercept and feature deviations receive
explicit shrinkage. Family deviations are training-mass centered. Each
experimental record contributes one fractional posterior-probability response;
the 8,000 target draws are never expanded into independent observations.

This implementation is a deterministic posterior-mode approximation fitted
with SciPy L-BFGS-B. It must be called a hierarchical Gaussian-prior MAP
approximation. It is not NUTS, MCMC, full posterior inference, or a basis for
posterior credible intervals. Feature construction and preprocessing are
refitted inside every inner and outer training fold.

### Uncertain output and method boundary

After repeated outer-OOF probabilities are aggregated once per record, the
fixed reporting policy assigns `uncertain` when normalized four-class Shannon
entropy exceeds 0.90. The threshold is preregistered and cannot use outer-test
features, outcomes, or performance. Full-coverage soft log loss and
multiclass Brier remain primary. Coverage, uncertain rate, and accepted-only
metrics are selective secondary summaries and cannot replace the
full-coverage result.

Clustering is not a supervised alternative in this stage. A separately
labeled Gower/k-medoids or consensus-clustering analysis may describe
formulation archetypes, but clusters cannot be used as mechanism labels,
rate-determining-step labels, or evidence of predictive performance. SMOTE,
deep learning, CatBoost, XGBoost, and enlarged boosting/tree searches are
excluded from the active ML line.

The orthogonal-kinetics registry is provenance-gated. Current source-verified
pH coverage, apparent-reaction-order coverage, and qualifying controlled
formulation coverage are all zero, so none enter training. The frozen binned
curve source is hash-bound and available for a future separately registered
slope-versus-potential auxiliary-outcome analysis. Slope information derived
from the same curve is forbidden as a predictor of that curve's cardinal
class.

```bash
./Ink_Tafel_Study/run.sh cardinal-develop \
  --source-run Ink_Tafel_Study/outputs/current_97 \
  --run-dir RESULTS/04_WORKBOOKS/cardinal_fixed_stack_hierarchical_20260724 \
  --n-jobs 4
```

## Fixed-data feature-association amendment (2026-07-24)

Because the evidence set is fixed at 97 records, predictor interpretation is
handled by an independent `feature-associate` stage rather than by another
unbounded feature/model search. This amendment does not change the registered
continuous-response evaluation or the cardinal workflows. It is exploratory,
associational, excluded from `all`, and follows five ordered operations.

### 1. Feature support and redundancy audit

The candidate universe is exactly the 28 deduplicated physical predictors
marked present in the hash-bound `registered_panel_schema.csv`. Identifiers,
provenance, curve coordinates, targets, target uncertainty, slopes, fitting
outputs, and model-selection fields cannot enter by scanning the wider records
table. For the single all-97 scope the audit records missingness, distinct
values, nonzero and category support across connected groups, within-group
variation, and numeric/categorical redundancy. Low support is an explicit
status, not a license to merge target information into feature engineering.

### 2. Posterior-aware association atlas

Each record appears once per registered feature with the formal Bayesian
local-line median and 95% target interval. Continuous targets may use a
logarithmic display with numeric mV dec-1 labels and the 30/40/60/120 reference
values, but the atlas has no fitted smoother. Per-feature marginal summaries
are descriptive only for all 97 records and, where supported, catalyst
families. They are neither adjusted effects nor screening tests that may
change the frozen panels.

### 3. Frozen low-dimensional panels

Before model evaluation, the context adjustment set and seven independent
single-feature increments are fixed:

- `context_core`: catalyst family, logged catalyst loading, logged electrolyte
  molarity, log1p rotation speed, logged scan rate, binary iR compensation
  status, and electrolyte scope;
- `context_plus_catalyst_concentration`: `context_core` plus logged catalyst
  concentration;
- `context_plus_ionomer_ratio`: `context_core` plus log1p ionomer/solvent
  ratio;
- `context_plus_water_organic`: `context_core` plus one water/organic log
  balance;
- `context_plus_ethanol_isopropanol`: `context_core` plus one
  ethanol/isopropanol log balance;
- `context_plus_viscosity`: `context_core` plus logged viscosity;
- `context_plus_polarity`: `context_core` plus one fold-local polarity
  coordinate from surface tension, density, and best-available dielectric;
- `context_plus_conductive_sensitivity`: `context_core` plus conductive-agent
  presence.

Every augmented panel adds exactly one engineered feature. The five raw
solvent fractions are pooled-only sources for the two composition balances;
they are not five independent supervised predictors. Surface tension,
density, and best-available dielectric are pooled-only sources for the
polarity coordinate. Composition and property coordinates never coexist in
one augmented panel. The conductive panel is a thin-support sensitivity and
is not eligible for an adjusted-effect curve.

The following registered fields are hard-excluded from supervised panels:
catalyst support, ionomer concentration, conductive-agent dose, electrolyte
identity, dispersion method, sonication time, drop volume, electrode area,
strict dielectric constant, and the dielectric-estimated flag. These
decisions are X-only and cannot change after seeing the target. All
imputation, zero replacement, category pooling, scaling, property PCA, and
constant-feature removal occur inside each outer-training fold.

### 4. Fixed blockwise grouped comparison

The training response is the log10 formal posterior median with one equal-
weight row per experimental record. Its 8,000 posterior draws are never
expanded into samples. Up to 100 fixed draw positions per record are used only
to score posterior-expected error and draw-direction stability without
retraining.

Each frozen panel receives exactly two estimators on identical 10-repeat,
5-fold connected-group outer splits:

- `bayesian_linear`: Bayesian Ridge linear regression;
- `gam_low_df`: a degree-1, three-knot additive spline with empirical-Bayes
  coefficient shrinkage and no automatic interactions.

The second name is a computationally accurate description, not a claim of a
full Bayesian GAM, MCMC, or posterior coefficient inference. Model family and
spline complexity are fixed, so no inner model/hyperparameter selection is
performed. The primary metric is posterior-expected MAE on the original
mV dec-1 scale. Repeated OOF predictions are aggregated once per record before
connected-group bootstrap.

The fixed contrasts are context minus a training-fold prior and each of the
seven `context + one feature` panels minus the same `context_core` prediction
on identical outer folds. Negative augmented-minus-reference
posterior-expected MAE favors that single feature. There is no outcome-driven
subset selection or Optuna recipe selection in this stage.

### 5. Adjusted-effect release gate

Only all-97 single-feature increments that pass the complete frozen gate may
emit cross-fitted g-computation effect curves. The primary Bayesian-linear
contrast must have a negative estimate and connected-group-bootstrap 95%
upper bound below zero; the augmented panel must also beat the prior; at least
80% of outer repeats and 90% of posterior-draw score replicates must improve;
and `gam_low_df` must corroborate with its own upper bound below zero. The six
effect-eligible formulation features receive the frozen one-sided Holm
adjustment. A GAM result alone cannot rescue a failed Bayesian-linear
contrast.

A failed block is retained in the release registry with its reason but has no
adjusted-effect rows or figure. A passed curve is still an adjusted
observational association over supported data, not a causal effect, reaction
mechanism, or rate-determining-step assignment.

Block validation is necessary but not sufficient for curve release. A
continuous feature must have at least four distinct training-fold levels.
For each fold, joint support is defined by block-balanced Gower distance, with
the 95th percentile of training leave-one-out nearest-neighbor distance as the
threshold. The same records must be supported in at least 80% of repeats at
every grid percentile, and this common set must cover at least 80% of all 97
records. Curves use training-fold percentile on the x-axis and the fold median
as reference; fold-specific engineered values are not averaged and mislabeled
as one fixed intervention. Categorical adjusted contrasts are withheld
because no common reference category was preregistered. A contrast that
passes prediction validation but has no eligible curve is recorded as
`passed_no_estimable_curve` and emits no effect rows or figure.

```bash
./Ink_Tafel_Study/run.sh feature-associate \
  --source-run Ink_Tafel_Study/outputs/current_97_ir_compensation_corrected_v2_20260724 \
  --run-dir RESULTS/04_WORKBOOKS/posterior_feature_reduction_all97_ir_compensation_corrected_v2_20260724 \
  --n-jobs 4
```

## Separate performance-optimization amendment (2026-07-22)

The completed run under this amendment used the superseded all-observed
target and is archived. It is historical evidence only; a future eta015 run
would require the current PPC/formal-readiness gate first.

After the registered outer results had already been inspected, a separate
development/internal `optimize` stage was authorized. It does not alter the
registered context-vs-ink estimand, fixed panels, one-standard-error rule, or
any artifact under `outputs/current_97`. Its purpose is to identify whether a
better point-regression pipeline can predict the Bayesian local-line response
before any new incremental-information or
mechanistic analysis is attempted.

The optimization candidate is the complete tuple

```text
feature recipe + fold-local numeric representation + target transform
+ model family + concrete hyperparameters
```

Every outer-training fold reuses one shared set of connected-group inner
splits for all candidates. The full tuple is selected by pooled inner OOF MAE
on the original mV dec^-1 scale, refitted on the outer-training records, and
then applied once to the untouched outer-test groups. Simplicity is used only
when inner MAE differs by no more than 0.1 mV dec^-1; the registered one-SE rule
is not used in this performance-first stage. The frozen data-independent
candidate catalog is persisted for every analysis and is identical across its
outer folds.

Primary feature recipes cross two context bases (measurement conditions alone
or catalyst plus measurement context), optional non-solvent ink amounts, and
six mutually exclusive solvent coordinates: none, five raw fractions,
fold-local four-coordinate ILR, four property proxies, fold-local property
PCA2, or `log(viscosity)` plus a fold-local polarity coordinate. Raw and
reasonable log coordinates compete. Two registered PCA2 recipes add at most
four interactions with log catalyst concentration and log ionomer/solvent
ratio. Sensitivity-only recipes cover fractions plus PCA2, the dielectric
estimate flag, and process features. A separate 66-record strict source-backed
dielectric complete-case sensitivity changes only the eligible cohort and
reuses the primary candidate catalog: on those 66 rows the best-available and
strict source-backed dielectric values are exactly identical, so duplicate
strict recipes are not given extra chances to win. Except for the explicitly named
representation sensitivity, raw fractions and property coordinates are not
mixed.

Model families are mean/median dummy, Bayesian Ridge, Ridge, Elastic Net, PLS
(1--4 components), Huber, median quantile regression, RBF-SVR,
distance-weighted Gower kNN, constrained Extra Trees, constrained Random
Forest, and strongly regularized CatBoost with depth 2--4. Identity
and log10 target coordinates compete; every prediction is inverted before
MAE selection. The frozen full-run catalog requires the pinned CatBoost
dependency and aborts rather than silently reshuffling candidates when it is
unavailable. Structural smoke mode intentionally evaluates a smaller model
subset and records the omitted families.

All source columns are selected by a fixed allowlist. Fold-local fitting owns
numeric imputation, categorical missing/rare pooling, ILR zero replacement,
property imputation/scaling/PCA, one-hot encoding, scaling, near-zero-variance
removal, target standardization, and model selection. Identifiers and grouping
columns are split metadata only. Targets, posterior intervals, branch/model
identity, curve coordinates, fits, PPC status, exact-2 mA diagnostics, and
provenance hashes are forbidden predictors.

The frozen canonical master currently has no verified `lab_group_id` column.
Connected components therefore use the available publication, recipe-hash,
and sample relations. Unknown laboratories remain independent by publication;
these results are not definitive lab-held-out validation.

For this optimization stage, the primary four-property numerical
representation deliberately uses the 97/97 best-available dielectric value
without supplying the estimate indicator to the model; the indicator is a
separately labeled sensitivity-only choice, as authorized in the optimization
plan. Thus 31 numerical dielectric values in the primary property candidates
are estimates even when the flag is absent from that candidate. This differs
from the registered formal `context_plus_property_proxy_4p_estimated` panel,
which always includes the flag, and must be stated in every optimization
report. The strict complete-case sensitivity uses only the 66 source-backed
dielectric values.

Headline performance is record-aggregated repeated OOF MAE, with RMSE, median
AE, R2, Spearman, top-quintile target MAE, prediction range, residual bias, and
calibration diagnostics. Connected-group bootstrap resamples the paired joint
selector and inner-selected dummy predictions. Fixed OOF predictions are then
rescored against synchronized posterior branch-slope draws without retraining.
Inverse-posterior-variance scoring is explicitly a score-only sensitivity with
a changed estimand; the primary fit gives every record equal weight and never
uses interval width as a feature.

The conclusion levels are:

- `Established improvement`: joint MAE is lower than dummy, the paired
  connected-group bootstrap 95% interval is below zero, and aggregated OOF
  R2 is positive;
- `Promising only`: point MAE is lower but the interval crosses zero or R2 is
  non-positive;
- `No useful predictive model`: joint MAE is not lower than dummy.

After nested evaluation, the same candidate catalog and grouped inner search
are run on all 90 alkaline records, and the winner is serialized as the final
full-data pipeline. Its quoted performance remains the nested selector's outer
OOF performance, never training fit and never a fixed combination chosen after
viewing outer results. Independent confirmation requires future publications
as a prospective connected-group holdout.

## Fixed-RBF feature-development amendment (2026-07-22)

The completed run under this amendment also used the superseded all-observed
target and is archived. The design remains documented, but no eta015
feature-development result exists.

After the joint pipeline optimization, a separate `feature-develop` stage was
authorized to isolate feature engineering from model choice. This stage does
not change the registered context-vs-ink comparison, its 90-record primary
scope, the canonical response, or any artifact under `outputs/current_97`.
For feature development alone, the primary population is all 97 records and
the 90 alkaline records form a sensitivity that cannot select the final
recipe. Electrolyte identity and molarity remain part of measurement context
so the five acidic and two neutral records can enter the shared model. The
property recipes are scientifically motivated encodings of solvent effects on
ink film formation and the measured Tafel slope; this stage tests which frozen
encoding gives the best out-of-group prediction under one fixed model.

The response is the posterior median of
`b_bayesian_local_line_mV_dec`. The training coordinate and estimator are frozen as
`log10(target)` RBF-SVR with `C=1`, `epsilon=0.05`, and `gamma=0.1`, without
additional target standardization; all selection scores are computed after
inversion to mV dec⁻¹. Records have equal fit weight. Posterior interval width
is not a predictor, and synchronous posterior draws rescore fixed OOF
predictions without retraining.

The primary catalog contains exactly eight named recipes rather than an
unrestricted subset search. Their precise columns and cumulative dependencies
are frozen in the run registry:

1. `context_core`: catalyst identity/type and loading, electrolyte identity
   and molarity, rotation rate, scan rate, and binary iR compensation status;
2. `context_plus_recorded_amounts`: context plus catalyst concentration,
   ionomer/solvent ratio, ionomer concentration, and conductive-agent
   presence, class, and dose;
3. `si_intensive_amounts`: intensive SI descriptors including log solid
   concentration (mg mL⁻¹), dilution (µL mg-solid⁻¹), deposited catalyst and
   total-solid doses (mg), ionomer-solution dose (µL mg-cat⁻¹), and log
   catalyst/total-solid loading;
4. `si_composition_summary`: alcohol and organic fractions, fold-local log
   water/alcohol ratio, solvent count, and Shannon composition entropy;
5. `composition_ilr`: five solvent fractions transformed after fold-local zero
   replacement into four ILR coordinates;
6. `property_lean`: log viscosity plus a fold-local polarity coordinate;
7. `property_physics`: kinematic viscosity `mu/rho` (m² s⁻¹), capillary
   velocity `gamma/mu` (m s⁻¹), and dielectric/polarity coordinate;
8. `property_interactions`: fold-local rare-pooled catalyst-type treatment
   contrasts by log dynamic-viscosity and polarity coordinates, log dynamic
   viscosity by log solid concentration, and capillary velocity by a
   fold-local zero-replaced log10 ionomer/solvent ratio. Log dynamic viscosity
   remains as a corresponding main effect.

Composition and property representations replace one another in the primary
catalog. Exactly three expanded recipe classes are sensitivity-only:
fractions plus properties together, process features, and
batch-size-dependent raw masses. `Solvent 1/2` identity and original volumes
are never predictors. Aggregate liquid/drop volumes may be read only to derive
concentration, dilution, and deposited-dose descriptors; they are not emitted
as primary raw-volume features.

All eight primary recipes use the same saved 10-repeat x 5-fold connected-group
outer assignments and the same four-fold grouped inner assignments within each
outer-training fold. Numeric median imputation, categorical missing/rare-level
pooling, encoding, scaling, zero replacement, ILR, polarity coordinates, and
all learned interactions are fitted only on inner-training data. The inner
selector minimizes pooled OOF MAE on the restored scale and chooses the
lower-dimensional recipe when MAE differs by less than 0.5 mV dec⁻¹. No model
or hyperparameter selection occurs. A Bayesian Ridge sanity comparator uses
the RBF-selected recipe in every outer fold but cannot influence selection.
Dimension here is the frozen logical feature-family count before fold-local
categorical expansion; the final pipeline specification records the actual
fitted columns and interaction contrasts.

After nested evaluation, the same grouped-inner recipe selection is run on all
97 records and the selected fixed-RBF pipeline is fitted and serialized. Its
quoted performance must remain the 97-record nested selector's aggregated
outer-OOF performance. Required outputs include repeated and aggregated OOF
predictions; MAE, RMSE, median AE, R2, Spearman, and high-tail MAE; connected-
group bootstrap intervals; per-fold recipe decisions and recipe/block
frequencies; Bayesian Ridge comparison; posterior-draw metric distributions;
the exact pipeline specification; and a formula/unit/source feature table.
A block is called a stable selection only when it occurs in at least 30 of 50
outer winners.

The feature-development decision is `Internally supported improvement` only
when nested OOF MAE is below the inner-selected dummy, the paired connected-
group bootstrap 95% interval supports improvement, and OOF R2 is positive.
A point improvement that misses either additional gate is `Promising only`;
failure to improve on dummy is `No useful predictive model`. If the final
condition applies, this stage does not expand the black-box model search.

Run the independent stage from the workspace root with:

```bash
./Ink_Tafel_Study/run.sh feature-develop \
  --run-dir Ink_Tafel_Study/outputs/fixed_rbf_feature_development_97_v1 \
  --n-jobs 4
```

The command requires a new or empty run directory and cannot modify the
canonical snapshot, `outputs/current_97`, or an existing optimization run.

## Validation

- Group: connected component formed by publication, verified laboratory, and
  recipe hash. Unknown laboratories are not collapsed into one group.
- Outer evaluation: saved 10 x 5-fold shuffled grouped splits.
- Inner selection: 4-fold grouped CV.
- Primary metric: MAE; secondary metrics: RMSE, median absolute error,
  Spearman correlation, and R².
- Repeated OOF values are first aggregated per record. Uncertainty is then
  estimated with 2,000 connected-group bootstrap replicates.
- Target sensitivity uses up to 100 pooled posterior local-line draws;
  exact-2 mA functional draws are excluded.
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
