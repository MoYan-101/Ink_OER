# Run artifact contract

> Role note (2026-08-15): this file documents immutable run structure across
> several analysis generations. Current paper artifacts are indexed in
> `../../WORKSPACE_MAP.md`; historical references to `RESULTS/04_WORKBOOKS`
> describe archived run locations.

Each `outputs/<run_id>/` directory is immutable after completion and contains:

```text
data/          canonical records, sources, curation log, curve registry/points
targets/       target registry, uncertainty, exclusions, Bayesian audit/queue
evaluation/    split manifest, inner selections, OOF predictions, metrics,
               paired panel deltas, group-bootstrap intervals, outer-test
               block perturbations, and interpretation release gates
figures/       configured figures and figure manifest; active publication is PNG-only
report/        result report and validation report
provenance/    resolved config, environment, input/code hashes and stage status
```

The active `config/study.yaml` freezes every non-output input with SHA256;
`config/study_ir_compensation_corrected_20260724.yaml` is its explicit
corrected-iR copy, while
`config/study_posterior_cardinal_v2_20260724.yaml` retains the historical v2
replay configuration. Directories use the location-independent
`sha256-relative-path-size-content-v1` tree digest.
The run writes actual and expected values to `provenance/input_manifest.json`
and aborts before curation if any registration is missing or mismatched.

`input_manifest.json` records ordinary files by SHA256 and directory inputs by
a deterministic recursive tree SHA256 over each relative path, byte size, and
file-content SHA256. `artifact_manifest.json` applies the same tree contract to
all run artifacts after the final report. Only the run-root manifest excludes
itself; a nested file with the same basename remains covered. Recomputing with
`verify_artifact_manifest()` must report no missing, unexpected, modified, or
internally inconsistent entries.

A stage is complete only when its status file is present and its acceptance
tests pass. Starting a stage invalidates stale downstream completion files and
the prior artifact manifest. A failed `all` chain records both the actual
failing substage and `stage_all.json=failed`; it cannot retain a completion
manifest. The existence of an output directory alone is not evidence of
success.

Registered (non-smoke) evaluation also requires formal selected-model NUTS and
named PPC approval for every fit-eligible curve in `target_qa.json`. Smoke
evaluation remains available for structural checks and must stay labeled smoke
when the report is generated in a later invocation. Smoke mode writes an
explicit `not_evaluated_smoke_mode` interpretation audit and does not generate
performance or interpretation figures.

`refit --run-bayes` writes only inside
`targets/bayesian_batch/deterministic_run_copy/bayes/`; it never writes into the
canonical deterministic run or `archive/`. The persistent human-editable file
is `targets/bayesian_batch/ppc_review.csv`. Each decision must include an
explicit approval, named reviewer, and ISO-8601 review date, and is bound to
the SHA256 values of the diagnostics, NetCDF, posterior summary, PPC image, and
chain/draw-synchronous selected-model slope artifact.
`ppc_review_required.csv` is regenerated as a pending-only view and must not be
edited. Re-running `refit` discovers the batch, preserves unchanged reviews,
and rebuilds the audit, targets, QA, and manifests. No review is auto-approved.

Formal evaluation fails closed if any eligible ML target lacks a
posterior-derived value. Each selected-model NetCDF is read chain/draw
synchronously. Constant-slope models contribute their sole kinetic slope and
the two-regime model contributes its model-coordinate low-potential branch;
the numerical minimum is forbidden. The resulting posterior-slope draw file is
hashed and bound to the named PPC decision. Exact-2 mA inversion artifacts may
remain in the same evidence package for audit, but are excluded from ML,
fallback logic, target-uncertainty scoring, and formal-readiness checks.

`outer_test_block_effects.csv` and `outer_test_block_importance.csv`, when
present, are post-hoc products of estimators fitted on outer-training data after
inner grouped selection. Their values must not be used for model selection.
`evaluation/interpretation/interpretation_artifact_manifest.csv` records
`not_estimable_from_saved_artifacts` whenever unperturbed OOF predictions do
not contain enough state for a requested interpretation product.

Required identifiers are `record_id`, `sample_record`, `publication_id`,
`lab_group_id`, `recipe_hash`, and `cv_group_id`. Every outer and inner split
must satisfy zero overlap in the connected `cv_group_id`.

Target/test-condition/curve-fit fields are prohibited predictors. At minimum,
the deny-list includes every column beginning with `b_`, `target_`, `y_`,
`posterior_`, `fit_`, `slope_`, or `overpotential`, plus potential-window,
change-point, and selected-model outputs.

## Independent performance-optimization run

The previously completed instance is archived with the superseded target.
This section defines the artifact contract only and does not assert that an
active eta015 optimization run exists.

`optimize` requires an explicit run directory and is deliberately excluded
from `all`. It binds `Data/canonical_97` directly and must not create, delete,
or modify any artifact under the registered `outputs/current_97` run. A
completed optimization run contains:

```text
registry/       frozen feature recipes, model grids, optional-model skips
analyses/       one directory per primary/sensitivity cohort, each with shared
                split manifests, candidate scores, selected pipelines, OOF
                predictions, metrics, group bootstrap and target-draw scoring
final_pipeline/ full-90 grouped inner search, exact pipeline specification,
                and serialized fitted pipeline
provenance/     canonical input hashes, resolved optimization config, code and
                environment manifests, and stage_optimize status
performance_decision.json
optimization_qa.json
performance_optimization_report.md
artifact_manifest.json
```

Every analysis persists its data-independent `candidate_catalog.csv` once and
reuses it on every outer fold. `inner_split_manifest.csv` is candidate-agnostic
and records the common inner validation assignment. `outer_selected_pipelines.csv`
contains the feature recipe, raw/log numeric coordinate, identity/log10 target
coordinate, model, parameters, inner MAE, and any near-tie simplicity decision
for each outer fold. Candidate failures remain in `inner_candidate_scores.csv`
with an error rather than being silently removed.

`oof_predictions.csv` contains the joint selector, an inner-selected dummy
selector, and fixed raw mean/median dummy baselines on identical outer tests.
Repeated predictions are aggregated once per record before metrics or
connected-group bootstrap. The final serialized model's performance must cite
the joint selector outer OOF rows, not in-sample predictions and not a
retrospectively chosen fixed candidate.

Optimization smoke mode is structural only: it uses one outer repeat, writes
`complete_smoke`, and may not be quoted as a scientific result. A full run must
give every eligible record exactly ten OOF predictions per role and must pass
the candidate-catalog reuse, group isolation, target-leakage, all per-analysis
posterior-draw score QA, and artifact manifest checks before
`stage_optimize.json` can say `complete`.

## Historical 2026-07-23 cardinal-classification run

`cardinal-classify` is a historical independent exploratory stage, requires a new or
empty explicit run directory, is excluded from `all`, and may not alter the
formal source run. It snapshots the exact `records.csv`, approved target
registry, posterior slope draws, target QA, Bayesian audit, PPC binding audit,
property-panel QA, and formal refit status before any modeling. Source and
snapshot hashes are persisted. All 11 required source files must match frozen
byte hashes, the decompressed draw payload must match the hash-registered
canonical aggregate, every copied input is rehashed after parsing and after
modeling, and the source-run tree hash is rechecked after the stage completes.

The run contains:

```text
inputs/         byte-identical formal source snapshot
registry/       frozen classic-value label rule, soft labels, support,
                four-class hierarchical targets, 30/40 support gate,
                feature panels, and property-panel gate
analyses/       ±20% alkaline primary/panel/all-97 analyses plus complete
                ±15% and ±25% context-vs-ink nested-CV sensitivities
final_pipeline/ full-data exploratory fit whose quoted performance remains OOF
report/         classification report with non-mechanistic caveats
provenance/     source binding, resolved config, environment, code, and status
```

`registry/label_widths/width_15`, `width_20`, and `width_25` each contain the
label definition, raw five-anchor labels, four-class hierarchical labels,
both support tables, the descriptive low-anchor subdivision, and its frozen
gate decision. Root `label_width_sensitivity_summary.csv` contains the
within-width paired results. The `final_pipeline` object in
`cardinal_classification_decision.json` must equal
`final_pipeline/exact_final_pipeline.json` exactly.

Every record remains one sample. Its 8,000 posterior draws are reduced to a
descriptive five-anchor vector over `30_like`, `40_like`, `60_like`,
`120_like`, and `off_cardinal`; draws are never treated as 8,000 independent
observations. The supervised target is the four-component vector
`low_30_40_like`, `60_like`, `120_like`, and `off_cardinal`, where the low
probability is exactly the sum of the retained 30-like and 40-like posterior
mass. The primary classic neighborhoods are frozen at ±20%, overlaps use
nearest log-anchor, finite nonpositive draws are off-cardinal, and nonfinite
draws fail.

The 30-like and 40-like probabilities are descriptive and auditable. A
separate 30-versus-40 model is permitted only when the frozen support gate
passes in the alkaline population: each subclass must contribute at least 5.0
effective posterior records and be conditionally modal within at least 5
connected groups. The current evidence fails that gate, so the artifact must
record an explicit not-trained status rather than manufacture separate
predictions.

Each analysis saves the shared soft-stratified connected-group outer and inner
manifests, candidate catalog and failures, one-standard-error selections, OOF
probabilities, record-aggregated probabilities, soft probability metrics,
calibration, expected confusion, paired panel deltas, connected-group
bootstrap, fold-level posterior class mass, contrast registry, and
model-selection frequency. A complete full run gives every eligible record ten
OOF predictions per required role. Smoke mode uses one repeat and is
structural only.

The primary score is combined four-class soft log loss. `off_cardinal` is not
ordinal, so posterior-soft ordinal logistic and RPS apply only to the
conditional ordered `low/60/120` stage. The primary paired delta is
`context_plus_ink - context`; negative values favor incremental ink
information. Process/property comparisons are explicitly sensitivity-only at
the primary ±20% definition and use paired process-minus-ink,
property-minus-ink-amounts, and property-minus-fractions contrasts.

The ±15%, ±20%, and ±25% definitions each require complete nested training,
OOF prediction, within-width pairing, and connected-group bootstrap for
`context` versus `context_plus_ink`; ±20% alone controls the primary decision
and final pipeline. Absolute log loss must not be compared across widths
because changing the definition changes target entropy and class mass. No
output may call a class a mechanism or unique rate-determining step.

## Active completed all-97 reduced-panel posterior-cardinal run

`posterior-cardinal-classify` is the versioned all-97 primary stage. It is
independent of the historical `cardinal-classify` and `cardinal-develop`
stages, excluded from `all`, and must use a new or empty explicit run
directory. Its completed formal instance is:

```text
RESULTS/04_WORKBOOKS/posterior_cardinal_all97_v4_ir_compensation_corrected_20260724/
```

The frozen contract is
`config/contracts/posterior_cardinal_all97_v4.yaml`, with SHA256
`dd93d316610201f4b03e676710b5315075b9728b77f3102da2df4d41c82dd8fe`.
Its active canonical, formal-source, and inherited feature-reduction inputs
are, respectively:

```text
Data/canonical_97_ir_compensation_corrected_v2_20260724/
Ink_Tafel_Study/outputs/current_97_ir_compensation_corrected_v2_20260724/
RESULTS/04_WORKBOOKS/posterior_feature_reduction_all97_ir_compensation_corrected_v2_20260724/
```

Contract v4 retains the frozen v2 scientific design, including
`rare_min_frequency = 3` and deterministic independent outer-split threaded
execution, while binding the corrected iR semantics and the Record 28 audit
correction. The completed v2 three-state-iR package is immutable historical
evidence. The v3 attempt was interrupted and remains audit history rather than
a scientific result.

The model-use iR predictor has 38 `corrected` and 59 `not_corrected` records.
This two-state predictor must remain distinct from source reporting evidence:
38 yes, 18 no, 40 unreported, and Record 28 raw-unverifiable. Record 28 is
assigned `not_corrected` for model use; therefore the 59 records must not all
be labeled “reported not corrected.”

The run directory contains:

```text
inputs/       byte-identical 11-file formal snapshot and reduced registries
registry/     bound v4 contract and complete ±15%/±20%/±25% soft labels
folds/        shared 10 x 5 outer and four-fold grouped-inner manifests
analyses/     inner selection, 49,470 OOF rows, 4,947 aggregated rows,
              metrics, calibration, confusion, and group inference
effects/      seven release decisions, stopping decision, and zero-row
              adjusted-curve outputs when no release is authorized
report/       answer-first report and validation report
provenance/   input/registry/contract hashes, resolved config, environment,
              code, run mode, source verification, and complete stage status
artifact_manifest.json
```

Every record is one ML sample. Its 8,000 draws define one four-component soft
response; no posterior draw or class row is expanded into pseudo-observations.
The sole release-controlling model is the two-stage Gaussian-prior MAP soft
logistic classifier. Soft Gower kNN is secondary and cannot rescue a failed
primary model. Preprocessing and nuisance selection are fitted inside grouped
training folds. The three label widths share the same fold manifests and each
fully refits the pipeline.

Formal completion requires 97 records, 80 connected groups, 776,000 draws,
all 50 outer splits, all grouped-inner manifests, three fully refitted widths,
verified source and registry hashes before and after modeling, and no
source-run mutation. Hard accuracy cannot train, select, stop, or release a
model.

The completed primary-width decision is
`negative_stop_no_augmented_panel_beats_prior`. Prior/context soft log loss is
`1.336442/1.341612`, context-minus-prior is `0.005169` with 95% CI
`[-0.012846, 0.023826]`. All six formal increments fail the release gate. No
formal feature beats the prior, no release gate passes, and the adjusted-curve
files contain headers but zero data rows. Context modal accuracy is `0.247423`
and posterior-expected hard accuracy is `0.304528`; the oracle ceiling is
`0.586126`, so `0.700` is not attainable under the registered
uncertainty-respecting definition. Modal accuracy remains descriptive only.

The active descriptive diagnostic is:

```text
RESULTS/04_WORKBOOKS/posterior_cardinal_accuracy_diagnostic_all97_ir_compensation_corrected_20260724/
```

These artifacts support predictive and associational statements only. They
cannot be used for causal, mechanistic, or rate-determining-step claims, and a
failed gate does not prove absence of a physical effect.

## Fixed-RBF feature-development run

The previously completed instance is archived with the superseded target.
This section defines the artifact contract only and does not assert that an
active eta015 feature-development run exists.

`feature-develop` is a second independent development stage. It requires a new
or empty explicit run directory, is excluded from `all`, reads the hash-frozen
`Data/canonical_97` snapshot, and may not alter that snapshot or anything under
`outputs/current_97`. Its run directory contains, at minimum:

```text
registry/       eight frozen primary recipes, three sensitivity-only recipes,
                feature definitions, formulas, units, sources, and deny-list
analyses/       primary-all, alkaline-sensitivity, and expanded-recipe
                sensitivity split/selection/OOF/metric artifacts
final_pipeline/ full-97 grouped-inner recipe selection, exact specification,
                and serialized fitted fixed-RBF pipeline
provenance/     canonical input hashes, resolved feature-development config,
                code/environment records, and stage_feature_develop status
feature-development decision, QA, answer-first report, and artifact manifest
```

The primary analysis contains all 97 records; the 90 alkaline records are a
sensitivity and cannot select the final recipe. The model coordinate is fixed
before feature development: `log10(target)` RBF-SVR with `C=1`,
`epsilon=0.05`, and `gamma=0.1`, with no additional target standardization.
Ten repeats of five connected-group outer
folds estimate performance, while four-fold grouped inner CV selects only the
feature recipe. Every recipe reuses the same saved outer and inner assignments.
When inner MAE on the restored mV dec^-1 scale differs by less than
0.5 mV dec^-1, the lower-dimensional recipe wins. Bayesian Ridge is fitted on
the RBF-selected recipe only as a sanity comparator and never participates in
recipe selection.

Recipe dimensionality in the tie rule means the frozen logical feature-family
count before fold-local one-hot expansion. The final specification separately
records the actual fitted engineered columns, catalyst interaction levels, and
their reference level.

The eight primary recipes are the frozen `context_core`,
`context_plus_recorded_amounts`, `si_intensive_amounts`,
`si_composition_summary`, `composition_ilr`, `property_lean`,
`property_physics`, and `property_interactions` ladder. Composition and
property coordinates are mutually exclusive in this catalog. Combining those
representations, adding process features, or adding batch-size-dependent raw
masses is allowed only in the three explicitly labeled sensitivity recipes.
Raw `Solvent 1/2` identity and volume fields are prohibited everywhere;
aggregate liquid volume may be consumed only while deriving concentration,
dilution, or deposited-dose descriptors inside the feature transformer.

A complete non-smoke run must persist 10 predictions for every eligible record
and required role (fixed RBF selector, same-recipe Bayesian Ridge comparator,
and inner-selected dummy), record-aggregated OOF metrics, connected-group
bootstrap
intervals, every outer-fold recipe decision, recipe/block selection frequency,
posterior-draw metric distributions, the exact final pipeline, and the feature
definition table. It must also pass cohort-count, shared-fold, group-isolation,
fold-local-transform, fixed-model, leakage-deny-list, posterior-draw, input/run
isolation, and artifact-manifest QA before `stage_feature_develop.json` may say
`complete`. Its final pipeline performance must cite the 97-record nested outer
OOF selector, never training fit or a post-hoc fixed-recipe score. Smoke mode is
structural only and cannot support a scientific performance statement.

## Cardinal feature/catalyst development run

`cardinal-develop` is independent of both the frozen cardinal-classification
run and the registered continuous-response workflow. Its run directory
contains:

```text
inputs/orthogonal_kinetics/  copied import contracts plus hash-bound binned points
registry/                    ±20% soft labels, exact fixed recipes/definitions,
                             family mapping, and support gates
analyses/catalyst_type_strata/IrO2_plus_Ir/
                             fixed context_log versus legacy_safe_compact
                             Gower/logistic stacking, paired OOF contrasts,
                             original labels, and fixed-stack abstention
analyses/hierarchical_map/{context_log,legacy_safe_compact}/
                             pooled RuO2/IrO2_plus_Ir Gaussian-prior MAP
                             models on shared folds, OOF probabilities,
                             shrinkage choices, and model definitions
orthogonal_kinetics/         coverage, QA, role, eligibility, and acquisition queue
report/                      answer-first exploratory development report
provenance/                  source/snapshot hashes and resolved fixed design
```

The metallic-Ir record is grouped into `IrO2_plus_Ir` by explicit user
direction, but `stratum_record_registry.csv` must retain its original `Ir`
label. The active Ir comparison contains exactly `context_log` and
`legacy_safe_compact`; neither a joint feature-recipe selector nor Optuna is
permitted. Each recipe's `fixed_pipeline_registry.csv` identifies only soft
Gower kNN and soft multinomial logistic. `inner_oof_component_probabilities.csv`
must cover every outer-training record once per inner split, and
`stacking_weights.csv` must show that the bounded convex weight used only
outer-training inner-OOF probabilities. `oof_aggregated.csv`,
`paired_group_bootstrap_summary.csv`, and `analysis_qa.json` are required.

The two fixed recipes must reuse the same connected-group outer and inner
assignments. Learned feature transformations, imputation, scaling, encoding,
and Gower ranges are fit inside the relevant training fold. Raw solvent
identity/volume and target-derived fields remain prohibited.

The pooled hierarchy combines alkaline RuO2 and `IrO2_plus_Ir`. It must save
one analysis per fixed recipe under a common fold manifest. Each
`model_definition.json` must state that the fit is a two-stage hierarchical
Gaussian-prior MAP approximation from SciPy L-BFGS-B, that global coefficients
are shared with shrinkage-regularized family deviations, that metallic Ir maps
to `IrO2_plus_Ir`, and that neither NUTS/MCMC nor full posterior inference was
performed. The input has one fractional soft-label vector per record; posterior
draws may not be expanded.

Each record-aggregated OOF source that receives the reporting policy has an
`abstention/` child containing:

```text
abstention_definition.json
abstention_record_decisions.csv
abstention_summary.csv
abstention_coverage_curve.csv
abstention_qa.json
```

The primary threshold is normalized four-class predictive entropy 0.90.
Records above it are reported as `uncertain`. The definition and QA must state
that outer-test labels and performance did not select the threshold.
Full-coverage soft log loss and multiclass Brier remain primary; accepted-only
metrics are explicitly selective and coverage-conditional.

pH, reaction-order, or controlled-formulation fields are eligible only after
their import-table provenance and support gates pass. No unavailable values
may be inferred. Slope-versus-potential coordinates and summaries derived from
the target curve are `forbidden_target_derived` for cardinal classification
and may appear only in a separate auxiliary-outcome analysis.

Clustering, SMOTE, deep learning, CatBoost, XGBoost, and enlarged
boosting/tree searches cannot appear as active supervised candidates. A
separate clustering artifact may describe formulation archetypes only and
must not assign mechanism or rate-determining-step labels.

## Fixed-data feature-association run

`feature-associate` is an independent posthoc stage for the already fixed
97-record evidence package. It requires a new or empty explicit directory
under `RESULTS/04_WORKBOOKS/`, is excluded from `all`, snapshots the formal
source inputs, and must verify that the source run remains unchanged. Its
artifact order is fixed and auditable:

```text
inputs/          byte-bound formal records, targets, and posterior draws
audits/          predictor support, level support, redundancy, within-group
                 variation, and feature exclusion decisions
atlas/           one-record-per-feature observations and marginal summaries
registry/        frozen panels, transformations, contrasts, and model roles
analyses/
  blockwise/     shared connected-group folds, repeated and aggregated OOF
                 predictions, model-fit definitions, paired metrics,
                 target-draw scores, bootstrap summaries, and gate decisions
effects/         release registry and adjusted effect grid
figures/         support, atlas, block-comparison, and gate-eligible effect
                 figures plus a figure manifest
report/          answer-first result and validation reports
provenance/      source binding, resolved fixed design, code/environment, QA,
                 and stage status
```

The first stage audits all 28 unique physical predictors selected by the
hash-bound registered panel schema. The atlas then represents each
experimental record once, showing the formal posterior median and 95% interval
for the target. Posterior draws are not replicated into training rows and the
atlas has no fitted smoother; it is a marginal descriptive view.

Eight model panels are frozen before any outcome comparison: `context_core`
and seven `context + one feature` panels for catalyst concentration,
ionomer/solvent ratio, water/organic balance, ethanol/isopropanol balance,
viscosity, polarity, and conductive-agent presence. The conductive panel
remains a thin-support sensitivity and is not effect-eligible.

Raw solvent fractions are pooled-only inputs to the two registered
composition balances. Surface tension, density, and best-available dielectric
are pooled-only inputs to the polarity coordinate. Composition and property
coordinates cannot coexist in an augmented panel. Catalyst support, ionomer
concentration, conductive-agent dose, electrolyte identity, dispersion,
sonication, drop volume, electrode area, strict dielectric, and the
dielectric-estimated flag are hard-excluded from supervised panels.
Transformations, imputation, category pooling, scaling, constant removal,
composition replacement, and property PCA are fitted only on the
outer-training fold.

Every panel is evaluated with exactly two fixed estimators on the same
10 x 5-fold connected-group outer manifest: a Bayesian Ridge linear model and
a low-degree, three-knot additive spline with empirical-Bayes shrinkage. The
second model is accurately labeled `gam_low_df` or empirical-Bayes shrinkage
additive spline; it is not a NUTS/MCMC or full Bayesian GAM. Each record has
equal training weight at the log10 formal posterior median. Up to 100 fixed
posterior-draw positions per record are used for score sensitivity without
retraining and without treating draws as independent observations.

Each augmented panel is compared with the same `context_core` prediction on
identical folds. No outcome-driven subset or recipe selection is allowed.
Adjusted effect curves are cross-fitted g-computation summaries and may be
written only for single-feature increments that pass the frozen all-97
release gate. The gate requires the Bayesian-linear
augmented-minus-reference expected-MAE estimate and connected-group-bootstrap
95% upper bound below zero, improvement over the prior, at least 80% repeat
agreement, at least 90% posterior-draw agreement, corroborating GAM direction
with its upper bound below zero, and the registered one-sided Holm
multiplicity decision for the six effect-eligible formulation features.
GAM-only rescue is prohibited. A failed increment must remain in
`effect_release_registry.csv` with a non-release reason and must have no rows
in `adjusted_effect_grid.csv` and no adjusted-effect figure.

Passing the block gate does not by itself guarantee a curve. Each continuous
curve also requires at least four training-fold levels and at least 80% common
coverage of all 97 records under the fold-local block-balanced-Gower
joint-support rule at every grid percentile. The reader-facing x coordinate
is the training-fold percentile relative to the fold median; any mean
fold-specific engineered value remains audit metadata, not a fixed exposure.
Categorical adjusted contrasts are not released without a preregistered
common reference. A passed
block with no eligible curve must be marked
`passed_no_estimable_curve`, set `effect_release_pass` false, and leave the
adjusted grid empty for that block.

All atlas associations, blockwise performance increments, and released curves
are observational associations. They cannot be reported as causal effects,
reaction mechanisms, or unique rate-determining steps. Smoke artifacts are
structural checks and never satisfy the scientific release gate.
