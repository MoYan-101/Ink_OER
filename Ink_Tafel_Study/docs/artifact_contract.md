# Run artifact contract

Each `outputs/<run_id>/` directory is immutable after completion and contains:

```text
data/          canonical records, sources, curation log, curve registry/points
targets/       target registry, uncertainty, exclusions, Bayesian audit/queue
evaluation/    split manifest, inner selections, OOF predictions, metrics,
               paired panel deltas, group-bootstrap intervals, outer-test
               block perturbations, and interpretation release gates
figures/       stable-basename PNG/PDF figures and figure manifest
report/        result report and validation report
provenance/    resolved config, environment, input/code hashes and stage status
```

`config/study.yaml` freezes every non-output input with SHA256. Directories use
the location-independent `sha256-relative-path-size-content-v1` tree digest.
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
chain/draw-synchronous functional-target artifact.
`ppc_review_required.csv` is regenerated as a pending-only view and must not be
edited. Re-running `refit` discovers the batch, preserves unchanged reviews,
and rebuilds the audit, targets, QA, and manifests. No review is auto-approved.

Formal evaluation also fails closed if any eligible target lacks a
posterior-derived value. A nonlinear fixed-current target is never recovered
from marginal summary statistics. Instead, each selected-model NetCDF is read
chain/draw synchronously. For every draw, the complete selected model,
including background and plateau terms, is bracket-inverted to locate the
potential where total fitted current reaches exactly 2.0 mA cm^-2. Observed
current and potential support and no extrapolation are enforced at this step.
The registered target is the local latent-kinetic Tafel slope at the resulting
potential; the complete-model apparent derivative is stored only as a
diagnostic. The resulting functional-draw file is hashed, and that fifth hash
is bound to the named PPC decision together with diagnostics, NetCDF,
posterior summary, and PPC image hashes.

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
