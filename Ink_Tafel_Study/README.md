# Integration and hierarchical Gower analysis

This package builds the 97-record canonical study, Bayesian target binding,
connected-group folds, posterior-soft labels, the hierarchical probability
engine, and policy/interpretation analyses used by the paper. The complete
scientific sequence is in `../WORKFLOW.md`; machine-readable active paths are
in `../CURRENT_MODEL.yaml`.

## Active state

- Canonical data:
  `../Data/canonical_97_ir_compensation_corrected_v2_20260724/`
- Integrated run:
  `outputs/current_97_ir_compensation_corrected_v2_20260724/`
- Final model:
  `../RESULTS/04_MODEL/PRESTO_policy_v2_complete/`
- Frozen policy contract:
  `config/contracts/posterior_cardinal_contiguous_threeclass_presto_policy_v2.yaml`

The paper labels are Low-slope, Intermediate-slope, and High-slope. Internal
fields are `low_60_side`, `120_side`, and `high_off`. Policy-v2 inherits the
bundled probability vectors and changes only the High-slope alert action.

## Active implementation

- `src/ink_tafel_study/posterior_cardinal_contiguous_threeclass_presto_gate.py`:
  probability engine.
- `src/ink_tafel_study/presto_ordinal.py`: PRESTO-inspired continuation-ratio
  implementation.
- `src/ink_tafel_study/posterior_cardinal_contiguous_threeclass_presto_policy_v2.py`:
  policy-v2 analysis.
- `src/ink_tafel_study/threeclass_sensitivity_models.py`: fold-local feature
  engineering used by refit and explanation.
- `tests/test_posterior_cardinal_contiguous_threeclass_presto_policy_v2.py` and
  `tests/test_presto_ordinal.py`: focused implementation tests.

Frozen contracts and immutable run contents must not be edited. The contract's
original default parent path is historical; active replay should pass the
current parent explicitly:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=Ink_Tafel_Study/src \
.venv/bin/python -m \
ink_tafel_study.posterior_cardinal_contiguous_threeclass_presto_policy_v2 \
  --parent-run RESULTS/04_MODEL/PRESTO_policy_v2_complete/probability_engine \
  --run-dir <new-audit-output> \
  --n-jobs 4
```

Do not write a replay into the immutable active model directories.

## Analysis boundary

One record is one sample; posterior draws encode response uncertainty and are
not pseudo-records. All fold-specific preprocessing and selection remain
inside connected-group training folds. Policy-v2's F0.5 utility and
mean-margin repeat aggregation are the later global post-hoc layer described
in `../WORKFLOW.md`.

See `../WORKFLOW.md` for the full sequence and
`../RESULTS/05_Feature_importance/README.md` for the individual-feature audit.
