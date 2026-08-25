# Directory map

- `config/default.json`: frozen 97-curve input/QC/model policy.
- `src/tafel_refit/`: binding, preprocessing, fitting, Bayesian utilities,
  plotting, and reports.
- `analysis/contiguous_increase_region.py`: active strict source-order
  interval selector.
- `analysis/formal_first_supported_contiguous_increase_target.py`: calibrated
  runner that generated the frozen source evidence; the formal publication
  renames its estimand to the Bayesian local-line target.
- `outputs/20260723_bayesian_local_line_formal_target_v2/`: formal active target
  evidence; 97 targets, with quantization-aware fallback for Records 23 and
  74.
- `analysis/bayesian_local_line_fallback.py`: calibrated two-record fallback
  runner.
- `analysis/merge_bayesian_local_line_fallback.py`: deterministic merge of the
  95 strict targets and two fallback targets.
- `analysis/plot_contiguous_increase_target_kde.py`: positive-support KDE
  utility.
- `analysis/contiguous_increase_limaye_eq2_sensitivity.py` and
  `analysis/finalize_contiguous_increase_limaye_eq2_sensitivity.py`: archived
  paired Equation-2 sensitivity and deterministic two-attempt merge.
- `analysis/low_potential_window_sensitivity.py`,
  `analysis/overpotential_cutoff_sensitivity.py`,
  `analysis/uniform_equation2_targets.py`, and
  `analysis/first_supported_region_sensitivity.py`: non-active sensitivity or
  prototype runners.
- `tests/`: deterministic unit and integration tests.
- `outputs/`: immutable/rebuildable evidence. Only the named formal
  Bayesian-local-line package is an active target source; other target runs are
  audit/sensitivity history.
- `../archive/target_state_pre_bayesian_local_line_20260723/`: recoverable
  publication immediately superseded by the Bayesian local-line target.
