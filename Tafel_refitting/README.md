# Tafel refitting and Bayesian local-line target

The refitter binds the digitized workbook to
`Data/canonical_97/master.csv`. Duplicate `sr050` is retired, so the active
registry contains 97 curves / 97 records.

The only active ML response is:

```text
b_bayesian_local_line_mV_dec
```

Its formal evidence is
`outputs/20260723_bayesian_local_line_formal_target_v2/`.

## Registered target method

For each curve, convert confirmed RHE potential to
`eta_V = E_RHE - 1.23 V`, search from `eta >= 0.15 V`, and preserve the
unperturbed source-bin order. A candidate interval must enter on a positive
current step and maintain `Delta current > 0` at every adjacent potential bin;
a tie or decrease terminates the interval.

The lowest-potential interval passing the frozen minimum-bin, unique-current,
log-current-span, potential-span, monotonicity, and blocked-linearity rules is
fitted with one robust Bayesian Student-t local line:

```text
eta ~ log10(current)
```

Window selection never uses slope magnitude, literature slope, record identity,
or ML performance. Both digitized axes are perturbed inside frozen
resolution intervals, selection is repeated 16 times, and equal numbers of
posterior draws are pooled to propagate parameter, digitisation, and
window-selection uncertainty. There is no alternate equation, selected-model
fallback, exact-level collapse, quadratic fallback, interpolation,
extrapolation, or hard slope ceiling.

The formal package provides 8,000 pooled draws for each of 97 curves.
Ninety-five curves use strict observed-current progression. Records 23 and 74
use the calibrated quantization-aware PAVA fallback: unperturbed current
defines monotone blocks, each block receives one equal-weight representative,
the interval must enter on a positive block transition, and the fitted model
remains the same Bayesian local line. The medians have median 66.54 and range
35.46–395.63 mV dec-1.

The synthetic-recovery calibration was frozen before the formal fit and passed
the registered recovery, interval-coverage, false-extreme,
unsupported-false-positive, and progression-violation gates.

## Human review boundary

The active PPC publication is `../RESULTS/01_PPC_REVIEW/`. No earlier decision
may be transferred. Formal ML remains blocked until a named human approves all
97 target PPCs, including the two fallback-bound image hashes.

## Deterministic model policy

New deterministic complete-curve runs fit three members of one Tafel family:

- `linear`: constant kinetic slope without a limiting-current term;
- `paper_single_plateau`: constant kinetic slope plus a limiting-current term;
- `two_regime_plateau`: potential-dependent kinetic slope plus a
  limiting-current term.

These complete-curve models remain upstream QC and sensitivity machinery. Their
selected kinetic branches do not define the active Bayesian local-line ML
response.

A free low-current background is excluded because the workbook contains no
independent blank trace. Plateau limiting current remains restricted to the
registered range. Automatic Bayesian retries are capped at two completed
attempts; persistent failures require identifiability review, not seed
shopping.

## Archived sensitivities

The following analyses remain available for audit but cannot populate the
active target or fill Records 23 and 74:

- `analysis/low_potential_window_sensitivity.py`: Bayesian 1.5/2.0-decade
  windows;
- `analysis/overpotential_cutoff_sensitivity.py`: selected-model fits at
  `eta_min = 0, 0.10, 0.15, 0.20 V`;
- `analysis/uniform_equation2_targets.py`: uniform Equation-2 targets;
- `analysis/contiguous_increase_limaye_eq2_sensitivity.py`: Equation-2
  model-form sensitivity on strict local-line windows;
- `analysis/first_supported_region_sensitivity.py`: superseded regional
  prototype with fallbacks.

The paired strict-window Equation-2 sensitivity converged for 88/95 strict
curves and agreed closely in aggregate with the local-line target, but it was
less identifiable on short windows. It remains a sensitivity, not an alternate
output.

## Frozen generation record and code checks

The current paper consumes the completed artifact
`outputs/20260723_bayesian_local_line_formal_target_v2/`. `run.sh` is retained
as generator history, but its original canonical input path has been archived
and the live workbook byte hash differs from the immutable run input. It is
therefore not a complete current one-command replay. Preserve the hash guard
and use the repository-level active validator for the paper artifact.

Read-only artifact validation:

```bash
# From the repository root
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python validate_active_project.py
```

Static code checks:

```bash
cd Tafel_refitting
../.venv/bin/python -m py_compile src/tafel_refit/*.py analysis/*.py
bash -n run.sh
```

Do not overwrite raw workbooks.
