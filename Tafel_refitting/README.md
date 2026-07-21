# Deterministic Tafel refitting

The refitter binds the digitized source workbook to
`Data/canonical_97/master.csv` before QC or fitting. The duplicate curve is
excluded at ingestion, so every active run contains **97 curves / 97 records**.

```bash
./Tafel_refitting/run.sh --mode smoke
./Tafel_refitting/run.sh --mode quick
./Tafel_refitting/run.sh --mode full
```

The code uses the workspace root `.venv`; no second environment is required.
Input SHA256 values, the 97-curve count, and aggregate point counts are frozen
in `config/default.json`.

Reliable onset requires at least 12 effective bins, 0.08 V potential span,
0.5 decade log-current span, and positive Spearman association. Pre-onset
nonpositive points are excluded from log fitting without inventing a detection
limit.

## Model policy

The primary analysis is one continuous Tafel family described on two axes:

- kinetic structure: `constant` or `potential_dependent`;
- observation parameterization: no plateau term or a limiting-current plateau.

Only three primary combinations are fitted: constant slope without a plateau
term, constant slope with a plateau term, and potential-dependent slope with a
plateau term. The stable keys `linear`, `paper_single_plateau`, and
`two_regime_plateau` remain in CSV/NetCDF artifacts for backward compatibility;
reports and figures use the structural names.

For models containing a limiting-current term, its latent log-current is
restricted to between one decade below and half a decade above the largest
observed log-current. The lower allowance accommodates noisy observations
above the latent limit; the upper limit prevents a nominal plateau model from
acquiring an unidentifiable no-plateau mode. Curves without an observed
limiting-current effect are represented by the explicit no-plateau candidate.

A free additive low-current floor is excluded from primary model selection.
The workbook has no independently measured blank/background trace, so a good
fit cannot identify the floor as a physical background current. The two old
background-key implementations remain only as legacy readers and registered
sensitivity machinery; they are not fitted automatically and cannot be
selected by a new primary run. A primary potential-dependent result is therefore
flagged as requiring a separate floor sensitivity or an independent blank
before mechanistic interpretation.

This policy change invalidates direct workflow-hash pairing with deterministic
and Bayesian artifacts generated under the former five-candidate policy. Those
artifacts must be regenerated before the revised model policy is used formally.
