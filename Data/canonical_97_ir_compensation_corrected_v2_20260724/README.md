# Canonical 97-record dataset — iR semantic revision

Revision `DATA0718-IR-SEM-001` (2026-07-24) applies the user-confirmed data
dictionary rule that the 40 Sheet2 values beginning with `未报告`, plus
Record 28 whose raw status is `无法核实（全文不可访问）`, mean
`not_corrected`.  Raw wording and reporting-evidence fields are preserved
separately.  Tafel targets, posterior draws, curve identities, PPC decisions,
and connected groups are unchanged.

# Canonical 97-record ML dataset — Bayesian local-line target

The only active ML response is `b_bayesian_local_line_mV_dec`. The registry and data tables contain
97 calibrated values. Ninety-five use strict observed-current progression.
Records 23 and 74 use the registered quantization-aware PAVA fallback after
the strict selector finds no supported interval.

The target is a robust Bayesian local-linear apparent slope in the
lowest-potential supported interval. Its posterior mixture propagates
digitisation and window-selection uncertainty. The fallback keeps the same
Bayesian local-line estimand. Mo approved all 97 regional PPCs on 2026-07-23;
the rebound registered run reports `formal_evaluation_ready=true`.
Superseded targets are retained under `archive/` and are not active.
