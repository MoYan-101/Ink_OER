# Current results

- `01_PPC_REVIEW/`: 97 self-contained posterior-predictive images and the only
  editable manual review table, `ppc_review.csv`.
- `02_TAFEL_CURVE_QC/`: 97 self-contained deterministic QC figures and filtered
  97-curve summaries.
- `04_WORKBOOKS/`: retained solvent-property and record-42 review workbooks.

All result files are materialized here; none depends on a deleted timestamped
run. Formal ML evaluation has not been run because named PPC review is still
0/97 complete.

Human-facing image names always begin with canonical `record_NNN` and then
retain the immutable `curve_<curve_id>` evidence key. This makes the 42/43
split explicit without renaming evidence IDs or invalidating hashes.
