# Bayesian posterior-predictive review

`ready/` contains exactly 97 self-contained PPC images, one for each canonical
record. All selected NUTS fits pass the sampler gates.

Image filenames use the canonical record first and the immutable evidence
curve second:

```text
record_NNN__curve_<curve_id>__posterior_predictive.png
```

For example, Record 42 is `record_042__curve_sr042_v1__...` and Record 43 is
`record_043__curve_sr042_v2__...`. The curve ID is deliberately retained
because it is hash-bound to the Bayesian evidence; it is not the record ID.

Review every image, then edit only these columns in `ppc_review.csv`:

- `ppc_approved`
- `ppc_reviewer`
- `ppc_review_date`
- `ppc_review_note`

Use a named human reviewer and an ISO-8601 date. `PPC_SELECTION.csv` binds each
image to its evidence ID, sampling attempt, diagnostics, and SHA256. Sampler
diagnostics do not replace visual PPC approval.
