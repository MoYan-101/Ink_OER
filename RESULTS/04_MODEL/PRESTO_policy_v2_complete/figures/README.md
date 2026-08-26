# Active-model predictive performance

![Connected-group out-of-fold predictive performance](oof_model_performance.png)

`oof_model_performance.png` is the publication-facing diagnostic for the
active PRESTO probability engine and policy-v2 action layer.

- Panels a-c compare posterior target mass with record-aggregated outer-OOF
  predicted probability for the Low-, Intermediate-, and High-slope regions.
- Panel d reports the separate policy-v2 decision against the posterior-modal
  target.
- Probability-engine results are connected-group OOF development estimates.
  Policy-v2 metrics are additionally conditional on the globally selected
  post-hoc rule. There is no independent confirmation set.

The reproducible renderer is
`KNN_Tafel/Ink_Tafel_Study/scripts/render_oof_model_performance.py`. Editable
SVG and PDF versions remain under `KNN_Tafel/Ink_Tafel_Study/docs/figures/`
because the active validator permits only PNG images inside `RESULTS/`.

This directory is a sibling of, and does not modify, the hash-bound
`probability_engine/` and `policy_v2/` artifact trees.
