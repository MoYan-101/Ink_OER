# Policy-v2 accuracy-improvement diagnostic notes

Generated: 2026-08-21T00:59:27+09:00

## Scope

This is a read-only diagnostic of the frozen active model. No model was refit, no threshold was changed, and no file inside the immutable `probability_engine/` or `policy_v2/` trees was edited.

Active evidence used:

- `RESULTS/04_MODEL/PRESTO_policy_v2_complete/policy_v2/analyses/policy_aggregate_metrics.csv`
- `RESULTS/04_MODEL/PRESTO_policy_v2_complete/policy_v2/analyses/policy_record_aggregated.csv`
- `RESULTS/04_MODEL/PRESTO_policy_v2_complete/policy_v2/analyses/policy_repeat_metrics.csv`
- `RESULTS/04_MODEL/PRESTO_policy_v2_complete/policy_v2/analyses/outer_selections.csv`
- `RESULTS/04_MODEL/PRESTO_policy_v2_complete/probability_engine/analyses/aggregate_metrics.csv`
- `RESULTS/04_MODEL/PRESTO_policy_v2_complete/probability_engine/analyses/probability_argmax_metrics.csv`
- `RESULTS/04_MODEL/PRESTO_policy_v2_complete/probability_engine/analyses/probability_connected_group_bootstrap_summary.csv`
- `WORKFLOW.md`
- `CURRENT_MODEL.yaml`

## Deterministic calculations

The policy-v2 posterior-modal confusion matrix has truth rows and decision columns ordered Low, Intermediate, High:

```text
[[61, 3, 0],
 [16, 7, 2],
 [ 3, 1, 4]]
```

- Correct records: `61 + 7 + 4 = 72`; modal accuracy: `72 / 97 = 0.742268`.
- Class recalls: Low `61 / 64 = 0.953125`; Intermediate `7 / 25 = 0.28`; High `4 / 8 = 0.50`.
- Error routes: Intermediate→Low 16; Low→Intermediate 3; High→Low 3; Intermediate→High 2; High→Intermediate 1.
- Low/Intermediate boundary errors: `16 + 3 = 19 / 25 = 0.76` of all errors.
- Majority Low baseline: `64 / 97 = 0.659794`; policy-v2 improves modal accuracy by 8 correct records, or 8.25 percentage points.
- Diagnostic perfect-High-gate ceiling with the current Low/Intermediate assignments held fixed: correcting the four missed High records while removing the two false High alerts gives `77 / 97 = 0.793814`. This is an oracle diagnostic, not an attainable model estimate.

## Interpretation boundary

The 97 records form 80 connected groups. The posterior-modal class counts are 64 Low, 25 Intermediate, and 8 High; those classes span about 55, 22, and 6 connected groups, respectively. Accuracy is therefore class-imbalanced, and High support is especially sparse.

The active probability architecture was developed after examination of this closed registry. Policy-v2's F0.5 utility and mean-margin aggregation were also globally selected after inspection of closed outer-OOF results. The reported values are internal development estimates; policy metrics are additionally conditional on the globally selected post-hoc rule. There is no independent confirmation set.

## Recommended experiment set

1. Add the same fold-local solvent-property coordinate to the Low/Intermediate conditional branch as one pre-registered feature augmentation.
2. With identical features, compare direct-Gower with one strongly regularized soft logistic/ordinal estimator; optionally allow one convex stack weight selected only by grouped inner OOF.
3. For the High gate, compare novelty alone with novelty plus the signed fold-local solvent-property coordinate, retaining a 1–2 degree-of-freedom shrinkage specification.
4. If the scientific utility truly requires a hard action, select High and Intermediate thresholds jointly inside grouped inner OOF under one predeclared objective and guardrail.
5. Add connected-group-disjoint Intermediate and High records and reserve a genuinely untouched confirmation set.

Any model chosen after inspecting the current OOF results remains a development hypothesis even if nested cross-validation is rerun. A future headline improvement requires a precommitted pipeline and independent connected-group-disjoint confirmation data.
