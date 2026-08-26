# Ink_Tafel_Study directory map

- `config/`: active study configuration, source/property registries, and
  immutable contracts. `config/contracts/README.md` separates current-paper
  contracts from earlier development contracts.
- `outputs/current_97_ir_compensation_corrected_v2_20260724/`: active
  integrated record/target/QA snapshot.
- `src/ink_tafel_study/`: reusable feature engineering, grouped CV, metrics,
  target, and PRESTO implementations.
- `tests/`: unit and integration tests. Historical-model tests remain for
  auditability even though their result directories are archived.
- `scripts/`: snapshot, diagnostic, and publication utilities.
- `docs/`: analysis history, artifact rules, and protocol provenance. The
  current paper sequence is `../WORKFLOW.md`.

Related active paths:

- `../Data/README.md`: raw/processed data map.
- `../WORKFLOW.md`: canonical paper workflow.
- `../RESULTS/04_MODEL/PRESTO_policy_v2_complete/`: active probability and
  policy artifacts.
- `../RESULTS/05_Feature_importance/`: individual reliance and ALE.
- `../archive/project_cleanup_pre_presto_policy_v2_complete_20260730/`:
  superseded models and pre-cleanup state.
