# Contract index

Contract files are immutable analysis records. Their presence in this
directory does not make every contract part of the current paper pipeline.

## Current-paper chain

- `posterior_cardinal_contiguous_threeclass_v2.yaml`: contiguous posterior-soft
  three-region endpoint and grouped-CV lineage.
- `posterior_cardinal_contiguous_threeclass_presto_gate_v1.yaml`: PRESTO High
  gate plus inherited direct-Gower conditional probability engine.
- `posterior_cardinal_contiguous_threeclass_presto_policy_v2.yaml`: post-hoc
  High-slope action layer.

## Development and comparison contracts

- `posterior_cardinal_all97_v2.yaml`, `v3.yaml`, and `v4.yaml`;
- `posterior_cardinal_threeclass_optuna_v1.yaml`;
- `posterior_cardinal_contiguous_threeclass_direct_gower_v1.yaml`;
- `posterior_cardinal_contiguous_threeclass_shrunk_calibrated_gower_v1.yaml`.

These files remain because analysis history, tests, and current implementation
modules depend on them. Current active paths are defined by
`../../../CURRENT_MODEL.yaml`, not by contract filename order.
