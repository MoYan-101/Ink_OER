# Ink formulation–Tafel paper analysis

This repository contains the data, target construction, connected-group
validation, hierarchical Gower analysis, interpretation, and report used by
the current paper.

## Start here

1. [`WORKFLOW.md`](WORKFLOW.md): the complete scientific chain.
2. [`CURRENT_MODEL.yaml`](CURRENT_MODEL.yaml): machine-readable active paths
   and artifact hashes.
3. [`AGENTS.md`](AGENTS.md): editing, rerun, and reporting rules.
4. [`WORKSPACE_MAP.md`](WORKSPACE_MAP.md): compact artifact index.
5. [`../MS/Tafel/Tafel_manuscript_v3.2_20260813.docx`](../MS/Tafel/Tafel_manuscript_v3.2_20260813.docx): current manuscript.

## Mainline

```text
Data and curves
-> first-supported Bayesian Student-t local-line posterior
-> posterior-soft Low / Intermediate / High regions
-> 10 x 5 connected-group outer CV + four-fold inner CV
-> PRESTO High gate + direct-Gower conditional branch
-> post-hoc policy-v2 High-slope alert
-> OOF metrics -> permutation reliance -> ALE -> report/paper
```

## Repository layout

| Directory | Role |
|---|---|
| `Data/` | fixed raw inputs, provenance, and processed 97-record snapshot |
| `Tafel_refitting/` | Bayesian target code and frozen target evidence |
| `Ink_Tafel_Study/` | soft labels, grouped CV, probability/policy code, contracts, and tests |
| `RESULTS/` | active PPC, target, model, interpretation, and report artifacts |
| `archive/` | dated analysis history retained for provenance |

The active model artifacts remain at
`RESULTS/04_MODEL/PRESTO_policy_v2_complete/`. Policy-v2 is the post-hoc alert
layer used in the paper; its operating metrics are conditional on the selected
policy rule, as detailed in `WORKFLOW.md`.

## Validate the active tree

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python validate_active_project.py
```

This check verifies the active pointers, frozen artifact trees, interpretation
QA, report receipt, and result-image policy without rewriting outputs.
