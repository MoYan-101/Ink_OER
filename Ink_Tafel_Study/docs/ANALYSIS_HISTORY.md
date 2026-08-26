# Analysis history and current-paper handoff

This document records how the analysis reached the workflow in
`../../WORKFLOW.md`. It is provenance, not a second active workflow.

| Stage | Role in project history | Current-paper use |
|---|---|---|
| Continuous response and early hard-label KNN | Initial formulation/Tafel modeling and descriptor development | Historical context only |
| Four-region posterior-aware v4 | Frozen feature-release analysis; no augmented feature panel passed its registered release gate | Preserved as a completed earlier endpoint |
| Contiguous three-region endpoint | Changed endpoint integrating posterior mass below 84.85, from 84.85 to 144, and above 144 mV dec-1 | Current paper response |
| Direct-Gower and PRESTO probability development | Developed the conditional Low/Intermediate branch and ordered High gate on the closed 97-record dataset | Current probability engine |
| Policy-v2 | Added the High-slope action rule; F0.5 utility and mean-margin repeat aggregation were selected after outer-OOF inspection | Current post-hoc alert layer |
| Permutation reliance and ALE | Interprets the selected probability/policy pipeline using held-out fold predictions | Current interpretation layer |

## Current handoff

The paper uses the fixed 97-record/88-paper/80-group registry, the
first-supported Bayesian Student-t local-line target, contiguous posterior-soft
classes, repeated connected-group CV, the PRESTO/direct-Gower probability
engine, and policy-v2 alert described in `../../WORKFLOW.md`.

For exact chronology and frozen decisions, retain the dated contracts, QA
files, and archived checkpoint. Do not merge metrics across endpoints merely
because they share records or code.
