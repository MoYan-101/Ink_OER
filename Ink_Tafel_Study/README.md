# Ink–Tafel ML workflow

This project consumes only `../Data/canonical_97/`, with 97 one-to-one records
and curves.

```text
curate -> refit -> evaluate -> report
```

```bash
./Ink_Tafel_Study/run.sh curate --run-dir Ink_Tafel_Study/outputs/current_97
./Ink_Tafel_Study/run.sh refit --run-dir Ink_Tafel_Study/outputs/current_97
```

After named human PPC review reaches 97/97:

```bash
./Ink_Tafel_Study/run.sh evaluate --run-dir Ink_Tafel_Study/outputs/current_97
./Ink_Tafel_Study/run.sh report --run-dir Ink_Tafel_Study/outputs/current_97
```

The primary comparison is paired `context_plus_ink - context` MAE on identical
connected-group outer folds. Negative values favor ink descriptors. All
preprocessing, tuning, and model selection occur inside inner grouped CV.

The primary target is the local latent-kinetic Tafel slope at exactly
2 mA cm^-2, obtained by inverting the complete selected Bayesian current model
without extrapolation. The primary scope is alkaline; all-electrolyte and other
target definitions are registered sensitivities.

Current status: data and target gates pass; named PPC review is 0/97 and is the
only blocker. No formal performance or feature-importance conclusion has been
produced yet.
