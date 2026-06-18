# Ink OER Tafel kNN Workflow

This repository contains the source data and Python workflow for Gower-kNN analysis of apparent OER Tafel-slope regimes from catalyst-ink formulations.

## Contents

- `Data/Data_ink_0523.csv`: curated training data used by the kNN workflow.
- `Data/ink_properties.xlsx`: raw/auxiliary ink-property workbook.
- `Data_preprocessing/`: data-loading and preprocessing helpers.
- `knn_tafel_core.py`: descriptor construction, Gower distance, model evaluation, and interpretation utilities.
- `knn_tafel_train.py`: training and repeated cross-validation workflow.
- `knn_tafel_visualize.py`: figure-generation workflow for a completed run.
- `config/knn_tafel.env`: default runtime configuration for `run.sh`.

Generated outputs, backups, manuscript files, and local virtual environments are intentionally excluded from version control.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run

```bash
./run.sh
```

By default, results are written to `outputs/knn_tafel_anchor/`, which is ignored by git.
