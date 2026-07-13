# Ink OER Tafel kNN Workflow

This workspace evaluates apparent OER Tafel-slope regimes from catalyst-ink formulations with block-weighted Gower distances and k-nearest-neighbor ensembles. For the full workflow map, file ownership, output semantics, audit findings, and Codex operating rules, read [`AGENTS.md`](AGENTS.md).

## Active workflow

```text
run.sh
  -> knn_tafel_train.py
     -> knn_tafel_core.py
  -> knn_tafel_visualize.py
```

- Active input: `Data/Data_ink_0523.csv` (97 rows).
- Runtime defaults: `config/knn_tafel.env`.
- New runs: `outputs/knn_tafel_anchor/<timestamp>/`.
- Local-only frozen 2026-05-27 final snapshot: `backups/final/` (not part of the public release).
- `Data_preprocessing/` is auxiliary/legacy code and is not called by the active training workflow.
- `knn_tafel_anchor.py` is a retired entry point that intentionally exits with a migration message.

The current default config performs a new Optuna search and enables the secondary `high_gt120` search. It does **not** reproduce the frozen final snapshot by default.

## Released dataset

The released CSV keeps bibliographic provenance separate from model descriptors:

- `sample_record`: stable row identifier from the source workbook.
- `publication_id`: repository-local identifier that groups rows from the same resolved publication; it is not an external database accession.
- `doi` and `paper_name`: bibliographic source fields copied from the source workbook, without inferred replacements.
- `source_year`: publication year recorded by the source workbook section.
- `tafel_slope_source`: `reported` when the Tafel slope was present in the main source table, or `reconstructed` when it was supplied by the `缺Tafel` refitting supplement.

Of 97 rows, 68 Tafel slopes are reported and 29 are reconstructed. DOI and paper name are available for 92 rows, representing 88 resolved publications; five rows remain bibliographically unresolved and retain blank DOI, paper-name, and publication-ID fields. These provenance columns are metadata and are excluded from model features.

## Setup

The validated environment is Python 3.12.13. The virtual environment is rebuildable and intentionally not stored as project content.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

## Run

Full configured workflow:

```bash
./run.sh
```

Environment variables override `config/knn_tafel.env` for one run. A lightweight smoke test is:

```bash
USE_FIXED_MAIN_MODEL=1 \
OUTER_FOLDS=3 \
OUTER_REPEATS=1 \
PERMUTATION_REPEATS=0 \
ALE_TOP_N=0 \
RUN_DISTANCE_TUNING=0 \
RUN_HIGH_GT120_OPTIMIZATION=0 \
RUN_VISUALIZATION=0 \
./run.sh
```

Regenerate figures from one completed run:

```bash
.venv/bin/python knn_tafel_visualize.py \
  --run-dir outputs/knn_tafel_anchor/<timestamp>
```

Generated runs, backups, caches, and local environments are covered by `.gitignore` if this directory is later initialized as a Git repository.
