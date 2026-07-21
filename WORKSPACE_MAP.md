# Workspace map

```text
Data/canonical_97/             one active 97-record dataset
Tafel_refitting/               deterministic curve-QC/refitting code
Ink_Tafel_Study/               grouped nested-CV modeling code
Ink_Tafel_Study/outputs/current_97/
                               current curate/refit state
RESULTS/01_PPC_REVIEW/         97 materialized PPC images + review table
RESULTS/02_TAFEL_CURVE_QC/     97 materialized deterministic QC images
RESULTS/04_WORKBOOKS/          two retained review workbooks
```

There are no active timestamped evidence trees or separate upstream/downstream
record counts. Raw source workbooks are retained only in `Data/`; active code
always binds them to the same canonical 97 record IDs.
