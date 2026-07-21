#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-${WORKSPACE_DIR}/.venv/bin/python}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Missing ${PYTHON_BIN}. Create the workspace .venv before running." >&2
  exit 2
fi

export PYTHONPATH="${SCRIPT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec "${PYTHON_BIN}" -m tafel_refit.cli run \
  --config "${SCRIPT_DIR}/config/default.json" \
  --workbook "${WORKSPACE_DIR}/Data/Data for refitting/Tafel_fitting_0703.xlsx" \
  --mapping-csv "${WORKSPACE_DIR}/Data/Data_ink_0523.csv" \
  --canonical-csv "${WORKSPACE_DIR}/Data/canonical_97/master.csv" \
  --output-root "${SCRIPT_DIR}/outputs" \
  "$@"
