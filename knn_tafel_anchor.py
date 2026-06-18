#!/usr/bin/env python3
from __future__ import annotations

import sys
import textwrap


def main() -> None:
    message = """
    knn_tafel_anchor.py has been refactored and is no longer the primary workflow.

    Use:
      .venv/bin/python knn_tafel_train.py --data Data/Data_ink_0523.csv --outdir outputs/knn_tafel_anchor --optuna-trials 50 --outer-repeats 10

    Then generate figures with:
      .venv/bin/python knn_tafel_visualize.py --run-dir outputs/knn_tafel_anchor/<timestamp>

    The new main model is the Optuna-optimized weighted KNN ensemble.
    The flat equal-weight Gower-KNN is retained as the baseline/reference.
    """
    print(textwrap.dedent(message).strip(), file=sys.stderr)
    raise SystemExit(2)


if __name__ == "__main__":
    main()
