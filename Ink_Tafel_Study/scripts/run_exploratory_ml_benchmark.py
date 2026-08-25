#!/usr/bin/env python3
"""Run the isolated naive random-split ML benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

from ink_tafel_study.exploratory_ml import load_ml_dataset, run_exploratory_benchmark


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("RESULTS/Data/ml_dataset_context_plus_ink.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("RESULTS/05_EXPLORATORY_ML"),
    )
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--optuna-trials", type=int, default=100)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use two CV folds, at most two Optuna trials, and a reduced Gower grid.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = load_ml_dataset(args.dataset)
    result = run_exploratory_benchmark(
        frame,
        output_dir=args.output_dir,
        test_size=args.test_size,
        seed=args.seed,
        optuna_trials=args.optuna_trials,
        smoke=args.smoke,
    )
    print(result.metrics.to_string(index=False))
    print(f"Artifacts: {args.output_dir}")


if __name__ == "__main__":
    main()
