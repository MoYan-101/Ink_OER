from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from ink_tafel_study.bayesian_evidence import discover_bayesian_evidence


CURVE_ID = "sr080"
RECORD_ID = 80
PUBLISHED_NAME = "record_080__curve_sr080__posterior_predictive.png"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refit-run", type=Path, required=True)
    parser.add_argument("--review-dir", type=Path, required=True)
    args = parser.parse_args()
    evidence = discover_bayesian_evidence(
        [args.refit_run / "bayes"],
        current_deterministic_config=args.refit_run / "model_config.json",
    )
    row = evidence.loc[evidence["curve_id"].eq(CURVE_ID)].iloc[0]
    if not bool(row["formal_sampling_candidate"]):
        raise ValueError("sr080 revised evidence is not formal")
    diagnostics = json.loads(Path(row["diagnostics_path"]).read_text())

    inventory_path = args.review_dir / "bayesian_artifact_inventory.csv"
    inventory = pd.read_csv(inventory_path)
    inventory = inventory.loc[~inventory["curve_id"].eq(CURVE_ID)]
    inventory = pd.concat([inventory, row.to_frame().T], ignore_index=True)
    inventory = inventory.sort_values(
        ["curve_id", "sampling_attempt", "created_at_utc"], kind="stable"
    )
    inventory.to_csv(inventory_path, index=False)

    selection_path = args.review_dir / "PPC_SELECTION.csv"
    selection = pd.read_csv(selection_path)
    selection_row = {
        "curve_id": CURVE_ID,
        "sample_record": RECORD_ID,
        "selected_model": row["model_name"],
        "review_bucket": "ready",
        "evidence_id": row["evidence_id"],
        "sampling_attempt": row["sampling_attempt"],
        "sampling_seed": row["sampling_seed"],
        "max_r_hat": row["max_r_hat"],
        "min_ess_bulk": row["min_ess_bulk"],
        "divergences": row["divergences"],
        "posterior_predictive_rmse_log10": diagnostics[
            "posterior_predictive_rmse_log10"
        ],
        "posterior_predictive_95_coverage_fraction": diagnostics[
            "posterior_predictive_95_coverage_fraction"
        ],
        "source_ppc_path": f"ready/{PUBLISHED_NAME}",
        "published_relative_path": f"ready/{PUBLISHED_NAME}",
        "ppc_plot_sha256": row["ppc_plot_sha256"],
        "created_at_utc": row["created_at_utc"],
    }
    selection = selection.loc[~selection["curve_id"].eq(CURVE_ID)]
    selection = pd.concat([selection, pd.DataFrame([selection_row])], ignore_index=True)
    selection = selection.sort_values("sample_record", kind="stable")
    selection.to_csv(selection_path, index=False)

    review_path = args.review_dir / "ppc_review.csv"
    review = pd.read_csv(review_path)
    review_row = {
        "curve_id": CURVE_ID,
        "sample_record": RECORD_ID,
        "selected_model": row["model_name"],
        "evidence_id": row["evidence_id"],
        "diagnostics_sha256": row["diagnostics_sha256"],
        "netcdf_sha256": row["netcdf_sha256"],
        "posterior_summary_sha256": row["posterior_summary_sha256"],
        "ppc_plot_sha256": row["ppc_plot_sha256"],
        "functional_draws_sha256": row["functional_draws_sha256"],
        "ppc_approved": "",
        "ppc_reviewer": "",
        "ppc_review_date": "",
        "ppc_review_note": "",
    }
    review = review.loc[~review["curve_id"].eq(CURVE_ID)]
    review = pd.concat([review, pd.DataFrame([review_row])], ignore_index=True)
    review = review.sort_values("sample_record", kind="stable")
    review.to_csv(review_path, index=False)
    published = args.review_dir / "ready" / PUBLISHED_NAME
    if published.is_symlink():
        published.unlink()
    elif published.exists():
        published.unlink()
    shutil.copy2(Path(row["ppc_plot_path"]), published)
    print(published)


if __name__ == "__main__":
    main()
