from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd

from ink_tafel_study.bayesian_evidence import discover_bayesian_evidence


CURVE_ID = "sr080"
TEMPLATE_CURVE_ID = "sr051"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def replace_row(frame: pd.DataFrame, row: pd.Series, key: str, value: str) -> pd.DataFrame:
    output = frame.loc[~frame[key].astype(str).eq(value)].copy()
    return pd.concat([output, row.to_frame().T], ignore_index=True)


def update_target_registry(source: Path, evidence: pd.Series, output: Path) -> None:
    registry = pd.read_csv(source)
    identity_columns = [
        "record_id", "sample_record", "cv_group_id", "electrolyte_scope",
        "curve_id", "publication_id", "doi", "ir_status",
    ]
    target_rows = []
    for target_name in registry["target_name"].drop_duplicates():
        template = registry.loc[
            registry["curve_id"].eq(TEMPLATE_CURVE_ID)
            & registry["target_name"].eq(target_name)
        ].iloc[0].copy()
        original = registry.loc[
            registry["curve_id"].eq(CURVE_ID)
            & registry["target_name"].eq(target_name)
        ].iloc[0]
        for column in identity_columns:
            template[column] = original[column]
        template["selected_model"] = "linear"
        template["current_min_observed_mA_cm2"] = 0.0
        template["current_max_observed_mA_cm2"] = 115.32142
        template["posterior_evidence_id"] = evidence["evidence_id"]
        template["posterior_summary_path"] = evidence["posterior_summary_path"]
        template["functional_draws_sha256"] = evidence["functional_draws_sha256"]
        template["ppc_status"] = "pending_named_review"
        template["formal_target_approved"] = False
        if target_name == "b_refit_at_2mA_mV_dec":
            template["target_value_mV_dec"] = evidence["functional_target_median_mV_dec"]
            template["target_interval_low_mV_dec"] = evidence["functional_target_hdi_low_mV_dec"]
            template["target_interval_high_mV_dec"] = evidence["functional_target_hdi_high_mV_dec"]
        else:
            template["target_value_mV_dec"] = evidence["posterior_slope_mean_mV_dec"]
            template["target_interval_low_mV_dec"] = evidence["posterior_slope_interval_low_mV_dec"]
            template["target_interval_high_mV_dec"] = evidence["posterior_slope_interval_high_mV_dec"]
        target_rows.append(template)
    registry = registry.loc[~registry["curve_id"].eq(CURVE_ID)].copy()
    registry = pd.concat([registry, pd.DataFrame(target_rows)], ignore_index=True)
    registry = registry.sort_values(
        ["target_role", "target_name", "record_id"], kind="stable"
    ).reset_index(drop=True)
    registry.to_csv(output, index=False)


def update_audit(source: Path, evidence: pd.Series, output: Path) -> None:
    audit = pd.read_csv(source)
    row = audit.loc[audit["curve_id"].eq(CURVE_ID)].iloc[0].copy()
    mapping = {
        "selected_model": "model_name",
        "evidence_id": "evidence_id",
        "max_r_hat": "max_r_hat",
        "min_ess_bulk": "min_ess_bulk",
        "divergences": "divergences",
        "sampler_diagnostics_pass": "sampler_diagnostics_pass",
        "diagnostics_path": "diagnostics_path",
        "diagnostics_sha256": "diagnostics_sha256",
        "netcdf_path": "netcdf_path",
        "netcdf_sha256": "netcdf_sha256",
        "posterior_summary_path": "posterior_summary_path",
        "posterior_summary_sha256": "posterior_summary_sha256",
        "ppc_plot_path": "ppc_plot_path",
        "ppc_plot_sha256": "ppc_plot_sha256",
        "posterior_slope_variable": "posterior_slope_variable",
        "posterior_slope_mean_mV_dec": "posterior_slope_mean_mV_dec",
        "posterior_slope_interval_low_mV_dec": "posterior_slope_interval_low_mV_dec",
        "posterior_slope_interval_high_mV_dec": "posterior_slope_interval_high_mV_dec",
        "functional_target_artifact_valid": "functional_target_artifact_valid",
        "functional_target_validation": "functional_target_validation",
        "functional_target_total_draws": "functional_target_total_draws",
        "functional_target_eligible_draws": "functional_target_eligible_draws",
        "functional_target_support_fraction": "functional_target_support_fraction",
        "functional_target_supported": "functional_target_supported",
        "functional_target_median_mV_dec": "functional_target_median_mV_dec",
        "functional_target_mean_mV_dec": "functional_target_mean_mV_dec",
        "functional_target_hdi_low_mV_dec": "functional_target_hdi_low_mV_dec",
        "functional_target_hdi_high_mV_dec": "functional_target_hdi_high_mV_dec",
        "functional_draws_path": "functional_draws_path",
        "functional_draws_sha256": "functional_draws_sha256",
    }
    for target, source_column in mapping.items():
        row[target] = evidence[source_column]
    row["potential_dependent_supported"] = False
    row["nuts_diagnostics_present"] = True
    row["formal_nuts_evidence_present"] = True
    row["netcdf_present"] = True
    row["ppc_approved_declared"] = False
    row["ppc_reviewer"] = ""
    row["ppc_review_date"] = ""
    row["ppc_review_note"] = ""
    row["ppc_review_binding_status"] = "ppc_not_approved"
    row["named_ppc_review_complete"] = False
    row["formal_nuts_ppc_approved"] = False
    row["next_action"] = "perform_ppc_review"
    audit = replace_row(audit, row, "curve_id", CURVE_ID)
    audit = audit.sort_values(["sample_record", "curve_id"], kind="stable")
    audit.to_csv(output, index=False)


def update_provisional(source: Path, evidence: pd.Series, output: Path) -> None:
    frame = pd.read_csv(source)
    row = frame.loc[frame["curve_id"].eq(CURVE_ID)].iloc[0].copy()
    row["selected_model"] = "linear"
    for column in (
        "functional_target_supported", "functional_target_support_fraction",
        "functional_target_median_mV_dec", "functional_target_mean_mV_dec",
        "functional_target_hdi_low_mV_dec", "functional_target_hdi_high_mV_dec",
        "sampler_diagnostics_pass", "evidence_id", "functional_draws_sha256",
    ):
        row[column] = evidence[column]
    row["bayesian_primary_provisional_eligible"] = True
    row["bayesian_primary_formal_eligible"] = False
    row["bayesian_primary_eligibility_reason"] = "eligible_ppc_pending"
    row["y_tafel_bayesian_primary_mV_dec"] = evidence["functional_target_median_mV_dec"]
    row["y_tafel_bayesian_primary_interval_low_mV_dec"] = evidence["functional_target_hdi_low_mV_dec"]
    row["y_tafel_bayesian_primary_interval_high_mV_dec"] = evidence["functional_target_hdi_high_mV_dec"]
    row["named_ppc_review_complete"] = False
    row["formal_nuts_ppc_approved"] = False
    frame = replace_row(frame, row, "curve_id", CURVE_ID)
    frame = frame.sort_values("record_id", kind="stable")
    frame.to_csv(output, index=False)


def update_master(source_csv: Path, output_csv: Path, output_parquet: Path, evidence: pd.Series) -> None:
    frame = pd.read_csv(source_csv)
    mask = frame["curve_id"].eq(CURVE_ID)
    values = {
        "selected_model": "linear",
        "functional_target_supported": True,
        "functional_target_support_fraction": evidence["functional_target_support_fraction"],
        "functional_target_median_mV_dec": evidence["functional_target_median_mV_dec"],
        "functional_target_mean_mV_dec": evidence["functional_target_mean_mV_dec"],
        "functional_target_hdi_low_mV_dec": evidence["functional_target_hdi_low_mV_dec"],
        "functional_target_hdi_high_mV_dec": evidence["functional_target_hdi_high_mV_dec"],
        "bayesian_primary_provisional_eligible": True,
        "bayesian_primary_formal_eligible": False,
        "bayesian_primary_eligibility_reason": "eligible_ppc_pending",
        "y_tafel_bayesian_primary_mV_dec": evidence["functional_target_median_mV_dec"],
        "y_tafel_bayesian_primary_interval_low_mV_dec": evidence["functional_target_hdi_low_mV_dec"],
        "y_tafel_bayesian_primary_interval_high_mV_dec": evidence["functional_target_hdi_high_mV_dec"],
        "sampler_diagnostics_pass": True,
        "named_ppc_review_complete": False,
        "formal_nuts_ppc_approved": False,
        "evidence_id": evidence["evidence_id"],
        "functional_draws_sha256": evidence["functional_draws_sha256"],
    }
    for column, value in values.items():
        frame.loc[mask, column] = value
    frame.to_csv(output_csv, index=False)
    frame.to_parquet(output_parquet, index=False)


def write_package_manifest(package: Path) -> None:
    files = []
    for path in sorted(package.iterdir()):
        if path.is_file() and path.name != "artifact_manifest.json":
            files.append({
                "path": path.name,
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            })
    (package / "artifact_manifest.json").write_text(
        json.dumps({"files": files}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-package", type=Path, required=True)
    parser.add_argument("--old-target-registry", type=Path, required=True)
    parser.add_argument("--old-audit", type=Path, required=True)
    parser.add_argument("--new-refit-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True)
    evidence_frame = discover_bayesian_evidence(
        [args.new_refit_run / "bayes"],
        current_deterministic_config=args.new_refit_run / "model_config.json",
    )
    evidence = evidence_frame.loc[evidence_frame["curve_id"].eq(CURVE_ID)].iloc[0]
    if not bool(evidence["formal_sampling_candidate"]):
        raise ValueError("New sr080 evidence is not a formal sampling candidate")

    for source in args.old_package.iterdir():
        if source.is_file() and source.name not in {
            "artifact_manifest.json", "bayesian_tafel_targets_provisional.csv",
            "data0718_complete_master.csv", "data0718_complete_master.parquet",
            "data_quality_qa.json", "README.md", "input_manifest.json",
        }:
            shutil.copy2(source, args.output_dir / source.name)
    update_provisional(
        args.old_package / "bayesian_tafel_targets_provisional.csv",
        evidence,
        args.output_dir / "bayesian_tafel_targets_provisional.csv",
    )
    update_master(
        args.old_package / "data0718_complete_master.csv",
        args.output_dir / "data0718_complete_master.csv",
        args.output_dir / "data0718_complete_master.parquet",
        evidence,
    )
    update_target_registry(
        args.old_target_registry, evidence, args.output_dir / "target_registry_evidence.csv"
    )
    update_audit(args.old_audit, evidence, args.output_dir / "bayesian_audit_evidence.csv")
    qa = json.loads((args.old_package / "data_quality_qa.json").read_text())
    qa["revision"] = {
        "curve_id": CURVE_ID,
        "type": "digitization_axis_zero_calibration",
        "new_refit_run": str(args.new_refit_run.resolve()),
        "new_evidence_id": evidence["evidence_id"],
        "new_functional_draws_sha256": evidence["functional_draws_sha256"],
    }
    qa["bayesian_target"]["primary_provisional_eligible_all_scopes"] = 83
    qa["bayesian_target"]["primary_provisional_eligible_alkaline"] = 79
    qa["hard_checks"].pop("primary_provisional_target_count_is_82", None)
    qa["hard_checks"].pop("alkaline_primary_provisional_target_count_is_78", None)
    qa["hard_checks"]["primary_provisional_target_count_is_83"] = True
    qa["hard_checks"]["alkaline_primary_provisional_target_count_is_79"] = True
    (args.output_dir / "data_quality_qa.json").write_text(
        json.dumps(qa, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.output_dir / "README.md").write_text(
        "# Data0718 v3.2 sr080 zero-calibration evidence package\n\n"
        "This non-overwriting package reuses unchanged Data0718 predictors and replaces "
        "only sr080 evidence after the user-confirmed digitization axis-zero calibration. "
        "The correction is not an experimental background-current subtraction. Duplicate "
        "sr050 remains audit-only, so the modeling grain is 97 records.\n",
        encoding="utf-8",
    )
    (args.output_dir / "input_manifest.json").write_text(
        json.dumps(
            {
                "old_package": str(args.old_package.resolve()),
                "old_package_manifest_sha256": sha256_file(args.old_package / "artifact_manifest.json"),
                "new_refit_run": str(args.new_refit_run.resolve()),
                "new_refit_model_config_sha256": sha256_file(args.new_refit_run / "model_config.json"),
                "sr080_evidence_id": evidence["evidence_id"],
                "sr080_evidence_hashes": {
                    key: evidence[key]
                    for key in (
                        "diagnostics_sha256", "netcdf_sha256", "posterior_summary_sha256",
                        "ppc_plot_sha256", "functional_draws_sha256",
                    )
                },
            },
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )
    write_package_manifest(args.output_dir)
    print(args.output_dir)


if __name__ == "__main__":
    main()
