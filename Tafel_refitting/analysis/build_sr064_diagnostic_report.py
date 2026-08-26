#!/usr/bin/env python3
"""Build the reproducible source artifact for the sr064 support diagnostic."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN = (
    ROOT
    / "Tafel_refitting/outputs/20260721_112453/bayesian_batch/"
    "deterministic_run_copy"
)
DEFAULT_OUTPUT = ROOT / "Tafel_refitting/outputs/sr064_diagnostic_20260721"


def _relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def build(run_dir: Path, output_dir: Path) -> Path:
    run_dir = run_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    bayes_dir = run_dir / "bayes"
    netcdf_path = next(bayes_dir.glob("sr064_linear_seed*_attempt01.nc"))
    functional_path = next(
        bayes_dir.glob("sr064_linear_seed*_attempt01_functional_targets_2mA.csv.gz")
    )
    summary_path = next(
        bayes_dir.glob("sr064_linear_seed*_attempt01_posterior_summary.csv")
    )

    points_path = run_dir / "csv/binned_curve_points.csv"
    comparison_path = run_dir / "csv/model_comparison.csv"
    bootstrap_path = run_dir / "csv/bootstrap_draws.csv"

    points = pd.read_csv(points_path)
    points = points.loc[points["curve_id"].eq("sr064")].sort_values(
        "relative_potential_V"
    ).reset_index(drop=True)
    functional = pd.read_csv(functional_path)
    comparison = pd.read_csv(comparison_path)
    comparison = comparison.loc[comparison["curve_id"].eq("sr064")].copy()
    bootstrap = pd.read_csv(bootstrap_path)
    bootstrap = bootstrap.loc[
        bootstrap["curve_id"].eq("sr064")
        & bootstrap["model_name"].eq("two_regime_plateau")
        & bootstrap["success"].fillna(False)
    ].copy()
    posterior_summary = pd.read_csv(summary_path, index_col=0)

    inference = az.from_netcdf(netcdf_path)
    posterior = inference.posterior
    a = posterior["a"].values.reshape(-1)
    m = np.exp(posterior["log_m"].values.reshape(-1))
    x = points["relative_potential_V"].to_numpy(float)
    latent = a[:, None] + m[:, None] * x[None, :]
    latent_low, latent_median, latent_high = np.quantile(
        latent, [0.025, 0.5, 0.975], axis=0
    )

    endpoint_current = 10.0 ** latent[:, -1]
    endpoint_low, endpoint_median, endpoint_high = np.quantile(
        endpoint_current, [0.025, 0.5, 0.975]
    )
    support_draws = int(functional["eligible"].fillna(False).astype(bool).sum())
    total_draws = int(len(functional))
    support_fraction = support_draws / total_draws
    observed_max = float(10.0 ** points["log10_current"].max())

    boundary_counts = bootstrap["boundary_hits"].fillna("").astype(str)
    low_slope_boundary_draws = int(boundary_counts.eq("log_m1_lower").sum())
    boundary_fraction = low_slope_boundary_draws / len(bootstrap)

    chart_rows = []
    for row, low, median, high in zip(
        points.to_dict("records"), latent_low, latent_median, latent_high, strict=True
    ):
        chart_rows.append(
            {
                "bin": int(row["potential_bin_index"]),
                "potential_vs_RHE_V": round(float(row["potential_V"]), 6),
                "overpotential_V": round(float(row["potential_V"] - 1.23), 6),
                "relative_potential_V": round(float(row["relative_potential_V"]), 6),
                "observed_log10_current": round(float(row["log10_current"]), 6),
                "observed_current_mA_cm2": round(float(10.0 ** row["log10_current"]), 6),
                "linear_latent_median_log10_current": round(float(median), 6),
                "linear_latent_q025_log10_current": round(float(low), 6),
                "linear_latent_q975_log10_current": round(float(high), 6),
                "target_log10_current": round(float(np.log10(2.0)), 6),
                "n_raw_points": int(row["n_raw_points"]),
            }
        )

    model_rows = []
    for row in comparison.to_dict("records"):
        model_name = str(row["model_name"])
        model_rows.append(
            {
                "model": model_name,
                "selected": model_name == "linear",
                "bic": round(float(row["bic"]), 3),
                "blocked_cv_mae": round(float(row["cv_mae"]), 6),
                "in_sample_mae_log10": round(float(row["mae"]), 6),
                "bootstrap_scientific_boundary_fraction": (
                    round(boundary_fraction, 3)
                    if model_name == "two_regime_plateau"
                    else None
                ),
                "gate_interpretation": (
                    "selected constant-slope model"
                    if model_name == "linear"
                    else "rejected: 37.8% bootstrap draws hit log_m1 lower boundary"
                    if model_name == "two_regime_plateau"
                    else "plateau not identified"
                ),
            }
        )

    slope_summary = posterior_summary.loc["slope_mV_dec"]
    supported_slopes = pd.to_numeric(
        functional.loc[functional["eligible"].fillna(False), "local_slope_mV_dec"],
        errors="raise",
    ).to_numpy(float)
    supported_low, supported_high = np.quantile(supported_slopes, [0.025, 0.975])
    summary_row = {
        "curve_id": "sr064",
        "selected_model": "linear",
        "observed_max_current_mA_cm2": round(observed_max, 6),
        "posterior_endpoint_current_median_mA_cm2": round(endpoint_median, 6),
        "posterior_endpoint_current_q025_mA_cm2": round(endpoint_low, 6),
        "posterior_endpoint_current_q975_mA_cm2": round(endpoint_high, 6),
        "exact_2mA_support_fraction": round(support_fraction, 6),
        "exact_2mA_support_draws": support_draws,
        "posterior_draws": total_draws,
        "two_regime_boundary_fraction": round(boundary_fraction, 3),
        "two_regime_boundary_draws": low_slope_boundary_draws,
        "two_regime_bootstrap_draws": int(len(bootstrap)),
        "global_slope_posterior_mean_mV_dec": round(float(slope_summary["mean"]), 3),
        "global_slope_hdi_low_mV_dec": round(float(slope_summary["hdi_2.5%"]), 3),
        "global_slope_hdi_high_mV_dec": round(float(slope_summary["hdi_97.5%"]), 3),
        "supported_exact_2mA_conditional_median_mV_dec": round(
            float(np.median(supported_slopes)), 3
        ),
        "supported_exact_2mA_conditional_q025_mV_dec": round(
            float(supported_low), 3
        ),
        "supported_exact_2mA_conditional_q975_mV_dec": round(
            float(supported_high), 3
        ),
    }

    generated_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    source_id = "sr064_revised_evidence"
    source_paths = [
        _relative(points_path),
        _relative(comparison_path),
        _relative(bootstrap_path),
        _relative(netcdf_path),
        _relative(functional_path),
        _relative(summary_path),
    ]
    source = {
        "id": source_id,
        "label": "sr064 revised deterministic and Bayesian evidence",
        "query": {
            "engine": "local-python",
            "language": "python",
            "sql": (
                "SELECT * FROM revised_tafel_evidence "
                "WHERE curve_id = 'sr064' AND run_id = '20260721_112453'"
            ),
            "description": (
                "Reproduces observed support, posterior endpoint current, exact-2 mA "
                "functional support, and the two-regime bootstrap boundary gate."
            ),
            "tables_used": source_paths,
            "filters": [
                "curve_id = sr064",
                "revised run = 20260721_112453",
                "target current = 2 mA cm^-2",
                "no extrapolation",
            ],
            "metric_definitions": [
                "support fraction = eligible functional posterior draws / 8000",
                "endpoint current = 10^(a + exp(log_m) * x_max) for the selected linear model",
                "overpotential = verified E_RHE - 1.23 V",
            ],
            "executed_at": generated_at,
        },
    }

    manifest = {
        "version": 1,
        "surface": "report",
        "title": "sr064 exact-2 mA support diagnostic",
        "description": "Why the revised Bayesian support fraction is 0.526375.",
        "generatedAt": generated_at,
        "cards": [
            {
                "id": "observed_max",
                "description": "Largest observed equal-potential-bin current.",
                "dataset": "summary",
                "sourceId": source_id,
                "metrics": [
                    {
                        "label": "Observed maximum current",
                        "field": "observed_max_current_mA_cm2",
                        "format": "number",
                    }
                ],
            },
            {
                "id": "endpoint_median",
                "description": "Selected linear posterior current at the maximum observed potential.",
                "dataset": "summary",
                "sourceId": source_id,
                "metrics": [
                    {
                        "label": "Posterior endpoint median",
                        "field": "posterior_endpoint_current_median_mA_cm2",
                        "format": "number",
                    }
                ],
            },
            {
                "id": "support_fraction",
                "description": "Posterior draws whose complete model reaches 2 mA inside observed potential support.",
                "dataset": "summary",
                "sourceId": source_id,
                "metrics": [
                    {
                        "label": "Exact-2 mA draw support",
                        "field": "exact_2mA_support_fraction",
                        "format": "percent",
                    }
                ],
            },
            {
                "id": "boundary_fraction",
                "description": "Two-regime bootstrap fits hitting the low-slope scientific parameter boundary.",
                "dataset": "summary",
                "sourceId": source_id,
                "metrics": [
                    {
                        "label": "Two-regime boundary hits",
                        "field": "two_regime_boundary_fraction",
                        "format": "percent",
                    }
                ],
            },
        ],
        "charts": [
            {
                "id": "sr064_fit",
                "title": "sr064 observed current and revised linear posterior fit",
                "subtitle": "61 equal-potential bins; x-axis uses confirmed RHE conversion and η = E_RHE − 1.23 V.",
                "type": "line",
                "dataset": "curve",
                "sourceId": source_id,
                "intent": "trend",
                "encodings": {
                    "x": {
                        "field": "overpotential_V",
                        "type": "quantitative",
                        "label": "OER overpotential",
                        "unit": "V",
                    },
                    "y": {
                        "fields": [
                            "observed_log10_current",
                            "linear_latent_median_log10_current",
                        ],
                        "type": "quantitative",
                        "label": "log10(current density)",
                        "unit": "mA cm^-2",
                    },
                },
                "palette": {"kind": "semantic", "name": "actual-vs-forecast"},
                "legend": {"interactive": True, "position": "bottom"},
                "referenceLines": [
                    {
                        "axis": "y",
                        "value": round(float(np.log10(2.0)), 6),
                        "label": "2 mA cm^-2",
                        "color": "orange",
                        "lineStyle": "dashed",
                    }
                ],
                "layout": "full",
                "surface": {"viewMode": "both", "showControls": False},
            }
        ],
        "tables": [
            {
                "id": "model_gate",
                "title": "Deterministic model comparison and gate outcome",
                "subtitle": "Lower BIC, blocked-CV MAE, and in-sample MAE are better; selection also requires bootstrap boundary stability.",
                "dataset": "models",
                "sourceId": source_id,
                "defaultSort": {"field": "bic", "direction": "asc"},
                "density": "spacious",
                "layout": "full",
                "columns": [
                    {"field": "model", "label": "Model", "type": "text"},
                    {"field": "selected", "label": "Selected", "type": "text"},
                    {"field": "bic", "label": "BIC", "format": "number"},
                    {
                        "field": "blocked_cv_mae",
                        "label": "Blocked-CV MAE",
                        "format": "number",
                    },
                    {
                        "field": "in_sample_mae_log10",
                        "label": "In-sample MAE",
                        "format": "number",
                    },
                    {
                        "field": "bootstrap_scientific_boundary_fraction",
                        "label": "Boundary fraction",
                        "format": "percent",
                    },
                    {
                        "field": "gate_interpretation",
                        "label": "Gate interpretation",
                        "type": "text",
                    },
                ],
            }
        ],
        "sources": [source],
        "blocks": [
            {
                "id": "title",
                "type": "markdown",
                "body": "# sr064 exact-2 mA support diagnostic",
            },
            {
                "id": "technical_summary",
                "type": "markdown",
                "sourceId": source_id,
                "body": (
                    "## Technical summary\n\n"
                    "**The observed curve brackets 2 mA, but the revised selected linear model does not do so reliably.** "
                    f"Observed current reaches {observed_max:.3f} mA cm⁻², while the linear posterior predicts "
                    f"{endpoint_median:.3f} mA cm⁻² at the maximum observed potential "
                    f"(95% interval {endpoint_low:.3f}–{endpoint_high:.3f}). Exactly {support_draws}/{total_draws} "
                    f"draws reach 2 mA, giving support {support_fraction:.6f}, below the registered 0.80 threshold. "
                    "This is not a sampler failure or an observed-range failure; it is a model/support-selection interaction."
                ),
            },
            {
                "id": "metrics",
                "type": "metric-strip",
                "cardIds": [
                    "observed_max",
                    "endpoint_median",
                    "support_fraction",
                    "boundary_fraction",
                ],
            },
            {
                "id": "curve_finding",
                "type": "markdown",
                "sourceId": source_id,
                "body": (
                    "## The upper observed tail reaches 2 mA, but the linear posterior sits on the threshold\n\n"
                    "The curve contains a long, quantized low-current floor followed by a rising upper-current branch. "
                    "The selected constant-slope line compromises across both regions and slightly underpredicts the upper tail. "
                    "Consequently, small posterior changes in intercept and slope determine whether 2 mA is reached before the observed potential boundary."
                ),
            },
            {"id": "curve_chart", "type": "chart", "chartId": "sr064_fit"},
            {
                "id": "model_gate_finding",
                "type": "markdown",
                "sourceId": source_id,
                "body": (
                    "## The better-fitting two-regime model was rejected for boundary instability\n\n"
                    "The two-regime model improves BIC by about 159 and blocked-CV MAE by about 75.7% versus the best single-regime model. "
                    f"However, {low_slope_boundary_draws}/{len(bootstrap)} bootstrap fits ({boundary_fraction:.1%}) hit the "
                    "low-slope boundary, above the registered 20% maximum. The low-current section therefore behaves like a floor, "
                    "which the revised primary policy intentionally does not identify as experimental background without an independent blank."
                ),
            },
            {"id": "model_table", "type": "table", "tableId": "model_gate"},
            {
                "id": "definitions",
                "type": "markdown",
                "body": (
                    "## What Bayesian ‘range’ means here\n\n"
                    "A Bayesian fit produces a posterior distribution, normally summarized by a median or mean and a 95% credible interval/HDI—not by the raw minimum and maximum draws. "
                    f"For sr064, the selected linear model's global slope posterior is {float(slope_summary['mean']):.2f} mV dec⁻¹ "
                    f"with 95% HDI {float(slope_summary['hdi_2.5%']):.2f}–{float(slope_summary['hdi_97.5%']):.2f}. "
                    f"Among only the {support_draws} draws that reach 2 mA, the conditional exact-2 mA slope median is "
                    f"{float(np.median(supported_slopes)):.2f} mV dec⁻¹ ({supported_low:.2f}–{supported_high:.2f}). "
                    "Because nearly half the draws do not define the target inside observed support, this conditional interval is diagnostic and must not become an ML label."
                ),
            },
            {
                "id": "methodology",
                "type": "markdown",
                "sourceId": source_id,
                "body": (
                    "## Scope and calculation\n\n"
                    "The diagnostic uses all 61 revised equal-potential bins for sr064 and all 8000 selected-model posterior draws. "
                    "For each draw, current at the maximum observed potential is calculated from the selected linear latent mean. "
                    "The registered functional target then performs complete-model bracket inversion at 2 mA without extrapolation. "
                    "The PPC display coordinate is η = E_RHE − 1.23 V, following the confirmed RHE status; fitting remains in relative potential."
                ),
            },
            {
                "id": "limitations",
                "type": "markdown",
                "body": (
                    "## What remains unresolved\n\n"
                    "The numerical cause is verified, but the physical status of the long positive low-current floor is not. "
                    "It may be genuine electrochemical current, a detection/background floor, or digitization quantization. "
                    "Without the source-figure check or an independent blank, it should not be silently deleted or reinterpreted."
                ),
            },
            {
                "id": "next_steps",
                "type": "markdown",
                "body": (
                    "## Recommended next steps\n\n"
                    "1. Check the sr064 source figure and digitization against the repeated 0.06085/0.08570 mA cm⁻² low-current levels.\n"
                    "2. If they are digitization artefacts, correct the digitization and rerun sr064 evidence.\n"
                    "3. If they are real but unidentifiable floor/background current, retain the revised policy and mark sr064 unsupported for exact 2 mA.\n"
                    "4. Do not hand-pick a new window or force support above 0.80. Record any changed positive-floor QC rule as a prospective protocol amendment."
                ),
            },
            {
                "id": "further_questions",
                "type": "markdown",
                "body": (
                    "## Further question\n\n"
                    "Does the original sr064 figure show a resolved low-current trace, or are the repeated digitized levels caused by pixel/axis resolution? "
                    "That source-level fact determines whether the next action is redigitization or cohort exclusion."
                ),
            },
        ],
    }

    artifact = {
        "surface": "report",
        "manifest": manifest,
        "snapshot": {
            "version": 1,
            "generatedAt": generated_at,
            "status": "ready",
            "datasets": {
                "summary": [summary_row],
                "curve": chart_rows,
                "models": model_rows,
            },
        },
        "sources": [source],
        "package_info": {
            "root": "sr064_diagnostic",
            "manifestPath": "artifact.json",
            "snapshotPath": "artifact.json",
        },
    }
    artifact_path = output_dir / "artifact.json"
    artifact_path.write_text(
        json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return artifact_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(build(args.run_dir, args.output_dir))


if __name__ == "__main__":
    main()
