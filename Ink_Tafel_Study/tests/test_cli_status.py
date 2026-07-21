import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

import ink_tafel_study.cli as cli


class _ConfigStub:
    def value(self, key: str, default=None):
        return default


class _TargetConfigStub:
    def __init__(self, *, omit: str | None = None):
        self._sections = {
            "curation": {"expected_records": 97, "expected_curves": 98},
            "targets": {
                "fixed_current_mA_cm2": 2.0,
                "minimum_draw_support_fraction": 0.8,
                "inverse_grid_points": 2049,
                "expected_primary_eligible": 74,
                "expected_low_branch_eligible": 79,
                "expected_single_regime_eligible": 58,
            },
        }
        if omit is not None:
            section, key = omit.split(".", 1)
            self._sections[section].pop(key)

    def section(self, name: str):
        return self._sections[name]


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_target_build_config_is_fully_wired_from_registered_yaml_fields() -> None:
    result = cli._target_build_config(_TargetConfigStub())

    assert result.expected_curve_count == 98
    assert result.expected_record_count == 97
    assert result.expected_primary_eligible == 74
    assert result.expected_low_branch_eligible == 79
    assert result.expected_single_regime_eligible == 58
    assert result.fixed_current_density_mA_cm2 == 2.0
    assert result.minimum_draw_support_fraction == 0.8
    assert result.inverse_grid_points == 2049


@pytest.mark.parametrize(
    "missing",
    [
        "curation.expected_curves",
        "curation.expected_records",
        "targets.expected_primary_eligible",
        "targets.expected_low_branch_eligible",
        "targets.expected_single_regime_eligible",
    ],
)
def test_target_build_config_fails_closed_when_registered_count_is_missing(
    missing: str,
) -> None:
    with pytest.raises(KeyError, match=missing):
        cli._target_build_config(_TargetConfigStub(omit=missing))


@pytest.mark.parametrize(
    "reported_status",
    ["excluded", "not_registered", "eligible", "future_unrecognized_status"],
)
def test_estimated_property_panel_gate_is_fail_closed(
    reported_status: str,
) -> None:
    settings = cli.EvaluationConfig(
        panel_names=(
            "context_plus_ink_amounts",
            "context_plus_property_proxy_core",
            "context_plus_property_proxy_4p_source_backed",
            "context_plus_property_proxy_4p_estimated",
        )
    )
    gated, audit = cli._apply_property_panel_gate(
        settings,
        {
            "estimated_panel_model_use_status": reported_status,
            "source_backed_4p_panel_model_use_status": "eligible_complete_case_only",
        },
    )

    assert "context_plus_property_proxy_4p_estimated" not in gated.panel_names
    assert (
        audit["decision"]["context_plus_property_proxy_4p_estimated"]
        == "excluded"
    )
    assert audit["policy"] == "fail_closed_explicit_status_whitelist"


def test_estimated_property_panel_gate_accepts_only_registered_whitelist_status() -> None:
    settings = cli.EvaluationConfig(
        panel_names=(
            "context_plus_ink_amounts",
            "context_plus_property_proxy_4p_estimated",
        )
    )
    gated, audit = cli._apply_property_panel_gate(
        settings,
        {"estimated_panel_model_use_status": "eligible_sensitivity_only"},
    )

    assert "context_plus_property_proxy_4p_estimated" in gated.panel_names
    assert (
        audit["decision"]["context_plus_property_proxy_4p_estimated"]
        == "included"
    )


def test_registered_evaluation_requires_formal_nuts_and_named_ppc(tmp_path: Path) -> None:
    qa_path = tmp_path / "targets" / "target_qa.json"
    _write_json(
        qa_path,
        {"n_fit_eligible_curves": 94, "n_formal_nuts_ppc_approved": 0},
    )

    with pytest.raises(RuntimeError, match=r"0/94 approved"):
        cli._require_formal_bayesian_approval(tmp_path, smoke=False)
    cli._require_formal_bayesian_approval(tmp_path, smoke=True)

    _write_json(
        qa_path,
        {
            "n_fit_eligible_curves": 94,
            "n_formal_nuts_ppc_approved": 94,
            "formal_evaluation_ready": True,
        },
    )
    cli._require_formal_bayesian_approval(tmp_path, smoke=False)

    _write_json(
        qa_path,
        {
            "n_fit_eligible_curves": 94,
            "n_formal_nuts_ppc_approved": 94,
            "formal_evaluation_ready": False,
            "formal_evaluation_blockers": [
                "joint_two_regime_fixed_current_posterior_extraction_required"
            ],
        },
    )
    with pytest.raises(RuntimeError, match="approved posterior derivation"):
        cli._require_formal_bayesian_approval(tmp_path, smoke=False)


def test_report_preserves_smoke_semantics_from_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_json(
        tmp_path / "provenance" / "stage_evaluate.json",
        {"stage": "evaluate", "status": "complete_smoke"},
    )
    observed: dict[str, bool] = {}

    def fake_report(run_dir: Path, *, smoke: bool):
        observed["smoke"] = smoke
        report = run_dir / "report" / "study_report.md"
        validation = run_dir / "report" / "validation_report.md"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text("smoke\n", encoding="utf-8")
        validation.write_text("smoke\n", encoding="utf-8")
        return report, validation

    monkeypatch.setattr(cli, "build_report", fake_report)
    monkeypatch.setattr(
        cli,
        "generate_figures",
        lambda *args, **kwargs: pd.DataFrame({"status": ["generated"]}),
    )
    cli._report(_ConfigStub(), tmp_path, SimpleNamespace(smoke=False))

    status = json.loads(
        (tmp_path / "provenance" / "stage_report.json").read_text(encoding="utf-8")
    )
    assert observed["smoke"] is True
    assert status["status"] == "complete_smoke"
    assert status["smoke"] is True


def test_all_records_actual_failing_substage_and_removes_stale_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "provenance").mkdir()
    (tmp_path / "artifact_manifest.json").write_text("{}\n", encoding="utf-8")
    _write_json(
        tmp_path / "provenance" / "stage_report.json",
        {"stage": "report", "status": "complete"},
    )

    monkeypatch.setattr(cli, "load_config", lambda path=None: _ConfigStub())
    monkeypatch.setattr(cli, "_resolve_run", lambda config, args: tmp_path)
    monkeypatch.setattr(
        cli, "_initialize_provenance", lambda config, run_dir, smoke: None
    )
    monkeypatch.setattr(cli, "_curate", lambda config, run_dir, args: None)

    def fail_refit(config, run_dir, args):
        raise RuntimeError("Bayesian batch failed")

    monkeypatch.setattr(cli, "_refit", fail_refit)

    with pytest.raises(RuntimeError, match="Bayesian batch failed"):
        cli.main(["all", "--smoke"])

    refit = json.loads(
        (tmp_path / "provenance" / "stage_refit.json").read_text(encoding="utf-8")
    )
    chain = json.loads(
        (tmp_path / "provenance" / "stage_all.json").read_text(encoding="utf-8")
    )
    assert refit["status"] == "failed"
    assert chain["status"] == "failed"
    assert chain["failed_stage"] == "refit"
    assert not (tmp_path / "artifact_manifest.json").exists()
    assert not (tmp_path / "provenance" / "stage_report.json").exists()
