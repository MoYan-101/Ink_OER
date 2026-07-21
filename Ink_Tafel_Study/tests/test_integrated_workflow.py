from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ink_tafel_study.cli import _require_formal_bayesian_approval
from ink_tafel_study.config import load_config
from ink_tafel_study.integrated_workflow import (
    PRIMARY_TARGET,
    build_integrated_curation,
    build_integrated_targets,
)


def test_data0718_contract_is_training_ready_except_named_ppc(tmp_path) -> None:
    config = load_config()
    curated = build_integrated_curation(
        dataset_dir=config.resolve_path("canonical_dataset", must_exist=True),
        output_dir=tmp_path / "data",
        panel_names=tuple(config.value("feature_panels.enabled")),
    )
    records = pd.read_csv(curated["records"])
    curation_qa = json.loads(curated["curation_qa"].read_text())

    assert len(records) == records["record_id"].nunique() == 97
    assert records["sample_record"].astype(int).tolist() == list(range(1, 98))
    assert records["curve_id"].nunique() == 97
    assert "sr050" not in set(records["curve_id"])
    assert records["ir_correction_status"].value_counts().to_dict() == {
        "not_reported_or_unverifiable": 41,
        "reported_corrected": 38,
        "reported_not_corrected": 18,
    }
    assert (
        records[
            "solvent_mixture_property_proxy_dielectric_constant_estimated_flag"
        ].sum()
        == 31
    )
    assert curation_qa["pre_ppc_ml_ready"] is True
    assert curation_qa["remaining_formal_training_gate"] == "named_manual_PPC_review"

    schema = pd.read_csv(curated["panel_schema"])
    assert not schema["status"].eq("missing").any()
    selected = set(schema["selected_column"].dropna())
    assert "ir_correction_status" in selected
    assert "catalyst_loading_mg_cm2_selected" in selected
    assert (
        "solvent_mixture_property_proxy_dielectric_constant_best_available"
        in selected
    )
    assert (
        "solvent_mixture_property_proxy_dielectric_constant_estimated_flag"
        in selected
    )

    outputs = build_integrated_targets(
        dataset_dir=config.resolve_path("canonical_dataset", must_exist=True),
        records_path=curated["records"],
        ppc_review_path=config.resolve_path("ppc_review_registry", must_exist=True),
        output_dir=tmp_path / "targets",
        expected_primary_eligible=config.value("targets.expected_primary_eligible"),
        expected_primary_alkaline_eligible=config.value(
            "targets.expected_primary_alkaline_eligible"
        ),
    )
    targets = pd.read_csv(outputs["target_registry"])
    target_qa = json.loads(outputs["target_qa"].read_text())

    assert len(targets) == 291
    assert targets.groupby("target_name")["target_eligible"].sum().to_dict() == {
        "b_low_potential_mV_dec": 91,
        PRIMARY_TARGET: 89,
        "b_single_regime_mV_dec": 65,
    }
    primary = targets.loc[targets["target_name"].eq(PRIMARY_TARGET)]
    by_record = primary.set_index("record_id")
    assert np.isclose(by_record.loc[42, "target_value_mV_dec"], 83.23748400372898)
    assert np.isclose(by_record.loc[43, "target_value_mV_dec"], 40.56268520057031)
    assert pd.isna(by_record.loc[50, "target_value_mV_dec"])
    assert target_qa["primary_eligible_alkaline"] == 84
    released = [2, 7, 22, 31, 37, 59]
    assert by_record.loc[released, "target_eligible"].all()
    assert by_record.loc[released, "posterior_target_supported"].all()
    assert by_record.loc[released, "sample_candidate_gate_reason"].eq(
        "exact_2mA_continuous_target_does_not_require_regime_category"
    ).all()
    assert bool(by_record.loc[80, "target_eligible"])
    assert bool(by_record.loc[80, "posterior_target_supported"])
    assert np.isclose(by_record.loc[80, "target_value_mV_dec"], 58.385200944780664)
    assert target_qa["only_remaining_formal_gate"] == "named_manual_PPC_review"
    assert target_qa["posterior_draw_aggregate"]["hard_checks"] == {
        "curves_match_primary_target_count": True,
        "eligible_curve_set_exact": True,
        "no_draw_key_duplicates": True,
        "records_match_primary_target_count": True,
        "rows_match_supported_draw_count": True,
    }
    assert target_qa["posterior_draw_aggregate"]["expected_rows"] == 711550

    with pytest.raises(RuntimeError, match=r"0/97 approved"):
        _require_formal_bayesian_approval(tmp_path, smoke=False)
    _require_formal_bayesian_approval(tmp_path, smoke=True)
