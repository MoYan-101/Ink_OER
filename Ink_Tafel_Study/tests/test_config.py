from pathlib import Path

from ink_tafel_study.config import load_config


def test_registered_protocol_is_locked() -> None:
    config = load_config()
    assert config.value("study.causal_claim_allowed") is False
    assert config.value("targets.fixed_current_mA_cm2") == 2.0
    assert config.value("targets.numeric_minimum_branch_forbidden") is True
    assert config.value("validation.outer_folds") == 5
    assert config.value("validation.outer_repeats") == 10
    assert config.value("validation.inner_folds") == 4
    assert config.value("feature_panels.primary_comparison.reference") == "context"
    assert config.value("feature_panels.primary_comparison.augmented") == "context_plus_ink"
    assert {
        "context_plus_ink_amounts",
        "context_plus_property_proxy_core",
        "context_plus_property_proxy_4p_source_backed",
        "context_plus_property_proxy_4p_estimated",
    }.issubset(set(config.value("feature_panels.enabled")))
    assert (
        config.value("feature_panels.property_protocol_amendment.timing")
        == "before_formal_outer_results"
    )
    assert (
        config.value(
            "feature_panels.property_protocol_amendment.property_increment_reference"
        )
        == "context_plus_ink_amounts"
    )
    assert (
        config.value(
            "feature_panels.property_protocol_amendment.property_representation_reference"
        )
        == "context_plus_ink"
    )
    assert (
        config.value("interpretation.importance_panel")
        == "context_plus_property_proxy_4p_estimated"
    )
    assert config.value("curation.source_mode") == "canonical_97"
    assert config.value("curation.expected_curves") == 97
    assert config.value("curation.expected_evidence_curves") == 97
    assert config.value("study.version") == "4.0.0"
    assert config.value("targets.expected_primary_eligible") == 89
    assert config.value("targets.expected_primary_alkaline_eligible") == 84
    assert config.value("targets.expected_low_branch_eligible") == 91
    assert config.value("targets.expected_single_regime_eligible") == 65
    assert config.value("interpretation.outer_test_target_use") == "posthoc_metric_only"
    assert config.value("interpretation.mechanistic_claim_allowed") is False


def test_canonical_dataset_is_the_only_active_data_source() -> None:
    config = load_config()
    dataset = config.resolve_path("canonical_dataset")
    assert dataset.name == "canonical_97"
    assert (dataset / "master.csv").is_file()
    assert (dataset / "ml_ready.csv").is_file()


def test_every_registered_input_is_hash_frozen() -> None:
    config = load_config()
    policy = config.section("input_hashes")
    registered = set(policy["expected"])
    configured = set(config.section("paths")) - {"output_root"}

    assert policy["enforce"] is True
    assert registered == configured
    assert all(len(str(value)) == 64 for value in policy["expected"].values())
    assert registered == {"canonical_dataset", "ppc_review_registry"}
