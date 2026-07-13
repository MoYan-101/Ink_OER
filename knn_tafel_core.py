from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier


TARGET_ALIASES = [
    "tafel_slope_mV_dec",
    "y_tafel_slope_mV_dec",
    "Tafel slope (mV/dec)",
    "Tafel slope (mV dec-1)",
    "tafel_slope",
]
OVERPOTENTIAL_ALIASES = [
    "overpotential",
    "eta10",
    "eta_10",
    "y_overpotential_10mA_mV",
    "10 mA/cm2 Overpotential (mV)",
]
ID_ALIASES = {
    "paper_id": [
        "paper_id",
        "publication_id",
        "doi",
        "DOI",
        "paper_name",
        "Name",
        "source_year",
        "Year",
    ],
    "sample_id": ["sample_id", "sample_record", "Record ID", "record_id"],
}
NA_VALUES = ["", " ", "NA", "N/A", "na", "nan", "NaN", "None", "none", "-", "--"]

ANCHORS = [40, 60, 120]
HIGH_SLOPE_THRESHOLD = 120
# Treat very-near-120 literature values as 120-like instead of high-slope.
HIGH_SLOPE_BOUNDARY_TOLERANCE = 2
HIGH_SLOPE_ASSIGNMENT_THRESHOLD = HIGH_SLOPE_THRESHOLD + HIGH_SLOPE_BOUNDARY_TOLERANCE
SIGMA_SOFT_LABEL = 15
RANDOM_SEED = 42
OUTER_N_SPLITS = 5
OUTER_REPEATS = 10
K_GRID = [1, 3, 5, 7, 9, 11, 15, 21, 31]
TEST_SIZE = 0.2
HIGH_FOCUS_CLASS = "high_gt120"
DEFAULT_DECISION_THRESHOLD_GRID = [0.25, 0.33, 0.5, 0.67, 0.8]
DEFAULT_HIGH_GT120_THRESHOLD_GRID = [0.10, 0.15, 0.20, 0.25, 0.33, 0.50, 0.67, 0.80, 1.00]
DEFAULT_HIGH_GT120_RECALL_MIN = 0.28
DEFAULT_HIGH_GT120_ACCURACY_DROP_MAX = 0.03
DEFAULT_PERMUTATION_REPEATS = 5
DEFAULT_ALE_TOP_N = 4
DEFAULT_ALE_BINS = 6
DEFAULT_NEIGHBOR_HEATMAP_MAX_QUERIES = 30
DEFAULT_NEIGHBOR_EXPLANATION_K = 5
DEFAULT_K_SELECTION_METRIC = "accuracy"
DEFAULT_HIGH_RECALL_MIN = 0.0
DEFAULT_CONFIDENCE_THRESHOLDS = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
DEFAULT_CATEGORICAL_DISTANCE_MODE = "exact_match"
CATEGORICAL_DISTANCE_MODES = ["exact_match", "target_distribution"]
DEFAULT_TARGET_DISTRIBUTION_ALPHA = 1.0
DISTANCE_TUNING_GROUPS = ["solvent_composition", "catalyst", "ink", "deposition", "transport"]
DEFAULT_DISTANCE_TUNING_TRIALS = 50
DEFAULT_DISTANCE_TUNING_ACCURACY_IMPROVEMENT_MIN = 0.005
DEFAULT_DISTANCE_TUNING_MACRO_F1_DROP_MAX = 0.01
DEFAULT_DISTANCE_TUNING_BALANCED_ACCURACY_DROP_MAX = 0.01
DEFAULT_DISTANCE_TUNING_HIGH_RECALL_DROP_MAX = 0.03
NO_CONDUCTIVE_AGENT_LABEL = "none"
EPS = 1e-9
LOG_EPS = 1e-6
MAINLINE_FEATURE_SUBSET = "phys_solvent_composition_best11"
MAINLINE_SELECTED_MEMBERS = ["active_equal", "active_solvent_volumes_x0p5"]
MAINLINE_THRESHOLD_MODE = "argmax"

BASE_INK_CATALYST_FEATURES = [
    "catalyst_type",
    "catalyst_mass_mg",
    "conductive_agent_type",
    "conductive_agent_mass_mg",
    "nafion_solution_volume_ratio_uL_mgcat",
    "V_acetone",
    "V_deionized_water",
    "V_ethanol",
    "V_isopropanol",
    "V_methanol",
    "total_solvent_volume_uL",
    "ultrasonication_time_min",
    "catalyst_loading_mg_cm2",
    "conductive_agent_loading_mg_cm2",
]
MINIMAL_PROTOCOL_ELECTROLYTE_FEATURES = [
    "electrolyte",
    "electrolyte_pH_approx",
    "pH",
    "dropwise_addition_uL",
    "rpm",
    "scan_rate_mV_s",
]
CURRENT_BEST_DROP_FEATURES = [
    "total_solvent_volume_uL",
    "V_acetone",
    "ultrasonication_time_min",
]
BEST11_FEATURES = [
    col for col in BASE_INK_CATALYST_FEATURES if col not in CURRENT_BEST_DROP_FEATURES
]
DROP_TOTAL_ULTRASONICATION_FEATURES = [
    col
    for col in BASE_INK_CATALYST_FEATURES
    if col not in {"total_solvent_volume_uL", "ultrasonication_time_min"}
]
RAW_SOLVENT_VOLUME_FEATURES = [
    "V_acetone",
    "V_deionized_water",
    "V_ethanol",
    "V_isopropanol",
    "V_methanol",
]
BEST11_NO_RAW_SOLVENT_VOLUME_FEATURES = [
    col for col in BEST11_FEATURES if col not in RAW_SOLVENT_VOLUME_FEATURES
]
EXISTING_PHYSICAL_FEATURES = [
    "solvent_ratio_sum_uL_mgcat",
    "F_acetone",
    "F_deionized_water",
    "F_ethanol",
    "F_isopropanol",
    "F_methanol",
    "nafion_to_solvent_ratio",
    "conductive_agent_present",
    "conductive_agent_mass_ratio_to_catalyst",
    "conductive_solid_fraction",
    "total_loading_mg_cm2",
    "conductive_loading_fraction",
    "physics_viscosity_Pa_s",
    "log10_physics_viscosity_Pa_s",
    "physics_surface_tension_N_m",
    "physics_density_kg_m3",
    "physics_dielectric_constant",
]
PHYSICAL_CONCENTRATION_FEATURES = [
    "total_liquid_ratio_uL_mgcat",
    "catalyst_concentration_mg_mL",
    "solid_concentration_mg_mL",
    "log10_catalyst_concentration_mg_mL",
    "log10_solid_concentration_mg_mL",
    "ink_dilution_uL_mgsolid",
]
PHYSICAL_DEPOSITION_FEATURES = [
    "deposited_catalyst_dose_mg",
    "deposited_solid_dose_mg",
    "loading_to_concentration_ratio",
    "estimated_coated_area_cm2",
]
PHYSICAL_SOLVENT_COMPOSITION_FEATURES = [
    "alcohol_fraction",
    "organic_fraction",
    "water_to_alcohol_ratio",
    "ethanol_to_ipa_ratio",
    "n_solvents_present",
    "solvent_entropy",
    "dominant_solvent",
    "has_water",
    "has_ethanol",
    "has_isopropanol",
    "has_methanol",
    "has_acetone",
]
PHYSICAL_SOLVENT_COMPOSITION_CORE_FEATURES = [
    "organic_fraction",
    "solvent_entropy",
    "dominant_solvent",
    "ethanol_share_of_alcohol",
    "isopropanol_share_of_alcohol",
]
PHYSICAL_SOLVENT_STABLE_RATIO_FEATURES = [
    "solvent_balance_logratio",
    "ethanol_ipa_logratio",
    "solvent_system_family",
]
PHYSICAL_CATALYST_SOLVENT_INTERACTION_FEATURES = [
    "catalyst_type_dominant_solvent",
    "metal_center_dominant_solvent",
    "ru_organic_fraction",
    "ir_organic_fraction",
    "ru_solvent_entropy",
    "ir_solvent_entropy",
]
PHYSICAL_TRANSPORT_FEATURES = [
    "kinematic_viscosity_m2_s",
    "capillary_flow_proxy_m_s",
    "viscous_resistance_proxy_s_m",
    "dielectric_viscosity_ratio",
]
PHYSICAL_LOG_LOADING_FEATURES = [
    "log10_catalyst_loading_mg_cm2",
    "log10_total_loading_mg_cm2",
    "log10_conductive_agent_loading_mg_cm2_plus",
]
PHYSICAL_CATEGORICAL_FEATURES = [
    "conductive_agent_family",
    "catalyst_metal_center",
    "catalyst_phase_family",
]
PHYSICAL_DERIVED_FEATURES = list(
    dict.fromkeys(
        PHYSICAL_CONCENTRATION_FEATURES
        + PHYSICAL_DEPOSITION_FEATURES
        + PHYSICAL_SOLVENT_COMPOSITION_FEATURES
        + PHYSICAL_SOLVENT_COMPOSITION_CORE_FEATURES
        + PHYSICAL_SOLVENT_STABLE_RATIO_FEATURES
        + PHYSICAL_CATALYST_SOLVENT_INTERACTION_FEATURES
        + PHYSICAL_TRANSPORT_FEATURES
        + PHYSICAL_LOG_LOADING_FEATURES
        + PHYSICAL_CATEGORICAL_FEATURES
    )
)
PHYSICAL_FEATURE_GROUPS = {
    "concentration_dilution": PHYSICAL_CONCENTRATION_FEATURES,
    "deposition_dose": PHYSICAL_DEPOSITION_FEATURES,
    "solvent_composition": PHYSICAL_SOLVENT_COMPOSITION_FEATURES,
    "solvent_composition_core": PHYSICAL_SOLVENT_COMPOSITION_CORE_FEATURES,
    "solvent_composition_stable_ratio": PHYSICAL_SOLVENT_STABLE_RATIO_FEATURES,
    "catalyst_solvent_interaction": PHYSICAL_CATALYST_SOLVENT_INTERACTION_FEATURES,
    "transport_wetting": PHYSICAL_TRANSPORT_FEATURES,
    "log_loading": PHYSICAL_LOG_LOADING_FEATURES,
    "coarse_chemistry": PHYSICAL_CATEGORICAL_FEATURES,
}
PHYS_COMPACT_FEATURES = [
    "log10_catalyst_concentration_mg_mL",
    "log10_solid_concentration_mg_mL",
    "ink_dilution_uL_mgsolid",
    "deposited_catalyst_dose_mg",
    "deposited_solid_dose_mg",
    "alcohol_fraction",
    "organic_fraction",
    "water_to_alcohol_ratio",
    "n_solvents_present",
    "solvent_entropy",
    "kinematic_viscosity_m2_s",
    "capillary_flow_proxy_m_s",
    "log10_catalyst_loading_mg_cm2",
    "log10_total_loading_mg_cm2",
    "conductive_agent_family",
    "catalyst_metal_center",
    "catalyst_phase_family",
]
PHYSICAL_FEATURE_DEFINITIONS = [
    ("total_liquid_ratio_uL_mgcat", "concentration_dilution", "solvent_ratio_sum_uL_mgcat + nafion_solution_volume_ratio_uL_mgcat", "uL mg_cat^-1"),
    ("catalyst_concentration_mg_mL", "concentration_dilution", "1000 / total_liquid_ratio_uL_mgcat", "mg mL^-1"),
    ("solid_concentration_mg_mL", "concentration_dilution", "1000 * (1 + conductive_agent_mass_ratio_to_catalyst) / total_liquid_ratio_uL_mgcat", "mg mL^-1"),
    ("log10_catalyst_concentration_mg_mL", "concentration_dilution", "log10(catalyst_concentration_mg_mL)", "log10(mg mL^-1)"),
    ("log10_solid_concentration_mg_mL", "concentration_dilution", "log10(solid_concentration_mg_mL)", "log10(mg mL^-1)"),
    ("ink_dilution_uL_mgsolid", "concentration_dilution", "total_liquid_ratio_uL_mgcat / (1 + conductive_agent_mass_ratio_to_catalyst)", "uL mg_solid^-1"),
    ("deposited_catalyst_dose_mg", "deposition_dose", "dropwise_addition_uL / total_liquid_ratio_uL_mgcat", "mg"),
    ("deposited_solid_dose_mg", "deposition_dose", "dropwise_addition_uL * solid_concentration_mg_mL / 1000", "mg"),
    ("loading_to_concentration_ratio", "deposition_dose", "catalyst_loading_mg_cm2 / catalyst_concentration_mg_mL", "mL cm^-2"),
    ("estimated_coated_area_cm2", "deposition_dose", "deposited_catalyst_dose_mg / catalyst_loading_mg_cm2", "cm^2"),
    ("alcohol_fraction", "solvent_composition", "F_ethanol + F_isopropanol + F_methanol", "dimensionless"),
    ("organic_fraction", "solvent_composition", "F_acetone + F_ethanol + F_isopropanol + F_methanol", "dimensionless"),
    ("water_to_alcohol_ratio", "solvent_composition", "F_deionized_water / (alcohol_fraction + eps)", "dimensionless"),
    ("ethanol_to_ipa_ratio", "solvent_composition", "F_ethanol / (F_isopropanol + eps)", "dimensionless"),
    ("n_solvents_present", "solvent_composition", "count(F_i > 0)", "count"),
    ("solvent_entropy", "solvent_composition", "-sum(F_i * log(F_i))", "dimensionless"),
    ("dominant_solvent", "solvent_composition", "argmax(F_i)", "category"),
    ("has_water", "solvent_composition", "F_deionized_water > 0", "0/1"),
    ("has_ethanol", "solvent_composition", "F_ethanol > 0", "0/1"),
    ("has_isopropanol", "solvent_composition", "F_isopropanol > 0", "0/1"),
    ("has_methanol", "solvent_composition", "F_methanol > 0", "0/1"),
    ("has_acetone", "solvent_composition", "F_acetone > 0", "0/1"),
    ("ethanol_share_of_alcohol", "solvent_composition_core", "F_ethanol / (alcohol_fraction + eps)", "dimensionless"),
    ("isopropanol_share_of_alcohol", "solvent_composition_core", "F_isopropanol / (alcohol_fraction + eps)", "dimensionless"),
    ("solvent_balance_logratio", "solvent_composition_stable_ratio", "log10((F_deionized_water + eps) / (organic_fraction + eps))", "dimensionless"),
    ("ethanol_ipa_logratio", "solvent_composition_stable_ratio", "log10((F_ethanol + eps) / (F_isopropanol + eps))", "dimensionless"),
    ("solvent_system_family", "solvent_composition_stable_ratio", "coarse solvent-system family", "category"),
    ("catalyst_type_dominant_solvent", "catalyst_solvent_interaction", "catalyst_type + dominant_solvent", "category"),
    ("metal_center_dominant_solvent", "catalyst_solvent_interaction", "catalyst_metal_center + dominant_solvent", "category"),
    ("ru_organic_fraction", "catalyst_solvent_interaction", "1[catalyst_metal_center == Ru] * organic_fraction", "dimensionless"),
    ("ir_organic_fraction", "catalyst_solvent_interaction", "1[catalyst_metal_center == Ir] * organic_fraction", "dimensionless"),
    ("ru_solvent_entropy", "catalyst_solvent_interaction", "1[catalyst_metal_center == Ru] * solvent_entropy", "dimensionless"),
    ("ir_solvent_entropy", "catalyst_solvent_interaction", "1[catalyst_metal_center == Ir] * solvent_entropy", "dimensionless"),
    ("kinematic_viscosity_m2_s", "transport_wetting", "physics_viscosity_Pa_s / physics_density_kg_m3", "m^2 s^-1"),
    ("capillary_flow_proxy_m_s", "transport_wetting", "physics_surface_tension_N_m / physics_viscosity_Pa_s", "m s^-1"),
    ("viscous_resistance_proxy_s_m", "transport_wetting", "physics_viscosity_Pa_s / physics_surface_tension_N_m", "s m^-1"),
    ("dielectric_viscosity_ratio", "transport_wetting", "physics_dielectric_constant / physics_viscosity_Pa_s", "Pa^-1 s^-1"),
    ("log10_catalyst_loading_mg_cm2", "log_loading", "log10(catalyst_loading_mg_cm2)", "log10(mg cm^-2)"),
    ("log10_total_loading_mg_cm2", "log_loading", "log10(total_loading_mg_cm2)", "log10(mg cm^-2)"),
    ("log10_conductive_agent_loading_mg_cm2_plus", "log_loading", "log10(conductive_agent_loading_mg_cm2 + eps)", "log10(mg cm^-2)"),
    ("conductive_agent_family", "coarse_chemistry", "coarse family from conductive_agent_type", "category"),
    ("catalyst_metal_center", "coarse_chemistry", "Ru/Ir parsed from catalyst_type", "category"),
    ("catalyst_phase_family", "coarse_chemistry", "oxide/metal parsed from catalyst_type", "category"),
]
FEATURE_SUBSETS = {
    "ink_catalyst": {"keep": BASE_INK_CATALYST_FEATURES, "drop": []},
    "all_features": {"drop": []},
    "drop_acetone": {"keep": BASE_INK_CATALYST_FEATURES, "drop": ["V_acetone"]},
    "drop_total_solvent": {
        "keep": BASE_INK_CATALYST_FEATURES,
        "drop": ["total_solvent_volume_uL"],
    },
    "drop_total_ultrasonication": {
        "keep": BASE_INK_CATALYST_FEATURES,
        "drop": ["total_solvent_volume_uL", "ultrasonication_time_min"],
    },
    "drop_total_acetone_ultrasonication": {
        "keep": BASE_INK_CATALYST_FEATURES,
        "drop": CURRENT_BEST_DROP_FEATURES,
    },
    "best11_no_catalyst_type": {
        "keep": BASE_INK_CATALYST_FEATURES,
        "drop": CURRENT_BEST_DROP_FEATURES + ["catalyst_type"],
    },
    "ink_catalyst_min_protocol_electrolyte": {
        "keep": BASE_INK_CATALYST_FEATURES + MINIMAL_PROTOCOL_ELECTROLYTE_FEATURES,
        "drop": [],
    },
    "drop_total_acetone_ultrasonication_min_protocol_electrolyte": {
        "keep": BASE_INK_CATALYST_FEATURES + MINIMAL_PROTOCOL_ELECTROLYTE_FEATURES,
        "drop": CURRENT_BEST_DROP_FEATURES,
    },
    "phys_concentration_best11": {
        "keep": BEST11_FEATURES + PHYSICAL_CONCENTRATION_FEATURES,
        "drop": [],
    },
    "phys_deposition_best11": {
        "keep": BEST11_FEATURES + ["dropwise_addition_uL"] + PHYSICAL_DEPOSITION_FEATURES,
        "drop": [],
    },
    "phys_solvent_composition_best11": {
        "keep": BEST11_FEATURES + PHYSICAL_SOLVENT_COMPOSITION_FEATURES,
        "drop": [],
    },
    "phys_solvent_composition_best11_no_raw_volumes": {
        "keep": BEST11_NO_RAW_SOLVENT_VOLUME_FEATURES + PHYSICAL_SOLVENT_COMPOSITION_FEATURES,
        "drop": [],
    },
    "phys_solvent_composition_core_best11": {
        "keep": BEST11_FEATURES + PHYSICAL_SOLVENT_COMPOSITION_CORE_FEATURES,
        "drop": [],
    },
    "phys_solvent_composition_core_no_raw_volumes": {
        "keep": BEST11_NO_RAW_SOLVENT_VOLUME_FEATURES
        + PHYSICAL_SOLVENT_COMPOSITION_CORE_FEATURES,
        "drop": [],
    },
    "phys_solvent_composition_logratio_best11": {
        "keep": BEST11_FEATURES
        + [
            "solvent_balance_logratio",
            "ethanol_ipa_logratio",
            "solvent_entropy",
            "dominant_solvent",
            "solvent_system_family",
        ],
        "drop": [],
    },
    "phys_catalyst_solvent_interaction_best11": {
        "keep": BEST11_FEATURES
        + PHYSICAL_SOLVENT_COMPOSITION_CORE_FEATURES
        + PHYSICAL_CATALYST_SOLVENT_INTERACTION_FEATURES,
        "drop": [],
    },
    "phys_catalyst_solvent_interaction_no_raw_volumes": {
        "keep": BEST11_NO_RAW_SOLVENT_VOLUME_FEATURES
        + PHYSICAL_SOLVENT_COMPOSITION_CORE_FEATURES
        + PHYSICAL_CATALYST_SOLVENT_INTERACTION_FEATURES,
        "drop": [],
    },
    "phys_catalyst_solvent_interaction_full_best11": {
        "keep": BEST11_FEATURES
        + PHYSICAL_SOLVENT_COMPOSITION_FEATURES
        + PHYSICAL_CATALYST_SOLVENT_INTERACTION_FEATURES,
        "drop": [],
    },
    "phys_transport_best11": {
        "keep": BEST11_FEATURES
        + [
            "physics_viscosity_Pa_s",
            "log10_physics_viscosity_Pa_s",
            "physics_surface_tension_N_m",
            "physics_density_kg_m3",
            "physics_dielectric_constant",
        ]
        + PHYSICAL_TRANSPORT_FEATURES,
        "drop": [],
    },
    "phys_categorical_best11": {
        "keep": BEST11_FEATURES + PHYSICAL_CATEGORICAL_FEATURES,
        "drop": [],
    },
    "phys_compact_best11": {
        "keep": BEST11_FEATURES + PHYS_COMPACT_FEATURES,
        "drop": [],
    },
    "phys_compact_no_raw_solvent_volumes": {
        "keep": BEST11_NO_RAW_SOLVENT_VOLUME_FEATURES + PHYS_COMPACT_FEATURES,
        "drop": [],
    },
    "phys_compact_drop_total_ultrasonication": {
        "keep": DROP_TOTAL_ULTRASONICATION_FEATURES + PHYS_COMPACT_FEATURES,
        "drop": [],
    },
}
DEFAULT_BASELINE_FEATURE_SUBSET = "drop_total_acetone_ultrasonication"
DEFAULT_OPTUNA_FEATURE_SUBSETS = [
    "drop_total_acetone_ultrasonication_min_protocol_electrolyte",
    "phys_concentration_best11",
    "phys_deposition_best11",
    "ink_catalyst_min_protocol_electrolyte",
    "phys_solvent_composition_best11",
    "phys_solvent_composition_best11_no_raw_volumes",
    "phys_solvent_composition_core_best11",
    "phys_solvent_composition_core_no_raw_volumes",
    "phys_solvent_composition_logratio_best11",
    "phys_catalyst_solvent_interaction_best11",
    "phys_catalyst_solvent_interaction_no_raw_volumes",
    "phys_catalyst_solvent_interaction_full_best11",
    "phys_transport_best11",
    "drop_total_acetone_ultrasonication",
    "phys_categorical_best11",
    "phys_compact_best11",
    "drop_acetone",
    "phys_compact_no_raw_solvent_volumes",
    "drop_total_ultrasonication",
    "phys_compact_drop_total_ultrasonication",
    "drop_total_solvent",
    "ink_catalyst",
    "best11_no_catalyst_type",
]

BLOCKS = {
    "solvent_composition": [
        "F_acetone",
        "F_deionized_water",
        "F_ethanol",
        "F_isopropanol",
        "F_methanol",
        "alcohol_fraction",
        "organic_fraction",
        "water_to_alcohol_ratio",
        "ethanol_to_ipa_ratio",
        "n_solvents_present",
        "solvent_entropy",
        "dominant_solvent",
        "has_water",
        "has_ethanol",
        "has_isopropanol",
        "has_methanol",
        "has_acetone",
        "ethanol_share_of_alcohol",
        "isopropanol_share_of_alcohol",
        "solvent_balance_logratio",
        "ethanol_ipa_logratio",
        "solvent_system_family",
    ],
    "catalyst_solvent_interaction": [
        "catalyst_type_dominant_solvent",
        "metal_center_dominant_solvent",
        "ru_organic_fraction",
        "ir_organic_fraction",
        "ru_solvent_entropy",
        "ir_solvent_entropy",
    ],
    "ink": [
        "conductive_agent_type",
        "conductive_agent_mass_mg",
        "conductive_agent_loading_mg_cm2",
        "nafion_solution_volume_ratio_uL_mgcat",
        "V_acetone",
        "V_deionized_water",
        "V_ethanol",
        "V_isopropanol",
        "V_methanol",
        "total_solvent_volume_uL",
        "ultrasonication_time_min",
        "solvent_ratio_sum_uL_mgcat",
        "F_acetone",
        "F_deionized_water",
        "F_ethanol",
        "F_isopropanol",
        "F_methanol",
        "nafion_to_solvent_ratio",
        "conductive_agent_present",
        "conductive_agent_mass_ratio_to_catalyst",
        "conductive_solid_fraction",
        "total_liquid_ratio_uL_mgcat",
        "catalyst_concentration_mg_mL",
        "solid_concentration_mg_mL",
        "log10_catalyst_concentration_mg_mL",
        "log10_solid_concentration_mg_mL",
        "ink_dilution_uL_mgsolid",
        "alcohol_fraction",
        "organic_fraction",
        "water_to_alcohol_ratio",
        "ethanol_to_ipa_ratio",
        "n_solvents_present",
        "solvent_entropy",
        "dominant_solvent",
        "has_water",
        "has_ethanol",
        "has_isopropanol",
        "has_methanol",
        "has_acetone",
        "conductive_agent_family",
    ],
    "catalyst": [
        "catalyst_type",
        "catalyst_mass_mg",
        "catalyst_loading_mg_cm2",
        "total_loading_mg_cm2",
        "conductive_loading_fraction",
        "log10_catalyst_loading_mg_cm2",
        "log10_total_loading_mg_cm2",
        "log10_conductive_agent_loading_mg_cm2_plus",
        "catalyst_metal_center",
        "catalyst_phase_family",
    ],
    "deposition": [
        "deposited_catalyst_dose_mg",
        "deposited_solid_dose_mg",
        "loading_to_concentration_ratio",
        "estimated_coated_area_cm2",
    ],
    "transport": [
        "physics_viscosity_Pa_s",
        "log10_physics_viscosity_Pa_s",
        "physics_surface_tension_N_m",
        "physics_density_kg_m3",
        "physics_dielectric_constant",
        "kinematic_viscosity_m2_s",
        "capillary_flow_proxy_m_s",
        "viscous_resistance_proxy_s_m",
        "dielectric_viscosity_ratio",
    ],
    "protocol": [
        "dropwise_addition_uL",
        "rpm",
        "scan_rate_mV_s",
    ],
    "electrolyte": [
        "electrolyte",
        "electrolyte_pH_approx",
        "pH",
    ],
}
BLOCK_WEIGHTS = {
    "solvent_composition": 1.0,
    "catalyst_solvent_interaction": 1.0,
    "ink": 1.0,
    "catalyst": 1.0,
    "deposition": 1.0,
    "transport": 1.0,
    "protocol": 1.0,
    "electrolyte": 1.0,
}
SOLVENT_VOLUME_WEIGHT_COLUMNS = [
    "V_acetone",
    "V_deionized_water",
    "V_ethanol",
    "V_isopropanol",
    "V_methanol",
]
WEIGHT_PROFILES = {
    "equal": {"block_weights": {}, "feature_weights": {}},
    "solvent_volumes_x0p5": {
        "block_weights": {},
        "feature_weights": {col: 0.5 for col in SOLVENT_VOLUME_WEIGHT_COLUMNS},
    },
    "catalyst_type_x4": {
        "block_weights": {},
        "feature_weights": {"catalyst_type": 4.0},
    },
}
KNN_ENSEMBLE_MEMBER_CONFIGS = {
    "active_equal": {"subset": "__active__", "weight_profile": "equal"},
    "active_solvent_volumes_x0p5": {
        "subset": "__active__",
        "weight_profile": "solvent_volumes_x0p5",
    },
    "active_catalyst_type_x4": {
        "subset": "__active__",
        "weight_profile": "catalyst_type_x4",
    },
    "drop_acetone_equal": {"subset": "drop_acetone", "weight_profile": "equal"},
    "drop_total_ultrasonication_equal": {
        "subset": "drop_total_ultrasonication",
        "weight_profile": "equal",
    },
    "drop_total_solvent_equal": {"subset": "drop_total_solvent", "weight_profile": "equal"},
    "best11_equal": {
        "subset": "drop_total_acetone_ultrasonication",
        "weight_profile": "equal",
    },
}
DEFAULT_ENSEMBLE_MEMBER_POOL = list(KNN_ENSEMBLE_MEMBER_CONFIGS)
DEFAULT_LOOP_ENSEMBLE_MIN_MEMBERS = 2
DEFAULT_LOOP_ENSEMBLE_MAX_MEMBERS = 5


@dataclass
class PreparedData:
    raw_df: pd.DataFrame
    typed_df: pd.DataFrame
    target_col: str
    base_feature_cols: list[str]
    numeric_cols: list[str]
    categorical_cols: list[str]
    y_tafel: np.ndarray
    anchor4_regime: np.ndarray
    y_regime: np.ndarray
    derived: pd.DataFrame
    labels: list[str]


def read_table(path: Path, sheet: str | None = None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input data file not found: {path}")
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls", ".xlsm"}:
        sheet_name: str | int | None = sheet if sheet is not None else 0
        if isinstance(sheet_name, str):
            try:
                sheet_name = int(sheet_name)
            except ValueError:
                pass
        return pd.read_excel(path, sheet_name=sheet_name, na_values=NA_VALUES)
    if suffix in {".csv", ".txt"}:
        return pd.read_csv(path, keep_default_na=True, na_values=NA_VALUES)
    raise ValueError(f"Unsupported input suffix '{suffix}'. Use CSV or Excel.")


def resolve_target_col(columns: list[str]) -> str:
    for alias in TARGET_ALIASES:
        if alias in columns:
            return alias
    raise ValueError(
        "Could not find Tafel slope target column. Tried: "
        + ", ".join(TARGET_ALIASES)
    )


def resolve_id_cols(columns: list[str]) -> list[str]:
    resolved: list[str] = []
    for canonical, aliases in ID_ALIASES.items():
        for alias in aliases:
            if alias in columns:
                resolved.append(alias)
                break
        if canonical in columns and canonical not in resolved:
            resolved.append(canonical)
    return list(dict.fromkeys(resolved))


def _numeric_or_nan(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype=float)


def _positive_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denominator = pd.to_numeric(denominator, errors="coerce")
    numerator = pd.to_numeric(numerator, errors="coerce")
    valid = denominator > 0
    out = pd.Series(np.nan, index=numerator.index, dtype=float)
    out.loc[valid] = numerator.loc[valid] / denominator.loc[valid]
    return out


def _positive_log10(values: pd.Series, eps: float = 0.0) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    shifted = numeric + float(eps)
    out = pd.Series(np.nan, index=numeric.index, dtype=float)
    valid = shifted > 0
    out.loc[valid] = np.log10(shifted.loc[valid])
    return out


def _conductive_agent_family(value: object) -> str:
    if canonical_missing(value):
        return NO_CONDUCTIVE_AGENT_LABEL
    text = str(value).strip().lower()
    if not text or text == NO_CONDUCTIVE_AGENT_LABEL:
        return NO_CONDUCTIVE_AGENT_LABEL
    if any(token in text for token in ["black", "acetylene", "ketjen", "vulcan"]):
        return "carbon_black_like"
    if "carbon" in text:
        return "other_carbon"
    return "other"


def _catalyst_metal_center(value: object) -> str:
    if canonical_missing(value):
        return "unknown"
    text = str(value).strip().lower()
    if "ru" in text:
        return "Ru"
    if "ir" in text:
        return "Ir"
    return "other"


def _catalyst_phase_family(value: object) -> str:
    if canonical_missing(value):
        return "unknown"
    text = str(value).strip().lower()
    if "o2" in text or "oxide" in text:
        return "oxide"
    if text in {"ir", "ru"}:
        return "metal"
    return "other"


def _solvent_system_family(row: pd.Series) -> str:
    has_water = bool(row.get("has_water", 0))
    has_acetone = bool(row.get("has_acetone", 0))
    has_alcohol = bool(
        row.get("has_ethanol", 0) or row.get("has_isopropanol", 0) or row.get("has_methanol", 0)
    )
    if has_water and has_alcohol and has_acetone:
        return "water_alcohol_acetone"
    if has_water and has_alcohol:
        return "water_alcohol"
    if has_water and has_acetone:
        return "water_acetone"
    if has_water:
        return "water_only"
    if has_alcohol:
        return "alcohol_only"
    return "other"


def add_physical_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add physically motivated descriptors derived only from input columns."""
    out = df.copy()
    solvent_cols = [
        "F_acetone",
        "F_deionized_water",
        "F_ethanol",
        "F_isopropanol",
        "F_methanol",
    ]
    volume_cols = [
        "V_acetone",
        "V_deionized_water",
        "V_ethanol",
        "V_isopropanol",
        "V_methanol",
    ]

    solvent_ratio_sum = _numeric_or_nan(out, "solvent_ratio_sum_uL_mgcat")
    if solvent_ratio_sum.isna().all():
        solvent_ratio_sum = sum((_numeric_or_nan(out, col) for col in volume_cols))
    nafion_ratio = _numeric_or_nan(out, "nafion_solution_volume_ratio_uL_mgcat")
    total_liquid_ratio = solvent_ratio_sum + nafion_ratio
    out["total_liquid_ratio_uL_mgcat"] = total_liquid_ratio

    catalyst_conc = _positive_divide(pd.Series(1000.0, index=out.index), total_liquid_ratio)
    conductive_ratio = _numeric_or_nan(out, "conductive_agent_mass_ratio_to_catalyst")
    if conductive_ratio.isna().all():
        conductive_ratio = _positive_divide(
            _numeric_or_nan(out, "conductive_agent_mass_mg"),
            _numeric_or_nan(out, "catalyst_mass_mg"),
        )
    solid_factor = 1.0 + conductive_ratio.fillna(0.0)
    solid_conc = _positive_divide(1000.0 * solid_factor, total_liquid_ratio)
    out["catalyst_concentration_mg_mL"] = catalyst_conc
    out["solid_concentration_mg_mL"] = solid_conc
    out["log10_catalyst_concentration_mg_mL"] = _positive_log10(catalyst_conc)
    out["log10_solid_concentration_mg_mL"] = _positive_log10(solid_conc)
    out["ink_dilution_uL_mgsolid"] = _positive_divide(total_liquid_ratio, solid_factor)

    dropwise = _numeric_or_nan(out, "dropwise_addition_uL")
    out["deposited_catalyst_dose_mg"] = _positive_divide(dropwise, total_liquid_ratio)
    out["deposited_solid_dose_mg"] = dropwise * solid_conc / 1000.0
    out["loading_to_concentration_ratio"] = _positive_divide(
        _numeric_or_nan(out, "catalyst_loading_mg_cm2"), catalyst_conc
    )
    out["estimated_coated_area_cm2"] = _positive_divide(
        out["deposited_catalyst_dose_mg"],
        _numeric_or_nan(out, "catalyst_loading_mg_cm2"),
    )

    fractions = pd.DataFrame(
        {col: _numeric_or_nan(out, col).fillna(0.0).clip(lower=0.0) for col in solvent_cols},
        index=out.index,
    )
    out["alcohol_fraction"] = (
        fractions["F_ethanol"] + fractions["F_isopropanol"] + fractions["F_methanol"]
    )
    out["organic_fraction"] = (
        fractions["F_acetone"]
        + fractions["F_ethanol"]
        + fractions["F_isopropanol"]
        + fractions["F_methanol"]
    )
    out["water_to_alcohol_ratio"] = fractions["F_deionized_water"] / (
        out["alcohol_fraction"] + EPS
    )
    out["ethanol_to_ipa_ratio"] = fractions["F_ethanol"] / (
        fractions["F_isopropanol"] + EPS
    )
    out["n_solvents_present"] = (fractions > 0).sum(axis=1)
    entropy_terms = fractions.where(fractions > 0, np.nan)
    out["solvent_entropy"] = -(entropy_terms * np.log(entropy_terms)).sum(axis=1)
    solvent_names = {
        "F_acetone": "acetone",
        "F_deionized_water": "water",
        "F_ethanol": "ethanol",
        "F_isopropanol": "isopropanol",
        "F_methanol": "methanol",
    }
    dominant = fractions.idxmax(axis=1).map(solvent_names)
    dominant.loc[fractions.sum(axis=1) <= 0] = "none"
    out["dominant_solvent"] = dominant.astype("string")
    out["has_water"] = (fractions["F_deionized_water"] > 0).astype(int)
    out["has_ethanol"] = (fractions["F_ethanol"] > 0).astype(int)
    out["has_isopropanol"] = (fractions["F_isopropanol"] > 0).astype(int)
    out["has_methanol"] = (fractions["F_methanol"] > 0).astype(int)
    out["has_acetone"] = (fractions["F_acetone"] > 0).astype(int)
    out["ethanol_share_of_alcohol"] = fractions["F_ethanol"] / (
        out["alcohol_fraction"] + EPS
    )
    out["isopropanol_share_of_alcohol"] = fractions["F_isopropanol"] / (
        out["alcohol_fraction"] + EPS
    )
    out["solvent_balance_logratio"] = np.log10(
        (fractions["F_deionized_water"] + LOG_EPS) / (out["organic_fraction"] + LOG_EPS)
    )
    out["ethanol_ipa_logratio"] = np.log10(
        (fractions["F_ethanol"] + LOG_EPS) / (fractions["F_isopropanol"] + LOG_EPS)
    )
    out["solvent_system_family"] = out.apply(_solvent_system_family, axis=1)

    viscosity = _numeric_or_nan(out, "physics_viscosity_Pa_s")
    density = _numeric_or_nan(out, "physics_density_kg_m3")
    surface_tension = _numeric_or_nan(out, "physics_surface_tension_N_m")
    dielectric = _numeric_or_nan(out, "physics_dielectric_constant")
    out["kinematic_viscosity_m2_s"] = _positive_divide(viscosity, density)
    out["capillary_flow_proxy_m_s"] = _positive_divide(surface_tension, viscosity)
    out["viscous_resistance_proxy_s_m"] = _positive_divide(viscosity, surface_tension)
    out["dielectric_viscosity_ratio"] = _positive_divide(dielectric, viscosity)

    out["log10_catalyst_loading_mg_cm2"] = _positive_log10(
        _numeric_or_nan(out, "catalyst_loading_mg_cm2")
    )
    out["log10_total_loading_mg_cm2"] = _positive_log10(
        _numeric_or_nan(out, "total_loading_mg_cm2")
    )
    out["log10_conductive_agent_loading_mg_cm2_plus"] = _positive_log10(
        _numeric_or_nan(out, "conductive_agent_loading_mg_cm2"), LOG_EPS
    )

    out["conductive_agent_family"] = out.get(
        "conductive_agent_type", pd.Series(np.nan, index=out.index)
    ).map(_conductive_agent_family)
    out["catalyst_metal_center"] = out.get(
        "catalyst_type", pd.Series(np.nan, index=out.index)
    ).map(_catalyst_metal_center)
    out["catalyst_phase_family"] = out.get(
        "catalyst_type", pd.Series(np.nan, index=out.index)
    ).map(_catalyst_phase_family)
    catalyst_text = out.get("catalyst_type", pd.Series("unknown", index=out.index)).astype("string").fillna("unknown")
    metal_text = out["catalyst_metal_center"].astype("string").fillna("unknown")
    solvent_text = out["dominant_solvent"].astype("string").fillna("unknown")
    out["catalyst_type_dominant_solvent"] = catalyst_text + "|" + solvent_text
    out["metal_center_dominant_solvent"] = metal_text + "|" + solvent_text
    is_ru = out["catalyst_metal_center"].astype(str).eq("Ru").astype(float)
    is_ir = out["catalyst_metal_center"].astype(str).eq("Ir").astype(float)
    out["ru_organic_fraction"] = is_ru * out["organic_fraction"]
    out["ir_organic_fraction"] = is_ir * out["organic_fraction"]
    out["ru_solvent_entropy"] = is_ru * out["solvent_entropy"]
    out["ir_solvent_entropy"] = is_ir * out["solvent_entropy"]
    return out


def physical_feature_definitions_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"feature": feature, "group": group, "formula": formula, "unit": unit}
            for feature, group, formula, unit in PHYSICAL_FEATURE_DEFINITIONS
        ]
    )


def physical_feature_diagnostics_frame(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    group_by_feature = {
        feature: group
        for group, features in PHYSICAL_FEATURE_GROUPS.items()
        for feature in features
    }
    for feature in PHYSICAL_DERIVED_FEATURES:
        if feature not in df.columns:
            continue
        series = df[feature]
        numeric = pd.to_numeric(series, errors="coerce")
        is_numeric = pd.api.types.is_numeric_dtype(series) or (
            series.notna().sum() > 0 and numeric.notna().sum() / series.notna().sum() >= 0.95
        )
        row: dict[str, Any] = {
            "feature": feature,
            "group": group_by_feature.get(feature, "unknown"),
            "dtype": "numeric" if is_numeric else "categorical",
            "missing_count": int(series.isna().sum()),
            "missing_fraction": float(series.isna().mean()),
            "unique_count": int(series.nunique(dropna=True)),
        }
        if is_numeric:
            row.update(
                {
                    "min": float(numeric.min(skipna=True)) if numeric.notna().any() else np.nan,
                    "q25": float(numeric.quantile(0.25)) if numeric.notna().any() else np.nan,
                    "median": float(numeric.median(skipna=True)) if numeric.notna().any() else np.nan,
                    "q75": float(numeric.quantile(0.75)) if numeric.notna().any() else np.nan,
                    "max": float(numeric.max(skipna=True)) if numeric.notna().any() else np.nan,
                    "top_value": np.nan,
                    "top_count": np.nan,
                }
            )
        else:
            counts = series.astype("string").value_counts(dropna=True)
            row.update(
                {
                    "min": np.nan,
                    "q25": np.nan,
                    "median": np.nan,
                    "q75": np.nan,
                    "max": np.nan,
                    "top_value": str(counts.index[0]) if not counts.empty else np.nan,
                    "top_count": int(counts.iloc[0]) if not counts.empty else np.nan,
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def solvent_feature_redundancy_diagnostics_frame(df: pd.DataFrame) -> pd.DataFrame:
    features = [
        col
        for col in (
            RAW_SOLVENT_VOLUME_FEATURES
            + PHYSICAL_SOLVENT_COMPOSITION_FEATURES
            + PHYSICAL_SOLVENT_COMPOSITION_CORE_FEATURES
            + PHYSICAL_SOLVENT_STABLE_RATIO_FEATURES
        )
        if col in df.columns and pd.api.types.is_numeric_dtype(pd.to_numeric(df[col], errors="coerce"))
    ]
    rows: list[dict[str, Any]] = []
    for i, feature_i in enumerate(features):
        series_i = pd.to_numeric(df[feature_i], errors="coerce")
        for feature_j in features[i:]:
            series_j = pd.to_numeric(df[feature_j], errors="coerce")
            valid = series_i.notna() & series_j.notna()
            corr = np.nan
            if int(valid.sum()) >= 3 and series_i.loc[valid].nunique() > 1 and series_j.loc[valid].nunique() > 1:
                corr = float(series_i.loc[valid].corr(series_j.loc[valid], method="spearman"))
            rows.append(
                {
                    "feature_i": feature_i,
                    "feature_j": feature_j,
                    "spearman_correlation": corr,
                    "abs_spearman_correlation": abs(corr) if np.isfinite(corr) else np.nan,
                    "n_complete": int(valid.sum()),
                }
            )
    return pd.DataFrame(rows).sort_values(
        "abs_spearman_correlation", ascending=False, na_position="last"
    )


def catalyst_solvent_interaction_diagnostics_frame(
    df: pd.DataFrame, y_regime: np.ndarray
) -> pd.DataFrame:
    working = df.copy()
    working["hard_regime"] = np.asarray(y_regime, dtype=str)
    features = [
        "dominant_solvent",
        "solvent_system_family",
        "catalyst_type_dominant_solvent",
        "metal_center_dominant_solvent",
    ]
    rows: list[dict[str, Any]] = []
    for feature in features:
        if feature not in working.columns:
            continue
        counts = (
            working.groupby([feature, "hard_regime"], dropna=False)
            .size()
            .reset_index(name="count")
        )
        totals = working.groupby(feature, dropna=False).size().rename("total").reset_index()
        counts = counts.merge(totals, on=feature, how="left")
        counts["fraction"] = counts["count"] / counts["total"]
        for _, row in counts.iterrows():
            rows.append(
                {
                    "interaction_feature": feature,
                    "interaction_value": str(row[feature]),
                    "hard_regime": str(row["hard_regime"]),
                    "count": int(row["count"]),
                    "total": int(row["total"]),
                    "fraction": float(row["fraction"]),
                }
            )
    return pd.DataFrame(rows)


def anchor_token(anchor: float | int) -> str:
    value = float(anchor)
    if value.is_integer():
        return str(int(value))
    return str(value).replace(".", "p")


def derive_targets(y: pd.Series) -> pd.DataFrame:
    values = pd.to_numeric(y, errors="coerce").to_numpy(dtype=float)
    target_df = pd.DataFrame(index=y.index)
    anchor_distance_cols: list[str] = []
    for anchor in ANCHORS:
        col = f"d{anchor_token(anchor)}"
        target_df[col] = np.abs(values - float(anchor))
        anchor_distance_cols.append(col)
    target_df["dmin"] = target_df[anchor_distance_cols].min(axis=1)

    regimes: list[str] = []
    for value in values:
        if value > HIGH_SLOPE_ASSIGNMENT_THRESHOLD:
            regimes.append("high_gt120")
        else:
            nearest_anchor = min(ANCHORS, key=lambda a: abs(value - float(a)))
            regimes.append(f"{anchor_token(nearest_anchor)}_like")
    target_df["anchor4_regime"] = regimes

    anchors_arr = np.asarray(ANCHORS, dtype=float)
    deltas = values[:, None] - anchors_arr[None, :]
    logits = np.exp(-(deltas**2) / (2 * SIGMA_SOFT_LABEL**2))
    soft = logits / logits.sum(axis=1, keepdims=True)
    for i, anchor in enumerate(ANCHORS):
        target_df[f"q{anchor_token(anchor)}"] = soft[:, i]
    return target_df


def apply_regime_scheme(anchor4_regimes: np.ndarray, y_tafel: np.ndarray) -> np.ndarray:
    return np.asarray(
        [
            "low_40_60" if regime in {"40_like", "60_like"} else str(regime)
            for regime in np.asarray(anchor4_regimes, dtype=str)
        ],
        dtype=str,
    )


def choose_labels(y: np.ndarray) -> list[str]:
    present = set(np.asarray(y, dtype=str))
    order = ["low_40_60", "120_like", "high_gt120"]
    return [label for label in order if label in present] + sorted(present.difference(order))


def apply_feature_subset(
    subset_name: str,
    base_feature_cols: list[str],
    available_cols: list[str],
) -> list[str]:
    if subset_name == "__active__":
        return [c for c in base_feature_cols if c in available_cols]
    if subset_name not in FEATURE_SUBSETS:
        raise ValueError(
            f"Unknown feature subset '{subset_name}'. Available: {', '.join(FEATURE_SUBSETS)}"
        )
    config = FEATURE_SUBSETS[subset_name]
    keep = config.get("keep")
    if keep is None:
        selected = list(base_feature_cols)
    else:
        selected = [c for c in keep if c in available_cols]
    drop = set(config.get("drop", []))
    return [c for c in selected if c not in drop and c in available_cols]


def infer_feature_types(
    df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, list[str], list[str]]:
    typed = pd.DataFrame(index=df.index)
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    for col in feature_cols:
        series = df[col]
        numeric = pd.to_numeric(series, errors="coerce")
        non_missing = series.notna().sum()
        numeric_non_missing = numeric.notna().sum()
        if pd.api.types.is_numeric_dtype(series) or (
            non_missing > 0 and numeric_non_missing / non_missing >= 0.95
        ):
            typed[col] = numeric
            numeric_cols.append(col)
        else:
            typed[col] = series.astype("string")
            categorical_cols.append(col)
    return typed, numeric_cols, categorical_cols


def prepare_data(data_path: Path, sheet: str | None = None) -> PreparedData:
    raw = read_table(data_path, sheet)
    target_col = resolve_target_col(list(raw.columns))
    working = raw.copy()
    working[target_col] = pd.to_numeric(working[target_col], errors="coerce")
    working = working.dropna(subset=[target_col]).reset_index(drop=True)
    if "conductive_agent_type" in working.columns:
        conductive_agent = working["conductive_agent_type"].astype("string")
        missing_agent = conductive_agent.isna() | conductive_agent.str.strip().eq("")
        working.loc[missing_agent, "conductive_agent_type"] = NO_CONDUCTIVE_AGENT_LABEL
    working = add_physical_derived_features(working)

    possible_features = (
        BASE_INK_CATALYST_FEATURES
        + MINIMAL_PROTOCOL_ELECTROLYTE_FEATURES
        + EXISTING_PHYSICAL_FEATURES
        + PHYSICAL_DERIVED_FEATURES
    )
    base_features = list(dict.fromkeys(c for c in possible_features if c in working.columns))
    if not base_features:
        raise ValueError("No ink+catalyst descriptor columns were found.")

    typed, numeric_cols, categorical_cols = infer_feature_types(working, base_features)
    y_tafel = working[target_col].to_numpy(dtype=float)
    derived = derive_targets(working[target_col])
    anchor4 = derived["anchor4_regime"].to_numpy(dtype=str)
    regime = apply_regime_scheme(anchor4, y_tafel)
    labels = choose_labels(regime)
    return PreparedData(
        raw_df=working,
        typed_df=typed,
        target_col=target_col,
        base_feature_cols=base_features,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        y_tafel=y_tafel,
        anchor4_regime=anchor4,
        y_regime=regime,
        derived=derived,
        labels=labels,
    )


def canonical_missing(value: object) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except TypeError:
        return False


def build_effective_blocks(feature_cols: list[str]) -> dict[str, list[str]]:
    assigned: set[str] = set()
    effective: dict[str, list[str]] = {}
    for block, cols in BLOCKS.items():
        present = [c for c in cols if c in feature_cols]
        if present:
            effective[block] = present
            assigned.update(present)
    other = [c for c in feature_cols if c not in assigned]
    if other:
        effective["other"] = other
    if not effective:
        effective["all"] = list(feature_cols)
    return effective


def resolve_weight_profile(profile_name: str) -> tuple[dict[str, float], dict[str, float]]:
    if profile_name not in WEIGHT_PROFILES:
        raise ValueError(f"Unknown weight profile: {profile_name}")
    profile = WEIGHT_PROFILES[profile_name]
    block_weights = dict(BLOCK_WEIGHTS)
    block_weights.update(profile.get("block_weights", {}))
    feature_weights = dict(profile.get("feature_weights", {}))
    return block_weights, feature_weights


class GowerBlockDistance:
    def __init__(
        self,
        feature_cols: list[str],
        numeric_cols: list[str],
        categorical_cols: list[str],
        blocks: dict[str, list[str]],
        block_weights: dict[str, float],
        feature_weights: dict[str, float] | None = None,
        categorical_distance_mode: str = DEFAULT_CATEGORICAL_DISTANCE_MODE,
        categorical_target_alpha: float = DEFAULT_TARGET_DISTRIBUTION_ALPHA,
    ) -> None:
        self.feature_cols = list(feature_cols)
        self.numeric_cols = set(numeric_cols)
        self.categorical_cols = set(categorical_cols)
        self.blocks = {k: [c for c in v if c in self.feature_cols] for k, v in blocks.items()}
        self.blocks = {k: v for k, v in self.blocks.items() if v}
        self.block_weights = {name: float(block_weights.get(name, 1.0)) for name in self.blocks}
        input_feature_weights = feature_weights or {}
        self.feature_weights = {
            col: float(input_feature_weights.get(col, 1.0)) for col in self.feature_cols
        }
        if categorical_distance_mode not in CATEGORICAL_DISTANCE_MODES:
            raise ValueError(f"Unknown categorical distance mode: {categorical_distance_mode}")
        self.categorical_distance_mode = categorical_distance_mode
        self.categorical_target_alpha = max(0.0, float(categorical_target_alpha))
        self.train_range: dict[str, float] = {}
        self.target_labels: list[str] = []
        self.global_target_profile: np.ndarray | None = None
        self.categorical_target_profiles: dict[str, dict[str, np.ndarray]] = {}

    def fit(
        self,
        train_df: pd.DataFrame,
        y_train: np.ndarray | None = None,
        labels: list[str] | None = None,
    ) -> "GowerBlockDistance":
        for col in self.numeric_cols:
            if col not in self.feature_cols:
                continue
            values = pd.to_numeric(train_df[col], errors="coerce")
            min_val = values.min(skipna=True)
            max_val = values.max(skipna=True)
            if pd.isna(min_val) or pd.isna(max_val):
                self.train_range[col] = np.nan
            else:
                self.train_range[col] = float(max_val - min_val)
        if self.categorical_distance_mode == "target_distribution":
            if y_train is None:
                raise ValueError("target_distribution categorical distance requires y_train.")
            y_arr = np.asarray(y_train, dtype=str)
            if len(y_arr) != len(train_df):
                raise ValueError("y_train length must match train_df for target_distribution distance.")
            self.target_labels = list(labels) if labels is not None else sorted(pd.unique(y_arr))
            if not self.target_labels:
                self.target_labels = sorted(pd.unique(y_arr))
            label_to_pos = {label: pos for pos, label in enumerate(self.target_labels)}
            alpha = self.categorical_target_alpha
            global_counts = np.full(len(self.target_labels), alpha, dtype=float)
            for label in y_arr:
                if label in label_to_pos:
                    global_counts[label_to_pos[label]] += 1.0
            self.global_target_profile = global_counts / global_counts.sum()
            self.categorical_target_profiles = {}
            for col in self.categorical_cols:
                if col not in self.feature_cols:
                    continue
                profiles: dict[str, np.ndarray] = {}
                values = train_df[col].to_numpy(dtype=object)
                for value, label in zip(values, y_arr):
                    if canonical_missing(value) or label not in label_to_pos:
                        continue
                    key = str(value).strip()
                    if key not in profiles:
                        profiles[key] = np.full(len(self.target_labels), alpha, dtype=float)
                    profiles[key][label_to_pos[label]] += 1.0
                self.categorical_target_profiles[col] = {
                    key: counts / counts.sum() for key, counts in profiles.items()
                }
        return self

    def categorical_distance(self, col: str, left_val: object, right_val: object) -> float:
        left_key = str(left_val).strip()
        right_key = str(right_val).strip()
        if self.categorical_distance_mode == "exact_match":
            return 0.0 if left_key == right_key else 1.0
        if left_key == right_key:
            return 0.0
        fallback = self.global_target_profile
        if fallback is None:
            return 0.0 if left_key == right_key else 1.0
        profiles = self.categorical_target_profiles.get(col, {})
        left_profile = profiles.get(left_key, fallback)
        right_profile = profiles.get(right_key, fallback)
        return float(0.5 * np.sum(np.abs(left_profile - right_profile)))

    def pairwise(self, left_df: pd.DataFrame, right_df: pd.DataFrame | None = None) -> np.ndarray:
        if right_df is None:
            right_df = left_df
        left_values = {col: left_df[col].to_numpy(dtype=object) for col in self.feature_cols}
        right_values = {col: right_df[col].to_numpy(dtype=object) for col in self.feature_cols}
        distances = np.empty((len(left_df), len(right_df)), dtype=float)
        same = left_df is right_df

        for i in range(len(left_df)):
            for j in range(len(right_df)):
                if same and i == j:
                    distances[i, j] = 0.0
                    continue
                weighted_sum = 0.0
                available_weight = 0.0
                for block_name, block_cols in self.blocks.items():
                    block_sum = 0.0
                    block_available_weight = 0.0
                    for col in block_cols:
                        feature_weight = self.feature_weights.get(col, 1.0)
                        if not np.isfinite(feature_weight) or feature_weight <= 0:
                            continue
                        left_val = left_values[col][i]
                        right_val = right_values[col][j]
                        if canonical_missing(left_val) or canonical_missing(right_val):
                            continue
                        if col in self.numeric_cols:
                            range_val = self.train_range.get(col, np.nan)
                            if not np.isfinite(range_val) or range_val <= 0:
                                continue
                            diff = abs(float(left_val) - float(right_val)) / range_val
                            block_sum += feature_weight * diff
                        else:
                            block_sum += feature_weight * self.categorical_distance(
                                col, left_val, right_val
                            )
                        block_available_weight += feature_weight
                    if block_available_weight > 0:
                        block_weight = self.block_weights.get(block_name, 1.0)
                        weighted_sum += block_weight * (block_sum / block_available_weight)
                        available_weight += block_weight
                distances[i, j] = weighted_sum / available_weight if available_weight > 0 else 1.0
        if same:
            np.fill_diagonal(distances, 0.0)
        return distances


def make_cv_splits(
    y: np.ndarray,
    n_splits: int = 5,
    random_seed: int = RANDOM_SEED,
) -> list[tuple[np.ndarray, np.ndarray]]:
    y = np.asarray(y)
    counts = pd.Series(y).value_counts()
    min_class_count = int(counts.min()) if not counts.empty else 0
    if min_class_count >= 2:
        actual_splits = min(max(2, n_splits), min_class_count)
        splitter = StratifiedKFold(
            n_splits=actual_splits, shuffle=True, random_state=random_seed
        )
        return list(splitter.split(np.zeros(len(y)), y))
    actual_splits = min(max(2, n_splits), len(y))
    splitter = KFold(n_splits=actual_splits, shuffle=True, random_state=random_seed)
    return list(splitter.split(np.zeros(len(y))))


def outer_cv_splits(
    y: np.ndarray,
    n_splits: int,
    n_repeats: int,
    random_seed: int,
) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    splits: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    for repeat in range(max(1, int(n_repeats))):
        for fold, (train_idx, test_idx) in enumerate(
            make_cv_splits(y, n_splits=n_splits, random_seed=random_seed + 1009 * repeat),
            start=1,
        ):
            splits.append((repeat + 1, fold, train_idx, test_idx))
    return splits


def valid_k_grid(n_train: int) -> list[int]:
    return [int(k) for k in K_GRID if 1 <= int(k) <= n_train]


def score_classifier_metric(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric: str,
) -> float:
    metric = metric.lower().strip()
    if metric == "accuracy":
        return float(accuracy_score(y_true, y_pred))
    if metric == "balanced_accuracy":
        return float(balanced_accuracy_score(y_true, y_pred))
    if metric == "macro_f1":
        return float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    raise ValueError(
        "Unknown classifier metric "
        f"'{metric}'. Use accuracy, balanced_accuracy, or macro_f1."
    )


def tune_classifier(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    feature_cols: list[str],
    numeric_cols: list[str],
    categorical_cols: list[str],
    block_weights: dict[str, float],
    feature_weights: dict[str, float] | None,
    random_seed: int = RANDOM_SEED,
    selection_metric: str = DEFAULT_K_SELECTION_METRIC,
    categorical_distance_mode: str = DEFAULT_CATEGORICAL_DISTANCE_MODE,
) -> int:
    splits = make_cv_splits(y_train, n_splits=5, random_seed=random_seed)
    candidate_k = valid_k_grid(len(X_train))
    scores_by_k: dict[int, list[float]] = {k: [] for k in candidate_k}
    blocks = build_effective_blocks(feature_cols)

    for train_idx, valid_idx in splits:
        X_fold_train = X_train.iloc[train_idx]
        X_fold_valid = X_train.iloc[valid_idx]
        distance_model = GowerBlockDistance(
            feature_cols,
            numeric_cols,
            categorical_cols,
            blocks,
            block_weights,
            feature_weights,
            categorical_distance_mode=categorical_distance_mode,
        ).fit(X_fold_train, y_train[train_idx])
        d_train = distance_model.pairwise(X_fold_train)
        d_valid = distance_model.pairwise(X_fold_valid, X_fold_train)
        for k in candidate_k:
            if k > len(train_idx):
                continue
            model = KNeighborsClassifier(
                n_neighbors=k, metric="precomputed", weights="distance"
            )
            model.fit(d_train, y_train[train_idx])
            pred = model.predict(d_valid)
            scores_by_k[k].append(
                score_classifier_metric(y_train[valid_idx], pred, selection_metric)
            )
    rows = [
        (k, float(np.nanmean(scores))) for k, scores in scores_by_k.items() if scores
    ]
    if not rows:
        raise ValueError("No valid k values were available.")
    return int(sorted(rows, key=lambda item: (-item[1], item[0]))[0][0])


def align_probabilities(
    proba: np.ndarray,
    classes: np.ndarray,
    labels: list[str],
) -> np.ndarray:
    aligned = np.zeros((proba.shape[0], len(labels)), dtype=float)
    class_to_pos = {str(class_name): idx for idx, class_name in enumerate(classes)}
    for pos, label in enumerate(labels):
        if label in class_to_pos:
            aligned[:, pos] = proba[:, class_to_pos[label]]
    row_sums = aligned.sum(axis=1)
    nonzero = row_sums > 0
    aligned[nonzero] = aligned[nonzero] / row_sums[nonzero, None]
    return aligned


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    if len(y_true) == 0:
        return {"accuracy": np.nan, "balanced_accuracy": np.nan, "macro_f1": np.nan}
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def focused_class_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=str)
    y_pred = np.asarray(y_pred, dtype=str)
    true_positive = int(np.sum((y_true == HIGH_FOCUS_CLASS) & (y_pred == HIGH_FOCUS_CLASS)))
    predicted_positive = int(np.sum(y_pred == HIGH_FOCUS_CLASS))
    actual_positive = int(np.sum(y_true == HIGH_FOCUS_CLASS))
    precision = true_positive / predicted_positive if predicted_positive else 0.0
    recall = true_positive / actual_positive if actual_positive else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        f"{HIGH_FOCUS_CLASS}_precision": float(precision),
        f"{HIGH_FOCUS_CLASS}_recall": float(recall),
        f"{HIGH_FOCUS_CLASS}_f1": float(f1),
        f"{HIGH_FOCUS_CLASS}_support": int(actual_positive),
        f"{HIGH_FOCUS_CLASS}_predicted_count": int(predicted_positive),
    }


def summarize_scores(scores: pd.DataFrame, group_cols: list[str] | None = None) -> pd.DataFrame:
    if scores.empty:
        return pd.DataFrame()
    group_cols = group_cols or []
    metric_cols = [
        c
        for c in scores.columns
        if c not in {"repeat", "fold", *group_cols}
        and pd.api.types.is_numeric_dtype(scores[c])
    ]
    rows: list[dict[str, Any]] = []
    grouped = scores.groupby(group_cols, dropna=False) if group_cols else [((), scores)]
    for key, group in grouped:
        row: dict[str, Any] = {}
        if group_cols:
            if not isinstance(key, tuple):
                key = (key,)
            row.update(dict(zip(group_cols, key)))
        for col in metric_cols:
            values = pd.to_numeric(group[col], errors="coerce").dropna()
            row[f"{col}_mean"] = float(values.mean()) if len(values) else np.nan
            row[f"{col}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            row[f"{col}_median"] = float(values.median()) if len(values) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def physical_features_in_columns(feature_cols: list[str]) -> list[str]:
    physical = set(PHYSICAL_DERIVED_FEATURES)
    return [col for col in feature_cols if col in physical]


def physical_groups_in_columns(feature_cols: list[str]) -> list[str]:
    groups: list[str] = []
    feature_set = set(feature_cols)
    for group, features in PHYSICAL_FEATURE_GROUPS.items():
        if feature_set.intersection(features):
            groups.append(group)
    return groups


def feature_subset_kind(subset_name: str) -> str:
    return "physical" if str(subset_name).startswith("phys_") else "legacy"


def feature_subset_screening_summary(
    candidates: pd.DataFrame,
    prepared: PreparedData,
    selected_candidate_id: str | None = None,
) -> pd.DataFrame:
    if candidates.empty or "feature_subset" not in candidates.columns:
        return pd.DataFrame()
    valid = candidates.dropna(subset=["accuracy_mean"]).copy()
    if valid.empty:
        return pd.DataFrame()
    available_cols = list(prepared.typed_df.columns)
    rows: list[dict[str, Any]] = []
    sort_cols = [
        "accuracy_mean",
        "balanced_accuracy_mean",
        "macro_f1_mean",
        f"{HIGH_FOCUS_CLASS}_f1_mean",
    ]
    present_sort_cols = [col for col in sort_cols if col in valid.columns]
    for subset_name, group in valid.groupby("feature_subset", dropna=False):
        group = group.sort_values(present_sort_cols, ascending=[False] * len(present_sort_cols))
        best = group.iloc[0]
        feature_cols = apply_feature_subset(str(subset_name), prepared.base_feature_cols, available_cols)
        engineered = physical_features_in_columns(feature_cols)
        physical_groups = physical_groups_in_columns(feature_cols)
        rows.append(
            {
                "feature_subset": str(subset_name),
                "subset_kind": feature_subset_kind(str(subset_name)),
                "candidate_count": int(len(group)),
                "feature_count": int(len(feature_cols)),
                "engineered_feature_count": int(len(engineered)),
                "engineered_features": ", ".join(engineered),
                "engineered_feature_groups": ", ".join(physical_groups),
                "best_candidate_id": best.get("candidate_id", ""),
                "selected": bool(
                    selected_candidate_id is not None
                    and str(best.get("candidate_id", "")) == str(selected_candidate_id)
                ),
                "accuracy_mean": best.get("accuracy_mean", np.nan),
                "accuracy_std": best.get("accuracy_std", np.nan),
                "macro_f1_mean": best.get("macro_f1_mean", np.nan),
                "macro_f1_std": best.get("macro_f1_std", np.nan),
                "balanced_accuracy_mean": best.get("balanced_accuracy_mean", np.nan),
                "balanced_accuracy_std": best.get("balanced_accuracy_std", np.nan),
                f"{HIGH_FOCUS_CLASS}_recall_mean": best.get(
                    f"{HIGH_FOCUS_CLASS}_recall_mean", np.nan
                ),
                f"{HIGH_FOCUS_CLASS}_f1_mean": best.get(
                    f"{HIGH_FOCUS_CLASS}_f1_mean", np.nan
                ),
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    best_legacy = out.loc[out["subset_kind"] == "legacy", "accuracy_mean"]
    best_legacy_accuracy = float(best_legacy.max()) if len(best_legacy) else np.nan
    out["delta_accuracy_vs_best_legacy"] = out["accuracy_mean"] - best_legacy_accuracy
    return out.sort_values(
        ["accuracy_mean", "balanced_accuracy_mean", "macro_f1_mean"],
        ascending=[False, False, False],
    ).reset_index(drop=True)


def engineered_feature_screening_summary(subset_summary: pd.DataFrame) -> pd.DataFrame:
    if subset_summary.empty:
        return pd.DataFrame()
    legacy = subset_summary.loc[subset_summary["subset_kind"] == "legacy", "accuracy_mean"]
    best_legacy_accuracy = float(legacy.max()) if len(legacy) else np.nan
    rows: list[dict[str, Any]] = []
    for group_name in PHYSICAL_FEATURE_GROUPS:
        mask = subset_summary["engineered_feature_groups"].fillna("").str.contains(
            group_name, regex=False
        )
        tested = subset_summary.loc[mask].copy()
        if tested.empty:
            continue
        tested = tested.sort_values(
            ["accuracy_mean", "balanced_accuracy_mean", "macro_f1_mean"],
            ascending=[False, False, False],
        )
        best = tested.iloc[0]
        rows.append(
            {
                "engineered_feature_group": group_name,
                "subsets_tested": int(len(tested)),
                "best_feature_subset": best["feature_subset"],
                "best_accuracy_mean": best.get("accuracy_mean", np.nan),
                "best_macro_f1_mean": best.get("macro_f1_mean", np.nan),
                "best_balanced_accuracy_mean": best.get("balanced_accuracy_mean", np.nan),
                f"best_{HIGH_FOCUS_CLASS}_recall_mean": best.get(
                    f"{HIGH_FOCUS_CLASS}_recall_mean", np.nan
                ),
                "delta_accuracy_vs_best_legacy": best.get("accuracy_mean", np.nan)
                - best_legacy_accuracy,
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=[
                "engineered_feature_group",
                "subsets_tested",
                "best_feature_subset",
                "best_accuracy_mean",
                "best_macro_f1_mean",
                "best_balanced_accuracy_mean",
                f"best_{HIGH_FOCUS_CLASS}_recall_mean",
                "delta_accuracy_vs_best_legacy",
            ]
        )
    return pd.DataFrame(rows).sort_values(
        "best_accuracy_mean", ascending=False
    ).reset_index(drop=True)


def selected_engineered_features_frame(feature_cols: list[str]) -> pd.DataFrame:
    definitions = physical_feature_definitions_frame()
    selected = definitions.loc[definitions["feature"].isin(physical_features_in_columns(feature_cols))].copy()
    if selected.empty:
        return pd.DataFrame(columns=["feature", "group", "formula", "unit"])
    selected["selected_order"] = selected["feature"].map({col: i for i, col in enumerate(feature_cols)})
    return selected.sort_values("selected_order").drop(columns=["selected_order"]).reset_index(drop=True)


def fit_predict_knn_proba(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: np.ndarray,
    feature_cols: list[str],
    numeric_cols: list[str],
    categorical_cols: list[str],
    block_weights: dict[str, float],
    feature_weights: dict[str, float] | None,
    labels: list[str],
    random_seed: int,
    categorical_distance_mode: str = DEFAULT_CATEGORICAL_DISTANCE_MODE,
) -> tuple[np.ndarray, int, GowerBlockDistance, np.ndarray]:
    k = tune_classifier(
        X_train,
        y_train,
        feature_cols,
        numeric_cols,
        categorical_cols,
        block_weights,
        feature_weights,
        random_seed=random_seed,
        categorical_distance_mode=categorical_distance_mode,
    )
    blocks = build_effective_blocks(feature_cols)
    distance_model = GowerBlockDistance(
        feature_cols,
        numeric_cols,
        categorical_cols,
        blocks,
        block_weights,
        feature_weights,
        categorical_distance_mode=categorical_distance_mode,
    ).fit(X_train, y_train, labels)
    d_train = distance_model.pairwise(X_train)
    d_test = distance_model.pairwise(X_test, X_train)
    model = KNeighborsClassifier(n_neighbors=k, metric="precomputed", weights="distance")
    model.fit(d_train, y_train)
    proba = align_probabilities(model.predict_proba(d_test), model.classes_, labels)
    return proba, k, distance_model, d_test


def predict_with_class_thresholds(
    proba: np.ndarray,
    labels: list[str],
    thresholds: dict[str, float],
) -> np.ndarray:
    threshold_array = np.asarray(
        [max(float(thresholds.get(label, 1.0)), 1e-9) for label in labels], dtype=float
    )
    adjusted = proba / threshold_array[None, :]
    return np.asarray([labels[idx] for idx in np.argmax(adjusted, axis=1)], dtype=str)


def tune_class_thresholds_from_proba(
    y_true: np.ndarray,
    proba: np.ndarray,
    labels: list[str],
    threshold_grid: list[float],
    high_recall_min: float = DEFAULT_HIGH_RECALL_MIN,
    selection_mode: str = "accuracy",
) -> tuple[dict[str, float], pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    if selection_mode == "high_gt120" and HIGH_FOCUS_CLASS in labels:
        threshold_dicts = [
            {
                label: (float(value) if label == HIGH_FOCUS_CLASS else 1.0)
                for label in labels
            }
            for value in threshold_grid
        ]
    else:
        threshold_dicts = [
            {label: float(value) for label, value in zip(labels, threshold_tuple)}
            for threshold_tuple in product(threshold_grid, repeat=len(labels))
        ]
    for thresholds in threshold_dicts:
        pred = predict_with_class_thresholds(proba, labels, thresholds)
        metrics = classification_metrics(y_true, pred)
        focus_metrics = focused_class_metrics(y_true, pred)
        row = {
            "thresholds": json.dumps(thresholds, sort_keys=True),
            **metrics,
            **focus_metrics,
        }
        for label, value in thresholds.items():
            row[f"threshold_{label}"] = value
        rows.append(row)
    candidates = pd.DataFrame(rows)
    high_recall_min = max(0.0, float(high_recall_min))
    if high_recall_min > 0:
        recall_col = f"{HIGH_FOCUS_CLASS}_recall"
        candidates["high_recall_constraint_met"] = candidates[recall_col] >= high_recall_min
        feasible = candidates.loc[candidates["high_recall_constraint_met"]].copy()
        ranking_df = feasible if not feasible.empty else candidates
    else:
        candidates["high_recall_constraint_met"] = True
        ranking_df = candidates
    if selection_mode == "high_gt120":
        best = ranking_df.sort_values(
            [
                f"{HIGH_FOCUS_CLASS}_f1",
                f"{HIGH_FOCUS_CLASS}_recall",
                "balanced_accuracy",
                "accuracy",
                "thresholds",
            ],
            ascending=[False, False, False, False, True],
        ).iloc[0]
    else:
        best = ranking_df.sort_values(
            ["accuracy", "balanced_accuracy", "macro_f1", "thresholds"],
            ascending=[False, False, False, True],
        ).iloc[0]
    return json.loads(str(best["thresholds"])), candidates


def parse_member_weights(value: str | None) -> dict[str, float]:
    if not value:
        return {}
    weights: dict[str, float] = {}
    for item in [x.strip() for x in value.split(",") if x.strip()]:
        if "=" not in item:
            raise ValueError("Member weights must use member=weight format.")
        name, raw = [part.strip() for part in item.split("=", 1)]
        if name not in KNN_ENSEMBLE_MEMBER_CONFIGS:
            raise ValueError(f"Unknown ensemble member '{name}'.")
        weight = float(raw)
        if weight <= 0:
            raise ValueError("Member weights must be positive.")
        weights[name] = weight
    return weights


def format_member_weights(weights: dict[str, float], member_names: list[str]) -> str:
    if not weights:
        return "equal"
    return ", ".join(f"{name}={float(weights.get(name, 1.0)):.6g}" for name in member_names)


def ensemble_weight_array(
    members: list[dict[str, Any]],
    member_weights: dict[str, float] | None,
) -> np.ndarray:
    if not member_weights:
        return np.full(len(members), 1.0 / len(members), dtype=float)
    weights = np.asarray(
        [float(member_weights.get(str(member["member"]), 1.0)) for member in members],
        dtype=float,
    )
    weights = np.where(weights > 0, weights, 0.0)
    total = float(weights.sum())
    if total <= 0:
        return np.full(len(members), 1.0 / len(members), dtype=float)
    return weights / total


def resolve_knn_ensemble_members(
    member_names: list[str],
    active_feature_cols: list[str],
    base_feature_cols: list[str],
    available_feature_cols: list[str],
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> list[dict[str, Any]]:
    members: list[dict[str, Any]] = []
    seen: set[tuple[tuple[str, ...], str]] = set()
    for name in member_names:
        config = KNN_ENSEMBLE_MEMBER_CONFIGS[name]
        subset = str(config["subset"])
        if subset == "__active__":
            feature_cols = [c for c in active_feature_cols if c in available_feature_cols]
        else:
            feature_cols = apply_feature_subset(subset, base_feature_cols, available_feature_cols)
        weight_profile = str(config["weight_profile"])
        key = (tuple(feature_cols), weight_profile)
        if key in seen:
            continue
        seen.add(key)
        block_weights, feature_weights = resolve_weight_profile(weight_profile)
        members.append(
            {
                "member": name,
                "subset": subset,
                "weight_profile": weight_profile,
                "feature_cols": feature_cols,
                "numeric_cols": [c for c in numeric_cols if c in feature_cols],
                "categorical_cols": [c for c in categorical_cols if c in feature_cols],
                "block_weights": block_weights,
                "feature_weights": feature_weights,
                "categorical_distance_mode": DEFAULT_CATEGORICAL_DISTANCE_MODE,
            }
        )
    if not members:
        raise ValueError("No valid ensemble members were resolved.")
    return members


def configure_knn_members_distance(
    members: list[dict[str, Any]],
    group_weights: dict[str, float] | None = None,
    categorical_distance_mode: str = DEFAULT_CATEGORICAL_DISTANCE_MODE,
) -> list[dict[str, Any]]:
    if categorical_distance_mode not in CATEGORICAL_DISTANCE_MODES:
        raise ValueError(f"Unknown categorical distance mode: {categorical_distance_mode}")
    configured: list[dict[str, Any]] = []
    group_weights = group_weights or {}
    for member in members:
        cloned = dict(member)
        block_weights = dict(cloned["block_weights"])
        for group, weight in group_weights.items():
            if group in block_weights:
                block_weights[group] = float(weight)
        cloned["block_weights"] = block_weights
        cloned["distance_group_weights"] = {
            group: float(weight) for group, weight in group_weights.items()
        }
        cloned["categorical_distance_mode"] = categorical_distance_mode
        configured.append(cloned)
    return configured


def predict_knn_ensemble_proba(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: np.ndarray,
    members: list[dict[str, Any]],
    labels: list[str],
    member_weights: dict[str, float] | None,
    random_seed: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    probas: list[np.ndarray] = []
    k_values: list[int] = []
    normalized_weights = ensemble_weight_array(members, member_weights)
    for member in members:
        proba, k, _, _ = fit_predict_knn_proba(
            X_train,
            X_test,
            y_train,
            list(member["feature_cols"]),
            list(member["numeric_cols"]),
            list(member["categorical_cols"]),
            dict(member["block_weights"]),
            dict(member["feature_weights"]),
            labels,
            random_seed,
            str(member.get("categorical_distance_mode", DEFAULT_CATEGORICAL_DISTANCE_MODE)),
        )
        probas.append(proba)
        k_values.append(k)
    member_rows: list[dict[str, Any]] = []
    for member, normalized_weight, k in zip(members, normalized_weights, k_values):
        member_rows.append(
            {
                "member": member["member"],
                "subset": member["subset"],
                "weight_profile": member["weight_profile"],
                "categorical_distance_mode": member.get(
                    "categorical_distance_mode", DEFAULT_CATEGORICAL_DISTANCE_MODE
                ),
                "feature_count": len(member["feature_cols"]),
                "selected_k_classifier": int(k),
                "ensemble_member_weight": float(
                    (member_weights or {}).get(str(member["member"]), 1.0)
                ),
                "ensemble_member_weight_normalized": float(normalized_weight),
                "features": ", ".join(member["feature_cols"]),
            }
        )
    return np.tensordot(normalized_weights, np.stack(probas, axis=0), axes=(0, 0)), member_rows


def cross_validated_ensemble_proba(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    members: list[dict[str, Any]],
    labels: list[str],
    member_weights: dict[str, float] | None,
    random_seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    proba_rows: list[np.ndarray] = []
    y_rows: list[np.ndarray] = []
    for fold_train_idx, fold_valid_idx in make_cv_splits(
        y_train, n_splits=5, random_seed=random_seed
    ):
        proba_valid, _ = predict_knn_ensemble_proba(
            X_train.iloc[fold_train_idx],
            X_train.iloc[fold_valid_idx],
            y_train[fold_train_idx],
            members,
            labels,
            member_weights,
            random_seed,
        )
        proba_rows.append(proba_valid)
        y_rows.append(y_train[fold_valid_idx])
    return np.vstack(proba_rows), np.concatenate(y_rows)


def fit_knn_member_predictor(
    X_train_full: pd.DataFrame,
    y_train: np.ndarray,
    member: dict[str, Any],
    labels: list[str],
    random_seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    feature_cols = list(member["feature_cols"])
    X_train = X_train_full[feature_cols]
    k = tune_classifier(
        X_train,
        y_train,
        feature_cols,
        list(member["numeric_cols"]),
        list(member["categorical_cols"]),
        dict(member["block_weights"]),
        dict(member["feature_weights"]),
        random_seed=random_seed,
        categorical_distance_mode=str(
            member.get("categorical_distance_mode", DEFAULT_CATEGORICAL_DISTANCE_MODE)
        ),
    )
    distance_model = GowerBlockDistance(
        feature_cols,
        list(member["numeric_cols"]),
        list(member["categorical_cols"]),
        build_effective_blocks(feature_cols),
        dict(member["block_weights"]),
        dict(member["feature_weights"]),
        categorical_distance_mode=str(
            member.get("categorical_distance_mode", DEFAULT_CATEGORICAL_DISTANCE_MODE)
        ),
    ).fit(X_train, y_train, labels)
    d_train = distance_model.pairwise(X_train)
    classifier = KNeighborsClassifier(n_neighbors=k, metric="precomputed", weights="distance")
    classifier.fit(d_train, y_train)
    fitted = {
        "member": member["member"],
        "subset": member["subset"],
        "weight_profile": member["weight_profile"],
        "categorical_distance_mode": member.get(
            "categorical_distance_mode", DEFAULT_CATEGORICAL_DISTANCE_MODE
        ),
        "feature_cols": feature_cols,
        "X_train": X_train,
        "distance_model": distance_model,
        "classifier": classifier,
        "classes": np.asarray(classifier.classes_, dtype=str),
    }
    row = {
        "member": member["member"],
        "subset": member["subset"],
        "weight_profile": member["weight_profile"],
        "categorical_distance_mode": member.get(
            "categorical_distance_mode", DEFAULT_CATEGORICAL_DISTANCE_MODE
        ),
        "feature_count": len(feature_cols),
        "selected_k_classifier": int(k),
        "features": ", ".join(feature_cols),
    }
    return fitted, row


def fit_ensemble_predictor(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    members: list[dict[str, Any]],
    labels: list[str],
    member_weights: dict[str, float] | None,
    random_seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], np.ndarray]:
    fitted_members: list[dict[str, Any]] = []
    member_rows: list[dict[str, Any]] = []
    normalized_weights = ensemble_weight_array(members, member_weights)
    for member, normalized_weight in zip(members, normalized_weights):
        fitted, row = fit_knn_member_predictor(
            X_train,
            y_train,
            member,
            labels,
            random_seed,
        )
        row["ensemble_member_weight"] = float(
            (member_weights or {}).get(str(member["member"]), 1.0)
        )
        row["ensemble_member_weight_normalized"] = float(normalized_weight)
        fitted_members.append(fitted)
        member_rows.append(row)
    return fitted_members, member_rows, normalized_weights


def predict_fitted_ensemble_proba(
    fitted_members: list[dict[str, Any]],
    normalized_weights: np.ndarray,
    X_test_full: pd.DataFrame,
    labels: list[str],
) -> np.ndarray:
    probas: list[np.ndarray] = []
    for fitted in fitted_members:
        feature_cols = list(fitted["feature_cols"])
        d_test = fitted["distance_model"].pairwise(
            X_test_full[feature_cols], fitted["X_train"]
        )
        raw_proba = fitted["classifier"].predict_proba(d_test)
        probas.append(align_probabilities(raw_proba, fitted["classes"], labels))
    return np.tensordot(normalized_weights, np.stack(probas, axis=0), axes=(0, 0))


def selected_model_feature_union(
    members: list[dict[str, Any]],
    base_feature_cols: list[str],
) -> list[str]:
    used = {col for member in members for col in member["feature_cols"]}
    ordered = [col for col in base_feature_cols if col in used]
    extras = sorted(used.difference(ordered))
    return ordered + extras


def feature_group_map(feature_cols: list[str]) -> dict[str, list[str]]:
    assigned: set[str] = set()
    groups: dict[str, list[str]] = {}
    for group_name, group_cols in BLOCKS.items():
        present = [col for col in group_cols if col in feature_cols]
        if present:
            groups[group_name] = present
            assigned.update(present)
    other = [col for col in feature_cols if col not in assigned]
    if other:
        groups["other"] = other
    return groups


def run_permutation_importance(
    prepared: PreparedData,
    feature_subset: str,
    member_names: list[str],
    member_weights: dict[str, float],
    threshold_tuning: bool,
    threshold_grid: list[float],
    high_recall_min: float,
    n_splits: int,
    n_repeats: int,
    permutation_repeats: int,
    random_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if permutation_repeats <= 0:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    active_feature_cols = apply_feature_subset(
        feature_subset, prepared.base_feature_cols, list(prepared.typed_df.columns)
    )
    members = resolve_knn_ensemble_members(
        member_names,
        active_feature_cols,
        prepared.base_feature_cols,
        list(prepared.typed_df.columns),
        prepared.numeric_cols,
        prepared.categorical_cols,
    )
    feature_cols = selected_model_feature_union(members, prepared.base_feature_cols)
    groups = feature_group_map(feature_cols)
    feature_to_group = {
        feature: group_name for group_name, cols in groups.items() for feature in cols
    }

    by_split_rows: list[dict[str, Any]] = []
    group_rows: list[dict[str, Any]] = []
    split_number = 0
    model_name = "optuna_weighted_knn_ensemble"

    for repeat, fold, train_idx, test_idx in outer_cv_splits(
        prepared.y_regime, n_splits, n_repeats, random_seed
    ):
        split_number += 1
        fold_seed = random_seed + repeat * 1009 + fold
        X_train = prepared.typed_df.iloc[train_idx]
        X_test = prepared.typed_df.iloc[test_idx]
        y_train = prepared.y_regime[train_idx]
        y_test = prepared.y_regime[test_idx]

        thresholds = {label: 1.0 for label in prepared.labels}
        if threshold_tuning:
            inner_proba, inner_y = cross_validated_ensemble_proba(
                X_train, y_train, members, prepared.labels, member_weights, fold_seed
            )
            thresholds, _ = tune_class_thresholds_from_proba(
                inner_y, inner_proba, prepared.labels, threshold_grid, high_recall_min
            )

        fitted_members, _, normalized_weights = fit_ensemble_predictor(
            X_train, y_train, members, prepared.labels, member_weights, fold_seed
        )
        baseline_proba = predict_fitted_ensemble_proba(
            fitted_members, normalized_weights, X_test, prepared.labels
        )
        baseline_pred = (
            predict_with_class_thresholds(baseline_proba, prepared.labels, thresholds)
            if threshold_tuning
            else np.asarray([prepared.labels[i] for i in np.argmax(baseline_proba, axis=1)])
        )
        baseline_macro_f1 = float(
            f1_score(y_test, baseline_pred, average="macro", zero_division=0)
        )

        for permutation_repeat in range(1, int(permutation_repeats) + 1):
            for feature in feature_cols:
                rng = np.random.default_rng(
                    random_seed
                    + 100_003 * split_number
                    + 997 * permutation_repeat
                    + 37 * feature_cols.index(feature)
                )
                X_perm = X_test.copy()
                X_perm[feature] = rng.permutation(X_perm[feature].to_numpy())
                permuted_proba = predict_fitted_ensemble_proba(
                    fitted_members, normalized_weights, X_perm, prepared.labels
                )
                permuted_pred = (
                    predict_with_class_thresholds(permuted_proba, prepared.labels, thresholds)
                    if threshold_tuning
                    else np.asarray(
                        [prepared.labels[i] for i in np.argmax(permuted_proba, axis=1)]
                    )
                )
                permuted_macro_f1 = float(
                    f1_score(y_test, permuted_pred, average="macro", zero_division=0)
                )
                by_split_rows.append(
                    {
                        "split": f"repeat_{repeat}_fold_{fold}",
                        "repeat": repeat,
                        "model": model_name,
                        "feature": feature,
                        "permutation_repeat": permutation_repeat,
                        "baseline_macro_f1": baseline_macro_f1,
                        "permuted_macro_f1": permuted_macro_f1,
                        "importance": baseline_macro_f1 - permuted_macro_f1,
                        "feature_group": feature_to_group.get(feature, "other"),
                    }
                )

            for group_name, group_features in groups.items():
                rng = np.random.default_rng(
                    random_seed
                    + 200_003 * split_number
                    + 1_009 * permutation_repeat
                    + 41 * list(groups).index(group_name)
                )
                order = rng.permutation(len(X_test))
                X_group_perm = X_test.copy()
                for feature in group_features:
                    X_group_perm[feature] = X_group_perm[feature].to_numpy()[order]
                group_proba = predict_fitted_ensemble_proba(
                    fitted_members, normalized_weights, X_group_perm, prepared.labels
                )
                group_pred = (
                    predict_with_class_thresholds(group_proba, prepared.labels, thresholds)
                    if threshold_tuning
                    else np.asarray([prepared.labels[i] for i in np.argmax(group_proba, axis=1)])
                )
                permuted_macro_f1 = float(
                    f1_score(y_test, group_pred, average="macro", zero_division=0)
                )
                group_rows.append(
                    {
                        "split": f"repeat_{repeat}_fold_{fold}",
                        "repeat": repeat,
                        "model": model_name,
                        "feature_group": group_name,
                        "features": ", ".join(group_features),
                        "permutation_repeat": permutation_repeat,
                        "baseline_macro_f1": baseline_macro_f1,
                        "permuted_macro_f1": permuted_macro_f1,
                        "importance": baseline_macro_f1 - permuted_macro_f1,
                    }
                )

    by_split = pd.DataFrame(by_split_rows)
    summary = summarize_permutation_importance(by_split, "feature")
    grouped = pd.DataFrame(group_rows)
    grouped_summary = summarize_permutation_importance(grouped, "feature_group")
    return by_split, summary, grouped, grouped_summary


def summarize_permutation_importance(df: pd.DataFrame, item_col: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for (model, item), group in df.groupby(["model", item_col], dropna=False):
        values = pd.to_numeric(group["importance"], errors="coerce").dropna()
        rows.append(
            {
                "model": model,
                item_col: item,
                "mean_importance": float(values.mean()) if len(values) else np.nan,
                "std_importance": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "median_importance": float(values.median()) if len(values) else np.nan,
                "q25": float(values.quantile(0.25)) if len(values) else np.nan,
                "q75": float(values.quantile(0.75)) if len(values) else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values("mean_importance", ascending=False)


def parse_float_list(value: str | None, default: list[float]) -> list[float]:
    if value is None or str(value).strip() == "":
        return list(default)
    values: list[float] = []
    for item in str(value).split(","):
        item = item.strip()
        if not item:
            continue
        values.append(float(item))
    return values or list(default)


def parse_str_list(value: str | None, default: list[str]) -> list[str]:
    if value is None or str(value).strip() == "":
        return list(default)
    values = [item.strip() for item in str(value).split(",") if item.strip()]
    return values or list(default)


def confidence_threshold_summary(
    predictions: pd.DataFrame,
    labels: list[str],
    thresholds: list[float],
    model_name: str,
) -> pd.DataFrame:
    if predictions.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    y_all = predictions["true_regime"].astype(str).to_numpy()
    pred_all = predictions["predicted_regime"].astype(str).to_numpy()
    conf_all = pd.to_numeric(
        predictions["max_class_probability"], errors="coerce"
    ).to_numpy(dtype=float)
    for threshold in thresholds:
        threshold = float(threshold)
        accepted = np.isfinite(conf_all) & (conf_all >= threshold)
        y_true = y_all[accepted]
        y_pred = pred_all[accepted]
        metrics = classification_metrics(y_true, y_pred) if len(y_true) else {
            "accuracy": np.nan,
            "balanced_accuracy": np.nan,
            "macro_f1": np.nan,
        }
        focus = focused_class_metrics(y_true, y_pred) if len(y_true) else {
            f"{HIGH_FOCUS_CLASS}_precision": np.nan,
            f"{HIGH_FOCUS_CLASS}_recall": np.nan,
            f"{HIGH_FOCUS_CLASS}_f1": np.nan,
            f"{HIGH_FOCUS_CLASS}_support": 0,
            f"{HIGH_FOCUS_CLASS}_predicted_count": 0,
        }
        rows.append(
            {
                "model": model_name,
                "confidence_threshold": threshold,
                "coverage": float(np.mean(accepted)) if len(conf_all) else np.nan,
                "accepted_count": int(np.sum(accepted)),
                "rejected_count": int(np.sum(~accepted)),
                "total_count": int(len(conf_all)),
                **metrics,
                **focus,
            }
        )
    return pd.DataFrame(rows)


def select_ale_features(
    feature_cols: list[str],
    numeric_cols: list[str],
    permutation_summary: pd.DataFrame | None,
    top_n: int,
) -> pd.DataFrame:
    numeric_set = set(numeric_cols)
    candidates = [feature for feature in feature_cols if feature in numeric_set]
    if not candidates or top_n <= 0:
        return pd.DataFrame(
            columns=["feature", "mean_importance", "feature_group", "selection_source"]
        )

    groups = feature_group_map(feature_cols)
    feature_to_group = {
        feature: group_name for group_name, cols in groups.items() for feature in cols
    }
    selected_rows: list[dict[str, Any]] = []
    used: set[str] = set()

    if permutation_summary is not None and not permutation_summary.empty:
        ranked = permutation_summary.loc[
            permutation_summary["feature"].isin(candidates)
        ].copy()
        if "mean_importance" in ranked.columns and not ranked.empty:
            ranked = ranked.sort_values("mean_importance", ascending=False)
            for _, row in ranked.iterrows():
                feature = str(row["feature"])
                if feature in used:
                    continue
                selected_rows.append(
                    {
                        "feature": feature,
                        "mean_importance": float(row.get("mean_importance", np.nan)),
                        "feature_group": feature_to_group.get(feature, "other"),
                        "selection_source": "permutation_importance",
                    }
                )
                used.add(feature)
                if len(selected_rows) >= top_n:
                    break

    for feature in candidates:
        if len(selected_rows) >= top_n:
            break
        if feature in used:
            continue
        selected_rows.append(
            {
                "feature": feature,
                "mean_importance": np.nan,
                "feature_group": feature_to_group.get(feature, "other"),
                "selection_source": "numeric_feature_order",
            }
        )
        used.add(feature)

    return pd.DataFrame(selected_rows)


def run_ale_analysis(
    prepared: PreparedData,
    feature_subset: str,
    member_names: list[str],
    member_weights: dict[str, float],
    permutation_summary: pd.DataFrame | None,
    top_n: int,
    bins: int,
    random_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    active_feature_cols = apply_feature_subset(
        feature_subset, prepared.base_feature_cols, list(prepared.typed_df.columns)
    )
    members = resolve_knn_ensemble_members(
        member_names,
        active_feature_cols,
        prepared.base_feature_cols,
        list(prepared.typed_df.columns),
        prepared.numeric_cols,
        prepared.categorical_cols,
    )
    feature_cols = selected_model_feature_union(members, prepared.base_feature_cols)
    selected_features = select_ale_features(
        feature_cols, prepared.numeric_cols, permutation_summary, top_n
    )
    if selected_features.empty:
        return pd.DataFrame(), selected_features

    fitted_members, _, normalized_weights = fit_ensemble_predictor(
        prepared.typed_df,
        prepared.y_regime,
        members,
        prepared.labels,
        member_weights,
        random_seed,
    )

    ale_rows: list[dict[str, Any]] = []
    for _, feature_row in selected_features.iterrows():
        feature = str(feature_row["feature"])
        values = pd.to_numeric(prepared.typed_df[feature], errors="coerce").to_numpy(
            dtype=float
        )
        finite_values = values[np.isfinite(values)]
        if len(np.unique(finite_values)) < 2:
            continue

        q = np.linspace(0.0, 1.0, max(2, int(bins)) + 1)
        edges = np.unique(np.nanquantile(finite_values, q))
        if len(edges) < 2:
            min_val = float(np.nanmin(finite_values))
            max_val = float(np.nanmax(finite_values))
            if (
                not np.isfinite(min_val)
                or not np.isfinite(max_val)
                or min_val == max_val
            ):
                continue
            edges = np.linspace(min_val, max_val, max(2, int(bins)) + 1)

        bin_rows: list[dict[str, Any]] = []
        for bin_index in range(len(edges) - 1):
            left = float(edges[bin_index])
            right = float(edges[bin_index + 1])
            if right <= left:
                continue
            if bin_index == len(edges) - 2:
                mask = np.isfinite(values) & (values >= left) & (values <= right)
            else:
                mask = np.isfinite(values) & (values >= left) & (values < right)
            sample_indices = np.flatnonzero(mask)
            if len(sample_indices) == 0:
                continue

            X_left = prepared.typed_df.iloc[sample_indices].copy()
            X_right = prepared.typed_df.iloc[sample_indices].copy()
            X_left[feature] = left
            X_right[feature] = right
            proba_left = predict_fitted_ensemble_proba(
                fitted_members, normalized_weights, X_left, prepared.labels
            )
            proba_right = predict_fitted_ensemble_proba(
                fitted_members, normalized_weights, X_right, prepared.labels
            )
            local_effect = np.nanmean(proba_right - proba_left, axis=0)
            for class_pos, label in enumerate(prepared.labels):
                bin_rows.append(
                    {
                        "feature": feature,
                        "class_label": label,
                        "bin_index": bin_index + 1,
                        "bin_left": left,
                        "bin_right": right,
                        "bin_center": (left + right) / 2.0,
                        "n_samples": int(len(sample_indices)),
                        "local_effect": float(local_effect[class_pos]),
                        "feature_group": feature_row.get("feature_group", "other"),
                        "mean_importance": feature_row.get("mean_importance", np.nan),
                    }
                )

        if not bin_rows:
            continue
        bin_df = pd.DataFrame(bin_rows).sort_values(["class_label", "bin_index"])
        for _, class_df in bin_df.groupby("class_label", sort=False):
            cumulative = class_df["local_effect"].to_numpy(dtype=float).cumsum()
            weights = class_df["n_samples"].to_numpy(dtype=float)
            if np.isfinite(weights).all() and np.sum(weights) > 0:
                center = float(np.average(cumulative, weights=weights))
            else:
                center = float(np.nanmean(cumulative))
            centered = cumulative - center
            for row, ale_value in zip(class_df.to_dict("records"), centered):
                row["ale_value"] = float(ale_value)
                ale_rows.append(row)

    return pd.DataFrame(ale_rows), selected_features


def build_nearest_neighbor_descriptor_similarity(
    prepared: PreparedData,
    nearest_neighbors: pd.DataFrame,
    feature_cols: list[str],
) -> pd.DataFrame:
    if nearest_neighbors.empty:
        return pd.DataFrame()
    feature_cols = [feature for feature in feature_cols if feature in prepared.typed_df.columns]
    if not feature_cols:
        return pd.DataFrame()

    groups = feature_group_map(feature_cols)
    feature_to_group = {
        feature: group_name for group_name, cols in groups.items() for feature in cols
    }
    numeric_set = set(prepared.numeric_cols)
    ranges: dict[str, float] = {}
    for feature in feature_cols:
        if feature not in numeric_set:
            continue
        values = pd.to_numeric(prepared.typed_df[feature], errors="coerce")
        span = float(values.max(skipna=True) - values.min(skipna=True))
        ranges[feature] = span if np.isfinite(span) and span > 0 else np.nan

    rows: list[dict[str, Any]] = []
    for _, neighbor in nearest_neighbors.iterrows():
        query_idx = int(neighbor["query_row_index"])
        neighbor_idx = int(neighbor["neighbor_row_index"])
        for feature in feature_cols:
            query_value = prepared.typed_df.iloc[query_idx][feature]
            neighbor_value = prepared.typed_df.iloc[neighbor_idx][feature]
            similarity = np.nan
            if not canonical_missing(query_value) and not canonical_missing(neighbor_value):
                if feature in numeric_set:
                    range_val = ranges.get(feature, np.nan)
                    if np.isfinite(range_val) and range_val > 0:
                        similarity = (
                            1.0
                            - abs(float(query_value) - float(neighbor_value)) / range_val
                        )
                        similarity = float(np.clip(similarity, 0.0, 1.0))
                else:
                    similarity = float(
                        str(query_value).strip() == str(neighbor_value).strip()
                    )
            raw_query = (
                prepared.raw_df.iloc[query_idx][feature]
                if feature in prepared.raw_df.columns
                else query_value
            )
            raw_neighbor = (
                prepared.raw_df.iloc[neighbor_idx][feature]
                if feature in prepared.raw_df.columns
                else neighbor_value
            )
            rows.append(
                {
                    "query_id": neighbor["query_id"],
                    "query_row_index": query_idx,
                    "neighbor_rank": int(neighbor["neighbor_rank"]),
                    "neighbor_id": neighbor["neighbor_id"],
                    "neighbor_row_index": neighbor_idx,
                    "neighbor_distance": float(neighbor["neighbor_distance"]),
                    "feature": feature,
                    "feature_group": feature_to_group.get(feature, "other"),
                    "similarity": similarity,
                    "query_value": raw_query,
                    "neighbor_value": raw_neighbor,
                }
            )
    return pd.DataFrame(rows)


def run_flat_knn_cv(
    X_all: pd.DataFrame,
    y_regime: np.ndarray,
    y_tafel: np.ndarray,
    feature_cols: list[str],
    numeric_cols: list[str],
    categorical_cols: list[str],
    labels: list[str],
    n_splits: int,
    n_repeats: int,
    random_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    scores: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    block_weights, feature_weights = resolve_weight_profile("equal")
    for repeat, fold, train_idx, test_idx in outer_cv_splits(
        y_regime, n_splits, n_repeats, random_seed
    ):
        X_train = X_all.iloc[train_idx][feature_cols]
        X_test = X_all.iloc[test_idx][feature_cols]
        y_train = y_regime[train_idx]
        y_test = y_regime[test_idx]
        proba, k, _, _ = fit_predict_knn_proba(
            X_train,
            X_test,
            y_train,
            feature_cols,
            [c for c in numeric_cols if c in feature_cols],
            [c for c in categorical_cols if c in feature_cols],
            block_weights,
            feature_weights,
            labels,
            random_seed + repeat * 1009 + fold,
        )
        pred = np.asarray([labels[i] for i in np.argmax(proba, axis=1)], dtype=str)
        metrics = classification_metrics(y_test, pred)
        metrics.update(focused_class_metrics(y_test, pred))
        scores.append(
            {
                "model": "flat_gower_knn",
                "repeat": repeat,
                "fold": fold,
                "n_train": len(train_idx),
                "n_test": len(test_idx),
                "selected_k_classifier": int(k),
                **metrics,
            }
        )
        for local_pos, original_idx in enumerate(test_idx):
            row: dict[str, Any] = {
                "model": "flat_gower_knn",
                "repeat": repeat,
                "fold": fold,
                "row_index": int(original_idx),
                "true_regime": y_test[local_pos],
                "predicted_regime": pred[local_pos],
                "true_tafel": float(y_tafel[original_idx]),
                "max_class_probability": float(np.max(proba[local_pos])),
            }
            for class_pos, label in enumerate(labels):
                row[f"prob_{label}"] = float(proba[local_pos, class_pos])
            predictions.append(row)
    return pd.DataFrame(scores), pd.DataFrame(predictions)


def run_ensemble_cv(
    X_all: pd.DataFrame,
    y_regime: np.ndarray,
    y_tafel: np.ndarray,
    members: list[dict[str, Any]],
    labels: list[str],
    n_splits: int,
    n_repeats: int,
    random_seed: int,
    member_weights: dict[str, float] | None,
    threshold_tuning: bool,
    threshold_grid: list[float],
    high_recall_min: float = DEFAULT_HIGH_RECALL_MIN,
    threshold_selection_mode: str = "accuracy",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    score_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    member_rows: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []
    member_names = [str(m["member"]) for m in members]

    for repeat, fold, train_idx, test_idx in outer_cv_splits(
        y_regime, n_splits, n_repeats, random_seed
    ):
        fold_seed = random_seed + repeat * 1009 + fold
        X_train = X_all.iloc[train_idx]
        X_test = X_all.iloc[test_idx]
        y_train = y_regime[train_idx]
        y_test = y_regime[test_idx]
        thresholds = {label: 1.0 for label in labels}
        if threshold_tuning:
            inner_proba, inner_y = cross_validated_ensemble_proba(
                X_train, y_train, members, labels, member_weights, fold_seed
            )
            thresholds, threshold_candidates = tune_class_thresholds_from_proba(
                inner_y,
                inner_proba,
                labels,
                threshold_grid,
                high_recall_min,
                threshold_selection_mode,
            )
            if threshold_selection_mode == "high_gt120":
                best = threshold_candidates.sort_values(
                    [
                        "high_recall_constraint_met",
                        f"{HIGH_FOCUS_CLASS}_f1",
                        f"{HIGH_FOCUS_CLASS}_recall",
                        "balanced_accuracy",
                        "accuracy",
                    ],
                    ascending=[False, False, False, False, False],
                ).iloc[0]
            else:
                best = threshold_candidates.sort_values(
                    [
                        "high_recall_constraint_met",
                        "accuracy",
                        "balanced_accuracy",
                        "macro_f1",
                    ],
                    ascending=[False, False, False, False],
                ).iloc[0]
            threshold_row: dict[str, Any] = {
                "repeat": repeat,
                "fold": fold,
                "thresholds": json.dumps(thresholds, sort_keys=True),
                "inner_cv_macro_f1": float(best["macro_f1"]),
                "inner_cv_balanced_accuracy": float(best["balanced_accuracy"]),
                "inner_cv_accuracy": float(best["accuracy"]),
                "inner_cv_high_recall_min": float(high_recall_min),
                "inner_cv_high_recall_constraint_met": bool(
                    best["high_recall_constraint_met"]
                ),
                f"inner_cv_{HIGH_FOCUS_CLASS}_recall": float(
                    best[f"{HIGH_FOCUS_CLASS}_recall"]
                ),
            }
            for label in labels:
                threshold_row[f"threshold_{label}"] = thresholds[label]
            threshold_rows.append(threshold_row)

        proba, fold_member_rows = predict_knn_ensemble_proba(
            X_train, X_test, y_train, members, labels, member_weights, fold_seed
        )
        pred = (
            predict_with_class_thresholds(proba, labels, thresholds)
            if threshold_tuning
            else np.asarray([labels[i] for i in np.argmax(proba, axis=1)], dtype=str)
        )
        for row in fold_member_rows:
            row.update({"repeat": repeat, "fold": fold})
            member_rows.append(row)
        metrics = classification_metrics(y_test, pred)
        metrics.update(focused_class_metrics(y_test, pred))
        score_rows.append(
            {
                "model": "optuna_weighted_knn_ensemble",
                "repeat": repeat,
                "fold": fold,
                "n_train": len(train_idx),
                "n_test": len(test_idx),
                "member_count": len(members),
                "ensemble_members": ",".join(member_names),
                "ensemble_member_weights": format_member_weights(
                    member_weights or {}, member_names
                ),
                "threshold_tuning": bool(threshold_tuning),
                "thresholds": json.dumps(thresholds, sort_keys=True),
                **metrics,
            }
        )
        for local_pos, original_idx in enumerate(test_idx):
            row = {
                "model": "optuna_weighted_knn_ensemble",
                "repeat": repeat,
                "fold": fold,
                "row_index": int(original_idx),
                "true_regime": y_test[local_pos],
                "predicted_regime": pred[local_pos],
                "true_tafel": float(y_tafel[original_idx]),
                "max_class_probability": float(np.max(proba[local_pos])),
                "thresholds": json.dumps(thresholds, sort_keys=True),
            }
            for class_pos, label in enumerate(labels):
                row[f"prob_{label}"] = float(proba[local_pos, class_pos])
            prediction_rows.append(row)
    return (
        pd.DataFrame(score_rows),
        pd.DataFrame(prediction_rows),
        pd.DataFrame(member_rows),
        pd.DataFrame(threshold_rows),
    )


def repair_member_selection(
    selected: list[str],
    pool: list[str],
    min_members: int,
    max_members: int,
) -> tuple[list[str], bool]:
    valid_pool = [name for name in pool if name in KNN_ENSEMBLE_MEMBER_CONFIGS]
    repaired = False
    chosen = [name for name in valid_pool if name in set(selected)]
    min_members = max(1, min(int(min_members), len(valid_pool)))
    max_members = max(min_members, min(int(max_members), len(valid_pool)))
    if len(chosen) < min_members:
        for name in valid_pool:
            if name not in chosen:
                chosen.append(name)
                repaired = True
            if len(chosen) >= min_members:
                break
    if len(chosen) > max_members:
        chosen = chosen[:max_members]
        repaired = True
    return chosen, repaired


def candidate_id(
    feature_subset: str,
    member_names: list[str],
    weight_mode: str,
    threshold_mode: str,
    member_weights: dict[str, float] | None,
) -> str:
    base = (
        f"{feature_subset}|ensemble|members={'+'.join(member_names)}"
        f"|weight_mode={weight_mode}|threshold={threshold_mode}"
    )
    if member_weights:
        weights = ";".join(
            f"{name}={float(member_weights.get(name, 1.0)):.6g}" for name in member_names
        )
        return f"{base}|weights={weights}"
    return base


def summarize_candidate(
    candidate_scores: pd.DataFrame,
    feature_subset: str,
    feature_cols: list[str],
    member_names: list[str],
    weight_mode: str,
    threshold_mode: str,
    member_weights: dict[str, float] | None,
    trial_number: int,
    repaired: bool,
    high_recall_min: float,
    selection_objective: str = "accuracy",
    reference_accuracy: float | None = None,
    accuracy_drop_max: float | None = None,
) -> dict[str, Any]:
    summary = summarize_scores(candidate_scores)
    row = summary.iloc[0].to_dict() if not summary.empty else {}
    high_recall_mean = float(row.get(f"{HIGH_FOCUS_CLASS}_recall_mean", np.nan))
    high_recall_min = max(0.0, float(high_recall_min))
    high_recall_constraint_met = (
        True
        if high_recall_min <= 0
        else bool(np.isfinite(high_recall_mean) and high_recall_mean >= high_recall_min)
    )
    accuracy_mean = row.get("accuracy_mean", np.nan)
    accuracy_floor = np.nan
    accuracy_floor_met = True
    if reference_accuracy is not None and accuracy_drop_max is not None:
        accuracy_floor = float(reference_accuracy) - max(0.0, float(accuracy_drop_max))
        accuracy_floor_met = bool(
            np.isfinite(float(accuracy_mean)) and float(accuracy_mean) >= accuracy_floor
        )
    if selection_objective == "high_gt120":
        high_f1 = float(row.get(f"{HIGH_FOCUS_CLASS}_f1_mean", np.nan))
        recall_shortfall = max(0.0, high_recall_min - high_recall_mean)
        accuracy_shortfall = (
            0.0
            if not np.isfinite(accuracy_floor)
            else max(0.0, accuracy_floor - float(accuracy_mean))
        )
        objective_value = high_f1 - recall_shortfall - accuracy_shortfall
        objective_metric = f"{HIGH_FOCUS_CLASS}_f1_with_accuracy_floor"
    else:
        objective_value = accuracy_mean
        if high_recall_min > 0 and np.isfinite(float(accuracy_mean)):
            shortfall = max(0.0, high_recall_min - high_recall_mean)
            objective_value = float(accuracy_mean) - shortfall
        objective_metric = "accuracy"
    row.update(
        {
            "trial_number": trial_number,
            "candidate_id": candidate_id(
                feature_subset, member_names, weight_mode, threshold_mode, member_weights
            ),
            "feature_subset": feature_subset,
            "feature_count": len(feature_cols),
            "features": ", ".join(feature_cols),
            "ensemble_members": ",".join(member_names),
            "ensemble_member_count": len(member_names),
            "ensemble_weight_mode": weight_mode,
            "ensemble_member_weights": format_member_weights(member_weights or {}, member_names),
            "ensemble_threshold_mode": threshold_mode,
            "member_selection_repaired": repaired,
            "high_recall_min": high_recall_min,
            "high_recall_constraint_met": high_recall_constraint_met,
            "accuracy_floor": accuracy_floor,
            "accuracy_floor_met": accuracy_floor_met,
            "selection_objective": selection_objective,
            "objective_metric": objective_metric,
            "objective_value": objective_value,
        }
    )
    return row


def run_optuna_ensemble_search(
    prepared: PreparedData,
    n_splits: int,
    n_repeats: int,
    n_trials: int,
    random_seed: int,
    feature_subset_pool: list[str] | None = None,
    member_pool: list[str] | None = None,
    min_members: int = DEFAULT_LOOP_ENSEMBLE_MIN_MEMBERS,
    max_members: int = DEFAULT_LOOP_ENSEMBLE_MAX_MEMBERS,
    threshold_grid: list[float] | None = None,
    high_recall_min: float = DEFAULT_HIGH_RECALL_MIN,
    selection_objective: str = "accuracy",
    reference_accuracy: float | None = None,
    accuracy_drop_max: float | None = None,
    threshold_modes: list[str] | None = None,
    threshold_selection_mode: str = "accuracy",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    try:
        import optuna
    except Exception as exc:
        raise RuntimeError(
            "Optuna is not available. Use the project venv, e.g. `.venv/bin/python`."
        ) from exc

    feature_subset_pool = feature_subset_pool or list(DEFAULT_OPTUNA_FEATURE_SUBSETS)
    feature_subset_pool = [name for name in feature_subset_pool if name in FEATURE_SUBSETS]
    member_pool = member_pool or list(DEFAULT_ENSEMBLE_MEMBER_POOL)
    member_pool = [name for name in member_pool if name in KNN_ENSEMBLE_MEMBER_CONFIGS]
    threshold_grid = threshold_grid or list(DEFAULT_DECISION_THRESHOLD_GRID)
    threshold_modes = threshold_modes or ["argmax", "threshold_tuned"]
    threshold_modes = [mode for mode in threshold_modes if mode in {"argmax", "threshold_tuned"}]
    if not threshold_modes:
        threshold_modes = ["argmax", "threshold_tuned"]
    available_cols = list(prepared.typed_df.columns)
    labels = prepared.labels
    cache: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]] = {}
    candidate_rows: list[dict[str, Any]] = []

    def evaluate(
        feature_subset: str,
        member_names: list[str],
        weight_mode: str,
        threshold_mode: str,
        member_weights: dict[str, float] | None,
        trial_number: int,
        repaired: bool,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
        active_feature_cols = apply_feature_subset(
            feature_subset, prepared.base_feature_cols, available_cols
        )
        key = candidate_id(
            feature_subset,
            member_names,
            weight_mode,
            threshold_mode,
            member_weights,
        )
        if key in cache:
            scores, predictions, member_rows, threshold_rows, cached_row = cache[key]
            row = dict(cached_row)
            row["trial_number"] = trial_number
            return scores, predictions, member_rows, threshold_rows, row
        members = resolve_knn_ensemble_members(
            member_names,
            active_feature_cols,
            prepared.base_feature_cols,
            available_cols,
            prepared.numeric_cols,
            prepared.categorical_cols,
        )
        scores, predictions, member_rows, threshold_rows = run_ensemble_cv(
            prepared.typed_df,
            prepared.y_regime,
            prepared.y_tafel,
            members,
            labels,
            n_splits,
            n_repeats,
            random_seed,
            member_weights,
            threshold_mode == "threshold_tuned",
            threshold_grid,
            high_recall_min,
            threshold_selection_mode,
        )
        row = summarize_candidate(
            scores,
            feature_subset,
            active_feature_cols,
            member_names,
            weight_mode,
            threshold_mode,
            member_weights,
            trial_number,
            repaired,
            high_recall_min,
            selection_objective,
            reference_accuracy,
            accuracy_drop_max,
        )
        cache[key] = (scores, predictions, member_rows, threshold_rows, dict(row))
        return scores, predictions, member_rows, threshold_rows, row

    def objective(trial: Any) -> float:
        feature_subset = trial.suggest_categorical("feature_subset", feature_subset_pool)
        raw_members = [
            name
            for name in member_pool
            if trial.suggest_categorical(f"use_member_{name}", [False, True])
        ]
        member_names, repaired = repair_member_selection(
            raw_members, member_pool, min_members, max_members
        )
        weight_mode = trial.suggest_categorical(
            "ensemble_weight_mode", ["equal", "optuna_weighted"]
        )
        threshold_mode = trial.suggest_categorical("ensemble_threshold_mode", threshold_modes)
        if weight_mode == "optuna_weighted":
            member_weights = {
                name: float(trial.suggest_float(f"ensemble_weight_{name}", 0.25, 4.0))
                for name in member_names
            }
        else:
            member_weights = {}
        try:
            _, _, _, _, row = evaluate(
                feature_subset,
                member_names,
                weight_mode,
                threshold_mode,
                member_weights,
                int(trial.number),
                repaired,
            )
            candidate_rows.append(dict(row))
            value = row.get("objective_value", np.nan)
            for key, attr_value in row.items():
                if isinstance(attr_value, (str, int, float, bool, np.integer, np.floating)):
                    trial.set_user_attr(str(key), attr_value)
            return -1e9 if pd.isna(value) else float(value)
        except Exception as exc:
            candidate_rows.append(
                {
                    "trial_number": int(trial.number),
                    "feature_subset": feature_subset,
                    "ensemble_members": ",".join(member_names),
                    "ensemble_weight_mode": weight_mode,
                    "ensemble_threshold_mode": threshold_mode,
                    "objective_value": np.nan,
                    "error": str(exc),
                }
            )
            trial.set_user_attr("error", str(exc))
            return -1e9

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_seed)
    )
    seed_members = [
        name
        for name in ["active_equal", "active_solvent_volumes_x0p5"]
        if name in member_pool
    ]
    if len(seed_members) < min_members:
        for name in member_pool:
            if name not in seed_members:
                seed_members.append(name)
            if len(seed_members) >= min_members:
                break
    for feature_subset in feature_subset_pool:
        params: dict[str, Any] = {
            "feature_subset": feature_subset,
            "ensemble_weight_mode": "equal",
            "ensemble_threshold_mode": "threshold_tuned" if threshold_modes == ["threshold_tuned"] else "argmax",
        }
        for name in member_pool:
            params[f"use_member_{name}"] = name in seed_members
        study.enqueue_trial(params)
    study.optimize(objective, n_trials=max(1, int(n_trials)), show_progress_bar=False)

    candidates = pd.DataFrame(candidate_rows)
    valid = candidates.dropna(subset=["objective_value"]).copy()
    if valid.empty:
        raise ValueError("Optuna produced no valid ensemble candidates.")
    if selection_objective == "high_gt120":
        selected_row = valid.sort_values(
            [
                "high_recall_constraint_met",
                "accuracy_floor_met",
                "objective_value",
                f"{HIGH_FOCUS_CLASS}_recall_mean",
                f"{HIGH_FOCUS_CLASS}_f1_mean",
                "accuracy_mean",
            ],
            ascending=[False, False, False, False, False, False],
        ).iloc[0].to_dict()
    else:
        selected_row = valid.sort_values(
            [
                "high_recall_constraint_met",
                "accuracy_mean",
                "balanced_accuracy_mean",
                "macro_f1_mean",
                f"{HIGH_FOCUS_CLASS}_f1_mean",
            ],
            ascending=[False, False, False, False, False],
        ).iloc[0].to_dict()
    selected_id = str(selected_row["candidate_id"])
    selected_scores, selected_predictions, selected_members, selected_thresholds, _ = cache[
        selected_id
    ]
    return (
        candidates,
        pd.DataFrame([selected_row]),
        selected_scores,
        selected_predictions,
        selected_members,
        selected_thresholds,
    )


def distance_tuning_candidate_id(
    feature_subset: str,
    member_names: list[str],
    threshold_mode: str,
    member_weights: dict[str, float],
    categorical_distance_mode: str,
    group_weights: dict[str, float],
) -> str:
    base = candidate_id(
        feature_subset,
        member_names,
        "distance_tuned",
        threshold_mode,
        member_weights,
    )
    group_token = ";".join(
        f"{group}={float(group_weights[group]):.6g}" for group in sorted(group_weights)
    )
    return f"{base}|cat={categorical_distance_mode}|group_weights={group_token}"


def _metric_float(row: dict[str, Any] | pd.Series, key: str) -> float:
    try:
        return float(row.get(key, np.nan))
    except (TypeError, ValueError):
        return np.nan


def add_distance_tuning_replacement_fields(
    row: dict[str, Any],
    current_best: dict[str, Any] | pd.Series,
    accuracy_improvement_min: float,
    macro_f1_drop_max: float,
    balanced_accuracy_drop_max: float,
    high_recall_drop_max: float,
) -> dict[str, Any]:
    current_accuracy = _metric_float(current_best, "accuracy_mean")
    current_macro_f1 = _metric_float(current_best, "macro_f1_mean")
    current_balanced = _metric_float(current_best, "balanced_accuracy_mean")
    current_high_recall = _metric_float(current_best, f"{HIGH_FOCUS_CLASS}_recall_mean")

    accuracy = _metric_float(row, "accuracy_mean")
    macro_f1 = _metric_float(row, "macro_f1_mean")
    balanced = _metric_float(row, "balanced_accuracy_mean")
    high_recall = _metric_float(row, f"{HIGH_FOCUS_CLASS}_recall_mean")

    macro_floor = current_macro_f1 - float(macro_f1_drop_max)
    balanced_floor = current_balanced - float(balanced_accuracy_drop_max)
    high_recall_floor = current_high_recall - float(high_recall_drop_max)
    accuracy_delta = accuracy - current_accuracy

    macro_ok = True if not np.isfinite(macro_floor) else bool(macro_f1 >= macro_floor)
    balanced_ok = True if not np.isfinite(balanced_floor) else bool(balanced >= balanced_floor)
    high_ok = True if not np.isfinite(high_recall_floor) else bool(high_recall >= high_recall_floor)
    constraints_met = bool(macro_ok and balanced_ok and high_ok)
    recommended = bool(
        constraints_met
        and np.isfinite(accuracy_delta)
        and accuracy_delta >= float(accuracy_improvement_min)
    )

    row.update(
        {
            "current_best_accuracy_mean": current_accuracy,
            "current_best_macro_f1_mean": current_macro_f1,
            "current_best_balanced_accuracy_mean": current_balanced,
            f"current_best_{HIGH_FOCUS_CLASS}_recall_mean": current_high_recall,
            "accuracy_delta_vs_current_best": accuracy_delta,
            "accuracy_improvement_min": float(accuracy_improvement_min),
            "macro_f1_floor": macro_floor,
            "balanced_accuracy_floor": balanced_floor,
            f"{HIGH_FOCUS_CLASS}_recall_floor": high_recall_floor,
            "macro_f1_constraint_met": macro_ok,
            "balanced_accuracy_constraint_met": balanced_ok,
            f"{HIGH_FOCUS_CLASS}_recall_constraint_met": high_ok,
            "distance_tuning_constraints_met": constraints_met,
            "recommended_replacement": recommended,
        }
    )
    penalty = 0.0
    if np.isfinite(macro_floor):
        penalty += max(0.0, macro_floor - macro_f1)
    if np.isfinite(balanced_floor):
        penalty += max(0.0, balanced_floor - balanced)
    if np.isfinite(high_recall_floor):
        penalty += max(0.0, high_recall_floor - high_recall)
    row["distance_tuning_objective_value"] = accuracy - penalty
    return row


def distance_tuning_comparison_frame(
    current_best: dict[str, Any] | pd.Series,
    selected_row: dict[str, Any] | pd.Series,
) -> pd.DataFrame:
    metric_cols = [
        "accuracy_mean",
        "accuracy_std",
        "macro_f1_mean",
        "macro_f1_std",
        "balanced_accuracy_mean",
        "balanced_accuracy_std",
        f"{HIGH_FOCUS_CLASS}_precision_mean",
        f"{HIGH_FOCUS_CLASS}_recall_mean",
        f"{HIGH_FOCUS_CLASS}_f1_mean",
    ]
    rows: list[dict[str, Any]] = []
    for model_name, row in [
        ("current_fixed_best", current_best),
        ("distance_tuned_candidate", selected_row),
    ]:
        out: dict[str, Any] = {"model": model_name}
        for col in metric_cols:
            out[col] = _metric_float(row, col)
        if model_name == "distance_tuned_candidate":
            for col in [
                "categorical_distance_mode",
                "distance_group_weights",
                "ensemble_member_weights",
                "ensemble_threshold_mode",
                "accuracy_delta_vs_current_best",
                "distance_tuning_constraints_met",
                "recommended_replacement",
            ]:
                out[col] = selected_row.get(col, np.nan)
        rows.append(out)
    return pd.DataFrame(rows)


def run_distance_tuning_search(
    prepared: PreparedData,
    current_best: dict[str, Any] | pd.Series,
    n_splits: int,
    n_repeats: int,
    n_trials: int,
    random_seed: int,
    feature_subset: str,
    member_names: list[str],
    threshold_grid: list[float] | None = None,
    accuracy_improvement_min: float = DEFAULT_DISTANCE_TUNING_ACCURACY_IMPROVEMENT_MIN,
    macro_f1_drop_max: float = DEFAULT_DISTANCE_TUNING_MACRO_F1_DROP_MAX,
    balanced_accuracy_drop_max: float = DEFAULT_DISTANCE_TUNING_BALANCED_ACCURACY_DROP_MAX,
    high_recall_drop_max: float = DEFAULT_DISTANCE_TUNING_HIGH_RECALL_DROP_MAX,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    try:
        import optuna
    except Exception as exc:
        raise RuntimeError(
            "Optuna is not available. Use the project venv, e.g. `.venv/bin/python`."
        ) from exc

    threshold_grid = threshold_grid or list(DEFAULT_DECISION_THRESHOLD_GRID)
    available_cols = list(prepared.typed_df.columns)
    active_feature_cols = apply_feature_subset(
        feature_subset, prepared.base_feature_cols, available_cols
    )
    base_members = resolve_knn_ensemble_members(
        member_names,
        active_feature_cols,
        prepared.base_feature_cols,
        available_cols,
        prepared.numeric_cols,
        prepared.categorical_cols,
    )
    member_names = [str(member["member"]) for member in base_members]
    group_names = [group for group in DISTANCE_TUNING_GROUPS if group in BLOCK_WEIGHTS]
    cache: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]] = {}
    candidate_rows: list[dict[str, Any]] = []

    def evaluate(
        group_weights: dict[str, float],
        categorical_distance_mode: str,
        member_weights: dict[str, float],
        threshold_mode: str,
        trial_number: int,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
        key = distance_tuning_candidate_id(
            feature_subset,
            member_names,
            threshold_mode,
            member_weights,
            categorical_distance_mode,
            group_weights,
        )
        if key in cache:
            scores, predictions, member_rows, threshold_rows, cached_row = cache[key]
            row = dict(cached_row)
            row["trial_number"] = trial_number
            return scores, predictions, member_rows, threshold_rows, row

        configured_members = configure_knn_members_distance(
            base_members,
            group_weights=group_weights,
            categorical_distance_mode=categorical_distance_mode,
        )
        scores, predictions, member_rows, threshold_rows = run_ensemble_cv(
            prepared.typed_df,
            prepared.y_regime,
            prepared.y_tafel,
            configured_members,
            prepared.labels,
            n_splits,
            n_repeats,
            random_seed,
            member_weights,
            threshold_mode == "threshold_tuned",
            threshold_grid,
            high_recall_min=0.0,
            threshold_selection_mode="accuracy",
        )
        row = summarize_candidate(
            scores,
            feature_subset,
            active_feature_cols,
            member_names,
            "distance_tuned",
            threshold_mode,
            member_weights,
            trial_number,
            repaired=False,
            high_recall_min=0.0,
            selection_objective="accuracy",
        )
        row["candidate_id"] = key
        row["selection_source"] = "distance_tuning_search"
        row["categorical_distance_mode"] = categorical_distance_mode
        row["distance_group_weights"] = json.dumps(group_weights, sort_keys=True)
        for group in group_names:
            row[f"group_weight_{group}"] = float(group_weights.get(group, 1.0))
        add_distance_tuning_replacement_fields(
            row,
            current_best,
            accuracy_improvement_min,
            macro_f1_drop_max,
            balanced_accuracy_drop_max,
            high_recall_drop_max,
        )
        cache[key] = (scores, predictions, member_rows, threshold_rows, dict(row))
        return scores, predictions, member_rows, threshold_rows, row

    def objective(trial: Any) -> float:
        categorical_distance_mode = trial.suggest_categorical(
            "categorical_distance_mode", CATEGORICAL_DISTANCE_MODES
        )
        threshold_mode = trial.suggest_categorical(
            "ensemble_threshold_mode", ["argmax", "threshold_tuned"]
        )
        group_weights = {
            group: float(trial.suggest_float(f"group_weight_{group}", 0.25, 4.0, log=True))
            for group in group_names
        }
        member_weights = {
            name: float(trial.suggest_float(f"ensemble_weight_{name}", 0.5, 2.0, log=True))
            for name in member_names
        }
        try:
            _, _, _, _, row = evaluate(
                group_weights,
                categorical_distance_mode,
                member_weights,
                threshold_mode,
                int(trial.number),
            )
            candidate_rows.append(dict(row))
            value = row.get("distance_tuning_objective_value", np.nan)
            for key, attr_value in row.items():
                if isinstance(attr_value, (str, int, float, bool, np.integer, np.floating)):
                    trial.set_user_attr(str(key), attr_value)
            return -1e9 if pd.isna(value) else float(value)
        except Exception as exc:
            candidate_rows.append(
                {
                    "trial_number": int(trial.number),
                    "feature_subset": feature_subset,
                    "ensemble_members": ",".join(member_names),
                    "categorical_distance_mode": categorical_distance_mode,
                    "ensemble_threshold_mode": threshold_mode,
                    "distance_tuning_objective_value": np.nan,
                    "objective_value": np.nan,
                    "error": str(exc),
                }
            )
            trial.set_user_attr("error", str(exc))
            return -1e9

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_seed)
    )
    baseline_params: dict[str, Any] = {
        "categorical_distance_mode": DEFAULT_CATEGORICAL_DISTANCE_MODE,
        "ensemble_threshold_mode": "argmax",
    }
    for group in group_names:
        baseline_params[f"group_weight_{group}"] = 1.0
    for name in member_names:
        baseline_params[f"ensemble_weight_{name}"] = 1.0
    study.enqueue_trial(baseline_params)
    study.optimize(objective, n_trials=max(1, int(n_trials)), show_progress_bar=False)

    candidates = pd.DataFrame(candidate_rows)
    valid = candidates.dropna(subset=["distance_tuning_objective_value"]).copy()
    if valid.empty:
        raise ValueError("Distance tuning produced no valid candidates.")
    selected_row = valid.sort_values(
        [
            "recommended_replacement",
            "distance_tuning_constraints_met",
            "accuracy_mean",
            "balanced_accuracy_mean",
            "macro_f1_mean",
            f"{HIGH_FOCUS_CLASS}_f1_mean",
        ],
        ascending=[False, False, False, False, False, False],
    ).iloc[0].to_dict()
    selected_id = str(selected_row["candidate_id"])
    selected_scores, selected_predictions, selected_members, selected_thresholds, _ = cache[
        selected_id
    ]
    comparison = distance_tuning_comparison_frame(current_best, selected_row)
    return (
        candidates,
        pd.DataFrame([selected_row]),
        selected_scores,
        selected_predictions,
        selected_members,
        selected_thresholds,
        comparison,
    )


def make_training_dataset(prepared: PreparedData) -> pd.DataFrame:
    dataset = prepared.raw_df.copy()
    dataset["row_index"] = np.arange(len(dataset))
    dataset["tafel_slope_mV_dec_resolved"] = prepared.y_tafel
    dataset["anchor4_regime"] = prepared.anchor4_regime
    dataset["hard_regime"] = prepared.y_regime
    for col in ["d40", "d60", "d120", "dmin", "q40", "q60", "q120"]:
        if col in prepared.derived.columns:
            dataset[col] = prepared.derived[col].to_numpy()
    return dataset


def row_identifier(row: pd.Series, fallback: str) -> str:
    for col in ["sample_id", "sample_record", "record_id", "paper_id", "doi", "paper_name"]:
        if col in row.index and not canonical_missing(row[col]):
            return str(row[col])
    return fallback


def fixed_train_test_predictions_and_neighbors(
    prepared: PreparedData,
    feature_subset: str,
    member_names: list[str],
    member_weights: dict[str, float],
    threshold_tuning: bool,
    threshold_grid: list[float],
    random_seed: int,
    test_size: float = TEST_SIZE,
    neighbor_explanation_k: int = DEFAULT_NEIGHBOR_EXPLANATION_K,
    high_recall_min: float = DEFAULT_HIGH_RECALL_MIN,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_seed)
    train_idx, test_idx = next(splitter.split(np.zeros(len(prepared.y_regime)), prepared.y_regime))
    active_features = apply_feature_subset(
        feature_subset, prepared.base_feature_cols, list(prepared.typed_df.columns)
    )
    members = resolve_knn_ensemble_members(
        member_names,
        active_features,
        prepared.base_feature_cols,
        list(prepared.typed_df.columns),
        prepared.numeric_cols,
        prepared.categorical_cols,
    )
    X_train = prepared.typed_df.iloc[train_idx]
    X_test = prepared.typed_df.iloc[test_idx]
    y_train = prepared.y_regime[train_idx]
    y_test = prepared.y_regime[test_idx]
    thresholds = {label: 1.0 for label in prepared.labels}
    if threshold_tuning:
        inner_proba, inner_y = cross_validated_ensemble_proba(
            X_train, y_train, members, prepared.labels, member_weights, random_seed
        )
        thresholds, _ = tune_class_thresholds_from_proba(
            inner_y, inner_proba, prepared.labels, threshold_grid, high_recall_min
        )
    proba, _ = predict_knn_ensemble_proba(
        X_train,
        X_test,
        y_train,
        members,
        prepared.labels,
        member_weights,
        random_seed,
    )
    pred = (
        predict_with_class_thresholds(proba, prepared.labels, thresholds)
        if threshold_tuning
        else np.asarray([prepared.labels[i] for i in np.argmax(proba, axis=1)], dtype=str)
    )
    prediction_rows: list[dict[str, Any]] = []
    for local_pos, idx in enumerate(test_idx):
        row = {
            "query_id": row_identifier(prepared.raw_df.iloc[int(idx)], f"row_{int(idx)}"),
            "row_index": int(idx),
            "true_tafel": float(prepared.y_tafel[idx]),
            "true_regime": y_test[local_pos],
            "predicted_regime": pred[local_pos],
            "max_class_probability": float(np.max(proba[local_pos])),
            "thresholds": json.dumps(thresholds, sort_keys=True),
        }
        for class_pos, label in enumerate(prepared.labels):
            row[f"prob_{label}"] = float(proba[local_pos, class_pos])
        prediction_rows.append(row)

    top_member_idx = int(np.argmax(ensemble_weight_array(members, member_weights)))
    top_member = members[top_member_idx]
    feature_cols = list(top_member["feature_cols"])
    distance_model = GowerBlockDistance(
        feature_cols,
        list(top_member["numeric_cols"]),
        list(top_member["categorical_cols"]),
        build_effective_blocks(feature_cols),
        dict(top_member["block_weights"]),
        dict(top_member["feature_weights"]),
        categorical_distance_mode=str(
            top_member.get("categorical_distance_mode", DEFAULT_CATEGORICAL_DISTANCE_MODE)
        ),
    ).fit(X_train[feature_cols], y_train, prepared.labels)
    d_test = distance_model.pairwise(X_test[feature_cols], X_train[feature_cols])
    k = tune_classifier(
        X_train[feature_cols],
        y_train,
        feature_cols,
        list(top_member["numeric_cols"]),
        list(top_member["categorical_cols"]),
        dict(top_member["block_weights"]),
        dict(top_member["feature_weights"]),
        random_seed=random_seed,
        categorical_distance_mode=str(
            top_member.get("categorical_distance_mode", DEFAULT_CATEGORICAL_DISTANCE_MODE)
        ),
    )
    key_descriptor_cols = [
        "catalyst_type",
        "conductive_agent_type",
        "catalyst_mass_mg",
        "conductive_agent_mass_mg",
        "nafion_solution_volume_ratio_uL_mgcat",
        "V_acetone",
        "V_deionized_water",
        "V_ethanol",
        "V_isopropanol",
        "V_methanol",
        "total_solvent_volume_uL",
        "ultrasonication_time_min",
        "catalyst_loading_mg_cm2",
        "conductive_agent_loading_mg_cm2",
    ]
    neighbor_rows: list[dict[str, Any]] = []
    explanation_k = max(1, int(k), int(neighbor_explanation_k))
    explanation_k = min(explanation_k, len(train_idx))
    for local_pos, idx in enumerate(test_idx):
        order = np.argsort(d_test[local_pos])[:explanation_k]
        for rank, train_local_pos in enumerate(order, start=1):
            neighbor_idx = int(train_idx[train_local_pos])
            row = {
                "query_id": row_identifier(prepared.raw_df.iloc[int(idx)], f"row_{int(idx)}"),
                "query_row_index": int(idx),
                "true_tafel": float(prepared.y_tafel[idx]),
                "predicted_regime": pred[local_pos],
                "true_regime": y_test[local_pos],
                "neighbor_rank": rank,
                "neighbor_id": row_identifier(
                    prepared.raw_df.iloc[neighbor_idx], f"row_{neighbor_idx}"
                ),
                "neighbor_row_index": neighbor_idx,
                "neighbor_distance": float(d_test[local_pos, train_local_pos]),
                "neighbor_tafel": float(prepared.y_tafel[neighbor_idx]),
                "neighbor_regime": prepared.y_regime[neighbor_idx],
                "neighbor_member": top_member["member"],
                "selected_k_classifier": int(k),
                "neighbor_explanation_k": int(explanation_k),
            }
            for col in key_descriptor_cols:
                if col in prepared.raw_df.columns:
                    row[f"query_{col}"] = prepared.raw_df.iloc[int(idx)][col]
                    row[f"neighbor_{col}"] = prepared.raw_df.iloc[neighbor_idx][col]
            neighbor_rows.append(row)
    return pd.DataFrame(prediction_rows), pd.DataFrame(neighbor_rows)


def classification_report_frame(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
) -> pd.DataFrame:
    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    rows = []
    for label, metrics in report.items():
        if isinstance(metrics, dict):
            row = {"label": label}
            row.update(metrics)
            rows.append(row)
    return pd.DataFrame(rows)


def confusion_matrix_frame(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
) -> pd.DataFrame:
    return pd.DataFrame(
        confusion_matrix(y_true, y_pred, labels=labels),
        index=[f"true_{label}" for label in labels],
        columns=[f"pred_{label}" for label in labels],
    )
