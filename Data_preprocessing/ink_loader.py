from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
import re
from typing import Any

import numpy as np
import pandas as pd


TAFEL_SHEET = "\u7f3aTafel"

TARGET_COLUMNS = [
    "10 mA/cm2 Overpotential (mV)",
    "Tafel slope (mV/dec)",
]

INK_CSV_TARGET_COLUMNS = [
    "y_overpotential_10mA_mV",
    "y_tafel_slope_mV_dec",
]

METADATA_COLUMNS = ["Record ID", "Year", "DOI", "Name"]

INK_CSV_METADATA_COLUMNS = [
    "sample_record",
    "publication_id",
    "doi",
    "paper_name",
    "source_year",
    "tafel_slope_source",
]
INK_CSV_BASELINE_DROP_COLUMNS = ["drying_process", "drying_temperature_C", "drying_time_min", "electrolyte"]
NO_CONDUCTIVE_AGENT_LABEL = "No conductive agent"

NOMINAL_CATEGORICAL_COLUMNS = [
    "Catalyst Type",
    "Conductive agent Type",
    "Ionomer Type",
    "Solvent 1 Type",
    "Solvent 2 Type",
    "Dispersal Method",
    "Drying Process",
    "Electrode Type",
    "Electrolyte",
]

RAW_NUMERIC_COLUMNS = [
    "Catalyst mass (mg)",
    "Conductive agent mass (mg)",
    "Ionomer volume (uL)",
    "Solvent 1 volume (uL)",
    "Solvent 2 volume (uL)",
    "Dispersal time (min)",
    "Drying temperature (C)",
    "Drying time (min)",
    "Electrode diameter (cm)",
    "Dropwise addition (uL)",
    "Literature catalyst loading (mg/cm2)",
    "rpm",
    "Scan rate (mV/s)",
]

DERIVED_NUMERIC_COLUMNS = [
    "Ionomer volume ratio (uL/mg)",
    "Solvent 1 volume ratio (uL/mg)",
    "Solvent 2 volume ratio (uL/mg)",
    "Total solvent volume (uL)",
    "Electrode surface area (cm2)",
    "Catalyst loading per unit area (mg/cm2)",
    "Conductive agent loading per unit area (mg/cm2)",
]

BINARY_DESCRIPTOR_COLUMNS = [
    "conductive_agent_present",
    "second_solvent_present",
]

NUMERIC_COLUMNS = RAW_NUMERIC_COLUMNS + DERIVED_NUMERIC_COLUMNS + BINARY_DESCRIPTOR_COLUMNS
CATEGORICAL_COLUMNS = NOMINAL_CATEGORICAL_COLUMNS

ZERO_VARIANCE_DESCRIPTOR_COLUMNS = [
    "Solvent 3 Type",
    "Solvent 3 volume (uL)",
    "Solvent 3 volume ratio (uL/mg)",
]
ZERO_VARIANCE_NUMERIC_COLUMNS = [
    "Solvent 3 volume (uL)",
    "Solvent 3 volume ratio (uL/mg)",
]
ZERO_VARIANCE_CATEGORICAL_COLUMNS = ["Solvent 3 Type"]

AUXILIARY_OUTPUT_COLUMNS = [
    "100 mA/cm2 Overpotential (mV)",
    "Cdl (mF/cm2)",
    "ECSA (m2/g)",
    "100 mA/cm2 Stability (h)",
]

PERFORMANCE_COLUMNS = TARGET_COLUMNS + AUXILIARY_OUTPUT_COLUMNS
OVERNIGHT_DISPERSAL_MINUTES = 720.0


@dataclass
class InkDataset:
    cleaned_df: pd.DataFrame
    training_df: pd.DataFrame
    X: pd.DataFrame
    Y: np.ndarray
    feature_columns: list[str]
    numeric_columns: list[str]
    categorical_columns: list[str]
    target_columns: list[str]
    metadata_columns: list[str]
    report: dict[str, Any]
    conflicts: pd.DataFrame


SHEET1_COLUMN_MAP = {
    0: "Record ID",
    1: "Catalyst Type",
    2: "Catalyst mass (mg)",
    3: "Conductive agent Type",
    4: "Conductive agent mass (mg)",
    5: "Ionomer Type",
    6: "Ionomer volume (uL)",
    7: "Ionomer volume ratio (uL/mg)",
    8: "Solvent 1 Type",
    9: "Solvent 1 volume (uL)",
    10: "Solvent 1 volume ratio (uL/mg)",
    11: "Solvent 2 Type",
    12: "Solvent 2 volume (uL)",
    13: "Solvent 2 volume ratio (uL/mg)",
    14: "Solvent 3 Type",
    15: "Solvent 3 volume (uL)",
    16: "Solvent 3 volume ratio (uL/mg)",
    17: "Total solvent volume (uL)",
    18: "Dispersal Method",
    19: "Dispersal time (min)",
    20: "Drying Process",
    21: "Drying temperature (C)",
    22: "Drying time (min)",
    23: "Electrode Type",
    24: "Electrode diameter (cm)",
    25: "Electrode surface area (cm2)",
    26: "Dropwise addition (uL)",
    27: "Catalyst loading per unit area (mg/cm2)",
    28: "Literature catalyst loading (mg/cm2)",
    29: "Conductive agent loading per unit area (mg/cm2)",
    30: "Electrolyte",
    31: "rpm",
    32: "Scan rate (mV/s)",
    33: "10 mA/cm2 Overpotential (mV)",
    34: "100 mA/cm2 Overpotential (mV)",
    35: "Tafel slope (mV/dec)",
    36: "Cdl (mF/cm2)",
    37: "ECSA (m2/g)",
    38: "100 mA/cm2 Stability (h)",
    39: "DOI",
    40: "Name",
}


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    text = str(value).strip()
    return text == "" or text.lower() in {"nan", "none", "null", "na", "n/a"}


def _read_csv_with_missing_values(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(
        csv_path,
        keep_default_na=True,
        na_values=["", " ", "NA", "N/A", "nan", "NaN", "None", "none", "null", "NULL"],
    )


def _as_key(value: Any) -> str:
    if _is_missing(value):
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _is_year_marker(value: Any) -> bool:
    text = _as_key(value)
    return bool(re.fullmatch(r"20\d{2}", text))


def _extract_number(value: Any) -> float:
    if _is_missing(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    text = str(value).strip().replace(",", "")
    match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)
    return float(match.group(0)) if match else np.nan


def _extract_duration_minutes(value: Any) -> float:
    if _is_missing(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)

    text = str(value).strip().lower()
    compact = re.sub(r"[\s./_-]+", "", text)
    if "overnight" in text or "过夜" in text or compact in {"on", "overnight"}:
        return OVERNIGHT_DISPERSAL_MINUTES

    number = _extract_number(value)
    if np.isnan(number):
        return np.nan
    if re.search(r"\b(h|hr|hrs|hour|hours)\b", text) or "小时" in text:
        return number * 60.0
    if re.search(r"\b(d|day|days)\b", text) or "天" in text:
        return number * 1440.0
    return number


def _canonical_formula(text: str) -> str:
    compact = text.replace(" ", "")
    formula_map = {
        "ruo2": "RuO2",
        "iro2": "IrO2",
        "ir": "Ir",
    }
    return formula_map.get(compact.lower(), text)


def _normalize_category(value: Any, column: str) -> str:
    if _is_missing(value):
        return "None"
    text = str(value).strip()
    if text in {"0", "0.0"}:
        return "None"

    low = re.sub(r"\s+", " ", text.lower())
    if column == "Catalyst Type":
        return _canonical_formula(text)
    if column == "Conductive agent Type":
        agent_map = {
            "carbon black": "Carbon black",
            "c powder": "Carbon powder",
            "superconductive carbon": "Superconductive carbon",
            "ketjen carbon": "Ketjen carbon",
            "acetylene black powder": "Acetylene black",
            "acetylene black": "Acetylene black",
            "conductive carbon": "Conductive carbon",
            "carbon": "Carbon",
            "vulcan-xc72 carbon": "Vulcan-XC72 carbon",
        }
        return agent_map.get(low, text)
    if column == "Ionomer Type":
        return text.replace("Nafion", " Nafion").replace("% ", "% ").strip()
    if column.startswith("Solvent"):
        solvent_map = {
            "deionized water": "Deionized water",
            "isopropanol": "Isopropanol",
            "ethanol": "Ethanol",
            "methanol": "Methanol",
            "acetone": "Acetone",
        }
        return solvent_map.get(low, text)
    if column == "Dispersal Method":
        if "ultrasonic finger" in low or "homogenizer" in low:
            return "Ultrasonic homogenizer"
        if "ultrasonication" in low or "\u8d85\u58f0" in low:
            return "Ultrasonication"
        return text
    if column == "Drying Process":
        if low in {"air-dried", "air dry", "air dried"}:
            return "Air dried"
        if "infrared" in low or low == "ir lamp":
            return "Infrared lamp"
        if low == "oven":
            return "Oven"
        return text
    if column == "Electrode Type":
        if low == "gce":
            return "GCE"
        if "glassy carbon rde" in low:
            return "Glassy carbon RDE"
        if low == "gold rde":
            return "Gold RDE"
        return text
    if column == "Electrolyte":
        return re.sub(r"\s+", " ", text).strip()
    return text


def _is_present(category_value: Any, numeric_value: Any = np.nan) -> int:
    category_present = not _is_missing(category_value) and str(category_value).strip() != "None"
    numeric_present = not np.isnan(_extract_number(numeric_value)) and _extract_number(numeric_value) > 0
    return int(category_present or numeric_present)


def _add_binary_descriptors(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["conductive_agent_present"] = [
        _is_present(cat, mass)
        for cat, mass in zip(df["Conductive agent Type"], df["Conductive agent mass (mg)"])
    ]
    df["second_solvent_present"] = [
        _is_present(cat, volume)
        for cat, volume in zip(df["Solvent 2 Type"], df["Solvent 2 volume (uL)"])
    ]
    return df


def _read_sheet1(excel_path: str) -> pd.DataFrame:
    raw = pd.read_excel(excel_path, sheet_name="Sheet1", header=None, dtype=object)
    rows: list[dict[str, Any]] = []
    current_year: int | None = None

    for _, row in raw.iloc[4:].iterrows():
        first = row.iloc[0]
        catalyst = row.iloc[1] if len(row) > 1 else np.nan
        if _is_year_marker(first) and _is_missing(catalyst):
            current_year = int(_as_key(first))
            continue
        if _is_missing(catalyst):
            continue

        record: dict[str, Any] = {"Year": current_year}
        for idx, name in SHEET1_COLUMN_MAP.items():
            record[name] = row.iloc[idx] if idx < len(row) else np.nan
        if current_year is not None:
            record["Year"] = current_year
        rows.append(record)

    return pd.DataFrame(rows)


def _read_tafel_supplement(excel_path: str) -> dict[str, dict[str, Any]]:
    raw = pd.read_excel(excel_path, sheet_name=TAFEL_SHEET, header=None, dtype=object)
    supplement: dict[str, dict[str, Any]] = {}
    for _, row in raw.iloc[4:].iterrows():
        catalyst = row.iloc[2] if len(row) > 2 else np.nan
        if _is_missing(catalyst):
            continue
        key = _as_key(row.iloc[1])
        if not key:
            continue
        supplement[key] = {
            "Tafel slope (mV/dec)": _extract_number(row.iloc[36]),
            "DOI": row.iloc[40] if len(row) > 40 else np.nan,
            "Name": row.iloc[41] if len(row) > 41 else np.nan,
        }
    return supplement


def _apply_tafel_supplement(
    df: pd.DataFrame,
    supplement: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    df = df.copy()
    conflicts: list[dict[str, Any]] = []
    matched = 0
    filled = 0
    overwritten = 0

    for idx, row in df.iterrows():
        key = _as_key(row["Record ID"])
        if key not in supplement:
            continue
        matched += 1
        supp_val = supplement[key]["Tafel slope (mV/dec)"]
        main_val = _extract_number(row["Tafel slope (mV/dec)"])

        if np.isnan(main_val) and not np.isnan(supp_val):
            df.at[idx, "Tafel slope (mV/dec)"] = supp_val
            filled += 1
        elif not np.isnan(main_val) and not np.isnan(supp_val):
            if not np.isclose(main_val, supp_val, rtol=1e-9, atol=1e-9):
                conflicts.append(
                    {
                        "Record ID": row["Record ID"],
                        "Main Tafel slope (mV/dec)": main_val,
                        "Supplement Tafel slope (mV/dec)": supp_val,
                        "DOI": row.get("DOI", np.nan),
                        "Name": row.get("Name", np.nan),
                    }
                )
                df.at[idx, "Tafel slope (mV/dec)"] = supp_val
                overwritten += 1

    conflict_columns = [
        "Record ID",
        "Main Tafel slope (mV/dec)",
        "Supplement Tafel slope (mV/dec)",
        "DOI",
        "Name",
    ]

    counts = {
        "supplement_rows": len(supplement),
        "supplement_matched_rows": matched,
        "tafel_filled_rows": filled,
        "tafel_overwritten_rows": overwritten,
        "tafel_conflict_rows": len(conflicts),
    }
    return df, pd.DataFrame(conflicts, columns=conflict_columns), counts


def clean_ink_excel(
    excel_path: str,
    cleaned_csv_path: str | None = None,
    training_csv_path: str | None = None,
    conflict_csv_path: str | None = None,
    report_json_path: str | None = None,
) -> InkDataset:
    """Read and normalize the ink Excel workbook into model-ready tables."""
    if not os.path.exists(excel_path):
        raise FileNotFoundError(f"Excel file not found: {excel_path}")

    df = _read_sheet1(excel_path)
    supplement = _read_tafel_supplement(excel_path)
    df, conflicts, supplement_counts = _apply_tafel_supplement(df, supplement)

    cleaned_numeric_columns = (
        RAW_NUMERIC_COLUMNS
        + DERIVED_NUMERIC_COLUMNS
        + ZERO_VARIANCE_NUMERIC_COLUMNS
        + PERFORMANCE_COLUMNS
    )
    for col in cleaned_numeric_columns:
        if col in df.columns:
            extractor = _extract_duration_minutes if col == "Dispersal time (min)" else _extract_number
            df[col] = df[col].map(extractor)

    for col in CATEGORICAL_COLUMNS + ZERO_VARIANCE_CATEGORICAL_COLUMNS:
        if col in df.columns:
            df[col] = df[col].map(lambda v, c=col: _normalize_category(v, c))

    df = _add_binary_descriptors(df)

    for col in TARGET_COLUMNS:
        if col not in df.columns:
            raise KeyError(f"Required target column missing after cleaning: {col}")

    feature_columns = [c for c in NUMERIC_COLUMNS + CATEGORICAL_COLUMNS if c in df.columns]
    metadata_columns = [c for c in METADATA_COLUMNS if c in df.columns]
    training_export_columns = metadata_columns + feature_columns + TARGET_COLUMNS + ["Has required targets"]

    df["Has required targets"] = df[TARGET_COLUMNS].notna().all(axis=1)
    training_df = df.loc[df["Has required targets"], training_export_columns].copy()

    X = training_df[feature_columns].copy()
    Y = training_df[TARGET_COLUMNS].to_numpy(dtype=np.float32)

    report = {
        "source_excel": excel_path,
        "sheet1_catalyst_rows": int(len(df)),
        "training_rows_complete_targets": int(len(training_df)),
        "target_columns": TARGET_COLUMNS,
        "auxiliary_output_columns": [c for c in AUXILIARY_OUTPUT_COLUMNS if c in df.columns],
        "metadata_columns": metadata_columns,
        "non_descriptor_columns": metadata_columns + [c for c in PERFORMANCE_COLUMNS if c in df.columns],
        "feature_columns": feature_columns,
        "training_export_columns": training_export_columns,
        "numeric_columns": [c for c in NUMERIC_COLUMNS if c in feature_columns],
        "raw_numeric_columns": [c for c in RAW_NUMERIC_COLUMNS if c in feature_columns],
        "derived_numeric_columns": [c for c in DERIVED_NUMERIC_COLUMNS if c in feature_columns],
        "binary_descriptor_columns": [c for c in BINARY_DESCRIPTOR_COLUMNS if c in feature_columns],
        "categorical_columns": [c for c in CATEGORICAL_COLUMNS if c in feature_columns],
        "nominal_categorical_columns": [c for c in NOMINAL_CATEGORICAL_COLUMNS if c in feature_columns],
        "removed_zero_variance_descriptors": [c for c in ZERO_VARIANCE_DESCRIPTOR_COLUMNS if c in df.columns],
        "duration_cleaning_rules": {
            "overnight": OVERNIGHT_DISPERSAL_MINUTES,
            "hour_unit_multiplier": 60.0,
            "day_unit_multiplier": 1440.0,
        },
        **supplement_counts,
    }

    if cleaned_csv_path:
        os.makedirs(os.path.dirname(cleaned_csv_path) or ".", exist_ok=True)
        df.to_csv(cleaned_csv_path, index=False)
    if training_csv_path:
        os.makedirs(os.path.dirname(training_csv_path) or ".", exist_ok=True)
        training_df.to_csv(training_csv_path, index=False)
    if conflict_csv_path:
        os.makedirs(os.path.dirname(conflict_csv_path) or ".", exist_ok=True)
        conflicts.to_csv(conflict_csv_path, index=False)
    if report_json_path:
        os.makedirs(os.path.dirname(report_json_path) or ".", exist_ok=True)
        with open(report_json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    if len(df) == 0:
        print("[WARN] No catalyst rows were parsed from Sheet1.")
    if len(training_df) == 0:
        print("[WARN] No complete-target training rows were found.")
    if supplement and supplement_counts["supplement_matched_rows"] == 0:
        print("[WARN] Tafel supplement rows were found, but none matched Sheet1 Record ID values.")

    return InkDataset(
        cleaned_df=df,
        training_df=training_df,
        X=X,
        Y=Y,
        feature_columns=feature_columns,
        numeric_columns=[c for c in NUMERIC_COLUMNS if c in feature_columns],
        categorical_columns=[c for c in CATEGORICAL_COLUMNS if c in feature_columns],
        target_columns=list(TARGET_COLUMNS),
        metadata_columns=metadata_columns,
        report=report,
        conflicts=conflicts,
    )


def load_ink_csv_dataset(
    csv_path: str,
    target_columns: list[str] | None = None,
    cleaned_csv_path: str | None = None,
    training_csv_path: str | None = None,
    report_json_path: str | None = None,
    baseline_drop_columns: list[str] | None = None,
) -> InkDataset:
    """Load the cleaned 0521-style ink CSV while keeping imputation inside train folds."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Ink CSV not found: {csv_path}")

    target_columns = list(target_columns or INK_CSV_TARGET_COLUMNS)
    drop_columns = list(baseline_drop_columns or INK_CSV_BASELINE_DROP_COLUMNS)
    df = _read_csv_with_missing_values(csv_path)

    if "conductive_agent_type" in df.columns:
        df["conductive_agent_type"] = df["conductive_agent_type"].where(
            df["conductive_agent_type"].notna(),
            NO_CONDUCTIVE_AGENT_LABEL,
        )

    if "dispersal_method" in df.columns:
        df["dispersal_method"] = (
            df["dispersal_method"]
            .astype("string")
            .str.replace(r"\s*\(\u8d85\u58f0\)\s*", "", regex=True)
            .replace({"<NA>": pd.NA})
        )

    missing_targets = [c for c in target_columns if c not in df.columns]
    if missing_targets:
        raise KeyError(f"Required target columns missing from ink CSV: {missing_targets}")

    metadata_columns = [c for c in INK_CSV_METADATA_COLUMNS if c in df.columns]
    dropped_baseline_columns = [c for c in drop_columns if c in df.columns]
    output_columns = [c for c in INK_CSV_TARGET_COLUMNS if c in df.columns]
    output_columns = list(dict.fromkeys(output_columns + target_columns))
    feature_columns = [
        c
        for c in df.columns
        if c not in set(metadata_columns + dropped_baseline_columns + output_columns)
    ]

    model_df = df[feature_columns + target_columns].copy()
    model_df["Has required targets"] = model_df[target_columns].notna().all(axis=1)
    training_df = model_df.loc[model_df["Has required targets"]].copy()
    X = training_df[feature_columns].copy()
    Y = training_df[target_columns].to_numpy(dtype=np.float32)

    numeric_columns = [c for c in feature_columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical_columns = [c for c in feature_columns if c not in numeric_columns]
    report: dict[str, Any] = {
        "source_csv": csv_path,
        "loader_type": "ink_csv",
        "raw_rows": int(len(df)),
        "training_rows_complete_targets": int(len(training_df)),
        "target_columns": target_columns,
        "metadata_columns": metadata_columns,
        "non_descriptor_columns": metadata_columns + dropped_baseline_columns + output_columns,
        "all_output_columns_excluded_from_X": output_columns,
        "baseline_dropped_columns": dropped_baseline_columns,
        "feature_columns": feature_columns,
        "training_export_columns": feature_columns + target_columns + ["Has required targets"],
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "semantic_recoding": {
            "conductive_agent_type_missing_value": NO_CONDUCTIVE_AGENT_LABEL,
        },
        "missing_values_kept_for_fold_imputation": {
            c: int(X[c].isna().sum()) for c in feature_columns if int(X[c].isna().sum()) > 0
        },
    }

    if cleaned_csv_path:
        os.makedirs(os.path.dirname(cleaned_csv_path) or ".", exist_ok=True)
        df.to_csv(cleaned_csv_path, index=False)
    if training_csv_path:
        os.makedirs(os.path.dirname(training_csv_path) or ".", exist_ok=True)
        training_df.to_csv(training_csv_path, index=False)
    if report_json_path:
        os.makedirs(os.path.dirname(report_json_path) or ".", exist_ok=True)
        with open(report_json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    return InkDataset(
        cleaned_df=df,
        training_df=training_df,
        X=X,
        Y=Y,
        feature_columns=feature_columns,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        target_columns=target_columns,
        metadata_columns=metadata_columns,
        report=report,
        conflicts=pd.DataFrame(),
    )
