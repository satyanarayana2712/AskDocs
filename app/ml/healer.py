"""Data healer - cleans and repairs data."""
import logging
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

NULL_LIKE_STRINGS = {"", "na", "n/a", "null", "none", "nan", "nil", "-"}


def clean_column_names(columns: List[str]) -> List[str]:
    """Clean column names: strip, lowercase, replace spaces with underscores."""
    cleaned = []
    for col in columns:
        c = str(col).strip().lower().replace(" ", "_").replace("-", "_")
        # Remove special characters
        c = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in c)
        # Remove duplicate underscores
        while "__" in c:
            c = c.replace("__", "_")
        # Strip leading/trailing underscores
        c = c.strip("_")
        if not c:
            c = "col"
        if c[0].isdigit():
            c = f"col_{c}"
        cleaned.append(c)
    return cleaned


def _normalize_nulls(series: pd.Series) -> pd.Series:
    """Convert null-like strings to np.nan."""
    if series.dtype == object or pd.api.types.is_string_dtype(series):
        mask = series.isna() | series.astype(str).str.strip().str.lower().isin(NULL_LIKE_STRINGS)
        return series.where(~mask, np.nan)
    return series


def parse_dates(series: pd.Series) -> Tuple[pd.Series, int]:
    """Attempt to parse a column as dates. Returns parsed series and repair count."""
    original = _normalize_nulls(series)
    try:
        parsed = pd.to_datetime(original, errors="coerce", format="mixed")
        non_null_parsed = parsed.dropna()
        repaired = int(len(non_null_parsed))
        return parsed, repaired
    except Exception as e:
        logger.warning("Date parsing failed: %s", e)
        return series, 0


def parse_numbers(series: pd.Series) -> Tuple[pd.Series, int]:
    """Attempt to parse a column as numbers. Returns parsed series and repair count."""
    original = _normalize_nulls(series)
    try:
        cleaned = original.astype(str).str.strip()
        for ch in (",", "$", "€", "£", "¥", "%"):
            cleaned = cleaned.str.replace(ch, "", regex=False)
        cleaned = cleaned.where(original.notna(), np.nan)
        parsed = pd.to_numeric(cleaned, errors="coerce")
        repaired = int(parsed.dropna().shape[0])
        return parsed, repaired
    except Exception as e:
        logger.warning("Number parsing failed: %s", e)
        return series, 0


def parse_booleans(series: pd.Series) -> Tuple[pd.Series, int]:
    """Normalize boolean-like strings to Python bool/NaN."""
    original = _normalize_nulls(series)
    true_vals = {"true", "yes", "t", "1", "1.0"}
    false_vals = {"false", "no", "f", "0", "0.0"}
    repairs = 0

    def _to_bool(val):
        nonlocal repairs
        if pd.isna(val):
            return np.nan
        if isinstance(val, (bool, np.bool_)):
            return bool(val)
        s = str(val).strip().lower()
        if s in true_vals:
            repairs += 1
            return True
        if s in false_vals:
            repairs += 1
            return False
        return np.nan

    parsed = original.map(_to_bool)
    return parsed, repairs


def remove_duplicates(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Remove exact duplicate rows. Returns cleaned df and count removed."""
    before = len(df)
    df_clean = df.drop_duplicates().reset_index(drop=True)
    removed = before - len(df_clean)
    return df_clean, removed


def impute_nulls(df: pd.DataFrame, column_profiles: Dict[str, dict]) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Impute nulls based on column type. Returns df and repair counts per column."""
    df = df.copy()
    repairs = {}

    for col in df.columns:
        before_nulls = int(df[col].isna().sum())
        if before_nulls == 0:
            repairs[col] = 0
            continue

        dtype = column_profiles.get(col, {}).get("dtype", "string")

        if dtype in ("integer", "float"):
            numeric_col = pd.to_numeric(df[col], errors="coerce")
            median_val = numeric_col.median()
            if pd.notna(median_val):
                fill_val = int(round(median_val)) if dtype == "integer" else float(median_val)
                df[col] = numeric_col.fillna(fill_val)
        elif dtype == "boolean":
            mode_val = df[col].dropna().mode()
            fill_val = bool(mode_val.iloc[0]) if not mode_val.empty else False
            df[col] = df[col].fillna(fill_val)
        elif dtype == "date":
            mode_val = df[col].dropna().mode()
            if not mode_val.empty:
                df[col] = df[col].fillna(mode_val.iloc[0])
        else:
            mode_val = df[col].dropna().mode()
            if not mode_val.empty:
                df[col] = df[col].fillna(mode_val.iloc[0])
            else:
                df[col] = df[col].fillna("unknown")

        after_nulls = int(df[col].isna().sum())
        repairs[col] = int(before_nulls - after_nulls)

    return df, repairs


def heal_dataframe(
    df: pd.DataFrame,
    column_profiles: Dict[str, dict],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run the full healing pipeline. Returns healed dataframe and healing log."""
    df = df.copy()
    healing_log: Dict[str, Any] = {
        "column_name_cleaning": {},
        "date_parsing_repairs": {},
        "number_parsing_repairs": {},
        "duplicates_removed": 0,
        "null_imputation_repairs": {},
    }

    # Step 1: Clean column names
    original_columns = df.columns.tolist()
    cleaned_columns = clean_column_names(original_columns)
    seen: Dict[str, int] = {}
    final_columns: List[str] = []
    for c in cleaned_columns:
        if c in seen:
            seen[c] += 1
            final_columns.append(f"{c}_{seen[c]}")
        else:
            seen[c] = 0
            final_columns.append(c)
    df.columns = final_columns
    healing_log["column_name_cleaning"] = {
        "original": original_columns,
        "cleaned": final_columns,
    }

    # Build a profile map keyed by cleaned column name (supports either original or cleaned keys)
    cleaned_profiles: Dict[str, dict] = {}
    for orig, clean in zip(original_columns, final_columns):
        if clean in column_profiles:
            cleaned_profiles[clean] = column_profiles[clean]
        elif orig in column_profiles:
            cleaned_profiles[clean] = column_profiles[orig]

    # Step 2: Normalize null-like strings and parse dates/numbers/booleans
    for col in df.columns:
        df[col] = _normalize_nulls(df[col])
        dtype = cleaned_profiles.get(col, {}).get("dtype", "string")
        if dtype == "date":
            parsed, repairs = parse_dates(df[col])
            df[col] = parsed
            healing_log["date_parsing_repairs"][col] = repairs
        elif dtype in ("integer", "float"):
            parsed, repairs = parse_numbers(df[col])
            df[col] = parsed
            healing_log["number_parsing_repairs"][col] = repairs
        elif dtype == "boolean":
            parsed, _ = parse_booleans(df[col])
            df[col] = parsed

    # Step 3: Remove duplicates
    df, dup_count = remove_duplicates(df)
    healing_log["duplicates_removed"] = dup_count

    # Step 4: Impute nulls
    df, null_repairs = impute_nulls(df, cleaned_profiles)
    healing_log["null_imputation_repairs"] = null_repairs

    return df, healing_log