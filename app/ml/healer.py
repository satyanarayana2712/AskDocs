"""Data healer - cleans and repairs data."""
import logging
from typing import Any, Dict, List, Tuple

import pandas as pd

logger = logging.getLogger(__name__)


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
        cleaned.append(c)
    return cleaned


def parse_dates(series: pd.Series) -> Tuple[pd.Series, int]:
    """Attempt to parse a column as dates. Returns parsed series and repair count."""
    original = series.copy()
    try:
        parsed = pd.to_datetime(series, errors="coerce")
        # Count how many were successfully parsed that weren't null before
        non_null_original = original.dropna()
        non_null_parsed = parsed.dropna()
        repaired = int(len(non_null_parsed))
        return parsed, repaired
    except Exception as e:
        logger.warning("Date parsing failed: %s", e)
        return series, 0


def parse_numbers(series: pd.Series) -> Tuple[pd.Series, int]:
    """Attempt to parse a column as numbers. Returns parsed series and repair count."""
    original = series.copy()
    try:
        # Remove common formatting characters
        cleaned = series.astype(str).str.replace(",", "", regex=False)
        cleaned = cleaned.str.replace("$", "", regex=False)
        cleaned = cleaned.str.replace("%", "", regex=False)
        parsed = pd.to_numeric(cleaned, errors="coerce")
        repaired = int(parsed.dropna().shape[0])
        return parsed, repaired
    except Exception as e:
        logger.warning("Number parsing failed: %s", e)
        return series, 0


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
        before_nulls = df[col].isna().sum()
        if before_nulls == 0:
            repairs[col] = 0
            continue

        dtype = column_profiles.get(col, {}).get("dtype", "string")

        if dtype in ("integer", "float"):
            # Median imputation for numeric
            numeric_col = pd.to_numeric(df[col], errors="coerce")
            median_val = numeric_col.median()
            if pd.notna(median_val):
                df[col] = numeric_col.fillna(median_val)
        elif dtype == "date":
            # For dates, fill with mode or leave null
            mode_val = df[col].mode()
            if not mode_val.empty:
                df[col] = df[col].fillna(mode_val.iloc[0])
        else:
            # For strings/categorical, fill with mode or "unknown"
            mode_val = df[col].mode()
            if not mode_val.empty:
                df[col] = df[col].fillna(mode_val.iloc[0])
            else:
                df[col] = df[col].fillna("unknown")

        after_nulls = df[col].isna().sum()
        repairs[col] = int(before_nulls - after_nulls)

    return df, repairs


def heal_dataframe(
    df: pd.DataFrame,
    column_profiles: Dict[str, dict],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run the full healing pipeline. Returns healed dataframe and healing log."""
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
    # Ensure uniqueness
    seen = {}
    final_columns = []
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

    # Step 2: Parse dates and numbers based on profiles
    for col in df.columns:
        dtype = column_profiles.get(col, {}).get("dtype", "string")
        if dtype == "date":
            parsed, repairs = parse_dates(df[col])
            df[col] = parsed
            healing_log["date_parsing_repairs"][col] = repairs
        elif dtype in ("integer", "float"):
            parsed, repairs = parse_numbers(df[col])
            df[col] = parsed
            healing_log["number_parsing_repairs"][col] = repairs

    # Step 3: Remove duplicates
    df, dup_count = remove_duplicates(df)
    healing_log["duplicates_removed"] = dup_count

    # Step 4: Impute nulls
    df, null_repairs = impute_nulls(df, column_profiles)
    healing_log["null_imputation_repairs"] = null_repairs

    return df, healing_log