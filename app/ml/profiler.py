"""Column profiler - reads data as strings and computes baseline statistics."""
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


NULL_LIKE_STRINGS = {"", "na", "n/a", "null", "none", "nan", "nil", "-"}


def _clean_null_strings(series: pd.Series) -> pd.Series:
    """Replace empty and null-like strings with actual NaN."""
    s = series.copy()
    if s.dtype == object or pd.api.types.is_string_dtype(s):
        mask = s.isna() | s.astype(str).str.strip().str.lower().isin(NULL_LIKE_STRINGS)
        s = s.where(~mask, np.nan)
    return s


def _strip_numeric_formatting(series: pd.Series) -> pd.Series:
    """Strip currency symbols, commas, percent signs, and whitespace for numeric parsing."""
    cleaned = series.astype(str).str.strip()
    for ch in (",", "$", "€", "£", "¥", "%"):
        cleaned = cleaned.str.replace(ch, "", regex=False)
    return cleaned


def infer_dtype(series: pd.Series) -> str:
    """Infer the semantic type of a column (all values read as strings)."""
    cleaned_series = _clean_null_strings(series)
    non_null = cleaned_series.dropna()
    if len(non_null) == 0:
        return "string"

    # Try boolean first for unambiguous boolean strings
    try:
        unique_lower = set(non_null.astype(str).str.strip().str.lower().unique())
        strict_bool_values = {"true", "false", "yes", "no", "t", "f"}
        if unique_lower and unique_lower.issubset(strict_bool_values):
            return "boolean"
    except (AttributeError, TypeError):
        pass

    # Threshold for noisy real-world columns: >= 70% valid (100% if < 3 rows)
    threshold = 1.0 if len(non_null) < 3 else 0.7

    # Try numeric (stripping currency/comma/percent formatting)
    try:
        stripped = _strip_numeric_formatting(non_null)
        numeric_vals = pd.to_numeric(stripped, errors="coerce")
        valid_numeric = numeric_vals.dropna()
        valid_ratio = len(valid_numeric) / len(non_null)
        if len(valid_numeric) > 0 and valid_ratio >= threshold:
            if np.isfinite(valid_numeric).all() and (valid_numeric % 1 == 0).all():
                return "integer"
            return "float"
    except (ValueError, TypeError):
        pass

    # Try date
    try:
        parsed = pd.to_datetime(non_null, errors="coerce", format="mixed")
        valid_dates = parsed.dropna()
        if len(valid_dates) > 0 and (len(valid_dates) / len(non_null)) >= threshold:
            return "date"
    except (ValueError, TypeError):
        pass

    return "string"


def compute_null_rate(series: pd.Series) -> float:
    """Compute null rate for a column."""
    if len(series) == 0:
        return 0.0
    cleaned = _clean_null_strings(series)
    null_count = cleaned.isna().sum()
    return round(float(null_count) / len(series), 4)


def profile_column(series: pd.Series, column_name: str) -> Dict[str, Any]:
    """Profile a single column and return statistics."""
    cleaned_series = _clean_null_strings(series)
    dtype = infer_dtype(cleaned_series)
    null_rate = compute_null_rate(cleaned_series)

    profile: Dict[str, Any] = {
        "column_name": column_name,
        "dtype": dtype,
        "null_rate": null_rate,
        "row_count": len(cleaned_series),
        "non_null_count": int(cleaned_series.dropna().shape[0]),
        "unique_count": int(cleaned_series.nunique(dropna=True)),
    }

    if dtype in ("integer", "float"):
        stripped = _strip_numeric_formatting(cleaned_series)
        numeric_series = pd.to_numeric(stripped, errors="coerce")
        non_null_numeric = numeric_series.dropna()
        if len(non_null_numeric) > 0:
            profile.update({
                "mean": float(non_null_numeric.mean()),
                "std": float(non_null_numeric.std()) if len(non_null_numeric) > 1 else 0.0,
                "min_val": str(float(non_null_numeric.min())),
                "max_val": str(float(non_null_numeric.max())),
                "median": float(non_null_numeric.median()),
                "q1": float(non_null_numeric.quantile(0.25)),
                "q3": float(non_null_numeric.quantile(0.75)),
            })

        # Sample values for context and drift KS baseline
        sample = non_null_numeric.head(5).tolist()
        profile["sample_values"] = [float(v) for v in sample]
        profile["numeric_sample"] = [float(v) for v in non_null_numeric.head(200).tolist()]

    elif dtype == "date":
        try:
            parsed = pd.to_datetime(cleaned_series, errors="coerce", format="mixed").dropna()
            if len(parsed) > 0:
                profile.update({
                    "min_val": parsed.min().isoformat(),
                    "max_val": parsed.max().isoformat(),
                })
        except Exception:
            pass
        sample = cleaned_series.dropna().head(5).tolist()
        profile["sample_values"] = [str(v) for v in sample]

    else:
        # Categorical / string / boolean
        sample = cleaned_series.dropna().head(5).tolist()
        profile["sample_values"] = [str(v) for v in sample]

        # Top categories
        try:
            top = cleaned_series.dropna().astype(str).value_counts().head(5)
            profile["top_categories"] = {str(k): int(v) for k, v in top.items()}
        except Exception:
            pass

    return profile


def profile_dataframe(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Profile all columns in a DataFrame."""
    profiles = []
    for col in df.columns:
        try:
            profile = profile_column(df[col], col)
            profiles.append(profile)
        except Exception as e:
            logger.warning("Failed to profile column %s: %s", col, e)
            profiles.append({
                "column_name": col,
                "dtype": "string",
                "null_rate": 1.0,
                "error": str(e),
            })
    return profiles