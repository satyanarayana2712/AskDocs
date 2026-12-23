"""Column profiler - reads data as strings and computes baseline statistics."""
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


def infer_dtype(series: pd.Series) -> str:
    """Infer the semantic type of a column (all values read as strings)."""
    # Drop nulls for inference
    non_null = series.dropna()
    if len(non_null) == 0:
        return "string"

    # Try numeric
    try:
        pd.to_numeric(non_null, errors="raise")
        # Check if all integers
        numeric_vals = pd.to_numeric(non_null, errors="coerce").dropna()
        if len(numeric_vals) == len(non_null):
            # Check if all are integers
            if (numeric_vals % 1 == 0).all():
                return "integer"
            return "float"
    except (ValueError, TypeError):
        pass

    # Try date
    try:
        parsed = pd.to_datetime(non_null, errors="raise")
        return "date"
    except (ValueError, TypeError):
        pass

    # Try boolean
    try:
        unique_lower = set(non_null.astype(str).str.strip().str.lower().unique())
        bool_values = {"true", "false", "yes", "no", "1", "0", "t", "f"}
        if unique_lower and unique_lower.issubset(bool_values):
            return "boolean"
    except (AttributeError, TypeError):
        pass

    return "string"


def compute_null_rate(series: pd.Series) -> float:
    """Compute null rate for a column."""
    if len(series) == 0:
        return 0.0
    null_count = series.isna().sum() + (series.astype(str).str.strip() == "").sum()
    return round(float(null_count) / len(series), 4)


def profile_column(series: pd.Series, column_name: str) -> Dict[str, Any]:
    """Profile a single column and return statistics."""
    dtype = infer_dtype(series)
    null_rate = compute_null_rate(series)

    profile: Dict[str, Any] = {
        "column_name": column_name,
        "dtype": dtype,
        "null_rate": null_rate,
        "row_count": len(series),
        "non_null_count": int(series.dropna().shape[0]),
        "unique_count": int(series.nunique(dropna=True)),
    }

    if dtype in ("integer", "float"):
        numeric_series = pd.to_numeric(series, errors="coerce")
        non_null_numeric = numeric_series.dropna()
        if len(non_null_numeric) > 0:
            profile.update({
                "mean": float(non_null_numeric.mean()),
                "std": float(non_null_numeric.std()) if len(non_null_numeric) > 1 else 0.0,
                "min_val": float(non_null_numeric.min()),
                "max_val": float(non_null_numeric.max()),
                "median": float(non_null_numeric.median()),
                "q1": float(non_null_numeric.quantile(0.25)),
                "q3": float(non_null_numeric.quantile(0.75)),
            })

        # Sample values for context
        sample = non_null_numeric.head(5).tolist()
        profile["sample_values"] = [float(v) for v in sample]

    elif dtype == "date":
        try:
            parsed = pd.to_datetime(series, errors="coerce").dropna()
            if len(parsed) > 0:
                profile.update({
                    "min_val": parsed.min().isoformat(),
                    "max_val": parsed.max().isoformat(),
                })
        except Exception:
            pass
        sample = series.dropna().head(5).tolist()
        profile["sample_values"] = [str(v) for v in sample]

    else:
        # Categorical / string
        sample = series.dropna().head(5).tolist()
        profile["sample_values"] = [str(v) for v in sample]

        # Top categories
        try:
            top = series.dropna().astype(str).value_counts().head(5)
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