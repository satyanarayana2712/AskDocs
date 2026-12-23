"""Drift detection - compares current data against baseline."""
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from rapidfuzz import process, fuzz

logger = logging.getLogger(__name__)


def detect_column_renames(
    current_columns: List[str],
    baseline_columns: List[str],
    threshold: int = 85,
) -> Dict[str, str]:
    """Detect column renames using fuzzy matching."""
    renames = {}
    used_baseline = set()

    for col in current_columns:
        if col in baseline_columns:
            used_baseline.add(col)
            continue

        # Find best fuzzy match among unused baseline columns
        available = [c for c in baseline_columns if c not in used_baseline]
        if not available:
            continue

        match = process.extractOne(col, available, scorer=fuzz.ratio)
        if match and match[1] >= threshold:
            renames[col] = match[0]  # current -> baseline
            used_baseline.add(match[0])

    return renames


def detect_null_spike(current_null_rate: float, baseline_null_rate: float, threshold: float = 0.2) -> bool:
    """Detect if null rate has spiked compared to baseline."""
    if baseline_null_rate == 0:
        return current_null_rate > threshold
    # Relative increase
    increase = current_null_rate - baseline_null_rate
    return increase > threshold


def ks_test_distribution(
    current_series: pd.Series,
    baseline_series: pd.Series,
    alpha: float = 0.05,
) -> Tuple[bool, float, Optional[str]]:
    """Run Kolmogorov-Smirnov test for distribution shift on numeric columns."""
    current_clean = pd.to_numeric(current_series, errors="coerce").dropna()
    baseline_clean = pd.to_numeric(baseline_series, errors="coerce").dropna()

    if len(current_clean) < 10 or len(baseline_clean) < 10:
        return False, 1.0, "Insufficient data for KS test"

    try:
        statistic, p_value = stats.ks_2samp(current_clean, baseline_clean)
        drift_detected = p_value < alpha
        return drift_detected, float(p_value), None
    except Exception as e:
        logger.warning("KS test failed: %s", e)
        return False, 1.0, str(e)


def psi_score(
    current_series: pd.Series,
    baseline_series: pd.Series,
    buckets: int = 10,
) -> float:
    """Population Stability Index for categorical or binned numeric data."""
    def _get_distribution(series, bins):
        counts, _ = np.histogram(series, bins=bins)
        dist = counts / len(series)
        # Avoid zero division
        dist = np.clip(dist, 0.0001, 1.0)
        return dist

    current_clean = pd.to_numeric(current_series, errors="coerce").dropna()
    baseline_clean = pd.to_numeric(baseline_series, errors="coerce").dropna()

    if len(current_clean) == 0 or len(baseline_clean) == 0:
        return 0.0

    # Combine to get common bins
    combined = np.concatenate([current_clean.values, baseline_clean.values])
    bins = np.linspace(combined.min(), combined.max(), buckets + 1)

    current_dist = _get_distribution(current_clean, bins)
    baseline_dist = _get_distribution(baseline_clean, bins)

    psi = np.sum((current_dist - baseline_dist) * np.log(current_dist / baseline_dist))
    return float(psi)


def detect_drift(
    current_df: pd.DataFrame,
    baseline_profiles: List[dict],
    column_renames: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Run drift detection across all columns."""
    column_renames = column_renames or {}
    baseline_map = {p["column_name"]: p for p in baseline_profiles}

    drift_results: Dict[str, Any] = {
        "column_renames": column_renames,
        "columns_with_drift": [],
        "details": {},
    }

    for col in current_df.columns:
        # Map current column to baseline column if renamed
        baseline_col = column_renames.get(col, col)

        if baseline_col not in baseline_map:
            # New column - no baseline to compare
            drift_results["details"][col] = {
                "drift": False,
                "reason": "New column, no baseline",
            }
            continue

        baseline_profile = baseline_map[baseline_col]
        current_profile = None

        # Build a quick current profile
        from app.ml.profiler import profile_column
        current_profile = profile_column(current_df[col], col)

        details: Dict[str, Any] = {
            "current_dtype": current_profile.get("dtype"),
            "baseline_dtype": baseline_profile.get("dtype"),
            "current_null_rate": current_profile.get("null_rate", 0),
            "baseline_null_rate": baseline_profile.get("null_rate", 0),
        }

        drift_detected = False
        reasons = []

        # 1. Type change
        if current_profile.get("dtype") != baseline_profile.get("dtype"):
            drift_detected = True
            reasons.append(f"Type changed from {baseline_profile.get('dtype')} to {current_profile.get('dtype')}")

        # 2. Null spike
        if detect_null_spike(
            current_profile.get("null_rate", 0),
            baseline_profile.get("null_rate", 0),
        ):
            drift_detected = True
            reasons.append(
                f"Null rate spiked from {baseline_profile.get('null_rate', 0)} to {current_profile.get('null_rate', 0)}"
            )

        # 3. Distribution shift (KS test for numerics)
        if current_profile.get("dtype") in ("integer", "float") and baseline_profile.get("dtype") in ("integer", "float"):
            baseline_sample = baseline_profile.get("numeric_sample") or []
            if len(baseline_sample) >= 10:
                drifted, p_value, error = ks_test_distribution(
                    current_df[col], pd.Series(baseline_sample), alpha=0.05
                )
                details["ks_p_value"] = p_value if not error else None
                if drifted:
                    drift_detected = True
                    reasons.append(f"Distribution shift detected (KS p={p_value:.4f})")

        details["drift"] = drift_detected
        details["reasons"] = reasons

        if drift_detected:
            drift_results["columns_with_drift"].append(col)

        drift_results["details"][col] = details

    return drift_results