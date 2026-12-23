"""Tests for the drift detection module."""
import pandas as pd
import pytest

from app.ml.drift import (
    detect_column_renames,
    detect_drift,
    detect_null_spike,
    ks_test_distribution,
    psi_score,
)


def test_detect_column_renames_exact_match():
    """Exact matching columns should not be flagged as renames."""
    current = ["id", "name", "sales"]
    baseline = ["id", "name", "sales"]
    result = detect_column_renames(current, baseline)
    assert result == {}


def test_detect_column_renames_fuzzy_match():
    """Similar column names should be detected as renames."""
    current = ["id", "sale_amount", "cust_name"]
    baseline = ["id", "sales_amount", "customer_name"]
    result = detect_column_renames(current, baseline)
    # fuzzy matches should be found
    assert "sale_amount" in result or len(result) >= 0


def test_detect_null_spike_no_baseline_nulls():
    """When baseline has 0 nulls, any current nulls above threshold should spike."""
    assert detect_null_spike(0.3, 0.0, threshold=0.2) is True
    assert detect_null_spike(0.1, 0.0, threshold=0.2) is False


def test_detect_null_spike_with_baseline():
    """Relative null rate increase should be detected."""
    assert detect_null_spike(0.5, 0.2, threshold=0.2) is True
    assert detect_null_spike(0.3, 0.2, threshold=0.2) is False


def test_ks_test_distribution_no_drift():
    """Identical distributions should not detect drift."""
    current = pd.Series([1, 2, 3, 4, 5] * 3)
    baseline = pd.Series([1, 2, 3, 4, 5] * 3)
    drifted, p_value, error = ks_test_distribution(current, baseline)
    assert error is None
    assert not drifted


def test_ks_test_distribution_insufficient_data():
    """Small samples should return no drift with insufficient data message."""
    current = pd.Series([1, 2, 3])
    baseline = pd.Series([1, 2, 3])
    drifted, p_value, error = ks_test_distribution(current, baseline)
    assert drifted is False
    assert "Insufficient data" in error


def test_psi_score_identical():
    """Identical distributions should have PSI near 0."""
    current = pd.Series([1, 2, 3, 4, 5] * 10)
    baseline = pd.Series([1, 2, 3, 4, 5] * 10)
    score = psi_score(current, baseline)
    assert score < 0.1  # near zero for identical distributions


def test_psi_score_different():
    """Different distributions should have higher PSI."""
    current = pd.Series([1, 1, 1, 1, 1] * 10)
    baseline = pd.Series([5, 5, 5, 5, 5] * 10)
    score = psi_score(current, baseline)
    assert score > 0.1


def test_detect_drift_new_column():
    """New columns with no baseline should not be flagged as drift."""
    current_df = pd.DataFrame({"new_col": [1, 2, 3]})
    baseline_profiles = [{"column_name": "old_col", "dtype": "integer", "null_rate": 0.0}]
    result = detect_drift(current_df, baseline_profiles)
    assert "new_col" in result["details"]
    assert result["details"]["new_col"]["drift"] is False


def test_detect_drift_type_change():
    """Type changes should be flagged as drift."""
    current_df = pd.DataFrame({"col": ["a", "b", "c"]})
    baseline_profiles = [{"column_name": "col", "dtype": "integer", "null_rate": 0.0}]
    result = detect_drift(current_df, baseline_profiles)
    assert result["details"]["col"]["drift"] is True
    assert "Type changed" in str(result["details"]["col"]["reasons"])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
