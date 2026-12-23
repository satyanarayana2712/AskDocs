"""Tests for the healer module."""
import pandas as pd
import pytest

from app.ml.healer import (
    clean_column_names,
    heal_dataframe,
    impute_nulls,
    parse_dates,
    parse_numbers,
    remove_duplicates,
)


def test_clean_column_names():
    """Column names should be lowercased, stripped, and spaces replaced with underscores."""
    result = clean_column_names([" First Name ", "Last-Name", "Customer ID", "Email Address"])
    assert result == ["first_name", "last_name", "customer_id", "email_address"]


def test_clean_column_names_special_chars():
    """Special characters should be replaced with underscores (duplicates collapsed)."""
    result = clean_column_names(["Col@#$", "A__B", "_leading", "trailing_"])
    assert result == ["col", "a_b", "leading", "trailing"]


def test_parse_dates():
    """Valid date strings should be parsed to datetime."""
    series = pd.Series(["2024-01-01", "2024-01-02", "bad-date"])
    parsed, repairs = parse_dates(series)
    assert pd.notna(parsed.iloc[0])
    assert pd.notna(parsed.iloc[1])
    assert pd.isna(parsed.iloc[2])


def test_parse_numbers():
    """Numeric strings with formatting should be parsed."""
    series = pd.Series(["1,000", "$50", "75%", "N/A"])
    parsed, repairs = parse_numbers(series)
    assert parsed.iloc[0] == 1000.0
    assert parsed.iloc[1] == 50.0
    assert parsed.iloc[2] == 75.0
    assert pd.isna(parsed.iloc[3])


def test_remove_duplicates():
    """Duplicate rows should be removed."""
    df = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})
    cleaned, removed = remove_duplicates(df)
    assert removed == 1
    assert len(cleaned) == 2


def test_impute_nulls_numeric():
    """Numeric nulls should be imputed with median."""
    df = pd.DataFrame({"sales": [10.0, None, 30.0, None, 50.0]})
    profiles = {"sales": {"dtype": "float"}}
    cleaned, repairs = impute_nulls(df, profiles)
    assert cleaned["sales"].isna().sum() == 0
    assert repairs["sales"] == 2


def test_impute_nulls_string():
    """String nulls should be imputed with mode."""
    df = pd.DataFrame({"name": ["Alice", None, "Bob", None]})
    profiles = {"name": {"dtype": "string"}}
    cleaned, repairs = impute_nulls(df, profiles)
    assert cleaned["name"].isna().sum() == 0


def test_heal_dataframe_full_pipeline():
    """Full healing pipeline should clean columns, parse, dedupe, and impute."""
    df = pd.DataFrame(
        {
            " First Name ": ["Alice", "Bob", None, "Alice"],
            "Sales": ["100", "N/A", "300", "100"],
            "Date": ["2024-01-01", "bad-date", "2024-01-03", "2024-01-01"],
        }
    )
    profiles = {
        "first_name": {"dtype": "string"},
        "sales": {"dtype": "float"},
        "date": {"dtype": "date"},
    }
    cleaned, log = heal_dataframe(df, profiles)
    assert "first_name" in cleaned.columns
    assert "sales" in cleaned.columns
    assert "date" in cleaned.columns
    assert cleaned["sales"].isna().sum() == 0
    assert cleaned["first_name"].isna().sum() == 0
    assert log["duplicates_removed"] >= 0


def test_heal_dataframe_column_name_cleaning():
    """Column names should be cleaned during healing."""
    df = pd.DataFrame({" Customer ID ": [1, 2, 3]})
    profiles = {"customer_id": {"dtype": "integer"}}
    cleaned, log = heal_dataframe(df, profiles)
    assert "customer_id" in cleaned.columns
    assert log["column_name_cleaning"]["original"] == [" Customer ID "]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
