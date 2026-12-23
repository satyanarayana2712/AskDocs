"""Pytest configuration and shared fixtures."""
import pytest


@pytest.fixture
def sample_sales_df():
    """Sample clean sales data for testing."""
    import pandas as pd

    return pd.DataFrame(
        {
            "date": [
                "2024-01-01",
                "2024-01-02",
                "2024-01-03",
                "2024-01-04",
                "2024-01-05",
            ],
            "product": ["Widget A", "Widget B", "Widget C", "Widget A", "Widget B"],
            "region": ["North", "South", "East", "West", "North"],
            "sales": ["1200.50", "850.00", "2100.75", "950.00", "1300.25"],
            "quantity": ["5", "3", "8", "4", "6"],
            "customer_name": ["Alice Smith", "Bob Jones", "Carol White", "David Brown", "Eve Davis"],
        }
    )


@pytest.fixture
def sample_column_profiles():
    """Sample column profiles for testing."""
    return {
        "date": {"dtype": "date", "null_rate": 0.0},
        "product": {"dtype": "string", "null_rate": 0.0},
        "region": {"dtype": "string", "null_rate": 0.0},
        "sales": {"dtype": "float", "null_rate": 0.0},
        "quantity": {"dtype": "integer", "null_rate": 0.0},
        "customer_name": {"dtype": "string", "null_rate": 0.0},
    }
