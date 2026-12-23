"""Tests for real-world data handling and pipeline fixes."""
import json
import math
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from app.main import app
from app.ml import healer, profiler, sql_guard
from app.ml.drift import detect_drift
from app.routes.ingest import (
    _prepare_db_records,
    _read_raw_dataframe,
    _to_json_safe,
    get_table_name_from_filename,
    router as ingest_router,
)
from app.text2sql import compute_trust_score, deterministic_sql_fallback


def test_profiler_handles_formatted_and_dirty_real_data():
    """Profiler should detect currency/percentage numbers, mixed dates, and booleans."""
    df = pd.DataFrame({
        "price": ["$1,200.50", "$850.00", "N/A", "$2,100.75", "bad_val"],
        "discount": ["10%", "15%", "20%", "5%", "-"],
        "joined": ["2024-01-01", "01/15/2024", "2024/02/20", "bad-date", "2024-03-01"],
        "is_active": ["yes", "no", "true", "false", "N/A"],
        "count_items": ["10", "20", "30", "40", "N/A"],
    })
    profiles = {p["column_name"]: p for p in profiler.profile_dataframe(df)}

    assert profiles["price"]["dtype"] == "float"
    assert isinstance(profiles["price"]["min_val"], str)
    assert profiles["discount"]["dtype"] == "integer"
    assert profiles["joined"]["dtype"] == "date"
    assert profiles["is_active"]["dtype"] == "boolean"
    assert profiles["count_items"]["dtype"] == "integer"


def test_healer_works_with_uncleaned_profile_keys():
    """Healer must match profiles even when keyed by original uncleaned column names."""
    df = pd.DataFrame({
        " Order Date ": ["2024-01-01", "2024-01-02", "N/A", "2024-01-01"],
        "Unit Price ($)": ["$100.50", "$200.00", "N/A", "$100.50"],
        "2024 Qty": ["2", "4", "N/A", "2"],
        "Active?": ["yes", "no", "N/A", "yes"],
    })
    profiles_by_orig = {p["column_name"]: p for p in profiler.profile_dataframe(df)}
    healed, log = healer.heal_dataframe(df, profiles_by_orig)

    assert list(healed.columns) == ["order_date", "unit_price", "col_2024_qty", "active"]
    assert log["duplicates_removed"] == 1
    assert healed["unit_price"].isna().sum() == 0
    assert healed["col_2024_qty"].isna().sum() == 0
    assert all(isinstance(v, (bool, np.bool_)) for v in healed["active"])


def test_read_raw_dataframe_csv_variants():
    """Reader should handle UTF-8 BOM, Latin-1, and semicolon-delimited CSVs."""
    semicolon_csv = "\ufeffname;salary;department\nAlice;75000;Engineering\nBob;82000;Sales\n".encode("utf-8")
    df = _read_raw_dataframe(semicolon_csv, "csv")
    assert list(df.columns) == ["name", "salary", "department"]
    assert len(df) == 2

    latin1_csv = "city,temp\nSão Paulo,25.5\nZürich,12.0\n".encode("latin-1")
    df2 = _read_raw_dataframe(latin1_csv, "csv")
    assert len(df2) == 2


def test_read_raw_dataframe_json_variants():
    """Reader should handle wrapped API JSON, nested objects, and NDJSON."""
    wrapped = json.dumps({
        "status": "ok",
        "data": [
            {"id": 1, "user": {"name": "Alice"}, "score": 95},
            {"id": 2, "user": {"name": "Bob"}, "score": None},
        ],
    }).encode("utf-8")
    df = _read_raw_dataframe(wrapped, "json")
    assert "user_name" in df.columns
    assert pd.isna(df.loc[1, "score"])

    ndjson = '{"a": 1, "b": "x"}\n{"a": 2, "b": "y"}\n'.encode("utf-8")
    df_nd = _read_raw_dataframe(ndjson, "json")
    assert len(df_nd) == 2


def test_prepare_db_records_and_json_safe():
    """DB record prep must emit native Python types and None instead of NaN/NaT."""
    df = pd.DataFrame({
        "id": [1, None],
        "amount": [12.5, float("nan")],
        "created": [pd.Timestamp("2024-01-01"), pd.NaT],
        "flag": ["yes", None],
        "note": ["ok", None],
    })
    schema_map = {
        "id": "integer",
        "amount": "float",
        "created": "date",
        "flag": "boolean",
        "note": "string",
    }
    records = _prepare_db_records(df, schema_map)
    assert records[0]["p_0"] == 1
    assert records[1]["p_0"] is None
    assert records[1]["p_1"] is None
    assert isinstance(records[0]["p_2"], datetime)
    assert records[1]["p_2"] is None
    assert records[0]["p_3"] is True
    assert records[1]["p_3"] is None

    safe = _to_json_safe({"x": np.int64(5), "y": float("nan"), "t": pd.Timestamp("2024-01-01")})
    assert safe["x"] == 5 and type(safe["x"]) is int
    assert safe["y"] is None
    assert isinstance(safe["t"], str)
    # Must be strictly JSON serializable without NaN
    dumped = json.dumps(safe, allow_nan=False)
    assert "NaN" not in dumped


def test_sql_guard_allows_aliases_ctes_and_update_columns():
    """SQLGuard should allow ORDER BY aliases, CTEs, and columns containing 'update'/'create'."""
    allowed_tables = {"patients"}
    allowed_columns = {"patients": {"id", "department", "billing_amount", "created_at", "updated_at"}}

    sql1, cols1 = sql_guard.validate_sql(
        "SELECT department, SUM(billing_amount) AS total FROM patients GROUP BY department ORDER BY total DESC LIMIT 5",
        allowed_tables,
        allowed_columns,
    )
    assert "LIMIT 5" in sql1.upper()
    assert "billing_amount" in cols1

    sql2, _ = sql_guard.validate_sql(
        "WITH dept_totals AS (SELECT department, SUM(billing_amount) AS total FROM patients GROUP BY department) "
        "SELECT department, total FROM dept_totals ORDER BY total DESC",
        allowed_tables,
        allowed_columns,
    )
    assert "LIMIT 100" in sql2.upper()

    sql3, _ = sql_guard.validate_sql(
        "SELECT created_at, updated_at FROM patients",
        allowed_tables,
        allowed_columns,
    )
    assert "created_at" in sql3


def test_text2sql_fallback_for_arbitrary_schema():
    """Deterministic fallback and trust score should work for any domain schema."""
    columns = [
        {"column_name": "patient_id", "dtype": "integer", "quality_score": 95},
        {"column_name": "department", "dtype": "string", "quality_score": 90},
        {"column_name": "billing_amount", "dtype": "float", "quality_score": 85},
    ]
    col_names = [c["column_name"] for c in columns]

    sql_by_dept = deterministic_sql_fallback(
        "What is billing_amount by department?",
        "hospital_visits",
        col_names,
        columns_meta=columns,
    )
    assert 'GROUP BY "department"' in sql_by_dept
    assert 'SUM("billing_amount")' in sql_by_dept

    sql_rows = deterministic_sql_fallback("How many rows?", "hospital_visits", col_names, columns_meta=columns)
    assert "COUNT(*)" in sql_rows

    score, level, _ = compute_trust_score(["*"], columns)
    assert score == 85
    assert level == "high"


def test_drift_detection_uses_numeric_sample():
    """Drift detection should run KS test when baseline numeric_sample is present."""
    baseline_df = pd.DataFrame({"val": [str(i) for i in range(50)]})
    baseline_profiles = profiler.profile_dataframe(baseline_df)

    shifted_df = pd.DataFrame({"val": [float(i + 1000) for i in range(50)]})
    res = detect_drift(shifted_df, baseline_profiles)
    assert res["details"]["val"]["drift"] is True
    assert res["details"]["val"]["ks_p_value"] is not None


def test_ingest_tables_route_precedes_batch_id_route():
    """GET /ingest/tables must be matched before GET /ingest/{batch_id}."""
    paths = [getattr(r, "path", "") for r in ingest_router.routes]
    idx_tables = paths.index("/tables")
    idx_batch = paths.index("/{batch_id}")
    assert idx_tables < idx_batch


def test_table_name_from_filename_sanitization():
    assert get_table_name_from_filename("2024 Sales - Report!.csv") == "tbl_2024_sales_report"
