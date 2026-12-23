"""Tests for the SQL Guard module."""
import pytest

from app.ml.sql_guard import SQLGuard, SQLGuardError, validate_sql


def test_validate_select_only():
    """Only SELECT statements should be allowed."""
    guard = SQLGuard(allowed_tables={"sales"}, allowed_columns={"sales": {"id", "product", "sales"}})
    sql, _ = validate_sql("SELECT id, product FROM sales", {"sales"}, {"sales": {"id", "product", "sales"}})
    assert sql.upper().startswith("SELECT")


def test_validate_insert_rejected():
    """INSERT statements should be rejected."""
    guard = SQLGuard(allowed_tables={"sales"}, allowed_columns={"sales": {"id"}})
    with pytest.raises(SQLGuardError):
        guard.validate("INSERT INTO sales (id) VALUES (1)")


def test_validate_update_rejected():
    """UPDATE statements should be rejected."""
    guard = SQLGuard(allowed_tables={"sales"}, allowed_columns={"sales": {"id"}})
    with pytest.raises(SQLGuardError):
        guard.validate("UPDATE sales SET id = 1")


def test_validate_delete_rejected():
    """DELETE statements should be rejected."""
    guard = SQLGuard(allowed_tables={"sales"}, allowed_columns={"sales": {"id"}})
    with pytest.raises(SQLGuardError):
        guard.validate("DELETE FROM sales")


def test_validate_drop_rejected():
    """DROP statements should be rejected."""
    guard = SQLGuard(allowed_tables={"sales"}, allowed_columns={"sales": {"id"}})
    with pytest.raises(SQLGuardError):
        guard.validate("DROP TABLE sales")


def test_validate_truncate_rejected():
    """TRUNCATE statements should be rejected."""
    guard = SQLGuard(allowed_tables={"sales"}, allowed_columns={"sales": {"id"}})
    with pytest.raises(SQLGuardError):
        guard.validate("TRUNCATE TABLE sales")


def test_validate_alter_rejected():
    """ALTER statements should be rejected."""
    guard = SQLGuard(allowed_tables={"sales"}, allowed_columns={"sales": {"id"}})
    with pytest.raises(SQLGuardError):
        guard.validate("ALTER TABLE sales ADD COLUMN x INT")


def test_validate_forbidden_table():
    """Tables not in allowed list should be rejected."""
    guard = SQLGuard(allowed_tables={"sales"}, allowed_columns={"sales": {"id"}})
    with pytest.raises(SQLGuardError):
        guard.validate("SELECT * FROM secret_table")


def test_validate_forbidden_column():
    """Columns not in allowed list should be rejected."""
    guard = SQLGuard(allowed_tables={"sales"}, allowed_columns={"sales": {"id", "product"}})
    with pytest.raises(SQLGuardError):
        guard.validate("SELECT secret_col FROM sales")


def test_validate_limit_added():
    """LIMIT should be added if missing."""
    guard = SQLGuard(allowed_tables={"sales"}, allowed_columns={"sales": {"id", "product"}})
    sql = guard.validate("SELECT id, product FROM sales")
    assert "LIMIT" in sql.upper()


def test_validate_empty_sql():
    """Empty SQL should raise an error."""
    guard = SQLGuard(allowed_tables={"sales"}, allowed_columns={"sales": {"id"}})
    with pytest.raises(SQLGuardError):
        guard.validate("")


def test_validate_invalid_sql():
    """Invalid SQL syntax should raise an error."""
    guard = SQLGuard(allowed_tables={"sales"}, allowed_columns={"sales": {"id"}})
    with pytest.raises(SQLGuardError):
        guard.validate("SELECT * FROM")


def test_get_columns_used():
    """Columns used in a query should be extracted correctly."""
    guard = SQLGuard(allowed_tables={"sales"}, allowed_columns={"sales": {"id", "product", "sales_amount"}})
    cols = guard.get_columns_used("SELECT id, product FROM sales")
    assert "id" in cols
    assert "product" in cols


def test_validate_sql_convenience_function():
    """The validate_sql convenience function should work."""
    sql, columns = validate_sql(
        "SELECT id FROM sales",
        allowed_tables={"sales"},
        allowed_columns={"sales": {"id", "product"}},
    )
    assert sql.upper().startswith("SELECT")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
