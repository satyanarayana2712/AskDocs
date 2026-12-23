"""SQL Guard - validates and sanitizes SQL before execution."""
import logging
import re
from typing import Any, Dict, List, Optional, Set, Tuple

import sqlglot
from sqlglot import exp

logger = logging.getLogger(__name__)


class SQLGuardError(Exception):
    """Raised when SQL fails guard validation."""
    pass


class SQLGuard:
    """Validates SQL statements for safety and correctness."""

    # Only SELECT statements are allowed
    ALLOWED_STATEMENTS = {"select"}

    # Forbidden keywords
    FORBIDDEN_KEYWORDS = {
        "insert", "update", "delete", "drop", "truncate", "alter",
        "create", "replace", "merge", "copy", "grant", "revoke",
        "execute", "exec", "call",
    }

    def __init__(self, allowed_tables: Set[str], allowed_columns: Optional[Dict[str, Set[str]]] = None):
        self.allowed_tables = {t.lower() for t in allowed_tables}
        self.allowed_columns = allowed_columns or {}
        # Normalize column names to lowercase
        self.allowed_columns = {
            t.lower(): {c.lower() for c in cols}
            for t, cols in self.allowed_columns.items()
        }

    def validate(self, sql: str) -> str:
        """Validate SQL and return a sanitized version.

        Raises SQLGuardError if validation fails.
        """
        if not sql or not sql.strip():
            raise SQLGuardError("Empty SQL statement")

        sql = sql.strip()

        # Remove trailing semicolons for parsing
        sql_clean = sql.rstrip(";").strip()

        # Parse with sqlglot
        try:
            parsed = sqlglot.parse_one(sql_clean, read="postgres")
        except Exception as e:
            raise SQLGuardError(f"Failed to parse SQL: {e}")

        if parsed is None:
            raise SQLGuardError("Failed to parse SQL: empty result")

        # Check statement type
        if not isinstance(parsed, exp.Select):
            raise SQLGuardError("Only SELECT statements are allowed")

        # Check for forbidden keywords in raw SQL
        sql_upper = sql_clean.upper()
        for keyword in self.FORBIDDEN_KEYWORDS:
            # Match whole words
            if re.search(rf"\b{keyword}\b", sql_upper):
                raise SQLGuardError(f"Forbidden keyword '{keyword}' detected in SQL")

        # Extract and validate tables
        tables = self._extract_tables(parsed)
        for table in tables:
            if table.lower() not in self.allowed_tables:
                raise SQLGuardError(f"Table '{table}' is not in the allowed schema")

        # Extract and validate columns
        columns = self._extract_columns(parsed)
        for table_col in columns:
            parts = table_col.split(".")
            if len(parts) == 2:
                table_name, col_name = parts[0].lower(), parts[1].lower()
                if table_name in self.allowed_columns:
                    if col_name not in self.allowed_columns[table_name]:
                        raise SQLGuardError(
                            f"Column '{col_name}' not found in table '{table_name}'"
                        )
            elif len(parts) == 1:
                col_name = parts[0].lower()
                # Check against all allowed columns
                all_columns = set()
                for cols in self.allowed_columns.values():
                    all_columns.update(cols)
                if col_name not in all_columns and col_name != "*":
                    raise SQLGuardError(f"Column '{col_name}' is not in the allowed schema")

        # Ensure LIMIT is present (add if missing)
        sql_with_limit = self._ensure_limit(parsed)

        return sql_with_limit

    def _extract_tables(self, parsed: exp.Expression) -> Set[str]:
        """Extract table names from a parsed SQL statement."""
        tables = set()
        for table in parsed.find_all(exp.Table):
            name = table.name
            if name:
                tables.add(name)
        return tables

    def _extract_columns(self, parsed: exp.Expression) -> Set[str]:
        """Extract column references from a parsed SQL statement."""
        columns = set()
        for col in parsed.find_all(exp.Column):
            table = col.table
            name = col.name
            if table and name:
                columns.add(f"{table}.{name}")
            elif name:
                columns.add(name)
        return columns

    def _ensure_limit(self, parsed: exp.Select) -> str:
        """Ensure the query has a LIMIT clause."""
        # Check if LIMIT already exists
        has_limit = any(isinstance(node, exp.Limit) for node in parsed.walk())

        if not has_limit:
            parsed = parsed.limit(100)

        return parsed.sql(dialect="postgres")

    def get_columns_used(self, sql: str) -> List[str]:
        """Extract the list of columns used in a SQL query."""
        try:
            parsed = sqlglot.parse_one(sql, read="postgres")
            columns = self._extract_columns(parsed)
            # Clean up column names (remove table prefix for display)
            clean_columns = []
            for col in columns:
                if "." in col:
                    clean_columns.append(col.split(".")[-1])
                else:
                    clean_columns.append(col)
            return sorted(set(clean_columns))
        except Exception:
            return []


# Convenience function for quick validation
def validate_sql(
    sql: str,
    allowed_tables: Set[str],
    allowed_columns: Optional[Dict[str, Set[str]]] = None,
) -> Tuple[str, List[str]]:
    """Validate SQL and return (sanitized_sql, columns_used).

    Raises SQLGuardError on failure.
    """
    guard = SQLGuard(allowed_tables, allowed_columns)
    sanitized = guard.validate(sql)
    columns_used = guard.get_columns_used(sanitized)
    return sanitized, columns_used