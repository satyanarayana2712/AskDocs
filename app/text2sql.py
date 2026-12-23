"""Text-to-SQL generation using Ollama (local LLM) with deterministic fallback."""
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from app.config import settings
from app.ml.sql_guard import SQLGuard, SQLGuardError, validate_sql

logger = logging.getLogger(__name__)


def build_catalog_prompt(
    table_name: str,
    columns: List[Dict[str, Any]],
    sample_rows: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Build a prompt for the LLM with column catalog context."""
    column_descriptions = []
    for col in columns:
        col_name = col["column_name"]
        dtype = col["dtype"]
        quality_score = col.get("quality_score", 100)
        null_rate = col.get("null_rate", 0)
        desc = col.get("description") or f"{dtype} column"
        column_descriptions.append(
            f"- {col_name} ({dtype}): {desc} | quality_score={quality_score}, null_rate={null_rate}"
        )

    columns_str = "\n".join(column_descriptions)

    sample_str = ""
    if sample_rows:
        sample_str = "\n\nSample rows:\n"
        for row in sample_rows[:3]:
            sample_str += f"  {row}\n"

    prompt = f"""You are a SQL expert. Generate a safe, read-only SQL query for the user's question.

Table: {table_name}

Columns:
{columns_str}
{sample_str}

Rules:
1. Only generate SELECT statements.
2. Only use columns and tables listed above.
3. Do NOT use INSERT, UPDATE, DELETE, DROP, or any DDL/DML.
4. Always include LIMIT if returning many rows.
5. Return ONLY the SQL query, no explanations, no markdown code blocks.

Question: {{question}}
SQL:"""

    return prompt


def query_ollama(
    prompt: str,
    model: str = None,
    base_url: str = None,
    timeout: int = 60,
) -> str:
    """Send a prompt to Ollama and return the response text."""
    try:
        import ollama
    except ImportError:
        logger.error("ollama package not installed")
        raise

    model = model or settings.OLLAMA_MODEL
    base_url = base_url or settings.OLLAMA_BASE_URL

    try:
        client = ollama.Client(host=base_url)
        response = client.generate(
            model=model,
            prompt=prompt,
            stream=False,
            options={
                "temperature": 0.1,
                "top_p": 0.9,
            },
        )
        return response.get("response", "").strip()
    except Exception as e:
        logger.error("Ollama request failed: %s", e)
        raise


def extract_sql_from_response(response: str) -> str:
    """Extract a clean SQL statement from LLM response."""
    # Remove markdown code blocks
    sql = re.sub(r"```sql\n?", "", response)
    sql = re.sub(r"```\n?", "", sql)

    # Remove common prefixes
    sql = re.sub(r"^(SQL:|Query:|Here is the SQL:)\s*", "", sql, flags=re.IGNORECASE)

    # Take the first statement (up to semicolon or end)
    sql = sql.strip()

    # Find first SELECT
    select_match = re.search(r"SELECT.*", sql, re.IGNORECASE | re.DOTALL)
    if select_match:
        sql = select_match.group(0)

    # Trim at semicolon
    if ";" in sql:
        sql = sql[: sql.index(";")]

    return sql.strip()


def deterministic_sql_fallback(
    question: str,
    table_name: str,
    columns: List[str],
) -> Optional[str]:
    """Deterministic template-based SQL generation as fallback.

    Returns SQL string or None if no template matches.
    """
    question_lower = question.lower().strip()
    columns_lower = [c.lower() for c in columns]

    # Map common words to columns
    col_map = {}
    for col in columns_lower:
        col_map[col] = col

    # --- Aggregation patterns ---
    # "total X", "sum of X"
    agg_match = re.search(r"(?:total|sum of|sum)\s+(\w+)", question_lower)
    if agg_match:
        target = agg_match.group(1)
        # Find matching column
        matched_col = None
        for col in columns_lower:
            if target in col or col in target:
                matched_col = col
                break
        if matched_col:
            # Find actual case-preserved column name
            actual_col = next(c for c in columns if c.lower() == matched_col)
            return f"SELECT SUM({actual_col}) AS total_{matched_col} FROM {table_name};"

    # "average X", "avg X"
    avg_match = re.search(r"(?:average|avg of|avg)\s+(\w+)", question_lower)
    if avg_match:
        target = avg_match.group(1)
        matched_col = None
        for col in columns_lower:
            if target in col or col in target:
                matched_col = col
                break
        if matched_col:
            actual_col = next(c for c in columns if c.lower() == matched_col)
            return f"SELECT AVG({actual_col}) AS average_{matched_col} FROM {table_name};"

    # "count of X" / "count X"
    count_match = re.search(r"(?:count of|count)\s+(\w+)", question_lower)
    if count_match:
        target = count_match.group(1)
        matched_col = None
        for col in columns_lower:
            if target in col or col in target:
                matched_col = col
                break
        if matched_col:
            actual_col = next(c for c in columns if c.lower() == matched_col)
            return f"SELECT COUNT({actual_col}) AS count_{matched_col} FROM {table_name};"

    # "max X" / "minimum X"
    max_match = re.search(r"(?:maximum|max of|max)\s+(\w+)", question_lower)
    if max_match:
        target = max_match.group(1)
        matched_col = None
        for col in columns_lower:
            if target in col or col in target:
                matched_col = col
                break
        if matched_col:
            actual_col = next(c for c in columns if c.lower() == matched_col)
            return f"SELECT MAX({actual_col}) AS max_{matched_col} FROM {table_name};"

    min_match = re.search(r"(?:minimum|min of|min)\s+(\w+)", question_lower)
    if min_match:
        target = min_match.group(1)
        matched_col = None
        for col in columns_lower:
            if target in col or col in target:
                matched_col = col
                break
        if matched_col:
            actual_col = next(c for c in columns if c.lower() == matched_col)
            return f"SELECT MIN({actual_col}) AS min_{matched_col} FROM {table_name};"

    # "top N X by Y" or "top N Y"
    top_match = re.search(r"top\s+(\d+)\s+(\w+)", question_lower)
    if top_match:
        n = top_match.group(1)
        target = top_match.group(2)
        # Find the column to order by
        order_col = None
        for col in columns_lower:
            if target in col or col in target:
                order_col = col
                break
        if order_col:
            actual_col = next(c for c in columns if c.lower() == order_col)
            # Select the name column if it exists, else the ordered column
            select_col = actual_col
            for col in columns_lower:
                if col in ("name", "product", "category", "region", "city"):
                    select_col = next(c for c in columns if c.lower() == col)
                    break
            return f"SELECT {select_col}, SUM({actual_col}) AS total FROM {table_name} GROUP BY {select_col} ORDER BY total DESC LIMIT {n};"

    # "group by X" patterns
    group_match = re.search(r"(?:by|per|for each)\s+(\w+)", question_lower)
    if group_match:
        target = group_match.group(1)
        group_col = None
        for col in columns_lower:
            if target in col or col in target:
                group_col = col
                break
        if group_col:
            actual_group = next(c for c in columns if c.lower() == group_col)
            # Find an aggregate column
            agg_col = None
            for col in columns_lower:
                if col != group_col and col in ("sales", "amount", "price", "revenue", "quantity"):
                    agg_col = col
                    break
            if agg_col:
                actual_agg = next(c for c in columns if c.lower() == agg_col)
                return f"SELECT {actual_group}, SUM({actual_agg}) AS total_{agg_col} FROM {table_name} GROUP BY {actual_group};"
            else:
                return f"SELECT {actual_group}, COUNT(*) AS count FROM {table_name} GROUP BY {actual_group};"

    # Simple "show all" / "list all"
    if any(phrase in question_lower for phrase in ["show all", "list all", "select all", "everything"]):
        return f"SELECT * FROM {table_name} LIMIT 100;"

    return None


def generate_sql(
    question: str,
    table_name: str,
    columns: List[Dict[str, Any]],
    use_llm: bool = True,
) -> Tuple[str, bool]:
    """Generate SQL from a natural language question.

    Returns (sql, used_llm).
    """
    column_names = [c["column_name"] for c in columns]

    # Try LLM first if enabled
    if use_llm:
        try:
            prompt = build_catalog_prompt(table_name, columns)
            prompt = prompt.replace("{question}", question)
            response = query_ollama(prompt)
            sql = extract_sql_from_response(response)

            # Basic validation: must start with SELECT
            if sql and sql.upper().strip().startswith("SELECT"):
                return sql, True
        except Exception as e:
            logger.warning("LLM generation failed, falling back: %s", e)

    # Deterministic fallback
    sql = deterministic_sql_fallback(question, table_name, column_names)
    if sql:
        return sql, False

    # Last resort: select all
    return f"SELECT * FROM {table_name} LIMIT 100;", False


def compute_trust_score(
    columns_used: List[str],
    column_catalog: List[Dict[str, Any]],
) -> Tuple[int, str, List[str]]:
    """Compute trust score as min of column quality scores.

    Returns (score, trust_level, warnings).
    """
    if not column_catalog:
        return 0, "low", ["No column quality data available"]

    # Build lookup by column name
    score_lookup = {c["column_name"].lower(): c.get("quality_score", 0) for c in column_catalog}

    scores = []
    warnings = []

    for col in columns_used:
        col_lower = col.lower()
        if col_lower in score_lookup:
            col_score = score_lookup[col_lower]
            scores.append(col_score)
            if col_score < 50:
                warnings.append(f"Column '{col}' has low quality score ({col_score})")
        else:
            warnings.append(f"Column '{col}' not found in quality catalog")

    if not scores:
        return 0, "low", ["No quality scores available for columns used"]

    trust_score = min(scores)

    if trust_score >= 80:
        trust_level = "high"
    elif trust_score >= 50:
        trust_level = "medium"
    else:
        trust_level = "low"

    return trust_score, trust_level, warnings