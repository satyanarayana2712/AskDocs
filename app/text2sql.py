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
        extras = []
        if col.get("min_val") is not None and col.get("max_val") is not None:
            extras.append(f"range=[{col['min_val']}..{col['max_val']}]")
        if col.get("sample_values"):
            samples = ", ".join(repr(s) for s in col["sample_values"][:3])
            extras.append(f"samples=[{samples}]")
        extra_str = f", {', '.join(extras)}" if extras else ""
        column_descriptions.append(
            f"- {col_name} ({dtype}): {desc} | quality_score={quality_score}, null_rate={null_rate}{extra_str}"
        )

    columns_str = "\n".join(column_descriptions)

    sample_str = ""
    if sample_rows:
        sample_str = "\n\nSample rows:\n"
        for row in sample_rows[:3]:
            sample_str += f"  {row}\n"

    prompt = f"""You are a PostgreSQL expert. Generate a safe, read-only SQL query for the user's question.

Table: "{table_name}"

Columns:
{columns_str}
{sample_str}

Rules:
1. Only generate PostgreSQL SELECT statements.
2. Only use columns and the table listed above.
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
    timeout: int = None,
) -> str:
    """Send a prompt to local Ollama and return the response text."""
    try:
        import ollama
    except ImportError:
        logger.error("ollama package not installed")
        raise

    model = model or settings.OLLAMA_MODEL
    base_url = base_url or settings.OLLAMA_BASE_URL
    timeout = timeout or settings.OLLAMA_TIMEOUT

    try:
        client = ollama.Client(host=base_url, timeout=timeout)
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


def query_gemini(
    prompt: str,
    model: str = None,
    api_key: str = None,
    timeout: int = None,
) -> str:
    """Send a prompt to the Gemini API (google-genai Interactions API)."""
    api_key = api_key or settings.GEMINI_API_KEY
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not configured")

    try:
        from google import genai
    except ImportError:
        logger.error("google-genai package not installed")
        raise

    model_candidates = [model] if model else settings.gemini_model_chain
    timeout_sec = timeout or settings.GEMINI_TIMEOUT

    client = genai.Client(
        api_key=api_key,
        http_options={
            "timeout": int(timeout_sec * 1000),
            "retry_options": {"attempts": 1},
        },
    )

    last_error: Optional[Exception] = None
    for candidate_model in model_candidates:
        try:
            interaction = client.interactions.create(
                model=candidate_model,
                input=prompt,
                store=False,
                timeout=float(timeout_sec),
            )
            text = (interaction.output_text or "").strip()
            if text:
                logger.info("Gemini responded using model=%s", candidate_model)
                return text
        except Exception as e:
            last_error = e
            logger.warning("Gemini model '%s' failed: %s", candidate_model, e)

    if last_error is not None:
        logger.error("All Gemini models failed: %s", last_error)
        raise last_error
    return ""


def _get_llm_provider_order() -> List[str]:
    """Return ordered list of LLM providers to try based on runtime environment."""
    explicit = settings.LLM_PROVIDER.strip().lower()
    if explicit == "ollama":
        return ["ollama"]
    if explicit == "gemini":
        return ["gemini"] if settings.GEMINI_API_KEY else []

    # Auto mode: cloud -> Gemini; localhost -> Ollama (with optional Gemini fallback)
    if settings.active_llm_provider == "gemini":
        return ["gemini"] if settings.GEMINI_API_KEY else []

    providers = ["ollama"]
    if settings.GEMINI_API_KEY:
        providers.append("gemini")
    return providers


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


def _match_column(target: str, columns: List[str], preferred: Optional[List[str]] = None) -> Optional[str]:
    """Find best matching column name for a target token."""
    target = target.lower().strip()
    candidates = preferred if preferred else columns
    # Exact match first
    for c in candidates:
        if c.lower() == target:
            return c
    # Substring match
    for c in candidates:
        if target in c.lower() or c.lower() in target:
            return c
    # Fallback to all columns if preferred didn't match
    if preferred:
        return _match_column(target, columns, preferred=None)
    return None


def deterministic_sql_fallback(
    question: str,
    table_name: str,
    columns: List[str],
    columns_meta: Optional[List[Dict[str, Any]]] = None,
) -> Optional[str]:
    """Deterministic template-based SQL generation as fallback for any schema.

    Returns SQL string or None if no template matches.
    """
    question_lower = question.lower().strip()
    numeric_cols = [
        c["column_name"]
        for c in (columns_meta or [])
        if c.get("dtype") in ("integer", "float")
    ]
    string_cols = [
        c["column_name"]
        for c in (columns_meta or [])
        if c.get("dtype") == "string"
    ]

    # "how many rows" / "total rows"
    if re.search(r"\b(how many|total|count)\s+(rows|records|entries|items)\b", question_lower):
        return f'SELECT COUNT(*) AS total_rows FROM "{table_name}";'

    # "unique X" / "distinct X"
    distinct_match = re.search(r"(?:unique|distinct)\s+(\w+)", question_lower)
    if distinct_match:
        matched = _match_column(distinct_match.group(1), columns)
        if matched:
            return f'SELECT DISTINCT "{matched}" FROM "{table_name}" LIMIT 100;'

    # "total X", "sum of X"
    agg_match = re.search(r"(?:total|sum of|sum)\s+(\w+)", question_lower)
    if agg_match:
        matched = _match_column(agg_match.group(1), columns, preferred=numeric_cols or None)
        if matched:
            return f'SELECT SUM("{matched}") AS total_{matched.lower()} FROM "{table_name}";'

    # "average X", "avg X", "mean X"
    avg_match = re.search(r"(?:average|avg of|avg|mean of|mean)\s+(\w+)", question_lower)
    if avg_match:
        matched = _match_column(avg_match.group(1), columns, preferred=numeric_cols or None)
        if matched:
            return f'SELECT AVG("{matched}") AS average_{matched.lower()} FROM "{table_name}";'

    # "count of X" / "count X"
    count_match = re.search(r"(?:count of|count)\s+(\w+)", question_lower)
    if count_match:
        matched = _match_column(count_match.group(1), columns)
        if matched:
            return f'SELECT COUNT("{matched}") AS count_{matched.lower()} FROM "{table_name}";'

    # "max X" / "highest X"
    max_match = re.search(r"(?:maximum|max of|max|highest)\s+(\w+)", question_lower)
    if max_match:
        matched = _match_column(max_match.group(1), columns, preferred=numeric_cols or None)
        if matched:
            return f'SELECT MAX("{matched}") AS max_{matched.lower()} FROM "{table_name}";'

    # "min X" / "lowest X"
    min_match = re.search(r"(?:minimum|min of|min|lowest)\s+(\w+)", question_lower)
    if min_match:
        matched = _match_column(min_match.group(1), columns, preferred=numeric_cols or None)
        if matched:
            return f'SELECT MIN("{matched}") AS min_{matched.lower()} FROM "{table_name}";'

    # "top N X"
    top_match = re.search(r"top\s+(\d+)\s+(\w+)", question_lower)
    if top_match:
        n = top_match.group(1)
        order_col = _match_column(top_match.group(2), columns, preferred=numeric_cols or None)
        if not order_col and numeric_cols:
            order_col = numeric_cols[0]
        if order_col:
            group_col = string_cols[0] if string_cols else None
            if group_col and group_col != order_col:
                return (
                    f'SELECT "{group_col}", SUM("{order_col}") AS total '
                    f'FROM "{table_name}" GROUP BY "{group_col}" ORDER BY total DESC LIMIT {n};'
                )
            return f'SELECT * FROM "{table_name}" ORDER BY "{order_col}" DESC LIMIT {n};'

    # "by X" / "per X" / "for each X"
    group_match = re.search(r"(?:by|per|for each)\s+(\w+)", question_lower)
    if group_match:
        group_col = _match_column(group_match.group(1), columns)
        if group_col:
            agg_col = next((c for c in numeric_cols if c != group_col and c.lower() in question_lower), None)
            if not agg_col:
                agg_col = next((c for c in numeric_cols if c != group_col), None)
            if agg_col:
                return (
                    f'SELECT "{group_col}", SUM("{agg_col}") AS total_{agg_col.lower()} '
                    f'FROM "{table_name}" GROUP BY "{group_col}" LIMIT 100;'
                )
            return f'SELECT "{group_col}", COUNT(*) AS count FROM "{table_name}" GROUP BY "{group_col}" LIMIT 100;'

    # Simple "show all" / "list all"
    if any(phrase in question_lower for phrase in ["show all", "list all", "select all", "everything"]):
        return f'SELECT * FROM "{table_name}" LIMIT 100;'

    return None


def generate_sql_with_meta(
    question: str,
    table_name: str,
    columns: List[Dict[str, Any]],
    use_llm: bool = True,
) -> Tuple[str, bool, str, Optional[str]]:
    """Generate SQL and return (sql, used_llm, provider_used, fallback_reason)."""
    column_names = [c["column_name"] for c in columns]
    errors: List[str] = []

    if use_llm:
        prompt = build_catalog_prompt(table_name, columns)
        prompt = prompt.replace("{question}", question)
        providers = _get_llm_provider_order()
        if not providers:
            errors.append("No LLM provider configured (set GEMINI_API_KEY in cloud or run Ollama locally)")

        for provider in providers:
            try:
                if provider == "ollama":
                    response = query_ollama(prompt)
                elif provider == "gemini":
                    response = query_gemini(prompt)
                else:
                    continue

                sql = extract_sql_from_response(response)
                if sql and sql.upper().strip().startswith(("SELECT", "WITH")):
                    logger.info("Generated SQL using provider=%s", provider)
                    return sql, True, provider, None
                errors.append(f"{provider}: returned non-SELECT output")
            except Exception as e:
                msg = f"{provider}: {type(e).__name__}: {str(e)[:200]}"
                errors.append(msg)
                logger.warning("LLM provider '%s' failed, trying next fallback: %s", provider, e)

    reason = "; ".join(errors) if errors else None

    # Deterministic fallback
    sql = deterministic_sql_fallback(question, table_name, column_names, columns_meta=columns)
    if sql:
        return sql, False, "fallback", reason

    # Last resort: select all
    return f'SELECT * FROM "{table_name}" LIMIT 100;', False, "fallback", reason


def generate_sql(
    question: str,
    table_name: str,
    columns: List[Dict[str, Any]],
    use_llm: bool = True,
) -> Tuple[str, bool]:
    """Generate SQL from a natural language question.

    Automatically uses local Ollama on localhost and Gemini API in cloud deployments
    (or whichever is configured via LLM_PROVIDER).

    Returns (sql, used_llm).
    """
    sql, used_llm, _, _ = generate_sql_with_meta(
        question=question,
        table_name=table_name,
        columns=columns,
        use_llm=use_llm,
    )
    return sql, used_llm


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

    # If query uses SELECT * or COUNT(*) without specific columns, evaluate all catalog columns
    effective_cols = [c for c in columns_used if c != "*" and c.lower() not in ("id", "_askdoc_row_id")]
    if not effective_cols or "*" in columns_used:
        scores = list(score_lookup.values())
    else:
        for col in effective_cols:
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