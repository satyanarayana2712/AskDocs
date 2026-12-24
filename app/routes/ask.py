"""Ask route - handles text-to-SQL queries."""
import asyncio
import decimal
import logging
import math
import uuid
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import AsyncSessionLocal, get_db
from app.schemas import QuestionRequest, QueryResponse
from app.ml import sql_guard
from app.text2sql import generate_sql_with_meta, compute_trust_score

logger = logging.getLogger(__name__)

router = APIRouter()


def _serialize_cell(value: Any) -> Any:
    """Convert database cell values into JSON-serializable Python primitives."""
    if value is None:
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, decimal.Decimal):
        f = float(value)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(value, float):
        return None if (math.isnan(value) or math.isinf(value)) else value
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="replace")
    return value


@router.post("", response_model=QueryResponse)
async def ask_question(
    request: QuestionRequest,
    session: AsyncSession = Depends(get_db),
):
    """Ask a natural language question about the data.

    Pipeline:
    1. Get column catalog for the table (latest batch)
    2. Generate SQL (Ollama LLM with deterministic fallback)
    3. Validate SQL with sqlglot guard
    4. Execute on read-only transaction with timeout
    5. Compute trust score from column quality
    6. Return results
    """
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    # Determine table name
    table_name = request.table_name
    if not table_name:
        result = await session.execute(
            text("SELECT table_name FROM ingest_batches ORDER BY id DESC LIMIT 1")
        )
        row = result.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="No ingested tables found")
        table_name = row[0]

    # Step 1: Get latest column catalog for this table
    result = await session.execute(
        text("""
            SELECT column_name, dtype, description, null_rate, min_val, max_val,
                   sample_values, quality_score, quality_reasons
            FROM column_catalog
            WHERE table_name = :t
              AND batch_id = (
                  SELECT MAX(batch_id) FROM column_catalog WHERE table_name = :t
              )
            ORDER BY id
        """),
        {"t": table_name},
    )
    columns = [dict(row._mapping) for row in result.fetchall()]
    if not columns:
        raise HTTPException(status_code=404, detail=f"Table '{table_name}' not found")

    # End the catalog read transaction before calling an external LLM
    await session.commit()

    # Step 2: Generate SQL in a worker thread with a hard cap so /ask never hangs
    llm_call_timeout = max(settings.GEMINI_TIMEOUT, settings.OLLAMA_TIMEOUT if not settings.is_cloud_environment else settings.GEMINI_TIMEOUT) + 5
    fallback_reason: Optional[str] = None
    logger.info("POST /ask table=%s provider=%s cols=%d", table_name, settings.active_llm_provider, len(columns))
    try:
        sql, used_llm, provider_used, fallback_reason = await asyncio.wait_for(
            asyncio.to_thread(
                generate_sql_with_meta,
                question=question,
                table_name=table_name,
                columns=columns,
                use_llm=True,
            ),
            timeout=llm_call_timeout,
        )
        logger.info("SQL generated (used_llm=%s, provider=%s): %s", used_llm, provider_used, sql)
    except asyncio.TimeoutError:
        fallback_reason = f"LLM call timed out after {llm_call_timeout}s"
        logger.warning("%s; using deterministic fallback", fallback_reason)
        sql, used_llm, provider_used, _ = generate_sql_with_meta(
            question=question,
            table_name=table_name,
            columns=columns,
            use_llm=False,
        )
    except Exception as e:
        logger.error("SQL generation failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=f"SQL generation failed: {str(e)}")

    # Step 3: Validate SQL with guard
    allowed_tables = {table_name.lower()}
    col_set = {c["column_name"].lower() for c in columns}
    col_set.add("id" if "id" not in col_set else "_askdoc_row_id")
    allowed_columns = {table_name.lower(): col_set}

    try:
        sanitized_sql, columns_used = sql_guard.validate_sql(
            sql=sql,
            allowed_tables=allowed_tables,
            allowed_columns=allowed_columns,
        )
    except sql_guard.SQLGuardError as e:
        logger.warning("SQL guard rejected: %s. Retrying...", e)
        try:
            retry_sql, used_llm, provider_used, retry_reason = await asyncio.wait_for(
                asyncio.to_thread(
                    generate_sql_with_meta,
                    question=f"{question}\n\nPrevious SQL was rejected: {e}. Please fix and regenerate.",
                    table_name=table_name,
                    columns=columns,
                    use_llm=True,
                ),
                timeout=llm_call_timeout,
            )
            if retry_reason:
                fallback_reason = retry_reason
            sanitized_sql, columns_used = sql_guard.validate_sql(
                sql=retry_sql,
                allowed_tables=allowed_tables,
                allowed_columns=allowed_columns,
            )
        except asyncio.TimeoutError:
            raise HTTPException(status_code=504, detail="SQL retry timed out")
        except sql_guard.SQLGuardError as e2:
            raise HTTPException(status_code=400, detail=f"SQL validation failed: {str(e2)}")
        except Exception as e2:
            raise HTTPException(status_code=500, detail=f"SQL retry failed: {str(e2)}")

    # Step 4: Execute in a fresh read-only transaction (SET TRANSACTION READ ONLY must be first)
    try:
        timeout_ms = int(settings.QUERY_TIMEOUT) * 1000
        async with AsyncSessionLocal() as ro_session:
            async with ro_session.begin():
                await ro_session.execute(text("SET LOCAL TRANSACTION READ ONLY"))
                await ro_session.execute(text(f"SET LOCAL statement_timeout = {timeout_ms}"))
                result = await ro_session.execute(text(sanitized_sql))
                rows = result.fetchall()
                column_keys = list(result.keys())

        answer = [
            {key: _serialize_cell(val) for key, val in zip(column_keys, row)}
            for row in rows
        ]
    except Exception as e:
        logger.error("Query execution failed: %s", e, exc_info=True)
        raise HTTPException(
            status_code=400,
            detail=f"Query execution failed: {str(e)}",
        )

    # Step 5: Compute trust score
    trust_score, trust_level, warnings = compute_trust_score(columns_used, columns)

    if not used_llm and fallback_reason:
        warnings.append(f"Used deterministic fallback because LLM failed ({fallback_reason})")

    # Step 6: Add warnings for null rates
    for col in columns_used:
        for catalog_col in columns:
            if catalog_col["column_name"].lower() == col.lower():
                if catalog_col.get("null_rate", 0) > 0.3:
                    warnings.append(f"Column '{col}' has high null rate ({catalog_col['null_rate']:.0%})")

    return QueryResponse(
        question=question,
        sql=sanitized_sql,
        answer=answer,
        row_count=len(answer),
        trust_score=trust_score,
        trust_level=trust_level,
        warnings=warnings,
        columns_used=columns_used,
        llm_used=used_llm,
        llm_provider=provider_used,
    )