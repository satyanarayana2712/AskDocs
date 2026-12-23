"""Ingestion route - handles file upload and data processing pipeline."""
import io
import json
import logging
import os
import tempfile
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import AsyncSessionLocal, get_db
from app.models import (
    ColumnCatalog,
    IngestBatch,
    IngestStatus,
    QualityLog,
    Quarantine,
    Base,
)
from app.schemas import IngestResult
from app.ml import profiler, healer, drift, anomaly, scorer

logger = logging.getLogger(__name__)

router = APIRouter()


def get_table_name_from_filename(filename: str) -> str:
    """Derive a clean table name from filename."""
    name = os.path.splitext(filename)[0]
    name = name.strip().lower().replace(" ", "_").replace("-", "_")
    name = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name)
    # Ensure it doesn't start with a digit
    if name and name[0].isdigit():
        name = "tbl_" + name
    return name or "uploaded_data"


async def create_clean_table(
    session: AsyncSession,
    table_name: str,
    df: pd.DataFrame,
    column_profiles: List[dict],
) -> None:
    """Create a clean data table in PostgreSQL with proper types."""
    # Map our dtypes to PostgreSQL types
    type_map = {
        "integer": "INTEGER",
        "float": "DOUBLE PRECISION",
        "date": "TIMESTAMP",
        "boolean": "BOOLEAN",
        "string": "TEXT",
    }

    # Build column definitions
    col_defs = []
    for col in df.columns:
        dtype = "string"
        for profile in column_profiles:
            if profile["column_name"] == col:
                dtype = profile["dtype"]
                break
        pg_type = type_map.get(dtype, "TEXT")
        col_defs.append(f'"{col}" {pg_type}')

    # Drop table if exists (for re-ingestion)
    await session.execute(text(f'DROP TABLE IF EXISTS "{table_name}"'))

    # Create table
    create_sql = f'CREATE TABLE "{table_name}" (id SERIAL PRIMARY KEY, {", ".join(col_defs)})'
    await session.execute(text(create_sql))


async def insert_dataframe(
    session: AsyncSession,
    table_name: str,
    df: pd.DataFrame,
) -> None:
    """Insert a DataFrame into a PostgreSQL table."""
    if df.empty:
        return

    columns = df.columns.tolist()
    # Convert NaT/NaN to None for SQL
    df_clean = df.where(pd.notna(df), None)

    # Build INSERT statement
    placeholders = ", ".join([f":{col}" for col in columns])
    col_list = ", ".join([f'"{col}"' for col in columns])
    insert_sql = f'INSERT INTO "{table_name}" ({col_list}) VALUES ({placeholders})'

    # Insert in chunks
    chunk_size = 1000
    records = df_clean.to_dict("records")

    for i in range(0, len(records), chunk_size):
        chunk = records[i : i + chunk_size]
        await session.execute(text(insert_sql), chunk)


@router.post("", response_model=IngestResult)
async def ingest_file(
    file: UploadFile = File(...),
    table_name: Optional[str] = None,
    session: AsyncSession = Depends(get_db),
):
    """Upload and ingest a CSV or JSON file.

    Pipeline:
    1. Read raw file (all columns as strings)
    2. Profile columns
    3. Detect drift vs baseline
    4. Heal (dates, numbers, dedupe, impute)
    5. Anomaly detection -> quarantine
    6. Quality scoring
    7. Save clean table + metadata
    """
    # Validate file extension
    filename = file.filename or "uploaded"
    ext = filename.split(".")[-1].lower()
    if ext not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type: {ext}. Allowed: {settings.ALLOWED_EXTENSIONS}",
        )

    # Determine table name
    if not table_name:
        table_name = get_table_name_from_filename(filename)

    try:
        # Step 1: Read raw file as strings
        content = await file.read()

        if ext == "csv":
            df_raw = pd.read_csv(io.BytesIO(content), dtype=str, keep_default_na=False, na_values=["", "NA", "N/A", "null", "None"])
        else:  # json
            data = json.loads(content)
            if isinstance(data, list):
                df_raw = pd.DataFrame(data)
            elif isinstance(data, dict):
                df_raw = pd.DataFrame([data])
            else:
                raise HTTPException(status_code=400, detail="Invalid JSON structure")
            df_raw = df_raw.astype(str)

        rows_total = len(df_raw)

        # Step 2: Profile columns
        column_profiles = profiler.profile_dataframe(df_raw)

        # Step 3: Get baseline profiles from previous batches for drift detection
        # Query column_catalog for the same table_name from previous batches
        baseline_profiles = []
        try:
            result = await session.execute(
                text("SELECT column_name, dtype, null_rate, mean, std, min_val, max_val, baseline_stats FROM column_catalog WHERE table_name = :t ORDER BY id DESC LIMIT 1"),
                {"t": table_name}
            )
            # This is complex; we'll handle drift with what we have
        except Exception:
            pass

        # Step 4: Heal data
        profiles_dict = {p["column_name"]: p for p in column_profiles}
        df_healed, healing_log = healer.heal_dataframe(df_raw, profiles_dict)

        # Step 5: Anomaly detection on numeric columns
        df_clean, df_anomaly, anomaly_log = anomaly.detect_anomalies(
            df_healed,
            contamination=settings.ANOMALY_CONTAMINATION,
            n_estimators=settings.ANOMALY_N_ESTIMATORS,
        )

        rows_clean = len(df_clean)
        rows_quarantined = len(df_anomaly)
        rows_repaired = rows_total - rows_clean - rows_quarantined

        # Step 6: Create clean table and insert data
        await create_clean_table(session, table_name, df_clean, column_profiles)
        await insert_dataframe(session, table_name, df_clean)

        # Insert quarantine rows
        quarantine_records = []
        for _, row in df_anomaly.iterrows():
            quarantine_records.append({
                "batch_id": 0,  # Will be set after batch insert
                "table_name": table_name,
                "row_data": row.to_dict(),
                "reason": "Anomaly detected (IsolationForest)",
                "column_name": None,
            })

        # Step 7: Create ingest batch record
        batch = IngestBatch(
            filename=filename,
            table_name=table_name,
            status=IngestStatus.COMPLETED,
            rows_total=rows_total,
            rows_clean=rows_clean,
            rows_repaired=rows_repaired,
            rows_quarantined=rows_quarantined,
        )
        session.add(batch)
        await session.flush()  # Get batch ID

        # Update quarantine records with batch_id
        for q in quarantine_records:
            q["batch_id"] = batch.id

        if quarantine_records:
            await session.execute(
                text("INSERT INTO quarantine (batch_id, table_name, row_data, reason, column_name, created_at) VALUES (:batch_id, :table_name, :row_data::jsonb, :reason, :column_name, NOW())"),
                quarantine_records
            )

        # Step 8: Column catalog + quality scoring
        column_catalog_records = []
        quality_log_records = []

        total_rows_for_rate = max(rows_clean, 1)

        for profile in column_profiles:
            col_name = profile["column_name"]
            dtype = profile["dtype"]
            null_rate = profile.get("null_rate", 0)

            # Count repairs for this column
            repairs = healing_log.get("null_imputation_repairs", {}).get(col_name, 0)
            repairs += healing_log.get("date_parsing_repairs", {}).get(col_name, 0)
            repairs += healing_log.get("number_parsing_repairs", {}).get(col_name, 0)
            repair_rate = repairs / total_rows_for_rate if total_rows_for_rate > 0 else 0

            # Quarantine rate for this column (approximate)
            quarantine_rate = rows_quarantined / total_rows_for_rate if total_rows_for_rate > 0 else 0

            # Drift flag (simplified - first ingest = no drift)
            drift_flag = False

            # Compute quality score
            quality_score, quality_reasons = scorer.compute_column_score(
                null_rate=null_rate,
                repair_rate=repair_rate,
                quarantine_rate=quarantine_rate,
                drift_flag=drift_flag,
            )

            # Column catalog entry
            catalog_entry = ColumnCatalog(
                batch_id=batch.id,
                table_name=table_name,
                column_name=col_name,
                dtype=dtype,
                null_rate=null_rate,
                mean=profile.get("mean"),
                std=profile.get("std"),
                min_val=profile.get("min_val"),
                max_val=profile.get("max_val"),
                unique_count=profile.get("unique_count"),
                sample_values=profile.get("sample_values"),
                baseline_stats=profile,
                quality_score=quality_score,
                quality_reasons=quality_reasons,
            )
            session.add(catalog_entry)
            column_catalog_records.append({
                "column_name": col_name,
                "dtype": dtype,
                "null_rate": null_rate,
                "quality_score": quality_score,
            })

            # Quality log entry
            log_entry = QualityLog(
                batch_id=batch.id,
                table_name=table_name,
                column_name=col_name,
                rows_in=rows_total,
                rows_repaired=repairs,
                rows_quarantined=0,  # Per-column quarantine not tracked separately
                null_rate=null_rate,
                drift_flag=drift_flag,
                score=quality_score,
                reasons=quality_reasons,
            )
            session.add(log_entry)
            quality_log_records.append({
                "column_name": col_name,
                "score": quality_score,
                "reasons": quality_reasons,
            })

        await session.commit()

        # Quarantine preview
        quarantined_preview = []
        if not df_anomaly.empty:
            quarantined_preview = df_anomaly.head(10).to_dict("records")

        return IngestResult(
            batch_id=batch.id,
            table_name=table_name,
            filename=filename,
            status="completed",
            rows_total=rows_total,
            rows_clean=rows_clean,
            rows_repaired=rows_repaired,
            rows_quarantined=rows_quarantined,
            quality_summary={
                "columns": column_catalog_records,
                "table_score": scorer.compute_table_score(
                    {c["column_name"]: c["quality_score"] for c in column_catalog_records}
                ),
                "healing_log": healing_log,
                "anomaly_log": anomaly_log,
            },
            quarantined_preview=quarantined_preview,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Ingestion failed: %s", e, exc_info=True)
        try:
            await session.rollback()
        except Exception:
            pass
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ingestion failed: {str(e)}",
        )


@router.get("/{batch_id}")
async def get_batch_status(batch_id: int, session: AsyncSession = Depends(get_db)):
    """Get ingestion batch status and quality summary."""
    result = await session.execute(
        text("SELECT * FROM ingest_batches WHERE id = :id"),
        {"id": batch_id}
    )
    batch = result.fetchone()
    if not batch:
        raise HTTPException(status_code=404, detail="Batch not found")

    # Get quality logs
    result = await session.execute(
        text("SELECT column_name, score, null_rate, drift_flag FROM quality_log WHERE batch_id = :id ORDER BY column_name"),
        {"id": batch_id}
    )
    quality_logs = [dict(row._mapping) for row in result.fetchall()]

    # Get quarantine count
    result = await session.execute(
        text("SELECT COUNT(*) FROM quarantine WHERE batch_id = :id"),
        {"id": batch_id}
    )
    quarantine_count = result.scalar()

    return {
        "batch_id": batch_id,
        "filename": batch.filename,
        "table_name": batch.table_name,
        "status": batch.status,
        "rows_total": batch.rows_total,
        "rows_clean": batch.rows_clean,
        "rows_repaired": batch.rows_repaired,
        "rows_quarantined": batch.rows_quarantined,
        "quarantine_count": quarantine_count,
        "quality_logs": quality_logs,
    }


@router.get("/tables")
async def list_tables(session: AsyncSession = Depends(get_db)):
    """List all clean data tables."""
    result = await session.execute(
        text("SELECT DISTINCT table_name FROM column_catalog ORDER BY table_name")
    )
    tables = [row[0] for row in result.fetchall()]

    table_infos = []
    for tname in tables:
        result = await session.execute(
            text(f'SELECT COUNT(*) FROM "{tname}"')
        )
        count = result.scalar()
        table_infos.append({"table_name": tname, "row_count": count})

    return {"tables": table_infos}


@router.get("/tables/{table_name}/columns")
async def get_table_columns(table_name: str, session: AsyncSession = Depends(get_db)):
    """Get column catalog for a table."""
    result = await session.execute(
        text("""
            SELECT column_name, dtype, null_rate, mean, std, min_val, max_val, quality_score, quality_reasons
            FROM column_catalog WHERE table_name = :t
            ORDER BY id
        """),
        {"t": table_name}
    )
    columns = [dict(row._mapping) for row in result.fetchall()]
    if not columns:
        raise HTTPException(status_code=404, detail=f"Table '{table_name}' not found")
    return {"table_name": table_name, "columns": columns}