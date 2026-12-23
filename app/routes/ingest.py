"""Ingestion route - handles file upload and data processing pipeline."""
import csv
import io
import json
import logging
import math
import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import get_db
from app.models import (
    ColumnCatalog,
    IngestBatch,
    IngestStatus,
    QualityLog,
)
from app.schemas import IngestResult
from app.ml import profiler, healer, drift, anomaly, scorer

logger = logging.getLogger(__name__)

router = APIRouter()


def _to_json_safe(val: Any) -> Any:
    """Recursively convert pandas/numpy/NaN values into JSON-safe Python primitives."""
    if val is None:
        return None
    if isinstance(val, dict):
        return {str(k): _to_json_safe(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_to_json_safe(v) for v in val]
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, (np.floating, float)):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if hasattr(val, "isoformat"):
        return val.isoformat()
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    return val


def _read_raw_dataframe(content: bytes, ext: str) -> pd.DataFrame:
    """Read raw CSV or JSON bytes into a string DataFrame safely."""
    na_vals = ["", "NA", "N/A", "null", "None", "nan", "NaN", "NULL", "nil", "-"]

    if ext == "csv":
        decoded = None
        for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                decoded = content.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if decoded is None:
            raise HTTPException(status_code=400, detail="Unable to decode CSV file encoding")

        # Sniff delimiter (handles comma, semicolon, tab, pipe)
        sep = ","
        try:
            sample_text = "\n".join(decoded.splitlines()[:20])
            dialect = csv.Sniffer().sniff(sample_text, delimiters=",;\t|")
            sep = dialect.delimiter
        except Exception:
            sep = ","

        df_raw = pd.read_csv(
            io.StringIO(decoded),
            sep=sep,
            dtype=str,
            keep_default_na=False,
            na_values=na_vals,
            on_bad_lines="skip",
        )
    else:
        decoded = content.decode("utf-8-sig", errors="replace").strip()
        if not decoded:
            raise HTTPException(status_code=400, detail="Empty JSON file")

        try:
            data = json.loads(decoded)
        except json.JSONDecodeError:
            # Try NDJSON (one JSON object per line)
            records = []
            for line in decoded.splitlines():
                line = line.strip()
                if line:
                    records.append(json.loads(line))
            data = records

        if isinstance(data, dict):
            # Unwrap common API envelope keys if they hold a list of records
            unwrapped = None
            for key in ("data", "records", "items", "results", "rows"):
                if isinstance(data.get(key), list):
                    unwrapped = data[key]
                    break
            if unwrapped is None:
                list_vals = [v for v in data.values() if isinstance(v, list)]
                unwrapped = list_vals[0] if len(list_vals) == 1 else [data]
            data = unwrapped

        if not isinstance(data, list):
            raise HTTPException(status_code=400, detail="Invalid JSON structure: expected array or object")

        if not data:
            raise HTTPException(status_code=400, detail="JSON contains no records")

        df_raw = pd.json_normalize(data, sep="_")
        # Convert non-null values to string without turning None/NaN into "None"/"nan"
        for col in df_raw.columns:
            df_raw[col] = df_raw[col].map(lambda v: np.nan if (v is None or (isinstance(v, float) and math.isnan(v))) else str(v))

    # Drop completely empty rows
    df_raw = df_raw.dropna(how="all").reset_index(drop=True)
    if df_raw.empty or len(df_raw.columns) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file contains no data rows or columns")

    return df_raw


def get_table_name_from_filename(filename: str) -> str:
    """Derive a clean table name from filename."""
    name = os.path.splitext(filename)[0]
    name = name.strip().lower().replace(" ", "_").replace("-", "_")
    name = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name)
    while "__" in name:
        name = name.replace("__", "_")
    name = name.strip("_")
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
    type_map = {
        "integer": "BIGINT",
        "float": "DOUBLE PRECISION",
        "date": "TIMESTAMP",
        "boolean": "BOOLEAN",
        "string": "TEXT",
    }

    profile_map = {p["column_name"]: p["dtype"] for p in column_profiles}
    col_defs = []
    for col in df.columns:
        dtype = profile_map.get(col, "string")
        pg_type = type_map.get(dtype, "TEXT")
        col_defs.append(f'"{col}" {pg_type}')

    pk_col = "_askdoc_row_id" if "id" in df.columns else "id"

    await session.execute(text(f'DROP TABLE IF EXISTS "{table_name}"'))
    create_sql = f'CREATE TABLE "{table_name}" ("{pk_col}" SERIAL PRIMARY KEY, {", ".join(col_defs)})'
    await session.execute(text(create_sql))


def _prepare_db_records(df: pd.DataFrame, schema_map: Dict[str, str]) -> List[Dict[str, Any]]:
    """Cast DataFrame columns and convert to native Python/None values for asyncpg."""
    columns = df.columns.tolist()
    df_casted = df.copy()

    bool_true = {"true", "yes", "t", "1", "1.0"}
    bool_false = {"false", "no", "f", "0", "0.0"}

    col_values: Dict[str, List[Any]] = {}
    for col in columns:
        dtype = schema_map.get(col, "string")
        raw_vals = df_casted[col].tolist()
        if dtype == "boolean":
            converted = []
            for v in raw_vals:
                if v is None or (isinstance(v, float) and math.isnan(v)):
                    converted.append(None)
                elif isinstance(v, (bool, np.bool_)):
                    converted.append(bool(v))
                else:
                    s = str(v).strip().lower()
                    if s in bool_true:
                        converted.append(True)
                    elif s in bool_false:
                        converted.append(False)
                    else:
                        converted.append(None)
            col_values[col] = converted
        elif dtype == "integer":
            num = pd.to_numeric(df_casted[col], errors="coerce").tolist()
            col_values[col] = [None if pd.isna(v) else int(round(float(v))) for v in num]
        elif dtype == "float":
            num = pd.to_numeric(df_casted[col], errors="coerce").tolist()
            col_values[col] = [
                None if (pd.isna(v) or not math.isfinite(float(v))) else float(v)
                for v in num
            ]
        elif dtype == "date":
            dt = pd.to_datetime(df_casted[col], errors="coerce", format="mixed").tolist()
            col_values[col] = [None if pd.isna(v) else v.to_pydatetime() for v in dt]
        else:
            col_values[col] = [None if pd.isna(v) else str(v) for v in raw_vals]

    n_rows = len(df_casted)
    safe_records = []
    for row_idx in range(n_rows):
        safe_records.append({f"p_{col_idx}": col_values[col][row_idx] for col_idx, col in enumerate(columns)})
    return safe_records


async def insert_dataframe(
    session: AsyncSession,
    table_name: str,
    df: pd.DataFrame,
    schema_map: Dict[str, str],
) -> None:
    """Insert a DataFrame into a PostgreSQL table."""
    if df.empty:
        return

    columns = df.columns.tolist()
    placeholders = ", ".join([f":p_{idx}" for idx in range(len(columns))])
    col_list = ", ".join([f'"{col}"' for col in columns])
    insert_sql = f'INSERT INTO "{table_name}" ({col_list}) VALUES ({placeholders})'

    records = _prepare_db_records(df, schema_map)
    chunk_size = 1000
    for i in range(0, len(records), chunk_size):
        chunk = records[i : i + chunk_size]
        await session.execute(text(insert_sql), chunk)


@router.post("", response_model=IngestResult)
async def ingest_file(
    file: UploadFile = File(...),
    table_name: Optional[str] = None,
    session: AsyncSession = Depends(get_db),
):
    """Upload and ingest a CSV or JSON file."""
    filename = file.filename or "uploaded"
    ext = filename.split(".")[-1].lower()
    if ext not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type: {ext}. Allowed: {settings.ALLOWED_EXTENSIONS}",
        )

    if not table_name:
        table_name = get_table_name_from_filename(filename)
    else:
        table_name = get_table_name_from_filename(table_name)

    try:
        content = await file.read()
        max_bytes = settings.MAX_FILE_SIZE_MB * 1024 * 1024
        if len(content) > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File exceeds maximum size of {settings.MAX_FILE_SIZE_MB} MB",
            )

        # Step 1: Read raw file as strings
        df_raw = _read_raw_dataframe(content, ext)
        rows_total = len(df_raw)

        # Clean column names upfront so profiling, healing, catalog, and SQL table all match
        cleaned_cols = healer.clean_column_names(df_raw.columns.tolist())
        seen: Dict[str, int] = {}
        final_cols: List[str] = []
        for c in cleaned_cols:
            if c in seen:
                seen[c] += 1
                final_cols.append(f"{c}_{seen[c]}")
            else:
                seen[c] = 0
                final_cols.append(c)
        original_cols = df_raw.columns.tolist()
        df_raw.columns = final_cols

        # Step 2: Profile columns
        column_profiles = profiler.profile_dataframe(df_raw)
        profiles_dict = {p["column_name"]: p for p in column_profiles}

        # Step 3: Fetch baseline profiles from previous batch (if any) for drift detection
        baseline_profiles: List[dict] = []
        try:
            prev_res = await session.execute(
                text("""
                    SELECT column_name, dtype, null_rate, mean, std, min_val, max_val, baseline_stats
                    FROM column_catalog
                    WHERE table_name = :t
                      AND batch_id = (
                          SELECT MAX(batch_id) FROM column_catalog WHERE table_name = :t
                      )
                """),
                {"t": table_name},
            )
            for row in prev_res.fetchall():
                m = dict(row._mapping)
                b_stats = m.get("baseline_stats") or {}
                b_stats.setdefault("column_name", m["column_name"])
                b_stats.setdefault("dtype", m["dtype"])
                b_stats.setdefault("null_rate", m["null_rate"])
                baseline_profiles.append(b_stats)
        except Exception as e:
            logger.warning("Could not load baseline profiles for drift: %s", e)

        # Step 4: Heal data
        df_healed, healing_log = healer.heal_dataframe(df_raw, profiles_dict)
        healing_log["column_name_cleaning"]["original"] = original_cols

        # Run drift detection if baseline exists
        drift_results: Dict[str, Any] = {"columns_with_drift": [], "details": {}}
        if baseline_profiles:
            try:
                drift_results = drift.detect_drift(df_healed, baseline_profiles)
            except Exception as e:
                logger.warning("Drift detection failed: %s", e)

        # Step 5: Anomaly detection on numeric columns
        df_clean, df_anomaly, anomaly_log = anomaly.detect_anomalies(
            df_healed,
            contamination=settings.ANOMALY_CONTAMINATION,
            n_estimators=settings.ANOMALY_N_ESTIMATORS,
        )

        rows_clean = len(df_clean)
        rows_quarantined = len(df_anomaly)
        null_repairs_total = sum(healing_log.get("null_imputation_repairs", {}).values())
        rows_repaired = max(rows_total - rows_clean - rows_quarantined, null_repairs_total)

        # Step 6: Create clean table and insert data
        await create_clean_table(session, table_name, df_clean, column_profiles)
        schema_map = {p["column_name"]: p["dtype"] for p in column_profiles}
        await insert_dataframe(session, table_name, df_clean, schema_map)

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
        await session.flush()

        # Insert quarantine rows with JSON-safe serialization
        if not df_anomaly.empty:
            quarantine_records = []
            for _, row in df_anomaly.iterrows():
                quarantine_records.append({
                    "batch_id": batch.id,
                    "table_name": table_name,
                    "row_data": json.dumps(_to_json_safe(row.to_dict())),
                    "reason": "Anomaly detected (IsolationForest)",
                    "column_name": None,
                })
            await session.execute(
                text(
                    "INSERT INTO quarantine (batch_id, table_name, row_data, reason, column_name, created_at) "
                    "VALUES (:batch_id, :table_name, CAST(:row_data AS jsonb), :reason, :column_name, NOW())"
                ),
                quarantine_records,
            )

        # Step 8: Column catalog + quality scoring
        column_catalog_records = []
        total_rows_for_rate = max(rows_total, 1)

        for profile in column_profiles:
            col_name = profile["column_name"]
            dtype = profile["dtype"]
            null_rate = profile.get("null_rate", 0.0)

            repairs = healing_log.get("null_imputation_repairs", {}).get(col_name, 0)
            repair_rate = repairs / total_rows_for_rate
            quarantine_rate = rows_quarantined / total_rows_for_rate

            col_drift_info = drift_results.get("details", {}).get(col_name, {})
            drift_flag = bool(col_drift_info.get("drift", False))

            quality_score, quality_reasons = scorer.compute_column_score(
                null_rate=null_rate,
                repair_rate=repair_rate,
                quarantine_rate=quarantine_rate,
                drift_flag=drift_flag,
            )

            min_val_str = str(profile["min_val"])[:255] if profile.get("min_val") is not None else None
            max_val_str = str(profile["max_val"])[:255] if profile.get("max_val") is not None else None

            catalog_entry = ColumnCatalog(
                batch_id=batch.id,
                table_name=table_name,
                column_name=col_name,
                dtype=dtype,
                null_rate=null_rate,
                mean=profile.get("mean"),
                std=profile.get("std"),
                min_val=min_val_str,
                max_val=max_val_str,
                unique_count=profile.get("unique_count"),
                sample_values=_to_json_safe(profile.get("sample_values")),
                baseline_stats=_to_json_safe(profile),
                quality_score=quality_score,
                quality_reasons=_to_json_safe(quality_reasons),
            )
            session.add(catalog_entry)
            column_catalog_records.append({
                "column_name": col_name,
                "dtype": dtype,
                "null_rate": null_rate,
                "quality_score": quality_score,
            })

            log_entry = QualityLog(
                batch_id=batch.id,
                table_name=table_name,
                column_name=col_name,
                rows_in=rows_total,
                rows_repaired=repairs,
                rows_quarantined=rows_quarantined,
                null_rate=null_rate,
                drift_flag=drift_flag,
                drift_details=_to_json_safe(col_drift_info) if col_drift_info else None,
                score=quality_score,
                reasons=_to_json_safe(quality_reasons),
            )
            session.add(log_entry)

        await session.commit()

        quarantined_preview = []
        if not df_anomaly.empty:
            quarantined_preview = _to_json_safe(df_anomaly.head(10).to_dict("records"))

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
                "healing_log": _to_json_safe(healing_log),
                "anomaly_log": _to_json_safe(anomaly_log),
                "drift_summary": _to_json_safe(drift_results),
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


@router.get("/tables")
async def list_tables(session: AsyncSession = Depends(get_db)):
    """List all clean data tables."""
    result = await session.execute(
        text("SELECT DISTINCT table_name FROM column_catalog ORDER BY table_name")
    )
    tables = [row[0] for row in result.fetchall()]

    table_infos = []
    for tname in tables:
        try:
            res = await session.execute(text(f'SELECT COUNT(*) FROM "{tname}"'))
            count = res.scalar() or 0
            table_infos.append({"table_name": tname, "row_count": count})
        except Exception:
            # Table may have been dropped or failed creation
            continue

    return {"tables": table_infos}


@router.get("/tables/{table_name}/columns")
async def get_table_columns(table_name: str, session: AsyncSession = Depends(get_db)):
    """Get latest column catalog for a table."""
    result = await session.execute(
        text("""
            SELECT column_name, dtype, null_rate, mean, std, min_val, max_val, quality_score, quality_reasons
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
    return {"table_name": table_name, "columns": columns}


@router.get("/{batch_id}")
async def get_batch_status(batch_id: int, session: AsyncSession = Depends(get_db)):
    """Get ingestion batch status and quality summary."""
    result = await session.execute(
        text("SELECT * FROM ingest_batches WHERE id = :id"),
        {"id": batch_id},
    )
    batch = result.fetchone()
    if not batch:
        raise HTTPException(status_code=404, detail="Batch not found")

    result = await session.execute(
        text("SELECT column_name, score, null_rate, drift_flag FROM quality_log WHERE batch_id = :id ORDER BY column_name"),
        {"id": batch_id},
    )
    quality_logs = [dict(row._mapping) for row in result.fetchall()]

    result = await session.execute(
        text("SELECT COUNT(*) FROM quarantine WHERE batch_id = :id"),
        {"id": batch_id},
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