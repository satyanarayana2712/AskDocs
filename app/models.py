"""SQLAlchemy ORM models for AskDoc metadata and quality tracking."""
import enum
import json
from datetime import datetime
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    JSON,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


class IngestStatus(str, enum.Enum):
    """Status of an ingestion batch."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class IngestBatch(Base):
    """One row per file upload / ingestion run."""
    __tablename__ = "ingest_batches"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    table_name: Mapped[str] = mapped_column(String(100), nullable=False)
    status: Mapped[IngestStatus] = mapped_column(
        Enum(IngestStatus), default=IngestStatus.PENDING, nullable=False
    )
    rows_total: Mapped[int] = mapped_column(Integer, default=0)
    rows_clean: Mapped[int] = mapped_column(Integer, default=0)
    rows_repaired: Mapped[int] = mapped_column(Integer, default=0)
    rows_quarantined: Mapped[int] = mapped_column(Integer, default=0)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    # Relationships
    column_catalog: Mapped[List["ColumnCatalog"]] = relationship(
        back_populates="batch", cascade="all, delete-orphan"
    )
    quality_logs: Mapped[List["QualityLog"]] = relationship(
        back_populates="batch", cascade="all, delete-orphan"
    )
    quarantine_rows: Mapped[List["Quarantine"]] = relationship(
        back_populates="batch", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_ingest_batches_table_name", "table_name"),
        Index("ix_ingest_batches_status", "status"),
    )


class ColumnCatalog(Base):
    """Schema description + baseline stats for each column."""
    __tablename__ = "column_catalog"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    batch_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("ingest_batches.id", ondelete="CASCADE"), nullable=False
    )
    table_name: Mapped[str] = mapped_column(String(100), nullable=False)
    column_name: Mapped[str] = mapped_column(String(100), nullable=False)
    dtype: Mapped[str] = mapped_column(String(50), nullable=False)  # "integer", "float", "date", "string", "boolean"
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Baseline statistics
    null_rate: Mapped[float] = mapped_column(Float, default=0.0)
    mean: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    std: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    min_val: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    max_val: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    unique_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    sample_values: Mapped[Optional[List[Any]]] = mapped_column(JSONB, nullable=True)

    # Full baseline for drift comparison
    baseline_stats: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSONB, nullable=True)

    # Quality score (0-100)
    quality_score: Mapped[int] = mapped_column(Integer, default=100)
    quality_reasons: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSONB, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    batch: Mapped["IngestBatch"] = relationship(back_populates="column_catalog")

    __table_args__ = (
        Index("ix_column_catalog_batch_table", "batch_id", "table_name"),
        Index("ix_column_catalog_table_column", "table_name", "column_name"),
    )


class QualityLog(Base):
    """Per-column quality metrics per ingestion batch."""
    __tablename__ = "quality_log"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    batch_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("ingest_batches.id", ondelete="CASCADE"), nullable=False
    )
    table_name: Mapped[str] = mapped_column(String(100), nullable=False)
    column_name: Mapped[str] = mapped_column(String(100), nullable=False)

    # Counts
    rows_in: Mapped[int] = mapped_column(Integer, default=0)
    rows_repaired: Mapped[int] = mapped_column(Integer, default=0)
    rows_quarantined: Mapped[int] = mapped_column(Integer, default=0)

    # Metrics
    null_rate: Mapped[float] = mapped_column(Float, default=0.0)
    drift_flag: Mapped[bool] = mapped_column(default=False)
    drift_details: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSONB, nullable=True)

    # Final score
    score: Mapped[int] = mapped_column(Integer, default=100)
    reasons: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSONB, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    batch: Mapped["IngestBatch"] = relationship(back_populates="quality_logs")

    __table_args__ = (
        Index("ix_quality_log_batch_table", "batch_id", "table_name"),
        Index("ix_quality_log_column", "table_name", "column_name"),
    )


class Quarantine(Base):
    """Rows that failed validation / anomaly detection."""
    __tablename__ = "quarantine"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    batch_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("ingest_batches.id", ondelete="CASCADE"), nullable=False
    )
    table_name: Mapped[str] = mapped_column(String(100), nullable=False)
    row_data: Mapped[Dict[str, Any]] = mapped_column(JSONB, nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    column_name: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    batch: Mapped["IngestBatch"] = relationship(back_populates="quarantine_rows")

    __table_args__ = (
        Index("ix_quarantine_batch", "batch_id"),
        Index("ix_quarantine_table", "table_name"),
    )