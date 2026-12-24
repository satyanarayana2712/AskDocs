"""Pydantic schemas for AskDoc API."""
from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# --- Ingest Batch Schemas ---


class IngestBatchCreate(BaseModel):
    filename: str = Field(..., description="Name of uploaded file")
    table_name: str = Field(..., description="Target clean table name")


class IngestBatchResponse(BaseModel):
    id: int
    filename: str
    table_name: str
    status: str
    rows_total: int
    rows_clean: int
    rows_repaired: int
    rows_quarantined: int
    error_message: Optional[str] = None
    created_at: datetime

    class Config:
        from_attributes = True


class IngestResult(BaseModel):
    batch_id: int
    table_name: str
    filename: str
    status: str
    rows_total: int
    rows_clean: int
    rows_repaired: int
    rows_quarantined: int
    quality_summary: Dict[str, Any] = Field(default_factory=dict)
    quarantined_preview: List[Dict[str, Any]] = Field(default_factory=list)
    error_message: Optional[str] = None


# --- Column Catalog Schemas ---


class ColumnCatalogResponse(BaseModel):
    id: int
    table_name: str
    column_name: str
    dtype: str
    null_rate: float
    mean: Optional[float] = None
    std: Optional[float] = None
    min_val: Optional[str] = None
    max_val: Optional[str] = None
    quality_score: int
    quality_reasons: Optional[Dict[str, Any]] = None

    class Config:
        from_attributes = True


# --- Quality Log Schemas ---


class QualityLogResponse(BaseModel):
    id: int
    table_name: str
    column_name: str
    rows_in: int
    rows_repaired: int
    rows_quarantined: int
    null_rate: float
    drift_flag: bool
    score: int
    reasons: Optional[Dict[str, Any]] = None
    created_at: datetime

    class Config:
        from_attributes = True


# --- Query Schemas ---


class QuestionRequest(BaseModel):
    question: str = Field(..., description="Natural language question")
    table_name: Optional[str] = Field(None, description="Specific table to query")


class QueryResponse(BaseModel):
    question: str
    sql: str
    answer: List[Dict[str, Any]]
    row_count: int
    trust_score: int
    trust_level: str  # "high", "medium", "low"
    warnings: List[str] = Field(default_factory=list)
    columns_used: List[str] = Field(default_factory=list)
    llm_used: bool = False
    llm_provider: Optional[str] = None


# --- Tables Listing ---


class TableInfo(BaseModel):
    table_name: str
    row_count: int


class TablesList(BaseModel):
    tables: List[TableInfo]