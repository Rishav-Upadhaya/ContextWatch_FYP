"""SQLAlchemy ORM models for ContextWatch."""

from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy import text
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import declarative_base
from uuid import uuid4

from pgvector.sqlalchemy import Vector

__all__ = ["Base", "BatchJob", "Log"]

Base = declarative_base()


class BatchJob(Base):
    """Batch job tracking for uploaded JSONL files."""

    __tablename__ = "batch_jobs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    file_name = Column(String(255), nullable=True)
    total_logs = Column(Integer, nullable=False, server_default=text("0"))
    processed_logs = Column(Integer, nullable=False, server_default=text("0"))
    failed_logs = Column(Integer, nullable=False, server_default=text("0"))
    status = Column(String(20), nullable=False, server_default=text("'PENDING'"))
    error_summary = Column(Text, nullable=True)
    started_at = Column(DateTime(timezone=True), nullable=False, server_default=text("NOW()"))
    completed_at = Column(DateTime(timezone=True), nullable=True)


class Log(Base):
    """Normalized log entries with classification metadata."""

    __tablename__ = "logs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    raw_log = Column(JSONB, nullable=False)
    normalized_text = Column(Text, nullable=False)
    source_system = Column(String(10), nullable=False)
    session_id = Column(String(255), nullable=True)
    log_timestamp = Column(DateTime(timezone=True), nullable=True)
    embedding = Column(Vector(128), nullable=True)
    anomaly_class = Column(String(40), nullable=False)
    confidence = Column(Float, nullable=True)
    class_probs = Column(JSONB, nullable=True)
    classified_by = Column(String(40), nullable=True)
    rule_name = Column(String(120), nullable=True)
    score_kind = Column(String(80), nullable=True)
    batch_job_id = Column(UUID(as_uuid=True), ForeignKey("batch_jobs.id", ondelete="SET NULL"), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=text("NOW()"))
