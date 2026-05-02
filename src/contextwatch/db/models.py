"""SQLAlchemy ORM models for ContextWatch."""

from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy import text
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import declarative_base
from uuid import uuid4

from pgvector.sqlalchemy import Vector

__all__ = ["Base", "BatchJob", "Log", "ModelRegistry"]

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
    batch_job_id = Column(UUID(as_uuid=True), ForeignKey("batch_jobs.id", ondelete="SET NULL"), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=text("NOW()"))


class ModelRegistry(Base):
    """Registry of trained models and evaluation metrics."""

    __tablename__ = "model_registry"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    model_name = Column(String(255), nullable=False)
    base_model = Column(String(255), nullable=False)
    adapter_path = Column(String(500), nullable=False)
    lora_rank = Column(Integer, nullable=True)
    lora_alpha = Column(Float, nullable=True)
    f1_score = Column(Float, nullable=True)
    accuracy = Column(Float, nullable=True)
    precision_score = Column(Float, nullable=True)
    recall_score = Column(Float, nullable=True)
    is_active = Column(Boolean, nullable=False, server_default=text("false"))
    trained_at = Column(DateTime(timezone=True), nullable=False, server_default=text("NOW()"))