"""Pydantic models for log input/output."""

from __future__ import annotations

from datetime import datetime
from typing import Generic, TypeVar
from uuid import UUID

from pydantic import BaseModel, ConfigDict

__all__ = ["APIResponse", "LogInput", "LogListResponse", "LogResponse"]

T = TypeVar("T")


class LogInput(BaseModel):
	"""Input payload for a single log."""

	raw_log: dict
	session_id: str | None = None
	log_timestamp: datetime | None = None

	model_config = ConfigDict(from_attributes=True)


class LogResponse(BaseModel):
	"""Log response payload returned by the API."""

	id: UUID
	raw_log: dict
	normalized_text: str
	source_system: str
	session_id: str | None
	log_timestamp: datetime | None
	anomaly_class: str
	confidence: float
	class_probs: dict[str, float]
	classified_by: str | None = None
	rule_name: str | None = None
	score_kind: str | None = None
	embedding: list[float] | None = None
	batch_job_id: UUID | None
	created_at: datetime

	model_config = ConfigDict(from_attributes=True)


class LogListResponse(BaseModel):
	"""Paginated list of logs."""

	total: int
	items: list[LogResponse]

	model_config = ConfigDict(from_attributes=True)


class APIResponse(BaseModel, Generic[T]):
	"""Standard API response envelope."""

	success: bool
	data: T | None
	error: str | None

	model_config = ConfigDict(from_attributes=True)
