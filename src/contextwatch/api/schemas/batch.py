"""Pydantic models for batch job requests/responses."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from contextwatch.api.schemas.log import LogResponse

__all__ = [
	"BatchJobCreate",
	"BatchJobResponse",
	"SimilarLogsResponse",
	"StatsOverview",
]


class BatchJobCreate(BaseModel):
	"""Request payload for creating a batch job."""

	file_name: str

	model_config = ConfigDict(from_attributes=True)


class BatchJobResponse(BaseModel):
	"""Batch job response payload."""

	id: UUID
	file_name: str | None
	total_logs: int
	processed_logs: int
	failed_logs: int
	status: str
	error_summary: str | None = None
	started_at: datetime
	completed_at: datetime | None

	model_config = ConfigDict(from_attributes=True)


class StatsOverview(BaseModel):
	"""Aggregated statistics for stored logs."""

	total_logs: int
	class_distribution: dict[str, int]
	source_breakdown: dict[str, int]
	average_confidence: float

	model_config = ConfigDict(from_attributes=True)


class SimilarLogsResponse(BaseModel):
	"""Response containing logs similar to a given query log."""

	query_log_id: UUID
	similar_logs: list[LogResponse]

	model_config = ConfigDict(from_attributes=True)
