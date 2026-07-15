"""Database repository layer for ContextWatch."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from contextwatch.db.models import BatchJob, Log

__all__ = ["BatchJobRepository", "LogRepository"]


class LogRepository:
	"""Repository for log-related persistence operations."""

	def __init__(self, session: AsyncSession) -> None:
		"""Initialize repository with an async session."""
		self.session = session

	async def create(self, log_data: dict[str, Any]) -> Log:
		"""Create and persist a log entry."""
		log = Log(**log_data)
		self.session.add(log)
		await self.session.commit()
		await self.session.refresh(log)
		return log

	async def get_by_id(self, log_id: UUID) -> Log | None:
		"""Retrieve a log by its ID."""
		result = await self.session.execute(select(Log).where(Log.id == log_id))
		return result.scalars().first()

	async def list_logs(
		self,
		anomaly_class: str | None,
		source_system: str | None,
		limit: int,
		offset: int,
		batch_job_id: UUID | None = None,
	) -> tuple[int, list[Log]]:
		"""List logs with optional class/source filters and pagination."""
		query = select(Log)
		count_query = select(func.count()).select_from(Log)

		if anomaly_class:
			query = query.where(Log.anomaly_class == anomaly_class)
			count_query = count_query.where(Log.anomaly_class == anomaly_class)

		if source_system:
			query = query.where(Log.source_system == source_system)
			count_query = count_query.where(Log.source_system == source_system)

		if batch_job_id is not None:
			query = query.where(Log.batch_job_id == batch_job_id)
			count_query = count_query.where(Log.batch_job_id == batch_job_id)

		total = (await self.session.execute(count_query)).scalar_one()
		result = await self.session.execute(
			query.order_by(Log.created_at.desc()).limit(limit).offset(offset)
		)
		return total, result.scalars().all()

	async def find_similar(self, embedding: list[float], limit: int = 5) -> list[Log]:
		"""Find logs with embeddings closest to the supplied vector."""
		statement = select(Log).order_by(Log.embedding.cosine_distance(embedding)).limit(limit)
		result = await self.session.execute(statement)
		return result.scalars().all()

	async def get_stats_overview(self) -> dict[str, Any]:
		"""Return aggregate counts and confidence metrics for stored logs."""
		total_logs = (await self.session.execute(select(func.count()).select_from(Log))).scalar_one()
		avg_confidence = (
			await self.session.execute(select(func.avg(Log.confidence)).select_from(Log))
		).scalar()
		avg_confidence = float(avg_confidence) if avg_confidence is not None else 0.0

		class_rows = await self.session.execute(
			select(Log.anomaly_class, func.count()).group_by(Log.anomaly_class)
		)
		class_distribution = {row[0]: row[1] for row in class_rows.all()}

		source_rows = await self.session.execute(
			select(Log.source_system, func.count()).group_by(Log.source_system)
		)
		source_breakdown = {row[0]: row[1] for row in source_rows.all()}

		return {
			"total_logs": total_logs,
			"class_distribution": class_distribution,
			"source_breakdown": source_breakdown,
			"average_confidence": avg_confidence,
		}


class BatchJobRepository:
	"""Repository for batch job persistence operations."""

	def __init__(self, session: AsyncSession) -> None:
		"""Initialize repository with an async session."""
		self.session = session

	async def create(self, file_name: str, total_logs: int) -> BatchJob:
		"""Create a new batch job record."""
		job = BatchJob(file_name=file_name, total_logs=total_logs)
		self.session.add(job)
		await self.session.commit()
		await self.session.refresh(job)
		return job

	async def update_status(self, job_id: UUID, status: str, **kwargs: Any) -> BatchJob:
		"""Update batch job status and optional fields."""
		result = await self.session.execute(select(BatchJob).where(BatchJob.id == job_id))
		job = result.scalars().first()
		if job is None:
			raise ValueError("Batch job not found.")

		job.status = status
		for key, value in kwargs.items():
			if hasattr(job, key):
				setattr(job, key, value)

		await self.session.commit()
		await self.session.refresh(job)
		return job

	async def increment_processed(self, job_id: UUID, success: bool) -> None:
		"""Atomically increment batch progress counters."""
		statement = (
			update(BatchJob)
			.where(BatchJob.id == job_id)
			.values(
				processed_logs=BatchJob.processed_logs + 1,
				failed_logs=BatchJob.failed_logs + (0 if success else 1),
			)
		)
		result = await self.session.execute(statement)
		if result.rowcount != 1:
			raise ValueError("Batch job not found.")
		await self.session.commit()

	async def get_by_id(self, job_id: UUID) -> BatchJob | None:
		"""Retrieve a batch job by ID."""
		result = await self.session.execute(select(BatchJob).where(BatchJob.id == job_id))
		return result.scalars().first()
