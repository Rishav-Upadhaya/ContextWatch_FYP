"""
Log classification routes.

POST /api/v1/logs/single   — classify one log, store in DB, return result
POST /api/v1/logs/batch    — upload JSONL file, classify all, background task
GET  /api/v1/logs          — list logs with optional filters
GET  /api/v1/logs/{id}     — get single log by UUID
"""

from __future__ import annotations

<<<<<<< HEAD
=======
import json
>>>>>>> ca0c33c (fyp0)
import logging
import uuid

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from contextwatch.api.schemas.log import LogInput, LogResponse
from contextwatch.core.classifier import ClassifierNotReadyError, ClassifierService, get_classifier
from contextwatch.core.normalizer import NormalizationError, parse_log_payload
from contextwatch.db.repository import BatchJobRepository, LogRepository
from contextwatch.db.session import get_db

__all__ = ["router"]

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/logs", tags=["Logs"])


@router.post("/single", status_code=201)
async def classify_single(
	body: LogInput,
<<<<<<< HEAD
	background_tasks: BackgroundTasks,
=======
>>>>>>> ca0c33c (fyp0)
	db: AsyncSession = Depends(get_db),
	classifier: ClassifierService = Depends(get_classifier),
) -> JSONResponse:
	"""
	Classify a single MCP or A2A log.

	- Normalizes the log
	- Runs LogBERT + LoRA inference
	- Stores result in PostgreSQL (with embedding in pgvector)
	- Returns full classification result
	"""
	try:
		result = classifier.classify(body.raw_log)
	except ClassifierNotReadyError:
		raise HTTPException(status_code=503, detail="Model not loaded")
	except NormalizationError as e:
		return JSONResponse(
			status_code=422,
			content={"success": False, "data": None, "error": f"Normalization failed: {e}"},
		)

	log_repo = LogRepository(db)
	log = await log_repo.create(
		{
			"raw_log": body.raw_log,
			"normalized_text": result["normalized_text"],
			"source_system": result["source_system"],
			"session_id": body.raw_log.get("session_id") or body.session_id,
			"log_timestamp": body.log_timestamp,
			"embedding": result["embedding"],
			"anomaly_class": result["anomaly_class"],
			"confidence": result["confidence"],
			"class_probs": result["class_probs"],
			"batch_job_id": None,
		}
	)
<<<<<<< HEAD
	session_id = body.raw_log.get("session_id") or body.session_id or "unknown"
	background_tasks.add_task(
		classifier.classify_and_persist,
		raw_log=body.raw_log,
		pg_log_id=str(log.id),
		session_id=session_id,
		timestamp=log.log_timestamp,
	)
=======
>>>>>>> ca0c33c (fyp0)

	return JSONResponse(
		status_code=201,
		content={
			"success": True,
			"data": LogResponse.model_validate(log).model_dump(mode="json"),
			"error": None,
		},
	)


@router.post("/batch", status_code=202)
async def classify_batch(
	background_tasks: BackgroundTasks,
	file: UploadFile = File(...),
	db: AsyncSession = Depends(get_db),
	classifier: ClassifierService = Depends(get_classifier),
) -> JSONResponse:
	"""
	Upload a JSONL file for batch classification.

	- Creates a BatchJob record immediately (returns job_id)
	- Processes all logs as a background task
	- Client polls GET /api/v1/jobs/{id} for status

	JSONL format: one raw log JSON dict per line.
	"""
	if not file.filename or not file.filename.endswith(".jsonl"):
		return JSONResponse(
			status_code=422,
			content={"success": False, "data": None, "error": "File must be .jsonl"},
		)

	content = await file.read()
<<<<<<< HEAD
	lines = [line.strip() for line in content.decode("utf-8").splitlines() if line.strip()]
=======
	lines = [l.strip() for l in content.decode("utf-8").splitlines() if l.strip()]
>>>>>>> ca0c33c (fyp0)

	job_repo = BatchJobRepository(db)
	job = await job_repo.create(file_name=file.filename, total_logs=len(lines))

	background_tasks.add_task(
		_process_batch,
		job_id=job.id,
		lines=lines,
		classifier=classifier,
	)

	return JSONResponse(
		status_code=202,
		content={
			"success": True,
			"data": {"job_id": str(job.id), "total_logs": len(lines), "status": "PENDING"},
			"error": None,
		},
	)


async def _process_batch(
	job_id: uuid.UUID, lines: list[str], classifier: ClassifierService
) -> None:
	"""Background task: process all lines in a batch job."""
	from contextwatch.db.session import AsyncSessionLocal

	async with AsyncSessionLocal() as session:
		job_repo = BatchJobRepository(session)
		log_repo = LogRepository(session)

		await job_repo.update_status(job_id, "RUNNING")

		for line in lines:
			try:
				raw_log = parse_log_payload(line)
				result = classifier.classify(raw_log)
<<<<<<< HEAD
				log = await log_repo.create(
					{
						"raw_log": raw_log,
						"normalized_text": result["normalized_text"],
						"source_system": result["source_system"],
						"session_id": raw_log.get("session_id"),
						"log_timestamp": None,
						"embedding": result["embedding"],
						"anomaly_class": result["anomaly_class"],
						"confidence": result["confidence"],
						"class_probs": result["class_probs"],
						"batch_job_id": job_id,
					}
				)
				await classifier.classify_and_persist(
					raw_log=raw_log,
					pg_log_id=str(log.id),
					session_id=raw_log.get("session_id") or "unknown",
					timestamp=log.log_timestamp,
				)
=======
				await log_repo.create(
					{
						**result,
						"raw_log": raw_log,
						"session_id": raw_log.get("session_id"),
						"log_timestamp": None,
						"batch_job_id": job_id,
					}
				)
>>>>>>> ca0c33c (fyp0)
				await job_repo.increment_processed(job_id, success=True)
			except Exception as e:
				logger.warning(f"Batch job {job_id}: failed to process line — {e}")
				await job_repo.increment_processed(job_id, success=False)

		await job_repo.update_status(job_id, "DONE")


@router.get("/{log_id}")
async def get_log(log_id: uuid.UUID, db: AsyncSession = Depends(get_db)) -> JSONResponse:
	"""Retrieve a single log by ID."""
	log_repo = LogRepository(db)
	log = await log_repo.get_by_id(log_id)
	if not log:
		raise HTTPException(status_code=404, detail="Log not found")
	return JSONResponse(
		content={
			"success": True,
			"data": LogResponse.model_validate(log).model_dump(mode="json"),
			"error": None,
		}
	)


@router.get("")
async def list_logs(
	anomaly_class: str | None = Query(None),
	source_system: str | None = Query(None),
	batch_job_id: uuid.UUID | None = Query(None),
	limit: int = Query(20, ge=1, le=100),
	offset: int = Query(0, ge=0),
	db: AsyncSession = Depends(get_db),
) -> JSONResponse:
	"""List logs with optional filters and pagination."""
	log_repo = LogRepository(db)
	total, logs = await log_repo.list_logs(
		anomaly_class,
		source_system,
		limit,
		offset,
		batch_job_id=batch_job_id,
	)
<<<<<<< HEAD
	items = [LogResponse.model_validate(log).model_dump(mode="json") for log in logs]
=======
	items = [LogResponse.model_validate(l).model_dump(mode="json") for l in logs]
>>>>>>> ca0c33c (fyp0)
	return JSONResponse(
		content={"success": True, "data": {"total": total, "items": items}, "error": None}
	)