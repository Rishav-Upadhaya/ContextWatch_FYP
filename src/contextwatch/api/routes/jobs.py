"""
GET /api/v1/jobs/{id} — batch job status polling
"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from contextwatch.api.schemas.batch import BatchJobResponse
from contextwatch.db.repository import BatchJobRepository
from contextwatch.db.session import get_db

__all__ = ["router"]

router = APIRouter(prefix="/api/v1/jobs", tags=["Jobs"])


@router.get("/{job_id}")
async def get_job(job_id: uuid.UUID, db: AsyncSession = Depends(get_db)) -> JSONResponse:
	"""Get the status of a batch job."""
	repo = BatchJobRepository(db)
	job = await repo.get_by_id(job_id)
	if not job:
		raise HTTPException(status_code=404, detail="Job not found")
	return JSONResponse(
		content={
			"success": True,
			"data": BatchJobResponse.model_validate(job).model_dump(mode="json"),
			"error": None,
		}
	)
