"""FastAPI application for ContextWatch."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text
from starlette.exceptions import HTTPException as StarletteHTTPException

from contextwatch.api.routes import jobs, logs, stats
<<<<<<< HEAD
from contextwatch.api.routes import rca
from contextwatch.core.classifier import get_classifier
from contextwatch.db.graph import close_graph_driver, get_graph_driver, init_graph_constraints
from contextwatch.db.session import AsyncSessionLocal
=======
from contextwatch.core.classifier import get_classifier
from contextwatch.core.config import settings
from contextwatch.db.session import AsyncSessionLocal, get_db
>>>>>>> ca0c33c (fyp0)

__all__ = ["app", "create_app"]

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
	"""Load model on startup, clean up on shutdown."""
	logger.info("ContextWatch starting up...")

	classifier = get_classifier()
	try:
		classifier.load()
		logger.warning("ClassifierService ready")
	except Exception:
		logger.exception("Classifier failed to load during startup; continuing in degraded mode")

<<<<<<< HEAD
	neo4j_ok = await init_graph_constraints()
	if neo4j_ok:
		logger.info("Neo4j KG ready")
	else:
		logger.warning("Neo4j unavailable — graph features disabled")

	logger.info("Application ready.")
	yield

	await close_graph_driver()
=======
	logger.info("Application ready.")
	yield

>>>>>>> ca0c33c (fyp0)
	logger.info("ContextWatch shutting down...")


def create_app() -> FastAPI:
	"""Create the FastAPI application instance."""
	app = FastAPI(
		title="ContextWatch API",
		version="1.0.0",
		description="AI-powered anomaly detection and classification API",
		lifespan=lifespan,
	)

	app.add_middleware(
		CORSMiddleware,
		allow_origins=["*"],
		allow_credentials=True,
		allow_methods=["*"],
		allow_headers=["*"],
	)

	app.include_router(logs.router)
	app.include_router(jobs.router)
	app.include_router(stats.router)
<<<<<<< HEAD
	# RCA route (per-log root cause analysis)
	app.include_router(rca.router, prefix="/api/v1", tags=["rca"])
=======
>>>>>>> ca0c33c (fyp0)

	@app.get("/api/v1/health", tags=["Health"])
	async def health_check() -> JSONResponse:
		"""Check database connectivity and return health status."""
		classifier = get_classifier()
		db_ok = False
<<<<<<< HEAD
		neo4j_ok = False
=======
>>>>>>> ca0c33c (fyp0)
		try:
			async with AsyncSessionLocal() as session:
				await session.execute(text("SELECT 1"))
			db_ok = True
		except Exception:  # pragma: no cover - defensive for infra issues
			pass

<<<<<<< HEAD
		try:
			driver = await get_graph_driver()
			if driver is not None:
				await driver.verify_connectivity()
				neo4j_ok = True
		except Exception:  # pragma: no cover - defensive for infra issues
			pass

		return JSONResponse(
			status_code=200,
=======
		return JSONResponse(
			status_code=200 if (db_ok and classifier.is_loaded) else 503,
>>>>>>> ca0c33c (fyp0)
			content={
				"success": True,
				"data": {
					"status": "ok" if (db_ok and classifier.is_loaded) else "degraded",
					"db_connected": db_ok,
<<<<<<< HEAD
					"neo4j_connected": neo4j_ok,
=======
>>>>>>> ca0c33c (fyp0)
					**classifier.health(),
				},
				"error": None,
			},
		)

	@app.exception_handler(StarletteHTTPException)
	async def http_exception_handler(
		request: Request, exc: StarletteHTTPException
	) -> JSONResponse:
		"""Return a consistent envelope for HTTP exceptions."""
		if exc.status_code == 404:
			return JSONResponse(
				status_code=404,
				content={
					"success": False,
					"data": None,
					"error": "Not Found",
				},
			)
		return JSONResponse(
			status_code=exc.status_code,
			content={
				"success": False,
				"data": None,
				"error": exc.detail,
			},
		)

	@app.exception_handler(Exception)
	async def unhandled_exception_handler(
		request: Request, exc: Exception
	) -> JSONResponse:
		"""Return a consistent envelope for 500 responses."""
		logger.exception("Unhandled exception")
		return JSONResponse(
			status_code=500,
			content={
				"success": False,
				"data": None,
				"error": "Internal Server Error",
			},
		)

	return app


app = create_app()

