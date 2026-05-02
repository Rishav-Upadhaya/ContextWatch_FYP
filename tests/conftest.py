"""Shared pytest fixtures for ContextWatch."""

from __future__ import annotations

import os

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from contextwatch.db.models import Base

TEST_SCHEMA = "contextwatch_test"
DEFAULT_DATABASE_URL = "postgresql+asyncpg://contextwatch:contextwatch@localhost:5432/contextwatch"


@pytest_asyncio.fixture()
async def async_engine():
    """Create an async engine backed by a dedicated test schema."""
    database_url = os.getenv("TEST_DATABASE_URL") or os.getenv("DATABASE_URL") or DEFAULT_DATABASE_URL

    engine = create_async_engine(database_url, future=True, echo=False)
    engine = engine.execution_options(schema_translate_map={None: TEST_SCHEMA})

    async with engine.begin() as conn:
        await conn.execute(text(f"CREATE SCHEMA IF NOT EXISTS {TEST_SCHEMA}"))
        await conn.execute(text('CREATE EXTENSION IF NOT EXISTS vector'))
        await conn.run_sync(Base.metadata.create_all)

    yield engine

    async with engine.begin() as conn:
        await conn.execute(text(f"DROP SCHEMA IF EXISTS {TEST_SCHEMA} CASCADE"))

    await engine.dispose()


@pytest_asyncio.fixture()
async def db_session(async_engine):
    """Yield an async session connected to the test schema."""
    session_factory = async_sessionmaker(async_engine, class_=AsyncSession, expire_on_commit=False)
    async with session_factory() as session:
        yield session
