"""Database session management for ContextWatch."""

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from contextwatch.core.config import settings

__all__ = ["AsyncSessionLocal", "engine", "get_db"]

engine = create_async_engine(settings.DATABASE_URL, future=True, echo=False)
AsyncSessionLocal = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


async def get_db() -> AsyncSession:
    """Yield an async database session for one unit of work."""
    async with AsyncSessionLocal() as session:
        yield session