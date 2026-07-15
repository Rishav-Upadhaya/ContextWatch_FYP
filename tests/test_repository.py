"""Repository layer tests for ContextWatch."""

from __future__ import annotations

from datetime import datetime

import pytest

from contextwatch.db.repository import BatchJobRepository, LogRepository

pytestmark = pytest.mark.integration


def _build_log_data(**overrides) -> dict:
    data = {
        "raw_log": {"jsonrpc": "2.0", "method": "tools/call"},
        "normalized_text": "method=tools/call tool=search args=query:nepal session=s1 status=success",
        "source_system": "MCP",
        "session_id": "s1",
        "log_timestamp": datetime.utcnow(),
        "embedding": [0.0] * 128,
        "anomaly_class": "NORMAL",
        "confidence": 0.9,
        "class_probs": {"NORMAL": 0.9},
        "batch_job_id": None,
    }
    data.update(overrides)
    return data


@pytest.mark.asyncio
async def test_create_log_and_retrieve_by_id(db_session) -> None:
    repo = LogRepository(db_session)
    created = await repo.create(_build_log_data())
    fetched = await repo.get_by_id(created.id)
    assert fetched is not None
    assert fetched.id == created.id


@pytest.mark.asyncio
async def test_list_logs_filters_by_class(db_session) -> None:
    repo = LogRepository(db_session)
    await repo.create(_build_log_data(anomaly_class="NORMAL"))
    await repo.create(_build_log_data(anomaly_class="TOOL_HALLUCINATION"))
    total, items = await repo.list_logs("NORMAL", None, limit=10, offset=0)
    assert total == 1
    assert len(items) == 1
    assert items[0].anomaly_class == "NORMAL"


@pytest.mark.asyncio
async def test_list_logs_pagination(db_session) -> None:
    repo = LogRepository(db_session)
    for idx in range(3):
        await repo.create(_build_log_data(session_id=f"s{idx}"))
    total, items = await repo.list_logs(None, None, limit=2, offset=0)
    assert total == 3
    assert len(items) == 2


@pytest.mark.asyncio
async def test_list_logs_filters_by_batch_job_id(db_session) -> None:
    repo = LogRepository(db_session)
    job_repo = BatchJobRepository(db_session)
    job = await job_repo.create("batch.jsonl", total_logs=2)
    await repo.create(_build_log_data(batch_job_id=job.id, session_id="batch-a"))
    await repo.create(_build_log_data(batch_job_id=None, session_id="batch-b"))

    total, items = await repo.list_logs(None, None, limit=10, offset=0, batch_job_id=job.id)
    assert total == 1
    assert len(items) == 1
    assert items[0].batch_job_id == job.id


@pytest.mark.asyncio
async def test_batch_job_status_transitions(db_session) -> None:
    repo = BatchJobRepository(db_session)
    job = await repo.create("logs.jsonl", total_logs=2)
    await repo.increment_processed(job.id, success=True)
    await repo.increment_processed(job.id, success=False)
    updated = await repo.update_status(job.id, "DONE", completed_at=datetime.utcnow())
    assert updated.processed_logs == 2
    assert updated.failed_logs == 1
    assert updated.status == "DONE"


@pytest.mark.asyncio
async def test_get_stats_overview_returns_correct_counts(db_session) -> None:
    repo = LogRepository(db_session)
    await repo.create(
        _build_log_data(anomaly_class="NORMAL", source_system="MCP", confidence=0.8)
    )
    await repo.create(
        _build_log_data(anomaly_class="TOOL_HALLUCINATION", source_system="A2A", confidence=0.6)
    )
    stats = await repo.get_stats_overview()
    assert stats["total_logs"] == 2
    assert stats["class_distribution"]["NORMAL"] == 1
    assert stats["class_distribution"]["TOOL_HALLUCINATION"] == 1
    assert stats["source_breakdown"]["MCP"] == 1
    assert stats["source_breakdown"]["A2A"] == 1
    assert stats["average_confidence"] == pytest.approx(0.7, rel=1e-3)
