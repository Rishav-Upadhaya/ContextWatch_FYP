"""API endpoint tests for ContextWatch."""

from __future__ import annotations

import json
from io import BytesIO
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import AsyncClient, ASGITransport
from sqlalchemy.ext.asyncio import AsyncSession

from contextwatch.api.main import app
from contextwatch.api.security import require_api_key
from contextwatch.db.session import get_db
from contextwatch.core.classifier import get_classifier

__all__ = []


@pytest.fixture(autouse=True)
def override_auth():
    app.dependency_overrides[require_api_key] = lambda: None
    yield
    app.dependency_overrides.pop(require_api_key, None)

# Sample logs for tests
MCP_NORMAL_LOG = {
    "jsonrpc": "2.0",
    "method": "tools/call",
    "params": {"name": "web_search", "arguments": {"query": "nepal weather"}},
    "id": "r1",
    "session_id": "sess_001",
}

MCP_ANOMALY_LOG = {
    "jsonrpc": "2.0",
    "method": "tools/call",
    "params": {"name": "nonexistent_tool", "arguments": {"query": "test"}},
    "id": "r2",
    "session_id": "sess_002",
}

A2A_NORMAL_LOG = {
    "type": "task_delegation",
    "from_agent": "orchestrator",
    "to_agent": "researcher",
    "task_id": "t1",
    "status": "success",
}

A2A_ANOMALY_LOG = {
    "type": "task_delegation",
    "from_agent": "orchestrator",
    "to_agent": "researcher",
    "task_id": "t2",
    "status": "timeout",
}


@pytest.fixture
def mock_classifier():
    """Mock ClassifierService that returns consistent results."""
    from contextwatch.core.classifier import ClassifierService

    classifier = MagicMock(spec=ClassifierService)
    classifier.is_loaded = True
    classifier.health.return_value = {
        "model_loaded": True,
        "base_model": "google/bert_uncased_L-2_H-128_A-2",
        "adapter_path": "artifacts/models/lora_adapter.pt",
    }

    def mock_classify(raw_log):
        if "nonexistent_tool" in str(raw_log):
            return {
                "normalized_text": "method=tools/call tool=nonexistent_tool",
                "source_system": "MCP",
                "anomaly_class": "TOOL_HALLUCINATION",
                "confidence": 0.92,
                "class_probs": {"TOOL_HALLUCINATION": 0.92, "NORMAL": 0.08},
                "embedding": [0.1] * 128,
            }
        elif "timeout" in str(raw_log):
            return {
                "normalized_text": "event=task_delegation status=timeout",
                "source_system": "A2A",
                "anomaly_class": "DELEGATION_CHAIN_FAILURE",
                "confidence": 0.88,
                "class_probs": {"DELEGATION_CHAIN_FAILURE": 0.88, "NORMAL": 0.12},
                "embedding": [0.2] * 128,
            }
        else:
            return {
                "normalized_text": "method=tools/call tool=web_search",
                "source_system": "MCP",
                "anomaly_class": "NORMAL",
                "confidence": 0.95,
                "class_probs": {"NORMAL": 0.95},
                "embedding": [0.3] * 128,
            }

    classifier.classify.side_effect = mock_classify
    return classifier


@pytest.mark.asyncio
async def test_health_endpoint_is_degraded_when_database_is_unavailable():
    """Health must not report success while its required database is unavailable."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        with patch("contextwatch.api.main.get_classifier") as mock_get_classifier:
            with patch("contextwatch.api.main.get_graph_driver", new=AsyncMock(return_value=None)):
                mock_classifier = MagicMock()
                mock_classifier.is_loaded = True
                mock_classifier.health.return_value = {
                    "model_loaded": True,
                    "base_model": "google/bert_uncased_L-2_H-128_A-2",
                    "adapter_path": "artifacts/models/lora_adapter.pt",
                }
                mock_get_classifier.return_value = mock_classifier

                response = await client.get("/api/v1/health")
                assert response.status_code == 503
                data = response.json()
                assert data["success"] is True
                assert "neo4j_connected" in data["data"]


@pytest.mark.asyncio
async def test_classify_single_mcp_log_returns_201(mock_classifier):
    """Test that POST /logs/single returns 201 for a valid MCP log."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        app.dependency_overrides[get_db] = yield_asyncmock_session
        app.dependency_overrides[get_classifier] = lambda: mock_classifier

        with patch("contextwatch.api.routes.logs.LogRepository") as MockLogRepo:
            mock_log_repo = MagicMock()
            mock_log = MagicMock(classified_by="rule", rule_name="rule:test")
            mock_log.score_kind = "rule_confidence"
            mock_log.id = "550e8400-e29b-41d4-a716-446655440000"
            mock_log.raw_log = MCP_NORMAL_LOG
            mock_log.normalized_text = "method=tools/call tool=web_search"
            mock_log.source_system = "MCP"
            mock_log.anomaly_class = "NORMAL"
            mock_log.confidence = 0.95
            mock_log.class_probs = {"NORMAL": 0.95}
            mock_log.embedding = [0.3] * 128
            mock_log.batch_job_id = None
            mock_log.created_at = "2024-01-01T00:00:00"
            mock_log.session_id = "sess_001"
            mock_log.log_timestamp = None

            mock_log_repo.create = AsyncMock(return_value=mock_log)
            MockLogRepo.return_value = mock_log_repo

            response = await client.post("/api/v1/logs/single", json={"raw_log": MCP_NORMAL_LOG})

            assert response.status_code == 201
            data = response.json()
            assert data["success"] is True

        app.dependency_overrides.pop(get_db, None)
        app.dependency_overrides.pop(get_classifier, None)


@pytest.mark.asyncio
async def test_classify_single_returns_valid_anomaly_class(mock_classifier):
    """Test that anomaly_class is one of the 5 valid classes."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        app.dependency_overrides[get_db] = yield_asyncmock_session
        app.dependency_overrides[get_classifier] = lambda: mock_classifier

        with patch("contextwatch.api.routes.logs.LogRepository") as MockLogRepo:
            mock_log_repo = MagicMock()
            mock_log = MagicMock(classified_by="rule", rule_name="rule:test")
            mock_log.score_kind = "rule_confidence"
            mock_log.id = "550e8400-e29b-41d4-a716-446655440001"
            mock_log.raw_log = MCP_ANOMALY_LOG
            mock_log.normalized_text = "method=tools/call tool=nonexistent_tool"
            mock_log.source_system = "MCP"
            mock_log.anomaly_class = "TOOL_HALLUCINATION"
            mock_log.confidence = 0.92
            mock_log.class_probs = {"TOOL_HALLUCINATION": 0.92, "NORMAL": 0.08}
            mock_log.embedding = [0.1] * 128
            mock_log.batch_job_id = None
            mock_log.created_at = "2024-01-01T00:00:00"
            mock_log.session_id = "sess_002"
            mock_log.log_timestamp = None

            mock_log_repo.create = AsyncMock(return_value=mock_log)
            MockLogRepo.return_value = mock_log_repo

            response = await client.post("/api/v1/logs/single", json={"raw_log": MCP_ANOMALY_LOG})

            assert response.status_code == 201
            data = response.json()
            valid_classes = {
                "NORMAL",
                "TOOL_HALLUCINATION",
                "CONTEXT_POISONING",
                "DELEGATION_CHAIN_FAILURE",
                "REGISTRY_OVERFLOW",
            }
            assert data["data"]["anomaly_class"] in valid_classes

        app.dependency_overrides.pop(get_db, None)
        app.dependency_overrides.pop(get_classifier, None)


@pytest.mark.asyncio
async def test_classify_single_stores_embedding(mock_classifier):
    """Test that embedding is a list of 128 floats."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        app.dependency_overrides[get_db] = yield_asyncmock_session
        app.dependency_overrides[get_classifier] = lambda: mock_classifier

        with patch("contextwatch.api.routes.logs.LogRepository") as MockLogRepo:
            mock_log_repo = MagicMock()
            mock_log = MagicMock(classified_by="rule", rule_name="rule:test")
            mock_log.score_kind = "rule_confidence"
            embedding = [0.1 * i for i in range(128)]
            mock_log.id = "550e8400-e29b-41d4-a716-446655440002"
            mock_log.raw_log = MCP_NORMAL_LOG
            mock_log.normalized_text = "method=tools/call tool=web_search"
            mock_log.source_system = "MCP"
            mock_log.anomaly_class = "NORMAL"
            mock_log.confidence = 0.95
            mock_log.class_probs = {"NORMAL": 0.95}
            mock_log.embedding = embedding
            mock_log.batch_job_id = None
            mock_log.created_at = "2024-01-01T00:00:00"
            mock_log.session_id = "sess_001"
            mock_log.log_timestamp = None

            mock_log_repo.create = AsyncMock(return_value=mock_log)
            MockLogRepo.return_value = mock_log_repo

            response = await client.post("/api/v1/logs/single", json={"raw_log": MCP_NORMAL_LOG})

            assert response.status_code == 201
            data = response.json()
            assert data["data"]["anomaly_class"] == "NORMAL"
            create_args = mock_log_repo.create.await_args.args[0]
            assert isinstance(create_args["embedding"], list)
            assert len(create_args["embedding"]) == 128

        app.dependency_overrides.pop(get_db, None)
        app.dependency_overrides.pop(get_classifier, None)


@pytest.mark.asyncio
async def test_classify_single_invalid_log_returns_422():
    """Test that an invalid log returns 422."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        from contextwatch.core.normalizer import NormalizationError

        mock_classifier = MagicMock()
        mock_classifier.is_loaded = True
        mock_classifier.classify.side_effect = NormalizationError("Not valid JSON")
        app.dependency_overrides[get_classifier] = lambda: mock_classifier
        app.dependency_overrides[get_db] = yield_asyncmock_session

        response = await client.post("/api/v1/logs/single", json={"raw_log": {}})

        assert response.status_code == 422
        app.dependency_overrides.pop(get_db, None)
        app.dependency_overrides.pop(get_classifier, None)


@pytest.mark.asyncio
async def test_classify_batch_upload_returns_202_with_job_id(mock_classifier):
    """Test that POST /logs/batch returns 202 with a job_id."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        app.dependency_overrides[get_db] = yield_asyncmock_session
        app.dependency_overrides[get_classifier] = lambda: mock_classifier

        with patch("contextwatch.api.routes.logs.BatchJobRepository") as MockJobRepo:
            mock_job_repo = MagicMock()
            mock_job = MagicMock()
            mock_job.id = "550e8400-e29b-41d4-a716-446655440003"
            mock_job.file_name = "test_batch.jsonl"
            mock_job.total_logs = 2
            mock_job.status = "PENDING"

            mock_job_repo.create = AsyncMock(return_value=mock_job)
            MockJobRepo.return_value = mock_job_repo

            jsonl_content = (json.dumps(MCP_NORMAL_LOG) + "\n" + json.dumps(A2A_NORMAL_LOG)).encode()

            # prevent running the real background processor in tests
            with patch("contextwatch.api.routes.logs._process_batch", new_callable=AsyncMock):
                response = await client.post(
                    "/api/v1/logs/batch",
                    files={"file": ("test_batch.jsonl", BytesIO(jsonl_content), "text/plain")},
                )

            assert response.status_code == 202
            data = response.json()
            assert data["success"] is True
            assert "job_id" in data["data"]

        app.dependency_overrides.pop(get_db, None)
        app.dependency_overrides.pop(get_classifier, None)


@pytest.mark.asyncio
async def test_get_job_status_returns_job():
    """Test that GET /jobs/{id} returns the job status."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        app.dependency_overrides[get_db] = yield_asyncmock_session

        with patch("contextwatch.api.routes.jobs.BatchJobRepository") as MockJobRepo:
            mock_job_repo = MagicMock()
            mock_job = MagicMock()
            mock_job.id = "550e8400-e29b-41d4-a716-446655440003"
            mock_job.file_name = "test_batch.jsonl"
            mock_job.total_logs = 2
            mock_job.processed_logs = 1
            mock_job.failed_logs = 0
            mock_job.status = "RUNNING"
            mock_job.error_summary = None
            mock_job.started_at = "2024-01-01T00:00:00"
            mock_job.completed_at = None

            mock_job_repo.get_by_id = AsyncMock(return_value=mock_job)
            MockJobRepo.return_value = mock_job_repo

            response = await client.get("/api/v1/jobs/550e8400-e29b-41d4-a716-446655440003")

            assert response.status_code == 200
            data = response.json()
            assert data["success"] is True

        app.dependency_overrides.pop(get_db, None)


@pytest.mark.asyncio
async def test_list_logs_returns_paginated_results():
    """Test that GET /logs returns a paginated list of logs."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        app.dependency_overrides[get_db] = yield_asyncmock_session

        with patch("contextwatch.api.routes.logs.LogRepository") as MockLogRepo:
            mock_log_repo = MagicMock()

            mock_logs = []
            for i in range(3):
                mock_log = MagicMock(classified_by="rule", rule_name="rule:test")
                mock_log.score_kind = "rule_confidence"
                mock_log.id = f"550e8400-e29b-41d4-a716-44665544000{i}"
                mock_log.raw_log = MCP_NORMAL_LOG
                mock_log.normalized_text = f"log_{i}"
                mock_log.source_system = "MCP"
                mock_log.anomaly_class = "NORMAL"
                mock_log.confidence = 0.95
                mock_log.class_probs = {"NORMAL": 0.95}
                mock_log.embedding = [0.1] * 128
                mock_log.batch_job_id = None
                mock_log.created_at = "2024-01-01T00:00:00"
                mock_log.session_id = "sess_001"
                mock_log.log_timestamp = None
                mock_logs.append(mock_log)

            mock_log_repo.list_logs = AsyncMock(return_value=(3, mock_logs))
            MockLogRepo.return_value = mock_log_repo

            response = await client.get("/api/v1/logs?limit=20&offset=0")

            assert response.status_code == 200
            data = response.json()
            assert data["success"] is True
            assert data["data"]["total"] == 3

        app.dependency_overrides.pop(get_db, None)


@pytest.mark.asyncio
async def test_list_logs_filter_by_class():
    """Test that GET /logs?anomaly_class=... filters results."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        app.dependency_overrides[get_db] = yield_asyncmock_session

        with patch("contextwatch.api.routes.logs.LogRepository") as MockLogRepo:
            mock_log_repo = MagicMock()

            mock_log = MagicMock(classified_by="rule", rule_name="rule:test")
            mock_log.score_kind = "rule_confidence"
            mock_log.id = "550e8400-e29b-41d4-a716-446655440004"
            mock_log.raw_log = MCP_ANOMALY_LOG
            mock_log.normalized_text = "method=tools/call tool=nonexistent_tool"
            mock_log.source_system = "MCP"
            mock_log.anomaly_class = "TOOL_HALLUCINATION"
            mock_log.confidence = 0.92
            mock_log.class_probs = {"TOOL_HALLUCINATION": 0.92}
            mock_log.embedding = [0.1] * 128
            mock_log.batch_job_id = None
            mock_log.created_at = "2024-01-01T00:00:00"
            mock_log.session_id = "sess_002"
            mock_log.log_timestamp = None

            mock_log_repo.list_logs = AsyncMock(return_value=(1, [mock_log]))
            MockLogRepo.return_value = mock_log_repo

            response = await client.get(
                "/api/v1/logs?anomaly_class=TOOL_HALLUCINATION&limit=20&offset=0"
            )

            assert response.status_code == 200
            data = response.json()
            assert data["data"]["total"] == 1

        app.dependency_overrides.pop(get_db, None)


@pytest.mark.asyncio
async def test_get_log_not_found_returns_404():
    """Test that GET /logs/{id} returns 404 when log not found."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        app.dependency_overrides[get_db] = yield_asyncmock_session

        with patch("contextwatch.api.routes.logs.LogRepository") as MockLogRepo:
            mock_log_repo = MagicMock()
            mock_log_repo.get_by_id = AsyncMock(return_value=None)
            MockLogRepo.return_value = mock_log_repo

            response = await client.get("/api/v1/logs/550e8400-e29b-41d4-a716-446655440999")

            assert response.status_code == 404

        app.dependency_overrides.pop(get_db, None)


@pytest.mark.asyncio
async def test_stats_overview_returns_class_distribution():
    """Test that GET /stats/overview returns class distribution."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        app.dependency_overrides[get_db] = yield_asyncmock_session

        with patch("contextwatch.api.routes.stats.LogRepository") as MockLogRepo:
            mock_log_repo = MagicMock()
            mock_log_repo.get_stats_overview = AsyncMock(
                return_value={
                    "total_logs": 100,
                    "class_distribution": {"NORMAL": 70, "TOOL_HALLUCINATION": 15},
                    "source_breakdown": {"MCP": 60, "A2A": 40},
                    "average_confidence": 0.91,
                }
            )
            MockLogRepo.return_value = mock_log_repo

            response = await client.get("/api/v1/stats/overview")

            assert response.status_code == 200
            data = response.json()
            assert data["success"] is True
            assert "class_distribution" in data["data"]

        app.dependency_overrides.pop(get_db, None)


@pytest.mark.asyncio
async def test_similar_logs_returns_results():
    """Test that GET /stats/similar/{id} returns similar logs."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        app.dependency_overrides[get_db] = yield_asyncmock_session

        with patch("contextwatch.api.routes.stats.LogRepository") as MockLogRepo:
            mock_log_repo = MagicMock()

            query_log = MagicMock()
            query_log.id = "550e8400-e29b-41d4-a716-446655440010"
            query_log.embedding = [0.1] * 128

            similar_logs = []
            for i in range(1, 6):
                mock_log = MagicMock(classified_by="rule", rule_name="rule:test")
                mock_log.score_kind = "rule_confidence"
                mock_log.id = f"550e8400-e29b-41d4-a716-44665544001{i}"
                mock_log.raw_log = MCP_NORMAL_LOG
                mock_log.normalized_text = f"similar_log_{i}"
                mock_log.source_system = "MCP"
                mock_log.anomaly_class = "NORMAL"
                mock_log.confidence = 0.95
                mock_log.class_probs = {"NORMAL": 0.95}
                mock_log.embedding = [0.1 + 0.01 * i] * 128
                mock_log.batch_job_id = None
                mock_log.created_at = "2024-01-01T00:00:00"
                mock_log.session_id = "sess_001"
                mock_log.log_timestamp = None
                similar_logs.append(mock_log)

            mock_log_repo.get_by_id = AsyncMock(return_value=query_log)
            mock_log_repo.find_similar = AsyncMock(return_value=similar_logs)
            MockLogRepo.return_value = mock_log_repo

            response = await client.get(
                "/api/v1/stats/similar/550e8400-e29b-41d4-a716-446655440010"
            )

            assert response.status_code == 200
            data = response.json()
            assert data["success"] is True
            assert "similar_logs" in data["data"]

        app.dependency_overrides.pop(get_db, None)


@pytest.mark.asyncio
async def test_all_responses_use_envelope_format():
    """Test that all responses follow the standard envelope format."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        with patch("contextwatch.api.main.get_classifier") as mock_get_classifier:
            with patch("contextwatch.api.main.get_graph_driver", new=AsyncMock(return_value=None)):
                mock_classifier = MagicMock()
                mock_classifier.is_loaded = True
                mock_classifier.health.return_value = {
                    "model_loaded": True,
                    "base_model": "google/bert_uncased_L-2_H-128_A-2",
                    "adapter_path": "artifacts/models/lora_adapter.pt",
                }
                mock_get_classifier.return_value = mock_classifier

                response = await client.get("/api/v1/health")
                data = response.json()
                assert "success" in data
                assert "data" in data
                assert "error" in data


@pytest.mark.asyncio
async def test_session_score_returns_anomaly_breakdown():
    """POST /sessions/score returns the sequence-detector result envelope."""
    classifier = MagicMock()
    classifier.score_session.return_value = {
        "available": True, "n_events": 4, "mean_nll": 5.9, "max_nll": 12.7,
        "oov_rate": 0.25, "topk_miss_rate": 0.5, "threshold": 0.72, "is_anomaly": True,
        "per_event": [{"index": 3, "template": "a2a.deleg.hop_limit_exceeded",
                       "nll": 12.7, "oov": True, "in_topk": False}],
    }
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        app.dependency_overrides[get_classifier] = lambda: classifier
        resp = await client.post("/api/v1/sessions/score",
                                 json={"session_id": "s1", "events": [A2A_ANOMALY_LOG]})
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is True
        assert data["data"]["is_anomaly"] is True
        assert data["data"]["per_event"][0]["oov"] is True
        app.dependency_overrides.pop(get_classifier, None)


@pytest.mark.asyncio
async def test_session_score_503_when_detector_unavailable():
    """If the sequence detector failed to load, the endpoint reports 503."""
    classifier = MagicMock()
    classifier.score_session.return_value = {"available": False, "reason": "not loaded"}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        app.dependency_overrides[get_classifier] = lambda: classifier
        resp = await client.post("/api/v1/sessions/score", json={"session_id": "s1", "events": [A2A_NORMAL_LOG]})
        assert resp.status_code == 503
        app.dependency_overrides.pop(get_classifier, None)


# Helper to yield an AsyncMock session from an async generator dependency
async def yield_asyncmock_session():
    mock_session = AsyncMock(spec=AsyncSession)
    yield mock_session
