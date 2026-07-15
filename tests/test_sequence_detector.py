"""Tests for the session-level self-supervised sequence detector."""
from __future__ import annotations

import tempfile

import pytest

from contextwatch.ml.sequence_detector import (
    SequenceAnomalyDetector,
    event_template,
    sessions_from_samples,
)


# ── template extraction ─────────────────────────────────────────────────────────
def test_template_normal_call_is_categorical():
    log = {"jsonrpc": "2.0", "method": "tools/call",
           "params": {"name": "web_search", "arguments": {"query": "anything"}},
           "status": "success"}
    # value/tool must not appear — only structural skeleton
    assert event_template(log) == "mcp.call.ok"


def test_template_healthy_statuses_collapse():
    base = {"jsonrpc": "2.0", "method": "tools/call", "params": {"name": "x"}}
    assert event_template({**base, "status": "completed"}) == "mcp.call.ok"
    assert event_template({**base, "status": "ok"}) == "mcp.call.ok"
    assert event_template({**base, "status": "flagged"}) == "mcp.call.flagged"


def test_template_error_codes():
    assert event_template({"error": {"code": -32601}}) == "mcp.err.method_not_found"
    assert event_template({"error": {"code": -32602}}) == "mcp.err.invalid_params"
    assert event_template({"error": {"code": -32603}}) == "mcp.err.internal_error"


def test_template_registry_and_delegation():
    assert event_template({"method": "tools/register", "status": "success"}) == "mcp.register.ok"
    assert event_template({"method": "tools/register", "error_code": "capacity_exceeded"}) \
        == "mcp.register.capacity_exceeded"
    assert event_template({"type": "task_delegation", "from_agent": "a", "to_agent": "b",
                           "status": "working"}) == "a2a.deleg.ok"
    assert event_template({"type": "task_delegation", "from_agent": "a", "to_agent": "b",
                           "error_code": "hop_limit_exceeded"}) == "a2a.deleg.hop_limit_exceeded"


def test_same_template_for_different_payloads():
    """Two poisoning calls with different malicious payloads share one template."""
    a = {"method": "tools/call", "params": {"name": "f", "arguments": {"q": "../../etc/passwd"}},
         "status": "success"}
    b = {"method": "tools/call", "params": {"name": "g", "arguments": {"q": "DROP TABLE x"}},
         "status": "success"}
    assert event_template(a) == event_template(b) == "mcp.call.ok"


# ── session assembly / order restoration ─────────────────────────────────────────
def _sample(sid, idx, raw, label="NORMAL"):
    return {"session_id": sid, "event_index": idx, "raw_log": raw, "label_name": label}


def test_sessions_restore_event_order():
    raws = [{"method": "initialize"}, {"result": {"tools": []}},
            {"method": "tools/call", "params": {"name": "x"}, "status": "ok"}]
    # deliberately shuffled order on disk
    samples = [_sample("s1", 2, raws[2]), _sample("s1", 0, raws[0]), _sample("s1", 1, raws[1])]
    sessions = sessions_from_samples(samples)
    assert len(sessions) == 1
    assert sessions[0]["templates"] == ["mcp.lifecycle.init", "mcp.resp.tools_list", "mcp.call.ok"]


def test_session_anomaly_flag():
    samples = [_sample("s1", 0, {"method": "tools/call", "params": {"name": "x"}}, "NORMAL"),
               _sample("s1", 1, {"error": {"code": -32601}}, "TOOL_HALLUCINATION")]
    sessions = sessions_from_samples(samples)
    assert sessions[0]["is_anomaly"] is True


# ── training + scoring + persistence ─────────────────────────────────────────────
def _toy_normal_sessions(n=60):
    out = []
    for i in range(n):
        out.append({
            "session_id": f"n{i}", "is_anomaly": False, "classes": ["NORMAL"] * 4,
            "templates": ["mcp.lifecycle.init", "mcp.resp.tools_list",
                          "mcp.call.ok", "mcp.call.ok"],
        })
    return out


def test_anomalous_session_scores_higher_than_normal():
    det = SequenceAnomalyDetector(window=3, seed=0)
    det.fit(_toy_normal_sessions(), epochs=10)
    normal = det.score_session(["mcp.lifecycle.init", "mcp.resp.tools_list", "mcp.call.ok"])
    # an unseen template (novel anomaly) must be more surprising
    anom = det.score_session(["mcp.lifecycle.init", "mcp.err.method_not_found",
                              "a2a.deleg.hop_limit_exceeded"])
    assert anom["mean_nll"] > normal["mean_nll"]
    assert anom["oov_rate"] > 0.0


def test_save_load_roundtrip():
    det = SequenceAnomalyDetector(window=3, seed=0)
    det.fit(_toy_normal_sessions(), epochs=3)
    seq = ["mcp.lifecycle.init", "mcp.call.ok", "mcp.err.method_not_found"]
    before = det.score_session(seq)["mean_nll"]
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as fh:
        det.save(fh.name)
        loaded = SequenceAnomalyDetector.load(fh.name)
    after = loaded.score_session(seq)["mean_nll"]
    assert before == pytest.approx(after, abs=1e-5)


def test_probability_calibration_persists_with_detector():
    det = SequenceAnomalyDetector(window=3, seed=0)
    det.fit(_toy_normal_sessions(), epochs=3)
    det.fit_probability_calibration([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as fh:
        det.save(fh.name)
        loaded = SequenceAnomalyDetector.load(fh.name)
    assert loaded.calibrated_probability(0.85) == pytest.approx(det.calibrated_probability(0.85))
