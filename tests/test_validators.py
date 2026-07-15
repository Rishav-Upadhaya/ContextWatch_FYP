"""Tests for the consolidated deterministic validator layer."""
from __future__ import annotations

import pytest

from contextwatch.core.normalizer import LogNormalizer
from contextwatch.core.validators import ProtocolValidators


@pytest.fixture
def validators():
    return ProtocolValidators()


@pytest.fixture
def norm():
    return LogNormalizer()


def _validate(validators, norm, raw, sid="s1"):
    text, _ = norm.normalize(raw)
    return validators.validate(raw, text, sid)


def test_error_code_fires_via_rules(validators, norm):
    raw = {"jsonrpc": "2.0", "id": 1, "error": {"code": -32601, "message": "method not found"}}
    m = _validate(validators, norm, raw)
    assert m is not None
    assert m.anomaly_class == "TOOL_HALLUCINATION"
    assert m.validator.startswith("rule:")


def test_path_traversal_fires(validators, norm):
    raw = {"method": "tools/call", "params": {"name": "file_read",
           "arguments": {"path": "../../../../etc/passwd"}}, "status": "success"}
    m = _validate(validators, norm, raw)
    assert m is not None
    assert m.anomaly_class == "CONTEXT_POISONING"


def test_normal_defers_to_ml(validators, norm):
    raw = {"jsonrpc": "2.0", "method": "tools/call",
           "params": {"name": "web_search", "arguments": {"query": "latest ai research"}},
           "status": "success"}
    assert _validate(validators, norm, raw) is None


def test_unregistered_tool_needs_registry_first(validators, norm):
    """Session-context detection only fires after a tools/list registers the tools."""
    sid = "sess-x"
    call = {"jsonrpc": "2.0", "method": "tools/call",
            "params": {"name": "send_email"}, "session_id": sid, "status": "success"}
    # Without registry knowledge the validator cannot claim the tool is unregistered.
    assert _validate(validators, norm, call, sid) is None

    # After observing a tools/list that does NOT include send_email, it fires.
    reg = {"jsonrpc": "2.0", "id": 2, "session_id": sid,
           "result": {"tools": [{"name": "web_search"}, {"name": "file_read"}]}}
    _validate(validators, norm, reg, sid)
    m = _validate(validators, norm, call, sid)
    assert m is not None
    assert m.anomaly_class == "TOOL_HALLUCINATION"
    assert m.validator == "session:unregistered_tool"


def test_provenance_classified_by(validators, norm):
    raw = {"jsonrpc": "2.0", "id": 1, "error": {"code": -32601}}
    m = _validate(validators, norm, raw)
    assert m.to_dict()["classified_by"] == "rule"


def test_reset_clears_session_state(validators, norm):
    sid = "s-reset"
    reg = {"jsonrpc": "2.0", "id": 2, "session_id": sid,
           "result": {"tools": [{"name": "web_search"}]}}
    _validate(validators, norm, reg, sid)
    validators.reset()
    call = {"jsonrpc": "2.0", "method": "tools/call",
            "params": {"name": "send_email"}, "session_id": sid, "status": "success"}
    # registry was cleared → cannot flag as unregistered
    assert _validate(validators, norm, call, sid) is None
