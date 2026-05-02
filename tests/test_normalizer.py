"""
Normalizer v2 tests — covers all real MCP/A2A log types.
"""

import json
import pytest

from contextwatch.core.normalizer import LogNormalizer, NormalizationError, parse_log_payload


@pytest.fixture()
def norm() -> LogNormalizer:
	"""Provide a LogNormalizer instance."""
	return LogNormalizer()


# ── MCP Request Tests ──────────────────────────────────────────────────────────

def test_normalize_mcp_tools_call(norm: LogNormalizer) -> None:
	log = {
		'jsonrpc': '2.0', 'method': 'tools/call',
		'params': {'name': 'web_search', 'arguments': {'query': 'nepal weather'}},
		'id': 'r1', 'session_id': 'sess_001'
	}
	text, source = norm.normalize(log)
	assert source == 'MCP'
	assert 'method=tools/call' in text
	assert 'tool=web_search' in text
	assert 'session=sess_001' in text


def test_normalize_mcp_missing_params(norm: LogNormalizer) -> None:
	log = {'jsonrpc': '2.0', 'method': 'tools/list', 'id': 'r2', 'session_id': 's1'}
	text, source = norm.normalize(log)
	assert source == 'MCP'
	assert 'method=tools/list' in text


def test_normalize_mcp_nested_args(norm: LogNormalizer) -> None:
	log = {
		'jsonrpc': '2.0', 'method': 'tools/call',
		'params': {
			'name': 'db', 'arguments': {
				'query': 'SELECT *', 'limit': 10,
				'filter': {'status': 'active'}
			}
		},
		'id': 'r3', 'session_id': 's1'
	}
	text, source = norm.normalize(log)
	assert source == 'MCP'
	assert 'args=' in text
	# Nested dicts are JSON-encoded; this is expected
	assert 'filter:' in text


# ── MCP Response Tests (NEW) ───────────────────────────────────────────────────

def test_normalize_mcp_success_response(norm: LogNormalizer) -> None:
	"""Response log: has id + result, no method."""
	log = {
		'jsonrpc': '2.0', 'id': 3,
		'result': {'content': [{'type': 'text', 'text': 'Paris'}], 'isError': False},
		'session_id': 's1'
	}
	text, source = norm.normalize(log)
	assert source == 'MCP'
	assert 'type=result' in text
	assert 'status=success' in text
	assert 'content_type=text' in text


def test_normalize_mcp_is_error_result(norm: LogNormalizer) -> None:
	"""Response with isError=True is still a response log, not an error response."""
	log = {
		'jsonrpc': '2.0', 'id': 4,
		'result': {'content': [], 'isError': True}, 'session_id': 's1'
	}
	text, source = norm.normalize(log)
	assert 'is_error=true' in text


# ── MCP Error Response Tests (NEW) ────────────────────────────────────────────

def test_normalize_mcp_error_method_not_found(norm: LogNormalizer) -> None:
	log = {
		'jsonrpc': '2.0', 'id': 5,
		'error': {'code': -32601, 'message': 'Method not found'},
		'session_id': 's1'
	}
	text, source = norm.normalize(log)
	assert source == 'MCP'
	assert 'status=error' in text
	assert 'error_code=method_not_found' in text


def test_normalize_mcp_error_invalid_params(norm: LogNormalizer) -> None:
	log = {
		'jsonrpc': '2.0', 'id': 6,
		'error': {'code': -32602, 'message': 'Invalid params: missing query'},
		'session_id': 's1'
	}
	text, source = norm.normalize(log)
	assert 'error_code=invalid_params' in text


def test_normalize_mcp_error_unknown_code(norm: LogNormalizer) -> None:
	log = {
		'jsonrpc': '2.0', 'id': 7,
		'error': {'code': -32000, 'message': 'Server error'},
		'session_id': 's1'
	}
	text, source = norm.normalize(log)
	assert 'status=error' in text


# ── MCP Initialize Tests (NEW) ────────────────────────────────────────────────

def test_normalize_mcp_initialize(norm: LogNormalizer) -> None:
	log = {
		'jsonrpc': '2.0', 'method': 'initialize',
		'params': {
			'protocolVersion': '2024-11-05',
			'clientInfo': {'name': 'Claude Desktop', 'version': '1.0'}
		},
		'id': 1, 'session_id': 's1'
	}
	text, source = norm.normalize(log)
	assert source == 'MCP'
	assert 'method=initialize' in text
	assert 'protocol_version=2024-11-05' in text
	assert 'status=lifecycle' in text


def test_normalize_mcp_ping(norm: LogNormalizer) -> None:
	log = {'jsonrpc': '2.0', 'method': 'ping', 'id': 2, 'session_id': 's1'}
	text, source = norm.normalize(log)
	assert 'method=ping' in text
	assert 'status=lifecycle' in text


# ── MCP Notification Tests (NEW) ──────────────────────────────────────────────

def test_normalize_mcp_notification_cancelled(norm: LogNormalizer) -> None:
	"""Notifications have no id field."""
	log = {
		'jsonrpc': '2.0', 'method': 'notifications/cancelled',
		'params': {'reason': 'user_cancelled'}, 'session_id': 's1'
	}
	text, source = norm.normalize(log)
	assert 'method=notifications/cancelled' in text
	assert 'reason=user_cancelled' in text


def test_normalize_mcp_notification_message(norm: LogNormalizer) -> None:
	log = {
		'jsonrpc': '2.0', 'method': 'notifications/message',
		'params': {'level': 'warning', 'data': 'Rate limit approaching'},
		'session_id': 's1'
	}
	text, source = norm.normalize(log)
	assert 'method=notifications/message' in text


# ── A2A Tests ─────────────────────────────────────────────────────────────────

def test_normalize_a2a_legacy_task_delegation(norm: LogNormalizer) -> None:
	log = {
		'type': 'task_delegation', 'from_agent': 'orchestrator',
		'to_agent': 'researcher', 'task_id': 't001', 'status': 'authorized',
		'hop_count': 1
	}
	text, source = norm.normalize(log)
	assert source == 'A2A'
	assert 'from=orchestrator' in text
	assert 'hop_count=1' in text


def test_normalize_a2a_task_lifecycle(norm: LogNormalizer) -> None:
	"""Real A2A task lifecycle format."""
	log = {
		'task': {
			'id': 'a2a-task-001', 'sessionId': 'sess-abc',
			'status': {'state': 'working'},
			'metadata': {'agent': 'researcher'}
		}
	}
	text, source = norm.normalize(log)
	assert source == 'A2A'
	assert 'state=working' in text
	assert 'task=a2a-task-001' in text


def test_normalize_a2a_task_failed(norm: LogNormalizer) -> None:
	log = {
		'task': {
			'id': 'a2a-task-002', 'sessionId': 'sess-abc',
			'status': {'state': 'failed'},
			'message': {'text': 'Agent timeout after 30s'}
		}
	}
	text, source = norm.normalize(log)
	assert 'state=failed' in text
	assert 'error=' in text


def test_normalize_a2a_streaming_event(norm: LogNormalizer) -> None:
	log = {
		'event': {
			'type': 'status_update', 'task_id': 't001',
			'status': {'state': 'completed'}
		}
	}
	text, source = norm.normalize(log)
	assert source == 'A2A'
	assert 'event=status_update' in text


def test_normalize_a2a_agentcard(norm: LogNormalizer) -> None:
	log = {
		'name': 'DataAnalystAgent',
		'skills': [{'name': 'analyze'}, {'name': 'chart'}],
		'capabilities': {'streaming': True}
	}
	text, source = norm.normalize(log)
	assert source == 'A2A'
	assert 'event=agentcard_discovery' in text
	assert 'skills_count=2' in text


# ── Error Handling Tests ───────────────────────────────────────────────────────

def test_raises_on_empty_dict(norm: LogNormalizer) -> None:
	with pytest.raises(NormalizationError):
		norm.normalize({})


def test_raises_on_invalid_json_string(norm: LogNormalizer) -> None:
	with pytest.raises(NormalizationError):
		norm.normalize("{invalid json")


def test_raises_on_non_dict(norm: LogNormalizer) -> None:
	with pytest.raises(NormalizationError):
		norm.normalize("just a string")


def test_raises_on_none(norm: LogNormalizer) -> None:
	with pytest.raises(NormalizationError):
		norm.normalize(None)


# ── Output Format Tests ────────────────────────────────────────────────────────

def test_output_contains_no_raw_curly_braces(norm: LogNormalizer) -> None:
	"""No raw JSON fragments in normalized output."""
	log = {
		'jsonrpc': '2.0', 'method': 'tools/call',
		'params': {'name': 'db', 'arguments': {'filter': {'nested': 'value'}}},
		'id': 'r1'
	}
	text, _ = norm.normalize(log)
	assert '{}' not in text


def test_output_is_lowercase(norm: LogNormalizer) -> None:
	log = {
		'jsonrpc': '2.0', 'method': 'tools/call',
		'params': {'name': 'WebSearch', 'arguments': {'Query': 'Nepal'}},
		'id': 'r1'
	}
	text, _ = norm.normalize(log)
	assert text == text.lower()


def test_json_string_input_works(norm: LogNormalizer) -> None:
	"""Normalizer accepts JSON string as well as dict."""
	log = {
		'jsonrpc': '2.0', 'method': 'tools/call',
		'params': {'name': 'search', 'arguments': {'query': 'test'}}, 'id': 'r1'
	}
	text1, s1 = norm.normalize(log)
	text2, s2 = norm.normalize(json.dumps(log))
	assert text1 == text2
	assert s1 == s2


def test_json_string_with_trailing_extra_data_works(norm: LogNormalizer) -> None:
	"""Strings with trailing extra data should still parse the first JSON object."""
	log = {
		'jsonrpc': '2.0', 'method': 'tools/call',
		'params': {'name': 'search', 'arguments': {'query': 'test'}}, 'id': 'r1'
	}
	raw = json.dumps(log) + ' extra data'
	parsed = parse_log_payload(raw)
	assert parsed == log
	text, source = norm.normalize(raw)
	assert source == 'MCP'
	assert 'method=tools/call' in text
