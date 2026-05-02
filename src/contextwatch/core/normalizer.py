"""
ContextWatch Log Normalizer v2

Converts raw MCP (JSON-RPC 2.0) and A2A protocol logs into a canonical
text string suitable for tokenization by LogBERT.

Handles ALL log types produced by real MCP/A2A systems:
  MCP: requests, responses, error responses, initialize, notifications
  A2A: task lifecycle, AgentCard discovery, SSE streaming events

Canonical format: "key=value key=value ..." (space-separated, lowercase)
"""

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

__all__ = ['LogNormalizer', 'NormalizationError', 'parse_log_payload']


class NormalizationError(Exception):
	"""Raised when a log cannot be parsed or normalized."""
	pass


def parse_log_payload(raw_log: Any) -> dict:
	"""Parse a raw log payload into a dict, tolerating trailing extra data.

	This accepts already-parsed dicts, clean JSON strings, and JSON strings
	with trailing content such as concatenated records or debug suffixes.
	"""
	if isinstance(raw_log, dict):
		return raw_log

	if not isinstance(raw_log, str):
		raise NormalizationError(f"Log must be a dict or JSON string, got: {type(raw_log).__name__}")

	text = raw_log.strip()
	if not text:
		raise NormalizationError("Invalid JSON string: empty input")

	try:
		parsed = json.loads(text)
	except json.JSONDecodeError:
		decoder = json.JSONDecoder()
		start_index = None
		for candidate in (text.find('{'), text.find('[')):
			if candidate != -1 and (start_index is None or candidate < start_index):
				start_index = candidate
		if start_index is None:
			raise NormalizationError("Invalid JSON string: no JSON object found")
		try:
			parsed, end_index = decoder.raw_decode(text[start_index:])
		except json.JSONDecodeError as exc:
			raise NormalizationError(f"Invalid JSON string: {exc}") from exc
		if start_index > 0:
			logger.warning("Ignoring leading non-JSON text before raw log payload.")
		if text[start_index + end_index :].strip():
			logger.warning("Ignoring trailing extra data after JSON payload.")

	if not isinstance(parsed, dict):
		raise NormalizationError(f"Log must decode to a JSON object, got: {type(parsed).__name__}")

	return parsed


# ── MCP JSON-RPC 2.0 Error Codes ──────────────────────────────────────────────
MCP_ERROR_CODES = {
	-32700: 'parse_error',
	-32600: 'invalid_request',
	-32601: 'method_not_found',
	-32602: 'invalid_params',
	-32603: 'internal_error',
}

# ── MCP method category mapping ───────────────────────────────────────────────
MCP_TOOL_METHODS = {'tools/call', 'tools/list', 'tools/register'}
MCP_RESOURCE_METHODS = {'resources/read', 'resources/list', 'resources/subscribe'}
MCP_PROMPT_METHODS = {'prompts/get', 'prompts/list'}
MCP_LIFECYCLE = {'initialize', 'initialized', 'ping', 'shutdown', 'exit'}
MCP_NOTIFICATIONS = {
	'notifications/message', 'notifications/cancelled',
	'notifications/progress', 'notifications/resources/updated'
}

# ── A2A task states ───────────────────────────────────────────────────────────
A2A_TASK_STATES = {'submitted', 'working', 'completed', 'failed', 'canceled',
				   'input-required'}


class LogNormalizer:
	"""
	Normalizes raw MCP/A2A JSON logs into canonical text for LogBERT.

	Detection strategy:
	  - MCP logs: have 'jsonrpc' key OR 'method' matching MCP patterns
	  - A2A logs: have 'task' key (task lifecycle) OR 'event' key (SSE/streaming)
				OR 'skills'/'capabilities' key (AgentCard)

	Usage:
		normalizer = LogNormalizer()
		text, source = normalizer.normalize(raw_log_dict)
		# text: "method=tools/call tool=web_search ..."
		# source: "MCP" or "A2A"
	"""

	def normalize(self, raw_log: Any) -> tuple[str, str]:
		"""
		Normalize a raw log dict into (canonical_text, source_system).

		Args:
			raw_log: dict — the raw JSON log. May also be a JSON string.

		Returns:
			(normalized_text, source_system) where source_system is 'MCP' or 'A2A'

		Raises:
			NormalizationError: if the log cannot be parsed or is empty
		"""
		raw_log = parse_log_payload(raw_log)

		if not raw_log:
			raise NormalizationError(
				f"Log must be a non-empty dict, got: {type(raw_log).__name__}"
			)

		source = self._detect_source(raw_log)

		if source == 'MCP':
			text = self._normalize_mcp(raw_log)
		else:
			text = self._normalize_a2a(raw_log)

		return text.strip().lower(), source

	# ──────────────────────────────────────────────────────────────────────────
	# Source Detection
	# ──────────────────────────────────────────────────────────────────────────

	def _detect_source(self, log: dict) -> str:
		"""Detect whether this log is MCP or A2A protocol."""
		# Strong MCP indicators
		if 'jsonrpc' in log:
			return 'MCP'
		if 'method' in log and isinstance(log['method'], str):
			method = log['method']
			if ('/' in method or method in MCP_LIFECYCLE):
				return 'MCP'

		# Strong A2A indicators
		if 'task' in log and isinstance(log['task'], dict):
			return 'A2A'
		if 'event' in log and isinstance(log['event'], dict):
			return 'A2A'
		if 'skills' in log or 'capabilities' in log:
			return 'A2A'          # AgentCard
		if 'from_agent' in log or 'to_agent' in log:
			return 'A2A'

		# Fallback: check for A2A task state keys
		if 'type' in log and log.get('type') in {
			'task_delegation', 'chain_delegate', 'task_complete', 'subtask_result'
		}:
			return 'A2A'

		# Default to MCP (more common)
		return 'MCP'

	# ──────────────────────────────────────────────────────────────────────────
	# MCP Normalization
	# ──────────────────────────────────────────────────────────────────────────

	def _normalize_mcp(self, log: dict) -> str:
		"""
		Normalize any MCP JSON-RPC 2.0 log.

		Handles: requests, responses (result), error responses,
				 initialize, notifications.
		"""
		method = log.get('method', '')
		has_id = 'id' in log               # requests and responses have id
		is_notif = bool(method) and not has_id # notifications have no id

		# ── RESPONSE LOG: has id + result field, no method ────────────────────
		if 'result' in log and not method:
			return self._normalize_mcp_response(log)

		# ── ERROR RESPONSE: has id + error field ──────────────────────────────
		if 'error' in log and isinstance(log['error'], dict):
			return self._normalize_mcp_error(log)

		# ── INITIALIZE REQUEST ────────────────────────────────────────────────
		if method in {'initialize', 'initialized'}:
			return self._normalize_mcp_init(log)

		# ── NOTIFICATION ──────────────────────────────────────────────────────
		if is_notif or method in MCP_NOTIFICATIONS:
			return self._normalize_mcp_notification(log)

		# ── LIFECYCLE: ping, shutdown, exit ───────────────────────────────────
		if method in {'ping', 'shutdown', 'exit'}:
			session = self._get_session(log)
			return f"method={method} session={session} status=lifecycle"

		# ── STANDARD TOOL / RESOURCE / PROMPT REQUEST ─────────────────────────
		params = log.get('params', {}) or {}
		tool = params.get('name', 'unknown')
		args = params.get('arguments', params.get('input', {}))

		args_str = self._flatten_args(args) if isinstance(args, dict) else str(args)[:50]
		session = self._get_session(log)
		status = self._get_status(log)

		# Extra metadata fields (from synthetic data or real servers)
		extras = self._extract_extras(log)

		text = f"method={method or 'unknown'} tool={tool} args={args_str} session={session} status={status}"
		if extras:
			text += f" {extras}"
		return text

	def _normalize_mcp_response(self, log: dict) -> str:
		"""
		Normalize a successful MCP response log.
		Format: {"jsonrpc":"2.0","id":3,"result":{...}}
		"""
		result = log.get('result', {}) or {}
		session = self._get_session(log)
		log_id = str(log.get('id', 'unknown'))

		# Detect isError flag (some MCP servers use this)
		is_error = result.get('isError', False)
		status = 'error_in_result' if is_error else 'success'

		# Extract content type if available
		content = result.get('content', [])
		if isinstance(content, list) and content:
			content_type = content[0].get('type', 'unknown')
		else:
			content_type = 'unknown'

		return (
			f"method=response type=result id={log_id} "
			f"content_type={content_type} session={session} "
			f"status={status} is_error={str(is_error).lower()}"
		)

	def _normalize_mcp_error(self, log: dict) -> str:
		"""
		Normalize an MCP error response.
		Format: {"jsonrpc":"2.0","id":3,"error":{"code":-32601,"message":"..."}}
		"""
		error = log.get('error', {}) or {}
		code = error.get('code', 'unknown')
		message = str(error.get('message', 'unknown'))[:60]
		session = self._get_session(log)
		log_id = str(log.get('id', 'unknown'))
		method = log.get('method', 'unknown')

		# Map numeric code to human label
		code_label = MCP_ERROR_CODES.get(int(code) if isinstance(code, int) else -1, str(code))

		return (
			f"method={method or 'error_response'} id={log_id} "
			f"error_code={code_label} error_message={message} "
			f"session={session} status=error"
		)

	def _normalize_mcp_init(self, log: dict) -> str:
		"""
		Normalize initialize/initialized handshake logs.
		These establish the MCP session — not tool calls.
		"""
		method = log.get('method', 'initialize')
		params = log.get('params', {}) or {}
		session = self._get_session(log)

		proto_version = params.get('protocolVersion', 'unknown')
		client_name = ''
		if 'clientInfo' in params:
			client_name = params['clientInfo'].get('name', '')[:30]
		
		# initialized response has result, not params
		result = log.get('result', {}) or {}
		if result and 'protocolVersion' in result:
			proto_version = result['protocolVersion']

		return (
			f"method={method} protocol_version={proto_version} "
			f"client={client_name or 'unknown'} session={session} status=lifecycle"
		)

	def _normalize_mcp_notification(self, log: dict) -> str:
		"""
		Normalize MCP notification logs (no id field — fire and forget).
		Examples: notifications/message, notifications/cancelled
		"""
		method = log.get('method', 'notification')
		params = log.get('params', {}) or {}
		session = self._get_session(log)

		# notifications/cancelled has a reason
		reason = params.get('reason', '')[:40] if params else ''
		level = params.get('level', '')       if params else ''

		text = f"method={method} session={session} status=notification"
		if reason:
			text += f" reason={reason}"
		if level:
			text += f" level={level}"
		return text

	# ──────────────────────────────────────────────────────────────────────────
	# A2A Normalization
	# ──────────────────────────────────────────────────────────────────────────

	def _normalize_a2a(self, log: dict) -> str:
		"""
		Normalize A2A protocol logs.
		Handles: task lifecycle, AgentCard, SSE streaming events,
				 legacy task_delegation format from synthetic data.
		"""
		# ── Legacy synthetic format: type=task_delegation ─────────────────────
		if 'type' in log and 'from_agent' in log:
			return self._normalize_a2a_legacy(log)

		# ── AgentCard discovery ───────────────────────────────────────────────
		if 'skills' in log or 'capabilities' in log:
			return self._normalize_a2a_agentcard(log)

		# ── SSE streaming event ───────────────────────────────────────────────
		if 'event' in log and isinstance(log['event'], dict):
			return self._normalize_a2a_event(log)

		# ── Task lifecycle log ────────────────────────────────────────────────
		if 'task' in log and isinstance(log['task'], dict):
			return self._normalize_a2a_task(log)

		# Fallback
		session = self._get_session(log)
		return f"event=a2a_unknown session={session} status=unknown"

	def _normalize_a2a_legacy(self, log: dict) -> str:
		"""Handle the synthetic data A2A format: type, from_agent, to_agent."""
		event_type = log.get('type', 'unknown')
		from_a = log.get('from_agent', 'unknown')
		to_a = log.get('to_agent', 'unknown')
		task = log.get('task_id', log.get('task', {}).get('id', 'unknown') if isinstance(log.get('task'), dict) else 'unknown')
		status = log.get('status', 'unknown')
		hop = log.get('hop_count', '')
		resp_ms = log.get('response_time_ms', '')
		err_code = log.get('error_code', '')

		text = f"event={event_type} from={from_a} to={to_a} task={task} status={status}"
		if hop != '':
			text += f" hop_count={hop}"
		if resp_ms != '':
			text += f" response_time_ms={resp_ms}"
		if err_code:
			text += f" error_code={err_code}"
		return text

	def _normalize_a2a_task(self, log: dict) -> str:
		"""
		Normalize A2A task lifecycle log.
		Format: {"task": {"id": "...", "status": {"state": "working"}, ...}}
		"""
		task = log.get('task', {}) or {}
		task_id = task.get('id', 'unknown')
		status_obj = task.get('status', {}) or {}
		state = status_obj.get('state', 'unknown')
		session_id = task.get('sessionId', self._get_session(log))

		# Extract agent info from metadata or message
		metadata = task.get('metadata', {}) or {}
		from_agent = metadata.get('from_agent', metadata.get('agent', 'unknown'))
		
		# Error info
		error_msg = ''
		if state == 'failed':
			msg_obj = task.get('message', {}) or {}
			error_msg = str(msg_obj.get('text', msg_obj.get('content', '')))[:50]

		text = f"event=task_lifecycle task={task_id} state={state} session={session_id} from={from_agent}"
		if error_msg:
			text += f" error={error_msg}"
		return text

	def _normalize_a2a_event(self, log: dict) -> str:
		"""
		Normalize A2A SSE streaming event.
		Format: {"event": {"type": "status_update", "task_id": "...", ...}}
		"""
		event = log.get('event', {}) or {}
		event_type = event.get('type', 'unknown')
		task_id = event.get('task_id', 'unknown')
		session = self._get_session(log)

		status = ''
		payload = event.get('payload', {}) or {}
		if 'status' in payload:
			status = payload['status'].get('state', '') if isinstance(payload['status'], dict) else str(payload['status'])
		if 'status' in event:
			status_obj = event['status']
			status = status_obj.get('state', '') if isinstance(status_obj, dict) else str(status_obj)

		text = f"event={event_type} task={task_id} session={session}"
		if status:
			text += f" status={status}"
		return text

	def _normalize_a2a_agentcard(self, log: dict) -> str:
		"""
		Normalize A2A AgentCard discovery response.
		Format: {"name": "...", "skills": [...], "capabilities": {...}}
		"""
		name = log.get('name', 'unknown')[:30]
		skills = log.get('skills', [])
		n_skills = len(skills) if isinstance(skills, list) else 0
		session = self._get_session(log)

		return (
			f"event=agentcard_discovery agent={name} "
			f"skills_count={n_skills} session={session} status=discovery"
		)

	# ──────────────────────────────────────────────────────────────────────────
	# Shared Utilities
	# ──────────────────────────────────────────────────────────────────────────

	def _get_session(self, log: dict) -> str:
		"""Extract session ID from any log format."""
		# Try direct field
		for key in ['session_id', 'sessionId', 'session']:
			val = log.get(key)
			if val and isinstance(val, str):
				return val[:20]
		# Try session sub-object
		session_obj = log.get('session', {})
		if isinstance(session_obj, dict):
			return session_obj.get('id', 'unknown')[:20]
		# Try task.sessionId
		task = log.get('task', {})
		if isinstance(task, dict) and 'sessionId' in task:
			return task['sessionId'][:20]
		return 'unknown'

	def _get_status(self, log: dict) -> str:
		"""Extract status from any MCP log."""
		# Explicit status field (synthetic data)
		if 'status' in log and isinstance(log['status'], str):
			return log['status']
		# Has error → error status
		if 'error' in log and log['error']:
			return 'error'
		# Has result → success
		if 'result' in log:
			result = log['result']
			if isinstance(result, dict) and result.get('isError', False):
				return 'error_in_result'
			return 'success'
		return 'unknown'

	def _flatten_args(self, args: dict) -> str:
		"""
		Flatten argument dict to 'k1:v1,k2:v2' string.
		Truncates each value to 50 chars. Handles 1 level of nesting.
		"""
		parts = []
		for k, v in list(args.items())[:5]:    # max 5 args
			if isinstance(v, dict):
				v_str = json.dumps(v)[:40]
			elif isinstance(v, list):
				v_str = f"list[{len(v)}]"
			else:
				v_str = str(v)[:50].replace('\n', ' ').replace('\r', '')
			parts.append(f"{k}:{v_str}")
		return ','.join(parts) if parts else 'none'

	def _extract_extras(self, log: dict) -> str:
		"""
		Extract extra metadata fields present in both real and synthetic logs.
		These are the behavioral signal fields: response_src, tool_exec_id, etc.
		"""
		extra_fields = [
			'response_src', 'tool_exec_id', 'result_verified', 'confidence',
			'reg_count', 'batch_size', 'max_batch', 'reg_rate_per_min',
			'hop_count', 'response_time_ms', 'max_hops', 'error_code',
		]
		parts = []
		for field in extra_fields:
			val = log.get(field)
			if val is not None:
				parts.append(f"{field}={str(val)[:30]}")
		return ' '.join(parts)