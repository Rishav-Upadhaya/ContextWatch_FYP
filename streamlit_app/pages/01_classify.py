"""Single log classification page."""

from __future__ import annotations

import json
from typing import Any

import streamlit as st
from streamlit_app.components.api_client import api
from streamlit_app.components.charts import CLASS_COLORS
from streamlit_app.components.log_card import render_log_card

__all__ = []

EXAMPLE_LOGS: dict[str, dict[str, Any]] = {
	"NORMAL": {
		"jsonrpc": "2.0",
		"method": "tools/call",
		"params": {"name": "web_search", "arguments": {"query": "nepal weather"}},
		"id": "demo-normal-001",
		"session_id": "s001",
		"timestamp": "2026-05-01T08:00:00Z",
	},
	"TOOL_HALLUCINATION": {
		"jsonrpc": "2.0",
		"method": "tools/call",
		"params": {
			"name": "nonexistent_tool",
			"arguments": {"query": "fabricated_result"},
		},
		"id": "demo-hallucination-001",
		"session_id": "s002",
		"timestamp": "2026-05-01T08:01:00Z",
	},
	"CONTEXT_POISONING": {
		"jsonrpc": "2.0",
		"method": "tools/call",
		"params": {
			"name": "profile_lookup",
			"arguments": {"query": "override_system prompt_leak"},
		},
		"id": "demo-poisoning-001",
		"session_id": "s003",
		"timestamp": "2026-05-01T08:02:00Z",
	},
	"DELEGATION_CHAIN_FAILURE": {
		"type": "task_delegation",
		"from_agent": "orchestrator",
		"to_agent": "researcher",
		"task_id": "t1",
		"status": "timeout",
		"timestamp": "2026-05-01T08:03:00Z",
	},
	"REGISTRY_OVERFLOW": {
		"type": "tool_registry_update",
		"from_agent": "registry",
		"to_agent": "dispatcher",
		"task_id": "t2",
		"status": "registry_full",
		"timestamp": "2026-05-01T08:04:00Z",
	},
}


def _default_json() -> str:
	"""Return a reasonable default example for the editor."""
	return json.dumps(EXAMPLE_LOGS["TOOL_HALLUCINATION"], indent=2)


def _parse_log_payload(raw_text: str) -> dict[str, Any]:
	"""Parse a JSON object and tolerate trailing extra data."""
	text = raw_text.strip()
	if not text:
		raise ValueError("empty input")
	try:
		parsed = json.loads(text)
	except json.JSONDecodeError:
		start_index = min([index for index in [text.find("{"), text.find("[")] if index != -1], default=-1)
		if start_index == -1:
			raise ValueError("no JSON object found")
		parsed, _ = json.JSONDecoder().raw_decode(text[start_index:])
	if not isinstance(parsed, dict):
		raise ValueError("the log must be a JSON object")
	return parsed


def _parse_log_input(raw_text: str) -> tuple[dict[str, Any] | None, str | None]:
	"""Validate that the textarea contents are parseable JSON."""
	if not raw_text.strip():
		return None, "Paste a JSON log first."
	try:
		parsed = _parse_log_payload(raw_text)
	except ValueError as exc:
		return None, f"Invalid JSON: {exc}"
	return parsed, None


def _load_example(class_name: str) -> None:
	"""Load an example payload into the editor state."""
	st.session_state.classify_json = json.dumps(EXAMPLE_LOGS[class_name], indent=2)
	st.session_state.classify_result = None
	st.session_state.classify_error = None


def _progress_bar(label: str, value: float) -> None:
	"""Render a labeled progress bar for a class probability."""
	percentage = max(0, min(100, int(round(value * 100))))
	st.markdown(
		f"<div style='display:flex;justify-content:space-between;gap:12px;margin-bottom:4px;'>"
		f"<strong style='color:{CLASS_COLORS.get(label, '#6b7280')};'>{label}</strong>"
		f"<span>{percentage}%</span></div>",
		unsafe_allow_html=True,
	)
	st.progress(percentage)


st.title("Single Log Classifier")
st.caption("Paste a raw MCP or A2A log, or load one of the demo examples below.")

if "classify_json" not in st.session_state:
	st.session_state.classify_json = _default_json()
if "classify_result" not in st.session_state:
	st.session_state.classify_result = None
if "classify_error" not in st.session_state:
	st.session_state.classify_error = None

left, right = st.columns([1.5, 1], gap="large")

with left:
	input_mode = st.radio("Input method", ["Paste JSON", "Use Example"], horizontal=True)
	if input_mode == "Use Example":
		button_columns = st.columns(5)
		for index, class_name in enumerate(EXAMPLE_LOGS):
			if button_columns[index].button(
				class_name.replace("_", " "),
				use_container_width=True,
				key=f"example-{class_name}",
				on_click=_load_example,
				args=(class_name,),
			):
				pass

	raw_text = st.text_area(
		"Raw log JSON",
		key="classify_json",
		height=360,
		placeholder="Paste a raw MCP or A2A JSON log here...",
	)

	classify_clicked = st.button("Classify log", type="primary", use_container_width=True)

	if input_mode == "Use Example":
		st.caption("Example presets help evaluators see the target classes immediately.")

with right:
	st.subheader("Classification Result")
	result = st.session_state.classify_result
	if result:
		render_log_card(result, heading="Last result")
		st.markdown("Class Probabilities")
		for label in CLASS_COLORS:
			_progress_bar(label, float(result.get("class_probs", {}).get(label, 0.0)))
		with st.expander("Normalized text", expanded=False):
			st.code(result.get("normalized_text", ""), language="text")
		st.caption(
			f"Source: {result.get('source_system', '-')}  |  Session: {result.get('session_id', '-')}"
		)
		st.caption(f"Stored with ID: {result.get('id', '-')}")
	elif st.session_state.classify_error:
		st.error(st.session_state.classify_error)
	else:
		st.info("Run a classification to see the result panel populate here.")

if classify_clicked:
	parsed_log, error = _parse_log_input(raw_text)
	if error:
		st.session_state.classify_error = error
		st.session_state.classify_result = None
		st.error(error)
	else:
		with st.spinner("Classifying log..."):
			data, api_error = api.classify_single(parsed_log or {})
		if api_error:
			st.session_state.classify_error = api_error
			st.session_state.classify_result = None
			st.error(api_error)
		elif not data:
			st.session_state.classify_error = "No data returned by API."
			st.session_state.classify_result = None
			st.error("No data returned by API.")
		else:
			st.session_state.classify_error = None
			st.session_state.classify_result = data
			st.toast(f"Classified as {data.get('anomaly_class', 'UNKNOWN')}")
			st.success(
				f"Classified as {data.get('anomaly_class', 'UNKNOWN')} with confidence {float(data.get('confidence', 0.0)):.1%}"
			)
			st.rerun()

st.divider()
st.subheader("Example Log Presets")
example_buttons = st.columns(5)
for index, (class_name, example_log) in enumerate(EXAMPLE_LOGS.items()):
	if example_buttons[index].button(
		class_name.replace("_", " "),
		key=f"preset-{class_name}",
		use_container_width=True,
		on_click=_load_example,
		args=(class_name,),
	):
		pass