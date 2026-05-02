"""Batch upload and classification page."""

from __future__ import annotations

import csv
import io
import json
import time
from collections import Counter, defaultdict
from typing import Any

import plotly.graph_objects as go
import streamlit as st

from streamlit_app.components.api_client import api
from streamlit_app.components.charts import CLASS_COLORS, class_badge_html

__all__ = []


def _preview_lines(file_bytes: bytes, limit: int = 3) -> list[str]:
	"""Return the first few JSONL lines for preview."""
	text = file_bytes.decode("utf-8", errors="replace")
	lines = [line for line in text.splitlines() if line.strip()]
	return lines[:limit]


def _count_lines(file_bytes: bytes) -> int:
	"""Count non-empty JSONL lines."""
	text = file_bytes.decode("utf-8", errors="replace")
	return sum(1 for line in text.splitlines() if line.strip())


def _parse_jsonl_line(raw_line: str) -> tuple[dict[str, Any] | None, bool, str | None]:
	"""Parse one JSONL line and tolerate trailing extra data."""
	text = raw_line.strip()
	if not text:
		return None, False, "empty"
	try:
		parsed = json.loads(text)
		return parsed if isinstance(parsed, dict) else None, False, None
	except json.JSONDecodeError:
		start_index = min([index for index in [text.find("{"), text.find("[")] if index != -1], default=-1)
		if start_index == -1:
			return None, False, "no-json"
		try:
			parsed, end_index = json.JSONDecoder().raw_decode(text[start_index:])
		except json.JSONDecodeError:
			return None, False, "invalid"
		if not isinstance(parsed, dict):
			return None, False, "not-object"
		tail = text[start_index + end_index :].strip()
		return parsed, bool(tail), None


def _inspect_file(file_bytes: bytes) -> tuple[int, int, int, list[str]]:
	"""Count valid, recovered, and invalid lines for the upload preview."""
	text = file_bytes.decode("utf-8", errors="replace")
	valid_count = 0
	recovered_count = 0
	invalid_count = 0
	recovered_examples: list[str] = []
	for line_number, line in enumerate(text.splitlines(), start=1):
		if not line.strip():
			continue
		parsed, recovered, error = _parse_jsonl_line(line)
		if parsed is None:
			invalid_count += 1
			continue
		valid_count += 1
		if recovered:
			recovered_count += 1
			if len(recovered_examples) < 3:
				recovered_examples.append(f"Line {line_number}: trailing extra data recovered")
	return valid_count, recovered_count, invalid_count, recovered_examples


def _build_breakdown_figure(items: list[dict[str, Any]]) -> go.Figure:
	"""Create a horizontal bar chart for class breakdown."""
	counts = Counter(item.get("anomaly_class", "UNKNOWN") for item in items)
	labels = list(CLASS_COLORS.keys())
	values = [counts.get(label, 0) for label in labels]
	fig = go.Figure(
		go.Bar(
			x=values,
			y=labels,
			orientation="h",
			marker_color=[CLASS_COLORS[label] for label in labels],
		)
	)
	fig.update_layout(
		title="Class Breakdown",
		margin=dict(l=10, r=10, t=48, b=10),
		paper_bgcolor="rgba(0,0,0,0)",
		plot_bgcolor="rgba(0,0,0,0)",
	)
	return fig


def _results_csv(items: list[dict[str, Any]]) -> str:
	"""Serialize batch results to CSV."""
	buffer = io.StringIO()
	writer = csv.writer(buffer)
	writer.writerow(["session_id", "source", "anomaly_class", "confidence", "timestamp", "normalized_text"])
	for item in items:
		writer.writerow(
			[
				item.get("session_id") or "",
				item.get("source_system") or item.get("source") or "",
				item.get("anomaly_class") or "",
				f"{float(item.get('confidence') or 0.0):.4f}",
				item.get("created_at") or item.get("log_timestamp") or "",
				item.get("normalized_text") or "",
			]
		)
	return buffer.getvalue()


st.title("Batch Analysis")
st.caption("Upload a JSONL file and watch the batch job progress in real time.")

if "batch_job_id" not in st.session_state:
	st.session_state.batch_job_id = None
if "batch_file_bytes" not in st.session_state:
	st.session_state.batch_file_bytes = None
if "batch_filename" not in st.session_state:
	st.session_state.batch_filename = None

uploaded_file = st.file_uploader("Upload a JSONL file", type=["jsonl"], accept_multiple_files=False)

if uploaded_file is not None:
	file_bytes = uploaded_file.getvalue()
	line_count = _count_lines(file_bytes)
	valid_count, recovered_count, invalid_count, recovered_examples = _inspect_file(file_bytes)
	preview = _preview_lines(file_bytes)
	col_a, col_b, col_c = st.columns(3)
	col_a.metric("File name", uploaded_file.name)
	col_b.metric("Line count", line_count)
	col_c.metric("Ready", "Yes" if line_count else "No")
	status_cols = st.columns(3)
	status_cols[0].metric("Valid lines", valid_count)
	status_cols[1].metric("Recovered lines", recovered_count)
	status_cols[2].metric("Invalid lines", invalid_count)
	if recovered_examples:
		with st.expander("Recovered line notes", expanded=False):
			for message in recovered_examples:
				st.caption(message)
	with st.expander("Preview first 3 lines", expanded=False):
		for index, line in enumerate(preview, start=1):
			st.code(f"{index}: {line}", language="json")

	if st.button("Start Batch Analysis", type="primary", use_container_width=True):
		with st.spinner("Submitting batch job..."):
			data, error = api.classify_batch(file_bytes, uploaded_file.name)
		if error:
			st.error(error)
		else:
			st.session_state.batch_job_id = data.get("job_id")
			st.session_state.batch_file_bytes = file_bytes
			st.session_state.batch_filename = uploaded_file.name
			st.success(f"Batch job started: {data.get('job_id')}")
			st.rerun()

job_id = st.session_state.batch_job_id
if job_id:
	job_data, job_error = api.get_job(job_id)
	if job_error:
		st.error(job_error)
	else:
		status = job_data.get("status")
		total_logs = int(job_data.get("total_logs") or 0)
		processed_logs = int(job_data.get("processed_logs") or 0)
		failed_logs = int(job_data.get("failed_logs") or 0)
		remaining_logs = max(total_logs - processed_logs, 0)

		st.divider()
		st.subheader("Job Progress")
		metrics = st.columns(4)
		metrics[0].metric("Job ID", job_id)
		metrics[1].metric("Status", status)
		metrics[2].metric("Processed", processed_logs)
		metrics[3].metric("Failed", failed_logs)
		st.progress(int((processed_logs / total_logs) * 100) if total_logs else 0)
		st.caption(f"Remaining: {remaining_logs}")

		if status == "RUNNING":
			time.sleep(2)
			st.rerun()

		if status == "FAILED":
			st.error(
				f"Batch job failed after processing {processed_logs} of {total_logs} logs. "
				f"Failed records: {failed_logs}."
			)

		if status == "DONE":
			st.divider()
			st.subheader("Results")
			results_data, results_error = api.list_logs(batch_job_id=job_id, limit=100, offset=0)
			if results_error:
				st.error(results_error)
			else:
				items = results_data.get("items", []) if isinstance(results_data, dict) else []
				total = len(items)
				anomalies = sum(1 for item in items if item.get("anomaly_class") != "NORMAL")
				normal = total - anomalies
				anomaly_rate = (anomalies / total * 100.0) if total else 0.0
				result_metrics = st.columns(3)
				result_metrics[0].metric("Total", total)
				result_metrics[1].metric("Anomalies", f"{anomalies} ({anomaly_rate:.1f}%)")
				result_metrics[2].metric("Normal", normal)

				st.plotly_chart(_build_breakdown_figure(items), use_container_width=True)

				rows: list[dict[str, Any]] = []
				for item in items:
					rows.append(
						{
							"session_id": item.get("session_id") or "",
							"source": item.get("source_system") or item.get("source") or "",
							"anomaly_class": class_badge_html(item.get("anomaly_class") or "UNKNOWN"),
							"confidence": f"{float(item.get('confidence') or 0.0):.1%}",
							"timestamp": item.get("created_at") or item.get("log_timestamp") or "",
						}
					)

				st.dataframe(rows, use_container_width=True, hide_index=True)

				st.download_button(
					"Download Results as CSV",
					data=_results_csv(items),
					file_name=f"{st.session_state.batch_filename or 'batch_results'}.csv",
					mime="text/csv",
					use_container_width=True,
				)