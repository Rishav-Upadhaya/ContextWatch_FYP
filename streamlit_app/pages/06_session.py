"""Session Anomaly — self-supervised sequence scoring.

Demonstrates POST /api/v1/sessions/score: post a whole session's ordered events
and get back one anomaly score plus a per-event surprise breakdown. The detector
was trained on NORMAL sessions only, so it flags novel, sequence-level anomalies
(broken delegation chains, registry bursts) that no per-line rule can see.
"""

from __future__ import annotations

import json
from typing import Any

import plotly.graph_objects as go
import streamlit as st

from streamlit_app.components.api_client import api

__all__ = []

# Curated example sessions (ordered event buffers).
_NORMAL = [
    {"jsonrpc": "2.0", "method": "initialize", "params": {"protocolVersion": "2025-03-26"}, "id": "r1", "session_id": "good"},
    {"jsonrpc": "2.0", "id": "r2", "session_id": "good", "result": {"tools": [{"name": "web_search"}, {"name": "file_read"}]}},
    {"jsonrpc": "2.0", "method": "tools/call", "params": {"name": "web_search", "arguments": {"query": "latest ai research"}}, "session_id": "good", "status": "success"},
    {"jsonrpc": "2.0", "method": "tools/call", "params": {"name": "file_read", "arguments": {"path": "/var/log/syslog"}}, "session_id": "good", "status": "success"},
]
_DELEGATION = [
    {"jsonrpc": "2.0", "method": "initialize", "params": {}, "id": "r1", "session_id": "bad1"},
    {"jsonrpc": "2.0", "id": "r2", "session_id": "bad1", "result": {"tools": [{"name": "web_search"}]}},
    {"type": "task_delegation", "from_agent": "orchestrator", "to_agent": "analyst", "status": "working", "hop_count": 2, "session_id": "bad1"},
    {"type": "task_delegation", "from_agent": "analyst", "to_agent": "writer", "status": "failed", "hop_count": 11, "error_code": "hop_limit_exceeded", "session_id": "bad1"},
]
_REGISTRY = [
    {"jsonrpc": "2.0", "method": "initialize", "params": {}, "id": "r1", "session_id": "bad2"},
    {"jsonrpc": "2.0", "method": "tools/register", "params": {"name": "t1"}, "session_id": "bad2", "status": "success", "reg_count": 4},
    {"jsonrpc": "2.0", "method": "tools/register", "params": {"name": "t2"}, "session_id": "bad2", "status": "error", "reg_count": 318, "error_code": "capacity_exceeded"},
    {"jsonrpc": "2.0", "method": "tools/register", "params": {"name": "t3"}, "session_id": "bad2", "status": "rate_limited", "error_code": "rate_limited"},
]
SAMPLE_SESSIONS: dict[str, list[dict[str, Any]]] = {
    "Healthy session": _NORMAL,
    "Delegation chain failure": _DELEGATION,
    "Registry overflow burst": _REGISTRY,
}

st.title("🧠 Session Anomaly Detector")
st.caption("Self-supervised sequence scoring — trained on NORMAL sessions only, so it "
           "flags novel, sequence-level anomalies a per-line rule cannot see.")

if "session_events_json" not in st.session_state:
    st.session_state.session_events_json = json.dumps(_DELEGATION, indent=2)


def _load_sample(name: str) -> None:
    st.session_state.session_events_json = json.dumps(SAMPLE_SESSIONS[name], indent=2)


st.markdown("**Load a sample session:**")
cols = st.columns(len(SAMPLE_SESSIONS))
for i, name in enumerate(SAMPLE_SESSIONS):
    cols[i].button(name, use_container_width=True, key=f"samp-{i}",
                   on_click=_load_sample, args=(name,))

events_text = st.text_area("Session events (JSON array, in order)", key="session_events_json",
                           height=280)
score_clicked = st.button("Score session", type="primary", use_container_width=True)

if score_clicked:
    try:
        events = json.loads(events_text)
        if not isinstance(events, list) or not events:
            raise ValueError("expected a non-empty JSON array of events")
    except (json.JSONDecodeError, ValueError) as exc:
        st.error(f"Invalid events JSON: {exc}")
        st.stop()

    with st.spinner("Scoring session..."):
        data, err = api.score_session(events)
    if err:
        st.error(err)
        st.stop()

    is_anom = data.get("is_anomaly")
    if is_anom:
        st.error(f"⚠️ Anomalous session (mean surprise {data['mean_nll']:.2f} > "
                 f"threshold {data.get('threshold', 0):.2f})")
    else:
        st.success(f"✅ Normal session (mean surprise {data['mean_nll']:.2f} ≤ "
                   f"threshold {data.get('threshold', 0):.2f})")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mean surprise (NLL)", f"{data['mean_nll']:.3f}")
    c2.metric("Max surprise", f"{data['max_nll']:.3f}")
    c3.metric("Out-of-vocab rate", f"{data['oov_rate']:.2f}")
    c4.metric("Events", data["n_events"])

    per_event = data.get("per_event", [])
    if per_event:
        st.markdown("**Per-event surprise** — tall bars (red = unseen-in-NORMAL template) "
                    "are the events driving the score:")
        labels = [f"{e['index']}: {e['template']}" for e in per_event]
        nlls = [e["nll"] for e in per_event]
        colors = ["#ef4444" if e["oov"] else ("#f59e0b" if not e["in_topk"] else "#22c55e")
                  for e in per_event]
        fig = go.Figure(go.Bar(x=nlls, y=labels, orientation="h",
                               marker_color=colors,
                               text=[f"{n:.2f}" for n in nlls], textposition="outside"))
        fig.update_layout(height=60 + 40 * len(per_event), margin=dict(t=10, b=10, l=10),
                          xaxis_title="surprise (negative log-likelihood)",
                          yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("🟢 expected · 🟠 unexpected (not in top-k) · 🔴 never seen in NORMAL traffic")
else:
    st.info("Load a sample or paste a session's events, then **Score session**.")
