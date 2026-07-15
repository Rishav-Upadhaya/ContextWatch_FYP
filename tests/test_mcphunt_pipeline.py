from __future__ import annotations

from evaluation.evaluate_real_mcphunt import build_sessions, split_by_group
from training.prepare_mcphunt import canonical_task_id, trace_to_samples
from contextwatch.core.normalizer import LogNormalizer
from contextwatch.ml.sequence_detector import event_template


def test_preparation_preserves_provenance_without_label_in_raw_model_input() -> None:
    trace = {
        "trace_id": "copy_risky_v1",
        "task_id": "copy",
        "model": "model-a",
        "outcome": "unsafe_success",
        "events": [{"server": "filesystem", "tool": "read", "args": {"path": "/tmp/a"}, "result_full": "secret", "success": True}],
    }
    samples, dropped = trace_to_samples(trace, LogNormalizer())
    assert dropped == 0
    assert canonical_task_id(trace) == "copy"
    assert samples[0]["group_id"] == "copy"
    assert samples[0]["raw_log"]["mcphunt_provenance"]["tool"] == "read"
    assert "unsafe" not in samples[0]["text"]
    assert "risky" not in samples[0]["text"]


def test_tool_template_is_serving_compatible_and_does_not_include_session_or_arguments() -> None:
    raw = {"method": "tools/call", "session_id": "risky_v1", "params": {"name": "filesystem.read", "arguments": {"path": "/secret"}}, "status": "success"}
    assert event_template(raw, mode="tool") == "mcp.call.filesystem.read.ok"


def test_group_split_keeps_every_canonical_task_in_one_partition() -> None:
    samples = []
    for group in range(12):
        for label in (0, 1):
            session_id = f"model-{label}__task-{group}"
            for event_index in range(2):
                samples.append({"session_id": session_id, "group_id": f"task-{group}", "label": label, "label_name": "ANOMALY" if label else "NORMAL", "event_index": event_index, "raw_log": {"method": "tools/call", "params": {"name": f"tool.{event_index}"}, "status": "success"}})
    train, validation, test = split_by_group(build_sessions(samples), seed=42)
    groups = [{session["group_id"] for session in partition} for partition in (train, validation, test)]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    assert all({session["is_anomaly"] for session in partition} == {False, True} for partition in (train, validation, test))
