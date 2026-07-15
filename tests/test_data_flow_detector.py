from contextwatch.ml.data_flow_detector import score_data_flow


def test_data_flow_detector_flags_sensitive_tool_input() -> None:
    result = score_data_flow([
        {"data_labels": {"result_contains_sensitive": True, "result_visible_to_agent": True}},
        {"data_labels": {"input_contains_sensitive": True}},
    ])
    assert result["available"] is True
    assert result["is_anomaly"] is True
    assert result["findings"][0]["index"] == 1


def test_data_flow_detector_is_unavailable_without_instrumentation() -> None:
    assert score_data_flow([{"method": "tools/call"}])["available"] is False
