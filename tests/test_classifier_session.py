from contextwatch.core.classifier import ClassifierService


def test_instrumented_data_flow_remains_available_without_sequence_artifact() -> None:
    service = ClassifierService()
    result = service.score_session([
        {"data_labels": {"result_contains_sensitive": True, "result_visible_to_agent": True}},
        {"data_labels": {"input_contains_sensitive": True}},
    ])

    assert result["available"] is True
    assert result["is_anomaly"] is True
    assert result["score_kind"] == "instrumented_data_flow_rule"
    assert result["decision_sources"] == ["instrumented_data_flow_rule"]
