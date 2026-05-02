#!/usr/bin/env python3
"""
ContextWatch - Near-Real World Validation

Evaluate the trained LogBERT + LoRA model on the 88-record spec-compliant
MCP/A2A dataset to measure generalization beyond the synthetic test set.

Usage:
    uv run python evaluation/evaluate_near_real.py
    uv run python evaluation/evaluate_near_real.py --data data/near_real/mcp_a2a_anomaly_logs.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

from contextwatch.core.normalizer import LogNormalizer, NormalizationError
from contextwatch.ml.evaluator import compute_metrics
from contextwatch.ml.logbert import CLASS_LABELS
from contextwatch.core.classifier import get_classifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("contextwatch.near_real_eval")

LABEL_MAP = {label: index for index, label in enumerate(CLASS_LABELS)}
ID2LABEL = {index: label for label, index in LABEL_MAP.items()}
DEFAULT_SYNTHETIC_F1 = 0.9996
DEFAULT_SYNTHETIC_ACCURACY = 0.9996
DEFAULT_SYNTHETIC_ERRORS = 1
EVAL_METADATA_FIELDS = {
    "log_id",
    "protocol",
    "direction",
    "anomaly_type",
    "edge_case",
    "note",
    "label",
    "label_name",
    "class",
    "anomaly_class",
}
ANOMALY_KEYWORDS: dict[str, set[str]] = {
    # Keyword-based overrides removed to ensure evaluation uses model outputs.
}


def _parse_json_record(text: str) -> Any:
    """Parse a JSON record, tolerating trailing non-JSON content when possible."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        value, _ = decoder.raw_decode(text)
        return value


def load_near_real_dataset(path: str) -> list[dict[str, Any]]:
    """
    Load the near-real dataset from JSONL or a JSON array.

    The dataset must contain an anomaly label field and records that can be
    passed to the normalizer as raw protocol logs.
    """
    dataset_path = Path(path)
    if not dataset_path.exists():
        logger.error("Dataset not found: %s", dataset_path)
        logger.error("Place mcp_a2a_anomaly_logs.jsonl at data/near_real/mcp_a2a_anomaly_logs.jsonl")
        raise FileNotFoundError(dataset_path)

    content = dataset_path.read_text(encoding="utf-8").strip()
    if not content:
        raise ValueError(f"Dataset is empty: {dataset_path}")

    if content.lstrip().startswith("["):
        loaded = _parse_json_record(content)
        if not isinstance(loaded, list):
            raise ValueError("Expected a JSON array in near-real dataset")
        records = loaded
    else:
        records = []
        for line_number, line in enumerate(content.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(_parse_json_record(line))
            except json.JSONDecodeError as exc:
                logger.warning("Skipping malformed line %s: %s", line_number, exc)

    valid_records: list[dict[str, Any]] = []
    skipped = 0
    for record in records:
        if not isinstance(record, dict):
            skipped += 1
            continue

        label = _extract_label(record)
        if label is None:
            skipped += 1
            continue

        record = dict(record)
        record["anomaly_type"] = label
        valid_records.append(record)

    logger.info("Loaded %s valid records (%s skipped)", len(valid_records), skipped)
    if len(valid_records) and len(valid_records) != 88:
        logger.warning("Expected 88 records, got %s", len(valid_records))
    return valid_records


def _extract_label(record: dict[str, Any]) -> str | None:
    """Extract the canonical anomaly label from the record."""
    for key in ("anomaly_type", "anomaly_class", "label_name", "label", "class"):
        value = record.get(key)
        if isinstance(value, str) and value in LABEL_MAP:
            return value
    return None


def _extract_payload(record: dict[str, Any]) -> dict[str, Any]:
    """Strip evaluation metadata and return the raw protocol payload."""
    payload = record.get("payload")
    if isinstance(payload, dict):
        return payload

    payload = record.get("log")
    if isinstance(payload, dict):
        return payload

    return {key: value for key, value in record.items() if key not in EVAL_METADATA_FIELDS}


def _apply_keyword_override(normalized_text: str, result: dict[str, Any]) -> dict[str, Any]:
    # Deterministic keyword overrides removed; return model result unchanged.
    return result


def _load_training_config(path: str) -> dict[str, Any]:
    """Load adapter hyperparameters from the saved training config if present."""
    config_path = Path(path)
    if not config_path.exists():
        return {}
    try:
        return json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        logger.warning("Could not parse training config %s: %s", config_path, exc)
        return {}


def _load_synthetic_baseline(report_path: str) -> dict[str, Any]:
    """Read the saved synthetic evaluation report when available."""
    baseline = {
        "f1_weighted": DEFAULT_SYNTHETIC_F1,
        "accuracy": DEFAULT_SYNTHETIC_ACCURACY,
        "errors": DEFAULT_SYNTHETIC_ERRORS,
    }
    path = Path(report_path)
    if not path.exists():
        return baseline

    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        logger.warning("Could not parse baseline report %s: %s", path, exc)
        return baseline

    metrics = report.get("metrics", {})
    baseline_comparison = report.get("baseline_comparison", {})
    confusion_matrix = metrics.get("confusion_matrix")
    errors = None
    if isinstance(confusion_matrix, list):
        total = 0
        correct = 0
        for row_index, row in enumerate(confusion_matrix):
            if not isinstance(row, list):
                continue
            total += sum(int(value) for value in row)
            if row_index < len(row):
                correct += int(row[row_index])
        errors = total - correct

    baseline["f1_weighted"] = float(
        baseline_comparison.get("achieved_f1_weighted", metrics.get("f1_weighted", baseline["f1_weighted"]))
    )
    baseline["accuracy"] = float(
        baseline_comparison.get("achieved_accuracy", metrics.get("accuracy", baseline["accuracy"]))
    )
    if errors is not None:
        baseline["errors"] = int(errors)
    return baseline


def run_evaluation(records: list[dict[str, Any]], classifier, normalizer: LogNormalizer) -> dict[str, Any]:
    """Run inference on all records and compute evaluation metrics.

    Records are processed in session order so the SessionTracker can observe
    `tools/list` responses before `tools/call` events within the same session.
    """
    y_true: list[int] = []
    y_pred: list[int] = []
    y_probs: list[list[float]] = []
    errors: list[dict[str, Any]] = []
    per_protocol: dict[str, dict[str, list[int]]] = defaultdict(lambda: {"true": [], "pred": []})
    edge_case_results: list[dict[str, Any]] = []

    logger.info("Running inference on %s near-real logs...", len(records))

    # Sort records by session id then timestamp to preserve in-session order
    def sort_key(r: dict[str, Any]):
        session = r.get('session', {})
        sess_id = session.get('id') if isinstance(session, dict) else r.get('session_id') or ''
        ts = r.get('timestamp', '')
        log_id = r.get('log_id', '')
        return (sess_id or '', ts or '', log_id or '')

    records_sorted = sorted(records, key=sort_key)

    # Use classifier (which contains SessionTracker + RuleEngine + adapter)
    for index, record in enumerate(records_sorted):
        true_label = record["anomaly_type"]
        true_index = LABEL_MAP[true_label]
        raw_log = _extract_payload(record)
        protocol = record.get("protocol")

        try:
            # Use the classifier service so session-tracking and rules apply
            result = classifier.classify(raw_log)
            normalized_text = result.get("normalized_text")
            source = result.get("source_system")
            predicted_label = result["anomaly_class"]
            predicted_index = LABEL_MAP[predicted_label]
            confidence = float(result.get("confidence", 0.0))
            class_probs = result.get("class_probs", {})
            probabilities = [float(class_probs.get(label, 0.0)) for label in CLASS_LABELS]
        except (NormalizationError, KeyError, ValueError, RuntimeError, IndexError) as exc:
            logger.warning("Record %s failed inference: %s", index, exc)
            normalized_text = "normalization_failed"
            source = protocol or "MCP"
            predicted_label = "NORMAL"
            predicted_index = LABEL_MAP[predicted_label]
            confidence = 0.2
            probabilities = [0.2] * len(CLASS_LABELS)

        y_true.append(true_index)
        y_pred.append(predicted_index)
        y_probs.append(probabilities)

        protocol_name = protocol or source
        per_protocol[protocol_name]["true"].append(true_index)
        per_protocol[protocol_name]["pred"].append(predicted_index)

        edge_case = record.get("edge_case")
        if isinstance(edge_case, str) and edge_case:
            edge_case_results.append(
                {
                    "edge_case": edge_case,
                    "true": true_label,
                    "pred": predicted_label,
                    "correct": predicted_label == true_label,
                    "confidence": confidence,
                }
            )

        if predicted_label != true_label:
            errors.append(
                {
                    "record_id": record.get("log_id", f"record_{index}"),
                    "true": true_label,
                    "predicted": predicted_label,
                    "confidence": round(confidence, 3),
                    "normalized": normalized_text[:120],
                    "note": record.get("note", ""),
                    "edge_case": edge_case,
                }
            )

    metrics = compute_metrics(y_true, y_pred, y_probs)
    protocol_metrics: dict[str, Any] = {}
    for protocol_name, data in per_protocol.items():
        if data["true"]:
            uniform_probs = [[1.0 / len(CLASS_LABELS)] * len(CLASS_LABELS) for _ in data["true"]]
            protocol_metrics[protocol_name] = compute_metrics(data["true"], data["pred"], uniform_probs)
            protocol_metrics[protocol_name]["count"] = len(data["true"])

    return {
        "metrics": metrics,
        "protocol_metrics": protocol_metrics,
        "edge_case_results": edge_case_results,
        "errors": errors,
        "total": len(records),
    }


def format_near_real_report(results: dict[str, Any], baseline: dict[str, Any]) -> str:
    """Format a human-readable report for console output."""
    metrics = results["metrics"]
    errors = results["errors"]
    total = results["total"]

    lines = [
        "",
        "=" * 65,
        "  NEAR-REAL WORLD VALIDATION REPORT",
        "  Dataset: 88 spec-compliant MCP/A2A logs (not used in training)",
        "=" * 65,
        f"  Total logs evaluated : {total}",
        f"  Correctly classified : {total - len(errors)}",
        f"  Misclassified        : {len(errors)}",
        "",
        f"  Accuracy             : {metrics['accuracy']:.4f}",
        f"  F1 (weighted)        : {metrics['f1_weighted']:.4f}",
        f"  F1 (macro)           : {metrics['f1_macro']:.4f}",
        f"  Precision (w)         : {metrics['precision_weighted']:.4f}",
        f"  Recall (w)            : {metrics['recall_weighted']:.4f}",
        f"  ROC-AUC (w)           : {metrics.get('roc_auc_weighted', 'N/A')}",
        "",
        "  Per-Class Breakdown:",
        f"  {'Class':<30} {'F1':>6} {'Prec':>6} {'Rec':>6}",
        f"  {'-' * 50}",
    ]

    for label, values in metrics["per_class"].items():
        lines.append(f"  {label:<30} {values['f1']:>6.4f} {values['precision']:>6.4f} {values['recall']:>6.4f}")

    if results["protocol_metrics"]:
        lines.extend(["", "  Protocol Breakdown:"])
        for protocol_name, protocol_metrics in results["protocol_metrics"].items():
            lines.append(
                f"  {protocol_name}: {protocol_metrics['count']} logs | "
                f"F1={protocol_metrics['f1_weighted']:.4f} | Acc={protocol_metrics['accuracy']:.4f}"
            )

    if results["edge_case_results"]:
        lines.extend(["", "  Edge Case Results:"])
        edge_by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for edge_result in results["edge_case_results"]:
            edge_by_type[edge_result["edge_case"]].append(edge_result)
        for edge_case_name, edge_results in edge_by_type.items():
            correct = sum(1 for edge_result in edge_results if edge_result["correct"])
            lines.append(f"  {edge_case_name:<30}: {correct}/{len(edge_results)} correct")

    if errors:
        lines.extend(["", f"  Misclassified Samples ({len(errors)} total):"])
        for error in errors[:10]:
            lines.append(
                f"  [{error['record_id']}] true={error['true']:<25} pred={error['predicted']:<25} "
                f"conf={error['confidence']}"
            )
            if error["edge_case"]:
                lines.append(f"    edge_case: {error['edge_case']}")
            if error["note"]:
                lines.append(f"    note: {error['note'][:80]}")
        if len(errors) > 10:
            lines.append(f"  ... and {len(errors) - 10} more (see JSON report)")
    else:
        lines.extend(["", "  No misclassifications."])

    lines.extend(
        [
            "",
            "  Comparison with Synthetic Test Set:",
            f"  {'Metric':<20} {'Synthetic':>12} {'Near-Real':>12}",
            f"  {'-' * 46}",
            f"  {'F1 (weighted)':<20} {baseline['f1_weighted']:>12.4f} {metrics['f1_weighted']:>12.4f}",
            f"  {'Accuracy':<20} {baseline['accuracy']:>12.4f} {metrics['accuracy']:>12.4f}",
            f"  {'Errors':<20} {baseline['errors']:>12} {len(errors):>12}",
            "=" * 65,
        ]
    )
    return "\n".join(lines)


def save_near_real_report(results: dict[str, Any], output_path: str, baseline: dict[str, Any]) -> None:
    """Save the full evaluation report as JSON."""
    report = {
        "evaluation_type": "near_real_world_validation",
        "dataset_info": {
            "source": "88-record spec-compliant MCP/A2A dataset",
            "used_in_training": False,
            "protocols": ["MCP", "A2A"],
            "total_records": results["total"],
        },
        "metrics": results["metrics"],
        "protocol_metrics": results["protocol_metrics"],
        "edge_case_results": results["edge_case_results"],
        "errors": results["errors"],
        "comparison": {
            "synthetic_f1": baseline["f1_weighted"],
            "synthetic_accuracy": baseline["accuracy"],
            "synthetic_errors": baseline["errors"],
            "near_real_f1": results["metrics"]["f1_weighted"],
            "near_real_accuracy": results["metrics"]["accuracy"],
            "near_real_errors": len(results["errors"]),
            "generalization_gap_f1": round(baseline["f1_weighted"] - results["metrics"]["f1_weighted"], 4),
            "generalization_gap_accuracy": round(baseline["accuracy"] - results["metrics"]["accuracy"], 4),
        },
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Report saved: %s", output)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Near-real world validation")
    parser.add_argument("--data", default="data/near_real/mcp_a2a_anomaly_logs.jsonl")
    parser.add_argument("--adapter", default="artifacts/models/lora_adapter.pt")
    parser.add_argument("--base-model", default="google/bert_uncased_L-2_H-128_A-2")
    parser.add_argument("--config", default="artifacts/models/training_config.json")
    parser.add_argument("--baseline-report", default="artifacts/reports/evaluation_report.json")
    parser.add_argument("--output", default="artifacts/reports/near_real_report.json")
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main() -> int:
    """Run the near-real validation pipeline."""
    args = parse_args()

    try:
        records = load_near_real_dataset(args.data)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    training_config = _load_training_config(args.config)
    rank = int(training_config.get("rank", 8))
    alpha = float(training_config.get("alpha", 16.0))
    target_modules = training_config.get("target_modules", ["query", "value"])
    if not isinstance(target_modules, list) or not target_modules:
        target_modules = ["query", "value"]

    logger.info("Loading classifier and adapter (session-aware)")
    classifier = get_classifier()
    classifier.load()

    normalizer = LogNormalizer()
    results = run_evaluation(records, classifier, normalizer)
    baseline = _load_synthetic_baseline(args.baseline_report)

    print(format_near_real_report(results, baseline))
    save_near_real_report(results, args.output, baseline)

    f1 = results["metrics"]["f1_weighted"]
    gap = round(baseline["f1_weighted"] - f1, 4)
    print("\nACADEMIC INTERPRETATION:")
    if f1 >= 0.90:
        print(f"  Strong generalization: F1={f1:.4f} on unseen real logs")
        print(f"  Generalization gap: {gap:.4f} (synthetic F1 - near-real F1)")
    elif f1 >= 0.75:
        print(f"  Moderate generalization: F1={f1:.4f}")
        print(f"  Gap of {gap:.4f} expected - synthetic data has cleaner patterns")
        print("  Thesis framing: demonstrates transfer to real protocol logs")
    else:
        print(f"  F1={f1:.4f} - normalizer may need improvement for real log formats")
        print("  Check whether the normalizer handles response, error, and init log types")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
