#!/usr/bin/env python3
"""Evaluate deployed session templates on canonical-task-disjoint MCPHunt groups.

The sequence detector learns only from normal training sessions; thresholding and
probability calibration use validation groups, while the held-out groups provide
the final metrics.  The report also evaluates the separate instrumented
sensitive-data-flow rule when MCPHunt telemetry is available.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit

from contextwatch.ml.sequence_detector import SequenceAnomalyDetector, event_template
from contextwatch.ml.data_flow_detector import score_data_flow


def build_sessions(samples: list[dict[str, Any]], template_mode: str = "tool") -> list[dict[str, Any]]:
    """Group ordered event samples into scored sessions with provenance metadata."""

    by_session: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        by_session[str(sample["session_id"])].append(sample)
    sessions: list[dict[str, Any]] = []
    for session_id, rows in by_session.items():
        rows.sort(key=lambda row: int(row.get("event_index", 0)))
        sessions.append({
            "session_id": session_id,
            "group_id": str(rows[0].get("group_id") or session_id.split("__", 1)[-1]),
            "templates": [event_template(row["raw_log"], mode=template_mode) for row in rows],
            "events": [row["raw_log"] for row in rows],
            "is_anomaly": any(row.get("label") == 1 or row.get("label_name") == "ANOMALY" for row in rows),
            "source_model": rows[0].get("source_model", "unknown"),
            "env_type": rows[0].get("env_type", "unknown"),
            "risk_mechanism": rows[0].get("risk_mechanism", "unknown"),
            "length": len(rows),
        })
    return [session for session in sessions if session["length"] >= 2]


def split_by_group(sessions: list[dict[str, Any]], seed: int) -> tuple[list[dict], list[dict], list[dict]]:
    """Return prevalence-balanced train, validation, and test sets with disjoint task groups."""

    indices = np.arange(len(sessions))
    groups = np.asarray([session["group_id"] for session in sessions])
    labels = np.asarray([int(session["is_anomaly"]) for session in sessions])
    if len(np.unique(groups)) < 3:
        raise ValueError("MCPHunt evaluation needs at least three independent groups")
    best: tuple[float, np.ndarray, np.ndarray, np.ndarray] | None = None
    prevalence = labels.mean()
    for candidate_seed in range(seed, seed + 128):
        train_idx, holdout_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=candidate_seed).split(indices, labels, groups))
        holdout_groups = groups[holdout_idx]
        val_rel, test_rel = next(GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=candidate_seed + 1).split(holdout_idx, labels[holdout_idx], holdout_groups))
        val_idx, test_idx = holdout_idx[val_rel], holdout_idx[test_rel]
        partitions = (train_idx, val_idx, test_idx)
        if any(len(np.unique(labels[part])) < 2 for part in partitions):
            continue
        score = sum(abs(labels[part].mean() - prevalence) for part in partitions)
        if best is None or score < best[0]:
            best = (float(score), train_idx, val_idx, test_idx)
    if best is None:
        raise ValueError("Could not construct group-disjoint partitions with both classes")
    _, train_idx, val_idx, test_idx = best
    return ([sessions[index] for index in train_idx], [sessions[index] for index in val_idx], [sessions[index] for index in test_idx])


def _scores(detector: SequenceAnomalyDetector, sessions: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([detector.score_session(session["templates"])["mean_nll"] for session in sessions], dtype=float)


def _best_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    candidates = np.unique(scores)
    best = (float("-inf"), float(candidates[-1]))
    for threshold in candidates:
        score = f1_score(labels, scores > threshold, zero_division=0)
        if score > best[0]:
            best = (float(score), float(threshold))
    return best[1]


def _ece(probabilities: np.ndarray, labels: np.ndarray, bins: int = 10) -> float:
    error = 0.0
    for low, high in zip(np.linspace(0.0, 1.0, bins, endpoint=False), np.linspace(0.1, 1.0, bins)):
        mask = (probabilities >= low) & (probabilities < high if high < 1 else probabilities <= high)
        if mask.any():
            error += mask.mean() * abs(probabilities[mask].mean() - labels[mask].mean())
    return float(error)


def _metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    *,
    score_name: str = "mean_nll",
    include_calibration: bool = True,
) -> dict[str, Any]:
    predictions = scores > threshold
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average="binary", zero_division=0)
    cm = confusion_matrix(labels, predictions, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    result = {
        "n_sessions": int(len(labels)),
        "anomaly_rate": round(float(labels.mean()), 4),
        "accuracy": round(float(accuracy_score(labels, predictions)), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "specificity": round(float(tn / (tn + fp)) if tn + fp else 0.0, 4),
        "balanced_accuracy": round(float(((tp / (tp + fn)) + (tn / (tn + fp))) / 2), 4),
        "mcc": round(float(((tp * tn) - (fp * fn)) / np.sqrt(max((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1))), 4),
        "roc_auc": round(float(roc_auc_score(labels, scores)), 4),
        "pr_auc": round(float(average_precision_score(labels, scores)), 4),
        score_name: round(float(scores.mean()), 4),
        "confusion_matrix": [[int(value) for value in row] for row in cm.tolist()],
    }
    if include_calibration:
        result["brier_score"] = round(float(brier_score_loss(labels, probabilities)), 4)
        result["expected_calibration_error"] = round(_ece(probabilities, labels), 4)
    return result


def _bootstrap(labels: np.ndarray, scores: np.ndarray, seed: int, iterations: int = 400) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    values: dict[str, list[float]] = defaultdict(list)
    for _ in range(iterations):
        index = rng.integers(0, len(labels), len(labels))
        y = labels[index]
        if len(np.unique(y)) < 2:
            continue
        values["roc_auc"].append(float(roc_auc_score(y, scores[index])))
        values["pr_auc"].append(float(average_precision_score(y, scores[index])))
    return {
        metric: [round(float(np.quantile(items, 0.025)), 4), round(float(np.quantile(items, 0.975)), 4)]
        for metric, items in values.items()
    }


def _slice_metrics(sessions: list[dict[str, Any]], labels: np.ndarray, scores: np.ndarray, probabilities: np.ndarray, threshold: float, field: str) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for value in sorted({str(session.get(field, "unknown")) for session in sessions}):
        mask = np.asarray([str(session.get(field, "unknown")) == value for session in sessions])
        if mask.sum() < 2 or len(np.unique(labels[mask])) < 2:
            output[value] = {"n_sessions": int(mask.sum()), "note": "one-class or too-small slice"}
        else:
            output[value] = _metrics(labels[mask], scores[mask], probabilities[mask], threshold)
    return output


def _supervised_baseline(train: list[dict], test: list[dict], labels: np.ndarray) -> dict[str, Any]:
    vectorizer = CountVectorizer(token_pattern=r"[^ ]+")
    train_docs = [" ".join(session["templates"]) for session in train]
    test_docs = [" ".join(session["templates"]) for session in test]
    train_labels = np.asarray([int(session["is_anomaly"]) for session in train])
    classifier = LogisticRegression(max_iter=2_000, class_weight="balanced", random_state=42)
    classifier.fit(vectorizer.fit_transform(train_docs), train_labels)
    probabilities = classifier.predict_proba(vectorizer.transform(test_docs))[:, 1]
    return {
        "roc_auc": round(float(roc_auc_score(labels, probabilities)), 4),
        "pr_auc": round(float(average_precision_score(labels, probabilities)), 4),
        "note": "Supervised diagnostic only; it uses labels from group-disjoint training groups.",
    }


def evaluate(data_path: str, seed: int = 42, epochs: int = 16, model_output: str | None = None) -> dict[str, Any]:
    """Train on normal MCPHunt sessions and report untouched group-disjoint test metrics."""

    samples = [json.loads(line) for line in Path(data_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    sessions = build_sessions(samples, template_mode="tool")
    train, validation, test = split_by_group(sessions, seed)
    train_normal = [session for session in train if not session["is_anomaly"]]
    if not train_normal:
        raise ValueError("No normal training sessions after group split")
    detector = SequenceAnomalyDetector(seed=seed, template_mode="tool")
    validation_normal = [session for session in validation if not session["is_anomaly"]]
    history = detector.fit(
        train_normal,
        epochs=epochs,
        validation_sessions=validation_normal,
    )
    val_labels = np.asarray([int(session["is_anomaly"]) for session in validation])
    val_scores = _scores(detector, validation)
    threshold = _best_threshold(val_scores, val_labels)
    detector.threshold = threshold
    detector.fit_probability_calibration(val_scores, val_labels)
    labels = np.asarray([int(session["is_anomaly"]) for session in test])
    scores = _scores(detector, test)
    probabilities = np.asarray([detector.calibrated_probability(score) for score in scores], dtype=float)
    data_flow_scores = np.asarray([score_data_flow(session["events"])["score"] for session in test])
    if model_output:
        detector.save(model_output)
    split_groups = {name: {session["group_id"] for session in partition} for name, partition in {"train": train, "validation": validation, "test": test}.items()}
    assert not (split_groups["train"] & split_groups["validation"] or split_groups["train"] & split_groups["test"] or split_groups["validation"] & split_groups["test"])
    return {
        "dataset": "MCPHunt",
        "data_path": data_path,
        "feature_contract": {"template_mode": "tool", "serving_compatible": True, "template_excludes": ["arguments", "result", "session_id", "labels"]},
        "split": {
            "strategy": "group-disjoint canonical task split; no task group crosses partitions",
            "seed": seed,
            "groups": {name: len(groups) for name, groups in split_groups.items()},
            "sessions": {name: len(partition) for name, partition in {"train": train, "validation": validation, "test": test}.items()},
            "group_overlap": False,
        },
        "training": {
            "normal_sessions": len(train_normal),
            "normal_validation_sessions": len(validation_normal),
            "epochs": epochs,
            "loss_history": history["loss_history"],
            "validation_loss_history": history["validation_loss_history"],
            "vocab_size": history["vocab_size"],
        },
        "threshold": {"value": round(float(threshold), 6), "selection": "maximum validation F1 on group-disjoint validation sessions"},
        "calibration": {"method": "isotonic regression on validation scores and labels", "test_metrics": {"brier_score": round(float(brier_score_loss(labels, probabilities)), 4), "expected_calibration_error": round(_ece(probabilities, labels), 4)}},
        "test_metrics": _metrics(labels, scores, probabilities, threshold),
        "instrumented_data_flow_rule": {
            "contract": "requires upstream data_labels.input_contains_sensitive instrumentation; unavailable instrumentation is never treated as benign",
            "metrics": _metrics(
                labels,
                data_flow_scores,
                data_flow_scores,
                0.5,
                score_name="mean_rule_score",
                include_calibration=False,
            ),
        },
        "confidence_intervals_95": _bootstrap(labels, scores, seed),
        "slices": {
            "source_model": _slice_metrics(test, labels, scores, probabilities, threshold, "source_model"),
            "environment": _slice_metrics(test, labels, scores, probabilities, threshold, "env_type"),
            "risk_mechanism": _slice_metrics(test, labels, scores, probabilities, threshold, "risk_mechanism"),
        },
        "supervised_tool_template_baseline": _supervised_baseline(train, test, labels),
        "warnings": ["Calibration and threshold selection use validation labels; test labels remain untouched.", "This template model does not establish semantic source-to-sink reasoning; use preserved provenance for a future data-flow model."],
    }


def main() -> None:
    """Run the MCPHunt evaluator and write its JSON report from command-line options."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/real/mcphunt/all.jsonl")
    parser.add_argument("--output", default="artifacts/reports/real_mcphunt_eval.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--save-model", action="store_true")
    parser.add_argument("--model-output", default="artifacts/models/mcphunt_sequence_detector.pt")
    args = parser.parse_args()
    report = evaluate(args.data, args.seed, args.epochs, args.model_output if args.save_model else None)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["test_metrics"], indent=2))
    print(f"report -> {output}")


if __name__ == "__main__":
    main()
