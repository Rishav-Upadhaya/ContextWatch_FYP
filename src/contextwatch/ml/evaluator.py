"""Evaluation metrics for ContextWatch classification."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from sklearn.metrics import (
	accuracy_score,
	confusion_matrix,
	f1_score,
	precision_score,
	recall_score,
	roc_auc_score,
)

from .logbert import CLASS_LABELS

__all__ = ["compute_metrics", "format_report", "save_report"]


def compute_metrics(y_true: list[int], y_pred: list[int], y_probs: list[list[float]]) -> dict[str, Any]:
	"""
	Compute all classification metrics.

	Args:
		y_true: Ground truth label indices
		y_pred: Predicted label indices
		y_probs: Softmax probabilities, shape (n_samples, 5)

	Returns:
		Dict with all metrics, ready to be serialized to JSON.
	"""
	y_true_arr = np.array(y_true)
	y_pred_arr = np.array(y_pred)
	y_probs_arr = np.array(y_probs)

	accuracy = accuracy_score(y_true_arr, y_pred_arr)
	f1_weighted = f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)
	f1_macro = f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)
	precision_w = precision_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)
	recall_w = recall_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)

	per_class_f1 = f1_score(y_true_arr, y_pred_arr, average=None, zero_division=0)
	per_class_precision = precision_score(y_true_arr, y_pred_arr, average=None, zero_division=0)
	per_class_recall = recall_score(y_true_arr, y_pred_arr, average=None, zero_division=0)

	per_class: dict[str, dict[str, float]] = {}
	for index, label in enumerate(CLASS_LABELS):
		per_class[label] = {
			"f1": round(float(per_class_f1[index]), 4),
			"precision": round(float(per_class_precision[index]), 4),
			"recall": round(float(per_class_recall[index]), 4),
		}

	try:
		roc_auc_ovr = roc_auc_score(y_true_arr, y_probs_arr, multi_class="ovr", average="weighted")
		per_class_roc: dict[str, float] = {}
		for index, label in enumerate(CLASS_LABELS):
			binary_true = (y_true_arr == index).astype(int)
			per_class_roc[label] = round(float(roc_auc_score(binary_true, y_probs_arr[:, index])), 4)
	except Exception:
		roc_auc_ovr = None
		per_class_roc = {}

	cm = confusion_matrix(y_true_arr, y_pred_arr).tolist()

	return {
		"accuracy": round(float(accuracy), 4),
		"f1_weighted": round(float(f1_weighted), 4),
		"f1_macro": round(float(f1_macro), 4),
		"precision_weighted": round(float(precision_w), 4),
		"recall_weighted": round(float(recall_w), 4),
		"roc_auc_weighted": round(float(roc_auc_ovr), 4) if roc_auc_ovr is not None else None,
		"per_class": per_class,
		"per_class_roc_auc": per_class_roc,
		"confusion_matrix": cm,
		"confusion_matrix_labels": CLASS_LABELS,
	}


def format_report(metrics: dict[str, Any], split: str = "test") -> str:
	"""
	Format metrics dict into a human-readable string for console output.
	Suitable for inclusion in academic documentation.
	"""
	lines = [
		f"\n{'=' * 60}",
		f"  EVALUATION REPORT - {split.upper()} SET",
		f"{'=' * 60}",
		f"  Accuracy          : {metrics['accuracy']:.4f}",
		f"  F1 (weighted)     : {metrics['f1_weighted']:.4f}",
		f"  F1 (macro)        : {metrics['f1_macro']:.4f}",
		f"  Precision (w)     : {metrics['precision_weighted']:.4f}",
		f"  Recall (w)        : {metrics['recall_weighted']:.4f}",
		f"  ROC-AUC (w)       : {metrics.get('roc_auc_weighted', 'N/A')}",
		"\n  Per-Class Breakdown:",
		f"  {'Class':<30} {'F1':>6} {'Prec':>6} {'Rec':>6} {'AUC':>6}",
		f"  {'-' * 56}",
	]
	for label, values in metrics["per_class"].items():
		auc = metrics["per_class_roc_auc"].get(label, "N/A")
		auc_str = f"{auc:.4f}" if isinstance(auc, float) else str(auc)
		lines.append(
			f"  {label:<30} {values['f1']:>6.4f} {values['precision']:>6.4f} "
			f"{values['recall']:>6.4f} {auc_str:>6}"
		)

	lines.extend(
		[
			"\n  Confusion Matrix (rows=true, cols=pred):",
			f"  Labels: {metrics['confusion_matrix_labels']}",
		]
	)
	for row in metrics["confusion_matrix"]:
		lines.append(f"  {row}")
	lines.append(f"{'=' * 60}\n")
	return "\n".join(lines)


def save_report(metrics: dict[str, Any], path: str, config: dict[str, Any] | None = None) -> None:
	"""Save evaluation report to JSON for academic submission."""
	report = {
		"metrics": metrics,
		"training_config": config or {},
		"baseline_comparison": {
			"baseline_f1_weighted": 0.9455,
			"baseline_accuracy": 0.8810,
			"target_f1_weighted": 0.9500,
			"target_accuracy": 0.9000,
			"achieved_f1_weighted": metrics["f1_weighted"],
			"achieved_accuracy": metrics["accuracy"],
			"beats_baseline_f1": metrics["f1_weighted"] > 0.9455,
			"beats_baseline_acc": metrics["accuracy"] > 0.8810,
		},
	}
	with open(path, "w", encoding="utf-8") as handle:
		json.dump(report, handle, indent=2)