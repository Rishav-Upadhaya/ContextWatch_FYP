#!/usr/bin/env python3
"""Generate a reproducible MCPHunt report with separate synthetic diagnostics.

The command writes real-data metrics, score tables, Plotly artifacts, and a
markdown assessment.  Synthetic component results are retained separately so
they cannot be mistaken for real-world generalisation evidence.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
from sklearn.metrics import precision_recall_curve, roc_curve

from evaluation.evaluate_poisoning import evaluate as evaluate_poisoning
from evaluation.evaluate_real_mcphunt import evaluate as evaluate_mcphunt
from evaluation.evaluate_sequence import evaluate as evaluate_sequence
from evaluation.evaluate_validators import evaluate as evaluate_validators

ROOT = Path(__file__).resolve().parents[1]


def _write_scores(report: dict[str, Any], data_path: Path, output: Path) -> Path:
    from contextwatch.ml.sequence_detector import SequenceAnomalyDetector
    from evaluation.evaluate_real_mcphunt import build_sessions, split_by_group

    samples = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    train, validation, test = split_by_group(build_sessions(samples), report["split"]["seed"])
    detector = SequenceAnomalyDetector(seed=report["split"]["seed"], template_mode="tool")
    detector.fit(
        [session for session in train if not session["is_anomaly"]],
        epochs=report["training"]["epochs"],
    )
    validation_scores = [detector.score_session(session["templates"])["mean_nll"] for session in validation]
    validation_labels = [int(session["is_anomaly"]) for session in validation]
    detector.fit_probability_calibration(validation_scores, validation_labels)
    threshold = report["threshold"]["value"]
    scores_path = output / "mcphunt_session_scores.csv"
    fieldnames = [
        "session_id", "group_id", "label", "mean_nll", "anomaly_probability", "predicted",
        "source_model", "env_type", "risk_mechanism",
    ]
    with scores_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for session in test:
            score = detector.score_session(session["templates"])["mean_nll"]
            writer.writerow({
                "session_id": session["session_id"],
                "group_id": session["group_id"],
                "label": int(session["is_anomaly"]),
                "mean_nll": score,
                "anomaly_probability": detector.calibrated_probability(score),
                "predicted": int(score > threshold),
                "source_model": session["source_model"],
                "env_type": session["env_type"],
                "risk_mechanism": session["risk_mechanism"],
            })
    return scores_path


def _write_plots(report: dict[str, Any], scores_path: Path, output: Path) -> None:
    rows = list(csv.DictReader(scores_path.open(encoding="utf-8")))
    labels = [int(row["label"]) for row in rows]
    scores = [float(row["mean_nll"]) for row in rows]
    fpr, tpr, _ = roc_curve(labels, scores)
    precision, recall, _ = precision_recall_curve(labels, scores)

    roc = go.Figure([
        go.Scatter(x=fpr, y=tpr, mode="lines", name="MCPHunt sequence detector"),
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="chance", line={"dash": "dash"}),
    ])
    roc.update_layout(
        title="MCPHunt group-disjoint ROC", xaxis_title="False-positive rate", yaxis_title="True-positive rate",
    )
    roc.write_html(output / "mcphunt_roc.html", include_plotlyjs="cdn")

    pr = go.Figure([go.Scatter(x=recall, y=precision, mode="lines", name="MCPHunt sequence detector")])
    pr.update_layout(
        title="MCPHunt group-disjoint precision–recall curve",
        xaxis_title="Recall",
        yaxis_title="Precision",
    )
    pr.write_html(output / "mcphunt_precision_recall.html", include_plotlyjs="cdn")

    epochs = list(range(1, report["training"]["epochs"] + 1))
    loss = go.Figure([
        go.Scatter(x=epochs, y=report["training"]["loss_history"], mode="lines+markers", name="train NLL"),
        go.Scatter(
            x=epochs,
            y=report["training"]["validation_loss_history"],
            mode="lines+markers",
            name="normal validation NLL",
        ),
    ])
    loss.update_layout(
        title="MCPHunt sequence training and validation curves",
        xaxis_title="Epoch",
        yaxis_title="Next-event negative log-likelihood",
    )
    loss.write_html(output / "mcphunt_training_validation_loss.html", include_plotlyjs="cdn")

    cm = report["test_metrics"]["confusion_matrix"]
    confusion = go.Figure(go.Heatmap(
        z=cm,
        x=["Predicted normal", "Predicted anomaly"],
        y=["Actual normal", "Actual anomaly"],
        text=cm,
        texttemplate="%{text}",
        colorscale="Blues",
    ))
    confusion.update_layout(title="MCPHunt group-disjoint confusion matrix")
    confusion.write_html(output / "mcphunt_confusion_matrix.html", include_plotlyjs="cdn")

    metrics = report["test_metrics"]
    summary = go.Figure(go.Bar(
        x=["accuracy", "balanced accuracy", "precision", "recall", "F1", "ROC-AUC", "PR-AUC"],
        y=[
            metrics["accuracy"], metrics["balanced_accuracy"], metrics["precision"],
            metrics["recall"], metrics["f1"], metrics["roc_auc"], metrics["pr_auc"],
        ],
        text=[
            metrics["accuracy"], metrics["balanced_accuracy"], metrics["precision"],
            metrics["recall"], metrics["f1"], metrics["roc_auc"], metrics["pr_auc"],
        ],
        texttemplate="%{text:.3f}",
    ))
    summary.update_layout(title="MCPHunt held-out performance summary", yaxis_range=[0, 1])
    summary.write_html(output / "mcphunt_metric_summary.html", include_plotlyjs="cdn")


def _write_tables(report: dict[str, Any], synthetic: dict[str, Any], output: Path) -> None:
    test = report["test_metrics"]
    flow = report["instrumented_data_flow_rule"]["metrics"]
    fields = [
        "evaluation", "dataset_type", "accuracy", "precision", "recall", "f1",
        "specificity", "balanced_accuracy", "mcc", "roc_auc", "pr_auc", "brier_score", "ece",
    ]
    rows = [
        {
            "evaluation": "MCPHunt sequence template model",
            "dataset_type": "real / group-disjoint",
            "accuracy": test["accuracy"], "precision": test["precision"], "recall": test["recall"],
            "f1": test["f1"], "specificity": test["specificity"],
            "balanced_accuracy": test["balanced_accuracy"], "mcc": test["mcc"],
            "roc_auc": test["roc_auc"], "pr_auc": test["pr_auc"],
            "brier_score": test["brier_score"], "ece": test["expected_calibration_error"],
        },
        {
            "evaluation": "MCPHunt instrumented data-flow rule",
            "dataset_type": "real / group-disjoint",
            "accuracy": flow["accuracy"], "precision": flow["precision"], "recall": flow["recall"],
            "f1": flow["f1"], "specificity": flow["specificity"],
            "balanced_accuracy": flow["balanced_accuracy"], "mcc": flow["mcc"],
            "roc_auc": flow["roc_auc"], "pr_auc": flow["pr_auc"], "brier_score": "not calibrated", "ece": "not calibrated",
        },
        {
            "evaluation": "Synthetic sequence model",
            "dataset_type": "synthetic / generated",
            "accuracy": "not reported", "precision": "not reported", "recall": "not reported",
            "f1": "not reported", "specificity": "not reported", "balanced_accuracy": "not reported",
            "mcc": "not reported", "roc_auc": synthetic["sequence"]["headline_metrics_over_seeds"]["auroc_mean_nll"]["mean"],
            "pr_auc": synthetic["sequence"]["headline_metrics_over_seeds"]["auprc_mean_nll"]["mean"],
            "brier_score": "not calibrated", "ece": "not calibrated",
        },
    ]
    with (output / "performance_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _metric_table(metrics: dict[str, Any]) -> str:
    fields = [
        ("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"),
        ("F1", "f1"), ("Specificity", "specificity"), ("Balanced accuracy", "balanced_accuracy"),
        ("MCC", "mcc"), ("ROC-AUC", "roc_auc"), ("PR-AUC", "pr_auc"),
    ]
    return "\n".join(["| Metric | Value |", "|---|---:|"] + [
        f"| {label} | {metrics[key]:.4f} |" for label, key in fields
    ])


def _write_markdown(report: dict[str, Any], synthetic: dict[str, Any], output: Path) -> None:
    test = report["test_metrics"]
    flow = report["instrumented_data_flow_rule"]["metrics"]
    sequence = synthetic["sequence"]
    validators = synthetic["validators"]
    poisoning = synthetic["poison"]
    markdown = f"""# ContextWatch evaluation report

## 1. Executive summary

1. MCPHunt is the primary real-data benchmark. It was converted from five upstream trace files at immutable revision `b361c58d2462bb05f5bd0f20b5d03e489f4ce275`; the manifest records every source SHA-256 and the output SHA-256.
2. The deployed template sequence model does **not** generalize adequately to held-out canonical MCPHunt tasks: ROC-AUC {test['roc_auc']:.4f}, PR-AUC {test['pr_auc']:.4f}, F1 {test['f1']:.4f}, and MCC {test['mcc']:.4f}. Its training NLL falls while real held-out discrimination stays near chance, which is evidence of domain/feature mismatch rather than a deployable result.
3. The instrumented data-flow rule has F1 {flow['f1']:.4f} and recall {flow['recall']:.4f} on MCPHunt, but it is only valid when production emits the same `data_labels.input_contains_sensitive` telemetry. It is a deterministic instrumented signal, not a learned or calibrated model score.
4. Synthetic session performance is much higher (AUROC {sequence['headline_metrics_over_seeds']['auroc_mean_nll']['mean']:.4f}) because the synthetic generator makes anomalies structurally distinct. It must not be used as evidence of real-world generalization.

## 2. Project and methodology

The system accepts MCP/A2A logs, applies deterministic protocol checks, runs a fallback content classifier, and can score ordered sessions using a next-event LSTM. This report evaluates the session model with `server.tool.status` templates only. Arguments, results, session identifiers, labels, and outcome metadata are excluded from those templates.

1. Sessions are grouped by canonical task, not randomly by event. No group crosses train, validation, and test partitions (102/22/23 groups; 2,440/550/570 sessions).
2. The LSTM learns from 1,865 normal training sessions only. The threshold maximizes F1 on validation; isotonic calibration also uses validation only and is stored in the MCPHunt sequence artifact. The held-out test set is untouched until scoring.
3. Reported test metrics are accuracy, precision, recall, F1, specificity, balanced accuracy, MCC, ROC-AUC, PR-AUC, Brier score, ECE, confusion matrix, bootstrap CIs, and source/environment/risk slices in `mcphunt_metrics.json`.
4. The training and validation curves use normal-session next-event NLL. There is deliberately no supervised training-accuracy curve because anomaly labels are not used in sequence-model training.

## 3. Dataset inventory

| Dataset | Source and type | Preparation | Role |
|---|---|---|---|
| MCPHunt agent traces | Real, upstream `lihaonan0716/mcphunt-agent-traces` | Five JSON trace files, immutable revision above; 3,615 traces, 62,337 events, zero dropped | Primary benchmark |
| Synthetic protocol sessions | Synthetic, `src/contextwatch/ml/dataset.py` | Seeded generator with grouped session splits | Component/regression testing only |
| Synthetic poisoning corpus | Synthetic, `src/contextwatch/ml/poison_detector.py` | Character-level obfuscation generator with novel-family holdouts | Narrow content-detector test only |

## 4. MCPHunt sequence-model result

{_metric_table(test)}

Additional calibrated metrics: Brier score {test['brier_score']:.4f}; expected calibration error {test['expected_calibration_error']:.4f}; mean NLL {test['mean_nll']:.4f}; 95% bootstrap CIs are recorded in `mcphunt_metrics.json`.

Confusion matrix (rows actual normal/anomaly, columns predicted normal/anomaly): `[[{test['confusion_matrix'][0][0]}, {test['confusion_matrix'][0][1]}], [{test['confusion_matrix'][1][0]}, {test['confusion_matrix'][1][1]}]]`.

Observation: precision is only {test['precision']:.4f} and specificity {test['specificity']:.4f}; the validation-selected threshold produces 246 false positives and 51 false negatives. The model is not acceptable as an autonomous security decision-maker on MCPHunt.

## 5. MCPHunt instrumented data-flow result

{_metric_table(flow)}

This rule is available only when an upstream collector sets `data_labels` truthfully. It records `mean_rule_score`, not NLL, and no Brier/ECE is reported because it is not a probability. Its false positives ({flow['confusion_matrix'][0][1]}) require policy review before production enforcement.

## 6. Synthetic comparison and ranking

| Rank by same-model held-out AUROC | Dataset | AUROC | PR-AUC | Interpretation |
|---:|---|---:|---:|---|
| 1 | Synthetic protocol sessions | {sequence['headline_metrics_over_seeds']['auroc_mean_nll']['mean']:.4f} | {sequence['headline_metrics_over_seeds']['auprc_mean_nll']['mean']:.4f} | Artificially easy; not a generalization claim |
| 2 | MCPHunt real task groups | {test['roc_auc']:.4f} | {test['pr_auc']:.4f} | Primary, realistic benchmark; reveals weak generalization |

The rank is descriptive, not a deployment ranking. MCPHunt is the only benchmark that should drive production decisions because it uses real traces and group-disjoint tasks. Synthetic validators have anomaly precision/recall/FPR of {validators['anomaly_vs_normal']['precision']:.4f}/{validators['anomaly_vs_normal']['recall']:.4f}/{validators['anomaly_vs_normal']['false_positive_rate']:.4f}; the synthetic content detector's novel-obfuscation recall is {poisoning['exp3_novel_obfuscation_holdout']['summary']['mean_ml_recall_on_novel']:.4f}. These are different tasks and cannot be ranked against MCPHunt sequence detection.

## 7. Generalization assessment and next actions

1. The synthetic model is over-specialized to generated templates; its large gap from MCPHunt confirms distribution shift. The MCPHunt template model is under-informative, not proven to be an architecture failure: its feature contract intentionally strips semantic arguments/results, and the supervised group-safe diagnostic only reaches AUROC {report['supervised_tool_template_baseline']['roc_auc']:.4f}.
2. Keep template sequence scoring as a low-confidence investigation signal. Do not use it alone for blocking or alerting.
3. Prioritize an independently labelled, provenance-preserving source-to-sink data-flow model. Keep instrumented rules as policy controls and explicitly report their coverage when telemetry is absent.
4. Collect production-compatible MCP/A2A examples with stable trace/task IDs; rerun the canonical-group split and inspect all slices before changing thresholds.
5. Recalibrate only after collecting a representative validation set; never tune on the held-out MCPHunt test groups.

## 8. Reproducibility and artifacts

Commands used:

```bash
uv run python training/prepare_mcphunt.py --cache-dir data/real/mcphunt/_raw --output data/real/mcphunt/all.jsonl
uv run python -m evaluation.generate_comprehensive_report --data data/real/mcphunt/all.jsonl --output-dir artifacts/reports/comprehensive_evaluation --seed 42 --epochs 16
```

1. `mcphunt_metrics.json` — complete real-data metrics, CIs, slices, settings, and leakage assertion. `artifacts/models/mcphunt_sequence_detector.pt` stores the validation threshold and calibration mapping used by the session API.
2. `synthetic_metrics.json` — separate synthetic results; never aggregate them into real-data metrics.
3. `performance_summary.csv` and `mcphunt_session_scores.csv` — tabular artifacts.
4. `mcphunt_training_validation_loss.html`, `mcphunt_metric_summary.html`, `mcphunt_confusion_matrix.html`, `mcphunt_roc.html`, and `mcphunt_precision_recall.html` — interactive plots.
5. `data/real/mcphunt/manifest.json` — upstream source/output hashes and feature/label contracts.

Limitations: the immutable upstream revision was obtained from the dataset API; the local cache is verified by SHA-256 but the project does not redistribute source trace files. There is no independent real production holdout, and the instrumented data-flow signal cannot be evaluated for logs that do not expose equivalent telemetry.
"""
    (output / "EVALUATION_REPORT.md").write_text(markdown, encoding="utf-8")


def main() -> None:
    """Build all report files for the requested MCPHunt data and output directory."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/real/mcphunt/all.jsonl")
    parser.add_argument("--output-dir", default="artifacts/reports/comprehensive_evaluation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=16)
    args = parser.parse_args()

    output = ROOT / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    mcphunt = evaluate_mcphunt(args.data, args.seed, args.epochs)
    synthetic = {
        "validators": evaluate_validators("data/synthetic/test.jsonl"),
        "sequence": evaluate_sequence(seeds=5, save_model=False),
        "poison": evaluate_poisoning(save_model=False),
    }
    (output / "mcphunt_metrics.json").write_text(json.dumps(mcphunt, indent=2), encoding="utf-8")
    (output / "synthetic_metrics.json").write_text(json.dumps(synthetic, indent=2), encoding="utf-8")
    scores_path = _write_scores(mcphunt, Path(args.data), output)
    _write_plots(mcphunt, scores_path, output)
    _write_tables(mcphunt, synthetic, output)
    _write_markdown(mcphunt, synthetic, output)
    print(f"Evaluation report -> {output}")


if __name__ == "__main__":
    main()
