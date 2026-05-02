#!/usr/bin/env python3
"""ContextWatch - Full Evaluation Script."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("contextwatch.evaluate")

__all__ = ["parse_args", "main"]


def parse_args() -> argparse.Namespace:
	"""Parse CLI arguments for evaluation script."""
	parser = argparse.ArgumentParser()
	parser.add_argument("--base-model", default="google/bert_uncased_L-2_H-128_A-2")
	parser.add_argument("--adapter", default="artifacts/models/lora_adapter.pt")
	parser.add_argument("--data-dir", default="data/synthetic")
	parser.add_argument("--output", default="artifacts/reports/evaluation_report.json")
	parser.add_argument("--batch-size", type=int, default=64)
	return parser.parse_args()


def main() -> None:
	"""Load trained adapter and evaluate model on test split."""
	args = parse_args()

	config_path = Path("artifacts/models/training_config.json")
	config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}

	if torch.cuda.is_available():
		arch_list = set(torch.cuda.get_arch_list())
		major, minor = torch.cuda.get_device_capability(0)
		sm_tag = f"sm_{major}{minor}"
		if sm_tag in arch_list:
			device = "cuda"
		else:
			logger.warning(
				"CUDA device %s (%s) is unsupported by this PyTorch build (%s). Falling back to CPU.",
				torch.cuda.get_device_name(0),
				sm_tag,
				sorted(arch_list),
			)
			device = "cpu"
	elif torch.backends.mps.is_available():
		device = "mps"
	else:
		device = "cpu"

	from contextwatch.ml.dataset import LogDataset
	from contextwatch.ml.evaluator import compute_metrics, format_report, save_report
	from contextwatch.ml.logbert import LogBERTAdapter

	adapter = LogBERTAdapter.from_pretrained(args.base_model, device=device)
	adapter.apply_lora(
		r=config.get("rank", 8),
		alpha=config.get("alpha", 16.0),
	)
	adapter.load_adapter(args.adapter)
	adapter.model.eval()

	_, _, test_loader = LogDataset.get_dataloaders(
		data_dir=args.data_dir,
		tokenizer=adapter.tokenizer,
		batch_size=args.batch_size,
	)

	all_preds: list[int] = []
	all_labels: list[int] = []
	all_probs: list[list[float]] = []

	with torch.no_grad():
		for batch in test_loader:
			input_ids = batch["input_ids"].to(device)
			attention_mask = batch["attention_mask"].to(device)
			token_type_ids = batch["token_type_ids"].to(device)
			labels = batch["labels"].to(device)

			logits, _ = adapter.model(input_ids, attention_mask, token_type_ids)
			probs = torch.softmax(logits, dim=-1)
			preds = torch.argmax(probs, dim=-1)

			all_preds.extend(preds.cpu().numpy().tolist())
			all_labels.extend(labels.cpu().numpy().tolist())
			all_probs.extend(probs.cpu().numpy().tolist())

	metrics = compute_metrics(all_labels, all_preds, all_probs)
	print(format_report(metrics, split="test"))

	Path(args.output).parent.mkdir(parents=True, exist_ok=True)
	save_report(metrics, args.output, config)
	logger.info("Report saved to: %s", args.output)

	passed = metrics["f1_weighted"] > 0.9455 and metrics["accuracy"] > 0.8810
	if passed:
		print("ALL TARGETS MET - model is ready for Phase 5")
	else:
		print("TARGETS NOT MET:")
		if metrics["f1_weighted"] <= 0.9455:
			print(f"  F1 {metrics['f1_weighted']:.4f} <= 0.9455 target")
		if metrics["accuracy"] <= 0.8810:
			print(f"  Accuracy {metrics['accuracy']:.4f} <= 0.8810 target")
		print("\nNEXT STEP: Upload training/ and data/ to Kaggle and run with P100 GPU.")
		print("See: docs/kaggle_training_guide.md")


if __name__ == "__main__":
	main()