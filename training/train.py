#!/usr/bin/env python3
"""ContextWatch - LogBERT + LoRA Training Script."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import subprocess
from pathlib import Path

import torch

logging.basicConfig(
	level=logging.INFO,
	format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("contextwatch.train")

__all__ = ["get_device", "parse_args", "main"]


def get_device() -> str:
	"""Detect best available device: CUDA > MPS > CPU."""
	if torch.cuda.is_available():
		arch_list = set(torch.cuda.get_arch_list())
		major, minor = torch.cuda.get_device_capability(0)
		sm_tag = f"sm_{major}{minor}"
		if sm_tag in arch_list:
			device = "cuda"
			logger.info("GPU detected: %s", torch.cuda.get_device_name(0))
		else:
			device = "cpu"
			logger.warning(
				"CUDA device %s (%s) is unsupported by this PyTorch build (%s). Falling back to CPU.",
				torch.cuda.get_device_name(0),
				sm_tag,
				sorted(arch_list),
			)
	elif torch.backends.mps.is_available():
		device = "mps"
		logger.info("Apple MPS detected")
	else:
		device = "cpu"
		logger.info("No GPU detected - using CPU (training will be slow)")
	return device


def parse_args() -> argparse.Namespace:
	"""Parse CLI arguments for training script."""
	parser = argparse.ArgumentParser(description="Train LogBERT + LoRA")
	parser.add_argument("--base-model", default="google/bert_uncased_L-2_H-128_A-2")
	parser.add_argument("--data-dir", default="data/synthetic")
	parser.add_argument("--output-dir", default="artifacts/models")
	parser.add_argument("--epochs", type=int, default=10)
	parser.add_argument("--batch-size", type=int, default=32)
	parser.add_argument("--lr", type=float, default=2e-4)
	parser.add_argument("--rank", type=int, default=8)
	parser.add_argument("--alpha", type=float, default=16.0)
	parser.add_argument("--dropout", type=float, default=0.1)
	parser.add_argument("--max-len", type=int, default=128)
	parser.add_argument("--patience", type=int, default=3)
	parser.add_argument("--warmup-steps", type=int, default=100)
	parser.add_argument("--seed", type=int, default=42)
	return parser.parse_args()


def _sha256(path: Path) -> str:
	digest = hashlib.sha256()
	with path.open("rb") as handle:
		for chunk in iter(lambda: handle.read(1 << 20), b""):
			digest.update(chunk)
	return digest.hexdigest()


def _set_seed(seed: int) -> None:
	random.seed(seed)
	torch.manual_seed(seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(seed)
		torch.backends.cudnn.deterministic = True
		torch.backends.cudnn.benchmark = False


def main() -> None:
	"""Run end-to-end training and save adapter + logs + config."""
	args = parse_args()
	_set_seed(args.seed)
	device = get_device()

	config = vars(args)
	config["device"] = device
	config["dataset_sha256"] = {
		path.name: _sha256(path)
		for path in sorted(Path(args.data_dir).glob("*.jsonl"))
	}
	try:
		config["git_revision"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
	except (OSError, subprocess.CalledProcessError):
		config["git_revision"] = None
	Path(args.output_dir).mkdir(parents=True, exist_ok=True)
	with open(f"{args.output_dir}/training_config.json", "w", encoding="utf-8") as handle:
		json.dump(config, handle, indent=2)
	logger.info("Training config: %s", config)

	from contextwatch.ml.dataset import LogDataset
	from contextwatch.ml.logbert import LogBERTAdapter
	from contextwatch.ml.trainer import LogBERTTrainer

	logger.info("Loading base model: %s", args.base_model)
	adapter = LogBERTAdapter.from_pretrained(args.base_model, device=device)
	adapter.apply_lora(r=args.rank, alpha=args.alpha, dropout=args.dropout)
	adapter.print_parameter_summary()

	logger.info("Loading dataset from: %s", args.data_dir)
	train_loader, val_loader, _ = LogDataset.get_dataloaders(
		data_dir=args.data_dir,
		tokenizer=adapter.tokenizer,
		batch_size=args.batch_size,
		max_length=args.max_len,
	)
	logger.info("Train batches: %s | Val batches: %s", len(train_loader), len(val_loader))

	trainer = LogBERTTrainer(adapter, output_dir=args.output_dir, device=device)
	best_metrics = trainer.train(
		train_loader=train_loader,
		val_loader=val_loader,
		epochs=args.epochs,
		lr=args.lr,
		warmup_steps=args.warmup_steps,
		early_stopping_patience=args.patience,
	)

	logger.info("\nTraining complete.")
	logger.info(
		"Best Val F1: %.4f at epoch %s",
		best_metrics.get("f1_weighted", 0.0),
		best_metrics.get("epoch"),
	)

	if best_metrics.get("f1_weighted", 0.0) > 0.9455:
		logger.info("BEATS BASELINE F1 (0.9455)")
	else:
		logger.warning("Below baseline F1. Consider: more epochs, higher rank, or Kaggle GPU.")
		print("\nNEXT STEP: Upload training/ and data/ to Kaggle and run with P100 GPU.")
		print("See docs/kaggle_training_guide.md")


if __name__ == "__main__":
	main()
