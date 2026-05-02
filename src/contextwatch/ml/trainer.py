"""Training loop for LogBERT + LoRA classifier."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from .logbert import LogBERTAdapter

__all__ = ["EarlyStopping", "LogBERTTrainer"]

logger = logging.getLogger(__name__)


class EarlyStopping:
	"""
	Stops training if monitored metric does not improve for `patience` epochs.

	Args:
		patience: Number of epochs to wait before stopping
		min_delta: Minimum improvement to count as improvement
		mode: 'max' for metrics like F1 (higher is better)
	"""

	def __init__(self, patience: int = 3, min_delta: float = 0.001, mode: str = "max") -> None:
		if mode not in {"max", "min"}:
			raise ValueError("mode must be 'max' or 'min'")

		self.patience = patience
		self.min_delta = min_delta
		self.mode = mode
		self.counter = 0
		self.best_value: float | None = None
		self.should_stop = False

	def step(self, value: float) -> bool:
		"""Call after each epoch. Returns True if training should stop."""
		if self.best_value is None:
			self.best_value = value
			return False

		if self.mode == "max":
			improved = value > (self.best_value + self.min_delta)
		else:
			improved = value < (self.best_value - self.min_delta)

		if improved:
			self.best_value = value
			self.counter = 0
		else:
			self.counter += 1
			if self.counter >= self.patience:
				self.should_stop = True

		return self.should_stop


class LogBERTTrainer:
	"""
	Manages the full training lifecycle for LogBERT + LoRA.

	Args:
		adapter: LogBERTAdapter with LoRA applied
		output_dir: Directory to save checkpoints and logs
		device: 'cpu', 'cuda', or 'mps'
	"""

	def __init__(self, adapter: LogBERTAdapter, output_dir: str, device: str) -> None:
		if adapter.model is None:
			raise RuntimeError("Adapter model is not initialized. Call apply_lora first.")

		self.adapter = adapter
		self.model = adapter.model.to(device)
		self.device = device
		self.output_dir = Path(output_dir)
		self.output_dir.mkdir(parents=True, exist_ok=True)
		self.training_log: list[dict[str, Any]] = []

	def train(
		self,
		train_loader: DataLoader,
		val_loader: DataLoader,
		epochs: int = 10,
		lr: float = 2e-4,
		warmup_steps: int = 100,
		early_stopping_patience: int = 3,
	) -> dict[str, Any]:
		"""
		Full training loop. Returns best metrics dict.

		Per epoch:
		1. Forward pass on train batches
		2. Compute CrossEntropyLoss
		3. Backward pass (only LoRA + head params have grad)
		4. Optimizer step + scheduler step
		5. Validate on val_loader
		6. Log metrics
		7. Save checkpoint if best val F1
		8. Check early stopping

		Returns dict with best epoch metrics.
		"""
		trainable_params = [p for p in self.model.parameters() if p.requires_grad]
		if not trainable_params:
			raise RuntimeError("No trainable parameters found in model.")

		optimizer = AdamW(trainable_params, lr=lr, weight_decay=0.01)

		total_steps = max(1, len(train_loader) * epochs)
		warmup_steps = max(0, min(warmup_steps, total_steps - 1))

		def lr_lambda(current_step: int) -> float:
			if warmup_steps > 0 and current_step < warmup_steps:
				return float(current_step + 1) / float(max(1, warmup_steps))
			decay_steps = max(1, total_steps - warmup_steps)
			remaining = decay_steps - (current_step - warmup_steps)
			return max(0.0, float(remaining) / float(decay_steps))

		scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)

		criterion = nn.CrossEntropyLoss()
		early_stopper = EarlyStopping(patience=early_stopping_patience)
		best_val_f1 = 0.0
		best_metrics: dict[str, Any] = {}

		for epoch in range(1, epochs + 1):
			self.model.train()
			epoch_loss = 0.0
			epoch_start = time.time()

			for batch in train_loader:
				input_ids = batch["input_ids"].to(self.device)
				attention_mask = batch["attention_mask"].to(self.device)
				token_type_ids = batch["token_type_ids"].to(self.device)
				labels = batch["labels"].to(self.device)

				optimizer.zero_grad()
				logits, _ = self.model(input_ids, attention_mask, token_type_ids)
				loss = criterion(logits, labels)
				loss.backward()

				nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)

				optimizer.step()
				scheduler.step()
				epoch_loss += loss.item()

			avg_train_loss = epoch_loss / max(1, len(train_loader))

			val_metrics = self._evaluate(val_loader, criterion)
			val_f1 = float(val_metrics["f1_weighted"])

			epoch_duration = time.time() - epoch_start

			epoch_log = {
				"epoch": epoch,
				"train_loss": round(avg_train_loss, 4),
				"val_loss": round(float(val_metrics["loss"]), 4),
				"val_f1": round(val_f1, 4),
				"val_accuracy": round(float(val_metrics["accuracy"]), 4),
				"duration_sec": round(epoch_duration, 1),
			}
			self.training_log.append(epoch_log)
			self._print_epoch(epoch_log)

			if val_f1 > best_val_f1:
				best_val_f1 = val_f1
				best_metrics = dict(val_metrics)
				best_metrics["epoch"] = epoch
				self.adapter.save_adapter(str(self.output_dir / "lora_adapter.pt"))
				logger.info("  New best model saved (val F1=%.4f)", val_f1)

			if early_stopper.step(val_f1):
				logger.info("Early stopping at epoch %s", epoch)
				break

		with (self.output_dir / "training_log.json").open("w", encoding="utf-8") as handle:
			json.dump(self.training_log, handle, indent=2)

		return best_metrics

	def _evaluate(self, loader: DataLoader, criterion: nn.Module) -> dict[str, Any]:
		"""Run inference on a DataLoader, return metrics dict."""
		from .evaluator import compute_metrics

		self.model.eval()
		all_preds: list[int] = []
		all_labels: list[int] = []
		all_probs: list[list[float]] = []
		total_loss = 0.0

		with torch.no_grad():
			for batch in loader:
				input_ids = batch["input_ids"].to(self.device)
				attention_mask = batch["attention_mask"].to(self.device)
				token_type_ids = batch["token_type_ids"].to(self.device)
				labels = batch["labels"].to(self.device)

				logits, _ = self.model(input_ids, attention_mask, token_type_ids)
				loss = criterion(logits, labels)
				total_loss += loss.item()

				probs = torch.softmax(logits, dim=-1)
				preds = torch.argmax(probs, dim=-1)

				all_preds.extend(preds.cpu().numpy().tolist())
				all_labels.extend(labels.cpu().numpy().tolist())
				all_probs.extend(probs.cpu().numpy().tolist())

		metrics = compute_metrics(all_labels, all_preds, all_probs)
		metrics["loss"] = total_loss / max(1, len(loader))
		return metrics

	def _print_epoch(self, log: dict[str, float | int]) -> None:
		"""Print a formatted epoch summary line."""
		print(
			f"Epoch {int(log['epoch']):3d} | "
			f"Train Loss: {float(log['train_loss']):.4f} | "
			f"Val Loss: {float(log['val_loss']):.4f} | "
			f"Val F1: {float(log['val_f1']):.4f} | "
			f"Val Acc: {float(log['val_accuracy']):.4f} | "
			f"{float(log['duration_sec']):.1f}s"
		)