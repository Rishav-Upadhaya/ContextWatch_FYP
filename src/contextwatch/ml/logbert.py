"""
LogBERTAdapter: Adapter pattern wrapping a BERT model with LoRA + classification head.

Design goal: swap the base BERT model without changing training/inference code.
Default base: google/bert_uncased_L-2_H-128_A-2 (tiny BERT, hidden_size=128)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from .lora import apply_lora_to_bert, count_trainable_parameters, load_lora_weights, save_lora_weights

__all__ = [
	"CLASS_LABELS",
	"NUM_CLASSES",
	"ID2LABEL",
	"LABEL2ID",
	"LogBERTClassifier",
	"LogBERTAdapter",
]

logger = logging.getLogger(__name__)

MAX_SEQ_LEN = 128

CLASS_LABELS = [
	"NORMAL",
	"TOOL_HALLUCINATION",
	"CONTEXT_POISONING",
	"DELEGATION_CHAIN_FAILURE",
	"REGISTRY_OVERFLOW",
]
NUM_CLASSES = len(CLASS_LABELS)
ID2LABEL = {i: label for i, label in enumerate(CLASS_LABELS)}
LABEL2ID = {label: i for i, label in enumerate(CLASS_LABELS)}


class LogBERTClassifier(nn.Module):
	"""
	Full classification model: BERT (with LoRA) + classification head.
	Takes tokenized input, returns logits over 5 classes.
	"""

	def __init__(self, bert_model: nn.Module, hidden_size: int, num_classes: int) -> None:
		super().__init__()
		self.bert = bert_model
		self.classifier = nn.Sequential(
			nn.Linear(hidden_size, hidden_size),
			nn.ReLU(),
			nn.Dropout(0.1),
			nn.Linear(hidden_size, num_classes),
		)

	def forward(
		self,
		input_ids: torch.Tensor,
		attention_mask: torch.Tensor,
		token_type_ids: torch.Tensor | None = None,
	) -> tuple[torch.Tensor, torch.Tensor]:
		"""Run the encoder and return logits plus CLS embeddings."""
		outputs = self.bert(
			input_ids=input_ids,
			attention_mask=attention_mask,
			token_type_ids=token_type_ids,
		)
		cls_embedding = outputs.last_hidden_state[:, 0, :]
		logits = self.classifier(cls_embedding)
		return logits, cls_embedding


class LogBERTAdapter:
	"""
	Swappable adapter for LogBERT.

	Usage:
		adapter = LogBERTAdapter.from_pretrained("google/bert_uncased_L-2_H-128_A-2")
		adapter.apply_lora(r=8, alpha=16, target_modules=["query", "value"])
		adapter.print_parameter_summary()
	"""

	def __init__(self, base_model_name: str, device: str = "cpu") -> None:
		self.base_model_name = base_model_name
		self.device = torch.device(device)
		self.tokenizer: Any | None = None
		self.bert_model: nn.Module | None = None
		self.model: LogBERTClassifier | None = None
		self.hidden_size: int | None = None
		self.lora_config: dict[str, Any] | None = None

	@classmethod
	def from_pretrained(cls, model_name: str, device: str = "cpu") -> "LogBERTAdapter":
		"""Load base BERT model and tokenizer from HuggingFace."""
		adapter = cls(base_model_name=model_name, device=device)
		adapter.tokenizer = AutoTokenizer.from_pretrained(model_name)
		adapter.bert_model = AutoModel.from_pretrained(model_name)
		adapter.hidden_size = int(adapter.bert_model.config.hidden_size)
		adapter.bert_model.to(adapter.device)
		logger.info("Loaded base model %s with hidden_size=%s.", model_name, adapter.hidden_size)
		return adapter

	def apply_lora(
		self,
		r: int = 8,
		alpha: float = 16.0,
		target_modules: list[str] | None = None,
		dropout: float = 0.1,
	) -> None:
		"""Apply LoRA to the BERT model and wrap with classifier head."""
		if self.bert_model is None or self.hidden_size is None:
			raise RuntimeError("Base model is not loaded. Call from_pretrained first.")

		if target_modules is None:
			target_modules = ["query", "value"]

		# Apply LoRA before adding the classification head so only LoRA + head are trainable.
		apply_lora_to_bert(self.bert_model, r=r, alpha=alpha, target_modules=target_modules, dropout=dropout)

		# Freeze all BERT params except LoRA A/B tensors to enforce parameter-efficient tuning.
		for name, param in self.bert_model.named_parameters():
			if name.endswith(".A") or name.endswith(".B"):
				param.requires_grad = True
			else:
				param.requires_grad = False

		self.model = LogBERTClassifier(self.bert_model, self.hidden_size, NUM_CLASSES)
		self.model.to(self.device)
		self.lora_config = {
			"r": r,
			"alpha": alpha,
			"dropout": dropout,
			"target_modules": list(target_modules),
		}

	def save_adapter(self, path: str) -> None:
		"""Save LoRA weights + classifier head + config."""
		if not self.is_ready:
			raise RuntimeError("Adapter is not ready. Call apply_lora first.")

		save_lora_weights(self.model, path)

		config_path = Path(path).with_suffix(Path(path).suffix + ".json")
		config_payload = {
			"base_model_name": self.base_model_name,
			"lora_config": self.lora_config,
			"labels": CLASS_LABELS,
			"max_seq_len": MAX_SEQ_LEN,
			"hidden_size": self.hidden_size,
		}
		config_path.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

	def load_adapter(self, path: str) -> None:
		"""Load LoRA weights + classifier head into current model."""
		if not self.is_ready:
			raise RuntimeError("Adapter is not ready. Call apply_lora first.")

		config_path = Path(path).with_suffix(Path(path).suffix + ".json")
		if not config_path.exists():
			raise FileNotFoundError(f"Missing adapter metadata: {config_path}")
		metadata = json.loads(config_path.read_text(encoding="utf-8"))
		if metadata.get("base_model_name") != self.base_model_name:
			raise ValueError("Adapter base model does not match the loaded base model")
		if metadata.get("hidden_size") != self.hidden_size or metadata.get("labels") != CLASS_LABELS:
			raise ValueError("Adapter architecture or label set is incompatible")
		if metadata.get("lora_config") != self.lora_config:
			raise ValueError("Adapter LoRA configuration does not match the loaded model")
		load_lora_weights(self.model, path, device=str(self.device))

	def predict(self, texts: list[str], batch_size: int = 32) -> list[dict[str, Any]]:
		"""
		Run inference on a list of normalized log texts.
		Returns list of dicts with: class, confidence, class_probs, embedding
		"""
		if not self.is_ready:
			raise RuntimeError("Adapter is not ready. Call apply_lora first.")

		results: list[dict[str, Any]] = []
		self.model.eval()

		for start in range(0, len(texts), batch_size):
			batch_texts = texts[start : start + batch_size]
			# Use tokenizer truncation to guarantee MAX_SEQ_LEN for consistent embeddings.
			encodings = self.tokenizer(
				batch_texts,
				padding=True,
				truncation=True,
				max_length=MAX_SEQ_LEN,
				return_tensors="pt",
			)
			input_ids = encodings["input_ids"].to(self.device)
			attention_mask = encodings["attention_mask"].to(self.device)
			token_type_ids = encodings.get("token_type_ids")
			if token_type_ids is not None:
				token_type_ids = token_type_ids.to(self.device)

			with torch.no_grad():
				logits, embeddings = self.model(
					input_ids=input_ids,
					attention_mask=attention_mask,
					token_type_ids=token_type_ids,
				)
				probs = torch.softmax(logits, dim=-1)

			for idx in range(probs.size(0)):
				sample_probs = probs[idx].detach().cpu().tolist()
				class_id = int(torch.argmax(probs[idx]).item())
				confidence = float(sample_probs[class_id])
				class_probs = {ID2LABEL[i]: float(sample_probs[i]) for i in range(NUM_CLASSES)}
				embedding = embeddings[idx].detach().cpu().tolist()
				results.append(
					{
						"class": ID2LABEL[class_id],
						"confidence": confidence,
						"class_probs": class_probs,
						"embedding": embedding,
					}
				)

		return results

	def get_embedding(self, text: str) -> list[float]:
		"""Get the 128-dim CLS embedding for a single normalized text."""
		if not self.is_ready:
			raise RuntimeError("Adapter is not ready. Call apply_lora first.")

		self.model.eval()
		encodings = self.tokenizer(
			[text],
			padding=True,
			truncation=True,
			max_length=MAX_SEQ_LEN,
			return_tensors="pt",
		)
		input_ids = encodings["input_ids"].to(self.device)
		attention_mask = encodings["attention_mask"].to(self.device)
		token_type_ids = encodings.get("token_type_ids")
		if token_type_ids is not None:
			token_type_ids = token_type_ids.to(self.device)

		with torch.no_grad():
			_, embedding = self.model(
				input_ids=input_ids,
				attention_mask=attention_mask,
				token_type_ids=token_type_ids,
			)
		return embedding[0].detach().cpu().tolist()

	def print_parameter_summary(self) -> dict[str, float | int]:
		"""Log trainable vs frozen parameter counts. Call after apply_lora()."""
		if self.model is None:
			raise RuntimeError("Adapter is not ready. Call apply_lora first.")

		summary = count_trainable_parameters(self.model)
		logger.info("Parameter summary: %s", summary)
		return summary

	@property
	def is_ready(self) -> bool:
		"""True if model is loaded and LoRA has been applied."""
		return self.model is not None and self.lora_config is not None
