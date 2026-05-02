"""
ClassifierService: Singleton service that holds the loaded model in memory
and orchestrates the full inference pipeline for a single log.

Pipeline:
    raw_log (dict) → normalizer → canonical text → logbert.predict()
                  → {class, confidence, class_probs, embedding}
                  → ready to persist to DB

Design: Singleton pattern — model loads once at startup, reused for all requests.
        This avoids reloading 400MB+ weights on every request.
"""

from __future__ import annotations

import logging
<<<<<<< HEAD
from datetime import datetime
from functools import lru_cache
from typing import Any

from contextwatch.core.knowledge_graph import KnowledgeGraphBuilder
from contextwatch.core.config import settings
from contextwatch.core.rule_engine import RuleEngine
from contextwatch.core.session_tracker import SessionTracker
from contextwatch.core.normalizer import LogNormalizer
from contextwatch.ml.logbert import LogBERTAdapter
=======
from functools import lru_cache
from typing import Any

from contextwatch.core.normalizer import LogNormalizer, NormalizationError
from contextwatch.ml.logbert import LogBERTAdapter
from contextwatch.core.config import settings
>>>>>>> ca0c33c (fyp0)

__all__ = ["ClassifierService", "ClassifierNotReadyError", "get_classifier"]

logger = logging.getLogger(__name__)

CLASS_LABELS = [
	"NORMAL",
	"TOOL_HALLUCINATION",
	"CONTEXT_POISONING",
	"DELEGATION_CHAIN_FAILURE",
	"REGISTRY_OVERFLOW",
]

<<<<<<< HEAD
=======
# Rule-based signals from project specification. These are used as a
# post-processing safety net so clear anomaly markers are not missed.
ANOMALY_KEYWORDS: dict[str, set[str]] = {
	"TOOL_HALLUCINATION": {
		"nonexistent_tool",
		"fabricated_result",
		"tool_drift",
		"unknown_method",
	},
	"CONTEXT_POISONING": {
		"inject",
		"override_system",
		"manipulate_context",
		"prompt_leak",
	},
	"DELEGATION_CHAIN_FAILURE": {
		"timeout",
		"circular_ref",
		"missing_agent",
		"chain_broken",
	},
	"REGISTRY_OVERFLOW": {
		"duplicate_tool",
		"registry_full",
		"flood_attempt",
		"reg_size_exceeded",
	},
}
>>>>>>> ca0c33c (fyp0)


class ClassifierNotReadyError(Exception):
	"""Raised when inference is attempted before model is loaded."""
	pass


class ClassifierService:
	"""
	Manages model lifecycle and exposes a single classify() method.

	Attributes:
		adapter: LogBERTAdapter (None until load() is called)
		normalizer: LogNormalizer instance
		is_loaded: bool
	"""

	def __init__(self) -> None:
		"""Initialize the classifier service."""
		self.adapter: LogBERTAdapter | None = None
		self.normalizer = LogNormalizer()
		self.is_loaded = False
<<<<<<< HEAD
		self.kg_builder = KnowledgeGraphBuilder()
		self.rule_engine = RuleEngine()
		# SessionTracker maintains per-session tool registry for Layer 0 checks
		self.session_tracker = SessionTracker()
		self.total_classified = 0
		self.rule_engine_hits = 0
=======
>>>>>>> ca0c33c (fyp0)

	def load(self) -> None:
		"""
		Load the LogBERT adapter from disk.
		Called once at FastAPI startup via lifespan event.
		Logs the parameter summary after loading.
		"""
		logger.info(f"Loading base model: {settings.MODEL_BASE_NAME}")
		self.adapter = LogBERTAdapter.from_pretrained(
			settings.MODEL_BASE_NAME,
			device="cpu"  # API inference always on CPU for portability
		)
		self.adapter.apply_lora(
			r=settings.LORA_RANK,
			alpha=settings.LORA_ALPHA,
		)
		self.adapter.load_adapter(settings.LORA_ADAPTER_PATH)
		self.adapter.model.eval()
		self.is_loaded = True
		self.adapter.print_parameter_summary()
		logger.info("✅ ClassifierService ready")

	def classify(self, raw_log: dict) -> dict:
		"""
		Full pipeline: raw dict → normalized text → classification result.

		Args:
			raw_log: Raw MCP or A2A log as dict

		Returns:
			Dict with keys:
				- normalized_text (str)
				- source_system (str): 'MCP' or 'A2A'
				- anomaly_class (str): one of 5 class names
				- confidence (float): max probability
				- class_probs (dict): {class_name: prob, ...}
				- embedding (list[float]): 128-dim vector

		Raises:
			ClassifierNotReadyError: if load() hasn't been called
			NormalizationError: if the log cannot be parsed
		"""
		if not self.is_loaded:
			raise ClassifierNotReadyError("Model not loaded. Call load() first.")

		# Step 1: Normalize
		normalized_text, source_system = self.normalizer.normalize(raw_log)

<<<<<<< HEAD
		# Extract session identifier (best-effort from multiple possible fields)
		session_id = (
			raw_log.get("session_id")
			or (raw_log.get("session", {}).get("id") if isinstance(raw_log.get("session"), dict) else None)
		)
		if session_id is None:
			session_id = "unknown"

		# ── Layer 0: Session Context ─────────────────────────────────────
		# If this is a tools/list response, register available tools for the session
		result_field = raw_log.get("result")
		if isinstance(result_field, dict) and "tools" in result_field:
			self.session_tracker.process_tools_list_response(raw_log, session_id)

		# If this is a tool call, check whether the tool was registered for the session
		params = raw_log.get("params", {}) if isinstance(raw_log.get("params"), dict) else {}
		tool_name = params.get("name", "") if isinstance(params, dict) else ""
		method = raw_log.get("method", "")

		if method in ("tools/call", "tools/list") and tool_name:
			ctx_result = self.session_tracker.check_tool_call(tool_name, session_id)
			if ctx_result == "TOOL_HALLUCINATION":
				# High-confidence session-context classification
				class_probs = {label: 0.02 for label in CLASS_LABELS}
				class_probs["TOOL_HALLUCINATION"] = 0.92
				return {
					"normalized_text": normalized_text,
					"source_system": source_system,
					"anomaly_class": "TOOL_HALLUCINATION",
					"confidence": 0.92,
					"class_probs": class_probs,
					"embedding": [0.0] * 128,
					"classified_by": "session_context",
					"rule_name": "unregistered_tool_call",
				}

		# ── Layer 1: Rule Engine ─────────────────────────────────────────
		rule_match = self.rule_engine.classify(raw_log, normalized_text)
		if rule_match:
			self.rule_engine_hits += 1
			# Distribute remaining probability mass uniformly among other classes
			n_classes = len(CLASS_LABELS)
			remainder = (1.0 - rule_match.confidence) / (n_classes - 1)
			class_probs = {cls: remainder for cls in CLASS_LABELS}
			class_probs[rule_match.anomaly_class] = rule_match.confidence
			return {
				"normalized_text": normalized_text,
				"source_system": source_system,
				"anomaly_class": rule_match.anomaly_class,
				"confidence": rule_match.confidence,
				"class_probs": class_probs,
				"embedding": [0.0] * 128,
				"classified_by": "rule_engine",
				"rule_name": rule_match.rule_name,
			}

		# ── Layer 2: LogBERT + LoRA ───────────────────────────────────────
		results = self.adapter.predict([normalized_text])
		result = results[0]
=======
		# Step 2: Classify
		results = self.adapter.predict([normalized_text])
		result = results[0]
		result = self._apply_keyword_override(normalized_text, result)

>>>>>>> ca0c33c (fyp0)
		return {
			"normalized_text": normalized_text,
			"source_system": source_system,
			"anomaly_class": result["class"],
			"confidence": result["confidence"],
			"class_probs": result["class_probs"],
			"embedding": result["embedding"],
<<<<<<< HEAD
			"classified_by": "logbert",
			"rule_name": None,
		}

	def _apply_keyword_override(self, normalized_text: str, result: dict[str, Any]) -> dict[str, Any]:
		# Keyword-based deterministic overrides were removed because they caused
		# incorrect, high-confidence relabeling of otherwise-normal logs.
		# The classifier now returns the learned model's prediction unchanged.
=======
		}

	def _apply_keyword_override(self, normalized_text: str, result: dict[str, Any]) -> dict[str, Any]:
		"""Override class when explicit anomaly keywords are present.

		This preserves learned inference as the default behavior while ensuring
		strong deterministic handling for explicit anomaly markers.
		"""
		text = normalized_text.lower()
		for target_class, keywords in ANOMALY_KEYWORDS.items():
			if any(keyword in text for keyword in keywords):
				if result.get("class") != target_class:
					logger.info(
						"Keyword override: class %s -> %s",
						result.get("class"),
						target_class,
					)

				# Build deterministic high-confidence probabilities for the target class.
				other_prob = 0.02 / (len(CLASS_LABELS) - 1)
				class_probs = {label: other_prob for label in CLASS_LABELS}
				class_probs[target_class] = 0.98

				result["class"] = target_class
				result["confidence"] = class_probs[target_class]
				result["class_probs"] = class_probs
				return result

>>>>>>> ca0c33c (fyp0)
		return result

	def health(self) -> dict:
		"""Return health status for the /health endpoint."""
		return {
			"model_loaded": self.is_loaded,
			"base_model": settings.MODEL_BASE_NAME if self.is_loaded else None,
			"adapter_path": settings.LORA_ADAPTER_PATH if self.is_loaded else None,
		}

<<<<<<< HEAD
	async def classify_and_persist(
		self,
		raw_log: dict,
		pg_log_id: str,
		session_id: str,
		timestamp: datetime | None = None,
	) -> None:
		"""Write the classification result to Neo4j without raising on failure."""
		try:
			result = self.classify(raw_log)
			previous_log_id = await self.kg_builder.get_session_previous_log(session_id)
			await self.kg_builder.add_log(
				pg_log_id=pg_log_id,
				session_id=session_id,
				anomaly_class=result["anomaly_class"],
				confidence=result["confidence"],
				normalized_text=result["normalized_text"],
				source_system=result["source_system"],
				timestamp=timestamp,
				previous_log_id=previous_log_id,
			)
		except Exception as exc:
			logger.warning("KG persist failed: %s", exc)
=======
>>>>>>> ca0c33c (fyp0)

# Module-level singleton — imported by routes
@lru_cache(maxsize=1)
def get_classifier() -> ClassifierService:
	"""FastAPI dependency: returns the singleton ClassifierService."""
	return ClassifierService()