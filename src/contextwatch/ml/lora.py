"""
LoRA: Low-Rank Adaptation of Large Language Models
Implementation from scratch following: Hu et al., 2021
https://arxiv.org/abs/2106.09685

Key idea: Instead of updating weight matrix W (d_out x d_in) directly,
we represent the update as a product of two low-rank matrices:
	Delta W = B @ A  where A is (r x d_in) and B is (d_out x r)

The adapted layer computes: h = W0 x + (alpha / r) * B A x
where W0 is frozen and only A, B are trained.

This reduces trainable parameters from d_in x d_out to r x (d_in + d_out),
where r << min(d_in, d_out).
"""

from __future__ import annotations

import logging
import math
from typing import Tuple

import torch
import torch.nn as nn

__all__ = [
	"LoRALinear",
	"apply_lora_to_bert",
	"count_trainable_parameters",
	"save_lora_weights",
	"load_lora_weights",
]

logger = logging.getLogger(__name__)


class LoRALinear(nn.Module):
	"""
	Drop-in replacement for nn.Linear that applies LoRA adaptation.

	Mathematical formulation:
		output = W0(x) + (alpha / r) * B(A(x))

	Where:
		W0 : frozen original weight matrix (d_out x d_in)
		A  : low-rank projection DOWN  (r x d_in)  -- initialized Kaiming uniform
		B  : low-rank projection UP    (d_out x r) -- initialized zeros
		alpha : scaling hyperparameter
		r     : rank hyperparameter

	B is initialized to zeros so Delta W = B A = 0 at the start of training,
	meaning the model starts from the pretrained weights unchanged.
	A is initialized with Kaiming uniform to break symmetry.

	Args:
		linear_layer: The original nn.Linear layer to wrap and freeze
		r: LoRA rank (number of low-rank dimensions)
		alpha: Scaling factor. Effective scale = alpha / r
		dropout: Dropout applied to input before LoRA path (optional)

	Reference: Hu et al., 2021 -- Section 4.1
	"""

	def __init__(
		self,
		linear_layer: nn.Linear,
		r: int,
		alpha: float,
		dropout: float = 0.0,
	) -> None:
		super().__init__()

		if r <= 0:
			raise ValueError("LoRA rank r must be positive")

		self.r = r
		self.alpha = alpha
		# Precompute scaling factor to keep the forward path simple and stable.
		self.scale = alpha / r
		self.in_features = linear_layer.in_features
		self.out_features = linear_layer.out_features

		# Keep a frozen copy of the base layer to preserve pretrained knowledge.
		self.frozen_linear = linear_layer
		for param in self.frozen_linear.parameters():
			param.requires_grad = False

		# A and B are explicit parameters to match the LoRA paper formulation.
		self.A = nn.Parameter(torch.empty(r, linear_layer.in_features))
		self.B = nn.Parameter(torch.zeros(linear_layer.out_features, r))

		# Optional dropout on the LoRA input path improves robustness with small r.
		self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

		nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		"""
		Forward pass combining frozen base output with LoRA update.

		Computes: h = W0 x + (alpha / r) * B A x
		"""
		base_output = self.frozen_linear(x)
		lora_input = self.lora_dropout(x)
		lora_output = (lora_input @ self.A.T @ self.B.T) * self.scale
		return base_output + lora_output

	def extra_repr(self) -> str:
		"""Return a concise representation for debugging and logging."""
		return (
			f"in={self.in_features}, out={self.out_features}, "
			f"r={self.r}, alpha={self.alpha}, scale={self.scale:.4f}"
		)


def _get_parent_and_attr(model: nn.Module, target_name: str) -> Tuple[nn.Module, str]:
	"""
	Navigate a module hierarchy by dotted name to find parent module and attribute.

	Example: 'encoder.layer.0.attention.self.query'
	-> returns (encoder.layer.0.attention.self, 'query')
	"""
	parts = target_name.split(".")
	parent = model
	for part in parts[:-1]:
		parent = getattr(parent, part)
	return parent, parts[-1]


def apply_lora_to_bert(
	model: nn.Module,
	r: int,
	alpha: float,
	target_modules: list[str],
	dropout: float = 0.0,
) -> nn.Module:
	"""
	Walk a BERT model's named modules and replace target nn.Linear layers
	with LoRALinear wrappers.

	This modifies the model in place and returns it.
	"""
	replaced_count = 0
	targets: list[Tuple[str, nn.Linear]] = []

	# Collect first so we can safely replace without mutating during iteration.
	for name, module in model.named_modules():
		if isinstance(module, nn.Linear) and any(target in name for target in target_modules):
			targets.append((name, module))

	for name, linear_module in targets:
		parent, attr_name = _get_parent_and_attr(model, name)
		lora_layer = LoRALinear(
			linear_layer=linear_module,
			r=r,
			alpha=alpha,
			dropout=dropout,
		)
		setattr(parent, attr_name, lora_layer)
		replaced_count += 1

	logger.info("Applied LoRA to %s linear layers.", replaced_count)
	return model


def count_trainable_parameters(model: nn.Module) -> dict[str, float | int]:
	"""
	Count and categorize model parameters.

	Returns a dict with total, trainable, frozen counts and the
	percentage of parameters being trained.
	"""
	total = sum(p.numel() for p in model.parameters())
	trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
	frozen = total - trainable

	return {
		"total": total,
		"trainable": trainable,
		"frozen": frozen,
		"trainable_pct": round(100 * trainable / total, 2) if total > 0 else 0.0,
		"reduction_factor": round(frozen / trainable, 1) if trainable > 0 else float("inf"),
	}


def save_lora_weights(model: nn.Module, path: str) -> None:
	"""
	Save only the LoRA adapter weights (A and B matrices) and the
	classification head. Does not save the frozen base weights.
	"""
	lora_state: dict[str, torch.Tensor] = {}
	for name, param in model.named_parameters():
		if param.requires_grad:
			lora_state[name] = param.data.clone()

	torch.save(lora_state, path)


def load_lora_weights(model: nn.Module, path: str, device: str = "cpu") -> nn.Module:
	"""
	Load LoRA adapter weights into a model that already has LoRA layers.
	"""
	state = torch.load(path, map_location=device)
	missing: list[str] = []
	unexpected: list[str] = []

	model_params = dict(model.named_parameters())
	for name, weights in state.items():
		if name in model_params:
			model_params[name].data.copy_(weights)
		else:
			unexpected.append(name)

	for name, param in model_params.items():
		if param.requires_grad and name not in state:
			missing.append(name)

	if unexpected:
		logger.warning("Unexpected LoRA weights ignored: %s", unexpected)

	if missing:
		raise ValueError(f"Missing LoRA weights for: {missing}")

	return model