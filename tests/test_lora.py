"""Unit tests for LoRA implementation correctness."""

from __future__ import annotations

import torch
import torch.nn as nn

from contextwatch.ml.lora import LoRALinear, apply_lora_to_bert, count_trainable_parameters, load_lora_weights, save_lora_weights


class TinyAttentionBlock(nn.Module):
    """Tiny block used to test selective replacement behavior."""

    def __init__(self) -> None:
        super().__init__()
        self.query = nn.Linear(16, 16)
        self.key = nn.Linear(16, 16)
        self.value = nn.Linear(16, 16)
        self.intermediate = nn.Linear(16, 32)
        self.output = nn.Linear(32, 16)


class TinyModel(nn.Module):
    """Minimal model with query/key/value modules for LoRA tests."""

    def __init__(self) -> None:
        super().__init__()
        self.attention = TinyAttentionBlock()
        self.classifier = nn.Linear(16, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a tiny attention-like stack for test usage."""
        q = self.attention.query(x)
        k = self.attention.key(x)
        v = self.attention.value(x)
        hidden = self.attention.output(self.attention.intermediate(q + k + v))
        return self.classifier(hidden)


def test_lora_linear_shapes() -> None:
    """A and B matrices have correct shapes for given r."""
    base = nn.Linear(16, 32)
    layer = LoRALinear(base, r=8, alpha=16)
    assert layer.A.shape == (8, 16)
    assert layer.B.shape == (32, 8)


def test_lora_linear_base_frozen() -> None:
    """All parameters in frozen_linear have requires_grad=False."""
    base = nn.Linear(16, 32)
    layer = LoRALinear(base, r=4, alpha=8)
    assert all(not p.requires_grad for p in layer.frozen_linear.parameters())


def test_lora_linear_ab_trainable() -> None:
    """A and B have requires_grad=True."""
    layer = LoRALinear(nn.Linear(16, 32), r=4, alpha=8)
    assert layer.A.requires_grad is True
    assert layer.B.requires_grad is True


def test_lora_linear_b_initialized_zeros() -> None:
    """B is all zeros at init; ensures delta W is zero at start."""
    layer = LoRALinear(nn.Linear(8, 8), r=2, alpha=4)
    assert torch.allclose(layer.B, torch.zeros_like(layer.B))


def test_lora_linear_a_not_zeros() -> None:
    """A is not all zeros; Kaiming init should break symmetry."""
    layer = LoRALinear(nn.Linear(8, 8), r=2, alpha=4)
    assert not torch.allclose(layer.A, torch.zeros_like(layer.A))


def test_lora_forward_output_shape() -> None:
    """Forward output shape matches original linear layer output."""
    torch.manual_seed(0)
    base = nn.Linear(16, 32)
    layer = LoRALinear(base, r=4, alpha=8)
    x = torch.randn(2, 5, 16)
    assert layer(x).shape == base(x).shape


def test_lora_forward_equals_base_at_init() -> None:
    """At init (B=0), LoRA output equals base output exactly."""
    torch.manual_seed(0)
    base = nn.Linear(16, 32)
    layer = LoRALinear(base, r=4, alpha=8)
    x = torch.randn(2, 3, 16)
    out_lora = layer(x)
    out_base = base(x)
    assert torch.allclose(out_lora, out_base, atol=1e-8)


def test_lora_forward_differs_after_b_update() -> None:
    """After updating B, output differs from base."""
    torch.manual_seed(0)
    base = nn.Linear(16, 32)
    layer = LoRALinear(base, r=4, alpha=8)
    with torch.no_grad():
        layer.B.add_(0.1)
    x = torch.randn(2, 3, 16)
    out_lora = layer(x)
    out_base = base(x)
    assert not torch.allclose(out_lora, out_base)


def test_apply_lora_to_bert_replaces_query_value() -> None:
    """apply_lora_to_bert replaces only query and value layers."""
    model = TinyModel()
    apply_lora_to_bert(model, r=4, alpha=8, target_modules=["query", "value"])
    assert isinstance(model.attention.query, LoRALinear)
    assert isinstance(model.attention.value, LoRALinear)


def test_apply_lora_to_bert_does_not_replace_others() -> None:
    """apply_lora_to_bert does not touch key, intermediate, or output."""
    model = TinyModel()
    apply_lora_to_bert(model, r=4, alpha=8, target_modules=["query", "value"])
    assert isinstance(model.attention.key, nn.Linear)
    assert isinstance(model.attention.intermediate, nn.Linear)
    assert isinstance(model.attention.output, nn.Linear)


def test_count_trainable_parameters_reduction() -> None:
    """LoRA reduces trainable params to below 5% for this tiny setup."""
    model = TinyModel()
    apply_lora_to_bert(model, r=1, alpha=4, target_modules=["query", "value"])

    # Freeze non-LoRA params to simulate LoRA-style fine-tuning in training.
    for name, param in model.named_parameters():
        if ".A" in name or ".B" in name:
            continue
        param.requires_grad = False

    summary = count_trainable_parameters(model)
    assert summary["trainable_pct"] < 5.0


def test_save_and_load_lora_weights(tmp_path) -> None:
    """Saved trainable weights can be loaded into a matching model."""
    torch.manual_seed(0)
    model_a = TinyModel()
    apply_lora_to_bert(model_a, r=4, alpha=8, target_modules=["query", "value"])
    for name, param in model_a.named_parameters():
        if param.requires_grad:
            with torch.no_grad():
                param.add_(torch.randn_like(param) * 0.01)

    path = tmp_path / "adapter.pt"
    save_lora_weights(model_a, str(path))

    # Re-seeding ensures model_b starts from the same frozen base weights as model_a.
    torch.manual_seed(0)
    model_b = TinyModel()
    apply_lora_to_bert(model_b, r=4, alpha=8, target_modules=["query", "value"])
    load_lora_weights(model_b, str(path))

    x = torch.randn(2, 3, 16)
    with torch.no_grad():
        out_a = model_a.attention.query(x)
        out_b = model_b.attention.query(x)

    assert torch.allclose(out_a, out_b, atol=1e-6)


def test_lora_scale_is_alpha_over_r() -> None:
    """scale attribute equals alpha / r exactly."""
    layer = LoRALinear(nn.Linear(10, 10), r=5, alpha=20)
    assert layer.scale == 4.0
