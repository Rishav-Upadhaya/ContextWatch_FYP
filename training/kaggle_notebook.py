#!/usr/bin/env python3
"""Self-contained Kaggle training script for ContextWatch Phase 4.

Use inside a Kaggle notebook cell:
    !python /kaggle/working/training/kaggle_notebook.py

Expected Kaggle dataset path:
    /kaggle/input/contextwatch-data/
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import torch

from contextwatch.ml.dataset import LogDataset
from contextwatch.ml.logbert import LogBERTAdapter
from contextwatch.ml.trainer import LogBERTTrainer

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("contextwatch.kaggle")


def detect_device() -> str:
    """Detect preferred compute device on Kaggle runtime."""
    if torch.cuda.is_available():
        logger.info("Using CUDA: %s", torch.cuda.get_device_name(0))
        return "cuda"
    if torch.backends.mps.is_available():
        logger.info("Using MPS")
        return "mps"
    logger.info("Using CPU")
    return "cpu"


def main() -> None:
    """Train and persist LoRA adapter for Kaggle GPU workflow."""
    base_model = "bert-base-uncased"
    data_dir = "/kaggle/input/contextwatch-data"
    output_dir = Path("/kaggle/working/artifacts/models")

    config = {
        "base_model": base_model,
        "data_dir": data_dir,
        "output_dir": str(output_dir),
        "epochs": 20,
        "batch_size": 64,
        "lr": 1e-4,
        "rank": 16,
        "alpha": 32.0,
        "dropout": 0.1,
        "max_len": 128,
        "patience": 4,
        "warmup_steps": 200,
    }

    device = detect_device()
    config["device"] = device

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "training_config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)

    adapter = LogBERTAdapter.from_pretrained(config["base_model"], device=device)
    adapter.apply_lora(r=config["rank"], alpha=config["alpha"], dropout=config["dropout"])
    adapter.print_parameter_summary()

    train_loader, val_loader, _ = LogDataset.get_dataloaders(
        data_dir=config["data_dir"],
        tokenizer=adapter.tokenizer,
        batch_size=config["batch_size"],
        max_length=config["max_len"],
    )

    trainer = LogBERTTrainer(adapter, output_dir=str(output_dir), device=device)
    best_metrics = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=config["epochs"],
        lr=config["lr"],
        warmup_steps=config["warmup_steps"],
        early_stopping_patience=config["patience"],
    )

    logger.info("Kaggle training complete. Best val F1: %.4f", best_metrics.get("f1_weighted", 0.0))
    logger.info("Saved adapter to %s", output_dir / "lora_adapter.pt")


if __name__ == "__main__":
    main()
