#!/usr/bin/env python3
"""Elastic Weight Consolidation (EWC) utilities for continual learning."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict

import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

logger = logging.getLogger(__name__)


def compute_fisher_information_matrix(
    model: WhisperForConditionalGeneration,
    processor: WhisperProcessor,
    data_rows: list,
    device: torch.device,
    batch_size: int = 32,
) -> Dict[str, torch.Tensor]:
    """Compute Fisher Information Matrix (diagonal approximation) for EWC.

    Fisher diagonal = E[∂L/∂θ]^2 (variance of gradients w.r.t. loss).
    Computed over a dataset (typically validation set) using gradient norms.

    Args:
        model: WhisperForConditionalGeneration model
        processor: WhisperProcessor
        data_rows: List of examples with 'audio' and 'reference' keys
        device: Device to compute on
        batch_size: Batch size for Fisher computation

    Returns:
        Dict mapping parameter names to Fisher diagonal tensors (1D)
    """
    from torch.utils.data import DataLoader

    from whisper_fleurs_train import SpeechSeq2SeqCollator, WhisperTrainDataset

    # Initialize Fisher dict with zero tensors
    fisher: Dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        fisher[name] = torch.zeros_like(param).to(device)

    # Create dataset and dataloader
    dataset = WhisperTrainDataset(data_rows)
    collator = SpeechSeq2SeqCollator(processor=processor)
    dataloader = DataLoader(dataset, batch_size=batch_size, collate_fn=collator, shuffle=False)

    model.eval()
    num_batches = 0

    for batch in dataloader:
        # Move batch to device
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

        # Forward pass
        outputs = model(**batch)
        loss = outputs.loss

        # Backward pass to compute gradients
        model.zero_grad()
        loss.backward()

        # Accumulate squared gradients
        for name, param in model.named_parameters():
            if param.grad is not None:
                fisher[name] += param.grad.data ** 2

        num_batches += 1
        if num_batches % 10 == 0:
            logger.info(f"Fisher computation: {num_batches} batches processed")

    # Average over batches
    for name in fisher:
        fisher[name] = fisher[name] / max(num_batches, 1)

    logger.info(f"Fisher Information Matrix computed over {num_batches} batches")
    model.zero_grad()
    return fisher


def save_fisher_checkpoint(
    fisher: Dict[str, torch.Tensor],
    model: WhisperForConditionalGeneration,
    output_path: Path,
) -> None:
    """Save Fisher Information Matrix and parameter snapshot for EWC.

    Args:
        fisher: Fisher diagonal dict
        model: Model to snapshot
        output_path: Where to save checkpoint
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save Fisher as nested dict with parameter names
    fisher_dict = {name: fisher_val.cpu().numpy().tolist() for name, fisher_val in fisher.items()}

    checkpoint = {
        "fisher": fisher_dict,
        "param_shapes": {name: list(param.shape) for name, param in model.named_parameters()},
    }

    checkpoint_file = output_path / "fisher_checkpoint.json"
    with open(checkpoint_file, "w") as f:
        json.dump(checkpoint, f, indent=2)

    logger.info(f"Fisher checkpoint saved to {checkpoint_file}")


def load_fisher_checkpoint(checkpoint_path: Path, device: torch.device) -> Dict[str, torch.Tensor]:
    """Load Fisher Information Matrix from checkpoint.

    Args:
        checkpoint_path: Path to fisher_checkpoint.json
        device: Device to load tensors to

    Returns:
        Dict mapping parameter names to Fisher tensors
    """
    checkpoint_file = checkpoint_path / "fisher_checkpoint.json"

    with open(checkpoint_file, "r") as f:
        checkpoint = json.load(f)

    fisher = {}
    for name, fisher_list in checkpoint["fisher"].items():
        fisher[name] = torch.tensor(fisher_list, device=device, dtype=torch.float32)

    logger.info(f"Fisher checkpoint loaded from {checkpoint_file}")
    return fisher


def compute_ewc_penalty(
    model: WhisperForConditionalGeneration,
    fisher: Dict[str, torch.Tensor],
    param_snapshot: Dict[str, torch.Tensor],
    ewc_lambda: float = 0.4,
) -> torch.Tensor:
    """Compute EWC penalty loss.

    Penalty = (ewc_lambda / 2) * sum(F_i * (θ_i - θ*_i)^2)
    where F_i is Fisher diagonal, θ_i is current param, θ*_i is original param.

    Args:
        model: Current model
        fisher: Fisher Information Matrix diagonal
        param_snapshot: Original parameters (after English training)
        ewc_lambda: EWC regularization strength

    Returns:
        EWC penalty scalar tensor
    """
    penalty = torch.tensor(0.0, device=next(model.parameters()).device)

    for name, param in model.named_parameters():
        if name in fisher and name in param_snapshot:
            fisher_i = fisher[name]
            param_snapshot_i = param_snapshot[name]
            penalty += (fisher_i * (param - param_snapshot_i) ** 2).sum()

    return (ewc_lambda / 2.0) * penalty


class EWCTrainerCallback:
    """Callback to apply EWC penalty during training."""

    def __init__(
        self,
        fisher: Dict[str, torch.Tensor],
        param_snapshot: Dict[str, torch.Tensor],
        ewc_lambda: float = 0.4,
    ):
        self.fisher = fisher
        self.param_snapshot = param_snapshot
        self.ewc_lambda = ewc_lambda

    def on_step_end(self, model: WhisperForConditionalGeneration) -> torch.Tensor:
        """Compute and return EWC penalty for current model state.

        Args:
            model: Current model

        Returns:
            EWC penalty scalar
        """
        return compute_ewc_penalty(model, self.fisher, self.param_snapshot, self.ewc_lambda)


if __name__ == "__main__":
    print("EWC utilities loaded successfully.")
