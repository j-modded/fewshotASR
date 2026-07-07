#!/usr/bin/env python3
"""Utilities for continual learning experiments: sampling, replay buffer, metrics, status tracking."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class ExperimentConfig:
    """Configuration for a single experiment."""

    name: str
    method: str  # "baseline", "english_t1", "ft", "er", "ewc"
    asturian_samples: int  # 0 for baseline/english_t1, 100/250/500 for others
    replay_samples: int  # 0 for ft/baseline, 100 for er
    ewc_lambda: Optional[float] = None  # None for non-EWC, 0.4 for EWC
    requires_fisher: bool = False  # True for EWC experiments


def select_subset(rows: List[dict], n_samples: int, seed: int = 42) -> List[dict]:
    """Select a subset of rows deterministically.

    Args:
        rows: Full list of examples
        n_samples: Number of samples to select
        seed: Random seed for reproducibility

    Returns:
        List of selected examples (maintains order of original rows)
    """
    import random

    random.seed(seed)
    if n_samples >= len(rows):
        return rows
    indices = sorted(random.sample(range(len(rows)), n_samples))
    return [rows[i] for i in indices]


def create_replay_buffer(
    english_rows: List[dict], output_path: Path, n_samples: int = 100, seed: int = 42
) -> None:
    """Create and save a fixed replay buffer of English samples.

    Args:
        english_rows: Full English training examples
        output_path: Where to save the replay buffer as JSON
        n_samples: Number of samples to select
        seed: Random seed for reproducibility
    """
    replay_data = select_subset(english_rows, n_samples, seed=seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Save as JSON with full row dicts (audio stored as path reference, not raw data)
    buffer_info = {
        "n_samples": len(replay_data),
        "sample_indices": [row["id"] for row in replay_data],
        "seed": seed,
    }
    output_path.write_text(json.dumps(buffer_info, indent=2), encoding="utf-8")
    logger.info(f"Created replay buffer with {len(replay_data)} samples at {output_path}")


def combine_datasets(asturian_rows: List[dict], english_replay: List[dict]) -> List[dict]:
    """Combine Asturian training samples with English replay samples.

    Args:
        asturian_rows: Asturian training examples
        english_replay: English replay buffer examples

    Returns:
        Combined list with all examples
    """
    # Interleave for better batch diversity, but deterministic
    combined = asturian_rows + english_replay
    return combined


def compute_forgetting(english_wer_final: float, english_wer_best: float) -> float:
    """Compute forgetting metric for English after Asturian training.

    Forgetting = Final English WER - Best English WER (after English training).
    Lower is better. Negative forgetting means improvement.

    Args:
        english_wer_final: WER on English test set after all training
        english_wer_best: Best WER on English test set (usually after English training)

    Returns:
        Forgetting value (float)
    """
    return english_wer_final - english_wer_best


def compute_backward_transfer(english_wer_after_t1: float, english_wer_final: float) -> float:
    """Compute backward transfer (BWT) metric.

    BWT = English WER after English training - English WER after Asturian training.
    Positive BWT means later learning improved English (good).
    Negative BWT means catastrophic forgetting (bad).

    Args:
        english_wer_after_t1: WER on English test set after English training (T1)
        english_wer_final: WER on English test set after Asturian adaptation

    Returns:
        BWT value (float)
    """
    return english_wer_after_t1 - english_wer_final


class ExperimentStatusTracker:
    """Track experiment status and results."""

    def __init__(self, experiment_dir: Path):
        self.experiment_dir = Path(experiment_dir)
        self.status_file = self.experiment_dir / "experiment_status.json"
        self.metrics_file = self.experiment_dir / "metrics.json"
        self.log_file = self.experiment_dir / "train.log"
        self.experiment_dir.mkdir(parents=True, exist_ok=True)

    def load_status(self) -> Dict:
        """Load experiment status from disk."""
        if self.status_file.exists():
            return json.loads(self.status_file.read_text(encoding="utf-8"))
        return {"status": "pending", "timestamp": None, "error": None}

    def save_status(self, status: str, error: Optional[str] = None) -> None:
        """Save experiment status to disk."""
        from datetime import datetime

        data = {
            "status": status,
            "timestamp": datetime.now().isoformat(),
            "error": error,
        }
        self.status_file.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def is_completed(self) -> bool:
        """Check if experiment is already completed (metrics exist)."""
        return self.metrics_file.exists()

    def save_metrics(self, metrics: Dict) -> None:
        """Save experiment metrics to disk."""
        self.metrics_file.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    def load_metrics(self) -> Dict:
        """Load experiment metrics from disk."""
        if self.metrics_file.exists():
            return json.loads(self.metrics_file.read_text(encoding="utf-8"))
        return {}


def get_experiment_configs() -> Dict[str, ExperimentConfig]:
    """Get all experiment configurations for the continual learning pipeline."""
    return {
        # Baselines
        "baseline": ExperimentConfig(
            name="baseline",
            method="baseline",
            asturian_samples=0,
            replay_samples=0,
        ),
        "english_t1": ExperimentConfig(
            name="english_t1",
            method="english_t1",
            asturian_samples=0,
            replay_samples=0,
        ),
        # Sequential Fine-Tuning
        "ft_100": ExperimentConfig(
            name="ft_100",
            method="ft",
            asturian_samples=100,
            replay_samples=0,
        ),
        "ft_250": ExperimentConfig(
            name="ft_250",
            method="ft",
            asturian_samples=250,
            replay_samples=0,
        ),
        "ft_500": ExperimentConfig(
            name="ft_500",
            method="ft",
            asturian_samples=500,
            replay_samples=0,
        ),
        # Experience Replay
        "er_100": ExperimentConfig(
            name="er_100",
            method="er",
            asturian_samples=100,
            replay_samples=100,
        ),
        "er_250": ExperimentConfig(
            name="er_250",
            method="er",
            asturian_samples=250,
            replay_samples=100,
        ),
        "er_500": ExperimentConfig(
            name="er_500",
            method="er",
            asturian_samples=500,
            replay_samples=100,
        ),
        # Elastic Weight Consolidation
        "ewc_100": ExperimentConfig(
            name="ewc_100",
            method="ewc",
            asturian_samples=100,
            replay_samples=0,
            ewc_lambda=0.4,
            requires_fisher=True,
        ),
        "ewc_250": ExperimentConfig(
            name="ewc_250",
            method="ewc",
            asturian_samples=250,
            replay_samples=0,
            ewc_lambda=0.4,
            requires_fisher=True,
        ),
        "ewc_500": ExperimentConfig(
            name="ewc_500",
            method="ewc",
            asturian_samples=500,
            replay_samples=0,
            ewc_lambda=0.4,
            requires_fisher=True,
        ),
    }


if __name__ == "__main__":
    print("Continual learning utilities loaded successfully.")
