#!/usr/bin/env python3
"""Orchestration script for continual learning experiments."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

from continual_learning_utils import (
    ExperimentStatusTracker,
    combine_datasets,
    compute_backward_transfer,
    compute_forgetting,
    create_replay_buffer,
    get_experiment_configs,
    select_subset,
)
from ewc_utils import compute_fisher_information_matrix, save_fisher_checkpoint
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from whisper_fleurs_benchmark import LANGUAGE_SPECS, evaluate_language, prepare_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_EXPERIMENTS_ROOT = Path("/data/joysonshrestha/continual_learning_experiments")
DEFAULT_DATA_ROOT = Path("/data/joysonshrestha/data/fleurs_subset")
DEFAULT_MODEL_DIR = Path("/data/joysonshrestha/models/whisper-tiny")
DEFAULT_DEVICE = "cuda:1"


def run_pipeline_subprocess(cmd: List[str], exp_dir: Path) -> Dict:
    """Run a pipeline subprocess and extract JSON output.
    
    Args:
        cmd: Command list to run
        exp_dir: Experiment directory for logging
        
    Returns:
        Parsed JSON result from stdout
    """
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        error_msg = f"Pipeline failed with return code {result.returncode}\n"
        if result.stderr:
            error_msg += f"STDERR:\n{result.stderr}\n"
        if result.stdout:
            error_msg += f"STDOUT:\n{result.stdout[:500]}"
        raise RuntimeError(error_msg)
    
    # Extract JSON from stdout (skip any non-JSON output before it)
    stdout_text = result.stdout.strip()
    json_start = stdout_text.find('{')
    if json_start == -1:
        raise ValueError(f"No JSON found in stdout. Output:\n{stdout_text[:500]}")
    
    try:
        result_data = json.loads(stdout_text[json_start:])
    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to parse JSON from stdout: {e}\nOutput:\n{stdout_text[json_start:json_start+500]}")
    
    return result_data


def run_baseline(experiments_root: Path, data_root: Path, model_dir: Path, device: str) -> Dict:
    """Run baseline evaluation on pretrained Whisper Tiny."""
    exp_dir = experiments_root / "baseline"
    tracker = ExperimentStatusTracker(exp_dir)

    if tracker.is_completed():
        logger.info("[SKIP] baseline already completed")
        return tracker.load_metrics()

    logger.info("[START] baseline")
    tracker.save_status("running")

    try:
        # Load model
        import torch

        torch_device = torch.device(device)
        processor = WhisperProcessor.from_pretrained(str(model_dir))
        model = WhisperForConditionalGeneration.from_pretrained(str(model_dir))
        model.to(torch_device)
        model.eval()

        # Evaluate on English test
        english_rows = prepare_dataset(data_root / "english", "test", None)
        english_stats = evaluate_language(
            model=model, processor=processor, rows=english_rows, device=torch_device, prompt_language="english", task="transcribe", batch_size=64
        )

        # Evaluate on Asturian test
        asturian_rows = prepare_dataset(data_root / "asturian", "test", None)
        asturian_stats = evaluate_language(
            model=model, processor=processor, rows=asturian_rows, device=torch_device, prompt_language=None, task="transcribe", batch_size=64
        )

        metrics = {
            "experiment": "baseline",
            "status": "completed",
            "english_test_wer": english_stats["wer"],
            "asturian_test_wer": asturian_stats["wer"],
            "english_examples": english_stats["num_examples"],
            "asturian_examples": asturian_stats["num_examples"],
        }

        tracker.save_metrics(metrics)
        tracker.save_status("completed")
        logger.info(f"[DONE] baseline: English WER={english_stats['wer']:.4f}, Asturian WER={asturian_stats['wer']:.4f}")
        return metrics

    except Exception as e:
        logger.error(f"[FAILED] baseline: {e}")
        tracker.save_status("failed", str(e))
        raise


def run_english_t1(experiments_root: Path, data_root: Path, model_dir: Path, device: str) -> Dict:
    """Train on English (Task 1) with early stopping."""
    exp_dir = experiments_root / "english_t1"
    tracker = ExperimentStatusTracker(exp_dir)

    if tracker.is_completed():
        logger.info("[SKIP] english_t1 already completed")
        return tracker.load_metrics()

    logger.info("[START] english_t1")
    tracker.save_status("running")

    try:
        # Create training output directory
        training_output = exp_dir / "training_output"
        training_output.mkdir(parents=True, exist_ok=True)

        # Run pipeline with epochs=5, early stopping patience=2
        # Use venv python to ensure correct environment
        cmd = [
            "/data/joysonshrestha/venv/bin/python",
            "/data/joysonshrestha/codebase/whisper_asturian_pipeline.py",
            "--language",
            "english",
            "--model-dir",
            str(model_dir),
            "--data-root",
            str(data_root),
            "--max-train-examples",
            "1000",
            "--device",
            device,
            "--train-batch-size",
            "32",
            "--eval-batch-size",
            "64",
            "--epochs",
            "5",
            "--early-stopping-patience",
            "2",
            "--learning-rate",
            "1e-5",
            "--output-dir",
            str(training_output),
            "--output-json",
            str(exp_dir / "result.json"),
        ]
        # Extract JSON from stdout (skip any non-JSON output before it)

        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
      

        result_json = exp_dir / "result.json"

        if not result_json.exists():
            raise FileNotFoundError(
                f"Expected result file not found: {result_json}"
            )

        result_data = json.loads(
            result_json.read_text(
                encoding="utf-8"
            )
        )


        # Save best model to english_t1/best_model
        best_model_src = training_output / "best_model"
        best_model_dst = exp_dir / "best_model"
        if best_model_src.exists() and not best_model_dst.exists():
            import shutil

            shutil.copytree(best_model_src, best_model_dst)

        # Extract metrics
        metrics = {
            "experiment": "english_t1",
            "status": "completed",
            "english_val_wer": result_data["validation"]["wer"],
            "english_test_wer": result_data["test"]["wer"],
            "asturian_test_wer": evaluate_asturian_test(exp_dir / "best_model", data_root, device),
            "training_loss": result_data["training_metrics"].get("train_loss", None),
        }

        tracker.save_metrics(metrics)
        tracker.save_status("completed")
        logger.info(
            f"[DONE] english_t1: Val WER={metrics['english_val_wer']:.4f}, Test WER={metrics['english_test_wer']:.4f}"
        )
        return metrics

    except Exception as e:
        logger.error(f"[FAILED] english_t1: {e}")
        tracker.save_status("failed", str(e))
        raise


def evaluate_asturian_test(model_dir: Path, data_root: Path, device: str) -> float:
    """Evaluate a model on Asturian test set."""
    import torch

    torch_device = torch.device(device)
    processor = WhisperProcessor.from_pretrained(str(model_dir))
    model = WhisperForConditionalGeneration.from_pretrained(str(model_dir))
    model.to(torch_device)
    model.eval()

    asturian_rows = prepare_dataset(data_root / "asturian", "test", None)
    stats = evaluate_language(
        model=model, processor=processor, rows=asturian_rows, device=torch_device, prompt_language=None, task="transcribe", batch_size=64
    )
    return stats["wer"]


def run_ft_experiment(
    experiments_root: Path, data_root: Path, model_dir: Path, device: str, exp_name: str, n_samples: int
) -> Dict:
    """Run Sequential Fine-Tuning (FT) experiment."""
    exp_dir = experiments_root / exp_name
    tracker = ExperimentStatusTracker(exp_dir)

    if tracker.is_completed():
        logger.info(f"[SKIP] {exp_name} already completed")
        return tracker.load_metrics()

    logger.info(f"[START] {exp_name}")
    tracker.save_status("running")

    try:
        # Load English T1 best model as starting point
        english_t1_model = experiments_root / "english_t1" / "best_model"
        if not english_t1_model.exists():
            raise SystemExit(f"English T1 best model not found at {english_t1_model}")

        # Select Asturian subset
        asturian_rows = prepare_dataset(data_root / "asturian", "train", None)
        asturian_subset = select_subset(asturian_rows, n_samples, seed=42)

        # Create training output directory
        training_output = exp_dir / "training_output"
        training_output.mkdir(parents=True, exist_ok=True)

        # Run pipeline
        cmd = [
            "/data/joysonshrestha/venv/bin/python",
            "/data/joysonshrestha/codebase/whisper_asturian_pipeline.py",
            "--language",
            "asturian",
            "--model-dir",
            str(english_t1_model),
            "--data-root",
            str(data_root),
            "--device",
            device,
            "--train-batch-size",
            "32",
            "--eval-batch-size",
            "64",
            "--epochs",
            "5",
            "--early-stopping-patience",
            "2",
            "--learning-rate",
            "1e-5",
            "--max-train-examples",
            str(n_samples),
            "--output-dir",
            str(training_output),
            "--output-json",
            str(exp_dir / "result.json"),
        ]

        # Extract JSON from stdout (skip any non-JSON output before it)
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        
        result_json = exp_dir / "result.json"

        if not result_json.exists():
            raise FileNotFoundError(
                f"Expected result file not found: {result_json}"
            )

        result_data = json.loads(
            result_json.read_text(
                encoding="utf-8"
            )
        )


        # Save best model
        best_model_src = training_output / "best_model"
        best_model_dst = exp_dir / "best_model"
        if best_model_src.exists() and not best_model_dst.exists():
            import shutil

            shutil.copytree(best_model_src, best_model_dst)

        # Evaluate on English test with best model
        english_test_wer = evaluate_english_test(exp_dir / "best_model", data_root, device)

        # Load baseline metrics
        baseline_metrics = ExperimentStatusTracker(experiments_root / "baseline").load_metrics()
        english_t1_metrics = ExperimentStatusTracker(experiments_root / "english_t1").load_metrics()

        metrics = {
            "experiment": exp_name,
            "status": "completed",
            "asturian_train_samples": n_samples,
            "asturian_val_wer": result_data["validation"]["wer"],
            "asturian_test_wer": result_data["test"]["wer"],
            "english_test_wer": english_test_wer,
            "training_loss": result_data["training_metrics"].get("train_loss", None),
            "forgetting": compute_forgetting(english_test_wer, english_t1_metrics["english_test_wer"]),
            "bwt": compute_backward_transfer(english_t1_metrics["english_test_wer"], english_test_wer),
        }

        tracker.save_metrics(metrics)
        tracker.save_status("completed")
        logger.info(
            f"[DONE] {exp_name}: Asturian Test WER={metrics['asturian_test_wer']:.4f}, "
            f"English Test WER={english_test_wer:.4f}, Forgetting={metrics['forgetting']:.4f}"
        )
        return metrics

    except Exception as e:
        logger.error(f"[FAILED] {exp_name}: {e}")
        tracker.save_status("failed", str(e))
        raise


def evaluate_english_test(model_dir: Path, data_root: Path, device: str) -> float:
    """Evaluate a model on English test set."""
    import torch

    torch_device = torch.device(device)
    processor = WhisperProcessor.from_pretrained(str(model_dir))
    model = WhisperForConditionalGeneration.from_pretrained(str(model_dir))
    model.to(torch_device)
    model.eval()

    english_rows = prepare_dataset(data_root / "english", "test", None)
    stats = evaluate_language(
        model=model, processor=processor, rows=english_rows, device=torch_device, prompt_language="english", task="transcribe", batch_size=64
    )
    return stats["wer"]


def run_er_experiment(
    experiments_root: Path, data_root: Path, model_dir: Path, device: str, exp_name: str, n_asturian: int
) -> Dict:
    """Run Experience Replay (ER) experiment."""
    exp_dir = experiments_root / exp_name
    tracker = ExperimentStatusTracker(exp_dir)

    if tracker.is_completed():
        logger.info(f"[SKIP] {exp_name} already completed")
        return tracker.load_metrics()

    logger.info(f"[START] {exp_name}")
    tracker.save_status("running")

    try:
        # Create replay buffer if not exists
        replay_buffer_path = experiments_root / "replay_buffer_100.json"
        if not replay_buffer_path.exists():
            english_rows = prepare_dataset(data_root / "english", "train", None)
            create_replay_buffer(english_rows, replay_buffer_path, n_samples=100, seed=42)

        # Load English T1 best model
        english_t1_model = experiments_root / "english_t1" / "best_model"
        if not english_t1_model.exists():
            raise SystemExit(f"English T1 best model not found")

        # Create training output directory
        training_output = exp_dir / "training_output"
        training_output.mkdir(parents=True, exist_ok=True)

        # Run pipeline with replay buffer
        cmd = [
            "/data/joysonshrestha/venv/bin/python",
            "/data/joysonshrestha/codebase/whisper_asturian_pipeline.py",
            "--language",
            "asturian",
            "--model-dir",
            str(english_t1_model),
            "--data-root",
            str(data_root),
            "--device",
            device,
            "--train-batch-size",
            "32",
            "--eval-batch-size",
            "64",
            "--epochs",
            "5",
            "--early-stopping-patience",
            "2",
            "--learning-rate",
            "1e-5",
            "--max-train-examples",
            str(n_asturian),
            "--replay-buffer-path",
            str(replay_buffer_path),
            "--output-dir",
            str(training_output),
            "--output-json",
            str(exp_dir / "result.json"),
        ]

        # Extract JSON from stdout (skip any non-JSON output before it)
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        
        
        result_json = exp_dir / "result.json"

        if not result_json.exists():
            raise FileNotFoundError(
                f"Expected result file not found: {result_json}"
            )

        result_data = json.loads(
            result_json.read_text(
                encoding="utf-8"
            )
        )

        # Save best model
        best_model_src = training_output / "best_model"
        best_model_dst = exp_dir / "best_model"
        if best_model_src.exists() and not best_model_dst.exists():
            import shutil

            shutil.copytree(best_model_src, best_model_dst)

        # Evaluate on English test
        english_test_wer = evaluate_english_test(exp_dir / "best_model", data_root, device)

        # Load baseline metrics
        english_t1_metrics = ExperimentStatusTracker(experiments_root / "english_t1").load_metrics()

        metrics = {
            "experiment": exp_name,
            "status": "completed",
            "asturian_train_samples": n_asturian,
            "replay_samples": 100,
            "asturian_val_wer": result_data["validation"]["wer"],
            "asturian_test_wer": result_data["test"]["wer"],
            "english_test_wer": english_test_wer,
            "training_loss": result_data["training_metrics"].get("train_loss", None),
            "forgetting": compute_forgetting(english_test_wer, english_t1_metrics["english_test_wer"]),
            "bwt": compute_backward_transfer(english_t1_metrics["english_test_wer"], english_test_wer),
        }

        tracker.save_metrics(metrics)
        tracker.save_status("completed")
        logger.info(
            f"[DONE] {exp_name}: Asturian Test WER={metrics['asturian_test_wer']:.4f}, "
            f"English Test WER={english_test_wer:.4f}, BWT={metrics['bwt']:.4f}"
        )
        return metrics

    except Exception as e:
        logger.error(f"[FAILED] {exp_name}: {e}")
        tracker.save_status("failed", str(e))
        raise


def run_ewc_experiment(
    experiments_root: Path, data_root: Path, model_dir: Path, device: str, exp_name: str, n_samples: int
) -> Dict:
    """Run Elastic Weight Consolidation (EWC) experiment."""
    exp_dir = experiments_root / exp_name
    tracker = ExperimentStatusTracker(exp_dir)

    if tracker.is_completed():
        logger.info(f"[SKIP] {exp_name} already completed")
        return tracker.load_metrics()

    logger.info(f"[START] {exp_name}")
    tracker.save_status("running")

    try:
        import torch

        # Compute Fisher if not exists
        fisher_checkpoint_path = experiments_root / "fisher_checkpoint"
        if not (fisher_checkpoint_path / "fisher_checkpoint.json").exists():
            logger.info("Computing Fisher Information Matrix...")
            english_t1_model = experiments_root / "english_t1" / "best_model"
            if not english_t1_model.exists():
                raise SystemExit(f"English T1 best model not found")

            torch_device = torch.device(device)
            processor = WhisperProcessor.from_pretrained(str(english_t1_model))
            model = WhisperForConditionalGeneration.from_pretrained(str(english_t1_model))
            model.to(torch_device)

            # Use English validation set for Fisher computation (faster)
            english_val_rows = prepare_dataset(data_root / "english", "validation", None)
            fisher = compute_fisher_information_matrix(
                model=model, processor=processor, data_rows=english_val_rows, device=torch_device, batch_size=32
            )
            save_fisher_checkpoint(fisher=fisher, model=model, output_path=fisher_checkpoint_path)
            logger.info(f"Fisher checkpoint saved")

        # Load English T1 best model
        english_t1_model = experiments_root / "english_t1" / "best_model"

        # Create training output directory
        training_output = exp_dir / "training_output"
        training_output.mkdir(parents=True, exist_ok=True)

        # Run pipeline with EWC
        cmd = [
            "/data/joysonshrestha/venv/bin/python",
            "/data/joysonshrestha/codebase/whisper_asturian_pipeline.py",
            "--language",
            "asturian",
            "--model-dir",
            str(english_t1_model),
            "--data-root",
            str(data_root),
            "--device",
            device,
            "--train-batch-size",
            "32",
            "--eval-batch-size",
            "64",
            "--epochs",
            "5",
            "--early-stopping-patience",
            "2",
            "--learning-rate",
            "1e-5",
            "--max-train-examples",
            str(n_samples),
            "--ewc-fisher-path",
            str(fisher_checkpoint_path),
            "--ewc-lambda",
            "0.4",
            "--output-dir",
            str(training_output),
            "--output-json",
            str(exp_dir / "result.json"),
        ]

        # Extract JSON from stdout (skip any non-JSON output before it)
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
            logger.error("STDOUT:\n%s", result.stdout)
            logger.error("STDERR:\n%s", result.stderr)
            raise RuntimeError(
                f"EWC subprocess failed ({result.returncode})"
            )


        result_json = exp_dir / "result.json"

        if not result_json.exists():
            raise FileNotFoundError(
                f"Expected result file not found: {result_json}"
            )

        result_data = json.loads(
            result_json.read_text(
                encoding="utf-8"
            )
        )

        # Save best model
        best_model_src = training_output / "best_model"
        best_model_dst = exp_dir / "best_model"
        if best_model_src.exists() and not best_model_dst.exists():
            import shutil

            shutil.copytree(best_model_src, best_model_dst)

        # Evaluate on English test
        english_test_wer = evaluate_english_test(exp_dir / "best_model", data_root, device)

        # Load baseline metrics
        english_t1_metrics = ExperimentStatusTracker(experiments_root / "english_t1").load_metrics()

        metrics = {
            "experiment": exp_name,
            "status": "completed",
            "asturian_train_samples": n_samples,
            "ewc_lambda": 0.4,
            "asturian_val_wer": result_data["validation"]["wer"],
            "asturian_test_wer": result_data["test"]["wer"],
            "english_test_wer": english_test_wer,
            "training_loss": result_data["training_metrics"].get("train_loss", None),
            "forgetting": compute_forgetting(english_test_wer, english_t1_metrics["english_test_wer"]),
            "bwt": compute_backward_transfer(english_t1_metrics["english_test_wer"], english_test_wer),
        }

        tracker.save_metrics(metrics)
        tracker.save_status("completed")
        logger.info(
            f"[DONE] {exp_name}: Asturian Test WER={metrics['asturian_test_wer']:.4f}, "
            f"English Test WER={english_test_wer:.4f}, Forgetting={metrics['forgetting']:.4f}"
        )
        return metrics

    except Exception as e:
        logger.error(f"[FAILED] {exp_name}: {e}")
        tracker.save_status("failed", str(e))
        raise


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Run continual learning experiments")
    parser.add_argument("--experiments-root", type=Path, default=DEFAULT_EXPERIMENTS_ROOT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=["baseline", "english_t1", "ft_100", "ft_250", "ft_500", "er_100", "er_250", "er_500", "ewc_100", "ewc_250", "ewc_500"],
        help="Which experiments to run",
    )
    parser.add_argument("--continue-from", default=None, help="Resume from specific experiment")
    args = parser.parse_args()

    args.experiments_root.mkdir(parents=True, exist_ok=True)

    # Run experiments
    results = {}
    continue_mode = args.continue_from is None

    for exp_name in args.experiments:
        if args.continue_from and exp_name == args.continue_from:
            continue_mode = True

        if not continue_mode:
            continue

        try:
            if exp_name == "baseline":
                results[exp_name] = run_baseline(args.experiments_root, args.data_root, args.model_dir, args.device)
            elif exp_name == "english_t1":
                results[exp_name] = run_english_t1(args.experiments_root, args.data_root, args.model_dir, args.device)
            elif exp_name.startswith("ft_"):
                n_samples = int(exp_name.split("_")[1])
                results[exp_name] = run_ft_experiment(args.experiments_root, args.data_root, args.model_dir, args.device, exp_name, n_samples)
            elif exp_name.startswith("er_"):
                n_samples = int(exp_name.split("_")[1])
                results[exp_name] = run_er_experiment(args.experiments_root, args.data_root, args.model_dir, args.device, exp_name, n_samples)
            elif exp_name.startswith("ewc_"):
                n_samples = int(exp_name.split("_")[1])
                results[exp_name] = run_ewc_experiment(args.experiments_root, args.data_root, args.model_dir, args.device, exp_name, n_samples)
        except Exception as e:
            logger.error(f"Error running {exp_name}: {e}")
            if "--stop-on-error" in sys.argv:
                return 1

    # Save summary
    summary_file = args.experiments_root / "experiment_summary.json"
    summary_file.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"Experiment summary saved to {summary_file}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
