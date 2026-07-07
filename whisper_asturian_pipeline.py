#!/usr/bin/env python3
"""Train Whisper Tiny on Asturian with train/validation/test separation.

The pipeline:
- trains on the Asturian train split
- evaluates on the validation split every epoch
- loads the best checkpoint according to validation WER
- evaluates the best model once on the test split

Outputs are written to a dedicated directory so the base Whisper Tiny model
under /data/joysonshrestha/models/whisper-tiny is never overwritten.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from jiwer import wer
from torch.utils.data import Dataset
from transformers import (
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
    logging as hf_logging,
    set_seed,
)

from whisper_fleurs_benchmark import DEFAULT_DATA_ROOT, DEFAULT_MODEL_DIR, LANGUAGE_SPECS, evaluate_language, normalize_text, prepare_dataset
from whisper_fleurs_train import SpeechSeq2SeqCollator, WhisperTrainDataset, save_model_snapshot

hf_logging.set_verbosity_error()


class EWCSeq2SeqTrainer(Seq2SeqTrainer):
    """Seq2SeqTrainer with EWC penalty support."""

    def __init__(self, *args, fisher: Optional[Dict] = None, param_snapshot: Optional[Dict] = None, ewc_lambda: float = 0.4, **kwargs):
        super().__init__(*args, **kwargs)
        self.fisher = fisher
        self.param_snapshot = param_snapshot
        self.ewc_lambda = ewc_lambda

    def compute_loss(self, model, inputs, return_outputs=False):
        """Compute loss with optional EWC penalty."""
        loss, outputs = super().compute_loss(model, inputs, return_outputs=True)

        if self.fisher is not None and self.param_snapshot is not None:
            # Add EWC penalty
            ewc_penalty = torch.tensor(0.0, device=loss.device)
            for name, param in model.named_parameters():
                if name in self.fisher and name in self.param_snapshot:
                    fisher_i = self.fisher[name].to(loss.device)
                    param_snapshot_i = self.param_snapshot[name].to(loss.device)
                    ewc_penalty += (fisher_i * (param - param_snapshot_i) ** 2).sum()
            ewc_penalty = (self.ewc_lambda / 2.0) * ewc_penalty
            loss = loss + ewc_penalty

        return (loss, outputs) if return_outputs else loss

DEFAULT_LANGUAGE = "asturian"
DEFAULT_OUTPUT_DIR = Path("/data/joysonshrestha/whisper_asturian_pipeline_runs")


def build_compute_metrics(processor: WhisperProcessor):
    def compute_metrics(eval_pred) -> Dict[str, float]:
        predictions = eval_pred.predictions
        labels = eval_pred.label_ids

        if isinstance(predictions, tuple):
            predictions = predictions[0]

        label_ids = np.where(labels != -100, labels, processor.tokenizer.pad_token_id)
        prediction_texts = processor.batch_decode(predictions, skip_special_tokens=True)
        label_texts = processor.batch_decode(label_ids, skip_special_tokens=True)

        prediction_texts = [normalize_text(text) for text in prediction_texts]
        label_texts = [normalize_text(text) for text in label_texts]
        return {"wer": wer(label_texts, prediction_texts)}

    return compute_metrics


def resolve_device(requested: str) -> torch.device:
    requested_device = torch.device(requested)
    if requested_device.type != "cuda":
        return requested_device

    if requested_device.index is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(requested_device.index)
        device = torch.device("cuda:0")
    else:
        device = requested_device

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available in this environment")
    if device.index is not None and device.index >= torch.cuda.device_count():
        raise SystemExit(
            f"Requested CUDA device {requested} but only {torch.cuda.device_count()} device(s) are visible"
        )
    return device


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Whisper Tiny on Asturian with validation-based checkpoint selection")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--language", choices=sorted(LANGUAGE_SPECS.keys()), default=DEFAULT_LANGUAGE)
    parser.add_argument("--train-split", choices=["train", "validation", "test"], default="train")
    parser.add_argument("--validation-split", choices=["train", "validation", "test"], default="validation")
    parser.add_argument("--test-split", choices=["train", "validation", "test"], default="test")
    parser.add_argument("--max-train-examples", type=int, default=None)
    parser.add_argument("--max-validation-examples", type=int, default=None)
    parser.add_argument("--max-test-examples", type=int, default=None)
    parser.add_argument("--train-batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--epochs", type=float, default=5.0)
    parser.add_argument("--early-stopping-patience", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--task", default="transcribe", choices=["transcribe", "translate"])
    parser.add_argument("--replay-buffer-path", type=Path, default=None, help="Path to replay buffer indices (for ER experiments)")
    parser.add_argument("--ewc-fisher-path", type=Path, default=None, help="Path to EWC Fisher checkpoint (for EWC experiments)")
    parser.add_argument("--ewc-lambda", type=float, default=0.4, help="EWC regularization strength")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = resolve_device(args.device)

    if args.language not in LANGUAGE_SPECS:
        raise SystemExit(f"Unsupported language: {args.language}")
    language_spec = LANGUAGE_SPECS[args.language]
    dataset_dir = args.data_root / language_spec["dataset_dir"]

    train_rows = prepare_dataset(dataset_dir, args.train_split, args.max_train_examples)
    validation_rows = prepare_dataset(dataset_dir, args.validation_split, args.max_validation_examples)
    test_rows = prepare_dataset(dataset_dir, args.test_split, args.max_test_examples)

    if not train_rows:
        raise SystemExit(f"No training examples found for {args.language} in split {args.train_split}")
    if not validation_rows:
        raise SystemExit(f"No validation examples found for {args.language} in split {args.validation_split}")
    if not test_rows:
        raise SystemExit(f"No test examples found for {args.language} in split {args.test_split}")

    # Load replay buffer if provided (Experience Replay)
    replay_rows = []
    if args.replay_buffer_path is not None and args.replay_buffer_path.exists():
        import json as json_lib
        buffer_info = json_lib.loads(args.replay_buffer_path.read_text(encoding="utf-8"))
        sample_ids = buffer_info.get("sample_indices", [])
        # Find matching rows by ID
        all_english_rows = prepare_dataset(args.data_root / "english", args.train_split, None)
        replay_rows = [row for row in all_english_rows if row["id"] in sample_ids]
        train_rows = train_rows + replay_rows
        print(f"Loaded {len(replay_rows)} replay samples; training on {len(train_rows)} total examples")

    processor = WhisperProcessor.from_pretrained(str(args.model_dir))
    model = WhisperForConditionalGeneration.from_pretrained(str(args.model_dir))
    model.to(device)
    model.config.use_cache = False
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []

    # Load Fisher Information Matrix if provided (EWC)
    fisher = None
    param_snapshot = None
    if args.ewc_fisher_path is not None and args.ewc_fisher_path.exists():
        import json as json_lib
        fisher_file = args.ewc_fisher_path / "fisher_checkpoint.json"
        if fisher_file.exists():
            with open(fisher_file, "r") as f:
                checkpoint = json_lib.load(f)
            fisher = {}
            for name, fisher_list in checkpoint["fisher"].items():
                fisher[name] = torch.tensor(fisher_list, device=device, dtype=torch.float32)
            # Also save current parameter snapshot as reference
            param_snapshot = {name: param.data.clone().detach() for name, param in model.named_parameters()}
            print(f"Loaded Fisher checkpoint from {fisher_file}")
            print(f"EWC lambda: {args.ewc_lambda}")

    train_dataset = WhisperTrainDataset(train_rows)
    validation_dataset = WhisperTrainDataset(validation_rows)
    collator = SpeechSeq2SeqCollator(processor=processor)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    training_dir = args.output_dir / "training"
    training_dir.mkdir(parents=True, exist_ok=True)

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(training_dir),
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        fp16=device.type == "cuda" and torch.cuda.is_available(),
        bf16=False,
        logging_steps=args.logging_steps,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=args.num_workers,
        predict_with_generate=True,
        generation_max_length=128,
        seed=args.seed,
    )

    # Use EWCSeq2SeqTrainer if Fisher is loaded, otherwise use standard trainer
    trainer_class = EWCSeq2SeqTrainer if fisher is not None else Seq2SeqTrainer
    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": validation_dataset,
        "data_collator": collator,
        "compute_metrics": build_compute_metrics(processor),
        "callbacks": [EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience, early_stopping_threshold=0.0)],
    }
    if fisher is not None:
        trainer_kwargs["fisher"] = fisher
        trainer_kwargs["param_snapshot"] = param_snapshot
        trainer_kwargs["ewc_lambda"] = args.ewc_lambda

    trainer = trainer_class(**trainer_kwargs)

    train_result = trainer.train()
    trainer.save_model(str(args.output_dir / "best_model"))
    processor.save_pretrained(str(args.output_dir / "best_model"))

    best_checkpoint = trainer.state.best_model_checkpoint

    validation_stats = evaluate_language(
        model=trainer.model,
        processor=processor,
        rows=validation_rows,
        device=device,
        prompt_language=None,
        task=args.task,
        batch_size=args.eval_batch_size,
    )
    test_stats = evaluate_language(
        model=trainer.model,
        processor=processor,
        rows=test_rows,
        device=device,
        prompt_language=None,
        task=args.task,
        batch_size=args.eval_batch_size,
    )

    result = {
        "model_dir": str(args.model_dir),
        "data_root": str(args.data_root),
        "language": args.language,
        "dataset_dir": str(dataset_dir),
        "train_split": args.train_split,
        "validation_split": args.validation_split,
        "test_split": args.test_split,
        "train_examples": len(train_rows),
        "validation_examples": len(validation_rows),
        "test_examples": len(test_rows),
        "train_batch_size": args.train_batch_size,
        "eval_batch_size": args.eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "device": str(device),
        "best_checkpoint": best_checkpoint,
        "training_metrics": train_result.metrics,
        "validation": {
            "wer": validation_stats["wer"],
            "num_examples": validation_stats["num_examples"],
        },
        "test": {
            "wer": test_stats["wer"],
            "num_examples": test_stats["num_examples"],
        },
        "validation_examples": validation_stats["examples"],
        "test_examples": test_stats["examples"],
    }

    print(json.dumps(result, indent=2, ensure_ascii=False))

    if args.output_json is not None:
        args.output_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    final_snapshot_dir = args.output_dir / "best_model_snapshot"
    save_model_snapshot(model=trainer.model, processor=processor, snapshot_dir=final_snapshot_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())