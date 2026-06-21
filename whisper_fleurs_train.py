#!/usr/bin/env python3
"""Sequentially fine-tune Whisper Tiny on local FLEURS languages.

This script reuses the local FLEURS subsets already stored in this workspace.
It trains on the selected languages one at a time, evaluates after each stage,
and reports:

- WER per language after each training stage
- forgetting, defined on WER as final_wer - best_previous_wer
- backward transfer, defined on WER as stage_wer_after_own_training - final_wer

Positive backward transfer means later stages improved an earlier language.
Positive forgetting means later stages made an earlier language worse.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
    logging as hf_logging,
    set_seed,
)

from whisper_fleurs_benchmark import LANGUAGE_SPECS, evaluate_language, prepare_dataset

hf_logging.set_verbosity_error()

DEFAULT_MODEL_DIR = Path("/data/joysonshrestha/models/whisper-tiny")
DEFAULT_DATA_ROOT = Path("/data/joysonshrestha/data/fleurs_subset")
DEFAULT_OUTPUT_DIR = Path("/data/joysonshrestha/whisper_finetune_runs")


class WhisperTrainDataset(Dataset):
    def __init__(self, rows: List[dict]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        return self.rows[index]


@dataclass
class SpeechSeq2SeqCollator:
    processor: WhisperProcessor

    def __call__(self, features: List[dict]) -> Dict[str, torch.Tensor]:
        audio_arrays = [feature["audio"]["array"] for feature in features]
        texts = [feature["reference"] for feature in features]

        inputs = self.processor(
            audio_arrays,
            sampling_rate=16000,
            return_tensors="pt",
            padding="max_length",
            max_length=self.processor.feature_extractor.n_samples,
            return_attention_mask=True,
            truncation=True,
        )
        labels = self.processor.tokenizer(
            text_target=texts,
            return_tensors="pt",
            padding=True,
        )

        label_ids = labels["input_ids"].masked_fill(labels["attention_mask"].ne(1), -100)
        if label_ids.shape[1] > 0 and (label_ids[:, 0] == self.processor.tokenizer.bos_token_id).all():
            label_ids = label_ids[:, 1:]

        batch = {
            "input_features": inputs.input_features,
            "labels": label_ids,
        }

        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            batch["attention_mask"] = attention_mask

        return batch


def compute_stage_metrics(history: List[Dict[str, float]], languages: List[str]) -> Dict[str, object]:
    per_language_history = {language: [] for language in languages}
    for stage in history:
        for language in languages:
            per_language_history[language].append(float(stage[language]))

    final_stage = history[-1]
    per_language_final = {language: float(final_stage[language]) for language in languages}
    per_language_best = {language: min(values) for language, values in per_language_history.items()}
    per_language_forgetting = {
        language: per_language_final[language] - per_language_best[language]
        for language in languages
    }

    per_language_backward_transfer: Dict[str, Optional[float]] = {}
    for index, language in enumerate(languages):
        if index == len(languages) - 1:
            per_language_backward_transfer[language] = None
            continue
        stage_wer_after_own_training = history[index][language]
        per_language_backward_transfer[language] = stage_wer_after_own_training - per_language_final[language]

    mean_final_wer = sum(per_language_final.values()) / len(per_language_final)
    mean_forgetting = sum(per_language_forgetting.values()) / len(per_language_forgetting)
    bwt_values = [value for value in per_language_backward_transfer.values() if value is not None]
    mean_backward_transfer = sum(bwt_values) / len(bwt_values) if bwt_values else None

    return {
        "per_language_final_wer": per_language_final,
        "per_language_best_wer": per_language_best,
        "per_language_forgetting": per_language_forgetting,
        "per_language_backward_transfer": per_language_backward_transfer,
        "mean_final_wer": mean_final_wer,
        "mean_forgetting": mean_forgetting,
        "mean_backward_transfer": mean_backward_transfer,
    }


def train_on_language(
    model: WhisperForConditionalGeneration,
    processor: WhisperProcessor,
    rows: List[dict],
    device: torch.device,
    output_dir: Path,
    language_name: str,
    train_batch_size: int,
    gradient_accumulation_steps: int,
    epochs: float,
    learning_rate: float,
    warmup_steps: int,
    weight_decay: float,
    logging_steps: int,
    max_steps: int,
    num_workers: int,
    seed: int,
) -> None:
    train_dataset = WhisperTrainDataset(rows)
    collator = SpeechSeq2SeqCollator(processor=processor)

    stage_output_dir = output_dir / language_name
    stage_output_dir.mkdir(parents=True, exist_ok=True)

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(stage_output_dir),
        per_device_train_batch_size=train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,
        weight_decay=weight_decay,
        num_train_epochs=epochs,
        max_steps=max_steps,
        fp16=device.type == "cuda" and torch.cuda.is_available(),
        bf16=False,
        logging_steps=logging_steps,
        save_strategy="no",
        evaluation_strategy="no",
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=num_workers,
        predict_with_generate=False,
        seed=seed,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=collator,
    )

    trainer.train()


def save_model_snapshot(
    model: WhisperForConditionalGeneration,
    processor: WhisperProcessor,
    snapshot_dir: Path,
) -> None:
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(snapshot_dir)
    processor.save_pretrained(snapshot_dir)


def main() -> int:
    parser = argparse.ArgumentParser(description="Sequentially fine-tune Whisper Tiny on local FLEURS subsets")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--languages",
        nargs="+",
        choices=sorted(LANGUAGE_SPECS.keys()),
        default=sorted(LANGUAGE_SPECS.keys()),
        help="Training order and evaluation languages",
    )
    parser.add_argument("--train-split", choices=["train", "validation", "test"], default="train")
    parser.add_argument("--eval-split", choices=["train", "validation", "test"], default="test")
    parser.add_argument("--max-train-examples", type=int, default=None)
    parser.add_argument("--max-eval-examples", type=int, default=None)
    parser.add_argument("--train-batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--task", default="transcribe", choices=["transcribe", "translate"])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)

    requested_device = torch.device(args.device)
    if requested_device.type == "cuda":
        if requested_device.index is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(requested_device.index)
            device = torch.device("cuda:0")
        else:
            device = requested_device
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is not available in this environment")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise SystemExit(
                f"Requested CUDA device {args.device} but only {torch.cuda.device_count()} device(s) are visible"
            )
    else:
        device = requested_device

    processor = WhisperProcessor.from_pretrained(str(args.model_dir))
    model = WhisperForConditionalGeneration.from_pretrained(str(args.model_dir))
    model.to(device)
    model.config.use_cache = False
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.eval()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    base_snapshot_dir = args.output_dir / "snapshots" / "base_model"
    save_model_snapshot(model=model, processor=processor, snapshot_dir=base_snapshot_dir)

    stage_history: List[Dict[str, float]] = []
    stage_reports: List[Dict[str, object]] = []
    final_language_examples: Dict[str, List[Dict[str, str]]] = {}
    snapshot_paths: List[Dict[str, str]] = []

    for stage_index, language_name in enumerate(args.languages, start=1):
        spec = LANGUAGE_SPECS[language_name]
        train_dir = args.data_root / spec["dataset_dir"]
        train_rows = prepare_dataset(train_dir, args.train_split, args.max_train_examples)
        if not train_rows:
            raise SystemExit(f"No training examples found for {language_name} in split {args.train_split}")

        train_on_language(
            model=model,
            processor=processor,
            rows=train_rows,
            device=device,
            output_dir=args.output_dir,
            language_name=f"stage_{stage_index}_{language_name}",
            train_batch_size=args.train_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            warmup_steps=args.warmup_steps,
            weight_decay=args.weight_decay,
            logging_steps=args.logging_steps,
            max_steps=args.max_steps,
            num_workers=args.num_workers,
            seed=args.seed,
        )

        snapshot_dir = args.output_dir / "snapshots" / f"stage_{stage_index:02d}_{language_name}"
        save_model_snapshot(model=model, processor=processor, snapshot_dir=snapshot_dir)
        snapshot_paths.append({"stage": stage_index, "language": language_name, "path": str(snapshot_dir)})

        model.eval()
        stage_eval_wer: Dict[str, float] = {}
        stage_examples: Dict[str, List[Dict[str, str]]] = {}
        for eval_language in args.languages:
            eval_spec = LANGUAGE_SPECS[eval_language]
            eval_dir = args.data_root / eval_spec["dataset_dir"]
            eval_rows = prepare_dataset(eval_dir, args.eval_split, args.max_eval_examples)
            if not eval_rows:
                raise SystemExit(f"No eval examples found for {eval_language} in split {args.eval_split}")

            stats = evaluate_language(
                model=model,
                processor=processor,
                rows=eval_rows,
                device=device,
                prompt_language=eval_spec["prompt_language"],
                task=args.task,
                batch_size=args.eval_batch_size,
            )
            stage_eval_wer[eval_language] = float(stats["wer"])
            stage_examples[eval_language] = stats["examples"]

        stage_history.append(stage_eval_wer)
        final_language_examples = stage_examples
        stage_reports.append(
            {
                "stage": stage_index,
                "trained_language": language_name,
                "train_examples": len(train_rows),
                "eval_wer": stage_eval_wer,
            }
        )

        if device.type == "cuda":
            torch.cuda.empty_cache()

    metrics = compute_stage_metrics(stage_history, args.languages)
    result = {
        "model_dir": str(args.model_dir),
        "data_root": str(args.data_root),
        "languages": args.languages,
        "train_split": args.train_split,
        "eval_split": args.eval_split,
        "train_batch_size": args.train_batch_size,
        "eval_batch_size": args.eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "device": str(device),
        "snapshots": snapshot_paths,
        "stages": stage_reports,
        "metrics": metrics,
    }

    print(json.dumps(result, indent=2, ensure_ascii=False))

    if args.output_json is not None:
        payload = dict(result)
        payload["examples"] = final_language_examples
        args.output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    final_model_dir = args.output_dir / "snapshots" / "final_model"
    save_model_snapshot(model=model, processor=processor, snapshot_dir=final_model_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())