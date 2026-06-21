#!/usr/bin/env python3
"""Benchmark Whisper Tiny on the local FLEURS subsets.

Default paths point at the local files already downloaded in this workspace.
The script computes Word Error Rate (WER) over the requested split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import torch
from datasets import Audio, load_from_disk
from jiwer import wer
from transformers import WhisperForConditionalGeneration, WhisperProcessor, logging as hf_logging

hf_logging.set_verbosity_error()

DEFAULT_MODEL_DIR = Path("/data/joysonshrestha/models/whisper-tiny")
DEFAULT_DATA_ROOT = Path("/data/joysonshrestha/data/fleurs_subset")

LANGUAGE_SPECS = {
    "english": {"dataset_dir": "english", "prompt_language": "english"},
    "asturian": {"dataset_dir": "asturian", "prompt_language": None},
    "kyrgyz": {"dataset_dir": "kyrgyz", "prompt_language": None},
}


def normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def batch_iter(items: List[dict], batch_size: int) -> Iterable[List[dict]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def prepare_dataset(data_dir: Path, split: str, limit: Optional[int]) -> List[dict]:
    dataset = load_from_disk(str(data_dir))[split]
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
    if limit is not None:
        dataset = dataset.select(range(min(limit, len(dataset))))

    rows: List[dict] = []
    for example in dataset:
        rows.append(
            {
                "audio": example["audio"],
                "reference": normalize_text(example["transcription"]),
                "id": example["id"],
            }
        )
    return rows


def evaluate_language(
    model: WhisperForConditionalGeneration,
    processor: WhisperProcessor,
    rows: List[dict],
    device: torch.device,
    prompt_language: Optional[str],
    task: str,
    batch_size: int,
) -> Dict[str, object]:
    if prompt_language is None:
        forced_decoder_ids = processor.get_decoder_prompt_ids(task=task)
    else:
        forced_decoder_ids = processor.get_decoder_prompt_ids(language=prompt_language, task=task)
    predictions: List[str] = []
    references: List[str] = []
    per_example: List[Dict[str, str]] = []

    for batch in batch_iter(rows, batch_size):
        audio_arrays = [item["audio"]["array"] for item in batch]
        inputs = processor(
            audio_arrays,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
            return_attention_mask=True,
        )
        input_features = inputs.input_features.to(device)
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        with torch.no_grad():
            generated = model.generate(
                input_features,
                attention_mask=attention_mask,
                forced_decoder_ids=forced_decoder_ids,
                max_new_tokens=128,
            )

        transcripts = processor.batch_decode(generated, skip_special_tokens=True)
        for item, transcript in zip(batch, transcripts):
            prediction = normalize_text(transcript)
            reference = item["reference"]
            predictions.append(prediction)
            references.append(reference)
            per_example.append({"id": item["id"], "prediction": prediction, "reference": reference})

    return {
        "wer": wer(references, predictions),
        "num_examples": len(rows),
        "predictions": predictions,
        "references": references,
        "examples": per_example,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Whisper Tiny on local FLEURS subsets")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--languages",
        nargs="+",
        choices=sorted(LANGUAGE_SPECS.keys()),
        default=sorted(LANGUAGE_SPECS.keys()),
        help="Languages to benchmark",
    )
    parser.add_argument("--split", choices=["train", "validation", "test"], default="test")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of examples for a quick run")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda:1", help='Torch device, defaults to "cuda:1"')
    parser.add_argument("--language", default="en", help="Whisper language token")
    parser.add_argument("--task", default="transcribe", choices=["transcribe", "translate"])
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is not available in this environment")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise SystemExit(
                f"Requested CUDA device {args.device} but only {torch.cuda.device_count()} device(s) are visible"
            )

    processor = WhisperProcessor.from_pretrained(str(args.model_dir))
    model = WhisperForConditionalGeneration.from_pretrained(str(args.model_dir))
    model.to(device)
    model.eval()

    selected_languages = args.languages
    per_language: Dict[str, Dict[str, object]] = {}
    language_examples: Dict[str, List[Dict[str, str]]] = {}
    all_predictions: List[str] = []
    all_references: List[str] = []

    for language_name in selected_languages:
        spec = LANGUAGE_SPECS[language_name]
        data_dir = args.data_root / spec["dataset_dir"]
        rows = prepare_dataset(data_dir, args.split, args.limit)
        if not rows:
            raise SystemExit("No examples found in the selected split")

        stats = evaluate_language(
            model=model,
            processor=processor,
            rows=rows,
            device=device,
            prompt_language=spec["prompt_language"],
            task=args.task,
            batch_size=args.batch_size,
        )
        per_language[language_name] = {
            "data_dir": str(data_dir),
            "prompt_language": spec["prompt_language"],
            "num_examples": stats["num_examples"],
            "wer": stats["wer"],
        }
        language_examples[language_name] = stats["examples"]
        all_predictions.extend(stats["predictions"])
        all_references.extend(stats["references"])

    overall_wer = wer(all_references, all_predictions)
    mean_language_wer = sum(float(item["wer"]) for item in per_language.values()) / len(per_language)
    result = {
        "model_dir": str(args.model_dir),
        "data_root": str(args.data_root),
        "languages": selected_languages,
        "split": args.split,
        "limit": args.limit,
        "batch_size": args.batch_size,
        "device": str(device),
        "overall_wer": overall_wer,
        "mean_language_wer": mean_language_wer,
        "per_language": per_language,
    }
    print(json.dumps(result, indent=2))

    if args.output_json is not None:
        payload = dict(result)
        payload["examples"] = language_examples
        args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
