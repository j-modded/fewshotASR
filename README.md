# Whisper Tiny Benchmark

Benchmark `openai/whisper-tiny` on the local FLEURS subsets stored under `/data/joysonshrestha/data/fleurs_subset`.

The benchmark now uses a batch size of 128 for the default evaluation workflow.

## Run

```bash
source /data/joysonshrestha/venv/bin/activate
python /data/joysonshrestha/codebase/whisper_fleurs_benchmark.py --device cuda:1 --limit 20
```

By default, the script evaluates English, Asturian, and Kyrgyz on the test split and prints per-language plus aggregate WER.

To run just English:

```bash
python /data/joysonshrestha/codebase/whisper_fleurs_benchmark.py --languages english --limit 20
```

## Sequential fine-tuning

Use the training script to fine-tune Whisper Tiny on the local languages one at a time and report WER, forgetting, and backward transfer:

```bash
source /data/joysonshrestha/venv/bin/activate
python /data/joysonshrestha/codebase/whisper_fleurs_train.py \
	--device cuda:1 \
	--languages english asturian kyrgyz \
	--train-batch-size 4 \
	--eval-batch-size 128 \
	--epochs 1 \
	--output-json /data/joysonshrestha/whisper_finetune_results.json
```

Interpretation:

- WER: lower is better.
- Forgetting: `final_wer - best_previous_wer` for each language, so positive values mean later training hurt that language.
- Backward transfer: `stage_wer_after_own_training - final_wer` for earlier languages, so positive values mean later training improved retention.

The training script saves snapshots under `/data/joysonshrestha/whisper_finetune_runs/snapshots/` without modifying `/data/joysonshrestha/models/whisper-tiny`.

## Asturian Train/Validation/Test Pipeline

To train Asturian with validation-based checkpoint selection and a final held-out test evaluation, run:

```bash
source /data/joysonshrestha/venv/bin/activate
python /data/joysonshrestha/codebase/whisper_asturian_pipeline.py \
	--device cuda:1 \
	--train-batch-size 32 \
	--eval-batch-size 8 \
	--epochs 1 \
	--output-dir /data/joysonshrestha/whisper_asturian_pipeline_runs \
	--output-json /data/joysonshrestha/whisper_asturian_pipeline_runs/result.json
```

This script:

- trains on the Asturian `train` split
- uses `validation` to pick the best checkpoint by WER
- evaluates the best model once on the `test` split
- saves the best model under the chosen output directory
