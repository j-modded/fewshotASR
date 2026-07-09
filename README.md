# Few-Shot Continual Learning for Whisper Tiny on English → Asturian ASR

This project investigates few-shot continual learning for multilingual automatic speech recognition (ASR) using Whisper Tiny and local FLEURS dataset subsets.

The final experimental setup follows a continual learning scenario. The main experiment pipeline is English → Asturian.

```text

### Experimental Stages

```text
1. Baseline
   Evaluate pretrained Whisper Tiny on English and Asturian test sets.

2. English T1
   Fine-tune Whisper Tiny on 1000 English training samples.

3. Sequential Fine-Tuning
   Fine-tune the English T1 model on Asturian subsets.

4. Experience Replay
   Fine-tune on Asturian while replaying English examples.

5. Elastic Weight Consolidation
   Fine-tune on Asturian with an EWC penalty computed from English.
```

The goal is to evaluate whether continual learning methods can adapt Whisper Tiny to low-resource Asturian while retaining English performance.

The methods compared are:

- Sequential Fine-Tuning (FT)
- Experience Replay (ER)
- Elastic Weight Consolidation (EWC)

Evaluation is based on:

- Word Error Rate (WER)
- Forgetting
- Backward Transfer (BWT)

---

## Project Structure

Important scripts:

```text
whisper_fleurs_benchmark.py
    Benchmark Whisper Tiny on local FLEURS subsets.

whisper_asturian_pipeline.py
    Train Whisper Tiny on one language with train/validation/test separation,
    early stopping, and best-checkpoint selection.

run_continual_experiments.py
    Orchestrate the full English → Asturian continual learning pipeline.

continual_learning_utils.py
    Helper functions for experiment configs, replay buffers, metrics, and status tracking.

ewc_utils.py
    Fisher Information Matrix and EWC utilities.

aggregate_results.py
    Aggregate metrics and generate result tables.
```

---

## Dataset

The experiments use local FLEURS subsets stored under:

```text
/data/workingpath/data/fleurs_subset
```

The main experiments use:

```text
English
Asturian
```

Kyrgyz may still appear in some utility definitions, but it is not part of the final English → Asturian continual learning experiment.

---

## Benchmark Whisper Tiny

To evaluate the pretrained Whisper Tiny model:

```bash
source /data/workingpath/venv/bin/activate

python /data/workingpath/codebase/whisper_fleurs_benchmark.py \
    --device cuda:1 \
    --languages english asturian
```

This evaluates the model on the test split and reports WER.

---

## Single-Language Training Pipeline

The single-language training pipeline supports train/validation/test separation and best-checkpoint selection.

Example for Asturian:

```bash
source /data/workingpath/venv/bin/activate

python /data/workingpath/codebase/whisper_asturian_pipeline.py \
    --language asturian \
    --device cuda:1 \
    --train-batch-size 32 \
    --eval-batch-size 64 \
    --epochs 5 \
    --early-stopping-patience 2 \
    --learning-rate 1e-5 \
    --output-dir /data/workingpath/whisper_asturian_pipeline_runs \
    --output-json /data/workingpath/whisper_asturian_pipeline_runs/result.json
```

This script:

- trains on the selected language's `train` split
- evaluates on the `validation` split after every epoch
- selects the best checkpoint based on validation WER
- evaluates the best checkpoint once on the `test` split
- saves the best model under the output directory

---

## Continual Learning Experiments

The main experiment pipeline is English → Asturian.

### Experimental Stages

```text
1. Baseline
   Evaluate pretrained Whisper Tiny on English and Asturian test sets.

2. English T1
   Fine-tune Whisper Tiny on 1000 English training samples.

3. Sequential Fine-Tuning
   Fine-tune the English T1 model on Asturian subsets.

4. Experience Replay
   Fine-tune on Asturian while replaying English examples.

5. Elastic Weight Consolidation
   Fine-tune on Asturian with an EWC penalty computed from English.
```

---

## Training Configuration

Common configuration:

```text
Model: Whisper Tiny
Learning rate: 1e-5
Train batch size: 32
Evaluation batch size: 64
Maximum epochs: 5
Early stopping patience: 2
Checkpoint selection: lowest validation WER
```

English T1 uses:

```text
1000 English training samples
```

Asturian adaptation uses:

```text
100 samples
250 samples
500 samples
```

---

## Run Full Experiment Suite

Recommended detached execution:

```bash
nohup /data/workingpath/venv/bin/python \
    /data/workingpath/codebase/run_continual_experiments.py \
    --experiments-root /data/workingpath/continual_learning_experiments \
    --device cuda:1 \
    > /data/workingpath/orchestration.log 2>&1 &
```

Monitor progress:

```bash
tail -f /data/workingpath/orchestration.log
```

Check active processes:

```bash
ps -ef | grep run_continual_experiments | grep -v grep
ps -ef | grep whisper_asturian_pipeline | grep -v grep
```

Check GPU usage:

```bash
nvidia-smi
```

---

## Resume from a Specific Experiment

To resume from EWC-100:

```bash
nohup /data/workingpath/venv/bin/python \
    /data/workingpath/codebase/run_continual_experiments.py \
    --experiments-root /data/workingpath/continual_learning_experiments \
    --device cuda:1 \
    --continue-from ewc_100 \
    > /data/workingpath/orchestration.log 2>&1 &
```

---

## Experiment Matrix

The full experiment suite contains 11 experiments:

```text
Baseline

English_T1

FT-100
FT-250
FT-500

ER-100
ER-250
ER-500

EWC-100
EWC-250
EWC-500
```

---

## Output Structure

All outputs are written under:

```text
/data/workingpath/continual_learning_experiments
```

Example structure:

```text
continual_learning_experiments/

baseline/
english_t1/

ft_100/
ft_250/
ft_500/

er_100/
er_250/
er_500/

ewc_100/
ewc_250/
ewc_500/

fisher_checkpoint/
experiment_summary.json
```

Each experiment directory contains:

```text
experiment_status.json
metrics.json
result.json
best_model/
training_output/
└── training/
    └── checkpoint-*
```

---

## Metrics

### Word Error Rate

WER is used to measure ASR performance.

```text
Lower WER is better.
```

WER is reported on:

```text
English test split
Asturian test split
```

English test set size:

```text
647 examples
```

Asturian test set size:

```text
946 examples
```

---

### Forgetting

Forgetting is computed with respect to the English task:

```text
Forgetting = English WER after Asturian adaptation - English T1 English WER
```

Interpretation:

```text
Positive Forgetting = English performance degraded
Zero Forgetting     = no change
Negative Forgetting = English performance improved
```

---

### Backward Transfer

Backward Transfer is computed as:

```text
BWT = English T1 English WER - English WER after Asturian adaptation
```

Interpretation:

```text
Positive BWT = later Asturian training improved English performance
Negative BWT = forgetting occurred
```

---

## Final Results

Reference:

```text
English T1 English Test WER = 0.3871
```

| Method | Asturian Samples | Asturian Test WER | English Test WER | Forgetting | BWT | Status |
|---|---:|---:|---:|---:|---:|---|
| FT | 100 | 0.8379 | 0.1639 | -0.2232 | 0.2232 | Complete |
| FT | 250 | 0.7528 | 0.1717 | -0.2154 | 0.2154 | Complete |
| FT | 500 | 0.8312 | 0.1799 | -0.2071 | 0.2071 | Complete |
| ER | 100 | 0.8251 | 0.1571 | -0.2300 | 0.2300 | Complete |
| ER | 250 | 0.8794 | 0.1624 | -0.2246 | 0.2246 | Complete |
| ER | 500 | 1.0168 | 0.1665 | -0.2206 | 0.2206 | Complete |
| EWC | 100 | 0.8429 | 0.1639 | -0.2232 | 0.2232 | Complete |
| EWC | 250 | 0.7505 | 0.1717 | -0.2154 | 0.2154 | Complete |
| EWC | 500 | 0.9259 | 0.1838 | -0.2032 | 0.2032 | Complete |

---

## Baseline and English T1 Reference

| Experiment | English Test WER | Asturian Test WER |
|---|---:|---:|
| Whisper Tiny Baseline | 0.2303 | 1.2537 |
| English T1 | 0.3871 | 1.1181 |

---

## Key Observations

All continual learning methods improve Asturian WER compared with the pretrained Whisper Tiny baseline.

The best Asturian result is achieved by:

```text
EWC-250
Asturian Test WER = 0.7505
```

This is closely followed by:

```text
FT-250
Asturian Test WER = 0.7528
```

Increasing Asturian training data from 250 to 500 samples does not consistently improve performance. This may indicate overfitting, subset effects, or instability in the few-shot setting.

No catastrophic forgetting is observed. All Forgetting values are negative and all BWT values are positive, meaning English WER improved after Asturian adaptation.

---

## Generate Results Summary

To regenerate result tables after experiments complete:

```bash
/data/workingpath/venv/bin/python \
    /data/workingpath/codebase/aggregate_results.py \
    --experiments-root /data/workingpath/continual_learning_experiments \
    --output-markdown /data/workingpath/continual_learning_experiments/results_tables.md
```

This creates:

```text
aggregate_results.json
results_tables.md
```

under the experiment directory.

---

## Notes

The main experiments focus on English → Asturian continual learning. Kyrgyz may remain in some helper scripts for compatibility with earlier experiments, but it is not part of the final experimental matrix reported here.
