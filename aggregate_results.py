#!/usr/bin/env python3
"""Aggregate and analyze results from continual learning experiments."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_EXPERIMENTS_ROOT = Path("/data/joysonshrestha/continual_learning_experiments")


def load_experiment_metrics(exp_dir: Path) -> Optional[Dict]:
    """Load metrics from a single experiment."""
    metrics_file = exp_dir / "metrics.json"
    if not metrics_file.exists():
        return None
    return json.loads(metrics_file.read_text(encoding="utf-8"))


def aggregate_experiments(experiments_root: Path) -> Dict:
    """Aggregate metrics from all experiments."""
    results = {}

    for exp_dir in sorted(experiments_root.iterdir()):
        if not exp_dir.is_dir():
            continue

        metrics = load_experiment_metrics(exp_dir)
        if metrics is None:
            continue

        exp_name = exp_dir.name
        results[exp_name] = metrics

    return results


def generate_main_results_table(results: Dict) -> str:
    """Generate Main Results Table from Whisper_fewshot.md specification."""
    lines = ["# Main Results Table", "", "| Method | Asturian Samples | English WER ↓ | Asturian WER ↓ | Forgetting ↓ | BWT ↑ |"]
    lines.append("|----------|----------|----------|----------|----------|----------|")

    # Baseline
    if "baseline" in results:
        baseline = results["baseline"]
        lines.append(f"| Whisper Tiny Baseline | 0 | {baseline.get('english_test_wer', 'N/A'):.4f} | {baseline.get('asturian_test_wer', 'N/A'):.4f} | N/A | N/A |")

    # English T1
    if "english_t1" in results:
        english_t1 = results["english_t1"]
        lines.append(f"| English T1 (Baseline) | 0 | {english_t1.get('english_test_wer', 'N/A'):.4f} | {english_t1.get('asturian_test_wer', 'N/A'):.4f} | N/A | N/A |")

    # Sequential FT
    for n_samples in [100, 250, 500]:
        exp_name = f"ft_{n_samples}"
        if exp_name in results:
            res = results[exp_name]
            forgetting = res.get("forgetting", "N/A")
            bwt = res.get("bwt", "N/A")
            forgetting_str = f"{forgetting:.4f}" if isinstance(forgetting, float) else forgetting
            bwt_str = f"{bwt:.4f}" if isinstance(bwt, float) else bwt
            lines.append(
                f"| Sequential FT | {n_samples} | {res.get('english_test_wer', 'N/A'):.4f} | {res.get('asturian_test_wer', 'N/A'):.4f} | {forgetting_str} | {bwt_str} |"
            )

    # Experience Replay
    for n_samples in [100, 250, 500]:
        exp_name = f"er_{n_samples}"
        if exp_name in results:
            res = results[exp_name]
            forgetting = res.get("forgetting", "N/A")
            bwt = res.get("bwt", "N/A")
            forgetting_str = f"{forgetting:.4f}" if isinstance(forgetting, float) else forgetting
            bwt_str = f"{bwt:.4f}" if isinstance(bwt, float) else bwt
            lines.append(
                f"| Experience Replay | {n_samples} | {res.get('english_test_wer', 'N/A'):.4f} | {res.get('asturian_test_wer', 'N/A'):.4f} | {forgetting_str} | {bwt_str} |"
            )

    # EWC
    for n_samples in [100, 250, 500]:
        exp_name = f"ewc_{n_samples}"
        if exp_name in results:
            res = results[exp_name]
            forgetting = res.get("forgetting", "N/A")
            bwt = res.get("bwt", "N/A")
            forgetting_str = f"{forgetting:.4f}" if isinstance(forgetting, float) else forgetting
            bwt_str = f"{bwt:.4f}" if isinstance(bwt, float) else bwt
            lines.append(
                f"| Elastic Weight Consolidation | {n_samples} | {res.get('english_test_wer', 'N/A'):.4f} | {res.get('asturian_test_wer', 'N/A'):.4f} | {forgetting_str} | {bwt_str} |"
            )

    return "\n".join(lines)


def generate_retention_analysis_table(results: Dict) -> str:
    """Generate Retention Analysis Table."""
    lines = ["# Retention Analysis Table", "", "| Method | Samples | English WER After English Training ↓ | English WER After Asturian Training ↓ | Forgetting ↓ | BWT ↑ |"]
    lines.append("|----------|----------|----------|----------|----------|----------|")

    # Get English T1 WER as reference (English WER after English training)
    english_t1_wer = None
    if "english_t1" in results:
        english_t1_wer = results["english_t1"].get("english_test_wer", None)

    if english_t1_wer is None:
        logger.warning("English T1 WER not found; skipping retention analysis")
        return ""

    # Sequential FT
    for n_samples in [100, 250, 500]:
        exp_name = f"ft_{n_samples}"
        if exp_name in results:
            res = results[exp_name]
            english_after_ast = res.get("english_test_wer", "N/A")
            forgetting = res.get("forgetting", "N/A")
            bwt = res.get("bwt", "N/A")
            forgetting_str = f"{forgetting:.4f}" if isinstance(forgetting, float) else forgetting
            bwt_str = f"{bwt:.4f}" if isinstance(bwt, float) else bwt
            lines.append(f"| FT | {n_samples} | {english_t1_wer:.4f} | {english_after_ast:.4f} | {forgetting_str} | {bwt_str} |")

    # Experience Replay
    for n_samples in [100, 250, 500]:
        exp_name = f"er_{n_samples}"
        if exp_name in results:
            res = results[exp_name]
            english_after_ast = res.get("english_test_wer", "N/A")
            forgetting = res.get("forgetting", "N/A")
            bwt = res.get("bwt", "N/A")
            forgetting_str = f"{forgetting:.4f}" if isinstance(forgetting, float) else forgetting
            bwt_str = f"{bwt:.4f}" if isinstance(bwt, float) else bwt
            lines.append(f"| ER | {n_samples} | {english_t1_wer:.4f} | {english_after_ast:.4f} | {forgetting_str} | {bwt_str} |")

    # EWC
    for n_samples in [100, 250, 500]:
        exp_name = f"ewc_{n_samples}"
        if exp_name in results:
            res = results[exp_name]
            english_after_ast = res.get("english_test_wer", "N/A")
            forgetting = res.get("forgetting", "N/A")
            bwt = res.get("bwt", "N/A")
            forgetting_str = f"{forgetting:.4f}" if isinstance(forgetting, float) else forgetting
            bwt_str = f"{bwt:.4f}" if isinstance(bwt, float) else bwt
            lines.append(f"| EWC | {n_samples} | {english_t1_wer:.4f} | {english_after_ast:.4f} | {forgetting_str} | {bwt_str} |")

    return "\n".join(lines)


def compute_aggregate_stats(results: Dict) -> Dict:
    """Compute aggregate statistics across methods."""
    stats = {}

    # Average forgetting per method
    for method in ["ft", "er", "ewc"]:
        forgetting_values = []
        bwt_values = []
        for n_samples in [100, 250, 500]:
            exp_name = f"{method}_{n_samples}"
            if exp_name in results:
                res = results[exp_name]
                if isinstance(res.get("forgetting"), float):
                    forgetting_values.append(res["forgetting"])
                if isinstance(res.get("bwt"), float):
                    bwt_values.append(res["bwt"])

        if forgetting_values:
            stats[f"{method}_avg_forgetting"] = sum(forgetting_values) / len(forgetting_values)
        if bwt_values:
            stats[f"{method}_avg_bwt"] = sum(bwt_values) / len(bwt_values)

    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Aggregate continual learning experiment results")
    parser.add_argument("--experiments-root", type=Path, default=DEFAULT_EXPERIMENTS_ROOT)
    parser.add_argument("--output-markdown", type=Path, default=None)
    args = parser.parse_args()

    if not args.experiments_root.exists():
        logger.error(f"Experiments root not found: {args.experiments_root}")
        return 1

    logger.info(f"Loading experiments from {args.experiments_root}")
    results = aggregate_experiments(args.experiments_root)

    if not results:
        logger.warning("No experiments found")
        return 1

    logger.info(f"Loaded {len(results)} experiments")

    # Generate tables
    main_table = generate_main_results_table(results)
    retention_table = generate_retention_analysis_table(results)
    stats = compute_aggregate_stats(results)

    # Print to console
    print(main_table)
    print()
    print(retention_table)
    print()
    print("# Aggregate Statistics")
    print()
    for key, value in sorted(stats.items()):
        print(f"- {key}: {value:.4f}")

    # Save to markdown if requested
    if args.output_markdown:
        markdown_content = f"""{main_table}

{retention_table}

# Aggregate Statistics

"""
        for key, value in sorted(stats.items()):
            markdown_content += f"- {key}: {value:.4f}\n"

        args.output_markdown.write_text(markdown_content, encoding="utf-8")
        logger.info(f"Markdown output saved to {args.output_markdown}")

    # Save aggregated results as JSON
    json_output = args.experiments_root / "aggregate_results.json"
    aggregate_data = {
        "experiments": results,
        "aggregate_stats": stats,
        "main_table": main_table,
        "retention_table": retention_table,
    }
    json_output.write_text(json.dumps(aggregate_data, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"JSON results saved to {json_output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
