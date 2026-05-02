#!/usr/bin/env python3
"""Evaluation script for validating RAG pipeline results."""
import argparse
import json
import csv
from pathlib import Path
from typing import Dict, Any, List


def load_results(results_path: str) -> List[Dict[str, Any]]:
    """Load results from CSV file."""
    results = []
    with open(results_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            results.append(row)
    return results


def load_ground_truth(ground_truth_path: str) -> Dict[str, Dict[str, Any]]:
    """Load ground truth from JSONL file."""
    ground_truth = {}
    with open(ground_truth_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            ground_truth[data["question_id"]] = data
    return ground_truth


def calculate_metrics(results: List[Dict[str, Any]], ground_truth: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Calculate validation metrics."""
    correct = {"c1": 0, "c2": 0, "c3": 0}
    total = {"c1": 0, "c2": 0, "c3": 0}
    exact_match = 0
    total_questions = 0

    for result in results:
        question_id = result["question_id"]

        if question_id not in ground_truth:
            continue

        ground_truth_q = ground_truth[question_id]
        gt_sub_answers = ground_truth_q.get("sub_answers", {})

        total_questions += 1

        for key in ["c1", "c2", "c3"]:
            gt_answer = gt_sub_answers.get(key, "").strip().lower()
            result_answer = result.get(key, "").strip().lower()

            total[key] += 1

            if gt_answer and result_answer == gt_answer:
                correct[key] += 1

        # Exact match if all three are correct
        if total["c1"] and correct["c1"] == total["c1"] and \
           total["c2"] and correct["c2"] == total["c2"] and \
           total["c3"] and correct["c3"] == total["c3"]:
            exact_match += 1

    metrics = {
        "total_questions": total_questions,
        "exact_match": exact_match,
        "exact_match_rate": exact_match / total_questions if total_questions > 0 else 0,
        "metrics_by_claim": {
            key: {
                "correct": correct[key],
                "total": total[key],
                "accuracy": correct[key] / total[key] if total[key] > 0 else 0
            }
            for key in ["c1", "c2", "c3"]
        }
    }

    return metrics


def print_metrics(metrics: Dict[str, Any]):
    """Print metrics in a readable format."""
    print(f"\n{'='*60}")
    print(f"VALIDATION RESULTS")
    print(f"{'='*60}")
    print(f"Total Questions: {metrics['total_questions']}")
    print(f"Exact Match: {metrics['exact_match']}/{metrics['total_questions']}")
    print(f"Exact Match Rate: {metrics['exact_match_rate']:.2%}")
    print(f"\nClaim-wise Accuracy:")
    print(f"{'-'*60}")
    for key, metric in metrics["metrics_by_claim"].items():
        print(f"  {key}: {metric['accuracy']:.2%} ({metric['correct']}/{metric['total']})")
    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate RAG pipeline results"
    )
    parser.add_argument(
        "--results",
        type=str,
        required=True,
        help="Path to results CSV file"
    )
    parser.add_argument(
        "--ground-truth",
        type=str,
        required=True,
        help="Path to ground truth JSONL file"
    )

    args = parser.parse_args()

    # Load data
    print(f"Loading results from: {args.results}")
    results = load_results(args.results)

    print(f"Loading ground truth from: {args.ground_truth}")
    ground_truth = load_ground_truth(args.ground_truth)

    # Calculate metrics
    metrics = calculate_metrics(results, ground_truth)

    # Print results
    print_metrics(metrics)

    # Return exit code based on exact match rate
    if metrics["exact_match_rate"] >= 0.5:
        print("✓ Good performance (≥50% exact match)")
        return 0
    elif metrics["exact_match_rate"] >= 0.3:
        print("⚠ Moderate performance (30-50% exact match)")
        return 1
    else:
        print("✗ Needs improvement (<30% exact match)")
        return 2


if __name__ == "__main__":
    main()