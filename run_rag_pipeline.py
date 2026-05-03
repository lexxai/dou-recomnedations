#!/usr/bin/env python3
"""Entry point script for the RAG pipeline."""
import argparse
import logging
import sys
from logging import getLogger
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent))

from src.orchestrator import RAGOrchestrator


def main():
    parser = argparse.ArgumentParser(
        description="RAG Pipeline for DOU Articles - Generate answers from DOU corpus"
    )
    parser.add_argument(
        "--test", action="store_true", help="Run on test_questions.jsonl"
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Run on example_questions.jsonl for calibration",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="ua-agent-builder-lab-dev-track/sample_submission.csv",
        help="Output path for results (default: ua-agent-builder-lab-dev-track/sample_submission.csv)",
    )
    parser.add_argument(
        "--questions",
        type=str,
        default="ua-agent-builder-lab-dev-track/test_questions.jsonl",
        help="Path to questions file (default: ua-agent-builder-lab-dev-track/test_questions.jsonl)",
    )
    parser.add_argument(
        "--articles",
        type=str,
        default="ua-agent-builder-lab-dev-track/dou_articles.jsonl",
        help="Path to articles file (default: ua-agent-builder-lab-dev-track/dou_articles.jsonl)",
    )
    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="Disable reranking for faster processing",
    )
    parser.add_argument(
        "--initial-top-k",
        type=int,
        default=20,
        help="Initial number of chunks to retrieve (default: 20)",
    )
    parser.add_argument(
        "--final-top-k",
        type=int,
        default=5,
        help="Number of chunks after reranking (default: 5)",
    )
    parser.add_argument(
        "--build-only",
        action="store_true",
        help="Build index only, don't process questions",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate results against ground truth (only for calibration)",
    )
    parser.add_argument(
        "--ground-truth",
        type=str,
        default="ua-agent-builder-lab-dev-track/example_questions.jsonl",
        help="Path to ground truth for validation (default: ua-agent-builder-lab-dev-track/example_questions.jsonl)",
    )
    parser.add_argument(
        "--provider",
        type=str,
        choices=["openai", "gemini"],
        default="openai",
        # default="gemini",
        help="LLM provider (openai or gemini, default: openai)",
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default="llama3.1:8b",
        # default="gemini-3.1-flash-lite-preview",
        # default="gemma-4-31b-it",
        # default=gemma-4-31b-it,gemma-4-26b-a4b-it,gemini-3.1-flash-lite-preview
        help="model name or comma separated list of models for fallback (default: llama3.1:8b)",
    )

    args = parser.parse_args()

    logger = __import__("logging").getLogger(__name__)

    logging.basicConfig(level=logging.DEBUG)
    logger.setLevel(logging.DEBUG)

    # Check if at least one mode is specified
    if not args.test and not args.calibrate and not args.build_only:
        parser.print_help()
        print("\nError: Please specify --test, --calibrate, or --build-only")
        sys.exit(1)

    # Initialize orchestrator
    orchestrator = RAGOrchestrator(
        articles_path=args.articles,
        output_path=args.output,
        use_reranker=not args.no_rerank,
        initial_top_k=args.initial_top_k,
        final_top_k=args.final_top_k,
        provider=args.provider,
        llm_model=args.llm_model,
    )

    # Build index if requested or if it doesn't exist
    if args.build_only:
        print("Building index only...")
        chunks = orchestrator.build_index()
        print(f"Index built with {chunks} chunks")
        return

    # Build index if needed
    try:
        if orchestrator.embedding_service is None:
            raise RuntimeError("embedding_service not ready")
        collection_size = orchestrator.embedding_service.get_collection_size()
        if collection_size > 0:
            print(f"Using existing index with {collection_size} chunks")
        else:
            print("Index exists but is empty, building it...")
            chunks = orchestrator.build_index()
    except Exception:
        print("Index not found, building it...")
        chunks = orchestrator.build_index()

    # Run calibration if requested
    if args.calibrate:
        print("\nRunning calibration on example_questions.jsonl...")
        results, metrics = orchestrator.calibrate(
            questions_path=args.questions,
            output_path=args.output,
            ground_truth_path=args.ground_truth,
        )
        print(f"\nCalibration complete!")
        print(f"Exact match: {metrics['exact_match']}/{metrics['total_questions']}")
        print(f"Exact match rate: {metrics['exact_match_rate']:.2%}")
        print(f"Claim accuracies:")
        for key, metric in metrics["metrics_by_claim"].items():
            print(
                f"  {key}: {metric['accuracy']:.2%} ({metric['correct']}/{metric['total']})"
            )

    # Run test if requested
    elif args.test:
        print("\nRunning on test_questions.jsonl...")
        results = orchestrator.process_questions(
            questions_path=args.questions, output_path=args.output
        )
        print(f"\nDone! Generated {len(results)} results")
        print(f"Results saved to: {args.output}")

    # Check if validation is requested with test
    if args.test and args.validate:
        print("\nValidating results against ground truth...")
        metrics = orchestrator.validate_results(args.output, args.ground_truth)
        print(f"Exact match: {metrics['exact_match']}/{metrics['total_questions']}")
        print(f"Exact match rate: {metrics['exact_match_rate']:.2%}")
        print(f"Claim accuracies:")
        for key, metric in metrics["metrics_by_claim"].items():
            print(
                f"  {key}: {metric['accuracy']:.2%} ({metric['correct']}/{metric['total']})"
            )


if __name__ == "__main__":
    main()
