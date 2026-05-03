"""Orchestrator for the RAG pipeline."""

import json
import csv
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime

from .data_loader import load_articles, load_all_questions, load_question
from .chunking import TextChunker
from .embedding_service import EmbeddingService
from .retriever import Retriever
from .reranker import Reranker
from .generator import Generator


class RAGOrchestrator:
    """Coordinates the RAG pipeline from query to answers."""

    def __init__(
        self,
        articles_path: str,
        output_path: str,
        embedding_service: Optional[EmbeddingService] = None,
        chunker: Optional[TextChunker] = None,
        reranker: Optional[Reranker] = None,
        generator: Optional[Generator] = None,
        use_reranker: bool = True,
        initial_top_k: int = 20,
        final_top_k: int = 5,
        provider: str = "gemini",
        llm_model: str = "gemini-3.1-flash-lite-preview",
    ):
        """
        Initialize RAG orchestrator.

        Args:
            articles_path: Path to dou_articles.jsonl
            output_path: Path to save results
            embedding_service: Optional pre-initialized EmbeddingService
            chunker: Optional pre-initialized TextChunker
            reranker: Optional pre-initialized Reranker
            generator: Optional pre-initialized Generator
            use_reranker: Whether to use reranking
            initial_top_k: Initial number of chunks to retrieve
            final_top_k: Number of chunks after reranking
            provider: LLM provider - "openai" or "gemini"
            llm_model: Gemini model name (e.g., "gemini-2.0-flash-exp")
        """
        self.articles_path = articles_path
        self.output_path = output_path
        self.use_reranker = use_reranker
        self.initial_top_k = initial_top_k
        self.final_top_k = final_top_k
        self.provider = provider
        self.llm_model = llm_model

        # Initialize components if not provided
        if embedding_service is None:
            self.embedding_service = EmbeddingService(
                persist_directory=str(Path(output_path).parent / "data" / "embeddings")
            )
        else:
            self.embedding_service = embedding_service

        if chunker is None:
            self.chunker = TextChunker(normalize=True)
        else:
            self.chunker = chunker

        if reranker is None and self.use_reranker:
            self.reranker = Reranker()
        else:
            self.reranker = reranker

        if generator is None:
            self.generator = Generator(provider=provider, model=llm_model)
        else:
            self.generator = generator

        # Ensure output directory exists
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    def build_index(self, articles: Optional[List] = None) -> int:
        """
        Build the vector index from articles.

        Args:
            articles: Optional list of articles (if None, loads from file)

        Returns:
            Number of chunks created
        """
        logger = __import__("logging").getLogger(__name__)

        logger.info("Building index...")

        if articles is None:
            articles = load_articles(self.articles_path)

        # Chunk articles
        chunks = self.chunker.chunk_articles(articles)

        # Ingest chunks into vector database
        self.embedding_service.ingest_chunks(chunks)

        # Log index size
        collection_size = self.embedding_service.get_collection_size()
        logger.info(f"Index built successfully with {collection_size} chunks")

        return len(chunks)

    def query(
        self,
        question_id: str,
        question: str,
        subquestions: Dict[str, str],
        lang: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Process a single query through the RAG pipeline.

        Args:
            question_id: Question ID
            question: Original question text
            subquestions: Dictionary of sub-questions
            lang: Language of the question (for language-specific processing)

        Returns:
            Dictionary with question_id, source_urls, c1, c2, c3
        """
        logger = __import__("logging").getLogger(__name__)

        logger.info(f"Processing question {question_id}")

        # Step 1: Retrieve context (with reranking)
        retriever = Retriever(self.embedding_service, initial_top_k=self.initial_top_k)
        retrieval_result = retriever.retrieve(
            question,
            top_k=self.initial_top_k if self.use_reranker else self.final_top_k,
        )

        chunks = retrieval_result["context"]
        source_urls = retrieval_result["source_urls"]

        # Step 2: Rerank if enabled and we have chunks
        if self.use_reranker and chunks:
            logger.info("Applying reranking...")
            rerank_result = self.reranker.rerank_combined(
                question,
                chunks,
                metadatas=retrieval_result.get("metadatas"),
                top_k=self.final_top_k,
            )
            chunks = rerank_result.get("context")
            source_urls = rerank_result.get("source_urls")

        # Step 3: Generate answers
        answer = self.generator.generate_answers(
            query=question, subquestions=subquestions, context=chunks
        )

        result = {
            "question_id": question_id,
            "source_urls": "|".join(source_urls),
            "c1": answer.c1,
            "c2": answer.c2,
            "c3": answer.c3,
        }

        logger.info(
            f"Generated answers for {question_id}: {result['c1']}, {result['c2']}, {result['c3']}"
        )

        return result

    def process_questions(
        self,
        questions_path: str,
        output_path: Optional[str] = None,
        question_ids: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Process multiple questions and save results.

        Args:
            questions_path: Path to test_questions.jsonl
            output_path: Optional custom output path (uses self.output_path if None)
            question_ids: Optional list of specific question IDs to process

        Returns:
            List of result dictionaries
        """
        logger = __import__("logging").getLogger(__name__)

        # Load questions
        all_questions = load_all_questions(questions_path)
        logger.info(f"Loaded {len(all_questions)} questions")

        # Filter by question IDs if specified
        if question_ids:
            all_questions = [
                q for q in all_questions if q.get("question_id") in question_ids
            ]

        # Process each question
        results = []
        for i, q in enumerate(all_questions, 1):
            question_id = q.get("question_id", f"unknown_{i}")
            question = q.get("question", "")
            subquestions = q.get("subquestions", {})
            lang = q.get("lang")

            try:
                result = self.query(question_id, question, subquestions, lang)
                results.append(result)

                logger.info(f"[{i}/{len(all_questions)}] Processed {question_id}")

            except Exception as e:
                logger.error(f"Error processing {question_id}: {e}")

                # Append empty result for failed question
                results.append(
                    {
                        "question_id": question_id,
                        "source_urls": "",
                        "c1": "",
                        "c2": "",
                        "c3": "",
                    }
                )
                if i % 10 == 0:
                    # Save results
                    if output_path:
                        self.save_results(results, output_path)
                    elif self.output_path:
                        self.save_results(results, self.output_path)

        # Save results
        if output_path:
            self.save_results(results, output_path)
        elif self.output_path:
            self.save_results(results, self.output_path)

        return results

    def save_results(self, results: List[Dict[str, Any]], output_path: str):
        """
        Save results to CSV file.

        Args:
            results: List of result dictionaries
            output_path: Path to save results
        """
        logger = __import__("logging").getLogger(__name__)

        # Write to CSV
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)

            # Write header
            writer.writerow(["question_id", "source_urls", "c1", "c2", "c3"])

            # Write results
            for result in results:
                writer.writerow(
                    [
                        result["question_id"],
                        result["source_urls"],
                        result["c1"],
                        result["c2"],
                        result["c3"],
                    ]
                )

        logger.info(f"Saved {len(results)} results to {output_path}")

    def validate_results(
        self, results_path: str, ground_truth_path: str
    ) -> Dict[str, Any]:
        """
        Validate results against ground truth.

        Args:
            results_path: Path to generated results
            ground_truth_path: Path to example_questions.jsonl with ground truth

        Returns:
            Dictionary with validation metrics
        """
        logger = __import__("logging").getLogger(__name__)

        # Load results
        results = []
        with open(results_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                results.append(row)

        # Load ground truth
        ground_truth = load_all_questions(ground_truth_path)
        ground_truth_dict = {q["question_id"]: q for q in ground_truth}

        # Calculate metrics
        correct = {"c1": 0, "c2": 0, "c3": 0}
        total = {"c1": 0, "c2": 0, "c3": 0}
        exact_match = 0
        total_questions = 0

        for result in results:
            question_id = result["question_id"]

            if question_id not in ground_truth_dict:
                continue

            ground_truth_q = ground_truth_dict[question_id]
            gt_sub_answers = ground_truth_q.get("sub_answers", {})

            total_questions += 1

            for key in ["c1", "c2", "c3"]:
                gt_answer = gt_sub_answers.get(key, "").strip().lower()
                result_answer = result.get(key, "").strip().lower()

                total[key] += 1

                if gt_answer and result_answer == gt_answer:
                    correct[key] += 1

            # Exact match if all three are correct
            if (
                total["c1"]
                and correct["c1"] == total["c1"]
                and total["c2"]
                and correct["c2"] == total["c2"]
                and total["c3"]
                and correct["c3"] == total["c3"]
            ):
                exact_match += 1

        metrics = {
            "total_questions": total_questions,
            "exact_match": exact_match,
            "exact_match_rate": (
                exact_match / total_questions if total_questions > 0 else 0
            ),
            "metrics_by_claim": {
                key: {
                    "correct": correct[key],
                    "total": total[key],
                    "accuracy": correct[key] / total[key] if total[key] > 0 else 0,
                }
                for key in ["c1", "c2", "c3"]
            },
        }

        logger.info(
            f"Validation complete: Exact match {exact_match}/{total_questions} ({metrics['exact_match_rate']:.2%})"
        )

        return metrics

    def calibrate(self, questions_path: str, output_path: str, ground_truth_path: str):
        """
        Run calibration on example questions and validate.

        Args:
            questions_path: Path to example_questions.jsonl
            output_path: Path to save calibration results
            ground_truth_path: Path to example_questions.jsonl with ground truth
        """
        logger = __import__("logging").getLogger(__name__)

        logger.info("Starting calibration...")

        # Process questions
        results = self.process_questions(questions_path, output_path)

        # Validate
        metrics = self.validate_results(output_path, ground_truth_path)

        logger.info("Calibration complete!")
        logger.info(
            f"Exact match: {metrics['exact_match']}/{metrics['total_questions']}"
        )
        logger.info(f"Claim accuracies:")
        for key, metric in metrics["metrics_by_claim"].items():
            logger.info(
                f"  {key}: {metric['accuracy']:.2%} ({metric['correct']}/{metric['total']})"
            )

        return results, metrics
