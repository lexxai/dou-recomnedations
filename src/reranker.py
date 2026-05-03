"""Reranker for improving retrieval quality."""

import json
from typing import List, Dict, Any, Tuple
import logging


logger = logging.getLogger(__name__)


class Reranker:
    """Re-ranks retrieved chunks using cross-encoder for improved precision."""

    def __init__(
        self, model_name: str = None, device: str = "cpu", provider: str = None
    ):
        """
        Initialize reranker.

        Args:
            model_name: Name of the CrossEncoder model for reranking
            device: Device to run the model on ('cpu' or 'cuda')
        """

        self.provider = provider or "hf"
        self.client = None
        self.model = None
        if self.provider == "hf":
            try:
                from sentence_transformers import CrossEncoder
            except ImportError:
                CrossEncoder = None

            if CrossEncoder is None:
                raise ImportError(
                    "sentence-transformers is required for reranking. "
                    "Install it with: pip install sentence-transformers"
                )
            self.model_name = model_name or "BAAI/bge-reranker-v2-m3"
            logger.info(f"Loading reranker model: {self.model_name}")
            self.model = CrossEncoder(self.model_name, device=device)
            logger.info(f"Reranker model loaded successfully")

        if self.provider == "ollama":
            try:
                import ollama
            except ImportError:
                raise ValueError(
                    "The ollama python package is not installed. Please install it with `uv add ollama`"
                )
            self.model_name = model_name or "dengcao/Qwen3-Reranker-0.6B:Q8_0"
            self.client = ollama

    def build_prompt(self, instruction, query, doc):
        return (
            "<|im_start|>system\n"
            "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
            'Note that the answer can only be "yes" or "no".<|im_end|>\n'
            "<|im_start|>user\n"
            f"<Instruct>: {instruction}\n\n"
            f"<Query>: {query}\n\n"
            f"<Document>: {doc}<|im_end|>\n"
            "<|im_start|>assistant\n"
            "<think>\n\n</think>\n\n"
        )

    def rerank_qwen(
        self,
        query,
        doc,
        instruction="Given a web search query, retrieve relevant passages that answer the query",
    ):
        prompt = self.build_prompt(instruction, query, doc)
        response = self.client.generate(
            model=self.model_name,
            raw=True,
            prompt=prompt,
            format="json",
            stream=False,
            options={
                "temperature": 0,
                "num_predict": 50,  # Enough for a list of 5 numbers
            },
        )
        result = response.json()
        if isinstance(result, dict) and "response" in result:
            answer = result.get("response", "").strip().lower()
            return answer  # "yes" or "no"
        return None

    def rerank_in_batches(self, query, documents, batch_size=5, top_k=5):
        all_scored_results = []

        # 1. Split the 20 documents into batches of 5
        for i in range(0, len(documents), batch_size):
            batch = documents[i : i + batch_size]

            # 2. Build a batch prompt
            docs_text = ""
            for idx, doc in enumerate(batch):
                docs_text += f"ID {idx}: {doc}\n\n"

            prompt = f"""
            Query: {query}
            Rank these {len(batch)} documents by relevance. 
            Return ONLY a JSON list of scores (0.0 to 1.0) in the same order as the IDs.
            Example: [0.85, 0.12, 0.50, 0.05, 0.90]

            Documents:
            {docs_text}

            Scores JSON:"""

            # 3. Call Ollama
            response = self.client.generate(
                model=self.model_name,
                prompt=prompt,
                format="json",
                stream=False,
                options={
                    "temperature": 0,
                    "num_predict": 50,  # Enough for a list of 5 numbers
                },
            )

            # 4. Parse the scores and pair them with the documents
            try:
                scores = json.loads(response["response"])
                for j, score in enumerate(scores):
                    if j < len(batch):
                        all_scored_results.append({"doc": batch[j], "score": score})
            except Exception as e:
                print(f"Error in batch {i}: {e}")

        # 5. Final Sort: Rank all 20 documents based on the scores collected
        all_scored_results.sort(key=lambda x: x["score"], reverse=True)

        # 6. Return only the Top 5
        return all_scored_results[:top_k]

    def rerank_documents(
        self,
        query,
        documents,
        top_k: int = 5,
    ) -> list[dict]:
        scored_docs = []

        for doc in documents:
            r1 = self.rerank_qwen(query, doc)
            logger.info(f"{r1=}")
            # Cross-encoders expect the Query and Document together
            # Qwen3-Reranker usually works best with a specific format:
            prompt = f"Query: {query}\nDocument: {doc}\nDoes this document answer the query? Answer with a score from 0 to 1."

            response = self.client.generate(
                model=self.model_name,
                prompt=prompt,
                stream=False,
                options={
                    "temperature": 0,  # Keep it deterministic
                    "num_predict": top_k,  # STOP immediately after generating the score
                    "stop": ["\n"],  # Extra safety: stop at a new line
                },
            )

            # Extract the score from the text response
            try:
                score_text = response.get("response", "").strip()
                score = float("".join(c for c in score_text if c.isdigit() or c == "."))
            except ValueError:
                score = 0.0  # Fallback if model gives non-numeric text

            scored_docs.append({"doc": doc, "score": score})

        # Sort documents by score descending
        sorted_docs = sorted(scored_docs, key=lambda x: x["score"], reverse=True)
        return sorted_docs[:top_k]

    def rerank(
        self, query: str, chunks: List[str], top_k: int = 5
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        """
        Re-rank chunks based on their relevance to the query.

        Args:
            query: Query text
            chunks: List of text chunks to rerank
            top_k: Number of top results to return

        Returns:
            List of tuples (chunk, score, metadata)
        """
        if not chunks:
            logger.warning("No chunks to rerank")
            return []

        logger.info(f"Reranking {len(chunks)} chunks for query")
        sorted_chunks = None
        if self.model is not None:
            # Create pairs (query, chunk)
            pairs = [[query, chunk] for chunk in chunks]

            # Get scores from cross-encoder
            scores = self.model.predict(pairs)

            # Sort by scores in descending order
            indexed_chunks = list(enumerate(chunks))
            sorted_chunks = sorted(
                indexed_chunks, key=lambda x: scores[x[0]], reverse=True
            )

        elif self.client is not None:
            sorted_chunks = self.rerank_documents(query, chunks, top_k=top_k)

        if not sorted_chunks:
            logger.error("Empty Reranker sorted_chunks")
            return []
        # Take top_k results
        top_results = sorted_chunks[:top_k]

        # Create output with metadata
        output = []
        for idx, chunk in top_results:
            output.append(
                (chunk, float(scores[idx]), None)
            )  # None for metadata initially

        logger.info(f"Reranking complete, returned top_{len(output)} results")
        return output

    def rerank_with_metadata(
        self,
        query: str,
        chunks: List[str],
        metadatas: List[Dict[str, Any]],
        top_k: int = 5,
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        """
        Re-rank chunks with metadata attached.

        Args:
            query: Query text
            chunks: List of text chunks to rerank
            metadatas: List of metadata dictionaries
            top_k: Number of top results to return

        Returns:
            List of tuples (chunk, score, metadata)
        """
        if len(chunks) != len(metadatas):
            raise ValueError(
                f"Number of chunks ({len(chunks)}) does not match number of metadatas ({len(metadatas)})"
            )

        return self.rerank(query, chunks, top_k)

    def rerank_combined(
        self,
        query: str,
        chunks: List[str],
        metadatas: List[Dict[str, Any]],
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """
        Re-rank chunks and return combined results with source URLs.

        Args:
            query: Query text
            chunks: List of text chunks to rerank
            metadatas: List of metadata dictionaries
            top_k: Number of top results to return

        Returns:
            Dictionary with 'context', 'source_urls', 'scores', and 'metadatas'
        """
        if not chunks:
            return {"context": [], "source_urls": [], "scores": [], "metadatas": []}

        # Get reranked results with metadata
        reranked = self.rerank_with_metadata(query, chunks, metadatas, top_k)

        # Extract components
        context = [result[0] for result in reranked]
        scores = [result[1] for result in reranked]
        final_metadatas = [result[2] for result in reranked]

        # Extract unique source URLs
        source_urls = []
        seen_urls = set()

        for metadata in final_metadatas:
            url = metadata.get("url", "") if isinstance(metadata, dict) else ""
            if url and url not in seen_urls:
                source_urls.append(url)
                seen_urls.add(url)

        return {
            "context": context,
            "source_urls": source_urls,
            "scores": scores,
            "metadatas": final_metadatas,
        }

    def rerank_initial(
        self,
        query: str,
        chunks: List[str],
        initial_top_k: int = 20,
        final_top_k: int = 5,
    ) -> Dict[str, Any]:
        """
        Re-rank initial retrieval results to improve precision.

        This method first retrieves initial_top_k chunks, then reranks them
        to return only the most relevant final_top_k chunks.

        Args:
            query: Query text
            chunks: List of all retrieved chunks (initial results)
            initial_top_k: Number of initial chunks to consider
            final_top_k: Number of final chunks to return after reranking

        Returns:
            Dictionary with 'context', 'source_urls', 'scores', and 'metadatas'
        """
        if initial_top_k > len(chunks):
            initial_top_k = len(chunks)

        top_chunks = chunks[:initial_top_k]

        return self.rerank_combined(
            query, top_chunks, metadatas=None, top_k=final_top_k
        )
