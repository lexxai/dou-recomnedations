"""Reranker for improving retrieval quality."""
from typing import List, Dict, Any, Tuple
import logging

try:
    from sentence_transformers import CrossEncoder
except ImportError:
    CrossEncoder = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Reranker:
    """Re-ranks retrieved chunks using cross-encoder for improved precision."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: str = "cpu"
    ):
        """
        Initialize reranker.

        Args:
            model_name: Name of the CrossEncoder model for reranking
            device: Device to run the model on ('cpu' or 'cuda')
        """
        if CrossEncoder is None:
            raise ImportError(
                "sentence-transformers is required for reranking. "
                "Install it with: pip install sentence-transformers"
            )

        logger.info(f"Loading reranker model: {model_name}")
        self.model = CrossEncoder(model_name, device=device)
        logger.info(f"Reranker model loaded successfully")

    def rerank(
        self,
        query: str,
        chunks: List[str],
        top_k: int = 5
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

        # Create pairs (query, chunk)
        pairs = [[query, chunk] for chunk in chunks]

        # Get scores from cross-encoder
        scores = self.model.predict(pairs)

        # Sort by scores in descending order
        indexed_chunks = list(enumerate(chunks))
        sorted_chunks = sorted(
            indexed_chunks,
            key=lambda x: scores[x[0]],
            reverse=True
        )

        # Take top_k results
        top_results = sorted_chunks[:top_k]

        # Create output with metadata
        output = []
        for idx, chunk in top_results:
            output.append((chunk, float(scores[idx]), None))  # None for metadata initially

        logger.info(f"Reranking complete, returned top_{len(output)} results")
        return output

    def rerank_with_metadata(
        self,
        query: str,
        chunks: List[str],
        metadatas: List[Dict[str, Any]],
        top_k: int = 5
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
            raise ValueError(f"Number of chunks ({len(chunks)}) does not match number of metadatas ({len(metadatas)})")

        return self.rerank(query, chunks, top_k)

    def rerank_combined(
        self,
        query: str,
        chunks: List[str],
        metadatas: List[Dict[str, Any]],
        top_k: int = 5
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
            return {
                "context": [],
                "source_urls": [],
                "scores": [],
                "metadatas": []
            }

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
            "metadatas": final_metadatas
        }

    def rerank_initial(
        self,
        query: str,
        chunks: List[str],
        initial_top_k: int = 20,
        final_top_k: int = 5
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

        return self.rerank_combined(query, top_chunks, metadatas=None, top_k=final_top_k)