"""Retriever for fetching relevant chunks from vector database."""
from typing import List, Dict, Any, Optional
from .embedding_service import EmbeddingService
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Retriever:
    """Retrieves relevant text chunks using vector similarity search."""

    def __init__(self, embedding_service: EmbeddingService, initial_top_k: int = 20):
        """
        Initialize retriever.

        Args:
            embedding_service: EmbeddingService instance for vector operations
            initial_top_k: Initial number of chunks to retrieve (before reranking)
        """
        self.embedding_service = embedding_service
        self.initial_top_k = initial_top_k
        logger.info(f"Retriever initialized with initial_top_k={initial_top_k}")

    def retrieve(
        self,
        query_text: str,
        top_k: int = 5,
        metadata_filter: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Retrieve top-k relevant chunks for a query.

        Args:
            query_text: Query text
            top_k: Number of chunks to return after reranking
            metadata_filter: Optional metadata filter (e.g., {'source': 'dou_articles'})

        Returns:
            Dictionary with 'context' (list of text chunks), 'source_urls' (list), and 'metadatas'
        """
        logger.info(f"Retrieving top-{top_k} chunks for query")

        results = self.embedding_service.get_relevant_context(
            query_text=query_text,
            n_results=self.initial_top_k,
            include_metadata=True
        )

        # Take only the top_k results
        final_context = results["context"][:top_k]
        final_metadatas = results["metadatas"][:top_k]

        # Extract unique source URLs
        source_urls = []
        seen_urls = set()

        for metadata in final_metadatas:
            url = metadata.get("url", "")
            if url and url not in seen_urls:
                source_urls.append(url)
                seen_urls.add(url)

        output = {
            "context": final_context,
            "source_urls": source_urls,
            "metadatas": final_metadatas
        }

        logger.info(f"Retrieved {len(final_context)} chunks from {len(source_urls)} unique sources")
        return output

    def retrieve_with_scores(
        self,
        query_text: str,
        top_k: int = 5,
        metadata_filter: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Retrieve chunks with similarity scores.

        Args:
            query_text: Query text
            top_k: Number of chunks to return
            metadata_filter: Optional metadata filter

        Returns:
            Dictionary with 'context', 'scores', 'source_urls', and 'metadatas'
        """
        results = self.embedding_service.query(
            query_text=query_text,
            n_results=self.initial_top_k,
            where=metadata_filter
        )

        # Take only the top_k results
        final_context = results["documents"][:top_k]
        final_metadatas = results["metadatas"][:top_k]
        final_scores = [1 - d for d in results["distances"][:top_k]]  # Convert distance to similarity

        # Extract unique source URLs
        source_urls = []
        seen_urls = set()

        for metadata in final_metadatas:
            url = metadata.get("url", "")
            if url and url not in seen_urls:
                source_urls.append(url)
                seen_urls.add(url)

        output = {
            "context": final_context,
            "scores": final_scores,
            "source_urls": source_urls,
            "metadatas": final_metadatas
        }

        return output

    def batch_retrieve(
        self,
        query_texts: List[str],
        top_k: int = 5,
        metadata_filter: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve chunks for multiple queries.

        Args:
            query_texts: List of query texts
            top_k: Number of chunks per query
            metadata_filter: Optional metadata filter

        Returns:
            List of result dictionaries
        """
        results = []

        for query_text in query_texts:
            result = self.retrieve(query_text, top_k=top_k, metadata_filter=metadata_filter)
            results.append(result)

        return results