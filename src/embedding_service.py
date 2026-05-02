"""Embedding service using ChromaDB vector database."""
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.utils import embedding_functions
from sentence_transformers import SentenceTransformer
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EmbeddingService:
    """Service for generating embeddings and storing them in ChromaDB."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        # model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
        collection_name: str = "dou_articles",
        persist_directory: str = None,
        device: str = "cpu"
    ):
        """
        Initialize embedding service.

        Args:
            model_name: Name of the Sentence Transformer model
            collection_name: Name of the ChromaDB collection
            persist_directory: Directory to persist ChromaDB index
            device: Device to run the model on ('cpu' or 'cuda')
        """
        self.model_name = model_name
        self.model = None
        self.collection_name = collection_name

        # Initialize persistent directory
        if persist_directory is None:
            persist_directory = Path(__file__).parent.parent / "data" / "embeddings"
        else:
            persist_directory = Path(persist_directory)

        self.persist_directory = persist_directory
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        # Initialize ChromaDB with persistence
        self.client = chromadb.PersistentClient(path=str(self.persist_directory))

        # Initialize Sentence Transformer model
        logger.info(f"Loading model: {model_name}")
        self.model = SentenceTransformer(model_name, device=device)

        self.embedding_dimension = self.model.get_embedding_dimension()
        # self.embedding_dimension = 384 # ChromaDB internally

        huggingface_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=model_name
        )
        # google_ef = embedding_functions.GoogleGenerativeAiEmbeddingFunction(
        #     api_key="YOUR_GOOGLE_API_KEY"
        # )

        # Create or get collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=huggingface_ef
            # ## (uses default ONNX MiniLM by default)
        )

        logger.info(f"Embedding dimension: {self.embedding_dimension}")

    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts.

        Args:
            texts: List of text strings

        Returns:
            List of embedding vectors
        """
        if self.model:
            return self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True).tolist()
        return []

    def ingest_chunks(self, chunks: List[Dict[str, Any]]):
        """
        Ingest chunks into the vector database.

        Args:
            chunks: List of dictionaries with 'text' and 'metadata' keys
        """
        if not chunks:
            logger.warning("No chunks to ingest")
            return

        texts = [chunk["text"] for chunk in chunks]
        metadatas = [chunk.get("metadata", {}) for chunk in chunks]
        ids = [f"chunk_{i}" for i in range(len(chunks))]

        logger.info(f"Ingesting {len(chunks)} chunks into ChromaDB")
        logger.info(f"collection add {texts[:100]=}")
        logger.info(f"collection add {ids[:100]=}")
        logger.info(f"collection add {metadatas[:100]=}")

        self.collection.add(
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )

        logger.info(f"Successfully ingested {len(chunks)} chunks")

    def get_embedding_dimension(self) -> int:
        """Return the dimension of the embedding vectors."""
        return self.embedding_dimension

    def get_collection_size(self) -> int:
        """Return the number of documents in the collection."""
        return self.collection.count()

    def query(
        self,
        query_text: str,
        n_results: int = 5,
        where: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Query the vector database for similar documents.

        Args:
            query_text: Text to query
            n_results: Number of results to return
            where: Optional metadata filter

        Returns:
            Dictionary with 'documents', 'metadatas', and 'distances'
        """
        query_embedding = self.get_embeddings([query_text])[0]

        results = self.collection.query(
            # query_texts=[query_text],
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where
        )

        return {
            "documents": results["documents"][0] if results["documents"] else [],
            "metadatas": results["metadatas"][0] if results["metadatas"] else [],
            "distances": results["distances"][0] if results["distances"] else []
        }

    def get_relevant_context(
        self,
        query_text: str,
        n_results: int = 5,
        include_metadata: bool = True
    ) -> Dict[str, Any]:
        """
        Get relevant context and metadata for a query.

        Args:
            query_text: Query text
            n_results: Number of results
            include_metadata: Whether to include metadata in results

        Returns:
            Dictionary with 'context' (text), 'source_urls' (list), and optionally 'titles'
        """
        results = self.query(query_text, n_results=n_results)

        context = results["documents"]
        metadatas = results["metadatas"]

        # Extract unique source URLs
        source_urls = []
        seen_urls = set()

        for metadata in metadatas:
            url = metadata.get("url", "")
            if url and url not in seen_urls:
                source_urls.append(url)
                seen_urls.add(url)

        output = {
            "context": context,
            "source_urls": source_urls
        }

        return output

    def clear_collection(self):
        """Clear all documents from the collection."""
        logger.info("Clearing collection")
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        logger.info("Collection cleared")