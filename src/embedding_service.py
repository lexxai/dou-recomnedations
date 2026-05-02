"""Embedding service using ChromaDB vector database."""
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.utils import embedding_functions

from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Service for generating embeddings and storing them in ChromaDB."""

    def __init__(
        self,
        # model_name: str = "all-MiniLM-L6-v2",
        # model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
        model_name: str = "paraphrase-multilingual:latest",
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
        self.embedding_function = None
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
        # from sentence_transformers import SentenceTransformer
        # self.model = SentenceTransformer(model_name, device=device)

        # self.embedding_dimension = self.model.get_embedding_dimension()
        self.embedding_dimension = 384 # ChromaDB internally

        # embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
        #     model_name=model_name
        # )
        # embedding_function = embedding_functions.GoogleGenerativeAiEmbeddingFunction(
        #     api_key="YOUR_GOOGLE_API_KEY"
        # )
        self.embedding_function = embedding_functions.OllamaEmbeddingFunction(
            url="http://localhost:11434",
            model_name=model_name
        )

        # DANGER!!!  IT DELETES ALL DATA OF CHUNKS
        # try:
        #     self.client.delete_collection(name=collection_name)
        #     print(f"Deleted old collection: {collection_name}")
        # except:
        #     ...  # Collection didn't exist, that's fine

        # Create or get collection
        if self.embedding_function is not None:
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
                embedding_function=self.embedding_function
            )
        else:
            # Built ONXX  "all-MiniLM-L6-v2" - 384 model
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"}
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
        elif self.embedding_function is not None:
            result = self.embedding_function(texts)
            return result #noqa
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

    def ingest_chunks(self, chunks: List[Dict[str, Any]], batch_size: int = 1000):
        """
        Ingest chunks into the vector database in batches.

        Args:
            chunks: List of dictionaries with 'text' and 'metadata' keys
            batch_size: The maximum number of chunks to process in a single batch.
        """
        if not chunks:
            logger.warning("No chunks to ingest")
            return

        total_chunks = len(chunks)
        logger.info(f"Starting ingestion of {total_chunks} chunks into ChromaDB with batch size {batch_size}.")

        batches = [chunks[i:i + batch_size] for i in range(0, total_chunks, batch_size)]
        total_ingested = 0

        for i, batch in enumerate(batches):
            batch_size_actual = len(batch)

            # Extract data for the current batch
            texts = [chunk["text"] for chunk in batch]
            metadatas = [chunk.get("metadata", {}) for chunk in batch]

            # Generate IDs, ensuring global uniqueness across batches
            # The ID must be unique across all chunks in the entire dataset.
            start_index = total_ingested
            ids = [f"chunk_{start_index + j}" for j in range(batch_size_actual)]

            logger.info(
                f"Processing batch {i + 1}/{len(batches)}: {batch_size_actual} chunks (Total: {start_index + batch_size_actual}/{total_chunks})")
            logger.debug(f"collection add texts[:2]: {texts[:2]}")
            logger.debug(f"collection add ids[:2]: {ids[:2]}")
            logger.debug(f"collection add metadatas[:2]: {metadatas[:2]}")

            try:
                self.collection.add(
                    documents=texts,
                    metadatas=metadatas,
                    ids=ids
                )
                logger.info(f"Successfully added batch {i + 1} of {batch_size_actual} chunks.")
            except Exception as e:
                logger.error(f"Error adding batch {i + 1}: {e}")
                # Depending on the error, you might want to break or continue

            total_ingested += batch_size_actual

        logger.info(f"Successfully completed ingestion of {total_ingested} chunks.")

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
        if len(query_embedding):
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=where
            )
        else:
            results = self.collection.query(
                query_texts=[query_text],
                n_results=n_results,
                where=where
            )

        # logger.info(f"Query {results=}")

        respopnse = {
            "documents": results["documents"][0] if results.get("documents") else [],
            "metadatas": results["metadatas"][0] if results.get("metadatas") else [],
            "distances": results["distances"][0] if results.get("distances") else []
        }
        # logger.info(f"Query {respopnse=}")

        return respopnse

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
            "source_urls": source_urls,
            "metadatas":  metadatas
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