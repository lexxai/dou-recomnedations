"""Text chunking for document processing."""

import re
from typing import List, Dict, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter


class TextChunker:
    """Chunk text while preserving metadata with normalization."""

    def __init__(
        self,
        chunk_size: int = 2000,
        chunk_overlap: int = 200,
        separators: List[str] = None,
        normalize: bool = True,
    ):
        """
        Initialize text chunker.

        Args:
            chunk_size: Target size of each chunk in tokens
            chunk_overlap: Overlap between chunks in tokens
            separators: List of separators to use for splitting
            normalize: Whether to normalize text (collapse whitespace, lowercase, clean non-essential chars)
        """
        if separators is None:
            separators = [".\n", "!\n", "?\n"]

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.normalize = normalize
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators,
            length_function=len,
        )

    def normalize_text(self, text: str) -> str:
        """
        Normalize text: collapse whitespace, lowercase, clean non-essential characters.

        This is especially important for Ukrainian text which may have mixed casing
        and extra whitespace.

        Args:
            text: Input text to normalize

        Returns:
            Normalized text
        """
        if not self.normalize:
            return text

        # Lowercase text
        text = text.lower()

        text = text.replace("\xa0", " ")

        # Collapse multiple whitespaces (spaces, tabs, newlines) to single space
        text = re.sub(r"\s+", " ", text)

        # Clean non-essential characters (keep Ukrainian letters, numbers, basic punctuation)
        # Keep: a-z, 0-9, а-яїєґ, А-ЯЇЄҐ, ., ,, ?, !, :, -, (, )
        text = re.sub(r"[^\wа-яїєґА-ЯЇЄҐ\s.,!?:\-()]", " ", text)

        # Remove multiple spaces again after cleaning
        text = re.sub(r"\s+", " ", text).strip()

        return text

    def chunk_text(self, text: str, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Split text into chunks with associated metadata.

        Args:
            text: Text to split
            metadata: Metadata dictionary to attach to each chunk (e.g., url, title)

        Returns:
            List of dictionaries with 'text' and 'metadata' keys
        """
        # Normalize text before splitting
        # text = self.normalize_text(text)

        chunks = self.splitter.split_text(text)

        chunked_data = []
        for i, chunk in enumerate(chunks):
            chunk_metadata = metadata.copy()
            chunk_metadata["chunk_index"] = i
            chunk_metadata["total_chunks"] = len(chunks)

            chunk = self.normalize_text(chunk)

            chunked_data.append({"text": chunk, "metadata": chunk_metadata})

        return chunked_data

    def chunk_articles(self, articles: List[Any]) -> List[Dict[str, Any]]:
        """
        Chunk multiple articles.

        Args:
            articles: List of Article objects

        Returns:
            List of chunked text dictionaries
        """
        all_chunks = []

        for article in articles:
            article_metadata = {
                "url": article.url,
                "title": article.title,
                "author": article.author,
                "source": "dou_articles",
            }

            chunks = self.chunk_text(article.text, article_metadata)
            all_chunks.extend(chunks)

        print(f"Created {len(all_chunks)} chunks from {len(articles)} articles")
        return all_chunks
