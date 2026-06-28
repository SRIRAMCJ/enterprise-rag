"""
Retriever service.

Encapsulates the logic for retrieving the most relevant document chunks
from the vector store given a user question.  Converts raw ChromaDB
results into structured citation objects.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from app.config import get_settings
from app.services.vectorstore import VectorStore, get_vector_store
from app.utils.logger import get_logger, Timer

logger = get_logger(__name__)


@dataclass
class RetrievedChunk:
    """A chunk retrieved from the vector store with similarity scoring.

    Attributes
    ----------
    document_name:
        Filename of the source document.
    page_number:
        Page number inside the source document.
    chunk_id:
        Unique identifier for the chunk.
    text:
        The chunk text content.
    similarity_score:
        Cosine similarity between the query and the chunk embedding.
    """

    document_name: str
    page_number: int
    chunk_id: str
    text: str
    similarity_score: float


class RetrieverService:
    """Retrieve relevant chunks from the vector store.

    Delegates storage-level operations to :class:`VectorStore` and
    converts the raw results into :class:`RetrievedChunk` instances.
    """

    def __init__(self, vector_store: VectorStore | None = None) -> None:
        self._vector_store = vector_store or get_vector_store()
        self._top_k = get_settings().top_k

    def retrieve(self, question: str, top_k: int | None = None) -> List[RetrievedChunk]:
        """Retrieve the top-k most similar chunks for a question.

        Parameters
        ----------
        question:
            The user's natural-language question.
        top_k:
            Override the default number of results.

        Returns
        -------
        List[RetrievedChunk]
            Ranked list of retrieved chunks (highest similarity first).
        """
        k = top_k or self._top_k

        with Timer("retrieval") as t:
            raw_results = self._vector_store.similarity_search(question, top_k=k)

        logger.info(
            "Retrieved %d chunks for query in %.2f s",
            len(raw_results),
            t.elapsed,
        )

        chunks: List[RetrievedChunk] = []
        for result in raw_results:
            meta = result["metadata"]
            chunks.append(
                RetrievedChunk(
                    document_name=meta.get("document_name", "unknown"),
                    page_number=meta.get("page_number", 0),
                    chunk_id=meta.get("chunk_id", ""),
                    text=result["text"],
                    similarity_score=result.get("similarity_score", 0.0),
                )
            )

        return chunks
