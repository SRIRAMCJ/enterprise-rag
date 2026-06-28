"""
Vector store service.

Manages a ChromaDB persistent collection for storing document chunks
and their embeddings.  Supports adding new chunks and performing
similarity searches with metadata filtering.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import get_settings
from app.services.chunker import Chunk
from app.services.embedding import EmbeddingService, get_embedding_model
from app.utils.logger import get_logger, Timer

logger = get_logger(__name__)


class VectorStore:
    """Persistent ChromaDB-backed vector store.

    The store wraps a single ChromaDB collection whose name and
    persistence directory are read from application settings.  On first
    instantiation the collection is created (or loaded) automatically.
    """

    def __init__(self) -> None:
        settings = get_settings()
        persist_dir = Path(settings.chroma_persist_dir)
        persist_dir.mkdir(parents=True, exist_ok=True)

        self._client = chromadb.PersistentClient(
            path=str(persist_dir),
            settings=ChromaSettings(
                anonymized_telemetry=False,
                allow_reset=True,
            ),
        )

        self._collection_name = settings.chroma_collection_name
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        self._embedding_service = EmbeddingService()

        logger.info(
            "VectorStore initialized – collection '%s' (%d existing documents)",
            self._collection_name,
            self._collection.count(),
        )

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def add_chunks(self, chunks: List[Chunk]) -> int:
        """Add a list of chunks to the vector store.

        Each chunk is embedded and stored together with its metadata
        (document name, page number, chunk ID).

        Parameters
        ----------
        chunks:
            The text chunks to index.

        Returns
        -------
        int
            The number of chunks successfully added.
        """
        if not chunks:
            logger.warning("add_chunks called with empty list – nothing to do")
            return 0

        texts = [chunk.text for chunk in chunks]
        ids = [chunk.chunk_id for chunk in chunks]
        metadatas: List[Dict[str, Any]] = [
            {
                "document_name": chunk.document_name,
                "page_number": chunk.page_number,
                "chunk_id": chunk.chunk_id,
            }
            for chunk in chunks
        ]

        with Timer("add_chunks_embed") as t:
            embeddings = self._embedding_service.embed_documents(texts)

        logger.info("Embeddings for %d chunks computed in %.2f s", len(chunks), t.elapsed)

        with Timer("add_chunks_store") as t:
            self._collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
            )

        logger.info(
            "Stored %d chunks in ChromaDB in %.2f s (total now: %d)",
            len(chunks),
            t.elapsed,
            self._collection.count(),
        )
        return len(chunks)

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def similarity_search(
        self,
        query: str,
        top_k: int | None = None,
    ) -> List[Dict[str, Any]]:
        """Perform a similarity search against the vector store.

        Parameters
        ----------
        query:
            The user's question.
        top_k:
            Number of results to return.  Falls back to the
            application setting ``TOP_K`` if not provided.

        Returns
        -------
        List[Dict[str, Any]]
            Each dict contains ``text``, ``metadata``, and ``distance``.
        """
        settings = get_settings()
        k = top_k or settings.top_k

        query_embedding = self._embedding_service.embed_query(query)

        with Timer("similarity_search") as t:
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=k,
                include=["documents", "metadatas", "distances"],
            )

        logger.info("Similarity search returned %d results in %.2f s", k, t.elapsed)

        # Normalise ChromaDB's list-of-lists response into a flat list
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        output: List[Dict[str, Any]] = []
        for doc, meta, dist in zip(documents, metadatas, distances):
            output.append(
                {
                    "text": doc,
                    "metadata": meta,
                    "similarity_score": 1.0 - dist,  # cosine distance → similarity
                }
            )

        return output

    def get_collection_count(self) -> int:
        """Return the number of documents in the collection."""
        return self._collection.count()


# ---------------------------------------------------------------------------
# Singleton accessor
# ---------------------------------------------------------------------------

_vector_store: Optional[VectorStore] = None


def get_vector_store() -> VectorStore:
    """Return a singleton :class:`VectorStore` instance.

    The store is created on the first call and reused afterwards.
    """
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore()
    return _vector_store
