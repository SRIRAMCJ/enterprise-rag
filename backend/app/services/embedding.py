"""
Embedding service.

Wraps the BAAI/bge-m3 model from HuggingFace to convert text into
dense vector representations.  The model is loaded lazily on first use
and then cached for the lifetime of the process.
"""

from __future__ import annotations

from typing import List

from langchain_huggingface import HuggingFaceEmbeddings

from app.config import get_settings
from app.utils.logger import get_logger, Timer

logger = get_logger(__name__)

# Module-level cache for the embedding model instance.
_embedding_model: HuggingFaceEmbeddings | None = None


def get_embedding_model() -> HuggingFaceEmbeddings:
    """Return a singleton :class:`HuggingFaceEmbeddings` instance.

    The model is loaded on the first call and reused afterwards.
    Subsequent calls return the cached instance immediately.

    Returns
    -------
    HuggingFaceEmbeddings
        A configured embedding model ready for ``embed_documents``
        and ``embed_query`` calls.
    """
    global _embedding_model
    if _embedding_model is not None:
        return _embedding_model

    settings = get_settings()
    logger.info(
        "Loading embedding model '%s' on device '%s'…",
        settings.embedding_model,
        settings.embedding_device,
    )

    with Timer("embedding_model_load") as t:
        _embedding_model = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={"device": settings.embedding_device},
            encode_kwargs={"normalize_embeddings": True},
        )

    logger.info("Embedding model loaded in %.2f seconds", t.elapsed)
    return _embedding_model


class EmbeddingService:
    """High-level embedding service used by the vector store and retriever.

    Provides convenience methods that delegate to the underlying
    :class:`HuggingFaceEmbeddings` model while logging timings and
    handling errors.
    """

    def __init__(self) -> None:
        self._model = get_embedding_model()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a batch of document texts.

        Parameters
        ----------
        texts:
            The text strings to embed.

        Returns
        -------
        List[List[float]]
            One embedding vector per input text.
        """
        with Timer("embed_documents") as t:
            embeddings = self._model.embed_documents(texts)
        logger.info(
            "Embedded %d documents in %.2f seconds",
            len(texts),
            t.elapsed,
        )
        return embeddings

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query string.

        Parameters
        ----------
        text:
            The user query to embed.

        Returns
        -------
        List[float]
            A single embedding vector.
        """
        with Timer("embed_query") as t:
            embedding = self._model.embed_query(text)
        logger.info("Embedded query in %.2f seconds", t.elapsed)
        return embedding
