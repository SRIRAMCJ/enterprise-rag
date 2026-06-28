"""
RAG pipeline orchestrator.

Stitches together the individual services – parser, chunker, vector
store, retriever, and generator – into two high-level operations:

1. **Ingest**: upload → parse → chunk → embed → store
2. **Query**: question → embed → retrieve → generate → answer
"""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import List

from app.config import get_settings
from app.models.schemas import ChatResponse, SourceCitation, UploadResponse
from app.services.parser import DocumentParser
from app.services.chunker import TextChunker
from app.services.vectorstore import VectorStore, get_vector_store
from app.services.retriever import RetrieverService
from app.services.generator import GeneratorService
from app.utils.logger import get_logger, Timer

logger = get_logger(__name__)


class RAGPipeline:
    """End-to-end RAG pipeline coordinating all sub-services.

    The pipeline exposes two primary methods:

    * :meth:`ingest_document` – process an uploaded PDF and index it.
    * :meth:`query` – answer a user question using the indexed documents.
    """

    def __init__(
        self,
        parser: DocumentParser | None = None,
        chunker: TextChunker | None = None,
        vector_store: VectorStore | None = None,
        retriever: RetrieverService | None = None,
        generator: GeneratorService | None = None,
    ) -> None:
        self._parser = parser or DocumentParser()
        self._chunker = chunker or TextChunker()
        self._vector_store = vector_store or get_vector_store()
        self._retriever = retriever or RetrieverService(vector_store=self._vector_store)
        self._generator = generator or GeneratorService()

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def ingest_document(self, file_path: str | Path) -> UploadResponse:
        """Ingest a PDF document into the knowledge base.

        The pipeline:
        1. Copy the file to the configured document storage directory.
        2. Parse the PDF into pages.
        3. Chunk the pages into overlapping segments.
        4. Embed and store the chunks in ChromaDB.

        Parameters
        ----------
        file_path:
            Path to the uploaded PDF file.

        Returns
        -------
        UploadResponse
            Metadata about the ingestion result.

        Raises
        ------
        FileNotFoundError
            If the PDF does not exist.
        ValueError
            If the PDF is corrupted or empty.
        RuntimeError
            If embedding or storage fails.
        """
        file_path = Path(file_path)
        settings = get_settings()

        logger.info("Starting ingestion for: %s", file_path.name)

        # 1. Persist a copy of the file to the storage directory
        storage_dir = Path(settings.document_storage_path)
        storage_dir.mkdir(parents=True, exist_ok=True)

        dest_path = storage_dir / file_path.name
        if dest_path != file_path:
            shutil.copy2(str(file_path), str(dest_path))
            logger.info("Copied file to storage: %s", dest_path)

        # 2. Parse
        with Timer("parse") as t:
            pages = self._parser.parse(dest_path)
        logger.info("Parsed %d pages in %.2f s", len(pages), t.elapsed)

        # 3. Chunk
        with Timer("chunk") as t:
            chunks = self._chunker.chunk_pages(pages)
        logger.info("Created %d chunks in %.2f s", len(chunks), t.elapsed)

        # 4. Embed & store
        try:
            with Timer("embed_and_store") as t:
                stored_count = self._vector_store.add_chunks(chunks)
            logger.info("Stored %d chunks in %.2f s", stored_count, t.elapsed)
        except Exception as exc:
            logger.error("Embedding/storage failed: %s", exc)
            raise RuntimeError(f"Failed to embed and store chunks: {exc}") from exc

        return UploadResponse(
            filename=file_path.name,
            pages=len(pages),
            chunks=stored_count,
            status="indexed",
        )

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query(self, question: str) -> ChatResponse:
        """Answer a question using the RAG pipeline.

        The pipeline:
        1. Embed the question.
        2. Retrieve the top-k most similar chunks.
        3. Generate an answer using the LLM with the retrieved context.
        4. Format the response with citations and timing.

        Parameters
        ----------
        question:
            The user's natural-language question.

        Returns
        -------
        ChatResponse
            The answer with source citations and timing information.
        """
        import time

        overall_start = time.perf_counter()

        logger.info("Processing question: %s", question[:120])

        # 1. Retrieve
        with Timer("retrieve") as t:
            retrieved_chunks = self._retriever.retrieve(question)
        logger.info("Retrieved %d chunks in %.2f s", len(retrieved_chunks), t.elapsed)

        # 2. Generate
        try:
            with Timer("generate") as t:
                answer = self._generator.generate(question, retrieved_chunks)
            logger.info("Generated answer in %.2f s", t.elapsed)
        except Exception as exc:
            logger.error("LLM generation failed: %s", exc)
            raise RuntimeError(f"Failed to generate answer: {exc}") from exc

        # 3. Build citations
        sources: List[SourceCitation] = [
            SourceCitation(
                document=chunk.document_name,
                page=chunk.page_number,
                chunk=chunk.text,
                similarity_score=round(chunk.similarity_score, 4),
            )
            for chunk in retrieved_chunks
        ]

        overall_elapsed = time.perf_counter() - overall_start

        return ChatResponse(
            answer=answer,
            sources=sources,
            response_time_seconds=round(overall_elapsed, 3),
        )


# ---------------------------------------------------------------------------
# Singleton accessor
# ---------------------------------------------------------------------------

_pipeline: RAGPipeline | None = None


def get_rag_pipeline() -> RAGPipeline:
    """Return a singleton :class:`RAGPipeline` instance.

    The pipeline is created on first access and reused afterwards.
    """
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline()
    return _pipeline
