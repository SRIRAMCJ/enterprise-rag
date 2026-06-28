"""
Text chunking service.

Splits parsed document pages into overlapping text chunks using
LangChain's :class:`RecursiveCharacterTextSplitter`.  Each chunk
carries metadata (document name, page number, chunk ID) so that
citations can be traced back to the source.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from langchain.text_splitter import RecursiveCharacterTextSplitter

from app.config import get_settings
from app.services.parser import ParsedPage
from app.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class Chunk:
    """A single text chunk produced by the chunker.

    Attributes
    ----------
    document_name:
        Filename of the source document.
    page_number:
        Page number inside the source document.
    chunk_id:
        Unique identifier for the chunk (within the document).
    text:
        The chunk text content.
    """

    document_name: str
    page_number: int
    chunk_id: str
    text: str


class TextChunker:
    """Split parsed pages into overlapping text chunks.

    The splitter parameters (chunk size, overlap) are read from the
    application settings but can be overridden per call if needed.
    """

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> None:
        settings = get_settings()
        self._chunk_size = chunk_size or settings.chunk_size
        self._chunk_overlap = chunk_overlap or settings.chunk_overlap

        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def chunk_pages(self, pages: List[ParsedPage]) -> List[Chunk]:
        """Split a list of parsed pages into chunks.

        Each page is split independently.  The ``chunk_id`` is built
        from the document name, page number, and a sequential index so
        that every chunk has a globally unique, human-readable ID.

        Parameters
        ----------
        pages:
            The parsed pages to chunk.

        Returns
        -------
        List[Chunk]
            All chunks across all pages.
        """
        all_chunks: List[Chunk] = []

        for page in pages:
            splits = self._splitter.split_text(page.text)

            for idx, split_text in enumerate(splits):
                chunk_id = f"{page.document_name}_p{page.page_number}_c{idx + 1}"
                all_chunks.append(
                    Chunk(
                        document_name=page.document_name,
                        page_number=page.page_number,
                        chunk_id=chunk_id,
                        text=split_text,
                    )
                )

        logger.info(
            "Chunked %d pages into %d chunks (size=%d, overlap=%d)",
            len(pages),
            len(all_chunks),
            self._chunk_size,
            self._chunk_overlap,
        )
        return all_chunks
