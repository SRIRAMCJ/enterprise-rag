"""
PDF document parser service.

Uses PyMuPDF (fitz) to extract text from PDF files on a per-page basis,
preserving document name and page number as metadata for downstream
chunking and retrieval.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import fitz  # PyMuPDF

from app.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ParsedPage:
    """A single page extracted from a PDF document.

    Attributes
    ----------
    document_name:
        The filename of the source PDF.
    page_number:
        1-indexed page number within the document.
    text:
        The extracted text content for the page.
    """

    document_name: str
    page_number: int
    text: str


class DocumentParser:
    """Parse PDF files into structured :class:`ParsedPage` objects.

    This class is stateless – each call to :meth:`parse` operates on the
    file path supplied at call time.
    """

    def parse(self, file_path: str | Path) -> List[ParsedPage]:
        """Extract all non-empty pages from a PDF file.

        Parameters
        ----------
        file_path:
            Path to the PDF file on disk.

        Returns
        -------
        List[ParsedPage]
            One entry per non-empty page.

        Raises
        ------
        FileNotFoundError
            If *file_path* does not exist on disk.
        ValueError
            If the file cannot be opened as a PDF (corrupted or wrong format).
        ValueError
            If the PDF contains zero extractable pages.
        """
        file_path = Path(file_path)
        logger.info("Parsing PDF: %s", file_path.name)

        if not file_path.exists():
            raise FileNotFoundError(f"PDF file not found: {file_path}")

        if file_path.stat().st_size == 0:
            raise ValueError(f"PDF file is empty (0 bytes): {file_path}")

        try:
            doc = fitz.open(str(file_path))
        except Exception as exc:
            raise ValueError(f"Corrupted or invalid PDF: {file_path}") from exc

        try:
            document_name = file_path.name
            pages: List[ParsedPage] = []

            for page_index in range(len(doc)):
                page = doc.load_page(page_index)
                text = page.get_text("text").strip()

                if not text:
                    logger.debug("Skipping empty page %d in %s", page_index + 1, document_name)
                    continue

                pages.append(
                    ParsedPage(
                        document_name=document_name,
                        page_number=page_index + 1,  # 1-indexed for user-friendliness
                        text=text,
                    )
                )
        finally:
            doc.close()

        if not pages:
            raise ValueError(f"No extractable text found in PDF: {file_path}")

        logger.info(
            "Parsed %d non-empty pages from %s",
            len(pages),
            document_name,
        )
        return pages
