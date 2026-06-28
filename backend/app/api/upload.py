"""
Upload API router.

Handles PDF file uploads, persists them to disk, and triggers the
RAG ingestion pipeline so the document is immediately available for
queries.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.models.schemas import UploadResponse
from app.services.rag_pipeline import get_rag_pipeline
from app.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/upload", tags=["Upload"])


@router.post(
    "",
    summary="Upload and index a PDF document",
    description=(
        "Accept a PDF file via multipart/form-data, persist it to the "
        "document storage directory, and run the full ingestion pipeline "
        "(parse → chunk → embed → store in ChromaDB)."
    ),
    response_model=UploadResponse,
    responses={
        400: {"description": "No file provided or file is not a PDF"},
        415: {"description": "Unsupported file type"},
        500: {"description": "Processing or embedding failure"},
    },
)
async def upload_pdf(
    file: Annotated[UploadFile, File(description="PDF file to upload and index")],
) -> UploadResponse:
    """Upload a PDF and index it into the knowledge base.

    The file is written to a temporary location first and then passed
    to the RAG pipeline for ingestion.  Temporary files are cleaned up
    even if processing fails.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type: '{file.filename}'. Only PDF files are accepted.",
        )

    logger.info("Received upload: %s", file.filename)

    # Write the uploaded file to a temporary path
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp_path = Path(tmp.name)
            shutil.copyfileobj(file.file, tmp)

        pipeline = get_rag_pipeline()
        result = pipeline.ingest_document(tmp_path)

        logger.info(
            "Upload complete – %s: %d pages, %d chunks",
            result.filename,
            result.pages,
            result.chunks,
        )
        return result

    except FileNotFoundError as exc:
        logger.error("File not found during upload: %s", exc)
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    except ValueError as exc:
        logger.error("Invalid PDF during upload: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    except RuntimeError as exc:
        logger.error("Processing failure during upload: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    except Exception as exc:
        logger.exception("Unexpected error during upload")
        raise HTTPException(status_code=500, detail="An unexpected error occurred") from exc

    finally:
        # Always clean up the temporary file
        if tmp_path and tmp_path.exists():
            tmp_path.unlink()
        await file.close()
