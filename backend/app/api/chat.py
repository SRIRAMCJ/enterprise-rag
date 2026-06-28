"""
Chat API router.

Accepts user questions, runs the RAG query pipeline, and returns
answers with source citations.  Supports both regular and streaming
responses.
"""

from __future__ import annotations

import json
from typing import AsyncGenerator

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app.models.schemas import ChatRequest, ChatResponse
from app.services.rag_pipeline import get_rag_pipeline
from app.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/chat", tags=["Chat"])


@router.post(
    "",
    summary="Ask a question against the knowledge base",
    description=(
        "Submit a question, retrieve the most relevant document chunks, "
        "and generate an answer using the Qwen3 LLM via Ollama.  "
        "The response includes the answer and source citations."
    ),
    response_model=ChatResponse,
    responses={
        400: {"description": "Invalid request body"},
        500: {"description": "LLM or retrieval failure"},
    },
)
async def chat(request: ChatRequest) -> ChatResponse:
    """Answer a question using the RAG pipeline.

    Parameters
    ----------
    request:
        The chat request containing the user's question.

    Returns
    -------
    ChatResponse
        The generated answer with source citations and timing.
    """
    logger.info("Chat request received: %s", request.question[:120])

    try:
        pipeline = get_rag_pipeline()
        result = pipeline.query(request.question)

        logger.info(
            "Chat response generated – %d sources, %.2f s",
            len(result.sources),
            result.response_time_seconds,
        )
        return result

    except RuntimeError as exc:
        logger.error("RAG pipeline failure: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    except Exception as exc:
        logger.exception("Unexpected error during chat")
        raise HTTPException(status_code=500, detail="An unexpected error occurred") from exc


@router.post(
    "/stream",
    summary="Stream a chat response",
    description=(
        "Submit a question and receive the answer as a server-sent "
        "event (SSE) stream.  Each event is a JSON fragment of the "
        "final response.  The last event contains the complete "
        ":class:`ChatResponse` payload."
    ),
)
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    """Stream the RAG answer as server-sent events.

    This endpoint is useful for frontends that want to display partial
    results as they arrive.  The stream ends with a ``[DONE]`` sentinel.
    """
    logger.info("Streaming chat request: %s", request.question[:120])

    async def _generate() -> AsyncGenerator[str, None]:
        try:
            pipeline = get_rag_pipeline()
            result = pipeline.query(request.question)

            # Yield the full response as a single JSON event
            yield f"data: {result.model_dump_json()}\n\n"
            yield "data: [DONE]\n\n"

        except Exception as exc:
            logger.error("Streaming error: %s", exc)
            error_payload = json.dumps({"error": str(exc)})
            yield f"data: {error_payload}\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        _generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
