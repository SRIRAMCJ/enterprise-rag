"""
Pydantic schemas for request/response validation across the API layer.

Every endpoint has a dedicated request and response model so that
FastAPI can auto-generate OpenAPI documentation and perform input
validation automatically.
"""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


# ------------------------------------------------------------------
# Health
# ------------------------------------------------------------------

class HealthResponse(BaseModel):
    """Response model for the health-check endpoint."""

    status: str = Field(default="healthy", description="Service health status")


# ------------------------------------------------------------------
# Upload
# ------------------------------------------------------------------

class UploadResponse(BaseModel):
    """Response model returned after a successful PDF upload & indexing."""

    filename: str = Field(..., description="Name of the uploaded PDF file")
    pages: int = Field(..., description="Number of pages extracted from the PDF")
    chunks: int = Field(..., description="Number of text chunks generated")
    status: str = Field(default="indexed", description="Processing status")


# ------------------------------------------------------------------
# Chat
# ------------------------------------------------------------------

class SourceCitation(BaseModel):
    """Citation for a single retrieved chunk used in the answer."""

    document: str = Field(..., description="Document name the chunk originates from")
    page: int = Field(..., description="Page number inside the document")
    chunk: str = Field(..., description="The relevant text chunk")
    similarity_score: Optional[float] = Field(
        default=None, description="Cosine similarity score between query and chunk"
    )


class ChatRequest(BaseModel):
    """Request body for the chat endpoint."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The user question to be answered using RAG",
    )


class ChatResponse(BaseModel):
    """Response model returned after answering a question."""

    answer: str = Field(..., description="The generated answer")
    sources: List[SourceCitation] = Field(
        default_factory=list,
        description="List of source citations used to generate the answer",
    )
    response_time_seconds: float = Field(
        ..., description="Total time taken to generate the response"
    )
