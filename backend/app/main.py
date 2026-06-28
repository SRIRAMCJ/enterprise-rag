"""
FastAPI application entry point.

Creates the application instance, registers routers, and configures
lifespan events (startup / shutdown hooks).
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import health, upload, chat
from app.config import get_settings, ensure_directories
from app.utils.logger import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan handler.

    On startup:
    * Load configuration.
    * Ensure storage directories exist.
    * Pre-warm the embedding model.

    On shutdown:
    * Log graceful shutdown.
    """
    settings = get_settings()
    logger.info(
        "Starting %s v%s",
        settings.app_name,
        settings.app_version,
    )

    # Ensure storage directories exist
    ensure_directories()

    # Pre-warm the embedding model so the first request isn't slow
    logger.info("Pre-warming embedding model…")
    from app.services.embedding import get_embedding_model
    get_embedding_model()
    logger.info("Embedding model ready")

    yield  # Application is running

    logger.info("Shutting down %s", settings.app_name)


def create_app() -> FastAPI:
    """Application factory.

    Returns
    -------
    FastAPI
        A fully configured application instance.
    """
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "An AI assistant that answers questions using company documents "
            "via Retrieval-Augmented Generation (RAG).  Upload PDFs, ask "
            "questions, and receive cited answers."
        ),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # CORS – allow all origins in development; restrict in production
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register routers
    app.include_router(health.router)
    app.include_router(upload.router)
    app.include_router(chat.router)

    return app


app = create_app()
