"""
Configuration module for the Enterprise RAG Knowledge Assistant.

Loads environment variables and provides typed configuration objects
using Pydantic for validation.
"""

import os
from pathlib import Path
from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings


# Base directory resolution
BASE_DIR = Path(__file__).resolve().parent


class AppSettings(BaseSettings):
    """Application-level settings loaded from environment variables."""

    # Application
    app_name: str = Field(default="Enterprise RAG Knowledge Assistant", alias="APP_NAME")
    app_version: str = Field(default="1.0.0", alias="APP_VERSION")
    debug: bool = Field(default=False, alias="DEBUG")

    # Server
    host: str = Field(default="0.0.0.0", alias="HOST")
    port: int = Field(default=8000, alias="PORT")

    # Ollama LLM Configuration
    ollama_base_url: str = Field(default="http://localhost:11434", alias="OLLAMA_BASE_URL")
    ollama_model: str = Field(default="qwen3", alias="OLLAMA_MODEL")
    llm_temperature: float = Field(default=0.2, alias="LLM_TEMPERATURE")
    llm_top_p: float = Field(default=0.9, alias="LLM_TOP_P")
    llm_max_tokens: int = Field(default=1024, alias="LLM_MAX_TOKENS")

    # Embedding Model
    embedding_model: str = Field(default="BAAI/bge-m3", alias="EMBEDDING_MODEL")
    embedding_device: str = Field(default="cpu", alias="EMBEDDING_DEVICE")

    # ChromaDB
    chroma_persist_dir: str = Field(
        default=str(BASE_DIR / "storage" / "vectordb"),
        alias="CHROMA_PERSIST_DIR",
    )
    chroma_collection_name: str = Field(default="enterprise_rag", alias="CHROMA_COLLECTION_NAME")

    # Document Storage
    document_storage_path: str = Field(
        default=str(BASE_DIR / "storage" / "documents"),
        alias="DOCUMENT_STORAGE_PATH",
    )

    # Chunking
    chunk_size: int = Field(default=800, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=150, alias="CHUNK_OVERLAP")

    # Retrieval
    top_k: int = Field(default=5, alias="TOP_K")
    search_type: str = Field(default="similarity", alias="SEARCH_TYPE")

    # Conversation Memory
    memory_window: int = Field(default=5, alias="MEMORY_WINDOW")

    # Logging
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    log_format: str = Field(
        default="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        alias="LOG_FORMAT",
    )

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


@lru_cache()
def get_settings() -> AppSettings:
    """Return a cached instance of the application settings.

    Uses ``lru_cache`` so the .env file is parsed only once per process.
    Call ``get_settings.cache_clear()`` to force a reload (useful in tests).
    """
    return AppSettings()


def ensure_directories() -> None:
    """Create required storage directories if they do not already exist."""
    settings = get_settings()
    Path(settings.document_storage_path).mkdir(parents=True, exist_ok=True)
    Path(settings.chroma_persist_dir).mkdir(parents=True, exist_ok=True)
