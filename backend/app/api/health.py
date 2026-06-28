"""
Health-check API router.

Provides endpoints for monitoring the application and its dependencies.
"""

from __future__ import annotations

from fastapi import APIRouter

from app.models.schemas import HealthResponse
from app.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(tags=["Health"])


@router.get(
    "/",
    summary="Root status check",
    description="Returns a simple status confirming the service is running.",
    response_model=HealthResponse,
)
async def root() -> HealthResponse:
    """Root endpoint that confirms the service is running."""
    return HealthResponse(status="running")


@router.get(
    "/health",
    summary="Health check",
    description="Returns the health status of the service.",
    response_model=HealthResponse,
)
async def health_check() -> HealthResponse:
    """Health-check endpoint for monitoring and load-balancer probes."""
    logger.debug("Health check requested")
    return HealthResponse(status="healthy")
