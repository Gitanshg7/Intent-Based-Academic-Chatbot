# =============================================================================
# api/schemas.py - Pydantic Request/Response Models
# =============================================================================
"""
Pydantic models for API request validation and response serialization.
Includes input length constraints and structured response formats.
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, validator


class ChatRequest(BaseModel):
    """Request model for the /chat endpoint."""
    query: str = Field(
        ...,
        min_length=1,
        max_length=512,
        description="User query text for intent classification",
        examples=["What courses are available?"],
    )
    pipeline: Optional[str] = Field(
        default=None,
        description="Pipeline to use (tfidf_lr, tfidf_svm, bert_lr). Uses default if not specified.",
    )

    @validator("query")
    def validate_query(cls, v):
        """Strip whitespace and validate non-empty."""
        v = v.strip()
        if not v:
            raise ValueError("Query must not be empty or whitespace-only")
        return v


class ChatResponse(BaseModel):
    """Response model for the /chat endpoint."""
    query: str
    predicted_intent: str
    confidence: float
    is_unknown: bool
    response: str
    top_predictions: List[Dict[str, Any]]
    latency_ms: float
    pipeline: str
    from_cache: bool = False


class BatchRequest(BaseModel):
    """Request model for the /batch endpoint."""
    queries: List[str] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="List of queries for batch prediction",
    )
    pipeline: Optional[str] = Field(default=None)

    @validator("queries", each_item=True)
    def validate_each_query(cls, v):
        v = v.strip()
        if not v:
            raise ValueError("Each query must not be empty")
        if len(v) > 512:
            v = v[:512]
        return v


class BatchResponse(BaseModel):
    """Response model for the /batch endpoint."""
    results: List[ChatResponse]
    total_queries: int
    total_latency_ms: float


class HealthResponse(BaseModel):
    """Response model for the /health endpoint."""
    status: str
    model_loaded: bool
    pipeline: str
    cache_stats: Dict[str, Any]
    version: str = "1.0.0"


class MetricsResponse(BaseModel):
    """Response model for the /metrics endpoint."""
    total_requests: int
    total_errors: int
    avg_latency_ms: float
    cache_hit_rate: float
    uptime_seconds: float
    intents_served: Dict[str, int]


class IntentsResponse(BaseModel):
    """Response model for the /intents endpoint."""
    intents: List[str]
    total: int


class ErrorResponse(BaseModel):
    """Standard error response model."""
    error: str
    detail: Optional[str] = None
    status_code: int
