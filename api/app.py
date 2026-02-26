# =============================================================================
# api/app.py - FastAPI Application
# =============================================================================
"""
Production FastAPI application for the Intent-Based Academic Chatbot.

Endpoints:
    POST /chat     - Classify a single query
    GET  /health   - Health check
    GET  /metrics  - Runtime metrics
    POST /batch    - Batch classification
    GET  /intents  - List supported intents

Features:
    - Rate limiting
    - CORS handling
    - Structured logging
    - Response time middleware
    - Exception handling
    - Graceful shutdown
"""

import time
import signal
import sys
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from api.schemas import (
    ChatRequest, ChatResponse,
    BatchRequest, BatchResponse,
    HealthResponse, MetricsResponse,
    IntentsResponse, ErrorResponse,
)
from src.predictor import Predictor
from src.utils import load_config
from src.logger import setup_logger

# ---- Global State ----
logger = setup_logger("intent_chatbot_api", log_dir="logs", level="INFO")
predictor: Predictor = None  # type: ignore
start_time: float = 0.0

# Runtime metrics counters
request_metrics = {
    "total_requests": 0,
    "total_errors": 0,
    "total_latency": 0.0,
    "cache_hits": 0,
    "intents_served": defaultdict(int),
}

# Simple in-memory rate limiter
rate_limit_store: Dict[str, list] = defaultdict(list)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: startup and shutdown hooks."""
    global predictor, start_time

    # Startup
    logger.info("Starting Intent Chatbot API...")
    config = load_config("configs/config.yaml")
    pipeline_type = "tfidf_svm"  # Default pipeline (best accuracy)

    try:
        predictor = Predictor(config, pipeline_type=pipeline_type)
        logger.info(f"Model loaded successfully: {pipeline_type}")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        logger.info("API starting without model - train a model first")

    start_time = time.time()
    logger.info("API server started successfully")

    yield

    # Shutdown
    logger.info("Shutting down API server...")


# ---- App Initialization ----
app = FastAPI(
    title="Intent-Based Academic Chatbot API",
    description="Production REST API for academic intent classification and response generation.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---- Middleware: Response Time ----
@app.middleware("http")
async def add_response_time(request: Request, call_next):
    """Add X-Response-Time header to all responses."""
    req_start = time.perf_counter()
    response = await call_next(request)
    elapsed = (time.perf_counter() - req_start) * 1000
    response.headers["X-Response-Time"] = f"{elapsed:.2f}ms"
    return response


# ---- Middleware: Rate Limiting ----
@app.middleware("http")
async def rate_limiter(request: Request, call_next):
    """Simple in-memory rate limiting per client IP."""
    client_ip = request.client.host if request.client else "unknown"
    current_time = time.time()
    window = 60  # 1 minute window
    max_requests = 60  # max requests per window

    # Clean old entries
    rate_limit_store[client_ip] = [
        t for t in rate_limit_store[client_ip] if current_time - t < window
    ]

    if len(rate_limit_store[client_ip]) >= max_requests:
        return JSONResponse(
            status_code=429,
            content={"error": "Rate limit exceeded", "detail": "Too many requests"},
        )

    rate_limit_store[client_ip].append(current_time)
    return await call_next(request)


# ---- Exception Handlers ----
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    request_metrics["total_errors"] += 1
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail, "status_code": exc.status_code},
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    request_metrics["total_errors"] += 1
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "status_code": 500},
    )


# ---- Endpoints ----

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Classify a user query and return intent prediction with response.

    - Validates input length (1-512 characters).
    - Returns predicted intent, confidence, response, and top predictions.
    """
    global predictor
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train a model first.")

    request_metrics["total_requests"] += 1

    try:
        result = predictor.predict(request.query)

        if result.get("from_cache"):
            request_metrics["cache_hits"] += 1

        request_metrics["total_latency"] += result["latency_ms"]
        request_metrics["intents_served"][result["predicted_intent"]] += 1

        logger.info(
            f"Chat: '{request.query[:50]}...' → {result['predicted_intent']} "
            f"({result['confidence']:.3f}) [{result['latency_ms']:.1f}ms]"
        )

        return ChatResponse(**result)

    except Exception as e:
        request_metrics["total_errors"] += 1
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint with model status and cache info."""
    return HealthResponse(
        status="healthy" if predictor else "degraded",
        model_loaded=predictor is not None,
        pipeline=predictor.pipeline_type if predictor else "none",
        cache_stats=predictor.get_cache_stats() if predictor else {},
        version="1.0.0",
    )


@app.get("/metrics", response_model=MetricsResponse)
async def metrics():
    """Runtime metrics including request counts, latency, and cache performance."""
    total = request_metrics["total_requests"]
    avg_latency = (
        request_metrics["total_latency"] / total if total > 0 else 0.0
    )
    cache_hit_rate = (
        request_metrics["cache_hits"] / total if total > 0 else 0.0
    )

    return MetricsResponse(
        total_requests=total,
        total_errors=request_metrics["total_errors"],
        avg_latency_ms=round(avg_latency, 2),
        cache_hit_rate=round(cache_hit_rate, 4),
        uptime_seconds=round(time.time() - start_time, 2),
        intents_served=dict(request_metrics["intents_served"]),
    )


@app.post("/batch", response_model=BatchResponse)
async def batch(request: BatchRequest):
    """
    Batch classification endpoint.

    Accepts up to 100 queries and returns predictions for each.
    """
    global predictor
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    batch_start = time.perf_counter()
    results = predictor.predict_batch(request.queries)
    total_latency = (time.perf_counter() - batch_start) * 1000

    request_metrics["total_requests"] += len(request.queries)

    chat_responses = [ChatResponse(**r) for r in results]

    return BatchResponse(
        results=chat_responses,
        total_queries=len(request.queries),
        total_latency_ms=round(total_latency, 2),
    )


@app.get("/intents", response_model=IntentsResponse)
async def intents():
    """List all supported intent classes."""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    intent_list = predictor.get_intents()
    return IntentsResponse(intents=intent_list, total=len(intent_list))
