# =============================================================================
# tests/test_api.py - Integration Tests for FastAPI Endpoints
# =============================================================================
"""Integration tests for all API endpoints using FastAPI TestClient."""

import sys
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture
def mock_predictor():
    """Create a mock Predictor for testing without a trained model."""
    mock = MagicMock()
    mock.pipeline_type = "tfidf_lr"
    mock.predict.return_value = {
        "query": "test query",
        "predicted_intent": "greeting",
        "confidence": 0.95,
        "is_unknown": False,
        "response": "Hello! How can I help you?",
        "top_predictions": [
            {"intent": "greeting", "confidence": 0.95},
            {"intent": "farewell", "confidence": 0.03},
            {"intent": "course_info", "confidence": 0.02},
        ],
        "latency_ms": 5.0,
        "from_cache": False,
        "pipeline": "tfidf_lr",
    }
    mock.predict_batch.return_value = [mock.predict.return_value]
    mock.get_intents.return_value = [
        "greeting", "course_info", "admission", "fee_structure",
        "scholarship", "exam_schedule", "library", "hostel",
        "placement", "farewell",
    ]
    mock.get_cache_stats.return_value = {
        "cache_enabled": True, "cache_size": 0, "cache_max_size": 1024,
    }
    return mock


@pytest.fixture
def client(mock_predictor):
    """Create a TestClient with mocked predictor."""
    with patch("api.app.predictor", mock_predictor):
        from fastapi.testclient import TestClient
        from api.app import app
        with TestClient(app) as c:
            yield c


class TestChatEndpoint:
    """Tests for POST /chat."""

    def test_chat_success(self, client):
        response = client.post("/chat", json={"query": "hello there"})
        assert response.status_code == 200
        data = response.json()
        assert "predicted_intent" in data
        assert "confidence" in data
        assert "response" in data

    def test_chat_empty_query(self, client):
        response = client.post("/chat", json={"query": ""})
        assert response.status_code == 422  # Validation error

    def test_chat_long_query(self, client):
        long_query = "a " * 300  # > 512 chars
        response = client.post("/chat", json={"query": long_query})
        assert response.status_code == 422

    def test_chat_missing_query(self, client):
        response = client.post("/chat", json={})
        assert response.status_code == 422


class TestHealthEndpoint:
    """Tests for GET /health."""

    def test_health_check(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data
        assert "version" in data


class TestMetricsEndpoint:
    """Tests for GET /metrics."""

    def test_metrics(self, client):
        response = client.get("/metrics")
        assert response.status_code == 200
        data = response.json()
        assert "total_requests" in data
        assert "avg_latency_ms" in data
        assert "uptime_seconds" in data


class TestBatchEndpoint:
    """Tests for POST /batch."""

    def test_batch_success(self, client):
        response = client.post("/batch", json={"queries": ["hello", "bye"]})
        assert response.status_code == 200
        data = response.json()
        assert "results" in data
        assert data["total_queries"] == 2

    def test_batch_empty_list(self, client):
        response = client.post("/batch", json={"queries": []})
        assert response.status_code == 422


class TestIntentsEndpoint:
    """Tests for GET /intents."""

    def test_intents(self, client):
        response = client.get("/intents")
        assert response.status_code == 200
        data = response.json()
        assert "intents" in data
        assert "total" in data
        assert data["total"] == 10


class TestResponseHeaders:
    """Tests for middleware headers."""

    def test_response_time_header(self, client):
        response = client.get("/health")
        assert "x-response-time" in response.headers
