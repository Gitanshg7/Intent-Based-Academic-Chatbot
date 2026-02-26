# =============================================================================
# predictor.py - Inference Engine
# =============================================================================
"""
Production inference engine with model loading, preprocessing,
confidence handling, LRU caching, and latency measurement.
"""

import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from src.preprocessing import TextPreprocessor
from src.models import BasePipeline, create_pipeline
from src.confidence import ConfidenceHandler
from src.calibration import TemperatureScaler
from src.response_engine import ResponseEngine
from src.utils import load_config, truncate_text
from src.logger import get_logger

logger = get_logger(__name__)


class Predictor:
    """
    Production-ready inference engine.

    Loads a trained model, applies preprocessing, predicts with confidence
    thresholds, optionally caches predictions, and measures latency.
    """

    def __init__(
        self,
        config: Dict[str, Any],
        pipeline_type: str = "tfidf_lr",
        model_dir: Optional[str] = None,
    ):
        """
        Args:
            config: Full configuration dictionary.
            pipeline_type: Which pipeline to load (tfidf_lr, tfidf_svm, bert_lr).
            model_dir: Directory containing saved model. Defaults to models/{pipeline_type}.
        """
        self.config = config
        self.pipeline_type = pipeline_type
        self.model_dir = model_dir or f"models/{pipeline_type}"

        # Initialize components
        self.preprocessor = TextPreprocessor(config.get("preprocessing", {}))

        confidence_config = config.get("confidence", {})
        self.confidence_handler = ConfidenceHandler(
            threshold=confidence_config.get("threshold", 0.4),
            unknown_label=confidence_config.get("unknown_intent_label", "unknown"),
        )

        self.temperature_scaler = TemperatureScaler(
            temperature=confidence_config.get("temperature", 1.5)
        )

        self.response_engine = ResponseEngine(config)

        # Load model
        self.pipeline = create_pipeline(pipeline_type, config)
        self.pipeline.load(self.model_dir)

        # Load label names from metadata
        self.label_names = self._load_label_names()

        # Cache configuration
        cache_config = config.get("cache", {})
        self.cache_enabled = cache_config.get("enabled", True)
        self.cache_max_size = cache_config.get("max_size", 1024)
        self._prediction_cache: Dict[str, Dict] = {}

        logger.info(f"Predictor initialized with {pipeline_type} pipeline from {self.model_dir}")

    def _load_label_names(self) -> List[str]:
        """Load label names from model metadata."""
        import json
        metadata_path = Path(self.model_dir) / "metadata.json"
        if metadata_path.exists():
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            return metadata.get("label_names", [])
        logger.warning("No metadata found, using empty label list")
        return []

    def predict(self, text: str) -> Dict[str, Any]:
        """
        Run inference on a single text input.

        Args:
            text: Raw user query text.

        Returns:
            Dictionary with predicted intent, confidence, response,
            probabilities, and latency.
        """
        start_time = time.perf_counter()

        # Security: truncate long inputs
        text = truncate_text(text, self.config.get("preprocessing", {}).get("max_input_length", 512))

        # Check cache
        if self.cache_enabled and text in self._prediction_cache:
            cached = self._prediction_cache[text].copy()
            cached["from_cache"] = True
            cached["latency_ms"] = round((time.perf_counter() - start_time) * 1000, 4)
            return cached

        # Preprocess
        processed_text = self.preprocessor.preprocess(text)

        # Predict probabilities
        probabilities = self.pipeline.predict_proba([processed_text])

        # Apply temperature scaling
        scaled_probs = self.temperature_scaler.scale(probabilities)

        # Confidence handling
        prediction = self.confidence_handler.process_prediction(
            scaled_probs[0], self.label_names
        )

        # Get response
        response = self.response_engine.get_response(prediction["predicted_intent"])

        # Build result
        result = {
            "query": text,
            "predicted_intent": prediction["predicted_intent"],
            "confidence": prediction["confidence"],
            "is_unknown": prediction["is_unknown"],
            "response": response,
            "probability_distribution": prediction["probability_distribution"],
            "top_predictions": self.confidence_handler.get_top_k_predictions(
                scaled_probs[0], self.label_names, k=3
            ),
            "latency_ms": round((time.perf_counter() - start_time) * 1000, 4),
            "from_cache": False,
            "pipeline": self.pipeline_type,
        }

        # Cache result
        if self.cache_enabled:
            if len(self._prediction_cache) >= self.cache_max_size:
                # Evict oldest entry (FIFO)
                oldest_key = next(iter(self._prediction_cache))
                del self._prediction_cache[oldest_key]
            self._prediction_cache[text] = result.copy()

        return result

    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """
        Run inference on a batch of texts.

        Args:
            texts: List of raw user query texts.

        Returns:
            List of prediction result dictionaries.
        """
        return [self.predict(text) for text in texts]

    def get_intents(self) -> List[str]:
        """Return list of all supported intents."""
        return self.label_names

    def clear_cache(self) -> None:
        """Clear the prediction cache."""
        self._prediction_cache.clear()
        logger.info("Prediction cache cleared")

    def get_cache_stats(self) -> Dict[str, Any]:
        """Return cache statistics."""
        return {
            "cache_enabled": self.cache_enabled,
            "cache_size": len(self._prediction_cache),
            "cache_max_size": self.cache_max_size,
        }
