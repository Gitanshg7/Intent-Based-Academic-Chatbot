# =============================================================================
# confidence.py - Confidence Scoring & Unknown Intent Handling
# =============================================================================
"""
Implements confidence threshold logic, unknown intent fallback,
and probability distribution output for prediction uncertainty.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.logger import get_logger

logger = get_logger(__name__)


class ConfidenceHandler:
    """
    Manages confidence scoring and unknown intent handling.

    Applies a threshold to the predicted probability to decide
    whether the prediction is confident enough or should fall back
    to an "unknown" intent.
    """

    def __init__(
        self,
        threshold: float = 0.4,
        unknown_label: str = "unknown",
    ):
        """
        Args:
            threshold: Minimum confidence probability to accept a prediction.
            unknown_label: Label returned when confidence is below threshold.
        """
        self.threshold = threshold
        self.unknown_label = unknown_label

    def process_prediction(
        self,
        probabilities: np.ndarray,
        label_names: List[str],
    ) -> Dict[str, Any]:
        """
        Process a single prediction's probability distribution.

        Args:
            probabilities: 1D array of class probabilities for one sample.
            label_names: List of intent class names (matching probability indices).

        Returns:
            Dictionary with predicted intent, confidence, is_unknown flag,
            and full probability distribution.
        """
        max_idx = int(np.argmax(probabilities))
        max_prob = float(probabilities[max_idx])
        predicted_label = label_names[max_idx]

        # Check confidence threshold
        is_unknown = max_prob < self.threshold

        # Build probability distribution
        distribution = {
            label_names[i]: round(float(probabilities[i]), 4)
            for i in range(len(label_names))
        }
        # Sort by probability descending
        distribution = dict(sorted(distribution.items(), key=lambda x: x[1], reverse=True))

        result = {
            "predicted_intent": self.unknown_label if is_unknown else predicted_label,
            "confidence": round(max_prob, 4),
            "is_unknown": is_unknown,
            "original_prediction": predicted_label,
            "probability_distribution": distribution,
            "threshold": self.threshold,
        }

        if is_unknown:
            logger.info(
                f"Low confidence prediction: '{predicted_label}' "
                f"({max_prob:.4f} < {self.threshold}), falling back to '{self.unknown_label}'"
            )

        return result

    def process_batch(
        self,
        probabilities: np.ndarray,
        label_names: List[str],
    ) -> List[Dict[str, Any]]:
        """
        Process predictions for a batch of samples.

        Args:
            probabilities: 2D array [n_samples, n_classes].
            label_names: Class names.

        Returns:
            List of prediction result dictionaries.
        """
        results = []
        for i in range(probabilities.shape[0]):
            result = self.process_prediction(probabilities[i], label_names)
            results.append(result)
        return results

    def get_top_k_predictions(
        self,
        probabilities: np.ndarray,
        label_names: List[str],
        k: int = 3,
    ) -> List[Dict[str, float]]:
        """
        Get top-K predictions with their probabilities.

        Args:
            probabilities: 1D probability array for one sample.
            label_names: Class names.
            k: Number of top predictions to return.

        Returns:
            List of (intent, probability) dictionaries sorted by confidence.
        """
        top_indices = np.argsort(probabilities)[::-1][:k]
        return [
            {"intent": label_names[idx], "confidence": round(float(probabilities[idx]), 4)}
            for idx in top_indices
        ]
