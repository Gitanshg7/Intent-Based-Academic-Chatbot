# =============================================================================
# calibration.py - Temperature Scaling & Calibration Evaluation
# =============================================================================
"""
Implements temperature scaling for model calibration and Expected Calibration
Error (ECE) computation. Provides reliability diagram generation.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize_scalar

from src.logger import get_logger

logger = get_logger(__name__)


class TemperatureScaler:
    """
    Post-hoc temperature scaling for model calibration.

    Temperature scaling divides logits by a learned temperature T
    before applying softmax. This does not change predictions but
    adjusts confidence estimates.
    """

    def __init__(self, temperature: float = 1.0):
        """
        Args:
            temperature: Initial temperature parameter. T=1.0 is no scaling,
                         T>1 softens probabilities, T<1 sharpens them.
        """
        self.temperature = temperature
        self._is_fitted = False

    def scale(self, probabilities: np.ndarray) -> np.ndarray:
        """
        Apply temperature scaling to probability distributions.

        Args:
            probabilities: Array of predicted probabilities [n_samples, n_classes].

        Returns:
            Scaled probability distributions.
        """
        if self.temperature == 1.0:
            return probabilities

        # Convert probs to log space, apply temperature, convert back
        # Avoid log(0) with clipping
        log_probs = np.log(np.clip(probabilities, 1e-10, 1.0))
        scaled_logits = log_probs / self.temperature

        # Softmax
        exp_logits = np.exp(scaled_logits - np.max(scaled_logits, axis=1, keepdims=True))
        scaled_probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

        return scaled_probs

    def fit(self, probabilities: np.ndarray, y_true: np.ndarray) -> float:
        """
        Find optimal temperature that minimizes negative log-likelihood (NLL).

        Args:
            probabilities: Model predicted probabilities [n_samples, n_classes].
            y_true: True label indices [n_samples].

        Returns:
            Optimal temperature value.
        """

        def nll_loss(T: float) -> float:
            """Negative log-likelihood with temperature T."""
            log_probs = np.log(np.clip(probabilities, 1e-10, 1.0))
            scaled_logits = log_probs / T
            exp_logits = np.exp(scaled_logits - np.max(scaled_logits, axis=1, keepdims=True))
            scaled_probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # NLL for true classes
            nll = -np.mean(np.log(np.clip(scaled_probs[np.arange(len(y_true)), y_true], 1e-10, 1.0)))
            return nll

        # Optimize temperature in range [0.1, 10.0]
        result = minimize_scalar(nll_loss, bounds=(0.1, 10.0), method="bounded")
        self.temperature = result.x
        self._is_fitted = True
        logger.info(f"Optimal temperature found: {self.temperature:.4f}")
        return self.temperature


def compute_ece(
    probabilities: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 15,
) -> Dict[str, Any]:
    """
    Compute Expected Calibration Error (ECE).

    ECE = sum_{b=1}^{B} (n_b / N) * |accuracy_b - confidence_b|

    Args:
        probabilities: Predicted probability distributions [n_samples, n_classes].
        y_true: True label indices [n_samples].
        n_bins: Number of bins for calibration estimation.

    Returns:
        Dictionary with ECE value, bin statistics, and reliability data.
    """
    confidences = np.max(probabilities, axis=1)
    predictions = np.argmax(probabilities, axis=1)
    accuracies = (predictions == y_true).astype(float)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_data = []
    ece = 0.0

    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)

        if np.sum(in_bin) > 0:
            bin_acc = np.mean(accuracies[in_bin])
            bin_conf = np.mean(confidences[in_bin])
            bin_count = int(np.sum(in_bin))
            bin_weight = bin_count / len(y_true)
            ece += bin_weight * abs(bin_acc - bin_conf)

            bin_data.append({
                "bin_range": f"({bin_lower:.2f}, {bin_upper:.2f}]",
                "accuracy": round(bin_acc, 4),
                "confidence": round(bin_conf, 4),
                "count": bin_count,
                "gap": round(abs(bin_acc - bin_conf), 4),
            })

    return {
        "ece": round(ece, 4),
        "n_bins": n_bins,
        "bins": bin_data,
        "mean_confidence": round(float(np.mean(confidences)), 4),
        "mean_accuracy": round(float(np.mean(accuracies)), 4),
    }


def generate_reliability_data(
    probabilities: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 15,
) -> Dict[str, Any]:
    """
    Generate data for reliability diagram plotting.

    Returns bin midpoints, accuracies, and confidences for visualization.
    """
    ece_result = compute_ece(probabilities, y_true, n_bins)

    midpoints = []
    bin_accuracies = []
    bin_confidences = []
    bin_counts = []

    for bin_info in ece_result["bins"]:
        # Parse midpoint from range string
        parts = bin_info["bin_range"].strip("()[]").split(", ")
        lower, upper = float(parts[0]), float(parts[1])
        midpoints.append((lower + upper) / 2)
        bin_accuracies.append(bin_info["accuracy"])
        bin_confidences.append(bin_info["confidence"])
        bin_counts.append(bin_info["count"])

    return {
        "midpoints": midpoints,
        "accuracies": bin_accuracies,
        "confidences": bin_confidences,
        "counts": bin_counts,
        "ece": ece_result["ece"],
    }
