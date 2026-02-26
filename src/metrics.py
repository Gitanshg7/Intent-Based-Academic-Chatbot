# =============================================================================
# metrics.py - Centralized Metric Computation
# =============================================================================
"""
Centralized metric computation functions used by the trainer and evaluator.
Provides accuracy, precision, recall, F1, confusion matrix, per-class reports,
and inference latency measurement.
"""

import time
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: List[str],
) -> Dict[str, Any]:
    """
    Compute comprehensive classification metrics.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        label_names: List of intent names for the classification report.

    Returns:
        Dictionary containing accuracy, precision, recall, F1 (macro),
        confusion matrix, and per-class performance.
    """
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
    recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    # Per-class report as dictionary
    report = classification_report(
        y_true, y_pred,
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )

    # Extract per-class metrics
    per_class = {}
    for label in label_names:
        if label in report:
            per_class[label] = {
                "precision": round(report[label]["precision"], 4),
                "recall": round(report[label]["recall"], 4),
                "f1_score": round(report[label]["f1-score"], 4),
                "support": int(report[label]["support"]),
            }

    return {
        "accuracy": round(accuracy, 4),
        "precision_macro": round(precision, 4),
        "recall_macro": round(recall, 4),
        "f1_macro": round(f1, 4),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "classification_report_text": classification_report(
            y_true, y_pred,
            target_names=label_names,
            zero_division=0,
        ),
    }


def measure_inference_latency(
    predict_fn,
    texts: List[str],
    n_runs: int = 3,
) -> Dict[str, float]:
    """
    Measure inference latency statistics.

    Args:
        predict_fn: Callable that takes a list of texts and returns predictions.
        texts: Sample texts for benchmarking.
        n_runs: Number of runs to average over.

    Returns:
        Dictionary with mean, min, max, and per-sample latency in milliseconds.
    """
    latencies = []
    for _ in range(n_runs):
        start = time.perf_counter()
        predict_fn(texts)
        elapsed = time.perf_counter() - start
        latencies.append(elapsed)

    mean_latency = np.mean(latencies)
    per_sample = mean_latency / len(texts) if texts else 0.0

    return {
        "mean_latency_ms": round(mean_latency * 1000, 4),
        "min_latency_ms": round(min(latencies) * 1000, 4),
        "max_latency_ms": round(max(latencies) * 1000, 4),
        "per_sample_latency_ms": round(per_sample * 1000, 4),
        "num_samples": len(texts),
        "num_runs": n_runs,
    }


def find_confused_pairs(
    cm: np.ndarray,
    label_names: List[str],
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """
    Identify the most confused intent pairs from the confusion matrix.

    Args:
        cm: Confusion matrix (numpy array).
        label_names: List of intent names.
        top_k: Number of top confused pairs to return.

    Returns:
        List of dictionaries with confused pair details.
    """
    confused_pairs = []
    n = len(label_names)

    for i in range(n):
        for j in range(n):
            if i != j and cm[i][j] > 0:
                confused_pairs.append({
                    "true_intent": label_names[i],
                    "predicted_intent": label_names[j],
                    "count": int(cm[i][j]),
                    "percentage": round(cm[i][j] / cm[i].sum() * 100, 2) if cm[i].sum() > 0 else 0.0,
                })

    # Sort by count descending
    confused_pairs.sort(key=lambda x: x["count"], reverse=True)
    return confused_pairs[:top_k]
