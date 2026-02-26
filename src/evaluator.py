# =============================================================================
# evaluator.py - Comprehensive Model Evaluation
# =============================================================================
"""
Evaluates trained models: generates classification reports, confusion matrices,
comparison tables, per-class analysis, error analysis, and exports results
to CSV and visualization plots.
"""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for plot generation
import matplotlib.pyplot as plt
import seaborn as sns

from src.metrics import compute_classification_metrics, find_confused_pairs, measure_inference_latency
from src.calibration import compute_ece, generate_reliability_data
from src.logger import get_logger

logger = get_logger(__name__)


class Evaluator:
    """
    Comprehensive model evaluation engine.

    Generates all required metrics, visualizations, and exports.
    """

    def __init__(self, output_dir: str = "experiments"):
        """
        Args:
            output_dir: Directory to save evaluation outputs.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def evaluate_pipeline(
        self,
        pipeline,
        X_test: List[str],
        y_test: np.ndarray,
        label_names: List[str],
        pipeline_type: str,
    ) -> Dict[str, Any]:
        """
        Run full evaluation suite on a trained pipeline.

        Args:
            pipeline: Trained BasePipeline instance.
            X_test: Test set texts.
            y_test: Encoded test labels.
            label_names: Intent class names.
            pipeline_type: Pipeline identifier string.

        Returns:
            Comprehensive results dictionary.
        """
        logger.info(f"Evaluating pipeline: {pipeline_type}")

        # Predictions
        y_pred = pipeline.predict(X_test)

        # Classification metrics
        metrics = compute_classification_metrics(y_test, y_pred, label_names)
        metrics["training_time_seconds"] = round(pipeline.training_time, 4)

        # Inference latency
        latency = measure_inference_latency(pipeline.predict, X_test[:50])
        metrics["inference_latency"] = latency

        # Confused pairs
        cm = np.array(metrics["confusion_matrix"])
        confused = find_confused_pairs(cm, label_names, top_k=10)
        metrics["most_confused_pairs"] = confused

        # Calibration (ECE)
        probabilities = pipeline.predict_proba(X_test)
        ece_result = compute_ece(probabilities, y_test)
        metrics["calibration"] = ece_result

        return {
            "pipeline_type": pipeline_type,
            "pipeline_name": pipeline.name,
            "metrics": metrics,
        }

    def compare_pipelines(
        self, results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Generate comparison table across multiple pipeline results.

        Args:
            results: List of evaluation result dictionaries.

        Returns:
            Comparison dictionary with pipeline-by-pipeline metrics.
        """
        comparison = []
        for result in results:
            m = result["metrics"]
            entry = {
                "pipeline": result["pipeline_name"],
                "type": result["pipeline_type"],
                "accuracy": m["accuracy"],
                "precision_macro": m["precision_macro"],
                "recall_macro": m["recall_macro"],
                "f1_macro": m["f1_macro"],
                "training_time_s": m.get("training_time_seconds", 0),
                "inference_latency_ms": m.get("inference_latency", {}).get("mean_latency_ms", 0),
                "ece": m.get("calibration", {}).get("ece", 0),
            }
            comparison.append(entry)

        return {"comparison": comparison}

    def export_results_csv(
        self, results: List[Dict[str, Any]], filename: str = "experiment_results.csv"
    ) -> str:
        """
        Export experiment results to CSV file.

        Args:
            results: List of evaluation result dictionaries.
            filename: Output CSV filename.

        Returns:
            Path to the generated CSV file.
        """
        csv_path = self.output_dir / filename
        comparison = self.compare_pipelines(results)

        if not comparison["comparison"]:
            logger.warning("No results to export.")
            return str(csv_path)

        fieldnames = list(comparison["comparison"][0].keys())

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in comparison["comparison"]:
                writer.writerow(row)

        logger.info(f"Results exported to {csv_path}")
        return str(csv_path)

    def generate_confusion_matrix_plot(
        self,
        cm: np.ndarray,
        label_names: List[str],
        title: str = "Confusion Matrix",
        filename: str = "confusion_matrix.png",
    ) -> str:
        """Generate and save confusion matrix heatmap."""
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=label_names, yticklabels=label_names,
            ax=ax, cbar_kws={"shrink": 0.8},
        )
        ax.set_xlabel("Predicted Intent", fontsize=12)
        ax.set_ylabel("True Intent", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()

        plot_path = self.output_dir / filename
        fig.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Confusion matrix saved to {plot_path}")
        return str(plot_path)

    def generate_comparison_plot(
        self,
        results: List[Dict[str, Any]],
        filename: str = "pipeline_comparison.png",
    ) -> str:
        """Generate grouped bar chart comparing pipelines across metrics."""
        comparison = self.compare_pipelines(results)["comparison"]
        if not comparison:
            return ""

        metric_keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
        pipeline_names = [c["pipeline"] for c in comparison]
        x = np.arange(len(metric_keys))
        width = 0.25

        fig, ax = plt.subplots(figsize=(12, 6))
        colors = ["#2196F3", "#FF9800", "#4CAF50"]

        for i, comp in enumerate(comparison):
            values = [comp[k] for k in metric_keys]
            offset = (i - len(comparison) / 2 + 0.5) * width
            bars = ax.bar(x + offset, values, width, label=comp["pipeline"], color=colors[i % len(colors)])
            # Add value labels on bars
            for bar, val in zip(bars, values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8,
                )

        ax.set_xlabel("Metric", fontsize=12)
        ax.set_ylabel("Score", fontsize=12)
        ax.set_title("Pipeline Comparison", fontsize=14, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([k.replace("_", " ").title() for k in metric_keys])
        ax.set_ylim(0, 1.1)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()

        plot_path = self.output_dir / filename
        fig.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Comparison plot saved to {plot_path}")
        return str(plot_path)

    def generate_per_class_plot(
        self,
        per_class: Dict[str, Dict],
        title: str = "Per-Class F1 Scores",
        filename: str = "per_class_f1.png",
    ) -> str:
        """Generate horizontal bar chart of per-class F1 scores."""
        classes = list(per_class.keys())
        f1_scores = [per_class[c]["f1_score"] for c in classes]

        fig, ax = plt.subplots(figsize=(10, 6))
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(classes)))
        bars = ax.barh(classes, f1_scores, color=colors)

        for bar, score in zip(bars, f1_scores):
            ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                    f"{score:.3f}", va="center", fontsize=9)

        ax.set_xlabel("F1 Score", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_xlim(0, 1.15)
        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()

        plot_path = self.output_dir / filename
        fig.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Per-class plot saved to {plot_path}")
        return str(plot_path)

    def generate_latency_histogram(
        self,
        results: List[Dict[str, Any]],
        filename: str = "latency_comparison.png",
    ) -> str:
        """Generate bar chart comparing inference latencies across pipelines."""
        names = [r["pipeline_name"] for r in results]
        latencies = [
            r["metrics"].get("inference_latency", {}).get("mean_latency_ms", 0)
            for r in results
        ]

        fig, ax = plt.subplots(figsize=(8, 5))
        colors = ["#2196F3", "#FF9800", "#4CAF50"]
        bars = ax.bar(names, latencies, color=colors[:len(names)])

        for bar, lat in zip(bars, latencies):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    f"{lat:.2f}ms", ha="center", fontsize=10)

        ax.set_ylabel("Latency (ms)", fontsize=12)
        ax.set_title("Inference Latency Comparison", fontsize=14, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()

        plot_path = self.output_dir / filename
        fig.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return str(plot_path)

    def generate_reliability_diagram(
        self,
        probabilities: np.ndarray,
        y_true: np.ndarray,
        title: str = "Reliability Diagram",
        filename: str = "reliability_diagram.png",
    ) -> str:
        """Generate reliability diagram for calibration analysis."""
        rel_data = generate_reliability_data(probabilities, y_true)

        fig, ax = plt.subplots(figsize=(8, 8))

        # Perfect calibration line
        ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration", linewidth=1.5)

        # Reliability curve
        ax.bar(
            rel_data["midpoints"], rel_data["accuracies"],
            width=1.0 / 15, alpha=0.6, edgecolor="black",
            color="#2196F3", label=f"Model (ECE = {rel_data['ece']:.4f})",
        )

        ax.set_xlabel("Mean Predicted Probability", fontsize=12)
        ax.set_ylabel("Fraction of Positives", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.legend(loc="upper left")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        plt.tight_layout()

        plot_path = self.output_dir / filename
        fig.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return str(plot_path)

    def generate_intent_distribution_plot(
        self,
        distribution: Dict[str, int],
        filename: str = "intent_distribution.png",
    ) -> str:
        """Generate bar chart of intent distribution in the dataset."""
        intents = list(distribution.keys())
        counts = list(distribution.values())

        fig, ax = plt.subplots(figsize=(10, 6))
        colors = plt.cm.Set3(np.linspace(0, 1, len(intents)))
        bars = ax.barh(intents, counts, color=colors)

        for bar, count in zip(bars, counts):
            ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                    str(count), va="center", fontsize=10)

        ax.set_xlabel("Number of Examples", fontsize=12)
        ax.set_title("Intent Distribution", fontsize=14, fontweight="bold")
        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()

        plot_path = self.output_dir / filename
        fig.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return str(plot_path)

    def run_error_analysis(
        self,
        pipeline,
        X_test: List[str],
        y_test: np.ndarray,
        label_names: List[str],
        original_texts: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Perform error analysis: identify misclassified examples with details.

        Args:
            pipeline: Trained pipeline.
            X_test: Preprocessed test texts.
            y_test: True encoded labels.
            label_names: Class names.
            original_texts: Original (unprocessed) texts for readability.

        Returns:
            Dictionary with error analysis results.
        """
        y_pred = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)

        errors = []
        for i in range(len(X_test)):
            if y_pred[i] != y_test[i]:
                error = {
                    "text": (original_texts[i] if original_texts else X_test[i]),
                    "preprocessed_text": X_test[i],
                    "true_intent": label_names[y_test[i]],
                    "predicted_intent": label_names[y_pred[i]],
                    "confidence": round(float(np.max(probabilities[i])), 4),
                    "true_intent_prob": round(float(probabilities[i][y_test[i]]), 4),
                }
                errors.append(error)

        # Sort by confidence (descending) - high confidence errors are most concerning
        errors.sort(key=lambda x: x["confidence"], reverse=True)

        analysis = {
            "total_test_samples": len(X_test),
            "total_errors": len(errors),
            "error_rate": round(len(errors) / len(X_test), 4),
            "high_confidence_errors": [e for e in errors if e["confidence"] > 0.7],
            "all_errors": errors,
        }

        # Save error analysis to JSON
        error_path = self.output_dir / "error_analysis.json"
        with open(error_path, "w", encoding="utf-8") as f:
            json.dump(analysis, f, indent=2, default=str)
        logger.info(f"Error analysis saved to {error_path}")

        return analysis
