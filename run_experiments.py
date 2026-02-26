# =============================================================================
# run_experiments.py - Experiment Runner
# =============================================================================
"""
Runs all 3 model pipelines, collects metrics, generates comparison CSV,
visualizations, and error analysis. Produces a comprehensive experiment report.

Usage:
    python run_experiments.py
    python run_experiments.py --pipelines tfidf_lr tfidf_svm
    python run_experiments.py --config configs/config.yaml
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from src.dataset_builder import DatasetBuilder
from src.preprocessing import TextPreprocessor
from src.models import create_pipeline
from src.trainer import Trainer
from src.evaluator import Evaluator
from src.utils import load_config, ensure_directories
from src.logger import setup_logger


def main():
    parser = argparse.ArgumentParser(description="Run Experiment Suite")
    parser.add_argument(
        "--config", "-c", type=str, default="configs/config.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--pipelines", "-p", nargs="+",
        default=["tfidf_lr", "tfidf_svm", "bert_lr"],
        help="Pipeline types to evaluate",
    )
    parser.add_argument(
        "--output-dir", "-o", type=str, default="experiments",
        help="Output directory for experiment results",
    )
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Setup
    log_config = config.get("logging", {})
    logger = setup_logger(
        name="intent_chatbot",
        log_dir=log_config.get("log_dir", "logs"),
        level=log_config.get("level", "INFO"),
    )
    ensure_directories("models", "logs", args.output_dir)

    print("=" * 70)
    print("  INTENT CLASSIFICATION EXPERIMENT SUITE")
    print("=" * 70)

    # Load and preprocess data
    dataset_builder = DatasetBuilder(
        dataset_path=config["dataset"]["path"],
        test_size=config["dataset"]["test_size"],
        random_state=config["dataset"]["random_state"],
    )
    preprocessor = TextPreprocessor(config.get("preprocessing", {}))

    texts, labels = dataset_builder.load_data()

    # Dataset validation
    validation = dataset_builder.validate_dataset()
    print(f"\nDataset Validation: {'PASSED' if validation['is_valid'] else 'WARNINGS'}")
    for issue in validation.get("issues", []):
        print(f"  ⚠ {issue}")

    # Dataset statistics
    stats = dataset_builder.get_statistics()
    print(f"\nDataset: {stats['total_examples']} examples, {stats['num_intents']} intents")
    print(f"Avg text length: {stats['avg_text_length']:.1f} words")

    # Preprocess
    processed_texts = preprocessor.preprocess_batch(texts)
    X_train, X_test, y_train, y_test = dataset_builder.split_data(processed_texts, labels)

    # Encode labels
    dataset_builder.encode_labels(y_train + y_test)
    label_names = list(dataset_builder.label_encoder.classes_)
    y_train_enc = dataset_builder.label_encoder.transform(y_train)
    y_test_enc = dataset_builder.label_encoder.transform(y_test)

    # Initialize evaluator
    evaluator = Evaluator(output_dir=args.output_dir)

    # Generate intent distribution plot
    evaluator.generate_intent_distribution_plot(stats["intent_distribution"])

    # Run experiments
    all_results = []
    trainer = Trainer(config)

    for pipeline_type in args.pipelines:
        print(f"\n{'─' * 50}")
        print(f"  Pipeline: {pipeline_type}")
        print(f"{'─' * 50}")

        try:
            # Train
            train_results = trainer.train_pipeline(
                pipeline_type=pipeline_type,
                save_model=True,
                run_cv=True,
            )

            # Load trained pipeline for evaluation
            pipeline = create_pipeline(pipeline_type, config)
            pipeline.load(f"models/{pipeline_type}")
            pipeline.training_time = train_results["metrics"]["training_time_seconds"]

            # Evaluate
            eval_results = evaluator.evaluate_pipeline(
                pipeline, X_test, y_test_enc, label_names, pipeline_type
            )
            all_results.append(eval_results)

            # Print metrics
            m = eval_results["metrics"]
            print(f"  Accuracy:        {m['accuracy']:.4f}")
            print(f"  Precision (M):   {m['precision_macro']:.4f}")
            print(f"  Recall (M):      {m['recall_macro']:.4f}")
            print(f"  F1 (M):          {m['f1_macro']:.4f}")
            print(f"  ECE:             {m['calibration']['ece']:.4f}")
            print(f"  Training Time:   {m['training_time_seconds']:.4f}s")
            print(f"  Inference Lat:   {m['inference_latency']['mean_latency_ms']:.2f}ms")

            # Generate confusion matrix
            cm = np.array(m["confusion_matrix"])
            evaluator.generate_confusion_matrix_plot(
                cm, label_names,
                title=f"Confusion Matrix - {pipeline_type}",
                filename=f"confusion_matrix_{pipeline_type}.png",
            )

            # Per-class plot
            evaluator.generate_per_class_plot(
                m["per_class"],
                title=f"Per-Class F1 - {pipeline_type}",
                filename=f"per_class_f1_{pipeline_type}.png",
            )

            # Reliability diagram
            probabilities = pipeline.predict_proba(X_test)
            evaluator.generate_reliability_diagram(
                probabilities, y_test_enc,
                title=f"Reliability Diagram - {pipeline_type}",
                filename=f"reliability_{pipeline_type}.png",
            )

            # Error analysis (for last pipeline)
            if pipeline_type == args.pipelines[-1]:
                evaluator.run_error_analysis(
                    pipeline, X_test, y_test_enc, label_names
                )

            # Print confused pairs
            if m["most_confused_pairs"]:
                print(f"\n  Most Confused Pairs:")
                for pair in m["most_confused_pairs"][:5]:
                    print(f"    {pair['true_intent']} → {pair['predicted_intent']}: "
                          f"{pair['count']} ({pair['percentage']:.1f}%)")

        except Exception as e:
            logger.error(f"Error in pipeline {pipeline_type}: {e}")
            print(f"  ERROR: {e}")
            continue

    # Generate comparison outputs
    if len(all_results) > 1:
        print(f"\n{'=' * 70}")
        print("  PIPELINE COMPARISON")
        print(f"{'=' * 70}")

        comparison = evaluator.compare_pipelines(all_results)
        for comp in comparison["comparison"]:
            print(f"\n  {comp['pipeline']}:")
            print(f"    Acc: {comp['accuracy']:.4f} | F1: {comp['f1_macro']:.4f} | "
                  f"ECE: {comp['ece']:.4f} | Lat: {comp['inference_latency_ms']:.2f}ms")

        # Export CSV
        csv_path = evaluator.export_results_csv(all_results)
        print(f"\n  Results CSV: {csv_path}")

        # Comparison plot
        evaluator.generate_comparison_plot(all_results)

        # Latency comparison
        evaluator.generate_latency_histogram(all_results)

    # Save full experiment report
    report = {
        "dataset_stats": stats,
        "dataset_validation": validation,
        "preprocessing_config": preprocessor.get_config(),
        "results": [
            {
                "pipeline": r["pipeline_type"],
                "name": r["pipeline_name"],
                "accuracy": r["metrics"]["accuracy"],
                "f1_macro": r["metrics"]["f1_macro"],
                "precision_macro": r["metrics"]["precision_macro"],
                "recall_macro": r["metrics"]["recall_macro"],
                "training_time": r["metrics"]["training_time_seconds"],
                "ece": r["metrics"]["calibration"]["ece"],
            }
            for r in all_results
        ],
    }
    report_path = Path(args.output_dir) / "experiment_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    print(f"\n  Full report: {report_path}")
    print(f"\n{'=' * 70}")
    print("  EXPERIMENT SUITE COMPLETE")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
