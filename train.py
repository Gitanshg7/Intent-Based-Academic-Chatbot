# =============================================================================
# train.py - Training Entrypoint
# =============================================================================
"""
CLI entrypoint to train a single intent classification pipeline.

Usage:
    python train.py --pipeline tfidf_lr
    python train.py --pipeline tfidf_svm --no-cv
    python train.py --pipeline bert_lr --config configs/config.yaml
"""

import argparse
import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.trainer import Trainer
from src.utils import load_config, ensure_directories
from src.logger import setup_logger


def main():
    parser = argparse.ArgumentParser(
        description="Train an Intent Classification Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python train.py --pipeline tfidf_lr
  python train.py --pipeline tfidf_svm --no-cv
  python train.py --pipeline bert_lr --config configs/config.yaml
        """,
    )
    parser.add_argument(
        "--pipeline", "-p",
        type=str,
        required=True,
        choices=["tfidf_lr", "tfidf_svm", "bert_lr"],
        help="Pipeline type to train",
    )
    parser.add_argument(
        "--config", "-c",
        type=str,
        default="configs/config.yaml",
        help="Path to configuration file (default: configs/config.yaml)",
    )
    parser.add_argument(
        "--no-cv",
        action="store_true",
        help="Skip cross-validation",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't save the trained model",
    )
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Setup logging
    log_config = config.get("logging", {})
    logger = setup_logger(
        name="intent_chatbot",
        log_dir=log_config.get("log_dir", "logs"),
        level=log_config.get("level", "INFO"),
    )

    # Ensure output directories exist
    ensure_directories("models", "logs", "experiments")

    logger.info(f"Starting training for pipeline: {args.pipeline}")

    # Train
    trainer = Trainer(config)
    results = trainer.train_pipeline(
        pipeline_type=args.pipeline,
        save_model=not args.no_save,
        run_cv=not args.no_cv,
    )

    # Print results
    print("\n" + "=" * 60)
    print(f"TRAINING RESULTS: {results['pipeline_name']}")
    print("=" * 60)
    metrics = results["metrics"]
    print(f"  Accuracy:        {metrics['accuracy']:.4f}")
    print(f"  Precision (M):   {metrics['precision_macro']:.4f}")
    print(f"  Recall (M):      {metrics['recall_macro']:.4f}")
    print(f"  F1 Score (M):    {metrics['f1_macro']:.4f}")
    print(f"  Training Time:   {metrics['training_time_seconds']:.4f}s")
    print(f"  Inference Lat:   {metrics['inference_latency_ms']:.4f}ms")

    if "cv_results" in results and results["cv_results"]:
        cv = results["cv_results"]
        print(f"\n  Cross-Validation ({cv['cv_folds']}-fold):")
        print(f"    Accuracy:      {cv['accuracy_mean']:.4f} ± {cv['accuracy_std']:.4f}")
        print(f"    F1 (macro):    {cv['f1_macro_mean']:.4f} ± {cv['f1_macro_std']:.4f}")

    if results.get("model_path"):
        print(f"\n  Model saved to:  {results['model_path']}")
        print(f"  Model size:      {metrics.get('model_size_mb', 0):.4f} MB")

    print("\n" + metrics.get("classification_report_text", ""))
    print("=" * 60)

    # Save summary to JSON
    summary_path = Path("experiments") / f"{args.pipeline}_training_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Training summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
