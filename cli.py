# =============================================================================
# cli.py - Command-Line Interface
# =============================================================================
"""
Unified CLI for the Intent-Based Academic Chatbot.

Subcommands:
    train     - Train a model pipeline
    predict   - Predict intent for a query
    evaluate  - Evaluate a trained model
    batch     - Batch predict from file
    serve     - Start the FastAPI server
    info      - Show model and dataset info
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.utils import load_config, ensure_directories


def cmd_train(args):
    """Train a model pipeline."""
    from src.trainer import Trainer
    from src.logger import setup_logger

    config = load_config(args.config)
    setup_logger("intent_chatbot", log_dir=config.get("logging", {}).get("log_dir", "logs"))
    ensure_directories("models", "logs", "experiments")

    trainer = Trainer(config)
    results = trainer.train_pipeline(
        pipeline_type=args.pipeline,
        save_model=True,
        run_cv=not args.no_cv,
    )

    metrics = results["metrics"]
    print(f"\n✓ Training Complete: {results['pipeline_name']}")
    print(f"  Accuracy: {metrics['accuracy']:.4f} | F1: {metrics['f1_macro']:.4f}")
    print(f"  Model saved to: {results.get('model_path', 'N/A')}")


def cmd_predict(args):
    """Predict intent for a single query."""
    from src.predictor import Predictor
    from src.logger import setup_logger

    config = load_config(args.config)
    setup_logger("intent_chatbot", log_dir=config.get("logging", {}).get("log_dir", "logs"))

    predictor = Predictor(config, pipeline_type=args.pipeline)
    result = predictor.predict(args.query)

    print(f"\nQuery: {result['query']}")
    print(f"Intent: {result['predicted_intent']}")
    print(f"Confidence: {result['confidence']:.4f}")
    print(f"Response: {result['response']}")
    print(f"Latency: {result['latency_ms']:.2f}ms")

    if args.verbose:
        print(f"\nTop Predictions:")
        for pred in result["top_predictions"]:
            print(f"  {pred['intent']}: {pred['confidence']:.4f}")


def cmd_evaluate(args):
    """Evaluate a trained model on the test set."""
    from src.dataset_builder import DatasetBuilder
    from src.preprocessing import TextPreprocessor
    from src.models import create_pipeline
    from src.evaluator import Evaluator
    from src.logger import setup_logger
    import numpy as np

    config = load_config(args.config)
    setup_logger("intent_chatbot", log_dir=config.get("logging", {}).get("log_dir", "logs"))

    # Load data
    db = DatasetBuilder(config["dataset"]["path"], config["dataset"]["test_size"])
    preprocessor = TextPreprocessor(config.get("preprocessing", {}))
    texts, labels = db.load_data()
    processed = preprocessor.preprocess_batch(texts)
    _, X_test, _, y_test = db.split_data(processed, labels)

    db.encode_labels(y_test + _)
    label_names = list(db.label_encoder.classes_)
    y_test_enc = db.label_encoder.transform(y_test)

    # Load model
    pipeline = create_pipeline(args.pipeline, config)
    pipeline.load(f"models/{args.pipeline}")

    # Evaluate
    evaluator = Evaluator(output_dir="experiments")
    results = evaluator.evaluate_pipeline(pipeline, X_test, y_test_enc, label_names, args.pipeline)

    m = results["metrics"]
    print(f"\n✓ Evaluation: {results['pipeline_name']}")
    print(f"  Accuracy: {m['accuracy']:.4f}")
    print(f"  F1 (M):   {m['f1_macro']:.4f}")
    print(f"  ECE:      {m['calibration']['ece']:.4f}")
    print(f"\n{m['classification_report_text']}")


def cmd_batch(args):
    """Batch predict from a text file (one query per line)."""
    from src.predictor import Predictor
    from src.logger import setup_logger

    config = load_config(args.config)
    setup_logger("intent_chatbot", log_dir=config.get("logging", {}).get("log_dir", "logs"))

    predictor = Predictor(config, pipeline_type=args.pipeline)

    # Read input file
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        sys.exit(1)

    with open(input_path, "r", encoding="utf-8") as f:
        queries = [line.strip() for line in f if line.strip()]

    results = predictor.predict_batch(queries)

    # Output results
    output_path = Path(args.output) if args.output else input_path.with_suffix(".results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"✓ Batch prediction complete: {len(results)} queries → {output_path}")


def cmd_serve(args):
    """Start the FastAPI server."""
    import uvicorn

    config = load_config(args.config)
    api_config = config.get("api", {})

    host = args.host or api_config.get("host", "0.0.0.0")
    port = args.port or api_config.get("port", 8000)

    print(f"Starting API server at http://{host}:{port}")
    print("Press Ctrl+C to stop.\n")

    uvicorn.run(
        "api.app:app",
        host=host,
        port=port,
        reload=args.reload,
        log_level="info",
    )


def cmd_info(args):
    """Show model and dataset information."""
    from src.dataset_builder import DatasetBuilder
    from src.utils import ModelRegistry

    config = load_config(args.config)

    # Dataset info
    db = DatasetBuilder(config["dataset"]["path"])
    db.load_data()
    stats = db.get_statistics()

    print("\n📊 Dataset Information:")
    print(f"  Total examples: {stats['total_examples']}")
    print(f"  Number of intents: {stats['num_intents']}")
    print(f"  Intents: {', '.join(stats['intent_names'])}")
    print(f"  Avg text length: {stats['avg_text_length']:.1f} words")

    # Model registry
    registry = ModelRegistry()
    models = registry.list_models()
    if models:
        print(f"\n🗂️ Registered Models ({len(models)}):")
        for m in models:
            acc = m["metrics"].get("accuracy", "N/A")
            print(f"  v{m['version']}: {m['model_name']} | Acc: {acc} | {m['registered_at']}")
    else:
        print("\n🗂️ No models registered yet. Run training first.")


def main():
    parser = argparse.ArgumentParser(
        description="Intent-Based Academic Chatbot CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", "-c", type=str, default="configs/config.yaml",
        help="Path to configuration file",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Train
    sp_train = subparsers.add_parser("train", help="Train a model pipeline")
    sp_train.add_argument("--pipeline", "-p", required=True,
                          choices=["tfidf_lr", "tfidf_svm", "bert_lr"])
    sp_train.add_argument("--no-cv", action="store_true", help="Skip cross-validation")

    # Predict
    sp_predict = subparsers.add_parser("predict", help="Predict intent for a query")
    sp_predict.add_argument("query", type=str, help="Input query text")
    sp_predict.add_argument("--pipeline", "-p", default="tfidf_lr",
                            choices=["tfidf_lr", "tfidf_svm", "bert_lr"])
    sp_predict.add_argument("--verbose", "-v", action="store_true")

    # Evaluate
    sp_eval = subparsers.add_parser("evaluate", help="Evaluate a trained model")
    sp_eval.add_argument("--pipeline", "-p", required=True,
                         choices=["tfidf_lr", "tfidf_svm", "bert_lr"])

    # Batch
    sp_batch = subparsers.add_parser("batch", help="Batch predict from file")
    sp_batch.add_argument("--input", "-i", required=True, help="Input file (one query/line)")
    sp_batch.add_argument("--output", "-o", help="Output JSON file")
    sp_batch.add_argument("--pipeline", "-p", default="tfidf_lr",
                          choices=["tfidf_lr", "tfidf_svm", "bert_lr"])

    # Serve
    sp_serve = subparsers.add_parser("serve", help="Start FastAPI server")
    sp_serve.add_argument("--host", type=str, default=None)
    sp_serve.add_argument("--port", type=int, default=None)
    sp_serve.add_argument("--reload", action="store_true", help="Enable auto-reload")

    # Info
    subparsers.add_parser("info", help="Show model and dataset info")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    commands = {
        "train": cmd_train,
        "predict": cmd_predict,
        "evaluate": cmd_evaluate,
        "batch": cmd_batch,
        "serve": cmd_serve,
        "info": cmd_info,
    }

    commands[args.command](args)


if __name__ == "__main__":
    main()
