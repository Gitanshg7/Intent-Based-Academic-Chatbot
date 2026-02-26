# =============================================================================
# trainer.py - Training Orchestrator
# =============================================================================
"""
Orchestrates model training: runs selected pipeline, performs cross-validation,
tracks training time, saves model + metadata, and logs all metrics.
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.model_selection import cross_validate

from src.dataset_builder import DatasetBuilder
from src.preprocessing import TextPreprocessor
from src.models import BasePipeline, create_pipeline
from src.metrics import compute_classification_metrics
from src.utils import load_config, get_model_size_mb, ModelRegistry
from src.logger import get_logger

logger = get_logger(__name__)


class Trainer:
    """
    Training orchestrator that handles the end-to-end training workflow.

    Coordinates data loading, preprocessing, model training,
    cross-validation, metric computation, and model saving.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Args:
            config: Full configuration dictionary loaded from config.yaml.
        """
        self.config = config
        self.preprocessor = TextPreprocessor(config.get("preprocessing", {}))
        self.dataset_builder = DatasetBuilder(
            dataset_path=config["dataset"]["path"],
            test_size=config["dataset"]["test_size"],
            random_state=config["dataset"]["random_state"],
        )
        self.registry = ModelRegistry()

    def train_pipeline(
        self,
        pipeline_type: str,
        save_model: bool = True,
        run_cv: bool = True,
    ) -> Dict[str, Any]:
        """
        Train a single model pipeline end-to-end.

        Args:
            pipeline_type: One of 'tfidf_lr', 'tfidf_svm', 'bert_lr'.
            save_model: Whether to save the trained model to disk.
            run_cv: Whether to run cross-validation.

        Returns:
            Dictionary with training results including metrics and metadata.
        """
        logger.info(f"Starting training for pipeline: {pipeline_type}")

        # Step 1: Load and preprocess data
        texts, labels = self.dataset_builder.load_data()
        processed_texts = self.preprocessor.preprocess_batch(texts)
        X_train, X_test, y_train, y_test = self.dataset_builder.split_data(
            processed_texts, labels
        )

        # Encode labels
        y_train_encoded = self.dataset_builder.encode_labels(y_train + y_test)
        label_names = list(self.dataset_builder.label_encoder.classes_)
        y_train_enc = self.dataset_builder.label_encoder.transform(y_train)
        y_test_enc = self.dataset_builder.label_encoder.transform(y_test)

        # Step 2: Create pipeline
        pipeline = create_pipeline(pipeline_type, self.config)

        # Step 3: Train
        pipeline.train(X_train, y_train_enc)

        # Step 4: Evaluate on test set
        y_pred = pipeline.predict(X_test)
        metrics = compute_classification_metrics(y_test_enc, y_pred, label_names)
        metrics["training_time_seconds"] = round(pipeline.training_time, 4)

        # Step 5: Measure inference latency
        sample_texts = X_test[:50] if len(X_test) >= 50 else X_test
        start = time.perf_counter()
        for _ in range(3):
            pipeline.predict(sample_texts)
        avg_latency = (time.perf_counter() - start) / 3
        metrics["inference_latency_ms"] = round(avg_latency * 1000, 4)
        metrics["per_sample_latency_ms"] = round(
            avg_latency * 1000 / len(sample_texts), 4
        )

        # Step 6: Cross-validation (on the training set)
        cv_results = {}
        if run_cv:
            cv_results = self._run_cross_validation(
                pipeline_type, X_train, y_train_enc
            )
            metrics["cv_results"] = cv_results

        # Step 7: Save model
        model_path = ""
        if save_model:
            model_dir = f"models/{pipeline_type}"
            pipeline.save(model_dir)
            model_path = model_dir

            # Compute model size
            metrics["model_size_mb"] = round(get_model_size_mb(model_dir), 4)

            # Save metadata
            metadata = {
                "pipeline_type": pipeline_type,
                "pipeline_name": pipeline.name,
                "metrics": metrics,
                "config": self.config.get("models", {}).get(pipeline_type, {}),
                "preprocessing_config": self.preprocessor.get_config(),
                "dataset_stats": self.dataset_builder.get_statistics(),
                "label_names": label_names,
            }
            metadata_path = Path(model_dir) / "metadata.json"
            with open(metadata_path, "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2, default=str)

            # Register model
            self.registry.register_model(
                model_name=pipeline.name,
                pipeline_type=pipeline_type,
                metrics=metrics,
                model_path=model_dir,
                config=self.config.get("models", {}).get(pipeline_type, {}),
            )

        logger.info(
            f"Pipeline {pipeline_type} trained. "
            f"Accuracy: {metrics['accuracy']}, F1: {metrics['f1_macro']}"
        )

        return {
            "pipeline_type": pipeline_type,
            "pipeline_name": pipeline.name,
            "metrics": metrics,
            "model_path": model_path,
            "cv_results": cv_results,
        }

    def _run_cross_validation(
        self,
        pipeline_type: str,
        X_train: List[str],
        y_train: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Perform k-fold cross-validation on the training set.

        For TF-IDF pipelines, uses sklearn cross_validate directly.
        For BERT, constructs a simple sklearn Pipeline wrapper.

        Args:
            pipeline_type: Pipeline type string.
            X_train: Training texts (preprocessed).
            y_train: Encoded training labels.

        Returns:
            Dictionary with CV metrics.
        """
        from sklearn.pipeline import Pipeline as SkPipeline
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.svm import LinearSVC
        from sklearn.calibration import CalibratedClassifierCV

        cv_folds = self.config.get("training", {}).get("cv_folds", 5)
        pipeline_config = self.config.get("models", {}).get(pipeline_type, {})

        logger.info(f"Running {cv_folds}-fold CV for {pipeline_type}")

        # Build sklearn pipeline for CV
        if pipeline_type in ["tfidf_lr", "tfidf_svm"]:
            tfidf_params = pipeline_config.get("tfidf_params", {})
            ngram_range = tfidf_params.get("ngram_range", [1, 2])
            if isinstance(ngram_range, list):
                ngram_range = tuple(ngram_range)

            vectorizer = TfidfVectorizer(
                max_features=tfidf_params.get("max_features", 5000),
                ngram_range=ngram_range,
                sublinear_tf=tfidf_params.get("sublinear_tf", True),
            )

            if pipeline_type == "tfidf_lr":
                clf_params = pipeline_config.get("classifier_params", {})
                classifier = LogisticRegression(
                    C=clf_params.get("C", 1.0),
                    max_iter=clf_params.get("max_iter", 1000),
                    solver=clf_params.get("solver", "lbfgs"),
                    multi_class=clf_params.get("multi_class", "multinomial"),
                    random_state=42,
                )
            else:
                clf_params = pipeline_config.get("classifier_params", {})
                base_svm = LinearSVC(
                    C=clf_params.get("C", 1.0),
                    max_iter=clf_params.get("max_iter", 2000),
                    random_state=42,
                )
                classifier = CalibratedClassifierCV(base_svm, cv=3)

            sk_pipeline = SkPipeline([
                ("vectorizer", vectorizer),
                ("classifier", classifier),
            ])

            scoring = ["accuracy", "f1_macro", "precision_macro", "recall_macro"]
            cv_result = cross_validate(
                sk_pipeline, X_train, y_train,
                cv=cv_folds,
                scoring=scoring,
                return_train_score=True,
                n_jobs=-1,
            )

            return {
                "cv_folds": cv_folds,
                "accuracy_mean": round(float(np.mean(cv_result["test_accuracy"])), 4),
                "accuracy_std": round(float(np.std(cv_result["test_accuracy"])), 4),
                "f1_macro_mean": round(float(np.mean(cv_result["test_f1_macro"])), 4),
                "f1_macro_std": round(float(np.std(cv_result["test_f1_macro"])), 4),
                "precision_macro_mean": round(float(np.mean(cv_result["test_precision_macro"])), 4),
                "recall_macro_mean": round(float(np.mean(cv_result["test_recall_macro"])), 4),
                "fold_scores": {
                    "accuracy": [round(float(s), 4) for s in cv_result["test_accuracy"]],
                    "f1_macro": [round(float(s), 4) for s in cv_result["test_f1_macro"]],
                },
            }
        else:
            # For BERT pipeline, do a manual CV to avoid re-encoding each fold
            logger.info("BERT CV: using manual fold evaluation")
            from sklearn.model_selection import StratifiedKFold

            skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
            fold_metrics = {"accuracy": [], "f1_macro": []}

            for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
                fold_X_train = [X_train[i] for i in train_idx]
                fold_X_val = [X_train[i] for i in val_idx]
                fold_y_train = y_train[train_idx]
                fold_y_val = y_train[val_idx]

                fold_pipeline = create_pipeline(pipeline_type, self.config)
                fold_pipeline.train(fold_X_train, fold_y_train)
                fold_preds = fold_pipeline.predict(fold_X_val)

                from sklearn.metrics import accuracy_score, f1_score
                fold_metrics["accuracy"].append(
                    round(float(accuracy_score(fold_y_val, fold_preds)), 4)
                )
                fold_metrics["f1_macro"].append(
                    round(float(f1_score(fold_y_val, fold_preds, average="macro")), 4)
                )
                logger.info(f"BERT CV Fold {fold_idx + 1}: acc={fold_metrics['accuracy'][-1]}")

            return {
                "cv_folds": cv_folds,
                "accuracy_mean": round(float(np.mean(fold_metrics["accuracy"])), 4),
                "accuracy_std": round(float(np.std(fold_metrics["accuracy"])), 4),
                "f1_macro_mean": round(float(np.mean(fold_metrics["f1_macro"])), 4),
                "f1_macro_std": round(float(np.std(fold_metrics["f1_macro"])), 4),
                "fold_scores": fold_metrics,
            }
