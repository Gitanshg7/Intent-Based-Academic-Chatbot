# =============================================================================
# models.py - Model Pipeline Definitions
# =============================================================================
"""
Three interchangeable model pipelines for intent classification:
  Pipeline A: TF-IDF + Logistic Regression
  Pipeline B: TF-IDF + Linear SVM
  Pipeline C: BERT Embeddings + Logistic Regression

Each pipeline supports train(), predict(), predict_proba(), save(), and load().
"""

import pickle
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

from src.vectorizers import (
    BaseVectorizer,
    TFIDFVectorizerWrapper,
    BERTVectorizer,
    create_vectorizer,
)
from src.logger import get_logger

logger = get_logger(__name__)


class BasePipeline(ABC):
    """Abstract base class for all model pipelines."""

    def __init__(self, name: str):
        self.name = name
        self.training_time: float = 0.0
        self._is_trained: bool = False

    @abstractmethod
    def train(self, X_train: List[str], y_train: np.ndarray) -> None:
        """Train the model on training data."""
        pass

    @abstractmethod
    def predict(self, texts: List[str]) -> np.ndarray:
        """Predict labels for input texts."""
        pass

    @abstractmethod
    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """Predict probability distributions for input texts."""
        pass

    @abstractmethod
    def save(self, directory: str) -> None:
        """Save the complete pipeline to a directory."""
        pass

    @abstractmethod
    def load(self, directory: str) -> None:
        """Load a saved pipeline from a directory."""
        pass

    @property
    def is_trained(self) -> bool:
        return self._is_trained


class TFIDFLogisticPipeline(BasePipeline):
    """
    Pipeline A: TF-IDF vectorization + Logistic Regression classifier.

    Supports predict_proba natively via LogisticRegression.
    """

    def __init__(self, tfidf_params: Optional[Dict] = None, classifier_params: Optional[Dict] = None):
        super().__init__("TF-IDF + Logistic Regression")
        self.vectorizer = TFIDFVectorizerWrapper(tfidf_params)
        classifier_params = classifier_params or {}
        self.classifier = LogisticRegression(
            C=classifier_params.get("C", 1.0),
            max_iter=classifier_params.get("max_iter", 1000),
            solver=classifier_params.get("solver", "lbfgs"),
            random_state=42,
            n_jobs=-1,
        )

    def train(self, X_train: List[str], y_train: np.ndarray) -> None:
        """Fit TF-IDF vectorizer and Logistic Regression classifier."""
        start = time.perf_counter()
        X_features = self.vectorizer.fit_transform(X_train)
        self.classifier.fit(X_features, y_train)
        self.training_time = time.perf_counter() - start
        self._is_trained = True
        logger.info(f"{self.name} trained in {self.training_time:.4f}s")

    def predict(self, texts: List[str]) -> np.ndarray:
        """Predict intent labels."""
        X_features = self.vectorizer.transform(texts)
        return self.classifier.predict(X_features)

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """Predict class probability distributions."""
        X_features = self.vectorizer.transform(texts)
        return self.classifier.predict_proba(X_features)

    def save(self, directory: str) -> None:
        """Save vectorizer and classifier to directory."""
        save_dir = Path(directory)
        save_dir.mkdir(parents=True, exist_ok=True)
        self.vectorizer.save(str(save_dir / "vectorizer.pkl"))
        with open(save_dir / "classifier.pkl", "wb") as f:
            pickle.dump(self.classifier, f)
        logger.info(f"{self.name} saved to {save_dir}")

    def load(self, directory: str) -> None:
        """Load vectorizer and classifier from directory."""
        load_dir = Path(directory)
        self.vectorizer.load(str(load_dir / "vectorizer.pkl"))
        with open(load_dir / "classifier.pkl", "rb") as f:
            self.classifier = pickle.load(f)
        self._is_trained = True
        logger.info(f"{self.name} loaded from {load_dir}")


class TFIDFSVMPipeline(BasePipeline):
    """
    Pipeline B: TF-IDF vectorization + Linear SVM classifier.

    Uses CalibratedClassifierCV to enable predict_proba support since
    LinearSVC does not natively support probability estimation.
    """

    def __init__(self, tfidf_params: Optional[Dict] = None, classifier_params: Optional[Dict] = None):
        super().__init__("TF-IDF + Linear SVM")
        self.vectorizer = TFIDFVectorizerWrapper(tfidf_params)
        classifier_params = classifier_params or {}
        base_svm = LinearSVC(
            C=classifier_params.get("C", 1.0),
            max_iter=classifier_params.get("max_iter", 2000),
            random_state=42,
        )
        # Wrap SVM in CalibratedClassifierCV for predict_proba support
        self.classifier = CalibratedClassifierCV(base_svm, cv=3)

    def train(self, X_train: List[str], y_train: np.ndarray) -> None:
        """Fit TF-IDF vectorizer and calibrated SVM classifier."""
        start = time.perf_counter()
        X_features = self.vectorizer.fit_transform(X_train)
        self.classifier.fit(X_features, y_train)
        self.training_time = time.perf_counter() - start
        self._is_trained = True
        logger.info(f"{self.name} trained in {self.training_time:.4f}s")

    def predict(self, texts: List[str]) -> np.ndarray:
        """Predict intent labels."""
        X_features = self.vectorizer.transform(texts)
        return self.classifier.predict(X_features)

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """Predict class probability distributions (via calibrated SVM)."""
        X_features = self.vectorizer.transform(texts)
        return self.classifier.predict_proba(X_features)

    def save(self, directory: str) -> None:
        """Save vectorizer and classifier to directory."""
        save_dir = Path(directory)
        save_dir.mkdir(parents=True, exist_ok=True)
        self.vectorizer.save(str(save_dir / "vectorizer.pkl"))
        with open(save_dir / "classifier.pkl", "wb") as f:
            pickle.dump(self.classifier, f)
        logger.info(f"{self.name} saved to {save_dir}")

    def load(self, directory: str) -> None:
        """Load vectorizer and classifier from directory."""
        load_dir = Path(directory)
        self.vectorizer.load(str(load_dir / "vectorizer.pkl"))
        with open(load_dir / "classifier.pkl", "rb") as f:
            self.classifier = pickle.load(f)
        self._is_trained = True
        logger.info(f"{self.name} loaded from {load_dir}")


class BERTLogisticPipeline(BasePipeline):
    """
    Pipeline C: BERT sentence embeddings + Logistic Regression classifier.

    Uses sentence-transformers for dense embedding extraction.
    """

    def __init__(self, bert_params: Optional[Dict] = None, classifier_params: Optional[Dict] = None):
        super().__init__("BERT + Logistic Regression")
        self.vectorizer = BERTVectorizer(bert_params)
        classifier_params = classifier_params or {}
        self.classifier = LogisticRegression(
            C=classifier_params.get("C", 1.0),
            max_iter=classifier_params.get("max_iter", 1000),
            solver=classifier_params.get("solver", "lbfgs"),
            random_state=42,
            n_jobs=-1,
        )

    def train(self, X_train: List[str], y_train: np.ndarray) -> None:
        """Encode texts with BERT and fit Logistic Regression."""
        start = time.perf_counter()
        X_features = self.vectorizer.fit_transform(X_train)
        self.classifier.fit(X_features, y_train)
        self.training_time = time.perf_counter() - start
        self._is_trained = True
        logger.info(f"{self.name} trained in {self.training_time:.4f}s")

    def predict(self, texts: List[str]) -> np.ndarray:
        """Predict intent labels."""
        X_features = self.vectorizer.transform(texts)
        return self.classifier.predict(X_features)

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """Predict class probability distributions."""
        X_features = self.vectorizer.transform(texts)
        return self.classifier.predict_proba(X_features)

    def save(self, directory: str) -> None:
        """Save vectorizer config and classifier to directory."""
        save_dir = Path(directory)
        save_dir.mkdir(parents=True, exist_ok=True)
        self.vectorizer.save(str(save_dir / "vectorizer.pkl"))
        with open(save_dir / "classifier.pkl", "wb") as f:
            pickle.dump(self.classifier, f)
        logger.info(f"{self.name} saved to {save_dir}")

    def load(self, directory: str) -> None:
        """Load vectorizer config and classifier from directory."""
        load_dir = Path(directory)
        self.vectorizer.load(str(load_dir / "vectorizer.pkl"))
        with open(load_dir / "classifier.pkl", "rb") as f:
            self.classifier = pickle.load(f)
        self._is_trained = True
        logger.info(f"{self.name} loaded from {load_dir}")


def create_pipeline(pipeline_type: str, config: Dict[str, Any]) -> BasePipeline:
    """
    Factory function to create a model pipeline by type.

    Args:
        pipeline_type: One of 'tfidf_lr', 'tfidf_svm', 'bert_lr'.
        config: Pipeline-specific configuration from config.yaml.

    Returns:
        BasePipeline instance.
    """
    pipeline_config = config.get("models", {}).get(pipeline_type, {})

    if pipeline_type == "tfidf_lr":
        return TFIDFLogisticPipeline(
            tfidf_params=pipeline_config.get("tfidf_params"),
            classifier_params=pipeline_config.get("classifier_params"),
        )
    elif pipeline_type == "tfidf_svm":
        return TFIDFSVMPipeline(
            tfidf_params=pipeline_config.get("tfidf_params"),
            classifier_params=pipeline_config.get("classifier_params"),
        )
    elif pipeline_type == "bert_lr":
        return BERTLogisticPipeline(
            bert_params=pipeline_config.get("bert_params"),
            classifier_params=pipeline_config.get("classifier_params"),
        )
    else:
        raise ValueError(f"Unknown pipeline type: {pipeline_type}. Use 'tfidf_lr', 'tfidf_svm', or 'bert_lr'.")
