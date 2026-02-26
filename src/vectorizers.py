# =============================================================================
# vectorizers.py - Feature Extraction (TF-IDF and BERT)
# =============================================================================
"""
Vectorizer modules providing a common interface for feature extraction:
  - TFIDFVectorizerWrapper: wraps sklearn TfidfVectorizer
  - BERTVectorizer: encodes text using sentence-transformers
"""

import pickle
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.logger import get_logger

logger = get_logger(__name__)


class BaseVectorizer(ABC):
    """Abstract base class defining the vectorizer interface."""

    @abstractmethod
    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """Fit the vectorizer and transform texts to feature vectors."""
        pass

    @abstractmethod
    def transform(self, texts: List[str]) -> np.ndarray:
        """Transform texts using the fitted vectorizer."""
        pass

    @abstractmethod
    def save(self, path: str) -> None:
        """Save the vectorizer to disk."""
        pass

    @abstractmethod
    def load(self, path: str) -> None:
        """Load a vectorizer from disk."""
        pass


class TFIDFVectorizerWrapper(BaseVectorizer):
    """
    TF-IDF vectorizer wrapping sklearn's TfidfVectorizer.

    Supports configurable max_features, ngram_range, and sublinear_tf.
    """

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        """
        Args:
            params: Dictionary with TF-IDF parameters.
                - max_features (int): Maximum number of features.
                - ngram_range (list/tuple): (min_n, max_n) for n-gram range.
                - sublinear_tf (bool): Apply sublinear TF scaling.
        """
        params = params or {}
        ngram_range = params.get("ngram_range", [1, 2])
        if isinstance(ngram_range, list):
            ngram_range = tuple(ngram_range)

        self.vectorizer = TfidfVectorizer(
            max_features=params.get("max_features", 5000),
            ngram_range=ngram_range,
            sublinear_tf=params.get("sublinear_tf", True),
            strip_accents="unicode",
            analyzer="word",
            token_pattern=r"\b\w+\b",
        )
        self._is_fitted = False

    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """Fit TF-IDF vectorizer and return feature matrix."""
        features = self.vectorizer.fit_transform(texts)
        self._is_fitted = True
        logger.info(f"TF-IDF fitted: {features.shape[1]} features from {features.shape[0]} documents")
        return features

    def transform(self, texts: List[str]) -> np.ndarray:
        """Transform texts using fitted TF-IDF vectorizer."""
        if not self._is_fitted:
            raise RuntimeError("TF-IDF vectorizer has not been fitted. Call fit_transform first.")
        return self.vectorizer.transform(texts)

    def save(self, path: str) -> None:
        """Save TF-IDF vectorizer to a pickle file."""
        filepath = Path(path)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "wb") as f:
            pickle.dump(self.vectorizer, f)
        logger.info(f"TF-IDF vectorizer saved to {filepath}")

    def load(self, path: str) -> None:
        """Load TF-IDF vectorizer from a pickle file."""
        with open(path, "rb") as f:
            self.vectorizer = pickle.load(f)
        self._is_fitted = True
        logger.info(f"TF-IDF vectorizer loaded from {path}")

    def get_feature_names(self) -> List[str]:
        """Return the list of feature names (vocabulary terms)."""
        if not self._is_fitted:
            return []
        return list(self.vectorizer.get_feature_names_out())


class BERTVectorizer(BaseVectorizer):
    """
    BERT-based vectorizer using sentence-transformers.

    Encodes text into dense embeddings using a pretrained transformer model.
    """

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        """
        Args:
            params: Dictionary with BERT parameters.
                - model_name (str): Name of the sentence-transformer model.
                - batch_size (int): Batch size for encoding.
        """
        params = params or {}
        self.model_name = params.get("model_name", "all-MiniLM-L6-v2")
        self.batch_size = params.get("batch_size", 32)
        self._model = None

    def _load_model(self) -> None:
        """Lazy-load the sentence-transformer model."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
            logger.info(f"BERT model '{self.model_name}' loaded successfully")

    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """Encode texts into BERT embeddings (fit is a no-op for pretrained models)."""
        self._load_model()
        embeddings = self._model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
        )
        logger.info(f"BERT embeddings computed: {embeddings.shape}")
        return embeddings

    def transform(self, texts: List[str]) -> np.ndarray:
        """Encode texts into BERT embeddings."""
        self._load_model()
        embeddings = self._model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return embeddings

    def save(self, path: str) -> None:
        """Save model reference (model itself is pretrained, just save config)."""
        filepath = Path(path)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        config = {"model_name": self.model_name, "batch_size": self.batch_size}
        with open(filepath, "wb") as f:
            pickle.dump(config, f)
        logger.info(f"BERT vectorizer config saved to {filepath}")

    def load(self, path: str) -> None:
        """Load model configuration and re-initialize."""
        with open(path, "rb") as f:
            config = pickle.load(f)
        self.model_name = config["model_name"]
        self.batch_size = config["batch_size"]
        self._model = None  # Will lazy-load on next transform
        logger.info(f"BERT vectorizer config loaded from {path}")


def create_vectorizer(vectorizer_type: str, params: Optional[Dict[str, Any]] = None) -> BaseVectorizer:
    """
    Factory function to create a vectorizer by type.

    Args:
        vectorizer_type: One of 'tfidf' or 'bert'.
        params: Vectorizer-specific parameters.

    Returns:
        BaseVectorizer instance.
    """
    if vectorizer_type == "tfidf":
        return TFIDFVectorizerWrapper(params)
    elif vectorizer_type == "bert":
        return BERTVectorizer(params)
    else:
        raise ValueError(f"Unknown vectorizer type: {vectorizer_type}. Use 'tfidf' or 'bert'.")
