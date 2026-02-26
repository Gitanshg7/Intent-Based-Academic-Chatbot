# =============================================================================
# tests/test_models.py - Unit Tests for Model Pipelines
# =============================================================================
"""Unit tests for model pipeline classes (train, predict, save, load)."""

import sys
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import (
    TFIDFLogisticPipeline,
    TFIDFSVMPipeline,
    create_pipeline,
)
from src.utils import load_config


@pytest.fixture
def sample_data():
    """Create sample training data."""
    texts = [
        "hello there", "hi how are you", "good morning",
        "what courses available", "tell me about syllabus", "course details",
        "how to apply", "admission process", "enrollment info",
        "fee structure", "tuition cost", "semester fees",
        "goodbye", "bye see you", "thanks bye",
    ]
    labels = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4])
    return texts, labels


@pytest.fixture
def temp_dir():
    """Create a temporary directory for model saving."""
    d = tempfile.mkdtemp()
    yield d
    shutil.rmtree(d)


class TestTFIDFLogisticPipeline:
    """Tests for TF-IDF + Logistic Regression pipeline."""

    def test_train(self, sample_data):
        pipeline = TFIDFLogisticPipeline()
        texts, labels = sample_data
        pipeline.train(texts, labels)
        assert pipeline.is_trained
        assert pipeline.training_time > 0

    def test_predict(self, sample_data):
        pipeline = TFIDFLogisticPipeline()
        texts, labels = sample_data
        pipeline.train(texts, labels)
        predictions = pipeline.predict(["hello", "course info"])
        assert len(predictions) == 2
        assert all(isinstance(p, (int, np.integer)) for p in predictions)

    def test_predict_proba(self, sample_data):
        pipeline = TFIDFLogisticPipeline()
        texts, labels = sample_data
        pipeline.train(texts, labels)
        probas = pipeline.predict_proba(["hello"])
        assert probas.shape[0] == 1
        assert probas.shape[1] == len(np.unique(labels))
        assert abs(probas.sum() - 1.0) < 1e-5

    def test_save_load(self, sample_data, temp_dir):
        pipeline = TFIDFLogisticPipeline()
        texts, labels = sample_data
        pipeline.train(texts, labels)

        # Save
        pipeline.save(temp_dir)
        assert (Path(temp_dir) / "classifier.pkl").exists()
        assert (Path(temp_dir) / "vectorizer.pkl").exists()

        # Load into new pipeline
        new_pipeline = TFIDFLogisticPipeline()
        new_pipeline.load(temp_dir)
        assert new_pipeline.is_trained

        # Predictions should match
        orig_preds = pipeline.predict(["hello"])
        loaded_preds = new_pipeline.predict(["hello"])
        np.testing.assert_array_equal(orig_preds, loaded_preds)

    def test_not_trained_error(self):
        pipeline = TFIDFLogisticPipeline()
        assert not pipeline.is_trained


class TestTFIDFSVMPipeline:
    """Tests for TF-IDF + Linear SVM pipeline."""

    def test_train_predict(self, sample_data):
        pipeline = TFIDFSVMPipeline()
        texts, labels = sample_data
        pipeline.train(texts, labels)
        assert pipeline.is_trained

        predictions = pipeline.predict(["hello", "fee details"])
        assert len(predictions) == 2

    def test_predict_proba(self, sample_data):
        """SVM should support predict_proba via calibration."""
        pipeline = TFIDFSVMPipeline()
        texts, labels = sample_data
        pipeline.train(texts, labels)
        probas = pipeline.predict_proba(["course info"])
        assert probas.shape[0] == 1
        assert abs(probas.sum() - 1.0) < 1e-5


class TestPipelineFactory:
    """Tests for the create_pipeline factory function."""

    def test_create_tfidf_lr(self):
        config = {"models": {"tfidf_lr": {}}}
        pipeline = create_pipeline("tfidf_lr", config)
        assert isinstance(pipeline, TFIDFLogisticPipeline)

    def test_create_tfidf_svm(self):
        config = {"models": {"tfidf_svm": {}}}
        pipeline = create_pipeline("tfidf_svm", config)
        assert isinstance(pipeline, TFIDFSVMPipeline)

    def test_invalid_pipeline_type(self):
        with pytest.raises(ValueError, match="Unknown pipeline"):
            create_pipeline("invalid_type", {})
