# =============================================================================
# tests/test_preprocessing.py - Unit Tests for Preprocessing
# =============================================================================
"""Unit tests for the TextPreprocessor module."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessing import TextPreprocessor


@pytest.fixture
def default_config():
    """Default preprocessing configuration for testing."""
    return {
        "lowercase": True,
        "remove_punctuation": True,
        "remove_stopwords": True,
        "lemmatize": True,
        "ngram_range": [1, 1],
        "spell_correction": False,
        "noise_filtering": True,
        "max_input_length": 512,
    }


@pytest.fixture
def preprocessor(default_config):
    """Create a TextPreprocessor with default config."""
    return TextPreprocessor(default_config)


class TestTextPreprocessor:
    """Test suite for TextPreprocessor."""

    def test_lowercase(self, preprocessor):
        """Test that lowercasing works."""
        result = preprocessor.preprocess("HELLO WORLD")
        assert result == result.lower()

    def test_punctuation_removal(self, preprocessor):
        """Test punctuation is removed."""
        result = preprocessor.preprocess("Hello, world! How are you?")
        assert "," not in result
        assert "!" not in result
        assert "?" not in result

    def test_stopword_removal(self, preprocessor):
        """Test stopwords are filtered."""
        result = preprocessor.preprocess("the course is very good")
        assert "the" not in result.split()
        assert "is" not in result.split()

    def test_lemmatization(self, preprocessor):
        """Test lemmatization is applied."""
        result = preprocessor.preprocess("courses available")
        # WordNet lemmatizer: 'courses' -> 'course'
        assert "course" in result.split()

    def test_noise_filtering_urls(self, preprocessor):
        """Test URL removal."""
        result = preprocessor.preprocess("Visit http://example.com for details")
        assert "http" not in result
        assert "example.com" not in result

    def test_noise_filtering_mentions(self, preprocessor):
        """Test @mention removal."""
        result = preprocessor.preprocess("Contact @admin for help")
        assert "@admin" not in result

    def test_max_input_length(self):
        """Test input truncation at max length."""
        config = {"max_input_length": 20, "lowercase": True, "remove_punctuation": False,
                  "remove_stopwords": False, "lemmatize": False, "ngram_range": [1, 1],
                  "noise_filtering": False}
        pp = TextPreprocessor(config)
        long_text = "a " * 100
        result = pp.preprocess(long_text)
        # Should be truncated before processing
        assert len(result) <= 50  # Truncated input produces shorter output

    def test_empty_input(self, preprocessor):
        """Test empty string input."""
        result = preprocessor.preprocess("")
        assert result == ""

    def test_whitespace_only(self, preprocessor):
        """Test whitespace-only input."""
        result = preprocessor.preprocess("   ")
        assert result.strip() == ""

    def test_non_string_input(self, preprocessor):
        """Test non-string input gets converted."""
        result = preprocessor.preprocess(12345)
        assert isinstance(result, str)

    def test_ngrams(self):
        """Test n-gram generation."""
        config = {"lowercase": True, "remove_punctuation": True, "remove_stopwords": False,
                  "lemmatize": False, "ngram_range": [1, 2], "noise_filtering": False,
                  "max_input_length": 512}
        pp = TextPreprocessor(config)
        result = pp.preprocess("hello world")
        assert "hello_world" in result

    def test_batch_preprocess(self, preprocessor):
        """Test batch preprocessing."""
        texts = ["Hello!", "How are you?", "TESTING 123"]
        results = preprocessor.preprocess_batch(texts)
        assert len(results) == 3
        assert all(isinstance(r, str) for r in results)

    def test_config_retrieval(self, preprocessor):
        """Test get_config returns expected structure."""
        config = preprocessor.get_config()
        assert "lowercase" in config
        assert "remove_punctuation" in config
        assert "remove_stopwords" in config
        assert "lemmatize" in config

    def test_disabled_preprocessing(self):
        """Test with all preprocessing turned off."""
        config = {"lowercase": False, "remove_punctuation": False,
                  "remove_stopwords": False, "lemmatize": False,
                  "ngram_range": [1, 1], "noise_filtering": False,
                  "max_input_length": 512}
        pp = TextPreprocessor(config)
        text = "HELLO World! Test 123."
        result = pp.preprocess(text)
        assert "HELLO" in result or "hello" in result.lower()

    def test_mixed_case_query(self, preprocessor):
        """Test mixed-case input."""
        result = preprocessor.preprocess("WhAt CoUrSeS aRe AvAiLaBlE?")
        assert result == result.lower()

    def test_slang_input(self, preprocessor):
        """Test slang doesn't crash the preprocessor."""
        result = preprocessor.preprocess("wat courses r available??")
        assert isinstance(result, str)
        assert len(result) > 0
