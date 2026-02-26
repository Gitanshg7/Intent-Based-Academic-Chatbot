# =============================================================================
# preprocessing.py - Configurable Text Preprocessing Pipeline
# =============================================================================
"""
Config-driven text preprocessing pipeline with toggleable steps:
lowercasing, punctuation removal, stopword removal, lemmatization,
n-gram generation, noise filtering, and optional spell correction.
"""

import re
import string
from typing import Dict, Any, List, Optional

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Ensure required NLTK data is available
for resource in ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4']:
    try:
        nltk.data.find(f'tokenizers/{resource}' if 'punkt' in resource else f'corpora/{resource}')
    except LookupError:
        nltk.download(resource, quiet=True)


class TextPreprocessor:
    """
    Configurable text preprocessing pipeline.

    Each preprocessing step is toggled via the config dictionary.
    Steps are applied in a fixed, deterministic order.
    """

    # Common noise tokens and patterns
    NOISE_PATTERNS = [
        re.compile(r'http\S+'),           # URLs
        re.compile(r'@\w+'),              # Mentions
        re.compile(r'#\w+'),              # Hashtags
        re.compile(r'\b\d{5,}\b'),        # Long numbers
        re.compile(r'(.)\1{3,}'),         # Repeated characters (4+)
    ]

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the preprocessor with configuration.

        Args:
            config: Dictionary with preprocessing toggle flags.
                Expected keys: lowercase, remove_punctuation, remove_stopwords,
                lemmatize, ngram_range, spell_correction, noise_filtering,
                max_input_length.
        """
        self.config = config
        self.lowercase = config.get("lowercase", True)
        self.remove_punctuation = config.get("remove_punctuation", True)
        self.remove_stopwords = config.get("remove_stopwords", True)
        self.lemmatize = config.get("lemmatize", True)
        self.ngram_range = config.get("ngram_range", [1, 1])
        self.spell_correction = config.get("spell_correction", False)
        self.noise_filtering = config.get("noise_filtering", True)
        self.max_input_length = config.get("max_input_length", 512)

        # Initialize components
        if self.remove_stopwords:
            self._stop_words = set(stopwords.words("english"))
        if self.lemmatize:
            self._lemmatizer = WordNetLemmatizer()

    def preprocess(self, text: str) -> str:
        """
        Apply the full preprocessing pipeline to input text.

        Args:
            text: Raw input text string.

        Returns:
            Preprocessed text string.
        """
        if not isinstance(text, str):
            text = str(text)

        # Security: truncate long inputs
        text = text[:self.max_input_length]

        # Step 1: Noise filtering
        if self.noise_filtering:
            text = self._filter_noise(text)

        # Step 2: Lowercasing
        if self.lowercase:
            text = text.lower()

        # Step 3: Punctuation removal
        if self.remove_punctuation:
            text = self._remove_punctuation(text)

        # Step 4: Tokenization
        tokens = word_tokenize(text)

        # Step 5: Stopword removal
        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in self._stop_words]

        # Step 6: Lemmatization
        if self.lemmatize:
            tokens = [self._lemmatizer.lemmatize(t) for t in tokens]

        # Step 7: Remove empty tokens
        tokens = [t for t in tokens if t.strip()]

        # Step 8: N-gram generation (if n > 1)
        if self.ngram_range[1] > 1:
            tokens = self._generate_ngrams(tokens)

        return " ".join(tokens)

    def preprocess_batch(self, texts: List[str]) -> List[str]:
        """Preprocess a batch of text strings."""
        return [self.preprocess(text) for text in texts]

    def _filter_noise(self, text: str) -> str:
        """Remove noise patterns (URLs, mentions, hashtags, etc.)."""
        for pattern in self.NOISE_PATTERNS:
            text = pattern.sub(" ", text)
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    @staticmethod
    def _remove_punctuation(text: str) -> str:
        """Remove punctuation characters from text."""
        translator = str.maketrans("", "", string.punctuation)
        return text.translate(translator)

    def _generate_ngrams(self, tokens: List[str]) -> List[str]:
        """Generate n-grams from token list based on configured range."""
        result = list(tokens)  # Always include unigrams
        min_n, max_n = self.ngram_range
        for n in range(2, max_n + 1):
            for i in range(len(tokens) - n + 1):
                ngram = "_".join(tokens[i:i + n])
                result.append(ngram)
        return result

    def get_config(self) -> Dict[str, Any]:
        """Return the current preprocessing configuration."""
        return {
            "lowercase": self.lowercase,
            "remove_punctuation": self.remove_punctuation,
            "remove_stopwords": self.remove_stopwords,
            "lemmatize": self.lemmatize,
            "ngram_range": self.ngram_range,
            "spell_correction": self.spell_correction,
            "noise_filtering": self.noise_filtering,
            "max_input_length": self.max_input_length,
        }
