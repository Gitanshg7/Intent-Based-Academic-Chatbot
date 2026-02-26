# =============================================================================
# dataset_builder.py - Dataset Loading, Splitting, and Augmentation
# =============================================================================
"""
Handles loading the JSON intent dataset, label encoding, stratified train/test
splitting, data validation, statistics, and text augmentation.
"""

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.logger import get_logger

logger = get_logger(__name__)


class DatasetBuilder:
    """
    Builds train/test datasets from the JSON intent file.

    Supports stratified splitting, label encoding, augmentation,
    and dataset statistics reporting.
    """

    def __init__(self, dataset_path: str, test_size: float = 0.2, random_state: int = 42):
        """
        Args:
            dataset_path: Path to the intents JSON file.
            test_size: Fraction of data for the test set.
            random_state: Random seed for reproducibility.
        """
        self.dataset_path = Path(dataset_path)
        self.test_size = test_size
        self.random_state = random_state
        self.label_encoder = LabelEncoder()
        self.texts: List[str] = []
        self.labels: List[str] = []
        self.intent_names: List[str] = []

    def load_data(self) -> Tuple[List[str], List[str]]:
        """
        Load dataset from JSON file.

        Returns:
            Tuple of (texts, labels) lists.

        Raises:
            FileNotFoundError: If dataset file is missing.
            ValueError: If dataset format is invalid.
        """
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {self.dataset_path}")

        with open(self.dataset_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if "intents" not in data:
            raise ValueError("Dataset must contain 'intents' key")

        self.texts = []
        self.labels = []
        self.intent_names = []

        for intent_data in data["intents"]:
            intent_name = intent_data["intent"]
            examples = intent_data["examples"]
            self.intent_names.append(intent_name)
            for example in examples:
                self.texts.append(example)
                self.labels.append(intent_name)

        logger.info(f"Loaded {len(self.texts)} examples across {len(self.intent_names)} intents")
        return self.texts, self.labels

    def encode_labels(self, labels: List[str]) -> np.ndarray:
        """Fit and transform string labels to integer encoding."""
        encoded = self.label_encoder.fit_transform(labels)
        return encoded

    def decode_labels(self, encoded: np.ndarray) -> List[str]:
        """Inverse transform integer labels back to strings."""
        return list(self.label_encoder.inverse_transform(encoded))

    def split_data(
        self,
        texts: Optional[List[str]] = None,
        labels: Optional[List[str]] = None,
    ) -> Tuple[List[str], List[str], List[str], List[str]]:
        """
        Perform stratified train/test split.

        Returns:
            (X_train, X_test, y_train, y_test) as lists of strings.
        """
        if texts is None:
            texts = self.texts
        if labels is None:
            labels = self.labels

        X_train, X_test, y_train, y_test = train_test_split(
            texts,
            labels,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=labels,
        )
        logger.info(f"Split: {len(X_train)} train, {len(X_test)} test samples")
        return X_train, X_test, y_train, y_test

    def get_statistics(self) -> Dict[str, Any]:
        """Compute and return dataset statistics."""
        label_counts = Counter(self.labels)
        text_lengths = [len(t.split()) for t in self.texts]

        stats = {
            "total_examples": len(self.texts),
            "num_intents": len(self.intent_names),
            "intent_names": sorted(self.intent_names),
            "intent_distribution": dict(sorted(label_counts.items())),
            "avg_text_length": np.mean(text_lengths) if text_lengths else 0,
            "min_text_length": min(text_lengths) if text_lengths else 0,
            "max_text_length": max(text_lengths) if text_lengths else 0,
            "median_text_length": np.median(text_lengths) if text_lengths else 0,
        }
        return stats

    def validate_dataset(self) -> Dict[str, Any]:
        """
        Validate dataset quality and report issues.

        Returns:
            Dictionary with validation results and any warnings.
        """
        issues = []
        label_counts = Counter(self.labels)

        # Check minimum examples per intent
        for intent, count in label_counts.items():
            if count < 10:
                issues.append(f"Intent '{intent}' has only {count} examples (min recommended: 10)")

        # Check for empty texts
        empty_count = sum(1 for t in self.texts if not t.strip())
        if empty_count > 0:
            issues.append(f"{empty_count} empty text examples found")

        # Check for exact duplicates
        unique_texts = set(self.texts)
        duplicate_count = len(self.texts) - len(unique_texts)
        if duplicate_count > 0:
            issues.append(f"{duplicate_count} duplicate text examples found")

        # Check class balance
        counts = list(label_counts.values())
        imbalance_ratio = max(counts) / min(counts) if min(counts) > 0 else float("inf")
        if imbalance_ratio > 3.0:
            issues.append(f"Class imbalance ratio: {imbalance_ratio:.2f} (max/min)")

        validation = {
            "is_valid": len(issues) == 0,
            "issues": issues,
            "total_examples": len(self.texts),
            "unique_examples": len(unique_texts),
            "duplicates": duplicate_count,
            "class_imbalance_ratio": round(imbalance_ratio, 2),
        }
        return validation


class DataAugmenter:
    """
    Simple text augmentation strategies for data augmentation:
    synonym replacement, random insertion, random swap, random deletion.
    """

    SYNONYM_MAP = {
        "course": ["program", "subject", "class", "module"],
        "fee": ["cost", "charge", "tuition", "price", "payment"],
        "hostel": ["dorm", "dormitory", "residence", "accommodation", "housing"],
        "exam": ["test", "examination", "assessment", "evaluation"],
        "library": ["reading room", "resource center", "media center"],
        "admission": ["enrollment", "registration", "entry", "joining"],
        "scholarship": ["financial aid", "grant", "bursary", "fellowship"],
        "placement": ["job", "recruitment", "career", "employment"],
        "schedule": ["timetable", "calendar", "plan", "routine"],
        "available": ["offered", "accessible", "open", "provided"],
    }

    @classmethod
    def synonym_replacement(cls, text: str, n: int = 1) -> str:
        """Replace n words with their synonyms."""
        words = text.split()
        augmented = words.copy()
        replaceable = [i for i, w in enumerate(words) if w.lower() in cls.SYNONYM_MAP]
        random.shuffle(replaceable)

        for idx in replaceable[:n]:
            word = words[idx].lower()
            synonym = random.choice(cls.SYNONYM_MAP[word])
            augmented[idx] = synonym

        return " ".join(augmented)

    @classmethod
    def random_insertion(cls, text: str, n: int = 1) -> str:
        """Insert n random words from the synonym map into the text."""
        words = text.split()
        for _ in range(n):
            random_word = random.choice(list(cls.SYNONYM_MAP.keys()))
            synonym = random.choice(cls.SYNONYM_MAP[random_word])
            insert_pos = random.randint(0, len(words))
            words.insert(insert_pos, synonym)
        return " ".join(words)

    @classmethod
    def random_swap(cls, text: str, n: int = 1) -> str:
        """Swap n pairs of random words."""
        words = text.split()
        if len(words) < 2:
            return text
        for _ in range(n):
            i, j = random.sample(range(len(words)), 2)
            words[i], words[j] = words[j], words[i]
        return " ".join(words)

    @classmethod
    def random_deletion(cls, text: str, p: float = 0.1) -> str:
        """Delete each word with probability p."""
        words = text.split()
        if len(words) <= 1:
            return text
        remaining = [w for w in words if random.random() > p]
        if not remaining:
            return random.choice(words)
        return " ".join(remaining)

    @classmethod
    def augment(cls, text: str, num_augmented: int = 4) -> List[str]:
        """Generate multiple augmented versions of the input text."""
        augmented = []
        if num_augmented >= 1:
            augmented.append(cls.synonym_replacement(text))
        if num_augmented >= 2:
            augmented.append(cls.random_insertion(text))
        if num_augmented >= 3:
            augmented.append(cls.random_swap(text))
        if num_augmented >= 4:
            augmented.append(cls.random_deletion(text))
        return augmented
