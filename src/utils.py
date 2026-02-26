# =============================================================================
# utils.py - Utility Functions
# =============================================================================
"""
General-purpose utility functions for the Intent-Based Academic Chatbot:
config loading, timing decorators, memory profiling, model registry helpers.
"""

import functools
import os
import sys
import time
import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import yaml
import psutil


def load_config(config_path: str = "configs/config.yaml") -> Dict[str, Any]:
    """
    Load YAML configuration file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Dictionary with configuration parameters.

    Raises:
        FileNotFoundError: If config file does not exist.
        yaml.YAMLError: If config file is malformed.
    """
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with open(config_file, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def timer_decorator(func: Callable) -> Callable:
    """Decorator that measures and logs function execution time."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start_time
        print(f"[TIMER] {func.__name__} executed in {elapsed:.4f} seconds")
        return result

    return wrapper


class MemoryProfiler:
    """Simple memory profiler using psutil."""

    def __init__(self):
        self.process = psutil.Process(os.getpid())
        self._snapshots: list = []

    def snapshot(self, label: str = "") -> Dict[str, Any]:
        """Take a memory usage snapshot."""
        mem_info = self.process.memory_info()
        snapshot = {
            "label": label,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "rss_mb": mem_info.rss / (1024 * 1024),
            "vms_mb": mem_info.vms / (1024 * 1024),
        }
        self._snapshots.append(snapshot)
        return snapshot

    def report(self) -> list:
        """Return all collected memory snapshots."""
        return self._snapshots


class ModelRegistry:
    """
    Manages model versioning and metadata.
    Stores model artifacts in a registry directory with version tracking.
    """

    def __init__(self, registry_dir: str = "models/registry"):
        self.registry_dir = Path(registry_dir)
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_file = self.registry_dir / "registry.json"
        self._load_registry()

    def _load_registry(self) -> None:
        """Load existing registry metadata or create empty registry."""
        if self.metadata_file.exists():
            with open(self.metadata_file, "r", encoding="utf-8") as f:
                self.registry = json.load(f)
        else:
            self.registry = {"models": [], "latest_version": 0}

    def _save_registry(self) -> None:
        """Persist registry metadata to disk."""
        with open(self.metadata_file, "w", encoding="utf-8") as f:
            json.dump(self.registry, f, indent=2, default=str)

    def register_model(
        self,
        model_name: str,
        pipeline_type: str,
        metrics: Dict[str, Any],
        model_path: str,
        config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Register a new model version in the registry.

        Args:
            model_name: Human-readable model name.
            pipeline_type: Pipeline identifier (tfidf_lr, tfidf_svm, bert_lr).
            metrics: Evaluation metrics dictionary.
            model_path: Path to saved model artifact.
            config: Training configuration used.

        Returns:
            Model metadata entry dictionary.
        """
        version = self.registry["latest_version"] + 1
        model_hash = self._compute_hash(model_path)

        entry = {
            "version": version,
            "model_name": model_name,
            "pipeline_type": pipeline_type,
            "metrics": metrics,
            "model_path": str(model_path),
            "model_hash": model_hash,
            "config": config or {},
            "registered_at": datetime.now(timezone.utc).isoformat(),
            "status": "active",
        }

        self.registry["models"].append(entry)
        self.registry["latest_version"] = version
        self._save_registry()
        return entry

    def get_latest(self, pipeline_type: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Get the latest registered model, optionally filtered by pipeline type."""
        models = self.registry["models"]
        if pipeline_type:
            models = [m for m in models if m["pipeline_type"] == pipeline_type]
        if not models:
            return None
        return max(models, key=lambda m: m["version"])

    def list_models(self) -> list:
        """List all registered models."""
        return self.registry["models"]

    @staticmethod
    def _compute_hash(filepath: str) -> str:
        """Compute MD5 hash of a file or directory for integrity verification."""
        filepath = Path(filepath)
        if not filepath.exists():
            return "file_not_found"
        hasher = hashlib.md5()
        if filepath.is_dir():
            # Hash all files in directory sorted by name for determinism
            for f in sorted(filepath.rglob("*")):
                if f.is_file():
                    with open(f, "rb") as fh:
                        for chunk in iter(lambda: fh.read(8192), b""):
                            hasher.update(chunk)
        else:
            with open(filepath, "rb") as f:
                for chunk in iter(lambda: f.read(8192), b""):
                    hasher.update(chunk)
        return hasher.hexdigest()


def get_model_size_mb(model_path: str) -> float:
    """Get the file size of a saved model in megabytes."""
    path = Path(model_path)
    if path.is_file():
        return path.stat().st_size / (1024 * 1024)
    elif path.is_dir():
        total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        return total / (1024 * 1024)
    return 0.0


def ensure_directories(*dirs: str) -> None:
    """Create directories if they don't exist."""
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


def truncate_text(text: str, max_length: int = 512) -> str:
    """Truncate text to maximum length for security."""
    if len(text) > max_length:
        return text[:max_length]
    return text
