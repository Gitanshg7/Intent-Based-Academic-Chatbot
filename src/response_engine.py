# =============================================================================
# response_engine.py - Response Mapping & Template Engine
# =============================================================================
"""
Loads response templates from JSON, selects randomized variants per intent,
fills slot placeholders, and handles unknown intents with fallback responses.
"""

import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.logger import get_logger

logger = get_logger(__name__)


class ResponseEngine:
    """
    Manages response generation for predicted intents.

    Features:
    - Multiple response variants per intent (randomized selection)
    - Template-based responses with slot placeholders
    - Configurable default slot values
    - Hot-reloadable response file (no model retraining needed)
    - Unknown intent fallback responses
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Args:
            config: Configuration dictionary with response settings.
        """
        response_config = config.get("response", {})
        self.responses_path = Path(response_config.get("responses_path", "responses/responses.json"))
        self.enable_slots = response_config.get("enable_slots", True)
        self.default_slots = response_config.get("default_slots", {})

        self.responses_data: Dict[str, Any] = {}
        self._load_responses()

    def _load_responses(self) -> None:
        """Load response data from JSON file."""
        if not self.responses_path.exists():
            logger.warning(f"Responses file not found: {self.responses_path}")
            self.responses_data = {}
            return

        with open(self.responses_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.responses_data = data.get("intents", {})
        logger.info(f"Loaded responses for {len(self.responses_data)} intents")

    def reload_responses(self) -> None:
        """Hot-reload responses from file without retraining the model."""
        self._load_responses()
        logger.info("Responses reloaded successfully")

    def get_response(
        self,
        intent: str,
        slots: Optional[Dict[str, str]] = None,
        use_template: bool = False,
    ) -> str:
        """
        Get a response for the given intent.

        Args:
            intent: Predicted intent label.
            slots: Custom slot values to fill in templates.
            use_template: If True, prefer template-based responses.

        Returns:
            Response text string.
        """
        intent_data = self.responses_data.get(intent)

        if not intent_data:
            # Fallback to unknown
            unknown_data = self.responses_data.get("unknown", {})
            responses = unknown_data.get("responses", [
                "I'm sorry, I didn't understand that. Could you please rephrase?"
            ])
            return random.choice(responses)

        # Choose between template or standard response
        if use_template and intent_data.get("templates"):
            response = random.choice(intent_data["templates"])
        elif intent_data.get("responses"):
            response = random.choice(intent_data["responses"])
        else:
            return f"Information about '{intent}' is currently being updated."

        # Fill slot placeholders
        if self.enable_slots:
            response = self._fill_slots(response, slots)

        return response

    def _fill_slots(self, response: str, custom_slots: Optional[Dict[str, str]] = None) -> str:
        """
        Replace slot placeholders in response text.

        Supports {key} format placeholders merged from default and custom slots.
        """
        # Merge slots: custom overrides defaults
        all_slots = {**self.default_slots}
        if custom_slots:
            all_slots.update(custom_slots)

        # Replace {key} patterns
        for key, value in all_slots.items():
            response = response.replace(f"{{{key}}}", str(value))

        return response

    def get_all_intents(self) -> List[str]:
        """Return list of all intent names that have response mappings."""
        return [k for k in self.responses_data.keys() if k != "unknown"]

    def get_response_variants(self, intent: str) -> List[str]:
        """Return all response variants for a given intent."""
        intent_data = self.responses_data.get(intent, {})
        return intent_data.get("responses", [])

    def add_response(self, intent: str, response: str) -> None:
        """Add a new response variant for an intent (runtime only, not persisted)."""
        if intent not in self.responses_data:
            self.responses_data[intent] = {"responses": [], "templates": []}
        self.responses_data[intent]["responses"].append(response)
        logger.info(f"Added response variant for intent '{intent}'")

    def save_responses(self) -> None:
        """Persist current responses to the JSON file."""
        data = {"intents": self.responses_data}
        with open(self.responses_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.info(f"Responses saved to {self.responses_path}")
