"""Base interfaces and error hierarchy for configurable DraftSage LLM providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from draftsage.llm.schemas import DraftRecommendationPayload, TokenUsage


class LLMProviderError(RuntimeError):
    """Base error for LLM provider failures."""


class QuotaExhaustedError(LLMProviderError):
    """Raised when a provider's token quota, rate limit, or soft budget is exhausted.

    Signals `LLMRouter` to immediately fail over to the next configured provider
    (e.g., Antigravity -> Gemini API) and place this provider into cooldown.
    """


class ProviderUnavailableError(LLMProviderError):
    """Raised when a provider is not installed, unauthenticated, or unreachable."""


@dataclass
class LLMCallResult:
    payload: DraftRecommendationPayload
    provider_id: str
    model_used: str
    usage: TokenUsage = field(default_factory=TokenUsage)


class LLMProvider(ABC):
    """Abstract base class for all DraftSage reasoning providers."""

    provider_id: str
    display_name: str
    quota_note: str = ""

    @abstractmethod
    async def check_availability(self) -> tuple[bool, str]:
        """Return (is_ready, status_message) without burning tokens."""

    @abstractmethod
    async def generate_recommendations(
        self,
        system_instruction: str,
        user_prompt: str,
        context: dict[str, Any],
    ) -> LLMCallResult:
        """Generate a validated `DraftRecommendationPayload`."""

    async def generate_structured_json(
        self,
        system_instruction: str,
        user_prompt: str,
        json_schema: dict[str, Any],
    ) -> tuple[dict[str, Any], str, str, TokenUsage]:
        """Generate an arbitrary schema-guided JSON object (e.g. background playstyle synthesis)."""
        raise ProviderUnavailableError(
            f"Provider '{self.provider_id}' does not support custom structured JSON generation."
        )

    async def aclose(self) -> None:
        """Optional hook to release pooled HTTP clients or temp files on shutdown."""
        return None


QUOTA_ERROR_MARKERS = (
    "resource_exhausted",
    "quota",
    "rate limit",
    "ratelimit",
    "429",
    "too many requests",
    "insufficient_quota",
    "usage limit",
    "credit",
    "budget",
    "exhausted",
)


def looks_like_quota_error(message: str) -> bool:
    low = message.lower()
    return any(marker in low for marker in QUOTA_ERROR_MARKERS)
