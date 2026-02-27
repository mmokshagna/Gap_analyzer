"""
services/llm/factory.py

Provider registry and client factory.
"""

from __future__ import annotations

from services.llm.anthropic_client import AnthropicClient
from services.llm.base import LLMClient
from services.llm.openai_client import OpenAIClient

# ── Provider model menus (used by the Streamlit sidebar) ─────────────────────

ANTHROPIC_MODELS: list[str] = [
    "claude-sonnet-4-6",
    "claude-haiku-4-5-20251001",
    "claude-opus-4-6",
]

OPENAI_MODELS: list[str] = [
    "gpt-4o-mini",
    "gpt-4.1-mini",
    "gpt-4.1",
]

PROVIDERS: list[str] = ["Anthropic", "OpenAI"]


# ── Factory ───────────────────────────────────────────────────────────────────


def get_llm_client(provider: str, api_key: str, model: str) -> LLMClient:
    """Instantiate and return the correct :class:`LLMClient` for *provider*.

    Parameters
    ----------
    provider: ``"Anthropic"`` or ``"OpenAI"``.
    api_key:  Provider-specific API key.
    model:    Model ID (must be valid for the chosen provider).

    Raises
    ------
    ValueError
        If *provider* is not recognised.
    """
    if provider == "Anthropic":
        return AnthropicClient(api_key=api_key, model=model)
    if provider == "OpenAI":
        return OpenAIClient(api_key=api_key, model=model)
    raise ValueError(f"Unknown provider {provider!r}. Choose from: {PROVIDERS}")
