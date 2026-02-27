"""
services/llm/base.py

Common interface for all LLM provider clients.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class LLMError(Exception):
    """Raised by LLMClient implementations for any provider-side failure.

    Wraps provider-specific exceptions (auth errors, rate limits, network
    failures, etc.) into a single type so callers remain provider-agnostic.
    """


class LLMClient(ABC):
    """Abstract base for provider-specific LLM clients.

    Lifecycle
    ---------
    1. Instantiate a concrete subclass (or use the factory).
    2. Call :meth:`generate` as many times as needed.

    Implementations must translate *system* and *prompt* into the correct
    API call for their provider and return the raw text response.
    """

    @abstractmethod
    def generate(self, prompt: str, system: str = "") -> str:
        """Send a completion request and return the text response.

        Parameters
        ----------
        prompt:
            The user-facing content (control details, policy excerpts, etc.).
        system:
            Optional system-level instruction passed to the model. Providers
            that support a dedicated system role (Anthropic, OpenAI) use it
            natively; others may prepend it to *prompt*.

        Returns
        -------
        str
            Raw text response from the model, stripped of leading/trailing
            whitespace.

        Raises
        ------
        LLMError
            On any provider-side failure: auth, rate limit, network, timeout,
            or unexpected API error.
        """
        ...
