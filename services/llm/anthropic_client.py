"""
services/llm/anthropic_client.py

Anthropic (Claude) implementation of LLMClient.
"""

from __future__ import annotations

import anthropic

from services.llm.base import LLMClient, LLMError


class AnthropicClient(LLMClient):
    """LLMClient backed by the Anthropic Messages API.

    Parameters
    ----------
    api_key: Anthropic API key (``sk-ant-...``).
    model:   Claude model ID, e.g. ``"claude-sonnet-4-6"``.
    """

    def __init__(self, api_key: str, model: str) -> None:
        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model

    def generate(self, prompt: str, system: str = "") -> str:
        try:
            kwargs: dict = {
                "model": self._model,
                "max_tokens": 1024,
                "messages": [{"role": "user", "content": prompt}],
            }
            if system:
                kwargs["system"] = system

            response = self._client.messages.create(**kwargs)
            return response.content[0].text.strip()

        except anthropic.AuthenticationError:
            raise LLMError("Authentication failed — check your Anthropic API key.")
        except anthropic.PermissionDeniedError:
            raise LLMError("Permission denied — insufficient credits or scope.")
        except anthropic.RateLimitError:
            raise LLMError("Anthropic rate limit or credit balance exceeded.")
        except anthropic.APITimeoutError:
            raise LLMError("Anthropic request timed out.")
        except anthropic.APIConnectionError as exc:
            raise LLMError(f"Anthropic network error: {exc}") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Anthropic API error {exc.status_code}: {exc.message}") from exc
