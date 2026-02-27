"""
services/llm/openai_client.py

OpenAI (GPT) implementation of LLMClient.
"""

from __future__ import annotations

from openai import OpenAI
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    PermissionDeniedError,
    RateLimitError,
)

from services.llm.base import LLMClient, LLMError


class OpenAIClient(LLMClient):
    """LLMClient backed by the OpenAI Chat Completions API.

    Parameters
    ----------
    api_key: OpenAI API key (``sk-...``).
    model:   OpenAI model ID, e.g. ``"gpt-4o-mini"``.
    """

    def __init__(self, api_key: str, model: str) -> None:
        self._client = OpenAI(api_key=api_key)
        self._model = model

    def generate(self, prompt: str, system: str = "") -> str:
        try:
            messages: list = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})

            response = self._client.chat.completions.create(
                model=self._model,
                max_tokens=1024,
                messages=messages,
            )
            return (response.choices[0].message.content or "").strip()

        except AuthenticationError:
            raise LLMError("Authentication failed — check your OpenAI API key.")
        except PermissionDeniedError:
            raise LLMError("Permission denied — insufficient OpenAI quota or scope.")
        except RateLimitError:
            raise LLMError("OpenAI rate limit or quota exceeded.")
        except APITimeoutError:
            raise LLMError("OpenAI request timed out.")
        except APIConnectionError as exc:
            raise LLMError(f"OpenAI network error: {exc}") from exc
        except APIStatusError as exc:
            raise LLMError(f"OpenAI API error {exc.status_code}: {exc.message}") from exc
