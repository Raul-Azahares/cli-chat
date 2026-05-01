from __future__ import annotations

from typing import Iterator

from ..types import Message
from .base import LLMProvider, iter_to_text


class OpenAIProvider(LLMProvider):
    def __init__(self, api_key: str, model: str, base_url: str | None = None):
        try:
            from openai import OpenAI  # type: ignore
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                "OpenAI SDK is not installed. Install with: pip install openai"
            ) from e

        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self._model = model

    def stream_chat(self, messages: list[Message]) -> Iterator[str]:
        stream = self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": m.role, "content": m.content} for m in messages],
            stream=True,
        )
        for event in stream:
            delta = event.choices[0].delta
            if delta and delta.content:
                yield delta.content

    def chat(self, messages: list[Message]) -> str:
        return iter_to_text(self.stream_chat(messages))

