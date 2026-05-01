from __future__ import annotations

from typing import Iterator

from ..types import Message
from .base import LLMProvider, iter_to_text


class AnthropicProvider(LLMProvider):
    def __init__(self, api_key: str, model: str):
        try:
            from anthropic import Anthropic  # type: ignore
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                "Anthropic SDK is not installed. Install with: pip install anthropic"
            ) from e

        self._client = Anthropic(api_key=api_key)
        self._model = model

    def stream_chat(self, messages: list[Message]) -> Iterator[str]:
        system = ""
        rest: list[Message] = []
        for m in messages:
            if m.role == "system":
                system += (m.content + "\n")
            else:
                rest.append(m)

        with self._client.messages.stream(
            model=self._model,
            system=system.strip() or None,
            max_tokens=1024,
            messages=[{"role": m.role, "content": m.content} for m in rest],
        ) as stream:
            for text in stream.text_stream:
                if text:
                    yield text

    def chat(self, messages: list[Message]) -> str:
        return iter_to_text(self.stream_chat(messages))

