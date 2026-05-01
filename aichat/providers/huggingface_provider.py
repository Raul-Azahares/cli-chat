from __future__ import annotations

from typing import Iterator

from ..types import Message
from .base import LLMProvider, iter_to_text


class HuggingFaceProvider(LLMProvider):
    """Hugging Face inference via `InferenceClient`, with chat + streaming support."""

    def __init__(self, model: str, token: str | None = None, base_url: str | None = None):
        try:
            from huggingface_hub import InferenceClient  # type: ignore
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                "`huggingface_hub` is not installed. Install it with: pip install huggingface_hub"
            ) from e

        self._client = InferenceClient(model=model, api_key=token, base_url=base_url)
        self._model = model

    def stream_chat(self, messages: list[Message]) -> Iterator[str]:
        payload = [{"role": m.role, "content": m.content} for m in messages]
        stream = self._client.chat.completions.create(
            model=self._model,
            messages=payload,
            stream=True,
            max_tokens=1024,
        )
        for chunk in stream:
            choices = getattr(chunk, "choices", None) or []
            if not choices:
                # Some backends emit empty chunks (metadata, usage, end-of-stream signals).
                continue
            choice0 = choices[0]
            delta = getattr(choice0, "delta", None)
            text = getattr(delta, "content", None) if delta is not None else None
            if text:
                yield text

    def chat(self, messages: list[Message]) -> str:
        return iter_to_text(self.stream_chat(messages))
