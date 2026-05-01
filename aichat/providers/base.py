from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable, Iterator

from ..types import Message


class LLMProvider(ABC):
    @abstractmethod
    def stream_chat(self, messages: list[Message]) -> Iterator[str]:
        """Yield streamed text chunks."""

    @abstractmethod
    def chat(self, messages: list[Message]) -> str:
        """Return the full model response (non-streaming)."""


def iter_to_text(chunks: Iterable[str]) -> str:
    return "".join(chunks)

