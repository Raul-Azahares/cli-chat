from __future__ import annotations

from ..config import Settings
from .anthropic_provider import AnthropicProvider
from .base import LLMProvider
from .huggingface_provider import HuggingFaceProvider
from .openai_provider import OpenAIProvider


def build_provider(settings: Settings) -> LLMProvider:
    provider = (settings.provider or "openai").strip().lower()

    if provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("Missing OPENAI_API_KEY in the environment.")
        return OpenAIProvider(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            base_url=settings.openai_base_url,
        )

    if provider == "anthropic":
        if not settings.anthropic_api_key:
            raise ValueError("Missing ANTHROPIC_API_KEY in the environment.")
        return AnthropicProvider(
            api_key=settings.anthropic_api_key,
            model=settings.anthropic_model,
        )

    if provider in ("huggingface", "hf"):
        return HuggingFaceProvider(
            model=settings.hf_model,
            token=settings.hf_token,
            base_url=settings.hf_base_url,
        )

    raise ValueError(
        f"Invalid PROVIDER: {settings.provider!r}. Use 'openai', 'anthropic', or 'huggingface'."
    )

