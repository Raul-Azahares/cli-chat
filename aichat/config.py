from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os


@dataclass(frozen=True)
class Settings:
    provider: str = "openai"
    debug: bool = False

    openai_api_key: str | None = None
    openai_model: str = "gpt-4.1-mini"
    openai_base_url: str | None = None

    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-3-5-sonnet-latest"

    hf_model: str = "meta-llama/Meta-Llama-3-8B-Instruct"
    hf_token: str | None = None
    hf_base_url: str | None = None

    system_prompt: str = "Eres un asistente útil, conciso y honesto. Responde en español."


def load_settings() -> Settings:
    load_dotenv_file(Path.cwd() / ".env")

    def env_bool(name: str, default: str = "0") -> bool:
        return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "y", "on")

    return Settings(
        provider=os.getenv("PROVIDER", "openai"),
        debug=env_bool("AICHAT_DEBUG") or env_bool("DEBUG"),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        openai_base_url=os.getenv("OPENAI_BASE_URL"),
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
        anthropic_model=os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest"),
        hf_model=os.getenv("HF_MODEL", "meta-llama/Meta-Llama-3-8B-Instruct"),
        hf_token=os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN"),
        hf_base_url=os.getenv("HF_BASE_URL"),
        system_prompt=os.getenv(
            "SYSTEM_PROMPT",
            "Eres un asistente útil, conciso y honesto. Responde en español.",
        ),
    )


def load_dotenv_file(path: Path) -> None:
    """Load a minimal `.env` file (KEY=VALUE) into `os.environ`.

    - Ignores empty lines and comments (#...)
    - Does not override variables already defined in the process environment
    - If a key appears multiple times in the file, the last one wins (typical dotenv behavior)
    - Supports single- or double-quoted values
    """
    if not path.exists():
        return

    file_keys: set[str] = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue

        # If the key already exists in the real environment (not from this .env), do not override.
        if key in os.environ and key not in file_keys:
            continue

        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]

        os.environ[key] = value
        file_keys.add(key)

