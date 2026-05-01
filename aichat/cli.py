from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import Settings, load_settings
from .providers.factory import build_provider
from .store import load_session, save_session
from .types import Message


def project_root() -> Path:
    # This file is `aichat/cli.py`; the project root is two levels above it.
    return Path(__file__).resolve().parents[1]


def print_llm_debug(settings: Settings, where: str) -> None:
    """Print which provider/model will be used for the next LLM call (stderr, optional)."""
    if not settings.debug:
        return

    p = (settings.provider or "").strip().lower()
    if p in ("huggingface", "hf"):
        model = settings.hf_model
        base = settings.hf_base_url or "(default HF inference endpoint)"
        print(f"[debug:{where}] provider=huggingface model={model} base_url={base}", file=sys.stderr)
        return
    if p == "openai":
        model = settings.openai_model
        base = settings.openai_base_url or "(default OpenAI endpoint)"
        print(f"[debug:{where}] provider=openai model={model} base_url={base}", file=sys.stderr)
        return
    if p == "anthropic":
        model = settings.anthropic_model
        print(f"[debug:{where}] provider=anthropic model={model}", file=sys.stderr)
        return

    print(f"[debug:{where}] provider={settings.provider!r}", file=sys.stderr)


def cmd_ask(args: argparse.Namespace) -> int:
    """Ask a single question and print the streamed response."""
    settings = load_settings()
    provider = build_provider(settings)
    messages = [
        Message(role="system", content=settings.system_prompt),
        Message(role="user", content=args.text),
    ]

    print_llm_debug(settings, "ask:before_stream")
    for ch in provider.stream_chat(messages):
        print(ch, end="", flush=True)
    print()
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    """Interactive chat with streaming and per-session persistence."""
    settings = load_settings()
    provider = build_provider(settings)
    root = project_root()

    history = load_session(root, args.session)
    if not history or history[0].role != "system":
        history = [Message(role="system", content=settings.system_prompt)]

    print(f"Sesión: {args.session}")
    print("Comandos: /reset, /save, /exit")

    while True:
        try:
            user_text = input("\nTú> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSaliendo...")
            break

        if not user_text:
            continue
        if user_text == "/exit":
            break
        if user_text == "/reset":
            history = [Message(role="system", content=settings.system_prompt)]
            print("Sesión reiniciada.")
            continue
        if user_text == "/save":
            p = save_session(root, args.session, history)
            print(f"Guardado en {p}")
            continue

        history.append(Message(role="user", content=user_text))
        print("\nAI> ", end="", flush=True)
        out = ""
        print_llm_debug(settings, "chat:before_stream")
        for ch in provider.stream_chat(history):
            out += ch
            print(ch, end="", flush=True)
        print()
        history.append(Message(role="assistant", content=out))

    p = save_session(root, args.session, history)
    print(f"\nSesión guardada en {p}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    """Export a session to a JSON file."""
    root = project_root()
    msgs = load_session(root, args.session)
    if not msgs:
        print("No existe la sesión o está vacía.", flush=True)
        return 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"messages": [m.__dict__ for m in msgs]}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Exportado a {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="aichat", description="Terminal chatbot with streaming and sessions.")
    sub = p.add_subparsers(dest="cmd", required=True)

    ask = sub.add_parser("ask", help="Ask a single question")
    ask.add_argument("text", help="Text to send to the model")
    ask.set_defaults(func=cmd_ask)

    chat = sub.add_parser("chat", help="Interactive chat")
    chat.add_argument("--session", default="default", help="Session name")
    chat.set_defaults(func=cmd_chat)

    exp = sub.add_parser("export", help="Export a session to JSON")
    exp.add_argument("--session", default="default", help="Session name")
    exp.add_argument("--out", required=True, help="Output path (e.g. demo.json)")
    exp.set_defaults(func=cmd_export)

    return p


def app() -> None:
    parser = build_parser()
    args = parser.parse_args()
    raise SystemExit(args.func(args))

