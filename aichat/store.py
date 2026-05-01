from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

from .types import Message


def sessions_dir(project_root: Path) -> Path:
    d = project_root / ".sessions"
    d.mkdir(parents=True, exist_ok=True)
    return d


def session_path(project_root: Path, session: str) -> Path:
    safe = "".join(ch for ch in session if ch.isalnum() or ch in ("-", "_")).strip()
    if not safe:
        safe = "default"
    return sessions_dir(project_root) / f"{safe}.json"


def load_session(project_root: Path, session: str) -> list[Message]:
    p = session_path(project_root, session)
    if not p.exists():
        return []
    data = json.loads(p.read_text(encoding="utf-8"))
    msgs: list[Message] = []
    for item in data.get("messages", []):
        role = item.get("role")
        content = item.get("content", "")
        if role in ("system", "user", "assistant") and isinstance(content, str):
            msgs.append(Message(role=role, content=content))
    return msgs


def save_session(project_root: Path, session: str, messages: Iterable[Message]) -> Path:
    p = session_path(project_root, session)
    payload = {"messages": [asdict(m) for m in messages]}
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return p

