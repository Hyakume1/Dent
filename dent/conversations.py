"""Saved chats. Each conversation is one JSON file in the Dent config folder, next to settings.json.

A conversation keeps the messages sent to the model (including agent tool steps), the
model it was using, the agent's folders, and a title taken from the first message.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path

from .settings import CONFIG_PATH

TITLE_CHARS = 60


def chats_dir(base: Path | None = None) -> Path:
    return (base or CONFIG_PATH.parent) / "chats"


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def title_from(text: str) -> str:
    one_line = " ".join(text.split())
    return one_line[:TITLE_CHARS] + ("..." if len(one_line) > TITLE_CHARS else "")


def save(conversation: dict, base: Path | None = None) -> Path:
    """Write the conversation. `updated` is set to now. Returns the file path."""
    folder = chats_dir(base)
    folder.mkdir(parents=True, exist_ok=True)
    conversation = dict(conversation, updated=datetime.now().isoformat(timespec="seconds"))
    path = folder / f"{conversation['id']}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(conversation, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return path


def load(conversation_id: str, base: Path | None = None) -> dict | None:
    try:
        return json.loads((chats_dir(base) / f"{conversation_id}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def list_all(base: Path | None = None) -> list[dict]:
    """Every readable conversation, newest first. Damaged files are skipped."""
    found = []
    folder = chats_dir(base)
    if not folder.is_dir():
        return found
    for path in folder.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and data.get("id"):
            found.append(data)
    return sorted(found, key=lambda c: c.get("updated", ""), reverse=True)


def delete(conversation_id: str, base: Path | None = None) -> bool:
    path = chats_dir(base) / f"{conversation_id}.json"
    try:
        path.unlink()
        return True
    except OSError:
        return False


def visible_messages(history: list[dict]) -> list[dict]:
    """The user and model messages a person should see, without system prompts or tool steps."""
    return [m for m in history if m.get("role") in ("user", "assistant") and m.get("content")]
