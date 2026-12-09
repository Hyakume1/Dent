"""Agent mode: the chat model can read and change files and run commands in one folder.

Reading is allowed. Writing files and running commands need the user's approval,
either once or for the rest of the session. Every path must stay inside the
workspace folder. The model is given the tools below through llama-server's
OpenAI-compatible API, and this module runs the calls it asks for.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from collections.abc import Callable
from pathlib import Path

from .imagegen import SHAPES

MAX_STEPS = 12                 # tool rounds per message before the agent stops and reports
MAX_RESULT_CHARS = 4000        # tool output sent back to the model; keeps the 4k context usable
MAX_READ_BYTES = 200_000
COMMAND_TIMEOUT = 120
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv"}

SYSTEM_PROMPT = (
    "You are an agent working in the folder {workspace}. Use the tools to look at and change "
    "files, and to run commands. Read a file before you change it. Make small, exact edits. "
    "Some actions need the user's approval; if one is refused, say so and carry on without it. "
    "Use relative paths such as 'notes.txt', never absolute paths. When the task is done, stop calling "
    "tools and reply with a short summary of what you did."
)

TOOLS = [
    {"type": "function", "function": {
        "name": "list_files",
        "description": "List files and folders in a folder of the workspace.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Folder, relative to the workspace. Use '.' for the top."}},
            "required": []}}},
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Read a text file in the workspace.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "search_text",
        "description": "Find lines matching a regular expression in the workspace's text files.",
        "parameters": {"type": "object", "properties": {
            "pattern": {"type": "string"},
            "path": {"type": "string", "description": "Folder to search. Default '.'."}},
            "required": ["pattern"]}}},
    {"type": "function", "function": {
        "name": "write_file",
        "description": "Create a file or replace its whole content. Needs the user's approval.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "edit_file",
        "description": "Replace one exact piece of text in a file. The old text must appear exactly once. "
                       "Needs the user's approval.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
            "required": ["path", "old", "new"]}}},
    {"type": "function", "function": {
        "name": "run_command",
        "description": "Run a shell command in the workspace folder and return its output. "
                       "Needs the user's approval.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string"}}, "required": ["command"]}}},
]

# Offered only when the configuration has an image model (see run_agent_turn).
IMAGE_TOOL = {"type": "function", "function": {
    "name": "make_image",
    "description": "Make a picture with the image model and save it in the workspace as a .png. Give "
                   "'reference' to start from an existing image in the workspace. With most models a small "
                   "strength keeps it close and a large one changes it more. With editing models (FLUX Kontext, "
                   "FLUX.2 klein) the reference is edited as a whole and strength is ignored. You cannot see the "
                   "reference, so describe its style and what to change in the prompt. Needs the user's approval.",
    "parameters": {"type": "object", "properties": {
        "prompt": {"type": "string", "description": "What to draw, and the style in words."},
        "file": {"type": "string", "description": "Where to save it, relative to the workspace, e.g. 'images/castle.png'."},
        "reference": {"type": "string", "description": "An image in the workspace to start from. Optional."},
        "strength": {"type": "number", "description": "0.2 keeps the reference almost as it is, 0.9 changes most of it. Default 0.6."},
        "shape": {"type": "string", "enum": list(SHAPES), "description": "Default square."}},
        "required": ["prompt", "file"]}}}

# How each tool is treated: "read" runs freely, "write" and "run" need approval.
# "image" also needs approval: it loads the image model and takes the GPU for a while.
KIND = {
    "list_files": "read", "read_file": "read", "search_text": "read",
    "write_file": "write", "edit_file": "write", "run_command": "run", "make_image": "image",
}


class ToolError(Exception):
    """A tool could not do what it was asked. The message goes back to the model."""


def _roots(workspace) -> list[Path]:
    """The folders the agent may use. The first is the main one; relative paths start there."""
    roots = list(workspace) if isinstance(workspace, (list, tuple)) else [workspace]
    return [Path(r) for r in roots]


def inside(workspace, relative: str) -> Path:
    """The absolute path for `relative`, or ToolError if it is outside every workspace folder."""
    roots = _roots(workspace)
    relative = relative or "."
    if Path(relative).is_absolute():
        target = Path(relative).resolve()
    else:
        target = (roots[0] / relative).resolve()
    for root in roots:
        resolved = root.resolve()
        if target == resolved or resolved in target.parents:
            return target
    raise ToolError(f"{relative} is outside the workspace folder. Use a path relative to it, such as 'notes.txt'.")


def _shown(path: Path, roots: list[Path]) -> str:
    for root in roots:
        try:
            return str(path.relative_to(root.resolve()))
        except ValueError:
            continue
    return str(path)


def describe(name: str, args: dict) -> str:
    """One line for the approval prompt and the transcript."""
    if name == "run_command":
        return f"run: {args.get('command', '')}"
    if name == "write_file":
        return f"write {args.get('path', '')} ({len(args.get('content', ''))} characters)"
    if name == "edit_file":
        return f"edit {args.get('path', '')}: replace {len(args.get('old', ''))} characters"
    if name == "make_image":
        ref = f" from {args['reference']}" if args.get("reference") else ""
        return f"make image {args.get('file', '')}{ref}: {args.get('prompt', '')}"
    return f"{name} {args.get('path', args.get('pattern', ''))}".strip()


def _clip(text: str, limit: int = MAX_RESULT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... ({len(text) - limit} more characters cut)"


def execute(name: str, args: dict, workspace) -> str:
    """Run one tool and return the text the model will read. Raises ToolError on a problem."""
    roots = _roots(workspace)
    if name == "list_files":
        folder = inside(roots, args.get("path") or ".")
        if not folder.is_dir():
            raise ToolError(f"{args.get('path')} is not a folder.")
        entries = sorted(folder.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        lines = [(p.name + "/" if p.is_dir() else p.name) for p in entries[:300]]
        return "\n".join(lines) or "(empty folder)"

    if name == "read_file":
        path = inside(roots, args.get("path", ""))
        if not path.is_file():
            raise ToolError(f"{args.get('path')} is not a file.")
        if path.stat().st_size > MAX_READ_BYTES:
            raise ToolError(f"{args.get('path')} is too large to read here ({path.stat().st_size} bytes).")
        return _clip(path.read_text(encoding="utf-8", errors="replace"))

    if name == "search_text":
        try:
            regex = re.compile(args.get("pattern", ""))
        except re.error as e:
            raise ToolError(f"bad pattern: {e}")
        folder = inside(roots, args.get("path") or ".")
        hits = []
        for file in _text_files(folder):
            try:
                lines = file.read_text(encoding="utf-8").splitlines()
            except (UnicodeDecodeError, OSError):
                continue
            for number, line in enumerate(lines, start=1):
                if regex.search(line):
                    hits.append(f"{_shown(file, roots)}:{number}: {line.strip()[:200]}")
                    if len(hits) >= 200:
                        return _clip("\n".join(hits)) + "\n(stopped at 200 matches)"
        return _clip("\n".join(hits)) or "no matches"

    if name == "write_file":
        path = inside(roots, args.get("path", ""))
        path.parent.mkdir(parents=True, exist_ok=True)
        content = args.get("content", "")
        path.write_text(content, encoding="utf-8")
        return f"wrote {args.get('path')} ({len(content)} characters)"

    if name == "edit_file":
        path = inside(roots, args.get("path", ""))
        if not path.is_file():
            raise ToolError(f"{args.get('path')} is not a file. Use write_file to create it.")
        text = path.read_text(encoding="utf-8")
        old = args.get("old", "")
        count = text.count(old) if old else 0
        if count != 1:
            raise ToolError(f"the old text was found {count} times in {args.get('path')}; it must be exactly once.")
        path.write_text(text.replace(old, args.get("new", ""), 1), encoding="utf-8")
        return f"edited {args.get('path')}"

    if name == "run_command":
        command = args.get("command", "").strip()
        if not command:
            raise ToolError("no command given.")
        try:
            done = subprocess.run(command, shell=True, cwd=roots[0].resolve(), capture_output=True,
                                  text=True, timeout=COMMAND_TIMEOUT)
        except subprocess.TimeoutExpired:
            return f"command stopped after {COMMAND_TIMEOUT} seconds"
        output = (done.stdout + done.stderr).strip() or "(no output)"
        return f"exit code {done.returncode}\n" + _clip(output)

    raise ToolError(f"unknown tool {name}")


def _text_files(folder: Path):
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
        for name in files:
            if not name.startswith("."):
                yield Path(root) / name


class Permissions:
    """What the user has allowed for the session, plus the record /undo needs."""

    def __init__(self) -> None:
        self.allowed_for_session: set[str] = set()
        self.plan_mode = False                      # read only: describe changes, make none
        self.changes: list[tuple[Path, str | None]] = []   # (file, content before) for each change

    def reset(self) -> None:
        self.allowed_for_session = set()


def undo_last(permissions: Permissions) -> str:
    """Put back the file the agent last changed. Commands are not recorded, so they cannot be undone."""
    if not permissions.changes:
        return "Nothing to undo."
    path, before = permissions.changes.pop()
    if before is None:
        if path.exists():
            path.unlink()
        return f"Undid: removed {path.name}, which the agent had created."
    path.write_text(before, encoding="utf-8")
    return f"Undid: restored {path.name}."


Ask = Callable[[str, str], str]   # (kind, description) -> "once", "session" or "deny"


def run_agent_turn(server, messages: list[dict], workspace, ask: Ask,
                   emit: Callable[[str], None], permissions: Permissions,
                   cancelled: Callable[[], bool] = lambda: False,
                   max_steps: int = MAX_STEPS,
                   image_maker: Callable[[dict, list[Path]], str] | None = None) -> str:
    """Let the model work until it answers in text. `messages` is updated in place.

    `emit` receives one line per action and the final text. Returns the final text,
    or a note if the agent stopped early. `image_maker(args, roots)` makes the picture for
    the make_image tool; without it that tool is not offered.
    """
    tools = TOOLS + [IMAGE_TOOL] if image_maker is not None else TOOLS
    for _ in range(max_steps):
        if cancelled():
            return "(stopped)"
        message = server.complete(messages, tools)
        messages.append(_as_history(message))
        calls = message.get("tool_calls") or []
        if not calls:
            return (message.get("content") or "").strip() or "(no reply)"
        for call in calls:
            if cancelled():
                return "(stopped)"
            fn = call.get("function", {})
            name = fn.get("name", "")
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            result = _run_one(name, args, _roots(workspace), ask, emit, permissions, image_maker)
            messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": result})
    emit(f"Stopped after {max_steps} steps. Ask me to continue if it's not finished.")
    return "(stopped after the step limit)"


def _run_one(name: str, args: dict, roots: list[Path], ask: Ask, emit, permissions: Permissions,
             image_maker=None) -> str:
    if name not in KIND or (name == "make_image" and image_maker is None):
        return f"error: unknown tool {name}"
    kind = KIND[name]
    summary = describe(name, args)
    if kind != "read" and permissions.plan_mode:
        emit(f"Plan mode, not run: {summary}")
        return ("Plan mode is on, so nothing was changed or run. Describe what you would do instead, "
                "in a short numbered plan.")
    if kind != "read" and kind not in permissions.allowed_for_session:
        choice = ask(kind, summary)
        if choice == "session":
            permissions.allowed_for_session.add(kind)
        elif choice != "once":
            emit(f"Refused: {summary}")
            return "The user refused this action. Do not retry it; carry on without it."
    before = None
    target = None
    if name in ("write_file", "edit_file"):
        try:
            target = inside(roots, args.get("path", ""))
            before = target.read_text(encoding="utf-8") if target.is_file() else None
        except (ToolError, OSError, UnicodeDecodeError):
            target = None
    try:
        result = image_maker(args, roots) if name == "make_image" else execute(name, args, roots)
    except ToolError as e:
        emit(f"Failed: {summary}: {e}")
        return f"error: {e}"
    except OSError as e:
        emit(f"Failed: {summary}: {e}")
        return f"error: {e}"
    if target is not None:
        permissions.changes.append((target, before))
    emit(f"Done: {summary}")
    return _clip(result)


def _as_history(message: dict) -> dict:
    """Keep only the fields the server needs to continue the conversation."""
    item = {"role": "assistant", "content": message.get("content") or ""}
    if message.get("tool_calls"):
        item["tool_calls"] = message["tool_calls"]
    return item
