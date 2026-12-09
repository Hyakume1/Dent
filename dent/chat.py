"""Chat with a local model through llama.cpp's llama-server.

Dent starts llama-server on this machine, on 127.0.0.1 and a free port, with one
chat model loaded. It then talks to that server's OpenAI-compatible API and
streams the reply. The server is stopped when Dent closes or the model changes.
"""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path

CONTEXT_TOKENS = 4096
STARTUP_SECONDS = 600       # big models can take minutes to load from disk
BUILD_PATTERNS = ("llama.cpp/build*/bin/llama-server",)


class ChatError(RuntimeError):
    pass


def find_llama_server(configured: str | None = None, home: Path | None = None) -> Path | None:
    """Same search order as llama-bench: the configured path, then PATH, then llama.cpp build folders."""
    if configured:
        path = Path(configured).expanduser()
        if path.is_file():
            return path
    found = shutil.which("llama-server")
    if found:
        return Path(found)
    base = home or Path.home()
    for pattern in BUILD_PATTERNS:
        for candidate in sorted(base.glob(pattern), reverse=True):
            if candidate.is_file():
                return candidate
    return None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class ChatServer:
    """One llama-server process holding one model."""

    def __init__(self, binary: Path, model_file: Path) -> None:
        self.binary = binary
        self.model_file = model_file
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        # The log goes to a file: llama-server writes a lot, and an unread pipe would stall it.
        self._log = tempfile.TemporaryFile()
        self._proc = subprocess.Popen(
            [str(binary), "-m", str(model_file), "--host", "127.0.0.1", "--port", str(self.port),
             "-c", str(CONTEXT_TOKENS)],
            stdout=self._log, stderr=subprocess.STDOUT,
        )

    def _last_log_line(self) -> str:
        self._log.seek(0)
        lines = self._log.read().decode("utf-8", "replace").strip().splitlines()
        return lines[-1] if lines else "no output"

    def wait_until_ready(self, cancelled=lambda: False) -> None:
        deadline = time.monotonic() + STARTUP_SECONDS
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise ChatError(f"llama-server stopped while loading: {self._last_log_line()}")
            if cancelled():
                raise ChatError("cancelled")
            try:
                with urllib.request.urlopen(f"{self.url}/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(0.5)
        raise ChatError("the model did not finish loading in time")

    def stream_reply(self, messages: list[dict], max_tokens: int = 1024,
                     cancelled=lambda: False) -> Iterator[str]:
        # Qwen3-style models think before answering; turn that off so the reply is the answer.
        body = json.dumps({
            "messages": messages, "stream": True, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }).encode()
        req = urllib.request.Request(
            f"{self.url}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                for raw in resp:
                    if cancelled():
                        return  # leaving the with-block closes the connection; the server stops generating
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data: "):
                        continue
                    payload = line[len("data: "):]
                    if payload == "[DONE]":
                        return
                    delta = json.loads(payload)["choices"][0].get("delta", {}).get("content")
                    if delta:
                        yield delta
        except (urllib.error.URLError, OSError, KeyError, ValueError) as e:
            raise ChatError(f"lost connection to the model: {e}") from e

    def complete(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        """One reply without streaming. Returns the message: content and any tool_calls."""
        body = {
            "messages": messages, "stream": False, "max_tokens": 1024,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if tools:
            body["tools"] = tools
        req = urllib.request.Request(
            f"{self.url}/v1/chat/completions", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                data = json.loads(resp.read().decode("utf-8", "replace"))
            return data["choices"][0]["message"]
        except (urllib.error.URLError, OSError, KeyError, IndexError, ValueError) as e:
            raise ChatError(f"lost connection to the model: {e}") from e

    def stop(self) -> None:
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._log.close()


def chat_file(ref: str, model_dir: Path) -> Path:
    """Where a chat model's .gguf lives: the downloaded catalog file, or the path the user gave."""
    from .download import destination
    from .refs import catalog_files, kind_of, location_of

    if kind_of(ref) == "path":
        return Path(location_of(ref)).expanduser()
    file = catalog_files(ref, model_dir, image=False)[0].file
    return destination(model_dir, file, "chat")
