import http.server
import threading
from dataclasses import dataclass

import pytest

from dent import download
from dent.catalog import ModelFile

PAYLOAD = bytes(range(256)) * 4096  # 1 MiB of known bytes


class RangeHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        start = 0
        header = self.headers.get("Range")
        if header and header.startswith("bytes="):
            start = int(header.split("=")[1].rstrip("-"))
        body = PAYLOAD[start:]
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def server():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@dataclass(frozen=True)
class LocalFile(ModelFile):
    base: str = ""

    @property
    def url(self) -> str:
        return f"{self.base}/{self.filename}"


def _file(base: str, size: int = len(PAYLOAD)) -> LocalFile:
    return LocalFile("local/test", "model.gguf", size, base=base)


def test_fresh_download_writes_the_whole_file(tmp_path, server):
    dest = tmp_path / "chat" / "model.gguf"
    progress = []
    download.fetch(_file(server), dest, lambda d, t: progress.append((d, t)), lambda: False)
    assert dest.read_bytes() == PAYLOAD
    assert not dest.with_name("model.gguf.part").exists()
    assert progress[-1] == (len(PAYLOAD), len(PAYLOAD))


def test_partial_download_resumes(tmp_path, server):
    dest = tmp_path / "model.gguf"
    part = dest.with_name("model.gguf.part")
    part.write_bytes(PAYLOAD[:100_000])
    download.fetch(_file(server), dest, lambda d, t: None, lambda: False)
    assert dest.read_bytes() == PAYLOAD


def test_existing_complete_file_is_not_downloaded_again(tmp_path):
    dest = tmp_path / "model.gguf"
    dest.write_bytes(PAYLOAD)
    # Base URL is unreachable on purpose: a download attempt would fail the test.
    download.fetch(_file("http://127.0.0.1:1"), dest, lambda d, t: None, lambda: False)
    assert dest.read_bytes() == PAYLOAD


def test_size_mismatch_is_reported_not_marked_done(tmp_path, server):
    dest = tmp_path / "model.gguf"
    with pytest.raises(OSError):
        download.fetch(_file(server, size=len(PAYLOAD) * 2), dest, lambda d, t: None, lambda: False)
    assert not dest.exists()


def test_cancel_stops_early_and_keeps_part_file(tmp_path, server):
    dest = tmp_path / "model.gguf"
    calls = {"n": 0}

    def cancelled():
        calls["n"] += 1
        return calls["n"] > 1

    download.fetch(_file(server), dest, lambda d, t: None, cancelled)
    assert not dest.exists()
    assert dest.with_name("model.gguf.part").exists()
