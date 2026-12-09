"""Resumable file downloads from Hugging Face, with a progress callback.

A file is written to `<name>.part` and renamed only when complete, so an
interrupted download never looks finished. Running it again continues from
where it stopped.
"""

from __future__ import annotations

import os
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

from .catalog import ModelFile

USER_AGENT = "dent/0.1"
CHUNK = 1024 * 1024
# A file within 1% of the expected size counts as already present (Hugging Face sizes can differ by a few bytes between revisions).
SIZE_TOLERANCE = 0.01

ProgressFn = Callable[[int, int], None]  # (bytes_done, bytes_total)


def destination(model_dir: Path, file: ModelFile, subdir: str) -> Path:
    return model_dir / subdir / Path(file.filename).name


def is_present(path: Path, expected_size: int) -> bool:
    try:
        actual = path.stat().st_size
    except OSError:
        return False
    return abs(actual - expected_size) <= expected_size * SIZE_TOLERANCE


def fetch(file: ModelFile, dest: Path, progress: ProgressFn, cancelled: Callable[[], bool]) -> None:
    """Download `file` to `dest`. Raises on network errors; returns early if cancelled."""
    if is_present(dest, file.size_bytes):
        progress(file.size_bytes, file.size_bytes)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    done = part.stat().st_size if part.exists() else 0
    if done > file.size_bytes:
        part.unlink()
        done = 0

    if done < file.size_bytes:
        request = urllib.request.Request(file.url, headers={"User-Agent": USER_AGENT})
        if done:
            request.add_header("Range", f"bytes={done}-")
        try:
            response = urllib.request.urlopen(request, timeout=30)
        except urllib.error.HTTPError as e:
            if e.code == 416:  # range past the end: the .part file is already complete
                done = file.size_bytes
            else:
                raise
        else:
            with response, open(part, "ab") as out:
                if done and response.status != 206:
                    # The server ignored Range: start over rather than append duplicate bytes.
                    out.truncate(0)
                    done = 0
                while True:
                    if cancelled():
                        return
                    chunk = response.read(CHUNK)
                    if not chunk:
                        break
                    out.write(chunk)
                    done += len(chunk)
                    progress(done, file.size_bytes)

    if done != file.size_bytes and part.stat().st_size != file.size_bytes:
        raise OSError(f"{file.filename}: got {part.stat().st_size} of {file.size_bytes} bytes; run the download again to resume")
    os.replace(part, dest)
    progress(file.size_bytes, file.size_bytes)
