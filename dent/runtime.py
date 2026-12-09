"""Measure real generation speed with llama.cpp's llama-bench.

Dent does not ship llama.cpp. If llama-bench is found (on PATH, in the path
set in Settings, or in a llama.cpp build folder under the home directory),
Dent can time a model on this exact machine. Results replace the estimate for
that model and calibrate the estimate for the others.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

GENERATED_TOKENS = 64
FIT_MARGIN_MIB = 512      # leave this much VRAM free when splitting a model between GPU and RAM
TIMEOUT_SECONDS = 900     # loading a 20 GB model from disk can take minutes


class BenchmarkError(RuntimeError):
    pass


EXE = ".exe" if os.name == "nt" else ""
# Where a build puts the binary: directly in bin/ (make, ninja) or in bin/Release (Visual Studio).
BUILD_PATTERNS = (
    f"llama.cpp/build*/bin/llama-bench{EXE}",
    f"llama.cpp/build*/bin/Release/llama-bench{EXE}",
)


def find_llama_bench(configured: str | None = None, home: Path | None = None) -> Path | None:
    if configured:
        path = Path(configured).expanduser()
        if path.is_file():
            return path
    found = shutil.which("llama-bench")
    if found:
        return Path(found)
    base = home or Path.home()
    for pattern in BUILD_PATTERNS:
        for candidate in sorted(base.glob(pattern)):
            if candidate.is_file():
                return candidate
    return None


def benchmark(binary: Path, model_file: Path) -> float:
    """Generation speed in tokens/s for `model_file` on this machine. Raises BenchmarkError."""
    command = [
        str(binary), "-m", str(model_file),
        "-p", "0", "-n", str(GENERATED_TOKENS), "-r", "1",
        "-fitt", str(FIT_MARGIN_MIB), "-o", "json",
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired as e:
        raise BenchmarkError(f"took longer than {TIMEOUT_SECONDS // 60} minutes") from e
    except OSError as e:
        raise BenchmarkError(str(e)) from e
    if result.returncode != 0:
        lines = [line for line in result.stderr.strip().splitlines() if line.strip()]
        reason = lines[-1] if lines else f"exit code {result.returncode}"
        raise BenchmarkError(reason)
    try:
        rows = json.loads(result.stdout)
    except ValueError as e:
        raise BenchmarkError("could not read llama-bench output") from e
    for row in rows:
        if row.get("n_gen", 0) > 0 and row.get("n_prompt", 1) == 0:
            return float(row["avg_ts"])
    raise BenchmarkError("llama-bench reported no generation speed")
