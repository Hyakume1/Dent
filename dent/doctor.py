"""`dent --check`: report whether everything Dent needs is in place."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from .runtime import find_llama_bench
from .settings import CONFIG_PATH, load

INSTALL_HINT = "run scripts/install-llama-cpp.sh from the Dent folder (needs git, cmake and a C++ compiler)"


def _writable(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".dent-write-test"
        probe.write_text("x")
        probe.unlink()
        return True
    except OSError:
        return False


def run_checks() -> list[tuple[str, bool, str]]:
    settings = load(CONFIG_PATH)
    results: list[tuple[str, bool, str]] = []

    results.append((
        "Python 3.11 or newer",
        sys.version_info >= (3, 11),
        sys.version.split()[0],
    ))

    binary = find_llama_bench(settings.llama_bench_path)
    if binary is None:
        results.append(("llama-bench (llama.cpp)", False, f"not found: {INSTALL_HINT}"))
    else:
        try:
            ok = subprocess.run([str(binary), "--help"], capture_output=True, timeout=30).returncode in (0, 1)
        except (OSError, subprocess.SubprocessError):
            ok = False
        results.append((
            "llama-bench (llama.cpp)",
            ok,
            f"{binary}" if ok else f"found at {binary} but it does not run",
        ))

    model_dir = settings.model_path
    results.append((
        "Model folder writable",
        _writable(model_dir),
        str(model_dir),
    ))
    results.append((
        "Settings folder writable",
        _writable(CONFIG_PATH.parent),
        str(CONFIG_PATH.parent),
    ))

    gpu = shutil.which("nvidia-smi")
    results.append((
        "NVIDIA driver (optional, for GPU speed)",
        gpu is not None,
        "nvidia-smi found" if gpu else "not found: Dent will plan for CPU or other GPUs",
    ))
    return results


def print_report() -> int:
    failed = 0
    for name, ok, detail in run_checks():
        mark = "ok  " if ok else "MISS"
        print(f"[{mark}] {name}: {detail}")
        if not ok and "optional" not in name:
            failed += 1
    return 1 if failed else 0
