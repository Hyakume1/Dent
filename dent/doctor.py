"""`dent --check`: report every dependency listed in DEPENDENCIES.md."""

from __future__ import annotations

import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .runtime import find_llama_bench
from .settings import CONFIG_PATH, load

LLAMA_HINT = (
    "run scripts\\install-llama-cpp.ps1 on Windows or scripts/install-llama-cpp.sh elsewhere "
    "(see DEPENDENCIES.md for the install commands)"
    if os.name == "nt"
    else "run scripts/install-llama-cpp.sh (see DEPENDENCIES.md for the install commands)"
)


def _writable(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".dent-write-test"
        probe.write_text("x")
        probe.unlink()
        return True
    except OSError:
        return False


def _tool_version(tool: str, flag: str = "--version") -> str | None:
    path = shutil.which(tool)
    if path is None:
        return None
    try:
        out = subprocess.run([path, flag], capture_output=True, text=True, timeout=15).stdout
    except (OSError, subprocess.SubprocessError):
        return path
    return out.strip().splitlines()[0] if out.strip() else path


WINDOWS = os.name == "nt"


def _has_compiler() -> bool:
    names = ("cl", "g++", "clang++") if WINDOWS else ("c++", "g++", "clang++")
    if any(shutil.which(c) for c in names):
        return True
    return WINDOWS and _visual_studio_installed()


def _visual_studio_installed() -> bool:
    """Visual Studio (or its Build Tools) registers itself; vswhere lists it."""
    base = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    return (Path(base) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe").is_file()


def _module(name: str) -> str | None:
    try:
        module = importlib.import_module(name)
    except ImportError:
        return None
    return getattr(module, "__version__", "installed")


def run_checks() -> list[tuple[str, bool, bool, str]]:
    """(name, ok, required, detail) for every dependency."""
    settings = load(CONFIG_PATH)
    results: list[tuple[str, bool, bool, str]] = []

    py_ok = sys.version_info >= (3, 11)
    results.append(("Python 3.11 or newer", py_ok, True, sys.version.split()[0]))

    for name in ("textual", "psutil"):
        version = _module(name)
        results.append((f"{name} (Python package)", version is not None, True,
                        f"version {version}" if version else "missing: pip install -e ."))

    cmake = _tool_version("cmake")
    cmake_number = None
    if cmake:
        words = cmake.split()
        cmake_number = next((w for w in words if w[:1].isdigit()), None)
    cmake_ok = bool(cmake_number) and tuple(int(x) for x in cmake_number.split(".")[:2] if x.isdigit()) >= (3, 14)
    results.append(("cmake 3.14 or newer", cmake_ok, True,
                    cmake if cmake_ok else ("too old: " + (cmake or "") if cmake else "missing: needed to build llama.cpp")))
    results.append(("git", shutil.which("git") is not None, True,
                    _tool_version("git") or "missing: needed to download llama.cpp"))
    results.append(("C++ compiler (g++, clang++ or Visual Studio)", _has_compiler(), True,
                    "found" if _has_compiler() else "missing: needed to build llama.cpp"))
    if not WINDOWS:  # Windows builds use Visual Studio, not make
        results.append(("make", shutil.which("make") is not None, True,
                        "found" if shutil.which("make") else "missing: needed to build llama.cpp"))

    binary = find_llama_bench(settings.llama_bench_path)
    if binary is None:
        results.append(("llama-bench (llama.cpp)", False, True, f"not found: {LLAMA_HINT}"))
    else:
        try:
            ok = subprocess.run([str(binary), "--help"], capture_output=True, timeout=30).returncode in (0, 1)
        except (OSError, subprocess.SubprocessError):
            ok = False
        results.append(("llama-bench (llama.cpp)", ok, True,
                        str(binary) if ok else f"found at {binary} but it does not run"))

    results.append(("Model folder writable", _writable(settings.model_path), True, str(settings.model_path)))
    results.append(("Settings folder writable", _writable(CONFIG_PATH.parent), True, str(CONFIG_PATH.parent)))

    nvidia = shutil.which("nvidia-smi")
    results.append(("NVIDIA driver (nvidia-smi)", nvidia is not None, False,
                    "found" if nvidia else "not found: GPU is detected another way or typed in by hand"))
    nvcc = shutil.which("nvcc")
    results.append(("CUDA toolkit (nvcc)", nvcc is not None, False,
                    "found: llama.cpp can be built with NVIDIA support" if nvcc
                    else "not found: llama.cpp will be built for CPU only"))
    return results


def print_report() -> int:
    missing_required = 0
    for name, ok, required, detail in run_checks():
        if ok:
            mark = "ok  "
        elif required:
            mark = "MISS"
        else:
            mark = "opt "
        print(f"[{mark}] {name}: {detail}")
        if not ok and required:
            missing_required += 1
    if missing_required:
        print(f"\n{missing_required} required item(s) missing. See DEPENDENCIES.md.")
    return 1 if missing_required else 0
