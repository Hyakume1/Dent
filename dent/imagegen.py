"""Making pictures with stable-diffusion.cpp's sd-cli, the same way for every configuration.

The image model is FLUX.2 klein 9B. It makes a picture from a prompt, and it edits a reference
picture as a whole: the reference goes in with -r, and the prompt says what to change or which
style to use. The chat model cannot see the picture, so the prompt has to describe it in words.

sd-cli is a prerequisite, like llama.cpp: Dent looks for it and never downloads it.
"""

from __future__ import annotations

import random
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .catalog import image_model
from .download import destination
from .refs import IMAGE_FILES, kind_of, location_of

BUILD_PATTERNS = ("sd.cpp/build*/bin/sd-cli", "stable-diffusion.cpp/build*/bin/sd-cli")
SHAPES = ("square", "portrait", "landscape")
STEPS = 8
TIMEOUT_SECONDS = 900
LOG_PATH = Path.home() / ".cache" / "dent" / "sd-cli.log"


class ImageError(Exception):
    """Making the picture failed. The message says why, in words the user can act on."""


@dataclass(frozen=True)
class ImageFiles:
    diffusion: Path     # the FLUX.2 klein model
    llm: Path           # its text encoder, Qwen3-8B
    vae: Path


def find_sd_cli(configured: str | None = None, home: Path | None = None) -> Path | None:
    if configured:
        path = Path(configured).expanduser()
        if path.is_file():
            return path
    found = shutil.which("sd-cli")
    if found:
        return Path(found)
    base = home or Path.home()
    for pattern in BUILD_PATTERNS:
        for candidate in sorted(base.glob(pattern)):
            if candidate.is_file():
                return candidate
    return None


def _role(name: str) -> str | None:
    n = name.lower()
    if n.endswith(".gguf"):
        if "flux-2-klein" in n:
            return "diffusion"
        if "qwen3-8b" in n:
            return "llm"
    if n.endswith("vae.safetensors"):
        return "vae"
    return None


def _assemble(found: dict[str, Path]) -> ImageFiles:
    missing = [name for name, role in (("the FLUX.2 klein .gguf", "diffusion"),
                                       ("the Qwen3-8B .gguf", "llm"),
                                       ("flux2-vae.safetensors", "vae")) if role not in found]
    if missing:
        raise ImageError(f"The image model files are incomplete: {', '.join(missing)} not found.")
    return ImageFiles(diffusion=found["diffusion"], llm=found["llm"], vae=found["vae"])


def image_files(ref: str, model_dir: Path) -> ImageFiles:
    """The files behind the image model. Raises ImageError if something is missing."""
    if kind_of(ref) == "catalog":
        model = image_model(location_of(ref))
        found: dict[str, Path] = {}
        for file in model.files:
            role = _role(Path(file.filename).name)
            if role is not None:
                found.setdefault(role, destination(model_dir, file, "image"))
        if any(not p.is_file() for p in found.values()):
            raise ImageError(f"{model.name} is not downloaded yet. Download it from the Downloads screen.")
        return _assemble(found)

    location = Path(location_of(ref)).expanduser()
    if not location.is_dir():
        raise ImageError(f"The image model folder {location} does not exist. Give the folder with the FLUX.2 klein files.")
    found = {}
    for p in sorted(location.iterdir()):
        if p.is_file():
            role = _role(p.name)
            if role is not None:
                found.setdefault(role, p)
    return _assemble(found)


def image_size(shape: str) -> tuple[int, int]:
    """Width and height in pixels, multiples of 16."""
    sizes = {"square": (1024, 1024), "portrait": (832, 1216), "landscape": (1216, 832)}
    return sizes.get(shape, sizes["square"])


def build_command(sd: Path, files: ImageFiles, prompt: str, output: Path, shape: str = "square",
                  reference: Path | None = None, seed: int | None = None) -> list[str]:
    width, height = image_size(shape)
    command = [str(sd),
               "--diffusion-model", str(files.diffusion), "--llm", str(files.llm),
               "--vae", str(files.vae), "--backend", "te=cpu",
               "--cfg-scale", "1.0", "--sampling-method", "euler", "--steps", str(STEPS),
               "-W", str(width), "-H", str(height),
               "-p", prompt, "-o", str(output),
               "--seed", str(random.randrange(2**31) if seed is None else seed)]
    if reference is not None:
        command += ["-r", str(reference)]
    return command


def generate(command: list[str], output: Path, cancelled: Callable[[], bool] = lambda: False) -> None:
    """Run sd-cli and wait for it. Raises ImageError on failure, timeout, or a stop request."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("w", encoding="utf-8") as log:
        try:
            proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        except OSError as e:
            raise ImageError(f"Could not start sd-cli: {e}") from e
        started = time.monotonic()
        while proc.poll() is None:
            if cancelled():
                proc.kill()
                proc.wait()
                raise ImageError("Stopped before the picture was finished.")
            if time.monotonic() - started > TIMEOUT_SECONDS:
                proc.kill()
                proc.wait()
                raise ImageError(f"sd-cli took longer than {TIMEOUT_SECONDS // 60} minutes and was stopped.")
            time.sleep(0.25)
    if proc.returncode != 0:
        tail = [line for line in LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
        reason = tail[-1] if tail else "no output"
        raise ImageError(f"sd-cli failed (exit {proc.returncode}): {reason}. Full log: {LOG_PATH}")
    if not output.is_file() or output.stat().st_size == 0:
        raise ImageError(f"sd-cli finished but wrote no picture. Full log: {LOG_PATH}")
