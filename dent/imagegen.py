"""Making images with stable-diffusion.cpp's sd-cli: from a prompt, or from a reference image.

sd-cli is a prerequisite, like llama.cpp: Dent looks for it and never downloads it.
Reference images are img2img: the reference's layout and colours are kept at a low
strength and redrawn at a high one. The chat model cannot see the picture, so the
prompt has to describe the style in words.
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
from .refs import CATALOG, CHECKPOINT_SUFFIXES, kind_of, location_of

BUILD_PATTERNS = ("sd.cpp/build*/bin/sd-cli", "stable-diffusion.cpp/build*/bin/sd-cli")
SHAPES = ("square", "portrait", "landscape")
TIMEOUT_SECONDS = 900
DEFAULT_STRENGTH = 0.6
LOG_PATH = Path.home() / ".cache" / "dent" / "sd-cli.log"


class ImageError(Exception):
    """Making the image failed. The message says why, in words the user can act on."""


@dataclass(frozen=True)
class ImageFiles:
    family: str                       # "Z-Image", "FLUX" or "checkpoint"
    native: int                       # the size the model was trained at
    steps: int
    cfg: float
    diffusion: Path | None = None
    llm: Path | None = None           # Z-Image text encoder
    clip_l: Path | None = None        # FLUX text encoders
    t5: Path | None = None
    vae: Path | None = None
    checkpoint: Path | None = None    # a single .safetensors or .ckpt file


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
        if "z-image" in n:
            return "diffusion"
        if "flux1" in n:
            return "diffusion"
        if "qwen3-4b" in n:
            return "llm"
    if n == "ae.safetensors":
        return "vae"
    if n.startswith("clip_l") and n.endswith(".safetensors"):
        return "clip_l"
    if "t5xxl" in n and n.endswith(".safetensors"):
        return "t5"
    if n.endswith(CHECKPOINT_SUFFIXES):
        return "checkpoint"
    return None


def _assemble(found: dict[str, Path], native_hint: str = "") -> ImageFiles:
    """Pick the family from the files found, or say which files are missing."""
    if "checkpoint" in found:
        big = "xl" in native_hint.lower()
        return ImageFiles("checkpoint", native=1024 if big else 512, steps=20, cfg=7.0,
                          checkpoint=found["checkpoint"])
    if "diffusion" in found and "vae" in found and "llm" in found:
        return ImageFiles("Z-Image", native=1024, steps=8, cfg=1.0, diffusion=found["diffusion"],
                          llm=found["llm"], vae=found["vae"])
    if "diffusion" in found and "vae" in found and "clip_l" in found and "t5" in found:
        return ImageFiles("FLUX", native=1024, steps=4, cfg=1.0, diffusion=found["diffusion"],
                          clip_l=found["clip_l"], t5=found["t5"], vae=found["vae"])
    raise ImageError("The image model files are incomplete. A Z-Image folder needs the Z-Image .gguf, "
                     "the Qwen3-4B .gguf and ae.safetensors. A FLUX folder needs the FLUX .gguf, clip_l, "
                     "t5xxl and ae.safetensors. Or give one .safetensors checkpoint.")


def image_files(ref: str, model_dir: Path) -> ImageFiles:
    """The files behind an image reference. Raises ImageError if something is missing."""
    if kind_of(ref) == "catalog":
        model = image_model(location_of(ref))
        found: dict[str, Path] = {}
        for file in model.files:
            role = _role(Path(file.filename).name)
            if role is not None:
                found.setdefault(role, destination(model_dir, file, "image"))
        missing = [p for p in found.values() if not p.is_file()]
        if missing:
            raise ImageError(f"{model.name} is not downloaded yet. Download it from the Downloads screen.")
        return _assemble(found, native_hint=model.key)

    location = Path(location_of(ref)).expanduser()
    if location.is_file():
        return _assemble({"checkpoint": location}, native_hint=location.name)
    if not location.is_dir():
        raise ImageError(f"The image model folder {location} does not exist.")
    found = {}
    for p in sorted(location.iterdir()):
        if p.is_file():
            role = _role(p.name)
            if role is not None:
                found.setdefault(role, p)
    return _assemble(found, native_hint=location.name)


def image_size(files: ImageFiles, shape: str) -> tuple[int, int]:
    """Width and height in pixels. Sizes are multiples of 64, which every family accepts."""
    if files.native == 512:                       # SD 1.5 style checkpoints
        sizes = {"square": (512, 512), "portrait": (512, 768), "landscape": (768, 512)}
    else:                                         # Z-Image, FLUX, SDXL
        sizes = {"square": (1024, 1024), "portrait": (832, 1216), "landscape": (1216, 832)}
    return sizes.get(shape, sizes["square"])


def build_command(sd: Path, files: ImageFiles, prompt: str, output: Path, shape: str = "square",
                  reference: Path | None = None, strength: float = DEFAULT_STRENGTH,
                  seed: int | None = None) -> list[str]:
    width, height = image_size(files, shape)
    if files.family == "Z-Image":
        model = ["--diffusion-model", str(files.diffusion), "--llm", str(files.llm),
                 "--vae", str(files.vae), "--backend", "te=cpu"]
    elif files.family == "FLUX":
        model = ["--diffusion-model", str(files.diffusion), "--clip_l", str(files.clip_l),
                 "--t5xxl", str(files.t5), "--vae", str(files.vae)]
    else:
        model = ["-m", str(files.checkpoint)]
    command = [str(sd), *model,
               "--cfg-scale", f"{files.cfg:.1f}", "--sampling-method", "euler",
               "--steps", str(files.steps), "-W", str(width), "-H", str(height),
               "-p", prompt, "-o", str(output),
               "--seed", str(random.randrange(2**31) if seed is None else seed)]
    if reference is not None:
        command += ["-i", str(reference), "--strength", f"{min(max(strength, 0.05), 0.95):.2f}"]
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
                raise ImageError("Stopped before the image was finished.")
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
        raise ImageError(f"sd-cli finished but wrote no image. Full log: {LOG_PATH}")
