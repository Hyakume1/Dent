"""A model reference is what a configuration stores for one slot.

    "catalog:<key>"   a model from the built-in catalog, downloaded by Dent
    "path:<location>" a model the user already has: a .gguf file for chat,
                      or a folder holding the three image files for image
    None              the slot is empty (only the higher and image slots may be)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .catalog import CHAT_MODELS, IMAGE_MODELS, ModelFile, chat_model, image_model
from .download import destination, is_present

CATALOG = "catalog:"
PATH = "path:"

# The three files an image model needs, matched by name inside a user's folder.
IMAGE_FILE_PATTERNS = {
    "diffusion": ("z-image", ".gguf"),
    "text encoder": ("qwen3-4b", ".gguf"),
    "vae": ("ae.safetensors", None),
}


def catalog_ref(key: str) -> str:
    return CATALOG + key


def path_ref(location: str) -> str:
    return PATH + location


def kind_of(ref: str | None) -> str | None:
    if not ref:
        return None
    if ref.startswith(CATALOG):
        return "catalog"
    if ref.startswith(PATH):
        return "path"
    return None


def location_of(ref: str) -> str:
    return ref.split(":", 1)[1]


def display_name(ref: str | None, image: bool = False) -> str:
    if not ref:
        return "none"
    if kind_of(ref) == "catalog":
        key = location_of(ref)
        model = image_model(key) if image else chat_model(key)
        return model.name
    return f"{Path(location_of(ref)).name} (your file)"


def check_chat_path(text: str) -> str | None:
    """None if the path is a usable .gguf file, else a sentence explaining what is wrong."""
    path = Path(text).expanduser()
    if not path.exists():
        return f"No file at {path}."
    if not path.is_file():
        return f"{path} is a folder. Give the .gguf file itself."
    if path.suffix.lower() != ".gguf":
        return f"{path.name} is not a .gguf file."
    return None


def check_image_path(text: str) -> str | None:
    """None if the folder holds the three image files, else what is missing."""
    folder = Path(text).expanduser()
    if not folder.is_dir():
        return f"No folder at {folder}."
    names = [p.name.lower() for p in folder.iterdir() if p.is_file()]
    missing = []
    for role, (needle, suffix) in IMAGE_FILE_PATTERNS.items():
        found = any(
            needle in n and (suffix is None or n.endswith(suffix))
            for n in names
        )
        if not found:
            missing.append(role)
    if missing:
        return f"{folder} is missing the image {', '.join(missing)} file(s)."
    return None


@dataclass(frozen=True)
class PlannedFile:
    label: str
    file: ModelFile
    dest: Path
    present: bool


def catalog_files(ref: str, model_dir: Path, image: bool) -> list[PlannedFile]:
    """Files Dent must download for a catalog reference. Path references need none."""
    if kind_of(ref) != "catalog":
        return []
    key = location_of(ref)
    if image:
        model = image_model(key)
        files = [(f, "image") for f in model.files]
        label = f"Image: {model.name}"
    else:
        model = chat_model(key)
        files = [(model.file, "chat")]
        label = model.name
    planned = []
    for file, subdir in files:
        dest = destination(model_dir, file, subdir)
        planned.append(PlannedFile(label, file, dest, is_present(dest, file.size_bytes)))
    return planned


def is_ready(ref: str | None, image: bool, model_dir: Path) -> bool:
    """True when the reference can be used right now (downloaded, or the user's file is there)."""
    if not ref:
        return True
    if kind_of(ref) == "path":
        location = location_of(ref)
        return (check_image_path(location) if image else check_chat_path(location)) is None
    return all(p.present for p in catalog_files(ref, model_dir, image))


CHAT_OPTIONS = [(m.name, catalog_ref(m.key)) for m in CHAT_MODELS]
IMAGE_OPTIONS = [(m.name, catalog_ref(m.key)) for m in IMAGE_MODELS]
