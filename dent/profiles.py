"""Configurations shown on the main menu, and the files each one needs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .catalog import ChatModel, ImageModel, ModelFile, chat_model, image_model
from .download import destination, is_present
from .hardware import Hardware
from .recommend import chat_fit, image_fit, recommend
from .settings import Settings


@dataclass(frozen=True)
class Profile:
    key: str
    title: str
    base: str | None      # ChatModel.key
    higher: str | None    # ChatModel.key
    image: str | None     # ImageModel.key
    blurb: str


PRESETS: tuple[Profile, ...] = (
    Profile("light", "Light", "qwen35-2b-q4", "qwen35-4b-q4", "zimage-turbo-q4",
            "For laptops and machines with 8 GiB of GPU memory or less."),
    Profile("balanced", "Balanced", "qwen35-4b-q4", "qwen36-27b-ud-q4", "zimage-turbo-q4",
            "A good everyday mix. The larger model waits partly in RAM."),
    Profile("max", "Max quality", "qwen35-9b-q6", "qwen36-35b-a3b-ud-q4", "zimage-turbo-q5",
            "The best this catalog offers. Needs lots of RAM and 10 GiB or more of GPU memory."),
)

RECOMMENDED = "recommended"


def recommended_profile(hw: Hardware) -> Profile:
    rec = recommend(hw)
    return Profile(
        key=RECOMMENDED,
        title="Recommended for this computer",
        base=rec.base.key if rec.base else None,
        higher=rec.higher.key if rec.higher else None,
        image=rec.image.key if rec.image else None,
        blurb="Picked from the CPU, RAM and GPU memory found on this computer.",
    )


def all_profiles(hw: Hardware) -> list[Profile]:
    return [recommended_profile(hw), *PRESETS]


def fit_label(profile: Profile, hw: Hardware) -> str:
    """One short word for the menu: how well this configuration runs here."""
    levels: list[str] = []
    for key in (profile.base, profile.higher):
        if key:
            levels.append(chat_fit(chat_model(key), hw).level)
    if profile.image:
        levels.append(image_fit(image_model(profile.image), hw).level)
    if not levels or "no" in levels:
        return "does not fit"
    if "cpu" in levels:
        return "CPU only, slow"
    if "split" in levels:
        return "partly in RAM"
    return "fits GPU"


@dataclass(frozen=True)
class PlannedFile:
    label: str
    file: ModelFile
    dest: Path
    present: bool


def plan_downloads(settings: Settings, profile: Profile) -> list[PlannedFile]:
    """Every file the configuration needs, and whether it is already on disk."""
    root = settings.model_path
    planned: list[PlannedFile] = []

    def add(label: str, file: ModelFile, subdir: str) -> None:
        dest = destination(root, file, subdir)
        planned.append(PlannedFile(label, file, dest, is_present(dest, file.size_bytes)))

    for role, key in (("Base chat", profile.base), ("Higher chat", profile.higher)):
        if key:
            model: ChatModel = chat_model(key)
            add(f"{role}: {model.name}", model.file, "chat")
    if profile.image:
        model_i: ImageModel = image_model(profile.image)
        for f in model_i.files:
            add(f"Image: {model_i.name}", f, "image")
    return planned
