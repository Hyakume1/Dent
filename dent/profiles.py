"""A configuration is one base model, one higher model and one image model, each a reference (see refs.py)."""

from __future__ import annotations

from dataclasses import dataclass

from .hardware import Hardware
from .recommend import recommend
from .refs import PlannedFile, catalog_files, catalog_ref
from .settings import Settings


@dataclass(frozen=True)
class Profile:
    name: str
    base: str | None
    higher: str | None
    image: str | None


def recommended_defaults(hw: Hardware) -> Profile:
    """Starting values for Custom build, picked from this computer's hardware."""
    rec = recommend(hw)
    return Profile(
        name="",
        base=catalog_ref(rec.base.key) if rec.base else None,
        higher=catalog_ref(rec.higher.key) if rec.higher else None,
        image=catalog_ref(rec.image.key) if rec.image else None,
    )


def plan_downloads(settings: Settings, profile: Profile) -> list[PlannedFile]:
    """Every file the configuration must download, and whether it is already on disk."""
    root = settings.model_path
    planned: list[PlannedFile] = []
    planned += catalog_files(profile.base or "", root, image=False)
    planned += catalog_files(profile.higher or "", root, image=False)
    planned += catalog_files(profile.image or "", root, image=True)
    return planned
