"""Saved choices: which models are picked, where they live, and any hardware the user typed in."""

from __future__ import annotations

import json
import os
import platform
from dataclasses import asdict, dataclass, field
from pathlib import Path


def _config_dir() -> Path:
    if platform.system() == "Windows":
        return Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "Dent"
    if platform.system() == "Darwin":
        return Path.home() / "Library" / "Application Support" / "Dent"
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "dent"


def _default_model_dir() -> Path:
    if platform.system() == "Windows":
        return Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "Dent" / "models"
    return Path.home() / ".local" / "share" / "dent" / "models"


CONFIG_PATH = _config_dir() / "settings.json"


@dataclass
class Settings:
    model_dir: str = field(default_factory=lambda: str(_default_model_dir()))
    # Saved configurations, each: {"name": str, "base": ref, "higher": ref | None, "image": ref | None}
    # where a ref is "catalog:<key>" or "path:<location>" (see refs.py).
    saved_configs: list[dict] = field(default_factory=list)
    profile: str | None = None         # name of the configuration in use
    base_model: str | None = None      # refs of the configuration in use
    higher_model: str | None = None
    image_model: str | None = None
    gpu_vram_gib: float | None = None  # typed in by the user when detection is wrong or missing
    ram_copy_gbps: float | None = None   # memory copy speed measured on this machine
    ram_copy_for: str | None = None      # Hardware.fingerprint the measurement belongs to
    llama_bench_path: str | None = None  # where llama-bench is, if it is not on PATH
    # Measured tokens/s: {Hardware.fingerprint: {catalog model key: tokens/s}}
    speed_tests: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def model_path(self) -> Path:
        return Path(self.model_dir).expanduser()


def load(path: Path = CONFIG_PATH) -> Settings:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return Settings()
    known = {k: v for k, v in data.items() if k in Settings.__dataclass_fields__}
    return _migrate(Settings(**known))


def _migrate(s: Settings) -> Settings:
    """Settings written by earlier versions stored bare catalog keys and a 'recommended' profile."""
    for field_name in ("base_model", "higher_model", "image_model"):
        value = getattr(s, field_name)
        if value and ":" not in value:
            setattr(s, field_name, f"catalog:{value}")
    names = {c.get("name") for c in s.saved_configs}
    if s.profile not in names:
        s.profile = None
    return s


def save(settings: Settings, path: Path = CONFIG_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(settings), indent=2), encoding="utf-8")
    os.replace(tmp, path)
