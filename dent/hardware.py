"""Read what this computer has: CPU, system RAM, NVIDIA GPU memory and free disk.

Nothing here needs a GPU driver to be present: if nvidia-smi is missing the
GPU fields stay empty and the recommendation falls back to CPU-only choices.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import psutil

GIB = 2**30


@dataclass(frozen=True)
class GpuInfo:
    name: str
    vram_gib: float


@dataclass(frozen=True)
class Hardware:
    cpu_name: str
    cpu_threads: int
    ram_gib: float
    gpu: GpuInfo | None
    free_disk_gib: float

    @property
    def vram_gib(self) -> float:
        return self.gpu.vram_gib if self.gpu else 0.0

    def summary_lines(self) -> list[str]:
        gpu = (
            f"{self.gpu.name}, {self.gpu.vram_gib:.1f} GiB VRAM"
            if self.gpu
            else "no NVIDIA GPU detected (CPU only)"
        )
        return [
            f"CPU      {self.cpu_name} ({self.cpu_threads} threads)",
            f"RAM      {self.ram_gib:.1f} GiB",
            f"GPU      {gpu}",
            f"Disk     {self.free_disk_gib:.0f} GiB free for models",
        ]


def _cpu_name() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return os.uname().machine


def _nvidia_gpu() -> GpuInfo | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return None
    # Use the GPU with the most memory; Dent runs one model on one card.
    best: GpuInfo | None = None
    for line in out.strip().splitlines():
        name, _, mib = line.rpartition(",")
        try:
            gpu = GpuInfo(name=name.strip(), vram_gib=float(mib) / 1024)
        except ValueError:
            continue
        if best is None or gpu.vram_gib > best.vram_gib:
            best = gpu
    return best


def detect(disk_path: Path) -> Hardware:
    disk_probe = disk_path
    while not disk_probe.exists() and disk_probe != disk_probe.parent:
        disk_probe = disk_probe.parent
    return Hardware(
        cpu_name=_cpu_name(),
        cpu_threads=os.cpu_count() or 1,
        ram_gib=psutil.virtual_memory().total / GIB,
        gpu=_nvidia_gpu(),
        free_disk_gib=shutil.disk_usage(disk_probe).free / GIB,
    )
