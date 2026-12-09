"""Read what this computer has: CPU, RAM, GPU memory and free disk.

Detection is best-effort and never required: anything that cannot be read is
left empty, and the recommendation then falls back to CPU-only choices. The
user can always type in their own GPU memory in Settings (see `Hardware.with_override`).
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import dataclass, field, replace
from pathlib import Path

import psutil

GIB = 2**30


@dataclass(frozen=True)
class GpuInfo:
    name: str
    vram_gib: float
    # Apple Silicon and some integrated GPUs share system RAM with the CPU.
    unified: bool = False


@dataclass(frozen=True)
class Hardware:
    cpu_name: str
    cpu_threads: int
    ram_gib: float
    gpu: GpuInfo | None
    free_disk_gib: float
    # True when the GPU numbers came from the user, not from detection.
    gpu_is_manual: bool = False
    # Measured single-thread memory copy speed (GB/s), from bandwidth.measure_copy_gbps.
    ram_copy_gbps: float | None = None
    # Measured generation speeds on this machine, tokens/s, keyed by catalog model key (see runtime.py).
    speed_tests: dict[str, float] = field(default_factory=dict)

    @property
    def fingerprint(self) -> str:
        """Identifies this machine's CPU and memory, so a measurement is not reused on other hardware."""
        return f"{self.cpu_name}|{self.ram_gib:.0f}"

    def with_measured_ram(self, copy_gbps: float | None) -> "Hardware":
        return replace(self, ram_copy_gbps=copy_gbps)

    def with_speed_tests(self, tests: dict[str, float]) -> "Hardware":
        return replace(self, speed_tests=dict(tests))

    @property
    def vram_gib(self) -> float:
        return self.gpu.vram_gib if self.gpu else 0.0

    def with_override(self, vram_gib: float | None) -> "Hardware":
        """Return a copy with the user's own GPU memory figure (None keeps detection)."""
        if vram_gib is None:
            return self
        name = self.gpu.name if self.gpu else "GPU (entered by you)"
        return replace(
            self,
            gpu=GpuInfo(name=name, vram_gib=vram_gib, unified=bool(self.gpu and self.gpu.unified)),
            gpu_is_manual=True,
        )

    def summary_lines(self) -> list[str]:
        if self.gpu is None:
            gpu = "not detected, CPU only"
        else:
            kind = "shared memory" if self.gpu.unified else "VRAM"
            source = " (entered by you)" if self.gpu_is_manual else ""
            gpu = f"{self.gpu.name}, {self.gpu.vram_gib:.1f} GiB {kind}{source}"
        return [
            f"CPU      {self.cpu_name} ({self.cpu_threads} threads)",
            f"RAM      {self.ram_gib:.1f} GiB",
            f"GPU      {gpu}",
            f"Disk     {self.free_disk_gib:.0f} GiB free where models go",
        ]


def _cpu_name() -> str:
    name = platform.processor() or ""
    if platform.system() != "Linux":
        return name or platform.machine() or "unknown CPU"
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return name or platform.machine() or "unknown CPU"


def _nvidia() -> GpuInfo | None:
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


def _amd_linux() -> GpuInfo | None:
    """AMD cards on Linux expose their VRAM size in sysfs (amdgpu driver)."""
    if platform.system() != "Linux":
        return None
    best: GpuInfo | None = None
    for total in Path("/sys/class/drm").glob("card[0-9]*/device/mem_info_vram_total"):
        device = total.parent
        try:
            if (device / "vendor").read_text().strip() != "0x1002":
                continue
            vram = int(total.read_text().strip()) / GIB
        except (OSError, ValueError):
            continue
        if best is None or vram > best.vram_gib:
            best = GpuInfo(name="AMD GPU", vram_gib=vram)
    return best


def _apple(ram_gib: float) -> GpuInfo | None:
    """Apple Silicon uses unified memory: the GPU can use most of system RAM."""
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        chip = "Apple GPU"
        try:
            brand = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True, text=True, timeout=5, check=True,
            ).stdout.strip()
            if brand:
                chip = brand
        except (subprocess.SubprocessError, OSError):
            pass
        return GpuInfo(name=chip, vram_gib=ram_gib * 0.7, unified=True)
    return None


def _detect_gpu(ram_gib: float) -> GpuInfo | None:
    return _nvidia() or _amd_linux() or _apple(ram_gib)


def detect(disk_path: Path) -> Hardware:
    probe = disk_path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    ram_gib = psutil.virtual_memory().total / GIB
    return Hardware(
        cpu_name=_cpu_name(),
        cpu_threads=os.cpu_count() or 1,
        ram_gib=ram_gib,
        gpu=_detect_gpu(ram_gib),
        free_disk_gib=shutil.disk_usage(probe).free / GIB,
    )
