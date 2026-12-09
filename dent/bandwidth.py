"""How fast this machine can read its memory, for the speed estimate.

Two sources:
  * GPU: a table of published memory bandwidth per card, looked up by name.
    Cards not in the table get a conservative default, labelled as a guess.
  * System RAM: measured on the machine itself with a short memory copy
    (a few tenths of a second), then scaled to the effective speed that
    llama.cpp reaches on the owner's box.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

GB = 1e9

# Published memory bandwidth in GB/s. Matched against the lowercased card name, longest match first.
GPU_TABLE_GBPS: dict[str, float] = {
    # NVIDIA GeForce
    "gtx 1060": 192, "gtx 1070": 256, "gtx 1080 ti": 484, "gtx 1080": 320,
    "rtx 2060": 336, "rtx 2070": 448, "rtx 2080 ti": 616, "rtx 2080": 448,
    "rtx 3050": 224, "rtx 3060 ti": 448, "rtx 3060": 360, "rtx 3070 ti": 608,
    "rtx 3070": 448, "rtx 3080 ti": 912, "rtx 3080": 760, "rtx 3090 ti": 1008,
    "rtx 3090": 936,
    "rtx 4060 ti": 288, "rtx 4060": 272, "rtx 4070 ti super": 672, "rtx 4070 ti": 504,
    "rtx 4070 super": 504, "rtx 4070": 504, "rtx 4080 super": 736, "rtx 4080": 717,
    "rtx 4090": 1008,
    "rtx 5060 ti": 448, "rtx 5060": 448, "rtx 5070 ti": 896, "rtx 5070": 672,
    "rtx 5080": 960, "rtx 5090": 1792,
    # AMD Radeon
    "rx 580": 256, "rx 6600": 256, "rx 6650 xt": 288, "rx 6700 xt": 384, "rx 6750 xt": 432,
    "rx 6800 xt": 512, "rx 6800": 512, "rx 6900 xt": 512, "rx 6950 xt": 576,
    "rx 7600": 288, "rx 7700 xt": 432, "rx 7800 xt": 624, "rx 7900 gre": 576,
    "rx 7900 xt": 800, "rx 7900 xtx": 960,
    # Intel Arc
    "arc a750": 512, "arc a770": 560,
    # Apple unified memory (the chip name is read from the system, see hardware.py)
    "m1 max": 400, "m1 pro": 200, "m1": 68,
    "m2 max": 400, "m2 pro": 200, "m2": 100,
    "m3 max": 400, "m3 pro": 150, "m3": 100,
    "m4 max": 546, "m4 pro": 273, "m4": 120,
}

GPU_DEFAULT_GBPS = 300.0  # used when the card is not in the table; always reported as a guess

# Single-thread copy speed on the owner's machine, and the effective speed llama.cpp got there.
# Used to convert a measured copy speed into the speed a model will actually see.
OWNER_COPY_GBPS = 17.7
OWNER_EFFECTIVE_RAM_GBPS = 35.0
RAM_CALIBRATION = OWNER_EFFECTIVE_RAM_GBPS / OWNER_COPY_GBPS

_NAME_NOISE = re.compile(r"\b(nvidia|geforce|radeon|intel|graphics|gpu|laptop)\b")


@dataclass(frozen=True)
class Bandwidth:
    gpu_gbps: float
    gpu_source: str   # "table" | "guess" | "unified"
    gpu_name: str     # what the table matched, or the raw name
    ram_gbps: float
    ram_source: str   # "measured" | "default"


def gpu_lookup(name: str) -> tuple[float, str] | None:
    """Bandwidth and the matched table entry, or None when the card is unknown."""
    normalized = " ".join(_NAME_NOISE.sub(" ", name.lower()).split())
    for key in sorted(GPU_TABLE_GBPS, key=len, reverse=True):
        if re.search(rf"\b{re.escape(key)}\b", normalized):
            return GPU_TABLE_GBPS[key], key
    return None


def measure_copy_gbps(size_mib: int = 256, repeats: int = 4) -> float:
    """Best-of-N memory copy speed in GB/s of read+write traffic. Takes well under a second."""
    src = bytearray(size_mib * 2**20)
    best = 0.0
    for _ in range(repeats):
        start = time.perf_counter()
        copy = bytes(src)
        elapsed = time.perf_counter() - start
        del copy
        if elapsed > 0:
            best = max(best, 2 * len(src) / elapsed / GB)
    return best


def ram_gbps_from_copy(copy_gbps: float) -> float:
    return copy_gbps * RAM_CALIBRATION


RAM_DEFAULT_GBPS = 20.0  # used until this machine has been measured; a conservative guess


def resolve(hw) -> Bandwidth:
    """The bandwidth figures the speed estimate should use for this machine."""
    if hw.gpu is None:
        gpu_gbps, gpu_source, gpu_name = 0.0, "none", "no GPU"
    elif hw.gpu.unified:
        found = gpu_lookup(hw.gpu.name)
        if found:
            gpu_gbps, gpu_name = found[0], found[1]
        else:
            gpu_gbps, gpu_name = GPU_DEFAULT_GBPS, hw.gpu.name
        gpu_source = "unified"
    else:
        found = gpu_lookup(hw.gpu.name)
        if found:
            gpu_gbps, gpu_source, gpu_name = found[0], "table", hw.gpu.name
        else:
            gpu_gbps, gpu_source, gpu_name = GPU_DEFAULT_GBPS, "guess", hw.gpu.name

    if hw.ram_copy_gbps is not None:
        ram_gbps, ram_source = ram_gbps_from_copy(hw.ram_copy_gbps), "measured"
    else:
        ram_gbps, ram_source = RAM_DEFAULT_GBPS, "default"
    return Bandwidth(gpu_gbps, gpu_source, gpu_name, ram_gbps, ram_source)


def describe(bw: Bandwidth) -> list[str]:
    if bw.gpu_source == "guess":
        gpu = f"GPU about {bw.gpu_gbps:.0f} GB/s (card not in the table: guess)"
    elif bw.gpu_source == "unified":
        gpu = f"GPU about {bw.gpu_gbps:.0f} GB/s (shared memory, {bw.gpu_name})"
    else:
        gpu = f"GPU {bw.gpu_gbps:.0f} GB/s ({bw.gpu_name}, published spec)"
    if bw.ram_source == "measured":
        ram = f"RAM about {bw.ram_gbps:.0f} GB/s (measured on this machine)"
    else:
        ram = f"RAM about {bw.ram_gbps:.0f} GB/s (default, not measured yet)"
    return [gpu, ram]
