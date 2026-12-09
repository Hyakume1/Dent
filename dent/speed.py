"""Estimate how many tokens per second a chat model will produce on this computer.

Generating one token reads the model's active weights once. Speed is limited by
how fast those bytes can be read: from GPU memory when they sit there, from
system RAM when they do not. So the estimate is:

    seconds per token = active bytes * (share in RAM / RAM speed + share on GPU / GPU speed)

The two speeds below are rough. The RAM figure and the 27B / 35B-A3B numbers
were measured on the owner's RTX 4070 + Ryzen 7 3700X box: about 5 tokens/s for
the dense Qwen3.8 27B with part of it in RAM, and about 47 tokens/s for the
Qwen3.6 35B-A3B mixture-of-experts. Treat the result as a guide, not a promise.
"""

from __future__ import annotations

from .catalog import ChatModel
from .hardware import Hardware

GIB = 2**30
GPU_OVERHEAD_GIB = 1.5   # the same allowance as recommend.py: KV cache and buffers
RAM_GBPS = 35.0          # measured system RAM read speed on the owner's machine (GB/s)
GPU_GBPS = {"nvidia": 450.0, "amd": 400.0, "apple": 250.0}
GPU_GBPS_DEFAULT = 300.0
# Mixture-of-experts models read fewer bytes per token than their size, but in practice
# the expert cache hits less often. Calibrated so the 35B-A3B lands near the measured 47 tokens/s.
MOE_CACHE_FACTOR = 1.3


def _gpu_gbps(hw: Hardware) -> float:
    if hw.gpu is None:
        return GPU_GBPS_DEFAULT
    if hw.gpu.unified:
        return GPU_GBPS["apple"]
    name = hw.gpu.name.lower()
    if "nvidia" in name or "geforce" in name or "rtx" in name or "gtx" in name:
        return GPU_GBPS["nvidia"]
    if "amd" in name or "radeon" in name:
        return GPU_GBPS["amd"]
    return GPU_GBPS_DEFAULT


def estimate_tokens_per_second(model: ChatModel, hw: Hardware) -> float:
    size_gib = model.size_bytes / GIB
    if hw.gpu is None:
        on_gpu = 0.0
    else:
        on_gpu = min(size_gib, max(hw.vram_gib - GPU_OVERHEAD_GIB, 0.0))
    ram_share = (size_gib - on_gpu) / size_gib
    gpu_share = 1.0 - ram_share

    bytes_per_token = size_gib * model.active_fraction
    if model.active_fraction < 1.0:
        bytes_per_token *= MOE_CACHE_FACTOR

    seconds = bytes_per_token * (ram_share / RAM_GBPS + gpu_share / _gpu_gbps(hw))
    return 1.0 / seconds if seconds > 0 else float("inf")
