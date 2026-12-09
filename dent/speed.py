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

from .bandwidth import resolve
from .catalog import ChatModel
from .hardware import Hardware

GIB = 2**30
GPU_OVERHEAD_GIB = 1.5   # the same allowance as recommend.py: KV cache and buffers


def estimate_tokens_per_second(model: ChatModel, hw: Hardware) -> float:
    """Estimated tokens/s. Uses the table and measurements in bandwidth.py; see its docstring for sources."""
    size_gib = model.size_bytes / GIB
    bw = resolve(hw)
    if hw.gpu is None:
        on_gpu = 0.0
    else:
        on_gpu = min(size_gib, max(hw.vram_gib - GPU_OVERHEAD_GIB, 0.0))
    ram_share = (size_gib - on_gpu) / size_gib
    gpu_share = 1.0 - ram_share

    bytes_per_token = size_gib * model.active_fraction
    seconds = bytes_per_token * (ram_share / bw.ram_gbps + gpu_share / bw.gpu_gbps if gpu_share else ram_share / bw.ram_gbps)
    return 1.0 / seconds if seconds > 0 else float("inf")
