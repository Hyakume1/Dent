"""Tokens per second for a chat model on this computer.

A measured speed (llama-bench on this machine, see runtime.py) is used as is.
Otherwise the speed is estimated from how fast the machine reads the model's
weights. The estimate is then scaled by a calibration factor taken from the
models this machine has measured, so one measurement corrects the rest.

Estimate: generating one token reads the model's active weights once, so
    seconds per token = active bytes * (share in RAM / RAM speed + share on GPU / GPU speed)
"""

from __future__ import annotations

from .bandwidth import resolve
from .catalog import CHAT_MODELS, ChatModel
from .hardware import Hardware

GIB = 2**30
GPU_OVERHEAD_GIB = 1.5   # the same allowance as recommend.py: KV cache and buffers
CALIBRATION_LIMITS = (0.2, 5.0)  # never scale an estimate by more than this, whatever the measurements say


def _raw_estimate(model: ChatModel, hw: Hardware) -> float:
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


def calibration(hw: Hardware) -> float:
    """Average of measured / estimated over the models measured on this machine. 1.0 when none."""
    ratios = []
    for model in CHAT_MODELS:
        measured = hw.speed_tests.get(model.key)
        if measured:
            raw = _raw_estimate(model, hw)
            if raw > 0:
                ratios.append(measured / raw)
    if not ratios:
        return 1.0
    factor = sum(ratios) / len(ratios)
    low, high = CALIBRATION_LIMITS
    return min(max(factor, low), high)


def estimate_tokens_per_second(model: ChatModel, hw: Hardware) -> float:
    if model.key in hw.speed_tests:
        return hw.speed_tests[model.key]
    return _raw_estimate(model, hw) * calibration(hw)


def speed_label(model: ChatModel, hw: Hardware) -> str:
    value = estimate_tokens_per_second(model, hw)
    if model.key in hw.speed_tests:
        return f"{value:.0f} tok/s measured"
    return f"~{value:.0f} tok/s est."
