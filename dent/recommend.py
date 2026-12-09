"""Turn a Hardware reading into suggestions. Pure functions, no UI, easy to test.

Fit levels for a chat model:
  gpu    everything fits in GPU memory                     (fastest)
  split  part of the model waits in system RAM              (slower)
  cpu    no usable GPU; the model runs from system RAM      (slowest)
  no     it will not fit in the memory this machine has
"""

from __future__ import annotations

from dataclasses import dataclass

from .catalog import CHAT_MODELS, IMAGE_MODELS, ChatModel, ImageModel
from .hardware import Hardware

GIB = 2**30
GPU_OVERHEAD_GIB = 1.5   # KV cache and buffers on top of the weights
SPLIT_OVERHEAD_GIB = 4.0 # the same, when some layers are in RAM
CPU_OVERHEAD_GIB = 1.0
RAM_USABLE = 0.6         # share of system RAM we let a model take (the rest is for the OS and apps)


@dataclass(frozen=True)
class ChatFit:
    level: str  # gpu | split | cpu | no
    reason: str

    @property
    def usable(self) -> bool:
        return self.level != "no"


def chat_fit(model: ChatModel, hw: Hardware) -> ChatFit:
    size = model.size_bytes / GIB
    vram, ram = hw.vram_gib, hw.ram_gib
    if hw.gpu is not None and vram >= size + GPU_OVERHEAD_GIB:
        return ChatFit("gpu", f"fits in {vram:.1f} GiB of GPU memory")
    if hw.gpu is not None and vram + RAM_USABLE * ram >= size + SPLIT_OVERHEAD_GIB:
        return ChatFit("split", "runs with some layers in system RAM: slower")
    if hw.gpu is None and RAM_USABLE * ram >= size + CPU_OVERHEAD_GIB:
        return ChatFit("cpu", "runs on the CPU from system RAM: slow")
    return ChatFit("no", f"needs about {size + GPU_OVERHEAD_GIB:.1f} GiB, this machine is too small")


def image_fit(model: ImageModel, hw: Hardware) -> ChatFit:
    if hw.gpu is not None and hw.vram_gib >= model.min_vram_gib:
        return ChatFit("gpu", f"runs on the GPU ({model.min_vram_gib:.0f} GiB or more)")
    return ChatFit(
        "no",
        f"needs a GPU with at least {model.min_vram_gib:.0f} GiB; "
        "image generation on the CPU is too slow to be useful",
    )


_RANK = {"gpu": 3, "split": 2, "cpu": 1, "no": 0}


@dataclass(frozen=True)
class Recommendation:
    base: ChatModel | None
    higher: ChatModel | None
    image: ImageModel | None
    notes: tuple[str, ...]


def _largest(fits: list[tuple], minimum_rank: int):
    """The biggest model whose fit is at least `minimum_rank`. Ties on size go to the faster fit."""
    usable = [(m, f) for m, f in fits if _RANK[f.level] >= minimum_rank]
    if not usable:
        return None
    return max(usable, key=lambda mf: (mf[0].size_bytes, _RANK[mf[1].level]))[0]


def recommend(hw: Hardware) -> Recommendation:
    notes: list[str] = []

    base_fits = [(m, chat_fit(m, hw)) for m in CHAT_MODELS if m.tier == "base"]
    # Base: prefer the biggest model that fits fully on the GPU; otherwise the biggest that runs at all.
    base = _largest(base_fits, _RANK["gpu"]) or _largest(base_fits, _RANK["cpu"])
    if base is None:
        notes.append("Not even the smallest chat model fits this machine. Check the RAM figure in Settings.")

    higher_fits = [(m, chat_fit(m, hw)) for m in CHAT_MODELS if m.tier == "higher"]
    # Higher: the biggest usable model, but never smaller than the base pick.
    higher = _largest(higher_fits, _RANK["split"] if hw.gpu else _RANK["cpu"])
    if higher is not None and base is not None and higher.size_bytes <= base.size_bytes:
        higher = None
    if higher is None:
        notes.append("No larger chat model is practical here; a second, bigger model is skipped.")
    elif hw.gpu is None or chat_fit(higher, hw).level == "split":
        notes.append(f"{higher.name} runs partly from system RAM here, so it will be slower than the base model.")

    image_fits = [(m, image_fit(m, hw)) for m in IMAGE_MODELS]
    image = _largest(image_fits, _RANK["gpu"])
    if image is None:
        notes.append("Image generation is skipped: it needs a GPU with at least 6 GiB of memory.")

    return Recommendation(base=base, higher=higher, image=image, notes=tuple(notes))
