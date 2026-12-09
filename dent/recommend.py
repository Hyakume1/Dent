"""Turn a Hardware reading into suggestions. Pure functions, no UI, easy to test.

Fit levels for a chat model:
  gpu    everything fits in GPU memory                     (fastest)
  split  part of the model waits in system RAM              (slower)
  cpu    no usable GPU; the model runs from system RAM      (slowest)
  no     it will not fit in the memory this machine has

Choosing the pair:
  base    the most capable model that still runs at BASE_MIN_TOKENS or faster: the everyday model.
  higher  a clearly more capable model (at least HIGHER_MARGIN stronger than base) that still
          runs at HIGHER_MIN_TOKENS or faster: slower, but the one to use when quality matters.
"""

from __future__ import annotations

from dataclasses import dataclass

from .catalog import CHAT_MODELS, IMAGE_MODELS, ChatModel, ImageModel
from .hardware import Hardware
from .speed import estimate_tokens_per_second

GIB = 2**30
GPU_OVERHEAD_GIB = 1.5   # KV cache and buffers on top of the weights
SPLIT_OVERHEAD_GIB = 4.0 # the same, when some layers are in RAM
CPU_OVERHEAD_GIB = 1.0
RAM_USABLE = 0.6         # share of system RAM we let a model take (the rest is for the OS and apps)

BASE_MIN_TOKENS = 15.0   # "decently fast"
HIGHER_MIN_TOKENS = 3.0  # slow, but still usable for a question you wait on
HIGHER_MARGIN = 0.5      # the higher model must be this much stronger than the base one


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


def best_image_model(hw: Hardware) -> ImageModel | None:
    """The highest-quality image model this machine can run, or None. Image generation is optional."""
    usable = [m for m in IMAGE_MODELS if image_fit(m, hw).usable]
    if not usable:
        return None
    return max(usable, key=lambda m: (m.quality, m.size_bytes))


@dataclass(frozen=True)
class Candidate:
    model: ChatModel
    tokens_per_second: float


@dataclass(frozen=True)
class Recommendation:
    base: ChatModel | None
    higher: ChatModel | None
    image: ImageModel | None
    base_tokens_per_second: float | None
    higher_tokens_per_second: float | None
    notes: tuple[str, ...]


def usable_chat_models(hw: Hardware) -> list[Candidate]:
    return [
        Candidate(m, estimate_tokens_per_second(m, hw))
        for m in CHAT_MODELS
        if chat_fit(m, hw).usable
    ]


def _pick_pair(usable: list[Candidate]) -> tuple[Candidate | None, Candidate | None, str | None]:
    """Base and higher together. Try the strongest fast models as base first, and keep the first
    base that still leaves a clearly stronger higher model. Otherwise take the strongest fast base alone."""
    fast = sorted(
        (c for c in usable if c.tokens_per_second >= BASE_MIN_TOKENS),
        key=lambda c: (c.model.strength, c.tokens_per_second),
        reverse=True,
    )
    for base in fast:
        higher = _pick_higher(usable, base)
        if higher is not None:
            return base, higher, None
    if fast:
        return fast[0], None, None
    if usable:
        fastest = max(usable, key=lambda c: c.tokens_per_second)
        return fastest, _pick_higher(usable, fastest), (
            f"No model reaches {BASE_MIN_TOKENS:.0f} tokens/s here, so the base is the fastest one that fits."
        )
    return None, None, "Not even the smallest chat model fits this machine. Check the RAM figure in Settings."


def _pick_higher(usable: list[Candidate], base: Candidate | None) -> Candidate | None:
    if base is None:
        return None
    options = [
        c for c in usable
        if c.model.key != base.model.key
        and c.model.strength >= base.model.strength + HIGHER_MARGIN
        and c.tokens_per_second >= HIGHER_MIN_TOKENS
    ]
    if not options:
        return None
    return max(options, key=lambda c: (c.model.strength, c.model.size_bytes))


def recommend(hw: Hardware) -> Recommendation:
    notes: list[str] = []
    usable = usable_chat_models(hw)

    base, higher, base_note = _pick_pair(usable)
    if base_note:
        notes.append(base_note)

    if higher is None:
        notes.append("No clearly stronger model runs at a usable speed here, so no higher model is suggested.")

    image = best_image_model(hw)
    if image is None:
        notes.append("No image model fits this machine, so image generation is left off. It is optional.")
    else:
        notes.append(f"Image generation is optional. {image.name} would run here; tick the box in Custom build to include it.")

    return Recommendation(
        base=base.model if base else None,
        higher=higher.model if higher else None,
        image=image,
        base_tokens_per_second=base.tokens_per_second if base else None,
        higher_tokens_per_second=higher.tokens_per_second if higher else None,
        notes=tuple(notes),
    )
