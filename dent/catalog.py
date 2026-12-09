"""What Dent can download. Every file is a public Hugging Face file, no login needed.

Sizes are the exact byte counts reported by Hugging Face. They drive both the
"will it fit" check and the download size shown to the user.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelFile:
    repo: str
    filename: str
    size_bytes: int

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/main/{self.filename}"


@dataclass(frozen=True)
class ChatModel:
    key: str
    name: str
    tier: str  # "base" or "higher"
    file: ModelFile
    note: str
    moe: bool = False  # mixture-of-experts: only a few parameters work per token

    @property
    def size_bytes(self) -> int:
        return self.file.size_bytes


@dataclass(frozen=True)
class ImageModel:
    key: str
    name: str
    min_vram_gib: float  # below this the model is not offered
    files: tuple[ModelFile, ...]
    note: str

    @property
    def size_bytes(self) -> int:
        return sum(f.size_bytes for f in self.files)


CHAT_MODELS: tuple[ChatModel, ...] = (
    ChatModel(
        "qwen35-0.8b-q4", "Qwen3.5 0.8B (Q4_K_M)", "base",
        ModelFile("unsloth/Qwen3.5-0.8B-GGUF", "Qwen3.5-0.8B-Q4_K_M.gguf", 532_517_120),
        "Runs on almost anything. Simple answers only.",
    ),
    ChatModel(
        "qwen35-2b-q4", "Qwen3.5 2B (Q4_K_M)", "base",
        ModelFile("unsloth/Qwen3.5-2B-GGUF", "Qwen3.5-2B-Q4_K_M.gguf", 1_280_835_840),
        "Small and quick. Fine on a laptop.",
    ),
    ChatModel(
        "qwen35-4b-q4", "Qwen3.5 4B (Q4_K_M)", "base",
        ModelFile("unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B-Q4_K_M.gguf", 2_740_937_888),
        "Good everyday model for 6-8 GiB of GPU memory.",
    ),
    ChatModel(
        "qwen35-9b-q4", "Qwen3.5 9B (Q4_K_M)", "base",
        ModelFile("unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q4_K_M.gguf", 5_680_522_464),
        "Solid general model for 8-12 GiB of GPU memory.",
    ),
    ChatModel(
        "qwen35-9b-q6", "Qwen3.5 9B (Q6_K)", "base",
        ModelFile("unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q6_K.gguf", 7_458_301_152),
        "Same 9B model at higher quality. Wants about 10 GiB of GPU memory.",
    ),
    ChatModel(
        "qwen36-27b-ud-q4", "Qwen3.6 27B (UD-Q4_K_XL)", "higher",
        ModelFile("unsloth/Qwen3.6-27B-GGUF", "Qwen3.6-27B-UD-Q4_K_XL.gguf", 17_612_564_704),
        "Dense 27B. Smarter, but slow unless it fits on the GPU.",
    ),
    ChatModel(
        "qwen36-35b-a3b-ud-q4", "Qwen3.6 35B-A3B (UD-Q4_K_M)", "higher",
        ModelFile("unsloth/Qwen3.6-35B-A3B-GGUF", "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf", 22_134_528_992),
        "Mixture-of-experts: 35B total, about 3B active per token. Fast for its size; needs lots of RAM.",
        moe=True,
    ),
)

ZIMAGE_TEXT_ENCODER_Q4 = ModelFile("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf", 2_497_281_312)
ZIMAGE_TEXT_ENCODER_Q5 = ModelFile("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q5_K_M.gguf", 2_889_514_272)
ZIMAGE_VAE = ModelFile("Comfy-Org/Z-Image-Turbo", "split_files/vae/ae.safetensors", 335_304_388)

IMAGE_MODELS: tuple[ImageModel, ...] = (
    ImageModel(
        "zimage-turbo-q4", "Z-Image-Turbo (Q4_K_S)", 6.0,
        (
            ModelFile("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_S.gguf", 4_712_702_016),
            ZIMAGE_TEXT_ENCODER_Q4,
            ZIMAGE_VAE,
        ),
        "Image generation for 6-9 GiB of GPU memory. Smaller, a little less detail.",
    ),
    ImageModel(
        "zimage-turbo-q5", "Z-Image-Turbo (Q5_K_S)", 10.0,
        (
            ModelFile("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q5_K_S.gguf", 5_239_311_936),
            ZIMAGE_TEXT_ENCODER_Q5,
            ZIMAGE_VAE,
        ),
        "Recommended when you have 10 GiB of GPU memory or more.",
    ),
)


def chat_model(key: str) -> ChatModel:
    for m in CHAT_MODELS:
        if m.key == key:
            return m
    raise KeyError(f"unknown chat model: {key}")


def image_model(key: str) -> ImageModel:
    for m in IMAGE_MODELS:
        if m.key == key:
            return m
    raise KeyError(f"unknown image model: {key}")
