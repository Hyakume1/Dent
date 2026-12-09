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
    family: str
    file: ModelFile
    note: str
    # Rough capability score on a 1-10 scale, used to pick the smarter of two models.
    # It is a judgement from published results and from what the owner has run, not a benchmark.
    strength: float
    # Share of the weights read for each token. 1.0 for dense models. For a mixture-of-experts
    # model only the active experts are read: 3 of 35 billion for Qwen3.6-35B-A3B. The 0.06 used
    # there is tuned so the estimate matches the measured ~47 tokens/s on the owner's machine.
    active_fraction: float = 1.0

    @property
    def size_bytes(self) -> int:
        return self.file.size_bytes


@dataclass(frozen=True)
class ImageModel:
    key: str
    name: str
    family: str
    min_vram_gib: float  # below this the model is not offered
    files: tuple[ModelFile, ...]
    note: str
    # Rough image quality on a 1-10 scale, used to pick the best one a machine can run.
    quality: float

    @property
    def size_bytes(self) -> int:
        return sum(f.size_bytes for f in self.files)


def _gguf(repo: str, filename: str, size: int) -> ModelFile:
    return ModelFile(repo, filename, size)


CHAT_MODELS: tuple[ChatModel, ...] = (
    # Qwen 3.5
    ChatModel("qwen35-0.8b-q4", "Qwen3.5 0.8B (Q4_K_M)", "Qwen",
              _gguf("unsloth/Qwen3.5-0.8B-GGUF", "Qwen3.5-0.8B-Q4_K_M.gguf", 532_517_120),
              "Runs on almost anything. Simple answers only.", 1.0),
    ChatModel("qwen35-2b-q4", "Qwen3.5 2B (Q4_K_M)", "Qwen",
              _gguf("unsloth/Qwen3.5-2B-GGUF", "Qwen3.5-2B-Q4_K_M.gguf", 1_280_835_840),
              "Small and quick. Fine on a laptop.", 2.0),
    ChatModel("qwen35-4b-q4", "Qwen3.5 4B (Q4_K_M)", "Qwen",
              _gguf("unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B-Q4_K_M.gguf", 2_740_937_888),
              "Good everyday model for 6 GiB of GPU memory.", 3.0),
    ChatModel("qwen35-9b-q4", "Qwen3.5 9B (Q4_K_M)", "Qwen",
              _gguf("unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q4_K_M.gguf", 5_680_522_464),
              "Solid general model for 8 GiB of GPU memory.", 4.5),
    ChatModel("qwen35-9b-q6", "Qwen3.5 9B (Q6_K)", "Qwen",
              _gguf("unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q6_K.gguf", 7_458_301_152),
              "Same 9B model at higher quality. Wants about 10 GiB of GPU memory.", 4.6),
    # Qwen 3.6
    ChatModel("qwen36-35b-a3b-ud-q4", "Qwen3.6 35B-A3B (UD-Q4_K_M)", "Qwen",
              _gguf("unsloth/Qwen3.6-35B-A3B-GGUF", "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf", 22_134_528_992),
              "Mixture-of-experts: 35B total, about 3B active per token. Fast for its size; needs lots of RAM.",
              6.5, active_fraction=0.06),
    ChatModel("qwen36-27b-ud-q4", "Qwen3.6 27B (UD-Q4_K_XL)", "Qwen",
              _gguf("unsloth/Qwen3.6-27B-GGUF", "Qwen3.6-27B-UD-Q4_K_XL.gguf", 17_612_564_704),
              "Dense 27B. Reads all its weights for every token, so it is slow unless it fits on the GPU.", 6.8),
    # Qwen 3.8
    ChatModel("qwen38-27b-q4", "Qwen3.8 27B (UD-Q4_K_M)", "Qwen",
              _gguf("unsloth/Qwen3.8-27B-GGUF", "Qwen3.8-27B-UD-Q4_K_M.gguf", 16_564_259_744),
              "Dense 27B, the newest Qwen. Much more capable than the 35B-A3B, but slow on a home PC.", 7.5),
    # Gemma 3 and 4
    ChatModel("gemma3-4b-q4", "Gemma 3 4B (Q4_K_M)", "Gemma",
              _gguf("unsloth/gemma-3-4b-it-GGUF", "gemma-3-4b-it-Q4_K_M.gguf", 2_489_894_016),
              "Google's small model. Good at short answers and writing.", 3.0),
    ChatModel("gemma3-12b-q4", "Gemma 3 12B (Q4_K_M)", "Gemma",
              _gguf("unsloth/gemma-3-12b-it-GGUF", "gemma-3-12b-it-Q4_K_M.gguf", 7_300_778_336),
              "Mid-size Gemma. A good balance for 8-12 GiB of GPU memory.", 4.8),
    ChatModel("gemma3-27b-q4", "Gemma 3 27B (Q4_K_M)", "Gemma",
              _gguf("unsloth/gemma-3-27b-it-GGUF", "gemma-3-27b-it-Q4_K_M.gguf", 16_546_688_736),
              "Dense 27B Gemma. Strong writing; slow unless it fits on the GPU.", 6.0),
    ChatModel("gemma4-e4b-q4", "Gemma 4 E4B (Q4_K_M)", "Gemma",
              _gguf("unsloth/gemma-4-E4B-it-GGUF", "gemma-4-E4B-it-Q4_K_M.gguf", 4_977_171_584),
              "Small Gemma 4 for laptops and 6 GiB GPUs.", 3.6),
    ChatModel("gemma4-26b-a4b-q4", "Gemma 4 26B-A4B (UD-Q4_K_M)", "Gemma",
              _gguf("unsloth/gemma-4-26B-A4B-it-GGUF", "gemma-4-26B-A4B-it-UD-Q4_K_M.gguf", 16_947_541_728),
              "Mixture-of-experts: 26B total, about 4B active per token. Quick for its size.",
              6.4, active_fraction=0.15),
    # Llama
    ChatModel("llama32-3b-q4", "Llama 3.2 3B (Q4_K_M)", "Llama",
              _gguf("unsloth/Llama-3.2-3B-Instruct-GGUF", "Llama-3.2-3B-Instruct-Q4_K_M.gguf", 2_019_377_600),
              "Meta's small model. Quick and light.", 2.5),
    ChatModel("llama31-8b-q4", "Llama 3.1 8B (Q4_K_M)", "Llama",
              _gguf("unsloth/Llama-3.1-8B-Instruct-GGUF", "Llama-3.1-8B-Instruct-Q4_K_M.gguf", 4_920_739_200),
              "Widely used 8B model. Runs well on 6-8 GiB of GPU memory.", 4.0),
    ChatModel("llama33-70b-q4", "Llama 3.3 70B (Q4_K_M)", "Llama",
              _gguf("unsloth/Llama-3.3-70B-Instruct-GGUF", "Llama-3.3-70B-Instruct-Q4_K_M.gguf", 42_520_398_432),
              "Very capable, but needs about 45 GiB of memory. Only for workstations; slow on a home PC.", 8.0),
    # Mistral
    ChatModel("mistral-small32-24b-q4", "Mistral Small 3.2 24B (Q4_K_M)", "Mistral",
              _gguf("unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF",
                    "Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M.gguf", 14_333_922_848),
              "Strong all-rounder with a dense 24B. Good for coding and tools.", 6.2),
    # Phi
    ChatModel("phi4-mini-q4", "Phi-4 mini 3.8B (Q4_K_M)", "Phi",
              _gguf("unsloth/Phi-4-mini-instruct-GGUF", "Phi-4-mini-instruct-Q4_K_M.gguf", 2_491_874_272),
              "Microsoft's small model. Good at reasoning for its size.", 3.2),
    ChatModel("phi4-q4", "Phi-4 14B (Q4_K_M)", "Phi",
              _gguf("unsloth/phi-4-GGUF", "phi-4-Q4_K_M.gguf", 8_890_306_112),
              "Microsoft's 14B. Strong at maths and reasoning; fits 10 GiB of GPU memory.", 5.0),
    # DeepSeek (distilled reasoning model)
    ChatModel("deepseek-r1-qwen32-q4", "DeepSeek R1 Distill Qwen 32B (Q4_K_M)", "DeepSeek",
              _gguf("unsloth/DeepSeek-R1-Distill-Qwen-32B-GGUF",
                    "DeepSeek-R1-Distill-Qwen-32B-Q4_K_M.gguf", 19_851_335_584),
              "Reasoning model that thinks before it answers, so replies are slow. Dense 32B.", 6.5),
)

KLEIN_TEXT_ENCODER = ModelFile("unsloth/Qwen3-8B-GGUF", "Qwen3-8B-Q4_K_M.gguf", 5_027_784_512)
FLUX2_VAE = ModelFile("Comfy-Org/Flux-2-Dev", "split_files/vae/flux2-vae.safetensors", 336_213_556)

# The one image model Dent offers. It makes pictures from a prompt and edits a reference picture
# as a whole, so every configuration uses the same generation path.
IMAGE_MODELS: tuple[ImageModel, ...] = (
    ImageModel(
        "kontext-q4", "FLUX.1 Kontext (Q4_K_S)", "FLUX", 10.0,
        (
            ModelFile("QuantStack/FLUX.1-Kontext-dev-GGUF", "flux1-kontext-dev-Q4_K_S.gguf", 6_797_337_888),
            FLUX_CLIP_L,
            FLUX_T5_FP8,
            FLUX_VAE,
        ),
        "Edits a picture you give it: change the scene, clothes or style and keep the composition. "
        "Slow, about 28 steps.",
        quality=6.5,
    ),
    ImageModel(
        "klein-q5", "FLUX.2 klein 9B (Q5_K_S)", "FLUX.2", 10.0,
        (
            ModelFile("unsloth/FLUX.2-klein-9B-GGUF", "flux-2-klein-9b-Q5_K_S.gguf", 6_938_220_832),
            KLEIN_TEXT_ENCODER,
            FLUX2_VAE,
        ),
        "Quick pictures in 8 steps, and edits of a reference picture. Needs about 10 GiB of GPU memory.",
        quality=6.5,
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
