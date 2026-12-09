# Dent

Based of the character Harvery Dent, this project will emulate my own local AI setup which hosts 2 AI's with different capabilities.

Dent is a terminal app for running local AI on your own computer. It checks what your computer has, suggests a configuration that fits it, and downloads the models for you.

## What it does now

- **Main menu** with the configurations for this computer: a computed *Recommended* one plus *Light*, *Balanced* and *Max quality* presets. Each shows how it will run here.
- **Custom build**: pick one base chat model, one higher chat model and one image model. Models that will not run on your computer are marked.
- **Hardware and settings**: shows detected CPU, RAM, GPU memory and free disk. You can type in your own GPU memory if detection is wrong, and choose where models are stored.
- **Downloads**: fetches only the files that are missing, from public Hugging Face repos. Downloads resume if interrupted.

Chat and image generation are not wired up yet. This is the menu and the download step.

## Models

| Role | Choices |
| --- | --- |
| Base chat | Qwen3.5 0.8B, 2B, 4B, 9B (Q4_K_M and 9B Q6_K) |
| Higher chat | Qwen3.6 27B (dense), Qwen3.6 35B-A3B (mixture-of-experts) |
| Image | Z-Image-Turbo Q4_K_S (6 GiB+ GPU) or Q5_K_S (10 GiB+ GPU), with its text encoder and VAE |

The suggestion uses the GPU memory and system RAM it finds. Models that need more than that are skipped or marked "will not run here". Image generation needs a GPU with at least 6 GiB; on CPU-only machines it is skipped.

## Install and run

Requires Python 3.11 or newer.

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -e .
dent
```

Or run it without installing: `python -m dent`.

## Where things are stored

- Settings: `~/.config/dent/settings.json` on Linux (`%APPDATA%\Dent` on Windows, `~/Library/Application Support/Dent` on macOS).
- Models: `~/.local/share/dent/models` on Linux (`%LOCALAPPDATA%\Dent\models` on Windows). Change it in *Hardware and settings*.

## Detection

- **NVIDIA**: `nvidia-smi`.
- **AMD on Linux**: the amdgpu sysfs VRAM figure.
- **Apple Silicon**: unified memory, treated as about 70% usable for the GPU.
- **Anything else** (Intel, AMD on Windows, and so on): not detected, so Dent plans for CPU only. Type the GPU memory into *Hardware and settings* to fix that.

## Tests

```sh
pip install -e ".[dev]"
pytest
```

The tests cover the recommendations for several machine types (GPU, CPU-only, low RAM, Apple unified memory, manual override), the downloader (fresh, resumed, mismatched, cancelled), and the screens themselves.
