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
| Chat models | 20 models from Qwen 3.5, 3.6 and 3.8, Gemma 3 and 4, Llama 3.2, 3.1 and 3.3 (70B), Mistral Small 3.2, Phi-4 mini and 14B, and DeepSeek R1 Distill 32B. From 0.8B for a small laptop up to 70B for a workstation. |
| Image (optional) | Stable Diffusion 1.5 (4 GiB+ GPU), Stable Diffusion XL base (8 GiB+), Z-Image-Turbo Q4 (6 GiB+) and Q5 (10 GiB+), FLUX.1 schnell Q4 (10 GiB+) and Q8 (16 GiB+). Each comes with the files it needs. |

Choose for me (in Custom build) reads this computer's CPU, RAM, GPU and measured speeds. It picks a fast base model and a stronger, slower higher model that the computer can run.

The suggestion uses the GPU memory and system RAM it finds. Models that need more than that are skipped or marked "will not run here". Image generation is optional and off by default. Tick "Include an image model" in Custom build to add one. On CPU-only machines no image model is suggested.

## Requirements

The full list, with install commands for Arch, Debian/Ubuntu, Fedora and macOS, is in [DEPENDENCIES.md](DEPENDENCIES.md). Nothing is assumed to be installed: `dent --check` tests every item.

- **Python 3.11 or newer.**
- **llama.cpp's `llama-bench`.** Dent uses it to time models on your machine. Without it, Dent still works but every speed is an estimate. Install it with:

  ```sh
  scripts/install-llama-cpp.sh
  ```

  This needs `git`, `cmake` and a C++ compiler. If the CUDA toolkit (`nvcc`) is installed, the build uses NVIDIA GPU support. Dent looks for the binary on your PATH, in `~/llama.cpp/build*/bin`, or at the path you set on the Hardware screen.
- Optional: an NVIDIA driver (`nvidia-smi`) for GPU detection. AMD and Apple Silicon are detected too.

Check everything at any time with:

```sh
dent --check
```

## Install and run

### Prerequisites

- **Python 3.11 or newer.**
- **llama.cpp, built.** Dent runs models through it, so build it before installing Dent:

  ```sh
  bash scripts/install-llama-cpp.sh
  ```

  This needs git, cmake and a C++ compiler. The script lists what is missing and how to install it on your system.

### Install

From the Dent folder, run one command:

```sh
bash scripts/install.sh
```

It stops with instructions if llama.cpp is not built. Otherwise it creates the Python environment, installs Dent, and makes the `dent` command work from any folder. Then open a new terminal and run:

```sh
dent chat
```

Dent is being built for Linux. Windows support is paused for now.

Run `dent --check` at any time to see what is missing.

## Where things are stored

- Settings: `~/.config/dent/settings.json`.
- Models: `~/.local/share/dent/models`. Change it in *Hardware and settings*.

## Detection

- **NVIDIA**: `nvidia-smi`.
- **AMD on Linux**: the amdgpu sysfs VRAM figure.
- **Apple Silicon**: unified memory, treated as about 70% usable for the GPU.
- **Anything else** (Intel, and so on): not detected, so Dent plans for CPU only. Type the GPU memory into *Hardware and settings* to fix that.

## Tests

```sh
pip install -e ".[dev]"
pytest
```

The tests cover the recommendations for several machine types (GPU, CPU-only, low RAM, Apple unified memory, manual override), the downloader (fresh, resumed, mismatched, cancelled), and the screens themselves.
