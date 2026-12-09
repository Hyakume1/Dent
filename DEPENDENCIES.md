# Dependencies

Nothing here is assumed to be installed. `dent --check` tests each item and says what is missing. Run it after installing.

## Required: Python

| Item | Version | Why | Installed by |
| --- | --- | --- | --- |
| Python | 3.11 or newer | runs Dent | your system |
| textual | 8.0 or newer | the terminal interface | `pip install -e .` |
| psutil | 5.9 or newer | RAM and CPU detection | `pip install -e .` |

For development (running the tests): `pytest` 8 or newer, installed by `pip install -e ".[dev]"`.

## Required for real speed tests: llama.cpp

Dent measures speed with `llama-bench` from llama.cpp. Without it, every speed is an estimate.

| Item | Version | Why |
| --- | --- | --- |
| git | any recent | downloads llama.cpp |
| cmake | 3.14 or newer | builds llama.cpp |
| C++ compiler (g++ or clang++) | any recent | builds llama.cpp |
| make or ninja | any | the build step cmake drives |

Build it with `scripts/install-llama-cpp.sh` (Linux and macOS) or `scripts/install-llama-cpp.ps1` (Windows). Each script checks the tools first and prints the install command for your system if one is missing. On Windows `make` is not needed; Visual Studio builds the program.

## Optional: GPU support

| Item | Why | Without it |
| --- | --- | --- |
| NVIDIA driver (`nvidia-smi`) | detects the GPU and its memory | Dent plans for CPU only, unless you type the GPU memory in Hardware and settings |
| CUDA toolkit (`nvcc`) | builds llama.cpp with NVIDIA GPU support | llama.cpp is built for CPU only, so measured speeds are much lower on a GPU machine |
| AMD driver (amdgpu, Linux) | reports AMD VRAM through sysfs | same as above |

Apple Silicon needs nothing extra: Dent reads the chip name with `sysctl`, which macOS provides.

## Install commands by system

Pick the line for your system and run it. Then run `dent --check`.

**Windows** (PowerShell, all tools from the Windows package manager)

```powershell
winget install --id Python.Python.3.12 -e
winget install --id Git.Git -e
winget install --id Kitware.CMake -e
winget install --id Microsoft.VisualStudio.2022.BuildTools -e --override "--add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```

Open a new PowerShell window after installing, so the new tools are on PATH. The Visual Studio Build Tools provide the C++ compiler. The CUDA toolkit (optional, for NVIDIA GPUs) comes from NVIDIA's website and must be installed after Visual Studio.

**Arch Linux**

```sh
sudo pacman -S --needed git cmake gcc make python python-pip
```

**Debian or Ubuntu**

```sh
sudo apt install git cmake g++ make python3 python3-venv python3-pip
```

**Fedora**

```sh
sudo dnf install git cmake gcc-c++ make python3 python3-pip
```

**macOS**

```sh
xcode-select --install
brew install cmake git python
```

**NVIDIA CUDA toolkit (optional):** install from NVIDIA's site or your distribution's package (`cuda` on Arch, `nvidia-cuda-toolkit` on Debian and Ubuntu). After installing, `nvcc --version` must work.

## Not needed

- No Hugging Face account. Every model Dent downloads is public.
- No llama.cpp Python bindings. Dent calls the `llama-bench` program directly.
