#!/usr/bin/env bash
# Builds stable-diffusion.cpp's sd-cli into ~/stable-diffusion.cpp, which Dent looks in.
# Only needed for image models. Needs: git, cmake, a C++ compiler. With the CUDA toolkit (nvcc)
# it builds with NVIDIA GPU support.
set -euo pipefail

DIR="${SD_CPP_DIR:-$HOME/stable-diffusion.cpp}"
REPO="https://github.com/leejet/stable-diffusion.cpp.git"

# Prints the install command for the missing tools on this system (see DEPENDENCIES.md).
hint() {
  local id="" like=""
  if [ -r /etc/os-release ]; then
    id="$(. /etc/os-release && echo "${ID:-}")"
    like="$(. /etc/os-release && echo "${ID_LIKE:-}")"
  fi
  if [ "$(uname -s)" = "Darwin" ]; then
    echo "  macOS: xcode-select --install ; brew install cmake git"
  elif [[ "$id $like" == *arch* ]]; then
    echo "  sudo pacman -S --needed git cmake gcc make"
  elif [[ "$id $like" == *debian* || "$id $like" == *ubuntu* ]]; then
    echo "  sudo apt install git cmake g++ make"
  elif [[ "$id $like" == *fedora* || "$id $like" == *rhel* ]]; then
    echo "  sudo dnf install git cmake gcc-c++ make"
  else
    echo "  install git, cmake (3.14 or newer), a C++ compiler and make with your package manager"
  fi
}

missing=()
for tool in git cmake make; do
  command -v "$tool" >/dev/null 2>&1 || missing+=("$tool")
done
if ! command -v c++ >/dev/null 2>&1 && ! command -v g++ >/dev/null 2>&1 && ! command -v clang++ >/dev/null 2>&1; then
  missing+=("a C++ compiler (g++ or clang++)")
fi
if [ "${#missing[@]}" -gt 0 ]; then
  echo "Missing: ${missing[*]}" >&2
  echo "Install them, then run this script again. Commands for your system:" >&2
  hint >&2
  exit 1
fi

if [ ! -d "$DIR/.git" ]; then
  echo "Cloning stable-diffusion.cpp into $DIR"
  git clone --depth 1 --recurse-submodules "$REPO" "$DIR"
else
  echo "Updating stable-diffusion.cpp in $DIR"
  git -C "$DIR" pull --ff-only
  git -C "$DIR" submodule update --init --recursive
fi

CUDA_FLAG="-DSD_CUDA=OFF"
if command -v nvcc >/dev/null 2>&1; then
  CUDA_FLAG="-DSD_CUDA=ON"
  echo "CUDA toolkit found: building with NVIDIA GPU support."
else
  echo "No CUDA toolkit (nvcc): building for CPU only. Image generation will be very slow without a GPU."
fi

cmake -S "$DIR" -B "$DIR/build" -DCMAKE_BUILD_TYPE=Release "$CUDA_FLAG"
cmake --build "$DIR/build" --config Release -j "$(nproc 2>/dev/null || echo 4)" --target sd-cli

BIN="$DIR/build/bin/sd-cli"
if [ -x "$BIN" ]; then
  echo "Done: $BIN"
  echo "Dent finds it automatically. Check with: dent --check"
else
  echo "Build finished but sd-cli was not found at $BIN" >&2
  exit 1
fi
