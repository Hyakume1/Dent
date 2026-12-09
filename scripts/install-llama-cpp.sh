#!/usr/bin/env bash
# Builds llama.cpp's llama-bench (and llama-server) into ~/llama.cpp, which Dent looks in.
# Needs: git, cmake, a C++ compiler. With the CUDA toolkit (nvcc) it builds with NVIDIA GPU support.
set -euo pipefail

DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"
REPO="https://github.com/ggml-org/llama.cpp.git"

for tool in git cmake make; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "missing: $tool. Install it with your package manager, then run this again." >&2
    exit 1
  fi
done
if ! command -v c++ >/dev/null 2>&1 && ! command -v g++ >/dev/null 2>&1; then
  echo "missing: a C++ compiler (g++ or clang++)." >&2
  exit 1
fi

if [ ! -d "$DIR/.git" ]; then
  echo "Cloning llama.cpp into $DIR"
  git clone --depth 1 "$REPO" "$DIR"
else
  echo "Updating llama.cpp in $DIR"
  git -C "$DIR" pull --ff-only
fi

CUDA_FLAG="-DGGML_CUDA=OFF"
if command -v nvcc >/dev/null 2>&1; then
  CUDA_FLAG="-DGGML_CUDA=ON"
  echo "CUDA toolkit found: building with NVIDIA GPU support."
else
  echo "No CUDA toolkit (nvcc): building for CPU only. Install CUDA for NVIDIA GPU speed."
fi

cmake -S "$DIR" -B "$DIR/build-dent" -DCMAKE_BUILD_TYPE=Release "$CUDA_FLAG"
cmake --build "$DIR/build-dent" --config Release -j "$(nproc 2>/dev/null || echo 4)" --target llama-bench llama-server

BIN="$DIR/build-dent/bin/llama-bench"
if [ -x "$BIN" ]; then
  echo "Done: $BIN"
  echo "Dent finds it automatically. Check with: dent --check"
else
  echo "Build finished but llama-bench was not found at $BIN" >&2
  exit 1
fi
