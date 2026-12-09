#!/usr/bin/env bash
# Installs Dent: a Python environment, the dent command, and a dependency check.
# Run it once from the Dent folder:  bash scripts/install.sh
# Afterwards, `dent` works from any folder.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
venv="${DENT_VENV:-$HOME/.local/share/dent-venv}"
bin_dir="$HOME/.local/bin"

say() { printf '\n==> %s\n' "$*"; }

say "Checking Python"
if ! command -v python3 >/dev/null 2>&1; then
    echo "python3 is not installed. Install Python 3.11 or newer, then run this again." >&2
    exit 1
fi
if ! python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'; then
    echo "Dent needs Python 3.11 or newer. You have $(python3 --version)." >&2
    exit 1
fi

say "Checking the prerequisite: llama.cpp"
shopt -s nullglob
llama_found=""
for candidate in "$HOME"/llama.cpp/build*/bin/llama-bench; do llama_found="$candidate"; done
if [ -z "$llama_found" ] && command -v llama-bench >/dev/null 2>&1; then llama_found="$(command -v llama-bench)"; fi
if [ -z "$llama_found" ]; then
    cat >&2 <<MSG
llama.cpp is not built yet. Dent needs it before it can run.
Build it first, then run this installer again:

  bash scripts/install-llama-cpp.sh

(see DEPENDENCIES.md for the tools it needs)
MSG
    exit 1
fi
echo "Found llama-bench: $llama_found"

say "Creating the environment in $venv"
python3 -m venv "$venv"
"$venv/bin/python" -m pip install --quiet --upgrade pip

say "Installing Dent and its Python packages"
"$venv/bin/python" -m pip install --quiet -e "$repo"

say "Making the dent command available everywhere"
mkdir -p "$bin_dir"
ln -sfn "$venv/bin/dent" "$bin_dir/dent"
echo "Linked $bin_dir/dent"

say "Checking the rest of the requirements"
"$venv/bin/dent" --check || echo "Some requirements are missing (marked above). See DEPENDENCIES.md."

case ":$PATH:" in
    *":$bin_dir:"*) ;;
    *) echo; echo "Note: $bin_dir is not on your PATH. Add this line to your shell profile:"
       echo "  export PATH=\"$bin_dir:\$PATH\"" ;;
esac

say "Done. Open a new terminal and run:  dent chat"
