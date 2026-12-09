"""Entry point: `dent` opens the app; `dent --check` reports missing dependencies."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path


def ensure_command_on_path() -> None:
    """Link `dent` into ~/.local/bin the first time it runs from a venv, so it works from any folder.

    Only creates the link when `dent` is not already on PATH and nothing is in the way.
    Remove the link to undo it.
    """
    if shutil.which("dent") or os.name == "nt":
        return
    launched = Path(sys.argv[0]).resolve() if sys.argv and sys.argv[0] else None
    if launched is None or launched.name != "dent" or not launched.is_file():
        return  # started with `python -m dent`: there is no command to link
    bin_dir = Path.home() / ".local" / "bin"
    link = bin_dir / "dent"
    if not bin_dir.is_dir() or link.exists() or link.is_symlink():
        return
    try:
        link.symlink_to(launched)
    except OSError:
        return
    print(f"Linked the dent command into {bin_dir}. Open a new terminal to use it everywhere.", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    ensure_command_on_path()
    parser = argparse.ArgumentParser(prog="dent", description="Run local chat and image models.")
    parser.add_argument("--check", action="store_true", help="check dependencies and exit")
    parser.add_argument("open", nargs="?", choices=["chat"], help="open straight into chat")
    args = parser.parse_args(argv)

    if args.check:
        from .doctor import print_report

        return print_report()

    from .app import DentApp

    DentApp(open_chat=args.open == "chat").run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
