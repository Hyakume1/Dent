"""Entry point: `dent` opens the app; `dent --check` reports missing dependencies."""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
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
