"""Entry point: `dent` or `python -m dent`."""

from __future__ import annotations

import sys


def main() -> int:
    from .app import DentApp

    DentApp().run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
