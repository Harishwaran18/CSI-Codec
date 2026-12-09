"""``python -m csicodec`` entry point."""

from __future__ import annotations

import sys

from csicodec.cli import main

if __name__ == "__main__":
    sys.exit(main())
