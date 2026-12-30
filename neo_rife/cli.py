"""Legacy ``python -m neo_rife.cli`` compatibility shim forwarding to ``neon_rife.cli``."""

from __future__ import annotations

import sys

from neon_rife.cli import *  # noqa: F401,F403
from neon_rife.cli import main

if __name__ == "__main__":
    sys.exit(main())
