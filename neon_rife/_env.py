"""Shared environment variable lookup for NeonRIFE (``NEON_RIFE_*`` with legacy ``NEO_RIFE_*`` fallback)."""

from __future__ import annotations

import os

__all__ = ["env_get"]


def env_get(suffix: str, default: str = "") -> str:
    """Return ``NEON_RIFE_<suffix>`` if set and non-empty, else legacy ``NEO_RIFE_<suffix>``, else ``default``."""
    val = os.environ.get(f"NEON_RIFE_{suffix}")
    if val is not None and val.strip() != "":
        return val
    legacy = os.environ.get(f"NEO_RIFE_{suffix}")
    if legacy is not None and legacy.strip() != "":
        return legacy
    return default
