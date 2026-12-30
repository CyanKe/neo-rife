"""Root entrypoint when cloned into ``ComfyUI/custom_nodes/neon-rife``.

This file is intentionally NOT included in the PyPI wheel (``pyproject.toml``
only packages ``neon_rife`` and the ``neo_rife`` compatibility shim).
"""

from __future__ import annotations

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

_NODE_CLASS_MAPPINGS = None
_NODE_DISPLAY_NAME_MAPPINGS = None


def _load_mappings():
    global _NODE_CLASS_MAPPINGS, _NODE_DISPLAY_NAME_MAPPINGS
    if _NODE_CLASS_MAPPINGS is None:
        from neon_rife.comfy_nodes import NODE_CLASS_MAPPINGS as _ncm
        from neon_rife.comfy_nodes import NODE_DISPLAY_NAME_MAPPINGS as _ndm
        _NODE_CLASS_MAPPINGS = _ncm
        _NODE_DISPLAY_NAME_MAPPINGS = _ndm
    return _NODE_CLASS_MAPPINGS, _NODE_DISPLAY_NAME_MAPPINGS


def __getattr__(name: str):
    if name == "NODE_CLASS_MAPPINGS":
        ncm, _ = _load_mappings()
        return ncm
    if name == "NODE_DISPLAY_NAME_MAPPINGS":
        _, ndm = _load_mappings()
        return ndm
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS = _load_mappings()

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
