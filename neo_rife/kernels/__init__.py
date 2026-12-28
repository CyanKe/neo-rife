"""Prebuilt multi-architecture CUDA kernels for NeoRIFE."""

from __future__ import annotations

from pathlib import Path

__all__ = ["KERNELS_DIR", "FATBIN_PATH", "CU_PATH", "load_fatbin_bytes"]

KERNELS_DIR = Path(__file__).resolve().parent
FATBIN_PATH = KERNELS_DIR / "neo_rife_kernels.fatbin"
CU_PATH = KERNELS_DIR / "neo_rife_kernels.cu"


def load_fatbin_bytes() -> bytes:
    """Return the precompiled multi-arch CUDA fatbin payload."""
    if not FATBIN_PATH.is_file():
        raise FileNotFoundError(
            f"Precompiled CUDA fatbin not found at {FATBIN_PATH}. "
            "Rebuild it from neo_rife_kernels.cu using nvcc."
        )
    return FATBIN_PATH.read_bytes()
