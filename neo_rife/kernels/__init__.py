"""Prebuilt multi-architecture CUDA kernels for NeoRIFE."""

from __future__ import annotations

from pathlib import Path

__all__ = [
    "KERNELS_DIR",
    "FATBIN_PATH",
    "CU_PATH",
    "TC_FATBIN_PATH",
    "TC_CU_PATH",
    "load_fatbin_bytes",
    "load_tc_fatbin_bytes",
]

KERNELS_DIR = Path(__file__).resolve().parent
FATBIN_PATH = KERNELS_DIR / "neo_rife_kernels.fatbin"
CU_PATH = KERNELS_DIR / "neo_rife_kernels.cu"
TC_FATBIN_PATH = KERNELS_DIR / "neo_rife_tc_kernels.fatbin"
TC_CU_PATH = KERNELS_DIR / "neo_rife_tc_kernels.cu"


def load_fatbin_bytes() -> bytes:
    """Return the precompiled multi-arch CUDA utility fatbin payload (sm_75..sm_120)."""
    if not FATBIN_PATH.is_file():
        raise FileNotFoundError(
            f"Precompiled CUDA fatbin not found at {FATBIN_PATH}. "
            "Rebuild it from neo_rife_kernels.cu using nvcc."
        )
    return FATBIN_PATH.read_bytes()


def load_tc_fatbin_bytes() -> bytes:
    """Return the precompiled universal Tensor Core fatbin payload (sm_75..sm_120)."""
    if not TC_FATBIN_PATH.is_file():
        raise FileNotFoundError(
            f"Precompiled Tensor Core fatbin not found at {TC_FATBIN_PATH}. "
            "Rebuild it from neo_rife_tc_kernels.cu using nvcc."
        )
    return TC_FATBIN_PATH.read_bytes()
