"""Backend factory for NeoRIFE (CUDA/TensorRT on NVIDIA; native Metal/MPSGraph on Apple Silicon)."""

from __future__ import annotations

from pathlib import Path
import platform
import sys

from .base import VfiBackend
from ..spec import RifeSpec

__all__ = ["VfiBackend", "create_backend"]


def create_backend(
    weights_path: str | Path,
    *,
    backend: str = "auto",
    spec: str | RifeSpec | None = None,
    scale: str | float = "auto",
    cache_dir: str | Path | None = None,
    use_cuda_graph: bool = True,
) -> VfiBackend:
    """Create the appropriate hardware backend for the current platform."""
    choice = str(backend or "auto").strip().lower()
    if choice == "auto":
        if sys.platform == "darwin" and platform.machine() == "arm64":
            choice = "metal"
        else:
            choice = "cuda_trt"

    if choice in ("cuda", "trt", "cuda_trt", "tensorrt"):
        from .cuda_trt import CudaTrtBackend

        return CudaTrtBackend(
            weights_path,
            spec=spec,
            scale=scale,
            cache_dir=cache_dir,
            use_cuda_graph=use_cuda_graph,
        )

    if choice in ("metal", "mps", "mpsgraph"):
        from .metal import MetalBackend

        return MetalBackend(
            weights_path,
            spec=spec,
            scale=scale,
            cache_dir=cache_dir,
            use_cuda_graph=use_cuda_graph,
        )

    raise ValueError(
        f"Unknown NeoRIFE backend {backend!r}. Expected 'auto', 'cuda_trt', or 'metal'."
    )
