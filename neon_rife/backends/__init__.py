"""Backend factory for NeonRIFE (Universal Tensor Core CUDA / TensorRT on NVIDIA; Metal/MPSGraph on Apple Silicon)."""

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
    acc_mode: str | None = None,
    autotune: bool | str | None = None,
) -> VfiBackend:
    """Create the appropriate hardware backend for the current platform.

    On NVIDIA Turing Tensor-Core (``sm_75``: RTX 20 / Quadro RTX / Tesla T4) and
    Ampere+ (``sm_80+``: RTX 30/40/50, L4, A100, H100, G4 and newer) GPUs,
    ``backend='auto'`` selects ``CudaFusedBackend`` (default ``acc_mode='fp16'``
    MMA accumulation with exact FP32 warp/blend; pass ``acc_mode='fp32'`` or set
    ``NEON_RIFE_ACC_MODE=fp32`` / legacy ``NEO_RIFE_ACC_MODE=fp32`` for strict
    FP32 MMA accumulation). Non-Tensor-Core
    ``sm_75`` GPUs (GTX 16 / MX / T400..T2000), pre-Turing GPUs, and ``.onnx``
    inputs fall back to ``CudaTrtBackend``.
    """
    choice = str(backend or "auto").strip().lower()
    if choice == "auto":
        if sys.platform == "darwin" and platform.machine() == "arm64":
            choice = "metal"
        else:
            # Prefer zero-compile universal Tensor Core backend on sm_75 TC / sm_80+ for standard RIFE v4.x;
            # seamlessly fall back to TensorRT on non-TC GPUs or ONNX / non-standard architectures.
            from .cuda_fused import CudaFusedBackend, FusedUnsupportedError

            try:
                return CudaFusedBackend(
                    weights_path,
                    spec=spec,
                    scale=scale,
                    cache_dir=cache_dir,
                    use_cuda_graph=use_cuda_graph,
                    acc_mode=acc_mode,
                    autotune=autotune,
                )
            except (FusedUnsupportedError, FileNotFoundError) as exc:
                # Re-raise if the weight file itself does not exist; fall back if fatbin or arch/model unsupported
                if isinstance(exc, FileNotFoundError) and not Path(weights_path).expanduser().is_file():
                    raise
                choice = "cuda_trt"

    if choice in ("fused", "cuda_fused", "tc"):
        from .cuda_fused import CudaFusedBackend

        return CudaFusedBackend(
            weights_path,
            spec=spec,
            scale=scale,
            cache_dir=cache_dir,
            use_cuda_graph=use_cuda_graph,
            acc_mode=acc_mode,
            autotune=autotune,
        )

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
        f"Unknown NeonRIFE backend {backend!r}. "
        "Expected 'auto', 'cuda_fused', 'cuda_trt', or 'metal'."
    )
