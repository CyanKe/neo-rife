"""NeonRIFE: Zero-PyTorch, zero-TensorRT, zero-CuPy universal RIFE 4.x engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from .backends import VfiBackend, create_backend
from .hub import (
    DEFAULT_MODEL,
    MODEL_REGISTRY,
    ModelAsset,
    download_model,
    list_models,
    resolve_weights_path,
)
from .spec import (
    MODEL_SPECS,
    RifeSpec,
    compute_pad_dims,
    compute_work_dims,
    infer_spec_from_state_dict,
    spec_for,
)
from .weights import load_weights_to_split_onnx

__version__ = "0.5.2"

__all__ = [
    "NeonRife",
    "NeoRife",
    "DEFAULT_MODEL",
    "MODEL_REGISTRY",
    "ModelAsset",
    "download_model",
    "list_models",
    "resolve_weights_path",
    "RifeSpec",
    "MODEL_SPECS",
    "VfiBackend",
    "load_weights_to_split_onnx",
    "compute_pad_dims",
    "compute_work_dims",
    "infer_spec_from_state_dict",
    "spec_for",
    "__version__",
]


class NeonRife:
    """High-level RIFE 4.x video frame interpolation engine.

    Accepts ``.pth`` / ``.pkl`` / ``.safetensors`` / ``.onnx`` weights with zero
    PyTorch, zero CuPy, and (on NVIDIA ``sm_75`` TC / ``sm_80+`` & Apple Silicon)
    zero TensorRT/ONNX dependency. Supports arbitrary unpadded resolutions,
    numpy arrays, CuPy/Numba CUDA arrays (``__cuda_array_interface__``), and
    PyTorch tensors (zero-copy when on CUDA).
    """

    def __init__(
        self,
        weights_path: str | Path = DEFAULT_MODEL,
        *,
        spec: str | RifeSpec | None = None,
        scale: str | float = "auto",
        backend: str = "auto",
        cache_dir: str | Path | None = None,
        use_cuda_graph: bool = True,
        acc_mode: str | None = None,
        autotune: bool | str | None = None,
    ):
        self.weights_path = resolve_weights_path(weights_path, cache_dir=cache_dir)
        self._backend: VfiBackend = create_backend(
            self.weights_path,
            backend=backend,
            spec=spec,
            scale=scale,
            cache_dir=cache_dir,
            use_cuda_graph=use_cuda_graph,
            acc_mode=acc_mode,
            autotune=autotune,
        )

    @property
    def backend(self) -> VfiBackend:
        return self._backend

    @property
    def spec(self) -> RifeSpec:
        return self._backend.spec  # type: ignore[attr-defined]

    @property
    def encode_hits(self) -> int:
        return getattr(self._backend, "encode_hits", 0)

    @property
    def encode_runs(self) -> int:
        return getattr(self._backend, "encode_runs", 0)

    def interpolate_pair(
        self,
        img0: Any,
        img1: Any,
        timesteps: float | Sequence[float] = 0.5,
        *,
        t_map: Any = None,
        out: Any = None,
        stream: int | None = None,
        cache_keys: tuple[int | None, int | None] | None = None,
    ) -> Any:
        """Interpolate one or more intermediate frames between ``img0`` and ``img1``.

        * If ``timesteps`` is a scalar float (e.g. ``0.5``), returns a single frame
          matching ``img0``'s type, layout, and dtype.
        * If ``timesteps`` is a sequence (e.g. ``[0.25, 0.5, 0.75]``), returns a
          list of interpolated frames in order while encoding ``img0``/``img1`` once.
        * Optional ``t_map`` supplies a 2D ``float32`` per-pixel timestep map (or a
          sequence of maps matching ``timesteps``) for spatially varying interpolation.
        """
        return self._backend.interpolate_pair(
            img0,
            img1,
            timesteps,
            t_map=t_map,
            out=out,
            stream=stream,
            cache_keys=cache_keys,
        )

    def interpolate_sequence(
        self,
        frames: Iterable[Any],
        multiplier: int = 2,
        *,
        scene_cut_threshold: float = 0.0,
        pad_tail: bool = False,
        stream: int | None = None,
    ) -> Iterator[Any]:
        """Streamingly interpolate an iterable of frames by ``multiplier`` (1 encode/frame).

        Yields ``(N - 1) * multiplier + 1`` frames by default, or ``N * multiplier``
        frames when ``pad_tail=True`` (matching exact ``multiplier``× video duration).
        """
        mult = int(multiplier)
        if mult < 1:
            raise ValueError(f"multiplier must be >= 1, got {multiplier}")

        it = iter(frames)
        try:
            prev = next(it)
        except StopIteration:
            return

        if mult == 1:
            yield prev
            for cur in it:
                yield cur
            return

        timesteps = [j / float(mult) for j in range(1, mult)]
        self.invalidate_cache()
        yield prev
        idx = 0

        for cur in it:
            idx += 1
            is_cut = scene_cut_threshold > 0.0 and self.frame_diff_l1(prev, cur) >= scene_cut_threshold
            if is_cut:
                for _ in timesteps:
                    yield prev
                self.invalidate_cache()
            else:
                mids = self.interpolate_pair(
                    prev,
                    cur,
                    timesteps,
                    stream=stream,
                    cache_keys=(idx - 1, idx),
                )
                for m in (mids if isinstance(mids, list) else [mids]):
                    yield m
            yield cur
            prev = cur

        if pad_tail:
            for _ in range(mult - 1):
                yield prev

    def frame_diff_l1(self, img0: Any, img1: Any, *, step: int = 8) -> float:
        """Normalized mean L1 frame difference in ``[0, 1]`` for scene-cut detection."""
        return self._backend.frame_diff_l1(img0, img1, step=step)

    def invalidate_cache(self) -> None:
        """Clear cached encoder features (e.g. after a scene cut)."""
        self._backend.invalidate_cache()

    def close(self) -> None:
        """Release all device memory, CUDA graphs, and TensorRT contexts."""
        self._backend.close()

    def __enter__(self) -> "NeonRife":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False


# Legacy class alias kept for backwards compatibility with pre-0.5 scripts.
NeoRife = NeonRife
