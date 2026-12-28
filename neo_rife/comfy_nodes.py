"""ComfyUI custom node for NeoRIFE (zero-copy CUDA NHWC or CPU streaming, <350 MB VRAM)."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

import numpy as np

from . import NeoRife

__all__ = ["NeoRifeVFI", "NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]

_WEIGHT_EXTENSIONS = (".pth", ".pkl", ".safetensors", ".onnx")
_ENGINE_CACHE: dict[tuple[str, str, bool], NeoRife] = {}
_CACHE_LOCK = threading.Lock()


def _discover_weight_files() -> list[str]:
    """Search local repo ``weights/`` and standard ComfyUI model directories for RIFE weights."""
    candidates: list[str] = []
    search_dirs: list[Path] = [Path(__file__).resolve().parents[1] / "weights"]
    try:
        import folder_paths  # type: ignore

        for key in ("rife", "vfi", "checkpoints"):
            try:
                for p in folder_paths.get_folder_paths(key):
                    search_dirs.append(Path(p))
            except Exception:
                pass
        models_dir = Path(folder_paths.models_dir)
        for sub in ("rife", "vfi", "interpolation"):
            search_dirs.append(models_dir / sub)
    except Exception:
        pass

    seen: set[str] = set()
    for d in search_dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*")):
            if p.is_file() and p.suffix.lower() in _WEIGHT_EXTENSIONS:
                s = str(p)
                if s not in seen:
                    seen.add(s)
                    candidates.append(s)
    return candidates


def _get_engine(weights_path: str, scale: str, use_cuda_graph: bool) -> NeoRife:
    key = (str(Path(weights_path).expanduser().resolve()), str(scale), bool(use_cuda_graph))
    with _CACHE_LOCK:
        eng = _ENGINE_CACHE.get(key)
        if eng is not None:
            return eng
        eng = NeoRife(key[0], scale=scale, use_cuda_graph=use_cuda_graph)
        _ENGINE_CACHE[key] = eng
        return eng


class NeoRifeVFI:
    """ComfyUI node performing ultra-fast TensorRT FP16 RIFE frame interpolation."""

    CATEGORY = "video/interpolation"
    FUNCTION = "interpolate"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        found = _discover_weight_files()
        return {
            "required": {
                "images": ("IMAGE",),
                "weights_path": (
                    "STRING",
                    {
                        "default": found[0] if found else "",
                        "multiline": False,
                    },
                ),
                "multiplier": (
                    "INT",
                    {"default": 2, "min": 2, "max": 8, "step": 1},
                ),
                "scale": (
                    ["auto", "1.0", "0.75", "0.5", "0.25"],
                    {"default": "auto"},
                ),
            },
            "optional": {
                "scene_cut_threshold": (
                    "FLOAT",
                    {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
                "use_cuda_graph": ("BOOLEAN", {"default": True}),
                "keep_model_cached": ("BOOLEAN", {"default": True}),
            },
        }

    def interpolate(
        self,
        images: Any,
        weights_path: str,
        multiplier: int = 2,
        scale: str = "auto",
        scene_cut_threshold: float = 0.25,
        use_cuda_graph: bool = True,
        keep_model_cached: bool = True,
    ) -> tuple[Any]:
        if not weights_path or not Path(weights_path).expanduser().is_file():
            raise FileNotFoundError(
                f"NeoRifeVFI: weights_path does not exist: {weights_path!r}"
            )

        n_frames = int(images.shape[0])
        if n_frames <= 1 or multiplier <= 1:
            return (images,)

        # Detect PyTorch Tensor vs NumPy array without importing torch
        is_torch = hasattr(images, "data_ptr") and hasattr(images, "is_cuda")
        is_cuda = bool(getattr(images, "is_cuda", False)) if is_torch else False
        h = int(images.shape[1])
        w = int(images.shape[2])
        c = int(images.shape[3])
        if c != 3:
            raise ValueError(f"NeoRifeVFI expects [N, H, W, 3] RGB images, got shape {tuple(images.shape)}")

        total_out = (n_frames - 1) * multiplier + 1
        timesteps = [j / float(multiplier) for j in range(1, multiplier)]

        if keep_model_cached:
            engine = _get_engine(weights_path, scale, use_cuda_graph)
        else:
            engine = NeoRife(weights_path, scale=scale, use_cuda_graph=use_cuda_graph)

        try:
            # Allocate output tensor on the same device as input (CPU for standard ComfyUI, CUDA for zero-copy)
            if is_torch:
                out_all = images.new_empty((total_out, h, w, 3))
            else:
                out_all = np.empty((total_out, h, w, 3), dtype=images.dtype)

            write_idx = 0
            engine.invalidate_cache()
            for i in range(n_frames - 1):
                f0 = images[i]
                f1 = images[i + 1]
                out_all[write_idx] = f0
                write_idx += 1

                is_cut = False
                if scene_cut_threshold > 0.0:
                    diff = engine.frame_diff_l1(f0, f1)
                    if diff >= scene_cut_threshold:
                        is_cut = True

                if is_cut:
                    # Freeze frame across hard scene cuts to prevent morphing artifacts
                    for _ in timesteps:
                        out_all[write_idx] = f0
                        write_idx += 1
                    engine.invalidate_cache()
                else:
                    if is_cuda:
                        out_views = [out_all[write_idx + j] for j in range(len(timesteps))]
                        engine.interpolate_pair(
                            f0,
                            f1,
                            timesteps,
                            out=out_views,
                            cache_keys=(i, i + 1),
                        )
                        write_idx += len(timesteps)
                    else:
                        preds = engine.interpolate_pair(
                            f0,
                            f1,
                            timesteps,
                            cache_keys=(i, i + 1),
                        )
                        for p in (preds if isinstance(preds, list) else [preds]):
                            out_all[write_idx] = p
                            write_idx += 1

            out_all[write_idx] = images[n_frames - 1]
            return (out_all,)
        finally:
            if not keep_model_cached:
                engine.close()


NODE_CLASS_MAPPINGS = {
    "NeoRifeVFI": NeoRifeVFI,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "NeoRifeVFI": "NeoRIFE VFI (TensorRT FP16)",
}
