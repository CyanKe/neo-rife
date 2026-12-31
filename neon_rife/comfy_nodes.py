"""ComfyUI custom node for NeonRIFE (zero-TRT fused CUDA / Metal, zero-copy NHWC or CPU streaming)."""

from __future__ import annotations

from pathlib import Path
import sys
import threading
from typing import Any

import numpy as np

from . import NeonRife
from ._env import env_get

__all__ = ["NeonRifeVFI", "NeoRifeVFI", "NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]

_WEIGHT_EXTENSIONS = (".pth", ".pkl", ".safetensors")
_ENGINE_CACHE: dict[tuple[str, str, bool, str, str, str], NeonRife] = {}
_CACHE_LOCK = threading.Lock()


def _weight_search_dirs() -> list[Path]:
    """Return ordered RIFE/VFI model directories (never ``checkpoints``)."""
    dirs: list[Path] = [Path(__file__).resolve().parents[1] / "weights"]
    try:
        import folder_paths  # type: ignore

        for key in ("frame_interpolation", "rife", "vfi", "interpolation"):
            try:
                for p in folder_paths.get_folder_paths(key):
                    dirs.append(Path(p))
            except Exception:
                pass
        models_dir = Path(folder_paths.models_dir)
        for sub in ("frame_interpolation", "rife", "vfi", "interpolation"):
            dirs.append(models_dir / sub)
        try:
            for cn in folder_paths.get_folder_paths("custom_nodes"):
                dirs.append(Path(cn) / "ComfyUI-Frame-Interpolation" / "ckpts" / "rife")
        except Exception:
            pass
    except Exception:
        pass

    dedup: list[Path] = []
    seen: set[str] = set()
    for d in dirs:
        k = str(d).lower()
        if k not in seen:
            seen.add(k)
            dedup.append(d)
    return dedup


def _discover_weight_files() -> list[str]:
    """Search local repo ``weights/`` and ComfyUI RIFE/VFI model directories (never ``checkpoints``)."""
    candidates: list[str] = []
    seen: set[str] = set()
    for d in _weight_search_dirs():
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*")):
            if p.is_file() and p.suffix.lower() in _WEIGHT_EXTENSIONS:
                s = str(p)
                if s not in seen:
                    seen.add(s)
                    candidates.append(s)

    # Prefer rife426 / rife* weights as default if multiple files exist
    candidates.sort(key=lambda s: (0 if "rife426" in Path(s).name.lower() else (1 if "rife" in Path(s).name.lower() else 2), s.lower()))
    return candidates


def _resolve_weight_path(weights_path: str) -> str:
    """Resolve absolute, relative (e.g. ``weights/rife426.pth``), bare filename, or ``auto`` weight paths."""
    raw = str(weights_path or "").strip().strip('"').strip("'")
    if not raw or raw.lower() == "auto":
        found = _discover_weight_files()
        if found:
            return str(Path(found[0]).resolve())
        searched = ", ".join(str(d) for d in _weight_search_dirs()[:4])
        raise FileNotFoundError(
            f"NeonRifeVFI: no RIFE weight found automatically. Place any Practical-RIFE 4.x checkpoint "
            f"(.pth / .pkl / .safetensors, from https://github.com/hzwer/Practical-RIFE) into one of: {searched}"
        )

    p = Path(raw).expanduser()
    if p.is_file():
        return str(p.resolve())

    # Resolve relative to plugin root (makes 'weights/rife426.pth' work regardless of ComfyUI CWD)
    repo_root = Path(__file__).resolve().parents[1]
    p_repo = repo_root / raw
    if p_repo.is_file():
        return str(p_repo.resolve())

    # Resolve relative to ComfyUI models_dir / base_path if available
    try:
        import folder_paths  # type: ignore

        for base_attr in ("models_dir", "base_path"):
            base_val = getattr(folder_paths, base_attr, None)
            if base_val:
                p_base = Path(base_val) / raw
                if p_base.is_file():
                    return str(p_base.resolve())
    except Exception:
        pass

    # Search inside all RIFE/VFI directories by relative subpath or bare filename
    basename = Path(raw).name
    for d in _weight_search_dirs():
        for cand in (d / raw, d / basename):
            if cand.is_file():
                return str(cand.resolve())

    # Case-insensitive filename fallback across discovered files
    target_low = basename.lower()
    for cand_str in _discover_weight_files():
        if Path(cand_str).name.lower() == target_low:
            return str(Path(cand_str).resolve())

    searched = ", ".join(str(d) for d in _weight_search_dirs()[:5])
    raise FileNotFoundError(
        f"NeonRifeVFI: weights_path does not exist: {weights_path!r}. "
        f"Searched plugin root and RIFE model dirs ({searched}). "
        f"Download Practical-RIFE 4.x checkpoints from https://github.com/hzwer/Practical-RIFE."
    )


def _resolve_cache_key(
    weights_path: str,
    scale: str,
    use_cuda_graph: bool,
    acc_mode: str | None = None,
    autotune: bool | str | None = None,
) -> tuple[str, str, bool, str, str, str]:
    eff_acc = (
        env_get("ACC_MODE", "fp16")
        if (acc_mode is None or str(acc_mode).strip().lower() in ("", "auto"))
        else str(acc_mode)
    ).strip().lower()
    eff_auto = (
        env_get("AUTOTUNE", "auto")
        if (autotune is None or str(autotune).strip().lower() in ("", "auto"))
        else str(autotune)
    ).strip().lower()
    eff_mip = "0" if env_get("COARSE_MIP", "1").strip().lower() in ("0", "false", "no", "off") else "1"
    return (
        str(Path(weights_path).expanduser().resolve()),
        str(scale),
        bool(use_cuda_graph),
        eff_acc,
        eff_auto,
        eff_mip,
    )


def _get_engine(
    weights_path: str,
    scale: str,
    use_cuda_graph: bool,
    acc_mode: str | None = None,
    autotune: bool | str | None = None,
) -> NeonRife:
    key = _resolve_cache_key(weights_path, scale, use_cuda_graph, acc_mode=acc_mode, autotune=autotune)
    with _CACHE_LOCK:
        eng = _ENGINE_CACHE.get(key)
        if eng is not None:
            return eng
        eng = NeonRife(
            key[0],
            scale=scale,
            use_cuda_graph=use_cuda_graph,
            acc_mode=None if (acc_mode is None or str(acc_mode).strip().lower() in ("", "auto")) else acc_mode,
            autotune=None if (autotune is None or str(autotune).strip().lower() in ("", "auto")) else autotune,
        )
        _ENGINE_CACHE[key] = eng
        return eng


class NeonRifeVFI:
    """ComfyUI node performing zero-TRT universal CUDA Tensor Core / Metal RIFE 4.x interpolation."""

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
                "acc_mode": (["auto", "fp16", "fp32"], {"default": "auto"}),
                "autotune": (["auto", "off", "force"], {"default": "auto"}),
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
        acc_mode: str = "auto",
        autotune: str = "auto",
    ) -> tuple[Any]:
        resolved_weights = _resolve_weight_path(weights_path)

        n_frames = int(images.shape[0])
        if n_frames <= 1 or multiplier <= 1:
            return (images,)

        # Detect PyTorch Tensor vs NumPy array without importing torch
        is_torch = hasattr(images, "data_ptr") and hasattr(images, "is_cuda")
        if is_torch and str(getattr(images, "dtype", "")) != "torch.float32":
            images = images.float()
        is_cuda = bool(getattr(images, "is_cuda", False)) if is_torch else False
        h = int(images.shape[1])
        w = int(images.shape[2])
        c = int(images.shape[3])
        if c != 3:
            raise ValueError(f"NeonRifeVFI expects [N, H, W, 3] RGB images, got shape {tuple(images.shape)}")

        total_out = (n_frames - 1) * multiplier + 1
        timesteps = [j / float(multiplier) for j in range(1, multiplier)]

        # Politely release unused PyTorch cached VRAM in ComfyUI before CUDA allocations
        comfy_mm = sys.modules.get("comfy.model_management")
        if comfy_mm is not None:
            try:
                comfy_mm.soft_empty_cache()
            except Exception:
                pass

        pbar = None
        comfy_utils = sys.modules.get("comfy.utils")
        if comfy_utils is not None and hasattr(comfy_utils, "ProgressBar"):
            try:
                pbar = comfy_utils.ProgressBar(n_frames - 1)
            except Exception:
                pbar = None

        acc_arg = None if str(acc_mode).strip().lower() in ("", "auto") else acc_mode
        auto_arg = None if str(autotune).strip().lower() in ("", "auto") else autotune
        if keep_model_cached:
            engine = _get_engine(resolved_weights, scale, use_cuda_graph, acc_mode=acc_mode, autotune=autotune)
        else:
            engine = NeonRife(
                resolved_weights,
                scale=scale,
                use_cuda_graph=use_cuda_graph,
                acc_mode=acc_arg,
                autotune=auto_arg,
            )

        try:
            # Allocate output tensor on the same device as input (CPU for standard ComfyUI, CUDA for zero-copy)
            if is_torch:
                out_all = images.new_empty((total_out, h, w, 3))
            else:
                out_all = np.empty((total_out, h, w, 3), dtype=images.dtype)

            write_idx = 0
            engine.invalidate_cache()
            for i in range(n_frames - 1):
                if comfy_mm is not None and hasattr(comfy_mm, "throw_exception_if_processing_interrupted"):
                    comfy_mm.throw_exception_if_processing_interrupted()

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

                if pbar is not None:
                    try:
                        pbar.update(1)
                    except Exception:
                        pass

            out_all[write_idx] = images[n_frames - 1]
            return (out_all,)
        finally:
            if not keep_model_cached:
                engine.close()


# Legacy class alias kept for backwards compatibility with saved ComfyUI workflows.
NeoRifeVFI = NeonRifeVFI

NODE_CLASS_MAPPINGS = {
    "NeonRifeVFI": NeonRifeVFI,
    "NeoRifeVFI": NeonRifeVFI,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "NeonRifeVFI": "NeonRIFE VFI (Zero-TRT CUDA / Metal)",
    "NeoRifeVFI": "NeonRIFE VFI (Legacy Alias)",
}
