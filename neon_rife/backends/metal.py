"""Native Apple Silicon Metal + MPSGraph backend for NeoRIFE.

Zero PyTorch, zero MLX, zero Xcode required — uses macOS built-in
``MetalPerformanceShadersGraph`` and runtime Metal shader compilation via
the prebuilt ``libneo_rife_metal.dylib`` (~80 KB, arm64).
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any, Sequence

import numpy as np

from .base import VfiBackend
from ..spec import (
    RifeSpec,
    compute_pad_dims,
    compute_work_dims,
    infer_spec_from_state_dict,
    normalize_scale,
    spec_for,
)
from ..weights import (
    _ct4x4_s2_p1_to_conv3x3_d2s_weights,
    load_pth_state_dict,
    load_safetensors_state_dict,
)

__all__ = ["MetalBackend"]

_FMT_NCHW_F32 = 0
_FMT_NHWC_F32 = 1
_FMT_RGB24_U8 = 2

_METAL_LIB: ctypes.CDLL | None = None


class _ConvLayerDesc(ctypes.Structure):
    _fields_ = [
        ("w_f16", ctypes.c_void_p),
        ("b_f16", ctypes.c_void_p),
        ("prelu_f16", ctypes.c_void_p),
        ("kh", ctypes.c_int),
        ("kw", ctypes.c_int),
        ("cin", ctypes.c_int),
        ("cout", ctypes.c_int),
        ("stride", ctypes.c_int),
        ("pad", ctypes.c_int),
        ("leaky_alpha", ctypes.c_float),
    ]


def _load_metal_library() -> ctypes.CDLL:
    global _METAL_LIB
    if _METAL_LIB is not None:
        return _METAL_LIB

    if sys.platform != "darwin":
        raise RuntimeError(f"NeonRIFE Metal backend is only supported on macOS (current: {sys.platform}).")

    kernels_dir = Path(__file__).resolve().parents[1] / "kernels"
    dylib_path = kernels_dir / "libneo_rife_metal.dylib"
    src_path = kernels_dir / "neo_rife_metal.mm"

    if not dylib_path.is_file():
        # Auto-compile from bundled Objective-C++ source if CommandLineTools clang++ is available
        clangxx = shutil.which("clang++")
        if clangxx and src_path.is_file():
            cache_lib = Path.home() / ".cache" / "neon_rife" / "libneo_rife_metal.dylib"
            cache_lib.parent.mkdir(parents=True, exist_ok=True)
            if not cache_lib.is_file() or cache_lib.stat().st_mtime < src_path.stat().st_mtime:
                cmd = [
                    clangxx,
                    "-O3",
                    "-std=c++17",
                    "-shared",
                    "-fobjc-arc",
                    "-o",
                    str(cache_lib),
                    str(src_path),
                    "-framework",
                    "Metal",
                    "-framework",
                    "MetalPerformanceShaders",
                    "-framework",
                    "MetalPerformanceShadersGraph",
                    "-framework",
                    "Foundation",
                ]
                subprocess.run(cmd, check=True)
            dylib_path = cache_lib
        else:
            raise FileNotFoundError(
                f"Precompiled '{dylib_path.name}' not found and clang++ unavailable to build '{src_path.name}'."
            )

    lib = ctypes.CDLL(str(dylib_path))
    lib.neo_rife_metal_is_available.restype = ctypes.c_int
    lib.neo_rife_metal_create.restype = ctypes.c_void_p
    lib.neo_rife_metal_swap_slots.argtypes = [ctypes.c_void_p]
    lib.neo_rife_metal_copy_slot0_to_slot1.argtypes = [ctypes.c_void_p]
    lib.neo_rife_metal_encode_slot.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_size_t,
    ]
    lib.neo_rife_metal_synthesize.argtypes = [
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_size_t,
    ]
    lib.neo_rife_metal_destroy.argtypes = [ctypes.c_void_p]

    if not lib.neo_rife_metal_is_available():
        raise RuntimeError("No Metal GPU device available on this macOS machine.")

    _METAL_LIB = lib
    return lib


def _infer_layout(arr: np.ndarray) -> tuple[int, int, int]:
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D frame [H, W, 3] or [3, H, W], got shape {arr.shape}")
    if arr.shape[2] == 3:
        if arr.dtype == np.uint8:
            return _FMT_RGB24_U8, int(arr.shape[0]), int(arr.shape[1])
        if arr.dtype == np.float32:
            return _FMT_NHWC_F32, int(arr.shape[0]), int(arr.shape[1])
    elif arr.shape[0] == 3 and arr.dtype == np.float32:
        return _FMT_NCHW_F32, int(arr.shape[1]), int(arr.shape[2])
    raise ValueError(
        f"Unsupported frame layout shape={arr.shape}, dtype={arr.dtype}. "
        "Supported: [H, W, 3] uint8, [H, W, 3] float32, [3, H, W] float32."
    )


def _as_host_numpy(obj: Any) -> tuple[np.ndarray, bool]:
    """Return ``(contiguous_numpy_array, is_torch_tensor)`` without importing torch."""
    if isinstance(obj, np.ndarray):
        return np.ascontiguousarray(obj), False
    if hasattr(obj, "detach") and hasattr(obj, "cpu") and hasattr(obj, "numpy"):
        return np.ascontiguousarray(obj.detach().cpu().numpy()), True
    raise TypeError(
        f"Unsupported input type {type(obj).__name__} for Metal backend. "
        "Expected numpy.ndarray or torch.Tensor."
    )


def _wrap_output_like(arr: np.ndarray, template: Any, is_torch: bool) -> Any:
    if is_torch:
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            t = torch_mod.from_numpy(arr)
            dev = getattr(template, "device", None)
            if dev is not None and str(dev) != "cpu":
                t = t.to(dev)
            return t
    return arr


def _find_prelu_slope(sd: dict[str, np.ndarray], candidates: tuple[str, ...]) -> np.ndarray | None:
    for key in candidates:
        if key in sd:
            return np.ascontiguousarray(sd[key].reshape(-1), dtype=np.float16)
    return None


def _make_conv_desc(
    w_oihw: np.ndarray,
    b: np.ndarray,
    stride: int,
    pad: int,
    leaky_alpha: float,
    keep: list[np.ndarray],
    prelu_f16: np.ndarray | None = None,
) -> _ConvLayerDesc:
    w_hwio = np.ascontiguousarray(w_oihw.transpose(2, 3, 1, 0), dtype=np.float16)
    b_f16 = np.ascontiguousarray(b, dtype=np.float16)
    keep.extend([w_hwio, b_f16])
    prelu_ptr = 0
    if prelu_f16 is not None:
        keep.append(prelu_f16)
        prelu_ptr = int(prelu_f16.ctypes.data)
    kh, kw, cin, cout = w_hwio.shape
    return _ConvLayerDesc(
        int(w_hwio.ctypes.data),
        int(b_f16.ctypes.data),
        prelu_ptr,
        int(kh),
        int(kw),
        int(cin),
        int(cout),
        int(stride),
        int(pad),
        float(leaky_alpha),
    )


class MetalBackend(VfiBackend):
    """Native Apple Silicon MPSGraph + custom Metal kernel RIFE backend."""

    def __init__(
        self,
        weights_path: str | Path,
        *,
        spec: str | RifeSpec | None = None,
        scale: str | float = "auto",
        cache_dir: str | Path | None = None,
        use_cuda_graph: bool = True,
    ):
        del cache_dir, use_cuda_graph  # MPSGraph compiles in ~15-30 ms in-memory
        self._handle: int = 0
        self._cur_shape: tuple[int, int] | None = None
        self._f0_id: int | None = None
        self._f1_id: int | None = None
        self.encode_hits = 0
        self.encode_runs = 0
        self._lib = _load_metal_library()
        self.weights_path = Path(weights_path).expanduser().resolve()
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"RIFE weights not found: {self.weights_path}")

        suffix = self.weights_path.suffix.lower()
        if suffix in (".pth", ".pkl", ".pt"):
            sd = load_pth_state_dict(self.weights_path)
        elif suffix == ".safetensors":
            sd = load_safetensors_state_dict(self.weights_path)
        else:
            raise ValueError(
                f"MetalBackend loads Practical-RIFE .pth/.pkl/.safetensors weights directly (got '{suffix}')."
            )

        self.spec = spec_for(spec) if spec is not None else infer_spec_from_state_dict(sd, name=self.weights_path.stem)
        self._scale_setting = normalize_scale(scale)

        # Pre-fold weights in FP16 HWIO layout once at load time
        self._weight_keep: list[np.ndarray] = []
        alpha = float(self.spec.leaky_alpha)
        is_prelu = self.spec.activation == "prelu"

        enc_list: list[_ConvLayerDesc] = []
        if self.spec.encode_kind == "seq2":
            # RIFE 4.7 / 4.8.1 / 4.9: 2-layer linear Conv(s=2) -> ConvT(s=2).
            # Represent with identity middle 3x3 convs and leaky_alpha=1.0 (linear pass-through)
            # so the compiled Metal C ABI requires zero changes.
            w0 = sd["encode.0.weight"]
            b0 = sd["encode.0.bias"]
            c_mid = int(w0.shape[0])
            enc_list.append(_make_conv_desc(w0, b0, 2, 1, 1.0, self._weight_keep))
            eye_w = np.zeros((c_mid, c_mid, 3, 3), dtype=np.float32)
            for ch in range(c_mid):
                eye_w[ch, ch, 1, 1] = 1.0
            eye_b = np.zeros((c_mid,), dtype=np.float32)
            enc_list.append(_make_conv_desc(eye_w, eye_b, 1, 1, 1.0, self._weight_keep))
            enc_list.append(_make_conv_desc(eye_w, eye_b, 1, 1, 1.0, self._weight_keep))
            w3, b3, bs3 = _ct4x4_s2_p1_to_conv3x3_d2s_weights(
                sd["encode.1.weight"], sd["encode.1.bias"], fuse_d2s2_crd=False
            )
            enc_list.append(_make_conv_desc(w3, b3, 1, 1, alpha, self._weight_keep))
        else:
            for idx, st in ((0, 2), (1, 1), (2, 1)):
                slope = (
                    _find_prelu_slope(
                        sd,
                        (
                            f"encode.cnn{idx}.1.weight",
                            f"encode.relu{'' if idx == 0 else f'_{idx}'}.weight",
                            f"encode.relu{idx}.weight",
                            "encode.relu.weight",
                        ),
                    )
                    if is_prelu
                    else None
                )
                enc_list.append(
                    _make_conv_desc(
                        sd[f"encode.cnn{idx}.weight"],
                        sd[f"encode.cnn{idx}.bias"],
                        st,
                        1,
                        alpha,
                        self._weight_keep,
                        slope,
                    )
                )
            w3, b3, bs3 = _ct4x4_s2_p1_to_conv3x3_d2s_weights(
                sd["encode.cnn3.weight"], sd["encode.cnn3.bias"], fuse_d2s2_crd=False
            )
            enc_list.append(_make_conv_desc(w3, b3, 1, 1, alpha, self._weight_keep))
        self._enc_arr = (_ConvLayerDesc * 4)(*enc_list)
        self._enc_bs = int(bs3)

        c0_list: list[_ConvLayerDesc] = []
        cb_list: list[_ConvLayerDesc] = []
        cb_counts: list[int] = []
        last_list: list[_ConvLayerDesc] = []
        last_bs: list[int] = []
        for k in range(self.spec.n_blocks):
            for j in range(2):
                slope = _find_prelu_slope(sd, (f"block{k}.conv0.{j}.1.weight",)) if is_prelu else None
                c0_list.append(
                    _make_conv_desc(
                        sd[f"block{k}.conv0.{j}.0.weight"],
                        sd[f"block{k}.conv0.{j}.0.bias"],
                        2,
                        1,
                        alpha,
                        self._weight_keep,
                        slope,
                    )
                )
            ci = 0
            while f"block{k}.convblock.{ci}.conv.weight" in sd:
                wk = sd[f"block{k}.convblock.{ci}.conv.weight"].astype(np.float32)
                bk = sd[f"block{k}.convblock.{ci}.conv.bias"].astype(np.float32)
                betak = f"block{k}.convblock.{ci}.beta"
                if betak in sd:
                    sc = sd[betak].reshape(-1).astype(np.float32)
                    wk = wk * sc[:, None, None, None]
                    bk = bk * sc
                slope = _find_prelu_slope(sd, (f"block{k}.convblock.{ci}.relu.weight",)) if is_prelu else None
                cb_list.append(_make_conv_desc(wk, bk, 1, 1, alpha, self._weight_keep, slope))
                ci += 1
            cb_counts.append(ci)

            lw = sd[f"block{k}.lastconv.0.weight"].astype(np.float32)
            lb = sd[f"block{k}.lastconv.0.bias"].astype(np.float32)
            if self.spec.should_prune_block(k):
                lw = lw[:, :20, :, :]
                lb = lb[:20]
            lwc, lbc, bs = _ct4x4_s2_p1_to_conv3x3_d2s_weights(lw, lb, fuse_d2s2_crd=True)
            last_list.append(_make_conv_desc(lwc, lbc, 1, 1, alpha, self._weight_keep))
            last_bs.append(int(bs))

        self._c0_arr = (_ConvLayerDesc * len(c0_list))(*c0_list)
        self._cb_arr = (_ConvLayerDesc * len(cb_list))(*cb_list)
        self._cb_counts = (ctypes.c_int * len(cb_counts))(*cb_counts)
        self._last_arr = (_ConvLayerDesc * len(last_list))(*last_list)
        self._last_bs = (ctypes.c_int * len(last_bs))(*last_bs)
        self._scales_arr = (ctypes.c_int * self.spec.n_blocks)(*self.spec.scales)
        self._bin_arr = (ctypes.c_int * self.spec.n_blocks)(
            *[self.spec.block_in_channels(k) for k in range(self.spec.n_blocks)]
        )
        self._bout_arr = (ctypes.c_int * self.spec.n_blocks)(
            *[self.spec.block_out_channels(k) for k in range(self.spec.n_blocks)]
        )

    def _ensure_shape(self, h_orig: int, w_orig: int) -> None:
        if self._cur_shape == (h_orig, w_orig) and self._handle:
            return
        if self._handle:
            self._lib.neo_rife_metal_destroy(ctypes.c_void_p(self._handle))
            self._handle = 0

        w_pad, h_pad = compute_pad_dims(w_orig, h_orig, self.spec.modulo)
        w_f, h_f = compute_work_dims(w_orig, h_orig, self._scale_setting, self.spec)

        handle = self._lib.neo_rife_metal_create(
            self.spec.c_enc,
            self.spec.c_feat,
            self.spec.n_blocks,
            self._scales_arr,
            self._bin_arr,
            self._bout_arr,
            int(h_orig),
            int(w_orig),
            int(h_pad),
            int(w_pad),
            int(h_f),
            int(w_f),
            self._enc_arr,
            self._enc_bs,
            self._c0_arr,
            self._cb_arr,
            self._cb_counts,
            self._last_arr,
            self._last_bs,
        )
        if not handle:
            raise RuntimeError(f"Failed to compile Metal MPSGraph engine for {w_orig}x{h_orig}.")
        self._handle = int(handle)
        self._cur_shape = (h_orig, w_orig)
        self._f0_id = self._f1_id = None

    def invalidate_cache(self) -> None:
        self._f0_id = None
        self._f1_id = None

    def _prepare_pair(
        self,
        prev_idx: int | None,
        cur_idx: int | None,
        a0: np.ndarray,
        a1: np.ndarray,
        fmt: int,
    ) -> None:
        h = ctypes.c_void_p(self._handle)
        if prev_idx is not None and prev_idx == self._f1_id:
            self._lib.neo_rife_metal_swap_slots(h)
            self._f0_id, self._f1_id = self._f1_id, self._f0_id

        if prev_idx is not None and prev_idx == self._f0_id:
            self.encode_hits += 1
        else:
            self._lib.neo_rife_metal_encode_slot(h, 0, ctypes.c_void_p(a0.ctypes.data), fmt, a0.nbytes)
            self._f0_id = prev_idx
            self.encode_runs += 1

        if cur_idx is not None and cur_idx == self._f1_id:
            self.encode_hits += 1
        elif cur_idx is not None and cur_idx == self._f0_id:
            self._lib.neo_rife_metal_copy_slot0_to_slot1(h)
            self._f1_id = cur_idx
            self.encode_hits += 1
        else:
            self._lib.neo_rife_metal_encode_slot(h, 1, ctypes.c_void_p(a1.ctypes.data), fmt, a1.nbytes)
            self._f1_id = cur_idx
            self.encode_runs += 1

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
        del stream
        a0, is_torch0 = _as_host_numpy(img0)
        a1, _ = _as_host_numpy(img1)
        fmt0, h0, w0 = _infer_layout(a0)
        fmt1, h1, w1 = _infer_layout(a1)
        if (h0, w0, fmt0) != (h1, w1, fmt1):
            raise ValueError(f"Input frames must share shape and layout: {(h0, w0, fmt0)} vs {(h1, w1, fmt1)}")

        scalar_mode = isinstance(timesteps, (int, float, np.floating))
        t_list = [float(timesteps)] if scalar_mode else [float(t) for t in timesteps]
        if not t_list:
            return []

        if t_map is None:
            tmap_list: list[Any] = [None] * len(t_list)
        elif isinstance(t_map, (list, tuple)):
            if len(t_map) != len(t_list):
                raise ValueError(f"len(t_map)={len(t_map)} != len(timesteps)={len(t_list)}")
            tmap_list = list(t_map)
        else:
            tmap_list = [t_map] * len(t_list)

        self._ensure_shape(h0, w0)
        prev_key, cur_key = cache_keys if cache_keys is not None else (None, None)
        self._prepare_pair(prev_key, cur_key, a0, a1, fmt0)

        out_list = None
        if out is not None:
            out_list = [out] if scalar_mode else list(out)
            if len(out_list) != len(t_list):
                raise ValueError(f"len(out)={len(out_list)} != len(timesteps)={len(t_list)}")

        h_ptr = ctypes.c_void_p(self._handle)
        results = []
        for idx, (t_val, tm_item) in enumerate(zip(t_list, tmap_list)):
            tm_ptr = ctypes.c_void_p(0)
            ht_m = wt_m = 0
            tm_keep = None
            if tm_item is not None:
                tm_np, _ = _as_host_numpy(tm_item)
                if tm_np.dtype != np.float32:
                    raise TypeError(f"t_map must have dtype float32, got {tm_np.dtype}")
                if tm_np.ndim == 3 and tm_np.shape[0] == 1:
                    tm_np = tm_np[0]
                elif tm_np.ndim == 3 and tm_np.shape[2] == 1:
                    tm_np = tm_np[:, :, 0]
                if tm_np.ndim != 2:
                    raise ValueError(f"Expected 2D float32 t_map [H, W], got shape {tm_np.shape}")
                tm_keep = np.ascontiguousarray(tm_np, dtype=np.float32)
                tm_ptr = ctypes.c_void_p(tm_keep.ctypes.data)
                ht_m, wt_m = int(tm_keep.shape[0]), int(tm_keep.shape[1])

            if out_list is not None and isinstance(out_list[idx], np.ndarray) and out_list[idx].flags["C_CONTIGUOUS"]:
                dst = out_list[idx]
                self._lib.neo_rife_metal_synthesize(
                    h_ptr, ctypes.c_float(t_val), tm_ptr, ht_m, wt_m,
                    ctypes.c_void_p(dst.ctypes.data), fmt0, dst.nbytes,
                )
                results.append(dst)
            else:
                dst = np.empty(a0.shape, dtype=a0.dtype)
                self._lib.neo_rife_metal_synthesize(
                    h_ptr, ctypes.c_float(t_val), tm_ptr, ht_m, wt_m,
                    ctypes.c_void_p(dst.ctypes.data), fmt0, dst.nbytes,
                )
                results.append(_wrap_output_like(dst, img0, is_torch0))

        return results[0] if scalar_mode else results

    def frame_diff_l1(self, img0: Any, img1: Any, *, step: int = 8) -> float:
        a, _ = _as_host_numpy(img0)
        b, _ = _as_host_numpy(img1)
        fmt, h0, w0 = _infer_layout(a)
        fmt1, h1, w1 = _infer_layout(b)
        if (h0, w0, fmt) != (h1, w1, fmt1):
            raise ValueError("frame_diff_l1 inputs must share shape and layout.")
        step_i = max(1, int(step))
        if fmt == _FMT_NCHW_F32:
            return float(np.abs(a[:, ::step_i, ::step_i] - b[:, ::step_i, ::step_i]).mean())
        if fmt == _FMT_NHWC_F32:
            return float(np.abs(a[::step_i, ::step_i, :] - b[::step_i, ::step_i, :]).mean())
        return float(
            np.abs(
                a[::step_i, ::step_i, :].astype(np.float32)
                - b[::step_i, ::step_i, :].astype(np.float32)
            ).mean()
            / 255.0
        )

    def close(self) -> None:
        handle = getattr(self, "_handle", 0)
        if handle:
            try:
                self._lib.neo_rife_metal_destroy(ctypes.c_void_p(handle))
            except Exception:
                pass
            self._handle = 0
        self._cur_shape = None
        self._f0_id = self._f1_id = None

    def __del__(self):
        self.close()
