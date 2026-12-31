"""Shared pure ``cuda-python`` runtime primitives for NeoRIFE NVIDIA backends.

Strictly zero ``torch``, zero ``cupy``, and zero ``tensorrt`` imports.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import site
import sys
from typing import Any

from .._env import env_get

import numpy as np

from ..kernels import load_fatbin_bytes

__all__ = [
    "_FMT_NCHW_F32",
    "_FMT_NHWC_F32",
    "_FMT_RGB24_U8",
    "_prepare_windows_dlls",
    "_import_cuda",
    "_check_rt",
    "_check_drv",
    "_DeviceBuffer",
    "_PinnedBuffer",
    "_KernelModule",
    "_gpu_sm_version",
    "_gpu_sm_tag",
    "_gpu_device_info",
    "_ArrayDesc",
    "_inspect_array",
    "_inspect_t_map",
]

_FMT_NCHW_F32 = 0
_FMT_NHWC_F32 = 1
_FMT_RGB24_U8 = 2

_DLL_HANDLES: list[Any] = []
_DLLS_PREPARED = False


def _prepare_windows_dlls() -> None:
    """Register likely CUDA / TensorRT DLL directories on Windows once per process."""
    global _DLLS_PREPARED
    if _DLLS_PREPARED or sys.platform != "win32":
        _DLLS_PREPARED = True
        return
    _DLLS_PREPARED = True

    candidates: list[Path] = []
    env_override = env_get("TRT_PATH", "")
    if env_override:
        for part in env_override.split(os.pathsep):
            if part.strip():
                candidates.append(Path(part.strip()))

    sp_roots: list[Path] = []
    try:
        sp_roots.extend(Path(p) for p in site.getsitepackages())
    except Exception:
        pass
    try:
        usp = site.getusersitepackages()
        if usp:
            sp_roots.append(Path(usp))
    except Exception:
        pass
    sp_roots.append(Path(sys.prefix) / "Lib" / "site-packages")
    for root in sp_roots:
        for sub in ("tensorrt_libs", "tensorrt.libs"):
            candidates.append(root / sub)

    cuda_path = os.environ.get("CUDA_PATH", "")
    if cuda_path:
        candidates.append(Path(cuda_path) / "bin")

    for env_key in ("TENSORRT_ROOT", "TRT_LIBPATH"):
        env_val = os.environ.get(env_key, "").strip()
        if env_val:
            base = Path(env_val)
            candidates.extend([base, base / "bin", base / "lib"])

    seen: set[str] = set()
    cur_path = os.environ.get("PATH", "")
    to_prepend: list[str] = []
    for p in candidates:
        try:
            if not p.is_dir():
                continue
            rp = str(p.resolve())
        except OSError:
            continue
        norm = rp.lower()
        if norm in seen:
            continue
        seen.add(norm)
        try:
            _DLL_HANDLES.append(os.add_dll_directory(rp))
        except OSError:
            pass
        if norm not in cur_path.lower():
            to_prepend.append(rp)

    if to_prepend:
        os.environ["PATH"] = os.pathsep.join(to_prepend) + os.pathsep + cur_path


def _import_cuda():
    _prepare_windows_dlls()
    try:
        from cuda.bindings import driver as drv, runtime as rt
    except ImportError as exc:
        raise ImportError(
            "NeonRIFE CUDA backend requires 'cuda-python' (pip install neon-rife[cuda])."
        ) from exc
    return drv, rt


def _check_rt(rt, err, ctx: str = "") -> None:
    code = int(err[0] if isinstance(err, tuple) else err)
    if code != 0:
        try:
            _, msg = rt.cudaGetErrorString(code)
            detail = msg.decode("utf-8", errors="replace") if isinstance(msg, (bytes, bytearray)) else str(msg)
        except Exception:
            detail = f"CUDA error {code}"
        raise RuntimeError(f"CUDA runtime failure{' (' + ctx + ')' if ctx else ''}: {detail} ({code})")


def _check_drv(drv, err, ctx: str = "") -> None:
    code = int(err[0] if isinstance(err, tuple) else err)
    if code != 0:
        try:
            _, msg = drv.cuGetErrorString(code)
            detail = msg.decode("utf-8", errors="replace") if isinstance(msg, (bytes, bytearray)) else str(msg)
        except Exception:
            detail = f"CUresult {code}"
        raise RuntimeError(f"CUDA driver failure{' (' + ctx + ')' if ctx else ''}: {detail} ({code})")


class _DeviceBuffer:
    """Minimal RAII wrapper over ``cudaMalloc`` / ``cudaFree``."""

    __slots__ = ("_rt", "ptr", "nbytes")

    def __init__(self, rt, nbytes: int):
        self._rt = rt
        self.nbytes = max(1, int(nbytes))
        err, ptr = rt.cudaMalloc(self.nbytes)
        _check_rt(rt, err, f"cudaMalloc({self.nbytes})")
        self.ptr = int(ptr)

    @classmethod
    def from_array(cls, rt, arr: np.ndarray) -> "_DeviceBuffer":
        c_arr = np.ascontiguousarray(arr)
        buf = cls(rt, c_arr.nbytes)
        h2d = rt.cudaMemcpyKind.cudaMemcpyHostToDevice
        _check_rt(rt, rt.cudaMemcpy(buf.ptr, c_arr.ctypes.data, c_arr.nbytes, h2d), "h2d upload")
        return buf

    def close(self) -> None:
        if self.ptr:
            try:
                self._rt.cudaFree(self.ptr)
            except Exception:
                pass
            self.ptr = 0

    def __del__(self):
        self.close()


class _PinnedBuffer:
    """Minimal RAII wrapper over ``cudaMallocHost`` / ``cudaFreeHost``."""

    __slots__ = ("_rt", "ptr", "nbytes", "array")

    def __init__(self, rt, nbytes: int):
        self._rt = rt
        self.nbytes = max(1, int(nbytes))
        err, ptr = rt.cudaMallocHost(self.nbytes)
        _check_rt(rt, err, f"cudaMallocHost({self.nbytes})")
        self.ptr = int(ptr)
        buf = (ctypes.c_uint8 * self.nbytes).from_address(self.ptr)
        self.array = np.frombuffer(buf, dtype=np.uint8, count=self.nbytes)

    def view_as(self, shape: tuple[int, ...], dtype: np.dtype) -> np.ndarray:
        n = int(np.prod(shape)) * np.dtype(dtype).itemsize
        return np.frombuffer(self.array[:n], dtype=dtype).reshape(shape)

    def close(self) -> None:
        if self.ptr:
            self.array = None  # type: ignore[assignment]
            try:
                self._rt.cudaFreeHost(self.ptr)
            except Exception:
                pass
            self.ptr = 0

    def __del__(self):
        self.close()


class _KernelModule:
    """Pure ``cuda.bindings.driver`` loader and ctypes launcher for a prebuilt fatbin."""

    def __init__(self, drv, fatbin_bytes: bytes | None = None):
        self._drv = drv
        self._fatbin = load_fatbin_bytes() if fatbin_bytes is None else fatbin_bytes
        _check_drv(drv, drv.cuInit(0), "cuInit")
        err, mod = drv.cuModuleLoadData(self._fatbin)
        _check_drv(drv, err, "cuModuleLoadData")
        self._mod = mod
        self._funcs: dict[str, Any] = {}

    def get_function(self, name: str, *, preferred_smem_carveout: int | None = None):
        fn = self._funcs.get(name)
        if fn is None:
            err, fn = self._drv.cuModuleGetFunction(self._mod, name.encode("ascii"))
            _check_drv(self._drv, err, f"cuModuleGetFunction({name})")
            self._funcs[name] = fn
            if preferred_smem_carveout is not None:
                self.set_preferred_smem_carveout(fn, preferred_smem_carveout)
        return fn

    def get_function_smem_bytes(self, fn) -> int:
        try:
            attr = self._drv.CUfunction_attribute.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES
            err, val = self._drv.cuFuncGetAttribute(attr, fn)
            if int(err) == 0:
                return int(val)
        except Exception:
            pass
        return 0

    def set_preferred_smem_carveout(self, fn, pct: int = 100) -> bool:
        """Hint preferred SMEM carveout percentage (e.g. 100 -> 100 KB SMEM on sm_86/89/120)."""
        try:
            attr = self._drv.CUfunction_attribute.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT
            err = self._drv.cuFuncSetAttribute(fn, attr, int(pct))
            return int(err) == 0
        except Exception:
            return False

    def max_active_blocks(self, fn, block_threads: int, dynamic_smem: int = 0) -> int:
        try:
            err, blocks = self._drv.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                fn, int(block_threads), int(dynamic_smem)
            )
            if int(err) == 0:
                return int(blocks)
        except Exception:
            pass
        return 0

    def launch(
        self,
        fn,
        grid: tuple[int, int] | tuple[int, int, int],
        block: tuple[int, int] | tuple[int, int, int],
        args: tuple[Any, ...],
        stream_ptr: int,
        shared_mem: int = 0,
    ) -> None:
        gx = int(grid[0])
        gy = int(grid[1]) if len(grid) > 1 else 1
        gz = int(grid[2]) if len(grid) > 2 else 1
        bx = int(block[0])
        by = int(block[1]) if len(block) > 1 else 1
        bz = int(block[2]) if len(block) > 2 else 1

        c_args = []
        for a in args:
            if isinstance(a, ctypes._SimpleCData):  # type: ignore[attr-defined]
                c_args.append(a)
            elif isinstance(a, _DeviceBuffer):
                c_args.append(ctypes.c_uint64(a.ptr))
            elif isinstance(a, np.uint64):
                c_args.append(ctypes.c_uint64(int(a)))
            elif isinstance(a, np.int32):
                c_args.append(ctypes.c_int32(int(a)))
            elif isinstance(a, np.float32):
                c_args.append(ctypes.c_float(float(a)))
            elif isinstance(a, int):
                c_args.append(ctypes.c_int32(a))
            elif isinstance(a, float):
                c_args.append(ctypes.c_float(a))
            else:
                raise TypeError(f"Unsupported CUDA kernel argument type: {type(a)}")

        ptrs = (ctypes.c_void_p * len(c_args))(
            *(ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in c_args)
        )
        err = self._drv.cuLaunchKernel(
            fn,
            gx,
            gy,
            gz,
            bx,
            by,
            bz,
            int(shared_mem),
            int(stream_ptr),
            ctypes.addressof(ptrs),
            0,
        )
        _check_drv(self._drv, err, "cuLaunchKernel")

    def close(self) -> None:
        if self._mod is not None:
            try:
                self._drv.cuModuleUnload(self._mod)
            except Exception:
                pass
            self._mod = None
            self._funcs.clear()


def _gpu_sm_version(rt) -> tuple[int, int]:
    try:
        err, props = rt.cudaGetDeviceProperties(0)
        if int(err) == 0:
            return int(props.major), int(props.minor)
    except Exception:
        pass
    return (0, 0)


def _gpu_sm_tag(rt) -> str:
    major, minor = _gpu_sm_version(rt)
    return f"{major}.{minor}" if major > 0 else "unknown"


def _gpu_device_info(rt) -> dict[str, Any]:
    """Query compact GPU identity metadata for Micro-Autotuner cache keys."""
    info: dict[str, Any] = {
        "name": "unknown",
        "sm": (0, 0),
        "sm_count": 0,
        "l2_bytes": 0,
        "driver_version": 0,
    }
    try:
        err, props = rt.cudaGetDeviceProperties(0)
        if int(err) == 0:
            raw_name = getattr(props, "name", b"unknown")
            if isinstance(raw_name, (bytes, bytearray)):
                name = raw_name.split(b"\x00", 1)[0].decode("utf-8", errors="replace").strip()
            else:
                name = str(raw_name).strip()
            info["name"] = name or "unknown"
            info["sm"] = (int(props.major), int(props.minor))
            info["sm_count"] = int(getattr(props, "multiProcessorCount", 0))
            info["l2_bytes"] = int(getattr(props, "l2CacheSize", 0))
    except Exception:
        pass
    try:
        err, drv_ver = rt.cudaDriverGetVersion()
        if int(err) == 0:
            info["driver_version"] = int(drv_ver)
    except Exception:
        pass
    return info


@dataclass(slots=True)
class _ArrayDesc:
    kind: str  # "numpy", "cuda_iface", "torch"
    is_cuda: bool
    fmt: int  # _FMT_NCHW_F32 / _FMT_NHWC_F32 / _FMT_RGB24_U8
    dtype: np.dtype
    height: int
    width: int
    ptr: int
    nbytes: int
    stream: int | None
    obj: Any


def _dtype_from_str(s: str) -> np.dtype:
    low = s.lower()
    if "float32" in low or low == "<f4" or low == "f4":
        return np.dtype(np.float32)
    if "uint8" in low or low in ("|u1", "<u1", "u1"):
        return np.dtype(np.uint8)
    raise TypeError(f"Unsupported dtype {s!r}; expected float32 or uint8.")


def _infer_layout(shape: tuple[int, ...], dtype: np.dtype) -> tuple[int, int, int]:
    if len(shape) != 3:
        raise ValueError(f"Expected 3D frame tensor [H, W, 3] or [3, H, W], got shape {shape}")
    if shape[2] == 3:
        h, w = int(shape[0]), int(shape[1])
        if dtype == np.uint8:
            return _FMT_RGB24_U8, h, w
        if dtype == np.float32:
            return _FMT_NHWC_F32, h, w
    elif shape[0] == 3 and dtype == np.float32:
        return _FMT_NCHW_F32, int(shape[1]), int(shape[2])
    raise ValueError(
        f"Unsupported frame layout shape={shape}, dtype={dtype}. "
        "Supported: [H, W, 3] uint8, [H, W, 3] float32, [3, H, W] float32."
    )


def _current_torch_stream(obj: Any) -> int | None:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return None
    try:
        dev = getattr(obj, "device", None)
        s = torch_mod.cuda.current_stream(dev) if dev is not None else torch_mod.cuda.current_stream()
        return int(s.cuda_stream)
    except Exception:
        return None


def _inspect_array(obj: Any) -> _ArrayDesc:
    if isinstance(obj, np.ndarray):
        arr = np.ascontiguousarray(obj)
        dtype = arr.dtype
        fmt, h, w = _infer_layout(tuple(int(d) for d in arr.shape), dtype)
        return _ArrayDesc(
            kind="numpy",
            is_cuda=False,
            fmt=fmt,
            dtype=dtype,
            height=h,
            width=w,
            ptr=int(arr.ctypes.data),
            nbytes=int(arr.nbytes),
            stream=None,
            obj=arr,
        )

    if hasattr(obj, "data_ptr") and hasattr(obj, "shape") and hasattr(obj, "dtype") and hasattr(obj, "is_cuda"):
        is_cuda = bool(obj.is_cuda)
        if hasattr(obj, "is_contiguous") and not obj.is_contiguous():
            obj = obj.contiguous()
        dtype = _dtype_from_str(str(obj.dtype))
        shape = tuple(int(d) for d in obj.shape)
        fmt, h, w = _infer_layout(shape, dtype)
        ptr = int(obj.data_ptr())
        stream = _current_torch_stream(obj) if is_cuda else None
        return _ArrayDesc(
            kind="torch",
            is_cuda=is_cuda,
            fmt=fmt,
            dtype=dtype,
            height=h,
            width=w,
            ptr=ptr,
            nbytes=h * w * 3 * dtype.itemsize,
            stream=stream,
            obj=obj,
        )

    cai = getattr(obj, "__cuda_array_interface__", None)
    if cai is not None:
        if cai.get("strides") is not None:
            if hasattr(obj, "copy"):
                obj = obj.copy(order="C")
                cai = obj.__cuda_array_interface__
        shape = tuple(int(d) for d in cai["shape"])
        dtype = _dtype_from_str(str(cai["typestr"]))
        fmt, h, w = _infer_layout(shape, dtype)
        ptr = int(cai["data"][0])
        raw_stream = cai.get("stream")
        stream = int(raw_stream) if raw_stream else None
        return _ArrayDesc(
            kind="cuda_iface",
            is_cuda=True,
            fmt=fmt,
            dtype=dtype,
            height=h,
            width=w,
            ptr=ptr,
            nbytes=h * w * 3 * dtype.itemsize,
            stream=stream,
            obj=obj,
        )

    raise TypeError(
        f"Unsupported input type {type(obj).__name__}. Expected numpy.ndarray, "
        "torch.Tensor, or an object implementing __cuda_array_interface__."
    )


def _normalize_2d_shape(shape: tuple[int, ...]) -> tuple[int, int]:
    dims = tuple(int(d) for d in shape)
    if len(dims) == 3 and dims[0] == 1:
        dims = (dims[1], dims[2])
    elif len(dims) == 3 and dims[2] == 1:
        dims = (dims[0], dims[1])
    if len(dims) != 2 or dims[0] <= 0 or dims[1] <= 0:
        raise ValueError(f"Expected 2D float32 t_map [H, W], got shape {shape}")
    return dims[0], dims[1]


def _inspect_t_map(obj: Any) -> tuple[bool, int, int, int, int, Any]:
    """Return ``(is_cuda, ptr, ht, wt, nbytes, keepalive_obj)`` for a float32 ``t_map``."""
    if isinstance(obj, np.ndarray):
        if obj.dtype != np.float32:
            raise TypeError(f"t_map must have dtype float32, got {obj.dtype}")
        ht, wt = _normalize_2d_shape(obj.shape)
        arr = np.ascontiguousarray(obj.reshape(ht, wt), dtype=np.float32)
        return False, int(arr.ctypes.data), ht, wt, int(arr.nbytes), arr

    if hasattr(obj, "data_ptr") and hasattr(obj, "shape") and hasattr(obj, "dtype") and hasattr(obj, "is_cuda"):
        dt = _dtype_from_str(str(obj.dtype))
        if dt != np.float32:
            raise TypeError(f"t_map must have dtype float32, got {obj.dtype}")
        ht, wt = _normalize_2d_shape(tuple(int(d) for d in obj.shape))
        if hasattr(obj, "is_contiguous") and not obj.is_contiguous():
            obj = obj.contiguous()
        return bool(obj.is_cuda), int(obj.data_ptr()), ht, wt, ht * wt * 4, obj

    cai = getattr(obj, "__cuda_array_interface__", None)
    if cai is not None:
        dt = _dtype_from_str(str(cai["typestr"]))
        if dt != np.float32:
            raise TypeError(f"t_map must have dtype float32, got {cai['typestr']}")
        if cai.get("strides") is not None and hasattr(obj, "copy"):
            obj = obj.copy(order="C")
            cai = obj.__cuda_array_interface__
        ht, wt = _normalize_2d_shape(tuple(int(d) for d in cai["shape"]))
        return True, int(cai["data"][0]), ht, wt, ht * wt * 4, obj

    raise TypeError(f"Unsupported t_map type {type(obj).__name__}; expected 2D float32 array/tensor.")
