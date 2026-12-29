"""Pure ``cuda-python`` + TensorRT FP16 + CUDA Graph backend for NeoRIFE.

Strictly zero ``torch`` and zero ``cupy`` imports at module level or runtime.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import json
import os
from pathlib import Path
import site
import sys
import time
from typing import Any, Sequence

import numpy as np

from .base import VfiBackend
from ..kernels import load_fatbin_bytes
from ..spec import (
    RifeSpec,
    compute_pad_dims,
    compute_work_dims,
    normalize_scale,
    spec_for,
)
from ..weights import file_sha256, load_weights_to_split_onnx

__all__ = ["CudaTrtBackend"]

# Dual-profile dynamic shape anchor points (Profile 0: landscape/square; Profile 1: transposed portrait)
_LAND_BASE_MIN = (128, 128)
_LAND_BASE_OPT = (1088, 1920)
_LAND_BASE_MAX = (2304, 4096)

_ENGINE_SCHEMA = 3
_MIN_ENGINE_BYTES = 1024

_FMT_NCHW_F32 = 0
_FMT_NHWC_F32 = 1
_FMT_RGB24_U8 = 2

_DLL_HANDLES: list[Any] = []
_DLLS_PREPARED = False
_TRT_LOGGER: Any = None


def _get_trt_logger(trt):
    global _TRT_LOGGER
    if _TRT_LOGGER is None:
        _TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    return _TRT_LOGGER


def _prepare_windows_dlls() -> None:
    """Register likely CUDA / TensorRT DLL directories on Windows once per process."""
    global _DLLS_PREPARED
    if _DLLS_PREPARED or sys.platform != "win32":
        _DLLS_PREPARED = True
        return
    _DLLS_PREPARED = True

    candidates: list[Path] = []
    env_override = os.environ.get("NEO_RIFE_TRT_PATH", "")
    if env_override:
        for part in env_override.split(os.pathsep):
            if part.strip():
                candidates.append(Path(part.strip()))

    # Standard Python site-packages locations (pip install tensorrt / tensorrt-cu12 / etc.)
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


def _import_cuda_and_trt():
    _prepare_windows_dlls()
    try:
        from cuda.bindings import driver as drv, runtime as rt
    except ImportError as exc:
        raise ImportError(
            "NeoRIFE CUDA backend requires 'cuda-python' (pip install neo-rife[cuda])."
        ) from exc

    trt = None
    last_err: Exception | None = None
    for mod_name in ("tensorrt_bindings", "tensorrt"):
        try:
            trt = __import__(mod_name)
            break
        except Exception as exc:
            last_err = exc
    if trt is None:
        raise ImportError(
            "NeoRIFE CUDA backend could not import TensorRT ('tensorrt_bindings' or 'tensorrt'). "
            "Install with 'pip install neo-rife[cuda]' and ensure nvinfer_10.dll is discoverable "
            "(or set NEO_RIFE_TRT_PATH)."
        ) from last_err

    return drv, rt, trt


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
    """Pure ``cuda.bindings.driver`` loader and ctypes launcher for our prebuilt fatbin."""

    def __init__(self, drv):
        self._drv = drv
        self._fatbin = load_fatbin_bytes()
        _check_drv(drv, drv.cuInit(0), "cuInit")
        err, mod = drv.cuModuleLoadData(self._fatbin)
        _check_drv(drv, err, "cuModuleLoadData")
        self._mod = mod
        self._funcs: dict[str, Any] = {}

    def get_function(self, name: str):
        fn = self._funcs.get(name)
        if fn is None:
            err, fn = self._drv.cuModuleGetFunction(self._mod, name.encode("ascii"))
            _check_drv(self._drv, err, f"cuModuleGetFunction({name})")
            self._funcs[name] = fn
        return fn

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


def _gpu_sm_tag(rt) -> str:
    try:
        err, props = rt.cudaGetDeviceProperties(0)
        if int(err) == 0:
            return f"{int(props.major)}.{int(props.minor)}"
    except Exception:
        pass
    return "unknown"


def _choose_workspace_bytes(rt, target_bytes: int = 4 << 30) -> int:
    try:
        err, free_b, _total_b = rt.cudaMemGetInfo()
        if int(err) == 0 and int(free_b) > 0:
            safe_cap = int(float(free_b) * 0.60)
            return max(512 << 20, min(int(target_bytes), safe_cap))
    except Exception:
        pass
    return int(target_bytes)


def _role_profile_hw(
    spec: RifeSpec, role: str
) -> tuple[int, bool, tuple[int, int], tuple[int, int], tuple[int, int]]:
    if role == "enc":
        return 3, False, _LAND_BASE_MIN, _LAND_BASE_OPT, _LAND_BASE_MAX
    idx = int(role[1:])
    div = spec.scales[idx]
    l_min = (_LAND_BASE_MIN[0] // div, _LAND_BASE_MIN[1] // div)
    l_opt = (_LAND_BASE_OPT[0] // div, _LAND_BASE_OPT[1] // div)
    l_max = (_LAND_BASE_MAX[0] // div, _LAND_BASE_MAX[1] // div)
    return spec.block_in_channels_padded(idx), spec.block_uses_nhwc_input(idx), l_min, l_opt, l_max


def _convert_onnx_to_fp16_bytes(onnx_path: Path) -> bytes:
    """Convert a pure-conv FP32 split ONNX subgraph to strongly-typed FP16 in memory (for TensorRT 11+)."""
    import onnx
    from onnx import TensorProto, numpy_helper

    model = onnx.load(str(onnx_path))
    g = model.graph
    for vi in list(g.input) + list(g.output) + list(g.value_info):
        if vi.type.HasField("tensor_type") and vi.type.tensor_type.elem_type == TensorProto.FLOAT:
            vi.type.tensor_type.elem_type = TensorProto.FLOAT16
    new_inits = []
    for init in g.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init).astype(np.float32)
            arr16 = np.clip(arr, -65504.0, 65504.0).astype(np.float16)
            new_inits.append(numpy_helper.from_array(arr16, init.name))
        else:
            new_inits.append(init)
    del g.initializer[:]
    g.initializer.extend(new_inits)
    return model.SerializeToString()


def _build_sub_engine(
    rt,
    trt,
    spec: RifeSpec,
    role: str,
    onnx_path: Path,
    out_path: Path,
    timing_cache: Path,
) -> Path:
    in_ch, is_nhwc, l_min, l_opt, l_max = _role_profile_hw(spec, role)
    logger = _get_trt_logger(trt)
    builder = trt.Builder(logger)
    use_strongly_typed = not hasattr(trt.BuilderFlag, "FP16")
    if use_strongly_typed:
        net_flags = (
            1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
            if hasattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED")
            else 0
        )
    else:
        net_flags = (
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
            if hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH")
            else 0
        )
    network = builder.create_network(net_flags)
    parser = trt.OnnxParser(network, logger)
    if use_strongly_typed:
        ok = parser.parse(_convert_onnx_to_fp16_bytes(onnx_path))
    else:
        ok = parser.parse_from_file(str(onnx_path))
    if not ok:
        errs = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"ONNX parse failed ({onnx_path.name}):\n{errs}")

    inp = network.get_input(0)
    out = network.get_output(0)
    if not use_strongly_typed:
        inp.dtype = trt.float16
        out.dtype = trt.float16
    elif inp.dtype != trt.float16 or out.dtype != trt.float16:
        raise RuntimeError(f"Expected FP16 strongly-typed I/O, got in={inp.dtype}, out={out.dtype}")

    ws_bytes = _choose_workspace_bytes(rt, 4 << 30)
    cfg = builder.create_builder_config()
    if not use_strongly_typed:
        cfg.set_flag(trt.BuilderFlag.FP16)
    if hasattr(trt.BuilderFlag, "TF32"):
        cfg.clear_flag(trt.BuilderFlag.TF32)
    cfg.builder_optimization_level = 3
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, ws_bytes)
    tc_bytes = timing_cache.read_bytes() if timing_cache.is_file() else b""
    cfg.set_timing_cache(cfg.create_timing_cache(tc_bytes), ignore_mismatch=False)

    def _shape4(h: int, w: int) -> tuple[int, int, int, int]:
        return (1, h, w, in_ch) if is_nhwc else (1, in_ch, h, w)

    # Profile 0: landscape / square (H <= W)
    p0 = builder.create_optimization_profile()
    p0.set_shape(
        inp.name,
        _shape4(l_min[0], l_min[1]),
        _shape4(l_opt[0], l_opt[1]),
        _shape4(l_max[0], l_max[1]),
    )
    cfg.add_optimization_profile(p0)

    # Profile 1: portrait (H > W, exact transpose)
    p1 = builder.create_optimization_profile()
    p1.set_shape(
        inp.name,
        _shape4(l_min[1], l_min[0]),
        _shape4(l_opt[1], l_opt[0]),
        _shape4(l_max[1], l_max[0]),
    )
    cfg.add_optimization_profile(p1)

    t0 = time.perf_counter()
    plan = builder.build_serialized_network(network, cfg)
    if plan is None:
        raise RuntimeError(f"TensorRT engine build failed for {out_path.name}")
    wall = time.perf_counter() - t0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(plan))
    try:
        timing_cache.write_bytes(bytes(cfg.get_timing_cache().serialize()))
        (out_path.parent / (out_path.name + ".meta.json")).write_text(
            json.dumps(
                {
                    "spec": spec.name,
                    "role": role,
                    "schema": _ENGINE_SCHEMA,
                    "wall_seconds": round(wall, 2),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    except OSError:
        pass
    return out_path


def _ensure_engines(
    rt,
    trt,
    weights_path: Path,
    *,
    spec_override: RifeSpec | None,
    cache_dir: Path,
    force: bool = False,
) -> tuple[RifeSpec, dict[str, Path]]:
    digest = file_sha256(weights_path)[:12]
    model_key = f"{weights_path.stem}_{digest}"
    model_dir = cache_dir / model_key
    split_dir = model_dir / "split_onnx"
    eng_dir = model_dir / "engines"
    sm_tag = _gpu_sm_tag(rt)
    meta_path = eng_dir / "_meta.json"

    meta_valid = False
    if not force and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                int(meta.get("schema", 0)) == _ENGINE_SCHEMA
                and str(meta.get("trt_version", "")) == str(getattr(trt, "__version__", ""))
                and (sm_tag == "unknown" or str(meta.get("sm", "")) == sm_tag)
            ):
                meta_valid = True
                sp_dict = dict(meta["spec"])
                sp_dict["scales"] = tuple(sp_dict["scales"])
                sp = RifeSpec(**sp_dict)
                if spec_override is None or spec_override.name == sp.name:
                    eng_paths = {
                        role: eng_dir / f"rife_{sp.name}_{role}_dyn_fp16.engine"
                        for role in sp.roles
                    }
                    if all(p.is_file() and p.stat().st_size > _MIN_ENGINE_BYTES for p in eng_paths.values()):
                        return sp, eng_paths
        except (OSError, ValueError, TypeError, KeyError):
            pass

    sp, split_paths = load_weights_to_split_onnx(
        weights_path,
        out_dir=split_dir,
        spec=spec_override,
        force=force,
    )
    eng_dir.mkdir(parents=True, exist_ok=True)
    eng_paths = {
        role: eng_dir / f"rife_{sp.name}_{role}_dyn_fp16.engine"
        for role in sp.roles
    }
    timing_cache = cache_dir / f"_timing_sm{sm_tag.replace('.', '')}.cache"

    for role in sp.roles:
        dst = eng_paths[role]
        if not force and meta_valid and dst.is_file() and dst.stat().st_size > _MIN_ENGINE_BYTES:
            continue
        _build_sub_engine(rt, trt, sp, role, split_paths[role], dst, timing_cache)

    try:
        meta_path.write_text(
            json.dumps(
                {
                    "schema": _ENGINE_SCHEMA,
                    "sm": sm_tag,
                    "trt_version": str(getattr(trt, "__version__", "")),
                    "spec": {
                        "name": sp.name,
                        "c_enc": sp.c_enc,
                        "c_feat": sp.c_feat,
                        "scales": list(sp.scales),
                        "modulo": sp.modulo,
                        "prune_all_blocks": sp.prune_all_blocks,
                        "c_mid": sp.c_mid,
                        "n_convblocks": sp.n_convblocks,
                        "activation": sp.activation,
                        "leaky_alpha": sp.leaky_alpha,
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    except OSError:
        pass
    return sp, eng_paths


class _DualProfileRunner:
    """Zero-allocation TensorRT runner with landscape/portrait profiles and shared scratch."""

    def __init__(self, engine_path: Path, runtime, *, is_nhwc: bool = False):
        self.path = engine_path
        self.is_nhwc = bool(is_nhwc)
        self.engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TRT engine: {engine_path}")
        if hasattr(self.engine, "create_execution_context_without_device_memory"):
            self.context = self.engine.create_execution_context_without_device_memory()
            self.uses_shared_scratch = True
        else:
            self.context = self.engine.create_execution_context()
            self.uses_shared_scratch = False
        self.in_name = self.engine.get_tensor_name(0)
        self.out_name = self.engine.get_tensor_name(1)
        self.scratch_bytes = 0

    def configure(self, in_shape: tuple[int, int, int, int], stream_ptr: int) -> None:
        h, w = (in_shape[1], in_shape[2]) if self.is_nhwc else (in_shape[2], in_shape[3])
        prof_idx = 1 if h > w else 0
        self.context.set_optimization_profile_async(prof_idx, int(stream_ptr))
        if not self.context.set_input_shape(self.in_name, in_shape):
            raise RuntimeError(f"TRT set_input_shape failed on {self.path.name}: {in_shape}")
        self.scratch_bytes = (
            int(self.context.update_device_memory_size_for_shapes())
            if self.uses_shared_scratch
            else 0
        )

    def bind_scratch(self, ptr: int, nbytes: int) -> None:
        if self.uses_shared_scratch and self.scratch_bytes > 0:
            self.context.set_device_memory(int(ptr), int(nbytes))

    def run(self, in_ptr: int, out_ptr: int, stream_ptr: int) -> None:
        self.context.set_tensor_address(self.in_name, int(in_ptr))
        self.context.set_tensor_address(self.out_name, int(out_ptr))
        if not self.context.execute_async_v3(stream_handle=int(stream_ptr)):
            raise RuntimeError(f"TRT execute_async_v3 failed on {self.path.name}")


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

    # PyTorch-compatible tensor (duck-typed — never imports torch!)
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

    # __cuda_array_interface__ (CuPy / Numba CUDA / JAX / etc.)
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


class CudaTrtBackend(VfiBackend):
    """Pure ``cuda-python`` + dual-profile TensorRT FP16 + CUDA Graph RIFE backend."""

    def __init__(
        self,
        weights_path: str | Path,
        *,
        spec: str | RifeSpec | None = None,
        scale: str | float = "auto",
        cache_dir: str | Path | None = None,
        use_cuda_graph: bool = True,
    ):
        drv, rt, trt = _import_cuda_and_trt()
        self._drv = drv
        self._rt = rt
        self._trt = trt

        # Ensure primary CUDA context is active on device 0
        _check_rt(rt, rt.cudaFree(0), "init primary context")

        self.weights_path = Path(weights_path).expanduser().resolve()
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"RIFE weights not found: {self.weights_path}")

        env_cache = os.environ.get("NEO_RIFE_CACHE_DIR", "")
        self._cache_dir = (
            Path(cache_dir).expanduser().resolve()
            if cache_dir is not None
            else (Path(env_cache) if env_cache else (Path.home() / ".cache" / "neo_rife"))
        )
        self._scale_setting = normalize_scale(scale)
        self._use_cuda_graph_req = bool(use_cuda_graph)

        spec_override = spec_for(spec) if spec is not None else None
        self.spec, self._eng_paths = _ensure_engines(
            rt,
            trt,
            self.weights_path,
            spec_override=spec_override,
            cache_dir=self._cache_dir,
        )

        # Load precompiled multi-arch CUDA kernels (zero nvcc / zero NVRTC!)
        self._kmod = _KernelModule(drv)
        self._bind_kernels()

        # Non-blocking default stream (for numpy/CPU calls) & private capture stream (avoids CUDA error 901)
        nb_flag = int(rt.cudaStreamNonBlocking)
        err, ds = rt.cudaStreamCreateWithFlags(nb_flag)
        _check_rt(rt, err, "create default stream")
        self._default_stream = int(ds)
        err, cs = rt.cudaStreamCreateWithFlags(nb_flag)
        _check_rt(rt, err, "create capture stream")
        self._capture_stream = int(cs)

        # Deserialize TensorRT runtime & sub-engines once; reconfigure cheaply on shape change
        self._trt_runtime = trt.Runtime(_get_trt_logger(trt))
        try:
            self._r_enc = _DualProfileRunner(self._eng_paths["enc"], self._trt_runtime, is_nhwc=False)
            self._r_blocks = [
                _DualProfileRunner(
                    self._eng_paths[f"b{i}"],
                    self._trt_runtime,
                    is_nhwc=self.spec.block_uses_nhwc_input(i),
                )
                for i in range(self.spec.n_blocks)
            ]
        except RuntimeError:
            # Auto-rebuild once on cross-GPU / stale serialized plan mismatch
            self.spec, self._eng_paths = _ensure_engines(
                rt,
                trt,
                self.weights_path,
                spec_override=spec_override,
                cache_dir=self._cache_dir,
                force=True,
            )
            self._r_enc = _DualProfileRunner(self._eng_paths["enc"], self._trt_runtime, is_nhwc=False)
            self._r_blocks = [
                _DualProfileRunner(
                    self._eng_paths[f"b{i}"],
                    self._trt_runtime,
                    is_nhwc=self.spec.block_uses_nhwc_input(i),
                )
                for i in range(self.spec.n_blocks)
            ]

        # Dynamic shape state & preallocated buffers
        self._cur_shape: tuple[int, int] | None = None
        self._h_orig = 0
        self._w_orig = 0
        self._h_pad = 0
        self._w_pad = 0
        self._h_f = 0
        self._w_f = 0
        self._is_scaled = False
        self._is_exact_2x = False
        self._flow_mul_x = np.float32(1.0)
        self._flow_mul_y = np.float32(1.0)

        self._scratch: _DeviceBuffer | None = None
        self._params_dev = _DeviceBuffer(rt, 32)
        self._scene_acc_dev = _DeviceBuffer(rt, 16)
        self._scene_acc_host = _PinnedBuffer(rt, 16)

        self._img0_full_rgba: _DeviceBuffer | None = None
        self._img1_full_rgba: _DeviceBuffer | None = None
        self._img0_work: _DeviceBuffer | None = None
        self._img1_work: _DeviceBuffer | None = None
        self._img0_work_rgba: _DeviceBuffer | None = None
        self._img1_work_rgba: _DeviceBuffer | None = None
        self._f0: _DeviceBuffer | None = None
        self._f1: _DeviceBuffer | None = None
        self._f0_p: _DeviceBuffer | None = None
        self._f1_p: _DeviceBuffer | None = None
        self._f0_pb: _DeviceBuffer | None = None
        self._f1_pb: _DeviceBuffer | None = None
        self._b_in: list[_DeviceBuffer] = []
        self._b_out: list[_DeviceBuffer] = []
        self._fl_buf: list[_DeviceBuffer | None] = []
        self._grid_blocks: list[tuple[int, int]] = []
        self._use_stcs_blocks: list[bool] = []
        self._last_fl_ptr = 0

        # Host staging buffers (only allocated when CPU numpy/torch inputs are passed)
        self._stage_in0_dev: _DeviceBuffer | None = None
        self._stage_in1_dev: _DeviceBuffer | None = None
        self._stage_out_dev: _DeviceBuffer | None = None
        self._stage_in0_host: _PinnedBuffer | None = None
        self._stage_in1_host: _PinnedBuffer | None = None
        self._stage_out_host: _PinnedBuffer | None = None
        self._stage_tmap_dev: _DeviceBuffer | None = None
        self._stage_tmap_host: _PinnedBuffer | None = None

        # CUDA Graph cache: key = (f0_ptr, f1_ptr, out_ptr, fmt) -> graphExec handle
        self._use_cuda_graph = self._use_cuda_graph_req
        self._graph_seen: set[tuple[int, int, int, int]] = set()
        self._graph_cache: dict[tuple[int, int, int, int], tuple[Any, Any]] = {}
        self._graph_order: list[tuple[int, int, int, int]] = []
        self._graph_max_entries = 12

        # Cross-frame encoder cache
        self._f0_id: int | None = None
        self._f1_id: int | None = None
        self.encode_hits = 0
        self.encode_runs = 0

    def _bind_kernels(self) -> None:
        k = self._kmod.get_function
        self._k_set_params = k("rife_set_synth_params")
        self._k_pad_dual = {
            _FMT_NCHW_F32: k("rife_nchw_f32_pad_to_dual_f16"),
            _FMT_NHWC_F32: k("rife_nhwc_f32_pad_to_dual_f16"),
            _FMT_RGB24_U8: k("rife_rgb24_u8_pad_to_dual_f16"),
        }
        self._k_pad_rgba = {
            _FMT_NCHW_F32: k("rife_nchw_f32_pad_to_rgba_f16"),
            _FMT_NHWC_F32: k("rife_nhwc_f32_pad_to_rgba_f16"),
            _FMT_RGB24_U8: k("rife_rgb24_u8_pad_to_rgba_f16"),
        }
        self._k_pad_2x_triple = {
            _FMT_NCHW_F32: k("rife_nchw_f32_pad_2x_triple_f16"),
            _FMT_NHWC_F32: k("rife_nhwc_f32_pad_2x_triple_f16"),
            _FMT_RGB24_U8: k("rife_rgb24_u8_pad_2x_triple_f16"),
        }
        self._k_ds_rgba_dual = k("rife_downsample_rgba_to_dual_f16")

        c_enc = self.spec.c_enc
        can_vec_nhwc = self.spec.c_feat <= 8
        self._feat_mode = (
            "c4" if (c_enc == 4 and can_vec_nhwc) else (
                "c8" if (c_enc == 8 and can_vec_nhwc) else (
                    "c16" if (c_enc == 16 and can_vec_nhwc) else "generic"
                )
            )
        )
        if self._feat_mode == "c4":
            self._k_pack_feat = k("rife_pack_feat4_f16")
            self._k_pack_b0_nchw = k("rife_pack_b0_c4_vec_f16")
            self._k_pack_b0_nhwc = k("rife_pack_b0_c4_nhwc_f16")
            self._k_warp_pack_nchw = k("rife_warp_pack_c4_vec_f16")
            self._k_warp_pack_nchw_stcs = k("rife_warp_pack_c4_vec_stcs_f16")
            self._k_warp_pack_nhwc = k("rife_warp_pack_c4_nhwc_f16")
            self._k_warp_pack_nhwc_stcs = k("rife_warp_pack_c4_nhwc_stcs_f16")
        elif self._feat_mode == "c8":
            self._k_pack_feat = k("rife_pack_feat8_f16")
            self._k_pack_b0_nchw = k("rife_pack_b0_c8_vec_f16")
            self._k_pack_b0_nhwc = k("rife_pack_b0_c8_nhwc_f16")
            self._k_warp_pack_nchw = k("rife_warp_pack_c8_vec_f16")
            self._k_warp_pack_nchw_stcs = k("rife_warp_pack_c8_vec_stcs_f16")
            self._k_warp_pack_nhwc = k("rife_warp_pack_c8_nhwc_f16")
            self._k_warp_pack_nhwc_stcs = k("rife_warp_pack_c8_nhwc_stcs_f16")
        elif self._feat_mode == "c16":
            self._k_pack_feat = k("rife_pack_feat16_f16")
            self._k_pack_b0_nchw = k("rife_pack_b0_c16_vec_f16")
            self._k_pack_b0_nhwc = k("rife_pack_b0_c16_nhwc_f16")
            self._k_warp_pack_nchw = k("rife_warp_pack_c16_vec_f16")
            self._k_warp_pack_nchw_stcs = k("rife_warp_pack_c16_vec_stcs_f16")
            self._k_warp_pack_nhwc = k("rife_warp_pack_c16_nhwc_f16")
            self._k_warp_pack_nhwc_stcs = k("rife_warp_pack_c16_nhwc_stcs_f16")
        else:
            self._k_pack_feat = None
            self._k_pack_b0_nchw = k("rife_pack_b0_generic_f16")
            self._k_pack_b0_nhwc = k("rife_pack_b0_generic_nhwc_f16")
            self._k_warp_pack_nchw = k("rife_warp_pack_generic_f16")
            self._k_warp_pack_nchw_stcs = self._k_warp_pack_nchw
            self._k_warp_pack_nhwc = k("rife_warp_pack_generic_nhwc_f16")
            self._k_warp_pack_nhwc_stcs = self._k_warp_pack_nhwc

        self._k_final_blend = {
            _FMT_NCHW_F32: k("rife_final_warp_blend_nchw_f32"),
            _FMT_NHWC_F32: k("rife_final_warp_blend_nhwc_f32"),
            _FMT_RGB24_U8: k("rife_final_warp_blend_rgb24_u8"),
        }
        self._k_final_blend_2x2 = {
            _FMT_NCHW_F32: k("rife_final_warp_blend_nchw_f32_2x2"),
            _FMT_NHWC_F32: k("rife_final_warp_blend_nhwc_f32_2x2"),
            _FMT_RGB24_U8: k("rife_final_warp_blend_rgb24_u8_2x2"),
        }
        self._k_scene_l1 = k("rife_scene_l1_diff_rgba_f16")
        self._k_scene_l1_raw = {
            _FMT_NCHW_F32: k("rife_scene_l1_diff_nchw_f32"),
            _FMT_NHWC_F32: k("rife_scene_l1_diff_nhwc_f32"),
            _FMT_RGB24_U8: k("rife_scene_l1_diff_rgb24_u8"),
        }

    def _clear_graphs(self) -> None:
        for _key, (g_exec, graph) in self._graph_cache.items():
            try:
                self._rt.cudaGraphExecDestroy(g_exec)
            except Exception:
                pass
            try:
                self._rt.cudaGraphDestroy(graph)
            except Exception:
                pass
        self._graph_cache.clear()
        self._graph_order.clear()
        self._graph_seen.clear()

    def _free_shape_buffers(self) -> None:
        self._clear_graphs()
        for buf in (
            self._scratch,
            self._img0_full_rgba,
            self._img1_full_rgba,
            self._img0_work,
            self._img1_work,
            self._f0,
            self._f1,
            self._f0_pb,
            self._f1_pb,
        ):
            if buf is not None:
                buf.close()
        if self._is_scaled:
            for buf in (self._img0_work_rgba, self._img1_work_rgba):
                if buf is not None:
                    buf.close()
        if self._feat_mode in ("c4", "c8", "c16"):
            for buf in (self._f0_p, self._f1_p):
                if buf is not None:
                    buf.close()
        for buf in self._b_in:
            buf.close()
        for buf in self._b_out:
            buf.close()
        for buf in self._fl_buf:
            if buf is not None:
                buf.close()

        self._scratch = None
        self._img0_full_rgba = self._img1_full_rgba = None
        self._img0_work = self._img1_work = None
        self._img0_work_rgba = self._img1_work_rgba = None
        self._f0 = self._f1 = None
        self._f0_p = self._f1_p = None
        self._f0_pb = self._f1_pb = None
        self._b_in.clear()
        self._b_out.clear()
        self._fl_buf.clear()
        self._grid_blocks.clear()
        self._use_stcs_blocks.clear()
        self._f0_id = self._f1_id = None

    def _ensure_shape(self, h_orig: int, w_orig: int, stream_ptr: int) -> None:
        if self._cur_shape == (h_orig, w_orig):
            return
        _check_rt(self._rt, self._rt.cudaStreamSynchronize(stream_ptr), "sync before resize")
        self._free_shape_buffers()

        mod = self.spec.modulo
        w_pad, h_pad = compute_pad_dims(w_orig, h_orig, mod)
        w_f, h_f = compute_work_dims(w_orig, h_orig, self._scale_setting, self.spec)

        self._h_orig, self._w_orig = h_orig, w_orig
        self._h_pad, self._w_pad = h_pad, w_pad
        self._h_f, self._w_f = h_f, w_f
        self._is_scaled = (w_f != w_pad) or (h_f != h_pad)
        self._is_exact_2x = self._is_scaled and (h_pad == 2 * h_f) and (w_pad == 2 * w_f)
        self._flow_mul_x = np.float32(float(w_pad) / float(w_f))
        self._flow_mul_y = np.float32(float(h_pad) / float(h_f))

        self._r_enc.configure((1, 3, h_f, w_f), stream_ptr)
        for k, runner in enumerate(self._r_blocks):
            div = self.spec.scales[k]
            hk, wk = h_f // div, w_f // div
            c_in_k = self.spec.block_in_channels_padded(k)
            shape_k = (1, hk, wk, c_in_k) if runner.is_nhwc else (1, c_in_k, hk, wk)
            runner.configure(shape_k, stream_ptr)

        all_runners = [self._r_enc] + self._r_blocks
        max_scratch = max((r.scratch_bytes for r in all_runners), default=0)
        if max_scratch > 0:
            self._scratch = _DeviceBuffer(self._rt, max_scratch)
            for r in all_runners:
                r.bind_scratch(self._scratch.ptr, max_scratch)

        rt = self._rt
        rgba_full_bytes = h_pad * w_pad * 4 * 2
        work_planar_bytes = 3 * h_f * w_f * 2
        self._img0_full_rgba = _DeviceBuffer(rt, rgba_full_bytes)
        self._img1_full_rgba = _DeviceBuffer(rt, rgba_full_bytes)
        self._img0_work = _DeviceBuffer(rt, work_planar_bytes)
        self._img1_work = _DeviceBuffer(rt, work_planar_bytes)
        if self._is_scaled:
            rgba_work_bytes = h_f * w_f * 4 * 2
            self._img0_work_rgba = _DeviceBuffer(rt, rgba_work_bytes)
            self._img1_work_rgba = _DeviceBuffer(rt, rgba_work_bytes)
        else:
            self._img0_work_rgba = self._img0_full_rgba
            self._img1_work_rgba = self._img1_full_rgba

        feat_planar_bytes = self.spec.c_enc * h_f * w_f * 2
        self._f0 = _DeviceBuffer(rt, feat_planar_bytes)
        self._f1 = _DeviceBuffer(rt, feat_planar_bytes)
        if self._feat_mode == "c4":
            self._f0_p = _DeviceBuffer(rt, h_f * w_f * 4 * 2)
            self._f1_p = _DeviceBuffer(rt, h_f * w_f * 4 * 2)
            self._f0_pb = self._f1_pb = None
        elif self._feat_mode in ("c8", "c16"):
            self._f0_p = _DeviceBuffer(rt, h_f * w_f * 8 * 2)
            self._f1_p = _DeviceBuffer(rt, h_f * w_f * 8 * 2)
            if self._feat_mode == "c16":
                self._f0_pb = _DeviceBuffer(rt, h_f * w_f * 8 * 2)
                self._f1_pb = _DeviceBuffer(rt, h_f * w_f * 8 * 2)
            else:
                self._f0_pb = self._f1_pb = None
        else:
            self._f0_p = self._f0
            self._f1_p = self._f1
            self._f0_pb = self._f1_pb = None

        last_nhwc = self.spec.block_uses_nhwc_input(self.spec.n_blocks - 1)
        for k in range(self.spec.n_blocks):
            div = self.spec.scales[k]
            hk, wk = h_f // div, w_f // div
            is_nhwc_k = self.spec.block_uses_nhwc_input(k)
            in_bytes = self.spec.block_in_channels_padded(k) * hk * wk * 2
            out_bytes = self.spec.block_out_channels(k) * hk * wk * 2
            self._b_in.append(_DeviceBuffer(rt, in_bytes))
            self._b_out.append(_DeviceBuffer(rt, out_bytes))
            if (0 < k < self.spec.n_blocks - 1) or (k == self.spec.n_blocks - 1 and last_nhwc and k > 0):
                self._fl_buf.append(_DeviceBuffer(rt, 4 * hk * wk * 2))
            else:
                self._fl_buf.append(None)
            if is_nhwc_k:
                self._grid_blocks.append(((wk + 31) // 32, (hk + 3) // 4))
            else:
                self._grid_blocks.append(((wk + 15) // 16, (hk + 15) // 16))
            self._use_stcs_blocks.append(in_bytes > (36 << 20))

        self._grid_pad_2px = ((((w_pad + 1) // 2) + 31) // 32, (h_pad + 7) // 8)
        self._grid_work_16 = ((w_f + 15) // 16, (h_f + 15) // 16)
        self._grid_work_32x8 = ((w_f + 31) // 32, (h_f + 7) // 8)
        self._grid_orig_16 = ((w_orig + 15) // 16, (h_orig + 15) // 16)
        if last_nhwc and self._fl_buf[-1] is not None:
            self._last_fl_ptr = self._fl_buf[-1].ptr
        else:
            ch_fl_last = 8 + 2 * self.spec.c_enc + self.spec.c_feat
            self._last_fl_ptr = self._b_in[-1].ptr + ch_fl_last * h_f * w_f * 2

        self._cur_shape = (h_orig, w_orig)
        self._use_cuda_graph = self._use_cuda_graph_req
        self._f0_id = self._f1_id = None

    def _ensure_stage_buffers(self, nbytes: int) -> None:
        if self._stage_in0_dev is None or self._stage_in0_dev.nbytes < nbytes:
            for b in (
                self._stage_in0_dev,
                self._stage_in1_dev,
                self._stage_out_dev,
                self._stage_in0_host,
                self._stage_in1_host,
                self._stage_out_host,
            ):
                if b is not None:
                    b.close()
            self._stage_in0_dev = _DeviceBuffer(self._rt, nbytes)
            self._stage_in1_dev = _DeviceBuffer(self._rt, nbytes)
            self._stage_out_dev = _DeviceBuffer(self._rt, nbytes)
            self._stage_in0_host = _PinnedBuffer(self._rt, nbytes)
            self._stage_in1_host = _PinnedBuffer(self._rt, nbytes)
            self._stage_out_host = _PinnedBuffer(self._rt, nbytes)

    def invalidate_cache(self) -> None:
        self._f0_id = None
        self._f1_id = None

    def _encode_slot(
        self,
        src_ptr: int,
        src_fmt: int,
        img_full_rgba: _DeviceBuffer,
        img_work: _DeviceBuffer,
        img_work_rgba: _DeviceBuffer,
        feat_buf: _DeviceBuffer,
        feat_pa: _DeviceBuffer,
        feat_pb: _DeviceBuffer | None,
        stream_ptr: int,
    ) -> None:
        if not self._is_scaled:
            self._kmod.launch(
                self._k_pad_dual[src_fmt],
                self._grid_pad_2px,
                (32, 8),
                (
                    np.uint64(src_ptr),
                    img_work,
                    img_full_rgba,
                    self._h_orig,
                    self._w_orig,
                    self._h_pad,
                    self._w_pad,
                ),
                stream_ptr,
            )
        elif self._is_exact_2x:
            self._kmod.launch(
                self._k_pad_2x_triple[src_fmt],
                self._grid_work_32x8,
                (32, 8),
                (
                    np.uint64(src_ptr),
                    img_full_rgba,
                    img_work,
                    img_work_rgba,
                    self._h_orig,
                    self._w_orig,
                    self._h_pad,
                    self._w_pad,
                ),
                stream_ptr,
            )
        else:
            self._kmod.launch(
                self._k_pad_rgba[src_fmt],
                self._grid_pad_2px,
                (32, 8),
                (
                    np.uint64(src_ptr),
                    img_full_rgba,
                    self._h_orig,
                    self._w_orig,
                    self._h_pad,
                    self._w_pad,
                ),
                stream_ptr,
            )
            self._kmod.launch(
                self._k_ds_rgba_dual,
                self._grid_work_32x8,
                (32, 8),
                (
                    img_full_rgba,
                    img_work,
                    img_work_rgba,
                    self._h_pad,
                    self._w_pad,
                    self._h_f,
                    self._w_f,
                ),
                stream_ptr,
            )

        self._r_enc.run(img_work.ptr, feat_buf.ptr, stream_ptr)

        if self._feat_mode in ("c4", "c8"):
            self._kmod.launch(
                self._k_pack_feat,
                self._grid_work_32x8,
                (32, 8),
                (feat_buf, feat_pa, self._h_f, self._w_f),
                stream_ptr,
            )
        elif self._feat_mode == "c16":
            assert feat_pb is not None
            self._kmod.launch(
                self._k_pack_feat,
                self._grid_work_32x8,
                (32, 8),
                (feat_buf, feat_pa, feat_pb, self._h_f, self._w_f),
                stream_ptr,
            )
        self.encode_runs += 1

    def _d2d_copy(self, dst: _DeviceBuffer, src: _DeviceBuffer, nbytes: int, stream_ptr: int) -> None:
        d2d = self._rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice
        _check_rt(self._rt, self._rt.cudaMemcpyAsync(dst.ptr, src.ptr, nbytes, d2d, stream_ptr), "d2d dup")

    def _prepare_pair(
        self,
        prev_idx: int | None,
        cur_idx: int | None,
        src0_ptr: int,
        src1_ptr: int,
        src_fmt: int,
        stream_ptr: int,
    ) -> None:
        assert self._img0_full_rgba is not None and self._img1_full_rgba is not None
        assert self._img0_work is not None and self._img1_work is not None
        assert self._img0_work_rgba is not None and self._img1_work_rgba is not None
        assert self._f0 is not None and self._f1 is not None
        assert self._f0_p is not None and self._f1_p is not None

        if prev_idx is not None and prev_idx == self._f1_id:
            # Strict swap invariant: never alias planar _img_work onto _img_full_rgba!
            self._f0, self._f1 = self._f1, self._f0
            self._f0_p, self._f1_p = self._f1_p, self._f0_p
            self._f0_pb, self._f1_pb = self._f1_pb, self._f0_pb
            self._img0_full_rgba, self._img1_full_rgba = self._img1_full_rgba, self._img0_full_rgba
            self._img0_work, self._img1_work = self._img1_work, self._img0_work
            if self._is_scaled:
                self._img0_work_rgba, self._img1_work_rgba = self._img1_work_rgba, self._img0_work_rgba
            else:
                self._img0_work_rgba, self._img1_work_rgba = self._img0_full_rgba, self._img1_full_rgba
            self._f0_id, self._f1_id = self._f1_id, self._f0_id

        if prev_idx is not None and prev_idx == self._f0_id:
            self.encode_hits += 1
        else:
            self._encode_slot(
                src0_ptr,
                src_fmt,
                self._img0_full_rgba,
                self._img0_work,
                self._img0_work_rgba,
                self._f0,
                self._f0_p,
                self._f0_pb,
                stream_ptr,
            )
            self._f0_id = prev_idx

        if cur_idx is not None and cur_idx == self._f1_id:
            self.encode_hits += 1
        elif cur_idx is not None and cur_idx == self._f0_id:
            self._d2d_copy(self._f1, self._f0, self._f0.nbytes, stream_ptr)
            self._d2d_copy(self._img1_full_rgba, self._img0_full_rgba, self._img0_full_rgba.nbytes, stream_ptr)
            self._d2d_copy(self._img1_work, self._img0_work, self._img0_work.nbytes, stream_ptr)
            if self._is_scaled:
                self._d2d_copy(self._img1_work_rgba, self._img0_work_rgba, self._img0_work_rgba.nbytes, stream_ptr)
            if self._f0_p is not self._f0:
                self._d2d_copy(self._f1_p, self._f0_p, self._f0_p.nbytes, stream_ptr)
            if self._f0_pb is not None and self._f1_pb is not None:
                self._d2d_copy(self._f1_pb, self._f0_pb, self._f0_pb.nbytes, stream_ptr)
            self._f1_id = cur_idx
            self.encode_hits += 1
        else:
            self._encode_slot(
                src1_ptr,
                src_fmt,
                self._img1_full_rgba,
                self._img1_work,
                self._img1_work_rgba,
                self._f1,
                self._f1_p,
                self._f1_pb,
                stream_ptr,
            )
            self._f1_id = cur_idx

    def _run_synthesize_body(self, out_ptr: int, out_fmt: int, stream_ptr: int) -> None:
        assert self._img0_full_rgba is not None and self._img1_full_rgba is not None
        assert self._img0_work_rgba is not None and self._img1_work_rgba is not None
        assert self._f0_p is not None and self._f1_p is not None

        p_ptr = np.uint64(self._params_dev.ptr)
        c_feat = np.int32(self.spec.c_feat)
        div0 = self.spec.scales[0]
        h0, w0 = self._h_f // div0, self._w_f // div0

        b0_nhwc = self.spec.block_uses_nhwc_input(0)
        b0_fn = self._k_pack_b0_nhwc if b0_nhwc else self._k_pack_b0_nchw
        b0_blk = (32, 4) if b0_nhwc else (16, 16)

        if self._feat_mode in ("c4", "c8"):
            self._kmod.launch(
                b0_fn,
                self._grid_blocks[0],
                b0_blk,
                (
                    self._img0_work_rgba,
                    self._img1_work_rgba,
                    self._f0_p,
                    self._f1_p,
                    p_ptr,
                    self._b_in[0],
                    self._h_f,
                    self._w_f,
                    h0,
                    w0,
                ),
                stream_ptr,
            )
        elif self._feat_mode == "c16":
            assert self._f0_pb is not None and self._f1_pb is not None
            self._kmod.launch(
                b0_fn,
                self._grid_blocks[0],
                b0_blk,
                (
                    self._img0_work_rgba,
                    self._img1_work_rgba,
                    self._f0_p,
                    self._f0_pb,
                    self._f1_p,
                    self._f1_pb,
                    p_ptr,
                    self._b_in[0],
                    self._h_f,
                    self._w_f,
                    h0,
                    w0,
                ),
                stream_ptr,
            )
        else:
            self._kmod.launch(
                b0_fn,
                self._grid_blocks[0],
                b0_blk,
                (
                    self._img0_work_rgba,
                    self._img1_work_rgba,
                    self._f0_p,
                    self._f1_p,
                    p_ptr,
                    self._b_in[0],
                    self._h_f,
                    self._w_f,
                    h0,
                    w0,
                    self.spec.c_enc,
                ),
                stream_ptr,
            )

        self._r_blocks[0].run(self._b_in[0].ptr, self._b_out[0].ptr, stream_ptr)

        for k in range(self.spec.n_blocks - 1):
            div_cur = self.spec.scales[k]
            div_nxt = self.spec.scales[k + 1]
            hb, wb = self._h_f // div_cur, self._w_f // div_cur
            ht, wt = self._h_f // div_nxt, self._w_f // div_nxt
            fl_prev = np.uint64(0 if self._fl_buf[k] is None else self._fl_buf[k].ptr)
            fl_next = np.uint64(0 if self._fl_buf[k + 1] is None else self._fl_buf[k + 1].ptr)
            df_scale = np.float32(float(div_cur))
            fl_in_scale = np.float32(1.0 / float(div_nxt))
            nxt_nhwc = self.spec.block_uses_nhwc_input(k + 1)
            if nxt_nhwc:
                wp_fn = self._k_warp_pack_nhwc_stcs if self._use_stcs_blocks[k + 1] else self._k_warp_pack_nhwc
                wp_blk = (32, 4)
            else:
                wp_fn = self._k_warp_pack_nchw_stcs if self._use_stcs_blocks[k + 1] else self._k_warp_pack_nchw
                wp_blk = (16, 16)

            if self._feat_mode in ("c4", "c8"):
                self._kmod.launch(
                    wp_fn,
                    self._grid_blocks[k + 1],
                    wp_blk,
                    (
                        self._img0_work_rgba,
                        self._img1_work_rgba,
                        self._f0_p,
                        self._f1_p,
                        fl_prev,
                        self._b_out[k],
                        p_ptr,
                        self._b_in[k + 1],
                        fl_next,
                        self._h_f,
                        self._w_f,
                        hb,
                        wb,
                        ht,
                        wt,
                        c_feat,
                        df_scale,
                        fl_in_scale,
                    ),
                    stream_ptr,
                )
            elif self._feat_mode == "c16":
                assert self._f0_pb is not None and self._f1_pb is not None
                self._kmod.launch(
                    wp_fn,
                    self._grid_blocks[k + 1],
                    wp_blk,
                    (
                        self._img0_work_rgba,
                        self._img1_work_rgba,
                        self._f0_p,
                        self._f0_pb,
                        self._f1_p,
                        self._f1_pb,
                        fl_prev,
                        self._b_out[k],
                        p_ptr,
                        self._b_in[k + 1],
                        fl_next,
                        self._h_f,
                        self._w_f,
                        hb,
                        wb,
                        ht,
                        wt,
                        c_feat,
                        df_scale,
                        fl_in_scale,
                    ),
                    stream_ptr,
                )
            else:
                self._kmod.launch(
                    wp_fn,
                    self._grid_blocks[k + 1],
                    wp_blk,
                    (
                        self._img0_work_rgba,
                        self._img1_work_rgba,
                        self._f0_p,
                        self._f1_p,
                        fl_prev,
                        self._b_out[k],
                        p_ptr,
                        self._b_in[k + 1],
                        fl_next,
                        self._h_f,
                        self._w_f,
                        hb,
                        wb,
                        ht,
                        wt,
                        self.spec.c_enc,
                        c_feat,
                        df_scale,
                        fl_in_scale,
                    ),
                    stream_ptr,
                )

            self._r_blocks[k + 1].run(self._b_in[k + 1].ptr, self._b_out[k + 1].ptr, stream_ptr)

        if self._is_exact_2x:
            self._kmod.launch(
                self._k_final_blend_2x2[out_fmt],
                self._grid_work_16,
                (16, 16),
                (
                    self._img0_full_rgba,
                    self._img1_full_rgba,
                    np.uint64(self._last_fl_ptr),
                    self._b_out[-1],
                    np.uint64(out_ptr),
                    self._h_orig,
                    self._w_orig,
                    self._h_pad,
                    self._w_pad,
                    self._h_f,
                    self._w_f,
                    self._flow_mul_x,
                    self._flow_mul_y,
                ),
                stream_ptr,
            )
        else:
            self._kmod.launch(
                self._k_final_blend[out_fmt],
                self._grid_orig_16,
                (16, 16),
                (
                    self._img0_full_rgba,
                    self._img1_full_rgba,
                    np.uint64(self._last_fl_ptr),
                    self._b_out[-1],
                    np.uint64(out_ptr),
                    self._h_orig,
                    self._w_orig,
                    self._h_pad,
                    self._w_pad,
                    self._h_f,
                    self._w_f,
                    self._flow_mul_x,
                    self._flow_mul_y,
                ),
                stream_ptr,
            )

    def _evict_graphs_if_needed(self) -> None:
        while len(self._graph_order) >= self._graph_max_entries:
            old_key = self._graph_order.pop(0)
            entry = self._graph_cache.pop(old_key, None)
            if entry is not None:
                g_exec, graph = entry
                try:
                    self._rt.cudaGraphExecDestroy(g_exec)
                except Exception:
                    pass
                try:
                    self._rt.cudaGraphDestroy(graph)
                except Exception:
                    pass

    def _resolve_tmap_device_ptr(
        self,
        t_map_item: Any,
        stream_ptr: int,
    ) -> tuple[int, int, int, Any]:
        if t_map_item is None:
            return 0, 0, 0, None
        is_cuda, ptr, ht, wt, nbytes, keep = _inspect_t_map(t_map_item)
        if is_cuda:
            return ptr, ht, wt, keep
        if self._stage_tmap_dev is None or self._stage_tmap_dev.nbytes < nbytes:
            for b in (self._stage_tmap_dev, self._stage_tmap_host):
                if b is not None:
                    b.close()
            self._stage_tmap_dev = _DeviceBuffer(self._rt, nbytes)
            self._stage_tmap_host = _PinnedBuffer(self._rt, nbytes)
        assert self._stage_tmap_dev is not None and self._stage_tmap_host is not None
        ctypes.memmove(self._stage_tmap_host.ptr, ptr, nbytes)
        h2d = self._rt.cudaMemcpyKind.cudaMemcpyHostToDevice
        _check_rt(
            self._rt,
            self._rt.cudaMemcpyAsync(
                self._stage_tmap_dev.ptr,
                self._stage_tmap_host.ptr,
                nbytes,
                h2d,
                stream_ptr,
            ),
            "h2d t_map",
        )
        return self._stage_tmap_dev.ptr, ht, wt, keep

    def _synthesize_at(
        self,
        alpha: float,
        out_ptr: int,
        out_fmt: int,
        stream_ptr: int,
        *,
        t_map_ptr: int = 0,
        ht_map: int = 0,
        wt_map: int = 0,
    ) -> None:
        assert self._f0 is not None and self._f1 is not None
        self._kmod.launch(
            self._k_set_params,
            (1,),
            (1,),
            (
                np.uint64(self._params_dev.ptr),
                np.uint64(t_map_ptr),
                np.float32(alpha),
                int(ht_map),
                int(wt_map),
            ),
            stream_ptr,
        )

        key = (self._f0.ptr, self._f1.ptr, int(out_ptr), out_fmt)
        if self._use_cuda_graph and self._feat_mode in ("c4", "c8", "c16"):
            entry = self._graph_cache.get(key)
            if entry is not None:
                g_exec, _graph = entry
                _check_rt(self._rt, self._rt.cudaGraphLaunch(g_exec, stream_ptr), "cudaGraphLaunch")
                return
            if key in self._graph_seen:
                try:
                    _check_rt(self._rt, self._rt.cudaStreamSynchronize(stream_ptr), "pre-capture sync")
                    mode = self._rt.cudaStreamCaptureMode.cudaStreamCaptureModeRelaxed
                    _check_rt(self._rt, self._rt.cudaStreamBeginCapture(self._capture_stream, mode), "beginCapture")
                    try:
                        self._run_synthesize_body(int(out_ptr), out_fmt, self._capture_stream)
                    except Exception:
                        try:
                            self._rt.cudaStreamEndCapture(self._capture_stream)
                        except Exception:
                            pass
                        raise
                    err, graph = self._rt.cudaStreamEndCapture(self._capture_stream)
                    _check_rt(self._rt, err, "endCapture")
                    err, g_exec = self._rt.cudaGraphInstantiate(graph, 0)
                    _check_rt(self._rt, err, "graphInstantiate")
                    self._evict_graphs_if_needed()
                    self._graph_cache[key] = (g_exec, graph)
                    self._graph_order.append(key)
                    _check_rt(self._rt, self._rt.cudaGraphLaunch(g_exec, stream_ptr), "cudaGraphLaunch")
                    return
                except Exception:
                    self._use_cuda_graph = False
            else:
                self._graph_seen.add(key)

        self._run_synthesize_body(int(out_ptr), out_fmt, stream_ptr)

    def _allocate_host_output(self, desc0: _ArrayDesc) -> Any:
        shape = tuple(int(d) for d in desc0.obj.shape)
        if desc0.kind == "torch":
            return desc0.obj.new_empty(shape)
        return np.empty(shape, dtype=desc0.dtype)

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
        d0 = _inspect_array(img0)
        d1 = _inspect_array(img1)
        if (d0.height, d0.width) != (d1.height, d1.width) or d0.fmt != d1.fmt:
            raise ValueError(
                f"Input frames must share shape and layout: got "
                f"({d0.height}, {d0.width}, fmt={d0.fmt}) vs ({d1.height}, {d1.width}, fmt={d1.fmt})"
            )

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

        work_stream = int(stream) if stream is not None else (
            d0.stream if d0.stream is not None else self._default_stream
        )
        self._ensure_shape(d0.height, d0.width, work_stream)
        prev_key, cur_key = cache_keys if cache_keys is not None else (None, None)

        if d0.is_cuda and d1.is_cuda:
            self._prepare_pair(prev_key, cur_key, d0.ptr, d1.ptr, d0.fmt, work_stream)
            if out is not None:
                out_list = [out] if scalar_mode else list(out)
                if len(out_list) != len(t_list):
                    raise ValueError(f"len(out)={len(out_list)} != len(timesteps)={len(t_list)}")
                results = []
                for t_val, tm_item, target in zip(t_list, tmap_list, out_list):
                    od = _inspect_array(target)
                    if not od.is_cuda or od.fmt != d0.fmt or (od.height, od.width) != (d0.height, d0.width):
                        raise ValueError("Zero-copy CUDA 'out' must be a matching CUDA array.")
                    tm_ptr, ht_m, wt_m, _keep = self._resolve_tmap_device_ptr(tm_item, work_stream)
                    self._synthesize_at(
                        t_val, od.ptr, d0.fmt, work_stream, t_map_ptr=tm_ptr, ht_map=ht_m, wt_map=wt_m
                    )
                    results.append(target)
                return results[0] if scalar_mode else results

            # No pre-allocated CUDA output: allocate matching CUDA tensor if possible
            results = []
            for t_val, tm_item in zip(t_list, tmap_list):
                tm_ptr, ht_m, wt_m, _keep = self._resolve_tmap_device_ptr(tm_item, work_stream)
                if d0.kind == "torch":
                    target = d0.obj.new_empty(tuple(int(d) for d in d0.obj.shape))
                    od = _inspect_array(target)
                    self._synthesize_at(
                        t_val, od.ptr, d0.fmt, work_stream, t_map_ptr=tm_ptr, ht_map=ht_m, wt_map=wt_m
                    )
                    results.append(target)
                else:
                    self._ensure_stage_buffers(d0.nbytes)
                    assert self._stage_out_dev is not None and self._stage_out_host is not None
                    self._synthesize_at(
                        t_val,
                        self._stage_out_dev.ptr,
                        d0.fmt,
                        work_stream,
                        t_map_ptr=tm_ptr,
                        ht_map=ht_m,
                        wt_map=wt_m,
                    )
                    d2h = self._rt.cudaMemcpyKind.cudaMemcpyDeviceToHost
                    _check_rt(
                        self._rt,
                        self._rt.cudaMemcpyAsync(
                            self._stage_out_host.ptr,
                            self._stage_out_dev.ptr,
                            d0.nbytes,
                            d2h,
                            work_stream,
                        ),
                        "d2h output",
                    )
                    _check_rt(self._rt, self._rt.cudaStreamSynchronize(work_stream), "sync output")
                    results.append(
                        self._stage_out_host.view_as(tuple(int(d) for d in d0.obj.shape), d0.dtype).copy()
                    )
            return results[0] if scalar_mode else results

        # CPU / mixed staging path via pinned memory
        self._ensure_stage_buffers(d0.nbytes)
        assert self._stage_in0_dev is not None and self._stage_in1_dev is not None
        assert self._stage_in0_host is not None and self._stage_in1_host is not None
        assert self._stage_out_dev is not None and self._stage_out_host is not None
        h2d = self._rt.cudaMemcpyKind.cudaMemcpyHostToDevice
        d2h = self._rt.cudaMemcpyKind.cudaMemcpyDeviceToHost

        src0_ptr = d0.ptr
        if not d0.is_cuda:
            if prev_key is None or prev_key not in (self._f0_id, self._f1_id):
                ctypes.memmove(self._stage_in0_host.ptr, d0.ptr, d0.nbytes)
                _check_rt(
                    self._rt,
                    self._rt.cudaMemcpyAsync(
                        self._stage_in0_dev.ptr, self._stage_in0_host.ptr, d0.nbytes, h2d, work_stream
                    ),
                    "h2d frame0",
                )
            src0_ptr = self._stage_in0_dev.ptr

        src1_ptr = d1.ptr
        if not d1.is_cuda:
            if cur_key is None or cur_key not in (self._f0_id, self._f1_id):
                ctypes.memmove(self._stage_in1_host.ptr, d1.ptr, d1.nbytes)
                _check_rt(
                    self._rt,
                    self._rt.cudaMemcpyAsync(
                        self._stage_in1_dev.ptr, self._stage_in1_host.ptr, d1.nbytes, h2d, work_stream
                    ),
                    "h2d frame1",
                )
            src1_ptr = self._stage_in1_dev.ptr

        self._prepare_pair(prev_key, cur_key, src0_ptr, src1_ptr, d0.fmt, work_stream)

        shape = tuple(int(d) for d in d0.obj.shape)
        out_list = None
        if out is not None:
            out_list = [out] if scalar_mode else list(out)
            if len(out_list) != len(t_list):
                raise ValueError(f"len(out)={len(out_list)} != len(timesteps)={len(t_list)}")

        results = []
        for idx, (t_val, tm_item) in enumerate(zip(t_list, tmap_list)):
            target = out_list[idx] if out_list is not None else self._allocate_host_output(d0)
            od = _inspect_array(target)
            tm_ptr, ht_m, wt_m, _keep = self._resolve_tmap_device_ptr(tm_item, work_stream)
            if od.is_cuda:
                self._synthesize_at(
                    t_val, od.ptr, d0.fmt, work_stream, t_map_ptr=tm_ptr, ht_map=ht_m, wt_map=wt_m
                )
            else:
                self._synthesize_at(
                    t_val,
                    self._stage_out_dev.ptr,
                    d0.fmt,
                    work_stream,
                    t_map_ptr=tm_ptr,
                    ht_map=ht_m,
                    wt_map=wt_m,
                )
                _check_rt(
                    self._rt,
                    self._rt.cudaMemcpyAsync(
                        self._stage_out_host.ptr, self._stage_out_dev.ptr, d0.nbytes, d2h, work_stream
                    ),
                    "d2h output",
                )
                _check_rt(self._rt, self._rt.cudaStreamSynchronize(work_stream), "sync d2h")
                ctypes.memmove(od.ptr, self._stage_out_host.ptr, d0.nbytes)
            results.append(target)

        return results[0] if scalar_mode else results

    def frame_diff_l1(self, img0: Any, img1: Any, *, step: int = 8) -> float:
        d0 = _inspect_array(img0)
        d1 = _inspect_array(img1)
        if (d0.height, d0.width) != (d1.height, d1.width) or d0.fmt != d1.fmt:
            raise ValueError("frame_diff_l1 inputs must share shape and layout.")
        step_i = max(1, int(step))

        # Fast zero-upload path for host CPU inputs (preserves GPU encoder cache completely)
        if not d0.is_cuda and not d1.is_cuda:
            a = d0.obj
            b = d1.obj
            if d0.fmt == _FMT_NCHW_F32:
                diff = np.abs(a[:, ::step_i, ::step_i] - b[:, ::step_i, ::step_i])
                return float(diff.mean())
            if d0.fmt == _FMT_NHWC_F32:
                diff = np.abs(a[::step_i, ::step_i, :] - b[::step_i, ::step_i, :])
                return float(diff.mean())
            diff = np.abs(
                a[::step_i, ::step_i, :].astype(np.float32)
                - b[::step_i, ::step_i, :].astype(np.float32)
            )
            return float(diff.mean() / 255.0)

        work_stream = d0.stream if d0.stream is not None else self._default_stream
        if d0.is_cuda and d1.is_cuda:
            p0, p1 = d0.ptr, d1.ptr
        else:
            self._ensure_stage_buffers(d0.nbytes)
            assert self._stage_in0_dev is not None and self._stage_in1_dev is not None
            assert self._stage_in0_host is not None and self._stage_in1_host is not None
            h2d = self._rt.cudaMemcpyKind.cudaMemcpyHostToDevice
            if d0.is_cuda:
                p0 = d0.ptr
            else:
                ctypes.memmove(self._stage_in0_host.ptr, d0.ptr, d0.nbytes)
                _check_rt(
                    self._rt,
                    self._rt.cudaMemcpyAsync(
                        self._stage_in0_dev.ptr, self._stage_in0_host.ptr, d0.nbytes, h2d, work_stream
                    ),
                    "h2d diff0",
                )
                p0 = self._stage_in0_dev.ptr
            if d1.is_cuda:
                p1 = d1.ptr
            else:
                ctypes.memmove(self._stage_in1_host.ptr, d1.ptr, d1.nbytes)
                _check_rt(
                    self._rt,
                    self._rt.cudaMemcpyAsync(
                        self._stage_in1_dev.ptr, self._stage_in1_host.ptr, d1.nbytes, h2d, work_stream
                    ),
                    "h2d diff1",
                )
                p1 = self._stage_in1_dev.ptr

        _check_rt(self._rt, self._rt.cudaMemsetAsync(self._scene_acc_dev.ptr, 0, 16, work_stream), "zero diff acc")
        sw = max(1, (d0.width + step_i - 1) // step_i)
        sh = max(1, (d0.height + step_i - 1) // step_i)
        blocks = max(1, min(64, (sw * sh + 255) // 256))
        self._kmod.launch(
            self._k_scene_l1_raw[d0.fmt],
            (blocks,),
            (256,),
            (
                np.uint64(p0),
                np.uint64(p1),
                d0.height,
                d0.width,
                step_i,
                self._scene_acc_dev,
            ),
            work_stream,
        )
        d2h = self._rt.cudaMemcpyKind.cudaMemcpyDeviceToHost
        _check_rt(
            self._rt,
            self._rt.cudaMemcpyAsync(
                self._scene_acc_host.ptr, self._scene_acc_dev.ptr, 16, d2h, work_stream
            ),
            "d2h diff acc",
        )
        _check_rt(self._rt, self._rt.cudaStreamSynchronize(work_stream), "sync diff")
        acc = self._scene_acc_host.view_as((2,), np.dtype(np.uint64))
        total_cnt = int(acc[1])
        if total_cnt <= 0:
            return 0.0
        return float(int(acc[0])) / (1000.0 * float(total_cnt))

    def close(self) -> None:
        self._free_shape_buffers()
        for b in (
            self._stage_in0_dev,
            self._stage_in1_dev,
            self._stage_out_dev,
            self._stage_in0_host,
            self._stage_in1_host,
            self._stage_out_host,
            self._stage_tmap_dev,
            self._stage_tmap_host,
            self._params_dev,
            self._scene_acc_dev,
            self._scene_acc_host,
        ):
            if b is not None:
                b.close()
        self._stage_in0_dev = self._stage_in1_dev = self._stage_out_dev = None
        self._stage_in0_host = self._stage_in1_host = self._stage_out_host = None
        self._stage_tmap_dev = None
        self._stage_tmap_host = None
        self._r_blocks.clear()
        self._r_enc = None  # type: ignore[assignment]
        self._trt_runtime = None
        if self._capture_stream:
            try:
                self._rt.cudaStreamDestroy(self._capture_stream)
            except Exception:
                pass
            self._capture_stream = 0
        if self._default_stream:
            try:
                self._rt.cudaStreamDestroy(self._default_stream)
            except Exception:
                pass
            self._default_stream = 0
        if self._kmod is not None:
            self._kmod.close()
            self._kmod = None  # type: ignore[assignment]
