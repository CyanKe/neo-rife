"""Cross-GPU CudaFusedBackend (b9b0db4) vs CudaTrtBackend benchmark, Roofline,
per-primitive CUDA Event breakdown, wide32 vs wide64 A/B, and sm_75 fallback check.

Designed to run on any NVIDIA GPU (Colab L4 sm_89, A100 sm_80, H100 sm_90, T4 sm_75,
or local RTX 5070 Ti sm_120) and emit a clean JSON report for kernel tuning feedback
plus standalone fused benchmark JSONs for docs/.
"""
from __future__ import annotations

import argparse
import ctypes
import datetime as _dt
import json
import os
import statistics
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(BENCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_pareto import LABELS, WEIGHT_FILE, _round, software_info  # noqa: E402
from gpu_monitor import GpuMonitor  # noqa: E402

TAS_VARIANTS = {
    "4.15_lite": "rife4.15-lite",
    "4.18": "rife4.18",
    "4.20": "rife4.20",
    "4.22": "rife4.22",
    "4.22_lite": "rife4.22-lite",
    "4.25_lite": "rife4.25-lite",
    "4.25": "rife4.25",
    "4.25_heavy": "rife4.25-heavy",
    "4.26": "rife4.26",
    "4.26_heavy": "rife4.26-heavy",
}

CORE_MODELS = ["4.7", "4.15_lite", "4.18", "4.22", "4.25_lite", "4.25", "4.25_heavy", "4.26", "4.26_heavy"]
PROFILE_MODELS = ["4.15_lite", "4.18", "4.25", "4.25_heavy", "4.26", "4.26_heavy"]
WIDE_AB_MODELS = ["4.18", "4.25_heavy", "4.26_heavy"]

DEFAULT_RESOLUTIONS = [
    ("480p", 854, 480, 1.0),
    ("720p", 1280, 720, 1.0),
    ("1080p", 1920, 1080, 1.0),
    ("2k", 2048, 1080, 1.0),
    ("4k_s05", 4096, 2160, 0.5),
    ("4k_s10", 4096, 2160, 1.0),
]


def _iso_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def _make_synth_pool(w: int, h: int, n: int = 8) -> list[np.ndarray]:
    """Deterministic textured RGB uint8 frames with non-trivial motion across frames."""
    y = np.linspace(0.0, 2.0 * np.pi, h, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 2.0 * np.pi, w, dtype=np.float32)[None, :]
    pool = []
    for i in range(n):
        ph = float(i) * 0.18
        r = np.sin(3.0 * x + ph) * 60.0 + np.cos(2.0 * y - ph) * 50.0 + 128.0
        g = np.cos(2.5 * x - 1.5 * y + ph) * 70.0 + 128.0
        b = np.sin(4.0 * (x + y) - ph * 1.3) * 55.0 + 128.0
        frame = np.stack([r, g, b], axis=-1)
        pool.append(np.ascontiguousarray(np.clip(frame, 0, 255).astype(np.uint8)))
    return pool


def _device_topology() -> dict:
    from cuda.bindings import runtime as rt

    err, props = rt.cudaGetDeviceProperties(0)
    assert int(err) == 0, f"cudaGetDeviceProperties failed: {err}"
    name = props.name.decode("utf-8", errors="replace").strip("\x00") if isinstance(props.name, (bytes, bytearray)) else str(props.name)
    driver = ""
    try:
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True, timeout=10,
        ).strip().splitlines()[0].strip()
    except Exception:
        pass
    return {
        "name": name,
        "sm_major": int(props.major),
        "sm_minor": int(props.minor),
        "sm_arch": int(props.major) * 10 + int(props.minor),
        "sm_count": int(props.multiProcessorCount),
        "l2_cache_bytes": int(props.l2CacheSize),
        "total_global_mem_mib": int(round(int(props.totalGlobalMem) / (1024 * 1024))),
        "driver": driver,
    }


def measure_roofline() -> dict:
    """Measure cuBLAS FP16 GEMM TFLOP/s (4096 & 8192) and 256 MiB D2D copy bandwidth (GB/s)."""
    out: dict = {}
    try:
        import torch
    except ImportError:
        torch = None  # type: ignore

    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()
        for n in (4096, 8192):
            a = torch.randn((n, n), device="cuda", dtype=torch.float16)
            b = torch.randn((n, n), device="cuda", dtype=torch.float16)
            for _ in range(10):
                _ = torch.mm(a, b)
            torch.cuda.synchronize()
            iters = 40 if n == 4096 else 15
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(iters):
                _ = torch.mm(a, b)
            ev1.record()
            torch.cuda.synchronize()
            ms = ev0.elapsed_time(ev1) / iters
            tflops = (2.0 * (n ** 3)) / (ms * 1e-3) / 1e12
            out[f"gemm_fp16_{n}_ms"] = _round(ms, 4)
            out[f"gemm_fp16_{n}_tflops"] = _round(tflops, 2)
            del a, b

        n_bytes = 256 * 1024 * 1024
        src = torch.empty((n_bytes // 4,), device="cuda", dtype=torch.float32)
        dst = torch.empty_like(src)
        for _ in range(10):
            dst.copy_(src)
        torch.cuda.synchronize()
        iters = 50
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            dst.copy_(src)
        ev1.record()
        torch.cuda.synchronize()
        ms = ev0.elapsed_time(ev1) / iters
        gbps = (2.0 * n_bytes) / (ms * 1e-3) / 1e9
        out["d2d_256mib_ms"] = _round(ms, 4)
        out["d2d_bw_gbps"] = _round(gbps, 2)
        del src, dst
        torch.cuda.empty_cache()
        return out

    # CuPy fallback: measure cuBLAS FP16 GEMM (4096 & 8192) + 256 MiB D2D bandwidth
    try:
        import cupy as cp  # type: ignore
    except ImportError:
        cp = None  # type: ignore

    if cp is not None:
        try:
            cp.cuda.Device(0).synchronize()
            rng = np.random.default_rng(42)
            for n in (4096, 8192):
                a_np = rng.standard_normal((n, n), dtype=np.float32).astype(np.float16)
                b_np = rng.standard_normal((n, n), dtype=np.float32).astype(np.float16)
                a = cp.asarray(a_np)
                b = cp.asarray(b_np)
                del a_np, b_np
                for _ in range(10):
                    _ = cp.matmul(a, b)
                cp.cuda.Device(0).synchronize()
                iters = 40 if n == 4096 else 15
                ev0 = cp.cuda.Event()
                ev1 = cp.cuda.Event()
                ev0.record()
                for _ in range(iters):
                    _ = cp.matmul(a, b)
                ev1.record()
                ev1.synchronize()
                ms = float(cp.cuda.get_elapsed_time(ev0, ev1)) / iters
                tflops = (2.0 * (n ** 3)) / (ms * 1e-3) / 1e12
                out[f"gemm_fp16_{n}_ms"] = _round(ms, 4)
                out[f"gemm_fp16_{n}_tflops"] = _round(tflops, 2)
                del a, b

            n_bytes = 256 * 1024 * 1024
            src = cp.empty((n_bytes // 4,), dtype=cp.float32)
            dst = cp.empty_like(src)
            for _ in range(10):
                dst.data.copy_from_device(src.data, n_bytes)
            cp.cuda.Device(0).synchronize()
            iters = 50
            ev0 = cp.cuda.Event()
            ev1 = cp.cuda.Event()
            ev0.record()
            for _ in range(iters):
                dst.data.copy_from_device_async(src.data, n_bytes)
            ev1.record()
            ev1.synchronize()
            ms = float(cp.cuda.get_elapsed_time(ev0, ev1)) / iters
            gbps = (2.0 * n_bytes) / (ms * 1e-3) / 1e9
            out["d2d_256mib_ms"] = _round(ms, 4)
            out["d2d_bw_gbps"] = _round(gbps, 2)
            out["note"] = "cupy cuBLAS FP16 GEMM + D2D"
            del src, dst
            cp.get_default_memory_pool().free_all_blocks()
            return out
        except Exception as exc:
            out["cupy_roofline_error"] = f"{type(exc).__name__}: {exc}"

    # Zero-PyTorch fallback: measure 256 MiB D2D bandwidth via cuda-python
    from cuda.bindings import runtime as rt  # type: ignore

    n_bytes = 256 * 1024 * 1024
    _, p_src = rt.cudaMalloc(n_bytes)
    _, p_dst = rt.cudaMalloc(n_bytes)
    _, ev0 = rt.cudaEventCreate()
    _, ev1 = rt.cudaEventCreate()
    try:
        for _ in range(10):
            rt.cudaMemcpy(p_dst, p_src, n_bytes, rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice)
        rt.cudaDeviceSynchronize()
        iters = 50
        rt.cudaEventRecord(ev0, 0)
        for _ in range(iters):
            rt.cudaMemcpyAsync(p_dst, p_src, n_bytes, rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice, 0)
        rt.cudaEventRecord(ev1, 0)
        rt.cudaEventSynchronize(ev1)
        _, total_ms = rt.cudaEventElapsedTime(ev0, ev1)
        ms = float(total_ms) / iters
        gbps = (2.0 * n_bytes) / (ms * 1e-3) / 1e9
        out["d2d_256mib_ms"] = _round(ms, 4)
        out["d2d_bw_gbps"] = _round(gbps, 2)
        out["note"] = "zero-PyTorch cuda-python D2D only (torch not installed in this venv)"
    finally:
        rt.cudaEventDestroy(ev0)
        rt.cudaEventDestroy(ev1)
        rt.cudaFree(p_src)
        rt.cudaFree(p_dst)
    return out


class _CudaRgbBuf:
    """Device RGB24 uint8 buffer exposing ``__cuda_array_interface__`` for pure GPU-resident timing."""

    def __init__(self, rt, arr: np.ndarray):
        self._rt = rt
        self.shape = tuple(arr.shape)
        self.nbytes = int(arr.nbytes)
        err, ptr = rt.cudaMalloc(self.nbytes)
        code = int(err[0] if isinstance(err, tuple) else err)
        assert code == 0, f"cudaMalloc failed: {err}"
        self.ptr = int(ptr)
        h2d = rt.cudaMemcpyKind.cudaMemcpyHostToDevice
        err = rt.cudaMemcpy(self.ptr, arr.ctypes.data, self.nbytes, h2d)
        code = int(err[0] if isinstance(err, tuple) else err)
        assert code == 0, f"cudaMemcpy H2D failed: {err}"
        self.__cuda_array_interface__ = {
            "shape": self.shape,
            "typestr": "|u1",
            "data": (self.ptr, False),
            "version": 3,
        }

    def close(self) -> None:
        if self.ptr:
            self._rt.cudaFree(self.ptr)
            self.ptr = 0


def time_backend_cuda_resident(rife, pool: list[np.ndarray], warmup: int = 12, iters: int = 60) -> dict:
    """Measure pure CUDA-resident seq_ms (1 enc + 1 synth) and synth_ms (cached both) with cudaDeviceSynchronize."""
    from cuda.bindings import runtime as rt

    h, w, _ = pool[0].shape
    dev_in = [_CudaRgbBuf(rt, f) for f in pool]
    dev_out = _CudaRgbBuf(rt, np.zeros((h, w, 3), dtype=np.uint8))
    n = len(dev_in)
    try:
        # Warmup sequential (triggers graph capture & steady clocks)
        rife.invalidate_cache()
        for i in range(warmup):
            rife.interpolate_pair(dev_in[i % n], dev_in[(i + 1) % n], 0.5, out=dev_out, cache_keys=(i, i + 1))
        rt.cudaDeviceSynchronize()

        seq_times = []
        base = warmup + 100
        for i in range(iters):
            k = base + i
            t0 = time.perf_counter()
            rife.interpolate_pair(dev_in[k % n], dev_in[(k + 1) % n], 0.5, out=dev_out, cache_keys=(k, k + 1))
            rt.cudaDeviceSynchronize()
            seq_times.append((time.perf_counter() - t0) * 1000.0)

        # Warmup & time synth-only (both frames cached -> 0 encodes)
        rife.interpolate_pair(dev_in[0], dev_in[1], 0.5, out=dev_out, cache_keys=(99990, 99991))
        rt.cudaDeviceSynchronize()
        synth_times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            rife.interpolate_pair(dev_in[0], dev_in[1], 0.5, out=dev_out, cache_keys=(99990, 99991))
            rt.cudaDeviceSynchronize()
            synth_times.append((time.perf_counter() - t0) * 1000.0)

        st_s = sorted(seq_times)
        sy_s = sorted(synth_times)
        return {
            "seq_ms": _round(sum(seq_times) / len(seq_times), 3),
            "seq_ms_median": _round(statistics.median(seq_times), 3),
            "seq_ms_min": _round(st_s[0], 3),
            "seq_ms_p95": _round(st_s[min(len(st_s) - 1, int(0.95 * len(st_s)))], 3),
            "synth_ms": _round(sum(synth_times) / len(synth_times), 3),
            "synth_ms_median": _round(statistics.median(synth_times), 3),
            "enc_ms_est": _round((sum(seq_times) - sum(synth_times)) / len(seq_times), 3),
            "timing_iters": iters,
        }
    finally:
        for b in dev_in:
            b.close()
        dev_out.close()


def _classify_kernel(name: str, in_enc: bool) -> str:
    if name.startswith("tc_enc_") or (in_enc and name.startswith("tc_conv3x3_s1_")):
        return "FusedEncode"
    if name.startswith("tc_pack_b0"):
        return "PackB0"
    if name.startswith("tc_fused_warp_conv0"):
        return "FusedWarpConv0"
    if name.startswith("tc_conv3x3_s2"):
        return "Conv0_1_s2"
    if "splitk" in name:
        return "ResConv_SplitK"
    if name.startswith("tc_resconv") or name.startswith("tc_conv3x3_s1"):
        return "ResConv"
    if name.startswith("tc_lastconv"):
        return "LastConvD2S4"
    if "final_warp_blend" in name:
        return "FinalWarpBlend"
    if "pad" in name or "ds_rgba" in name:
        return "PrePad_DS"
    return f"Other:{name}"


def profile_primitives(weight_path: Path, w: int, h: int, scale: float, iters: int = 20, acc_mode: str = "fp16") -> dict:
    """Instrument CudaFusedBackend (CUDA Graph disabled) with CUDA Events per kernel launch."""
    from cuda.bindings import runtime as rt
    from neo_rife import NeoRife

    pool = _make_synth_pool(w, h, n=4)
    rife = NeoRife(weight_path, backend="cuda_fused", scale=scale, use_cuda_graph=False, acc_mode=acc_mode)
    be = rife._backend
    # Reverse map CUfunction -> kernel name
    fn_names: dict[int, str] = {}
    for mod in (be._tcmod, be._kmod):
        for kname, fn in mod._funcs.items():
            fn_names[int(fn)] = kname

    dev_in = [_CudaRgbBuf(rt, f) for f in pool]
    dev_out = _CudaRgbBuf(rt, np.zeros((h, w, 3), dtype=np.uint8))

    # Warmup uninstrumented
    for i in range(6):
        rife.interpolate_pair(dev_in[i % 4], dev_in[(i + 1) % 4], 0.5, out=dev_out, cache_keys=(i, i + 1))
    rt.cudaDeviceSynchronize()

    # Wrap _run_encode_tc to tag encode context & wrap _tcmod.launch / _kmod.launch
    state = {"in_enc": False}
    orig_enc = be._run_encode_tc

    def wrapped_enc(*args, **kwargs):
        state["in_enc"] = True
        try:
            return orig_enc(*args, **kwargs)
        finally:
            state["in_enc"] = False

    be._run_encode_tc = wrapped_enc

    events: list[tuple[str, str, object, object]] = []
    orig_launches = {}
    for tag, mod in (("tc", be._tcmod), ("k", be._kmod)):
        orig = mod.launch
        orig_launches[tag] = (mod, orig)

        def make_wrapper(orig_fn):
            def _wrapped(fn, grid, block, args, stream_ptr=0, shared_mem=0):
                _, ev0 = rt.cudaEventCreate()
                _, ev1 = rt.cudaEventCreate()
                rt.cudaEventRecord(ev0, stream_ptr)
                orig_fn(fn, grid, block, args, stream_ptr, shared_mem)
                rt.cudaEventRecord(ev1, stream_ptr)
                kname = fn_names.get(int(fn), "unknown")
                cat = _classify_kernel(kname, state["in_enc"])
                events.append((cat, kname, ev0, ev1))
            return _wrapped

        mod.launch = make_wrapper(orig)

    cat_ms: dict[str, float] = defaultdict(float)
    kern_ms: dict[str, float] = defaultdict(float)
    kern_cnt: dict[str, int] = defaultdict(int)
    try:
        for i in range(iters):
            events.clear()
            k = 1000 + i
            rife.interpolate_pair(dev_in[k % 4], dev_in[(k + 1) % 4], 0.5, out=dev_out, cache_keys=(k, k + 1))
            rt.cudaDeviceSynchronize()
            for cat, kname, ev0, ev1 in events:
                _, ms = rt.cudaEventElapsedTime(ev0, ev1)
                cat_ms[cat] += float(ms)
                kern_ms[kname] += float(ms)
                kern_cnt[kname] += 1
                rt.cudaEventDestroy(ev0)
                rt.cudaEventDestroy(ev1)
    finally:
        for mod, orig in orig_launches.values():
            mod.launch = orig
        be._run_encode_tc = orig_enc
        for b in dev_in:
            b.close()
        dev_out.close()
        rife.close()

    total_ms = sum(cat_ms.values()) / iters
    by_cat = {
        cat: {
            "ms": _round(val / iters, 4),
            "pct": _round(100.0 * (val / iters) / max(total_ms, 1e-9), 2),
        }
        for cat, val in sorted(cat_ms.items(), key=lambda kv: -kv[1])
    }
    by_kern = {
        kn: {
            "ms": _round(val / iters, 4),
            "pct": _round(100.0 * (val / iters) / max(total_ms, 1e-9), 2),
            "calls_per_frame": _round(kern_cnt[kn] / iters, 2),
        }
        for kn, val in sorted(kern_ms.items(), key=lambda kv: -kv[1])
    }
    return {
        "total_kernel_ms": _round(total_ms, 4),
        "by_category": by_cat,
        "by_kernel": by_kern,
    }


def benchmark_wide32_vs_wide64(weight_path: Path, w: int, h: int, scale: float, iters: int = 50) -> dict:
    """Compare tc_resconv_wide32 vs wide64 (fp32) + wide32_f16 + dynamic Split-K on C%64==0 layers."""
    from cuda.bindings import runtime as rt
    from neo_rife import NeoRife

    pool = _make_synth_pool(w, h, n=4)
    rife = NeoRife(weight_path, backend="cuda_fused", scale=scale, use_cuda_graph=True, acc_mode="fp32")
    be = rife._backend
    try:
        # 1. End-to-end with default wide32 (fp32-acc)
        e2e_32 = time_backend_cuda_resident(rife, pool, warmup=10, iters=iters)
        out_32 = rife.interpolate_pair(pool[0], pool[1], 0.5)

        # 2. Patch _launch_conv3x3_s1 to use wide64 whenever has_skip and c >= 128 and c % 64 == 0
        orig_s1 = be._launch_conv3x3_s1

        def patched_s1(lw, in_buf, out_buf, hh, ww, c, has_skip, stream_ptr):
            if has_skip and lw.prelu is None and c >= 128 and (c % 64) == 0:
                gx = (ww + 15) // 16
                be._tcmod.launch(
                    be._k_resconv_wide64,
                    (gx, (hh + 3) // 4, c // 64),
                    (256,),
                    (in_buf, lw.w, lw.b, out_buf, hh, ww, c, np.float32(be.spec.leaky_alpha)),
                    stream_ptr,
                )
                return
            orig_s1(lw, in_buf, out_buf, hh, ww, c, has_skip, stream_ptr)

        be._launch_conv3x3_s1 = patched_s1
        be._clear_graphs()
        e2e_64 = time_backend_cuda_resident(rife, pool, warmup=10, iters=iters)
        out_64 = rife.interpolate_pair(pool[0], pool[1], 0.5)
        max_diff = int(np.max(np.abs(out_32.astype(np.int16) - out_64.astype(np.int16))))

        # 3. Microbenchmark each eligible block's ResConv (wide32_fp32 vs wide64_fp32 vs wide32_f16 vs dynamic Split-K)
        be._launch_conv3x3_s1 = orig_s1
        be._clear_graphs()
        per_block = {}
        for k, bw in enumerate(be._blk_w):
            if bw.c_main < 128 or (bw.c_main % 64) != 0 or bw.convblocks[0].prelu is not None:
                continue
            div = be.spec.scales[k]
            hq = (be._h_f // div) >> 2
            wq = (be._w_f // div) >> 2
            gx = (wq + 15) // 16
            gy = (hq + 3) // 4
            alpha = np.float32(be.spec.leaky_alpha)
            lw = bw.convblocks[0]

            def _bench_kernel(fn, gz, blk_th):
                st = int(getattr(be, "_default_stream", 0))
                for _ in range(15):
                    be._tcmod.launch(fn, (gx, gy, gz), (blk_th,), (be._act_a, lw.w, lw.b, be._act_b, hq, wq, bw.c_main, alpha), st)
                rt.cudaDeviceSynchronize()
                _, ev0 = rt.cudaEventCreate()
                _, ev1 = rt.cudaEventCreate()
                rt.cudaEventRecord(ev0, st)
                for _ in range(iters):
                    be._tcmod.launch(fn, (gx, gy, gz), (blk_th,), (be._act_a, lw.w, lw.b, be._act_b, hq, wq, bw.c_main, alpha), st)
                rt.cudaEventRecord(ev1, st)
                rt.cudaDeviceSynchronize()
                _, ms = rt.cudaEventElapsedTime(ev0, ev1)
                rt.cudaEventDestroy(ev0)
                rt.cudaEventDestroy(ev1)
                return float(ms) / iters

            ms32 = _bench_kernel(be._k_resconv_wide32, bw.c_main // 32, 128)
            ms64 = _bench_kernel(be._k_resconv_wide64, bw.c_main // 64, 256)
            ms32_f16 = _bench_kernel(be._k_resconv_wide32_f16, bw.c_main // 32, 128) if hasattr(be, "_k_resconv_wide32_f16") else None
            ks = int(be._choose_resconv_ksplit(hq, wq, bw.c_main)) if hasattr(be, "_choose_resconv_ksplit") else 1
            ms_splitk = None
            if ks > 1 and getattr(be, "_splitk_ws", None) is not None and hasattr(be, "_k_resconv_wide32_f16_splitk"):
                st = int(getattr(be, "_default_stream", 0))
                total_u4 = hq * wq * (bw.c_main >> 3)
                for _ in range(15):
                    be._tcmod.launch(be._k_resconv_wide32_f16_splitk, (gx, gy, (bw.c_main // 32) * ks), (128,), (be._act_a, lw.w, be._splitk_ws, hq, wq, bw.c_main, ks), st)
                    be._tcmod.launch(be._k_splitk_reduce_res, ((total_u4 + 255) // 256,), (256,), (be._splitk_ws, be._act_a, lw.b, be._act_b, hq * wq, bw.c_main, ks, alpha), st)
                rt.cudaDeviceSynchronize()
                _, ev0 = rt.cudaEventCreate()
                _, ev1 = rt.cudaEventCreate()
                rt.cudaEventRecord(ev0, st)
                for _ in range(iters):
                    be._tcmod.launch(be._k_resconv_wide32_f16_splitk, (gx, gy, (bw.c_main // 32) * ks), (128,), (be._act_a, lw.w, be._splitk_ws, hq, wq, bw.c_main, ks), st)
                    be._tcmod.launch(be._k_splitk_reduce_res, ((total_u4 + 255) // 256,), (256,), (be._splitk_ws, be._act_a, lw.b, be._act_b, hq * wq, bw.c_main, ks, alpha), st)
                rt.cudaEventRecord(ev1, st)
                rt.cudaDeviceSynchronize()
                _, ms_sk = rt.cudaEventElapsedTime(ev0, ev1)
                rt.cudaEventDestroy(ev0)
                rt.cudaEventDestroy(ev1)
                ms_splitk = float(ms_sk) / iters
            per_block[f"b{k}_C{bw.c_main}_{hq}x{wq}"] = {
                "c_main": bw.c_main, "hq": hq, "wq": wq,
                "wide32_fp32_us": _round(ms32 * 1000.0, 2),
                "wide64_fp32_us": _round(ms64 * 1000.0, 2),
                "speedup_64_over_32_fp32": _round(ms32 / max(ms64, 1e-9), 4),
                "wide32_f16_us": _round(ms32_f16 * 1000.0, 2) if ms32_f16 is not None else None,
                "chosen_ksplit": ks,
                "wide32_f16_splitk_us": _round(ms_splitk * 1000.0, 2) if ms_splitk is not None else None,
                "speedup_splitk_over_f16": _round(ms32_f16 / max(ms_splitk, 1e-9), 4) if (ms32_f16 and ms_splitk) else None,
            }

        return {
            "e2e_wide32_seq_ms": e2e_32["seq_ms"],
            "e2e_wide64_seq_ms": e2e_64["seq_ms"],
            "e2e_wide32_synth_ms": e2e_32["synth_ms"],
            "e2e_wide64_synth_ms": e2e_64["synth_ms"],
            "e2e_seq_speedup_64_over_32": _round(e2e_32["seq_ms"] / max(e2e_64["seq_ms"], 1e-9), 4),
            "max_abs_diff_u8": max_diff,
            "per_block_1layer": per_block,
        }
    finally:
        rife.close()


def _load_tas_state_dict(path: Path):
    import torch

    if path.suffix.lower() == ".safetensors":
        from neo_rife.weights import load_safetensors_state_dict

        return {k: torch.from_numpy(np.array(v, copy=True)) for k, v in load_safetensors_state_dict(path).items()}
    sd = torch.load(str(path), map_location="cpu", weights_only=True)
    out = {}
    for k, v in sd.items():
        nk = k[7:] if k.startswith("module.") else k
        if nk.startswith("teacher.") or nk.startswith("caltime."):
            continue
        out[nk] = v
    return out


def benchmark_tas_model(weight_path: Path, model: str, pools: dict[str, list[np.ndarray]], resolutions: list[tuple[str, int, int, float]]) -> tuple[dict, np.ndarray | None]:
    """Benchmark TAS 3.2 -kernel (tas_kernels.rife.RifeModel) across resolutions (seq_ms + synth_ms + 1080p frame)."""
    import inspect
    import torch
    import tas_kernels
    import tas_kernels.rife as tr

    variant = TAS_VARIANTS.get(model)
    supported = tuple(getattr(tr, "SUPPORTED", ()) or ())
    if variant is None or (supported and variant not in supported):
        return {"status": "unsupported", "reason": f"tas_kernels has no variant for {model}"}, None

    init_sig = inspect.signature(tr.RifeModel.__init__)
    supports_scale_kw = "scale" in init_sig.parameters
    sd = _load_tas_state_dict(weight_path)
    out_res: dict = {"variant": variant, "tas_kernels_version": getattr(tas_kernels, "__version__", None)}
    out_1080: np.ndarray | None = None

    mon = GpuMonitor(interval_s=0.05)
    mon.__enter__()
    try:
        for tag, w, h, sc in resolutions:
            if abs(sc - 1.0) > 1e-6 and not supports_scale_kw:
                out_res[tag] = {"status": "unsupported", "reason": f"tas_kernels RifeModel lacks scale={sc} arg"}
                continue
            model_obj = None
            try:
                t0 = time.perf_counter()
                kw = {"half": True, "variant": variant}
                if supports_scale_kw and abs(sc - 1.0) > 1e-6:
                    kw["scale"] = sc
                model_obj = tr.RifeModel(sd, h, w, **kw)
                init_s = time.perf_counter() - t0
                dtype = model_obj.dtype
                pool_t = [
                    torch.from_numpy(np.ascontiguousarray(f)).to("cuda").permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(dtype).contiguous()
                    for f in pools[tag]
                ]
                n = len(pool_t)
                out_buf = torch.empty((1, 3, h, w), device="cuda", dtype=dtype)
                warmup = 10
                iters = 60 if w <= 2048 else 40
                with torch.inference_mode():
                    model_obj.reset(pool_t[0])
                    if tag == "1080p":
                        model_obj.pair(pool_t[1])
                        o = model_obj.flow(0.5)
                        if isinstance(o, (list, tuple)):
                            o = o[0]
                        out_1080 = o[0].detach().clamp(0.0, 1.0).permute(1, 2, 0).mul(255.0).round().to(torch.uint8).cpu().numpy()
                        model_obj.reset(pool_t[0])
                    for i in range(1, warmup + 1):
                        model_obj.pair(pool_t[i % n])
                        model_obj.flow(0.5, out=out_buf)
                    torch.cuda.synchronize()
                    seq_times = []
                    g = 1 + warmup
                    for _ in range(iters):
                        fr = pool_t[g % n]
                        ts0 = time.perf_counter()
                        model_obj.pair(fr)
                        model_obj.flow(0.5, out=out_buf)
                        torch.cuda.synchronize()
                        seq_times.append((time.perf_counter() - ts0) * 1000.0)
                        g += 1
                    synth_times = []
                    for _ in range(iters):
                        ts0 = time.perf_counter()
                        model_obj.flow(0.5, out=out_buf)
                        torch.cuda.synchronize()
                        synth_times.append((time.perf_counter() - ts0) * 1000.0)
                st_s = sorted(seq_times)
                out_res[tag] = {
                    "init_s": _round(init_s, 4),
                    "seq_ms": _round(sum(seq_times) / len(seq_times), 3),
                    "seq_ms_median": _round(statistics.median(seq_times), 3),
                    "seq_ms_min": _round(st_s[0], 3),
                    "seq_ms_p95": _round(st_s[min(len(st_s) - 1, int(0.95 * len(st_s)))], 3),
                    "synth_ms": _round(sum(synth_times) / len(synth_times), 3),
                    "synth_ms_median": _round(statistics.median(synth_times), 3),
                    "enc_ms_est": _round((sum(seq_times) - sum(synth_times)) / len(seq_times), 3),
                    "timing_iters": iters,
                }
                del pool_t, out_buf
            except Exception as exc:
                out_res[tag] = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}
            finally:
                if model_obj is not None:
                    del model_obj
                torch.cuda.empty_cache()
    finally:
        mon.__exit__()
        gs = mon.summary()
        out_res["peak_mem_mib"] = gs.get("peak_mem_mib")
        out_res["avg_power_w"] = gs.get("avg_power_w")
        del sd
        torch.cuda.empty_cache()
    return out_res, out_1080


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hardware", default=os.environ.get("BENCH_HARDWARE", "l4"))
    ap.add_argument("--weights-dir", default=str(REPO_ROOT / "weights"))
    ap.add_argument("--trt-cache", default=str(REPO_ROOT / "benchmarks" / "_work" / "trt_cache"))
    ap.add_argument("--models", default="all", help="'all', 'core', or comma list")
    ap.add_argument("--skip-trt", action="store_true", help="Skip CudaTrtBackend comparison")
    ap.add_argument("--skip-tas", action="store_true", help="Skip TAS 3.2 -kernel comparison")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from neo_rife import NeoRife

    topo = _device_topology()
    print(f"[topo] {topo}", flush=True)

    out_path = Path(args.out) if args.out else (REPO_ROOT / "benchmarks" / "results" / f"fused_ab_{args.hardware}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    weights_dir = Path(args.weights_dir)
    trt_cache = Path(args.trt_cache)

    report: dict = {
        "schema": 1,
        "hardware": args.hardware,
        "topology": topo,
        "software": software_info(),
        "measured_at": _iso_now(),
    }

    # Check sm_75 auto fallback if running on Turing (T4 / RTX 2060)
    if topo["sm_arch"] < 80:
        wp = weights_dir / "rife426.pth"
        t0 = time.perf_counter()
        r = NeoRife(wp, backend="auto", scale=1.0, cache_dir=trt_cache)
        cls_name = type(r._backend).__name__
        pool = _make_synth_pool(640, 360, n=2)
        o = r.interpolate_pair(pool[0], pool[1], 0.5)
        r.close()
        report["sm75_auto_fallback"] = {
            "backend_selected": cls_name,
            "ok": cls_name == "CudaTrtBackend" and o.shape == (360, 640, 3),
            "elapsed_s": _round(time.perf_counter() - t0, 2),
        }
        print(f"[sm75-fallback] {report['sm75_auto_fallback']}", flush=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return 0

    # 1. Roofline baseline
    print("[1/4] Measuring Roofline (cuBLAS FP16 GEMM + D2D bandwidth) ...", flush=True)
    report["roofline"] = measure_roofline()
    print(f"   roofline: {report['roofline']}", flush=True)

    # 2. Fused vs TRT matrix across models & resolutions
    if args.models == "all":
        models = list(LABELS)
    elif args.models == "core":
        models = list(CORE_MODELS)
    else:
        models = [m.strip() for m in args.models.split(",") if m.strip()]

    pools = {tag: _make_synth_pool(w, h, n=8) for tag, w, h, _ in DEFAULT_RESOLUTIONS}
    print(f"[2/4] Benchmarking CudaFusedBackend ({len(models)} models x {len(DEFAULT_RESOLUTIONS)} resolutions) ...", flush=True)
    fused_matrix: dict[str, dict] = {}
    fused_fp32_matrix: dict[str, dict] = {}
    trt_matrix: dict[str, dict] = {}
    tas_matrix: dict[str, dict] = {}
    parity_1080p: dict[str, dict] = {}
    tas_available = False
    if not args.skip_tas:
        try:
            import tas_kernels.rife  # noqa: F401
            tas_available = True
            print("[tas] tas_kernels detected — will run head-to-head TAS 3.2 -kernel comparison", flush=True)
        except Exception as exc:
            report["tas_note"] = f"tas_kernels not installed/available: {type(exc).__name__}: {exc}"
            print(f"[tas] skipped ({report['tas_note']})", flush=True)

    for idx, m in enumerate(models, 1):
        wp = weights_dir / WEIGHT_FILE[m]
        fused_matrix[m] = {}
        mon = GpuMonitor(interval_s=0.05)
        mon.__enter__()
        t_init0 = time.perf_counter()
        r_f = NeoRife(wp, backend="cuda_fused", scale=1.0, acc_mode="fp16")
        init_s = time.perf_counter() - t_init0
        out_f_1080 = None
        for tag, w, h, sc in DEFAULT_RESOLUTIONS:
            r_f.close()
            t_s0 = time.perf_counter()
            r_f = NeoRife(wp, backend="cuda_fused", scale=sc, acc_mode="fp16")
            _init_sc = time.perf_counter() - t_s0
            res = time_backend_cuda_resident(r_f, pools[tag], warmup=10, iters=60 if w <= 2048 else 40)
            res["init_s"] = _round(init_s if tag == "480p" else _init_sc, 4)
            fused_matrix[m][tag] = res
            if tag == "1080p":
                out_f_1080 = r_f.interpolate_pair(pools["1080p"][0], pools["1080p"][1], 0.5)
        r_f.close()
        mon.__exit__()
        gs = mon.summary()
        fused_matrix[m]["peak_mem_mib"] = gs.get("peak_mem_mib")
        fused_matrix[m]["avg_power_w"] = gs.get("avg_power_w")
        print(
            f"   [fused-fp16 {idx:2d}/{len(models)}] {m:10s} init={fused_matrix[m]['480p']['init_s']:.3f}s | "
            f"480p={fused_matrix[m]['480p']['seq_ms']:.2f}ms 720p={fused_matrix[m]['720p']['seq_ms']:.2f}ms "
            f"1080p={fused_matrix[m]['1080p']['seq_ms']:.2f}ms 2k={fused_matrix[m]['2k']['seq_ms']:.2f}ms "
            f"4k(0.5)={fused_matrix[m]['4k_s05']['seq_ms']:.2f}ms 4k(1.0)={fused_matrix[m]['4k_s10']['seq_ms']:.2f}ms "
            f"vram={gs.get('peak_mem_mib')}MiB",
            flush=True,
        )

        # CudaFusedBackend v3 acc_mode="fp32" A/B on core models (measure 2x f16-acc gain on Ada sm_89)
        if m in CORE_MODELS:
            fused_fp32_matrix[m] = {}
            out_f32_1080 = None
            mon_32 = GpuMonitor(interval_s=0.05)
            mon_32.__enter__()
            for tag, w, h, sc in DEFAULT_RESOLUTIONS:
                t_s0 = time.perf_counter()
                r_f32 = NeoRife(wp, backend="cuda_fused", scale=sc, acc_mode="fp32")
                _init_sc = time.perf_counter() - t_s0
                res32 = time_backend_cuda_resident(r_f32, pools[tag], warmup=10, iters=60 if w <= 2048 else 40)
                res32["init_s"] = _round(_init_sc, 4)
                fused_fp32_matrix[m][tag] = res32
                if tag == "1080p":
                    out_f32_1080 = r_f32.interpolate_pair(pools["1080p"][0], pools["1080p"][1], 0.5)
                r_f32.close()
            mon_32.__exit__()
            gs32 = mon_32.summary()
            fused_fp32_matrix[m]["peak_mem_mib"] = gs32.get("peak_mem_mib")
            if out_f_1080 is not None and out_f32_1080 is not None:
                diff32 = np.abs(out_f_1080.astype(np.float32) - out_f32_1080.astype(np.float32))
                mse32 = float(np.mean(diff32 ** 2))
                psnr32 = 100.0 if mse32 <= 1e-12 else float(10.0 * np.log10((255.0 ** 2) / mse32))
                sp1080 = _round(fused_fp32_matrix[m]["1080p"]["seq_ms"] / fused_matrix[m]["1080p"]["seq_ms"], 3)
                sp4k05 = _round(fused_fp32_matrix[m]["4k_s05"]["seq_ms"] / fused_matrix[m]["4k_s05"]["seq_ms"], 3)
                sp4k10 = _round(fused_fp32_matrix[m]["4k_s10"]["seq_ms"] / fused_matrix[m]["4k_s10"]["seq_ms"], 3)
                parity_1080p.setdefault(m, {}).update({
                    "fp16_over_fp32_1080p": sp1080,
                    "fp16_over_fp32_4k_s05": sp4k05,
                    "fp16_over_fp32_4k_s10": sp4k10,
                    "psnr_fp16_vs_fp32_db": _round(psnr32, 3),
                    "max_abs_diff_fp16_vs_fp32_u8": int(diff32.max()),
                })
                print(
                    f"      vs fp32-acc: 1080p={fused_fp32_matrix[m]['1080p']['seq_ms']:.2f}ms (f16={sp1080:.2f}x) | "
                    f"4k(0.5)={fused_fp32_matrix[m]['4k_s05']['seq_ms']:.2f}ms ({sp4k05:.2f}x) | "
                    f"4k(1.0)={fused_fp32_matrix[m]['4k_s10']['seq_ms']:.2f}ms ({sp4k10:.2f}x) | "
                    f"parity={psnr32:.2f}dB max_diff={int(diff32.max())}",
                    flush=True,
                )

        # Optional TRT baseline A/B & 1080p parity on core models (uses existing trt_cache, zero compile wait!)
        if not args.skip_trt and m in CORE_MODELS:
            trt_matrix[m] = {}
            mon_t = GpuMonitor(interval_s=0.05)
            mon_t.__enter__()
            out_t_1080 = None
            for tag, w, h, sc in DEFAULT_RESOLUTIONS:
                if tag == "4k_s10":
                    continue
                t_i0 = time.perf_counter()
                r_t = NeoRife(wp, backend="cuda_trt", scale=sc, cache_dir=trt_cache)
                ti_s = time.perf_counter() - t_i0
                res_t = time_backend_cuda_resident(r_t, pools[tag], warmup=8, iters=50 if w <= 2048 else 30)
                res_t["init_s"] = _round(ti_s, 3)
                trt_matrix[m][tag] = res_t
                if tag == "1080p":
                    out_t_1080 = r_t.interpolate_pair(pools["1080p"][0], pools["1080p"][1], 0.5)
                r_t.close()
            mon_t.__exit__()
            gst = mon_t.summary()
            trt_matrix[m]["peak_mem_mib"] = gst.get("peak_mem_mib")
            if out_f_1080 is not None and out_t_1080 is not None:
                diff = np.abs(out_f_1080.astype(np.float32) - out_t_1080.astype(np.float32))
                mse = float(np.mean(diff ** 2))
                psnr_vs_trt = 100.0 if mse <= 1e-12 else float(10.0 * np.log10((255.0 ** 2) / mse))
                parity_1080p.setdefault(m, {}).update({
                    "psnr_vs_trt_db": _round(psnr_vs_trt, 3),
                    "max_abs_diff_u8": int(diff.max()),
                    "speedup_1080p": _round(trt_matrix[m]["1080p"]["seq_ms"] / fused_matrix[m]["1080p"]["seq_ms"], 3),
                    "speedup_4k_s05": _round(trt_matrix[m]["4k_s05"]["seq_ms"] / fused_matrix[m]["4k_s05"]["seq_ms"], 3),
                })
                print(
                    f"      vs TRT: 1080p={trt_matrix[m]['1080p']['seq_ms']:.2f}ms ({parity_1080p[m]['speedup_1080p']:.2f}x) | "
                    f"4k(0.5)={trt_matrix[m]['4k_s05']['seq_ms']:.2f}ms ({parity_1080p[m]['speedup_4k_s05']:.2f}x) | "
                    f"parity={psnr_vs_trt:.2f}dB max_diff={int(diff.max())} vram_trt={gst.get('peak_mem_mib')}MiB",
                    flush=True,
                )

        if tas_available and m in TAS_VARIANTS:
            tas_res, out_tas_1080 = benchmark_tas_model(wp, m, pools, DEFAULT_RESOLUTIONS)
            tas_matrix[m] = tas_res
            if out_f_1080 is not None and out_tas_1080 is not None and isinstance(tas_res.get("1080p"), dict) and "seq_ms" in tas_res["1080p"]:
                diff_t = np.abs(out_f_1080.astype(np.float32) - out_tas_1080.astype(np.float32))
                mse_t = float(np.mean(diff_t ** 2))
                psnr_tas = 100.0 if mse_t <= 1e-12 else float(10.0 * np.log10((255.0 ** 2) / mse_t))
                ratio_1080 = _round(tas_res["1080p"]["seq_ms"] / fused_matrix[m]["1080p"]["seq_ms"], 3)
                parity_1080p.setdefault(m, {})["tas_1080p_seq_ms"] = tas_res["1080p"]["seq_ms"]
                parity_1080p[m]["fused_vs_tas_1080p_ratio"] = ratio_1080
                parity_1080p[m]["psnr_fused_vs_tas_db"] = _round(psnr_tas, 3)
                parity_1080p[m]["max_abs_diff_vs_tas_u8"] = int(diff_t.max())
                t480 = tas_res.get("480p", {}).get("seq_ms")
                t2k = tas_res.get("2k", {}).get("seq_ms")
                t4k = tas_res.get("4k_s05", {}).get("seq_ms") if isinstance(tas_res.get("4k_s05"), dict) else None
                print(
                    f"      vs TAS: 480p={t480}ms 1080p={tas_res['1080p']['seq_ms']:.2f}ms (Fused/TAS={ratio_1080:.2f}x) "
                    f"2k={t2k}ms 4k(0.5)={t4k}ms | parity={psnr_tas:.2f}dB vram_tas={tas_res.get('peak_mem_mib')}MiB",
                    flush=True,
                )

    report["fused"] = fused_matrix
    report["fused_fp32"] = fused_fp32_matrix
    report["trt"] = trt_matrix
    report["tas_kernel"] = tas_matrix
    report["parity_and_speedup"] = parity_1080p
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # 3. Per-primitive CUDA Event breakdown
    print("[3/4] Profiling per-primitive CUDA Event breakdown ...", flush=True)
    prim_report: dict[str, dict] = {}
    for m in PROFILE_MODELS:
        if m not in models:
            continue
        wp = weights_dir / WEIGHT_FILE[m]
        prim_report[m] = {
            "1080p_s10_fp16": profile_primitives(wp, 1920, 1080, 1.0, iters=20, acc_mode="fp16"),
            "1080p_s10_fp32": profile_primitives(wp, 1920, 1080, 1.0, iters=15, acc_mode="fp32"),
            "4k_s05_fp16": profile_primitives(wp, 4096, 2160, 0.5, iters=15, acc_mode="fp16"),
        }
        top3 = list(prim_report[m]["1080p_s10_fp16"]["by_category"].items())[:4]
        top3_str = " ".join(f"{k}={v['ms']:.2f}ms({v['pct']:.1f}%)" for k, v in top3)
        print(f"   [prim 1080p f16] {m:10s} tot={prim_report[m]['1080p_s10_fp16']['total_kernel_ms']:.2f}ms (f32={prim_report[m]['1080p_s10_fp32']['total_kernel_ms']:.2f}ms) | {top3_str}", flush=True)
    report["primitive_breakdown"] = prim_report
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4. wide32 vs wide64 A/B
    print("[4/4] Running wide32 vs wide64 A/B ...", flush=True)
    wide_report: dict[str, dict] = {}
    for m in WIDE_AB_MODELS:
        if m not in models:
            continue
        wp = weights_dir / WEIGHT_FILE[m]
        wide_report[m] = {
            "1080p_s10": benchmark_wide32_vs_wide64(wp, 1920, 1080, 1.0, iters=40),
            "4k_s05": benchmark_wide32_vs_wide64(wp, 4096, 2160, 0.5, iters=30),
        }
        r1080 = wide_report[m]["1080p_s10"]
        print(
            f"   [wide32 vs 64 1080p] {m:10s} e2e: 32={r1080['e2e_wide32_seq_ms']:.2f}ms 64={r1080['e2e_wide64_seq_ms']:.2f}ms "
            f"({r1080['e2e_seq_speedup_64_over_32']:.3f}x) diff={r1080['max_abs_diff_u8']} | blocks={r1080['per_block_1layer']}",
            flush=True,
        )
    report["wide32_vs_wide64"] = wide_report
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
