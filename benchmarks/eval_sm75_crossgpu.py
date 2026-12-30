"""Turing sm_75 (Tesla T4 / RTX 2060 Laptop) validation & Roofline profiler (commit f627e28+).

Implements the full sm_75 operator diagnostic spec:
1. Health & probe checks: git HEAD, driver/topology, NEO_RIFE_FORCE_SM75_TC=0 fallback check.
2. Roofline: cuBLAS FP16 GEMM (4096/8192 TFLOP/s if torch available) + 256 MiB D2D GB/s.
3. 1080p core matrix (7 models, 16-frame VRAM ring, 100 ms NVML telemetry):
   - fp16_auto (autotune="auto", acc_mode="fp16")
   - fp16_off  (autotune="off",  acc_mode="fp16")
   - fp32_off  (autotune="off",  acc_mode="fp32")
   - Full real-silicon sm_75 precision check (fp16_auto vs fp32_off):
     PSNR, max_lsb, zero_lsb_pct, le1_lsb_pct, nan_inf_count on ring + 2 stress scenes
     (slow-pan thin-line anime + dark gradient).
4. Multi-resolution sweep (480p, 720p, 1080p, 2k, 4k_s05, 4k_s10) with OOM guard for 6 GB cards
   and >=120 ms per-resolution GPU clock wake-up.
5. Per-primitive 1080p CUDA Event breakdown (fp16_auto vs fp16_off vs fp32_off) + tactics.
6. Optional same-machine PyTorch FP16 and TensorRT (cuda_trt) baselines.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(BENCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from bench_community import TelemetrySampler, _CudaRgbBuf, _device_topology, _iso_now, _stats  # noqa: E402
from eval_fused_ab import _make_synth_pool, measure_roofline  # noqa: E402
from eval_pareto import WEIGHT_FILE, _round, software_info  # noqa: E402
from eval_v5_crossgpu import _categorize_kernel, _gpu_wakeup  # noqa: E402

SM75_MODELS = ["4.15_lite", "4.18", "4.22_lite", "4.25", "4.25_heavy", "4.26", "4.26_heavy"]
RESOLUTIONS = [
    ("480p", 854, 480, 1.0),
    ("720p", 1280, 720, 1.0),
    ("1080p", 1920, 1080, 1.0),
    ("2k", 2048, 1080, 1.0),
    ("4k_s05", 3840, 2160, 0.5),
    ("4k_s10", 3840, 2160, 1.0),
]


def _make_stress_pairs(h: int = 1080, w: int = 1920) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Generate two 1080p float32 NHWC adversarial stress pairs: slow-pan thin lines + dark gradient."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    def _thinlines(shift_x: float, shift_y: float) -> np.ndarray:
        x = xx - shift_x
        y = yy - shift_y
        # Flat anime sky/wall background with crisp 1-2px horizontal/vertical/diagonal lines
        r = np.full((h, w), 0.78, dtype=np.float32)
        g = np.full((h, w), 0.84, dtype=np.float32)
        b = np.full((h, w), 0.90, dtype=np.float32)
        # 1px grid lines every 40px + 2px diagonal hatching
        grid_v = (np.abs((x % 40.0) - 20.0) < 0.75)
        grid_h = (np.abs((y % 40.0) - 20.0) < 0.75)
        diag = (np.abs(((x + y) % 64.0) - 32.0) < 1.0) & (x > w * 0.5)
        ink = grid_v | grid_h | diag
        r[ink], g[ink], b[ink] = 0.08, 0.09, 0.12
        # High-contrast cel block moving slowly
        box = (x > 400) & (x < 900) & (y > 260) & (y < 760)
        r[box], g[box], b[box] = 0.92, 0.34, 0.28
        edge = (
            ((np.abs(x - 400) < 1.0) | (np.abs(x - 900) < 1.0)) & (y >= 260) & (y <= 760)
        ) | (
            ((np.abs(y - 260) < 1.0) | (np.abs(y - 760) < 1.0)) & (x >= 400) & (x <= 900)
        )
        r[edge], g[edge], b[edge] = 0.04, 0.04, 0.05
        return np.ascontiguousarray(np.stack([r, g, b], axis=-1), dtype=np.float32)

    def _dark_grad(shift_x: float) -> np.ndarray:
        x = np.clip((xx - shift_x) / float(w), 0.0, 1.0)
        y = yy / float(h)
        r = 0.004 + 0.11 * x + 0.02 * np.sin(y * 6.2831853)
        g = 0.006 + 0.09 * (0.6 * x + 0.4 * y)
        b = 0.010 + 0.12 * (0.3 * x + 0.7 * y)
        return np.ascontiguousarray(np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0), dtype=np.float32)

    return {
        "slowpan_thinlines": (_thinlines(0.0, 0.0), _thinlines(1.5, 0.5)),
        "dark_gradient": (_dark_grad(0.0), _dark_grad(3.0)),
    }


def _accuracy_metrics(a_f32: np.ndarray, b_f32: np.ndarray) -> dict[str, Any]:
    nan_inf_a = int(np.sum(~np.isfinite(a_f32)))
    nan_inf_b = int(np.sum(~np.isfinite(b_f32)))
    a_c = np.clip(np.nan_to_num(a_f32, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    b_c = np.clip(np.nan_to_num(b_f32, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    mse_f = float(np.mean((a_c.astype(np.float64) - b_c.astype(np.float64)) ** 2))
    psnr_f = 120.0 if mse_f <= 1e-12 else float(-10.0 * np.log10(mse_f))

    au = np.rint(a_c * 255.0).astype(np.int32)
    bu = np.rint(b_c * 255.0).astype(np.int32)
    diff_u = np.abs(au - bu)
    max_lsb = int(np.max(diff_u))
    zero_pct = float(np.mean(diff_u == 0) * 100.0)
    le1_pct = float(np.mean(diff_u <= 1) * 100.0)
    mse_u = float(np.mean(diff_u.astype(np.float64) ** 2))
    psnr_u = 99.99 if mse_u <= 1e-12 else float(10.0 * np.log10((255.0 * 255.0) / mse_u))
    return {
        "psnr_f32_db": _round(psnr_f, 2),
        "psnr_u8_db": _round(psnr_u, 2),
        "max_lsb_u8": max_lsb,
        "zero_lsb_pct": _round(zero_pct, 3),
        "le1_lsb_pct": _round(le1_pct, 3),
        "nan_inf_count": nan_inf_a + nan_inf_b,
    }


def _check_fallback_sm75(weight_path: Path) -> dict[str, Any]:
    """Verify NEO_RIFE_FORCE_SM75_TC=0 falls back to CudaTrtBackend without polluting CUDA context."""
    from neo_rife import NeoRife

    prev = os.environ.get("NEO_RIFE_FORCE_SM75_TC")
    res: dict[str, Any] = {}
    try:
        os.environ["NEO_RIFE_FORCE_SM75_TC"] = "0"
        t0 = time.perf_counter()
        try:
            with NeoRife(weight_path, backend="auto", scale=1.0) as r:
                res["fallback_backend"] = type(r._backend).__name__
                res["fallback_init_s"] = _round(time.perf_counter() - t0, 3)
                a = np.zeros((256, 320, 3), dtype=np.uint8)
                b = np.full((256, 320, 3), 128, dtype=np.uint8)
                out = r.interpolate_pair(a, b, 0.5)
                res["fallback_output_shape"] = list(out.shape)
                res["fallback_status"] = "ok"
        except Exception as exc:
            res["fallback_status"] = "trt_unavailable_or_error"
            res["fallback_error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if prev is None:
            os.environ.pop("NEO_RIFE_FORCE_SM75_TC", None)
        else:
            os.environ["NEO_RIFE_FORCE_SM75_TC"] = prev

    # Confirm subsequent CudaFusedBackend works cleanly (zero CUDA context pollution)
    try:
        with NeoRife(weight_path, backend="auto", scale=1.0) as r2:
            res["post_fallback_backend"] = type(r2._backend).__name__
            res["post_fallback_acc_mode"] = getattr(r2._backend, "acc_mode", None)
            res["post_fallback_sm_version"] = getattr(r2._backend, "sm_version", None)
            a = np.zeros((256, 320, 3), dtype=np.uint8)
            b = np.full((256, 320, 3), 128, dtype=np.uint8)
            out2 = r2.interpolate_pair(a, b, 0.5)
            res["post_fallback_ok"] = (out2.shape == (256, 320, 3))
    except Exception as exc:
        res["post_fallback_ok"] = False
        res["post_fallback_error"] = f"{type(exc).__name__}: {exc}"
    return res


def _bench_1080p_mode(
    weight_path: Path,
    ring_frames: list[np.ndarray],
    stress_pairs: dict[str, tuple[np.ndarray, np.ndarray]],
    acc_mode: str,
    autotune: str,
    warmup: int,
    iters: int,
    sampler: TelemetrySampler,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    from cuda.bindings import runtime as rt  # type: ignore
    from neo_rife import NeoRife

    h, w, _ = ring_frames[0].shape
    t0_init = time.perf_counter()
    rife = NeoRife(weight_path, backend="cuda_fused", scale=1.0, acc_mode=acc_mode, autotune=autotune)
    cold_init_s = time.perf_counter() - t0_init
    be = rife._backend

    dev_in = [_CudaRgbBuf(rt, f) for f in ring_frames]
    dev_out = _CudaRgbBuf(rt, np.zeros((h, w, 3), dtype=np.uint8))
    n = len(dev_in)
    try:
        # First call triggers autotune + graph capture
        t_first0 = time.perf_counter()
        ring0_f32 = ring_frames[0].astype(np.float32) / 255.0
        ring1_f32 = ring_frames[1].astype(np.float32) / 255.0
        out_samples: dict[str, np.ndarray] = {}
        out_samples["ring"] = rife.interpolate_pair(ring0_f32, ring1_f32, 0.5)
        rt.cudaDeviceSynchronize()
        first_call_ms = (time.perf_counter() - t_first0) * 1000.0
        first_autotune_ms = getattr(be, "last_autotune_ms", None)
        tactics_raw = getattr(be, "tactics", None)
        tactics = dict(tactics_raw) if isinstance(tactics_raw, dict) else None

        for sname, (sa, sb) in stress_pairs.items():
            rife.invalidate_cache()
            out_samples[sname] = rife.interpolate_pair(sa, sb, 0.5)
        rt.cudaDeviceSynchronize()

        # Warmup on 16-frame ring (>=120ms + warmup iters)
        rife.invalidate_cache()
        _gpu_wakeup(rife, rt, dev_in, dev_out, min_sec=0.15)
        for i in range(warmup):
            rife.interpolate_pair(dev_in[i % n], dev_in[(i + 1) % n], 0.5, out=dev_out, cache_keys=(i, i + 1))
        rt.cudaDeviceSynchronize()

        stream = int(getattr(be, "_default_stream", 0))
        _, ev0 = rt.cudaEventCreate()
        _, ev1 = rt.cudaEventCreate()
        seq_host: list[float] = []
        seq_gpu: list[float] = []
        with sampler:
            base = warmup + 100
            for i in range(iters):
                k = base + i
                t0 = time.perf_counter()
                rt.cudaEventRecord(ev0, stream)
                rife.interpolate_pair(dev_in[k % n], dev_in[(k + 1) % n], 0.5, out=dev_out, cache_keys=(k, k + 1))
                rt.cudaEventRecord(ev1, stream)
                rt.cudaStreamSynchronize(stream)
                seq_host.append((time.perf_counter() - t0) * 1000.0)
                _, gms = rt.cudaEventElapsedTime(ev0, ev1)
                seq_gpu.append(float(gms))
        tele = sampler.summary()

        # Dynamic-t pure synth (0x encode)
        rife.interpolate_pair(dev_in[0], dev_in[1], 0.5, out=dev_out, cache_keys=(999900, 999901))
        rt.cudaStreamSynchronize(stream)
        syn_gpu: list[float] = []
        t_sched = (0.25, 0.5, 0.75)
        for i in range(min(iters, 100)):
            rt.cudaEventRecord(ev0, stream)
            rife.interpolate_pair(dev_in[0], dev_in[1], t_sched[i % 3], out=dev_out, cache_keys=(999900, 999901))
            rt.cudaEventRecord(ev1, stream)
            rt.cudaStreamSynchronize(stream)
            _, gms = rt.cudaEventElapsedTime(ev0, ev1)
            syn_gpu.append(float(gms))

        rt.cudaEventDestroy(ev0)
        rt.cudaEventDestroy(ev1)

        sh_st = _stats(seq_host)
        sg_st = _stats(seq_gpu)
        sy_st = _stats(syn_gpu)
        avg_pwr = float(tele.get("avg_power_w") or 0.0)

        res = {
            "status": "ok",
            "acc_mode": getattr(be, "acc_mode", acc_mode),
            "autotune": autotune,
            "cold_init_s": _round(cold_init_s, 4),
            "first_call_ms": _round(first_call_ms, 2),
            "last_autotune_ms": _round(float(first_autotune_ms), 2) if first_autotune_ms is not None else None,
            "tactics": tactics,
            "seq_gpu": sg_st,
            "seq_host": sh_st,
            "synth_gpu": sy_st,
            "energy_mj_per_frame": _round(avg_pwr * sg_st["median_ms"], 2) if avg_pwr > 0 else None,
            "telemetry": tele,
        }
        return res, out_samples
    finally:
        for b in dev_in:
            b.close()
        dev_out.close()
        rife.close()


def _bench_multires(
    weight_path: Path,
    autotune: str,
    pools: dict[str, list[np.ndarray]],
    skip_4k_s10: bool = False,
) -> dict[str, Any]:
    from cuda.bindings import runtime as rt  # type: ignore
    from neo_rife import NeoRife

    out: dict[str, Any] = {}
    for rname, w, h, sc in RESOLUTIONS:
        if skip_4k_s10 and rname == "4k_s10":
            out[rname] = {"status": "skipped", "reason": "skipped by --skip-4k-s10"}
            continue
        rife = None
        dev_in: list[Any] = []
        dev_out = None
        try:
            rife = NeoRife(weight_path, backend="cuda_fused", scale=sc, acc_mode="fp16", autotune=autotune)
            be = rife._backend
            pool = pools[rname]
            dev_in = [_CudaRgbBuf(rt, f) for f in pool]
            dev_out = _CudaRgbBuf(rt, np.zeros((h, w, 3), dtype=np.uint8))
            n = len(dev_in)
            _gpu_wakeup(rife, rt, dev_in, dev_out, min_sec=0.12)
            for i in range(10):
                rife.interpolate_pair(dev_in[i % n], dev_in[(i + 1) % n], 0.5, out=dev_out, cache_keys=(i, i + 1))
            rt.cudaDeviceSynchronize()
            at_ms = getattr(be, "last_autotune_ms", None)
            tactics_raw = getattr(be, "tactics", None)
            stream = int(getattr(be, "_default_stream", 0))
            _, ev0 = rt.cudaEventCreate()
            _, ev1 = rt.cudaEventCreate()
            iters = 25 if w >= 3840 else 60
            seq_g: list[float] = []
            for i in range(iters):
                k = 100 + i
                rt.cudaEventRecord(ev0, stream)
                rife.interpolate_pair(dev_in[k % n], dev_in[(k + 1) % n], 0.5, out=dev_out, cache_keys=(k, k + 1))
                rt.cudaEventRecord(ev1, stream)
                rt.cudaStreamSynchronize(stream)
                _, gms = rt.cudaEventElapsedTime(ev0, ev1)
                seq_g.append(float(gms))
            rt.cudaEventDestroy(ev0)
            rt.cudaEventDestroy(ev1)
            st = _stats(seq_g)
            rec: dict[str, Any] = {
                "status": "ok",
                "seq_gpu_median_ms": st["median_ms"],
                "seq_gpu_iqr_ms": st["iqr_ms"],
                "seq_gpu_p95_ms": st["p95_ms"],
                "last_autotune_ms": _round(float(at_ms), 2) if at_ms is not None else None,
            }
            if rname in ("720p", "1080p", "4k_s05") and isinstance(tactics_raw, dict):
                rec["tactics"] = dict(tactics_raw)
            out[rname] = rec
        except Exception as exc:
            out[rname] = {"status": "oom_or_error", "reason": f"{type(exc).__name__}: {exc}"}
        finally:
            for b in dev_in:
                try:
                    b.close()
                except Exception:
                    pass
            if dev_out is not None:
                try:
                    dev_out.close()
                except Exception:
                    pass
            if rife is not None:
                try:
                    rife.close()
                except Exception:
                    pass
    return out


def _profile_prims(weight_path: Path, autotune: str, acc_mode: str) -> dict[str, Any]:
    from cuda.bindings import runtime as rt  # type: ignore
    from neo_rife import NeoRife

    pool = _make_synth_pool(1920, 1080, n=4)
    rife = NeoRife(weight_path, backend="cuda_fused", scale=1.0, use_cuda_graph=False, acc_mode=acc_mode, autotune=autotune)
    try:
        _ = rife.interpolate_pair(pool[0], pool[1], 0.5)
        be = rife._backend
        events: list[tuple[str, Any, Any]] = []
        name_map: dict[int, str] = {}

        def _collect_fns(obj: Any, prefix: str = "", depth: int = 0) -> None:
            if depth > 3 or obj is None:
                return
            if isinstance(obj, dict):
                for k, v in obj.items():
                    key_s = f"{prefix}:{k}" if prefix else str(k)
                    if type(v).__name__ == "CUfunction":
                        name_map[id(v)] = str(k) if isinstance(k, str) else key_s
                    else:
                        _collect_fns(v, key_s, depth + 1)
            elif hasattr(obj, "__dict__"):
                for attr, v in vars(obj).items():
                    if type(v).__name__ == "CUfunction":
                        name_map[id(v)] = attr[3:] if attr.startswith("_k_") else attr
                    elif isinstance(v, dict) and any(tag in attr for tag in ("_k_", "func", "kern", "cache")):
                        _collect_fns(v, attr, depth + 1)

        _collect_fns(getattr(be, "_tcmod", None), "tcmod")
        _collect_fns(getattr(be, "_mod", None), "mod")
        _collect_fns(be, "be")

        orig_tc_launch = be._tcmod.launch
        mod_obj = getattr(be, "_mod", None)
        orig_mod_launch = getattr(mod_obj, "launch", None) if (mod_obj is not None and mod_obj is not be._tcmod) else None

        def _make_wrapper(orig_fn):
            def wrapped_launch(fn, grid, block, args, stream, **kw):
                _, e0 = rt.cudaEventCreate()
                _, e1 = rt.cudaEventCreate()
                rt.cudaEventRecord(e0, stream)
                res = orig_fn(fn, grid, block, args, stream, **kw)
                rt.cudaEventRecord(e1, stream)
                events.append((name_map.get(id(fn), getattr(fn, "__name__", str(fn))), e0, e1))
                return res
            return wrapped_launch

        be._tcmod.launch = _make_wrapper(orig_tc_launch)
        if orig_mod_launch is not None:
            mod_obj.launch = _make_wrapper(orig_mod_launch)

        iters = 16
        rife.invalidate_cache()
        dev_in = [_CudaRgbBuf(rt, f) for f in pool]
        dev_out = _CudaRgbBuf(rt, np.zeros((1080, 1920, 3), dtype=np.uint8))
        try:
            _gpu_wakeup(rife, rt, dev_in, dev_out, min_sec=0.10)
            for _, e0, e1 in events:
                rt.cudaEventDestroy(e0)
                rt.cudaEventDestroy(e1)
            events.clear()
            for i in range(iters):
                rife.interpolate_pair(dev_in[i % 4], dev_in[(i + 1) % 4], 0.5, out=dev_out, cache_keys=(10 + i, 11 + i))
            rt.cudaDeviceSynchronize()
        finally:
            be._tcmod.launch = orig_tc_launch
            if orig_mod_launch is not None:
                mod_obj.launch = orig_mod_launch
            for b in dev_in:
                b.close()
            dev_out.close()

        cat_ms: dict[str, float] = {}
        kern_ms: dict[str, float] = {}
        kern_cnt: dict[str, int] = {}
        for kname, e0, e1 in events:
            _, ms = rt.cudaEventElapsedTime(e0, e1)
            rt.cudaEventDestroy(e0)
            rt.cudaEventDestroy(e1)
            kern_ms[kname] = kern_ms.get(kname, 0.0) + float(ms)
            kern_cnt[kname] = kern_cnt.get(kname, 0) + 1
            cat = _categorize_kernel(kname)
            cat_ms[cat] = cat_ms.get(cat, 0.0) + float(ms)

        tot = sum(cat_ms.values()) / iters
        by_cat = {
            c: {"ms": _round(v / iters, 4), "pct": _round(100.0 * (v / iters) / max(tot, 1e-9), 2)}
            for c, v in sorted(cat_ms.items(), key=lambda kv: -kv[1])
        }
        by_kern = {
            k: {"ms": _round(v / iters, 4), "pct": _round(100.0 * (v / iters) / max(tot, 1e-9), 2), "calls": _round(kern_cnt[k] / iters, 2)}
            for k, v in sorted(kern_ms.items(), key=lambda kv: -kv[1])
        }
        return {
            "total_kernel_ms": _round(tot, 4),
            "tactics": dict(be.tactics) if isinstance(getattr(be, "tactics", None), dict) else None,
            "by_category": by_cat,
            "by_kernel": by_kern,
        }
    finally:
        rife.close()


def _bench_trt_1080p(weight_path: Path, ring_frames: list[np.ndarray], sampler: TelemetrySampler) -> dict[str, Any]:
    from cuda.bindings import runtime as rt  # type: ignore
    from neo_rife import NeoRife

    h, w, _ = ring_frames[0].shape
    t0 = time.perf_counter()
    rife = NeoRife(weight_path, backend="cuda_trt", scale=1.0)
    cold_init_s = time.perf_counter() - t0
    dev_in = [_CudaRgbBuf(rt, f) for f in ring_frames]
    dev_out = _CudaRgbBuf(rt, np.zeros((h, w, 3), dtype=np.uint8))
    n = len(dev_in)
    try:
        _gpu_wakeup(rife, rt, dev_in, dev_out, min_sec=0.12)
        stream = int(getattr(rife._backend, "_default_stream", 0))
        _, ev0 = rt.cudaEventCreate()
        _, ev1 = rt.cudaEventCreate()
        seq_g: list[float] = []
        with sampler:
            for i in range(60):
                k = 200 + i
                rt.cudaEventRecord(ev0, stream)
                rife.interpolate_pair(dev_in[k % n], dev_in[(k + 1) % n], 0.5, out=dev_out, cache_keys=(k, k + 1))
                rt.cudaEventRecord(ev1, stream)
                rt.cudaStreamSynchronize(stream)
                _, gms = rt.cudaEventElapsedTime(ev0, ev1)
                seq_g.append(float(gms))
        tele = sampler.summary()
        rt.cudaEventDestroy(ev0)
        rt.cudaEventDestroy(ev1)
        st = _stats(seq_g)
        avg_pwr = float(tele.get("avg_power_w") or 0.0)
        return {
            "status": "ok",
            "cold_init_s": _round(cold_init_s, 2),
            "seq_gpu": st,
            "energy_mj_per_frame": _round(avg_pwr * st["median_ms"], 2) if avg_pwr > 0 else None,
            "telemetry": tele,
        }
    finally:
        for b in dev_in:
            b.close()
        dev_out.close()
        rife.close()


def _bench_torch_fp16(weight_path: Path, model_label: str, ring_frames: list[np.ndarray], sampler: TelemetrySampler) -> dict[str, Any]:
    import torch
    from torch_rife_backend import TorchRife

    tr = TorchRife(weight_path, device="cuda", dtype=torch.float16)
    try:
        pool = [torch.from_numpy(f).cuda().permute(2, 0, 1).unsqueeze(0).to(torch.float16).div_(255.0).contiguous() for f in ring_frames]
        n = len(pool)
        # Warmup
        for i in range(8):
            _ = tr.interpolate(pool[i % n], pool[(i + 1) % n], 0.5, scale=1.0)
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        seq_g: list[float] = []
        with sampler:
            for i in range(30):
                ev0.record()
                _ = tr.interpolate(pool[i % n], pool[(i + 1) % n], 0.5, scale=1.0)
                ev1.record()
                torch.cuda.synchronize()
                seq_g.append(float(ev0.elapsed_time(ev1)))
        tele = sampler.summary()
        st = _stats(seq_g)
        return {"status": "ok", "seq_gpu": st, "telemetry": tele}
    finally:
        del tr
        torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hardware", required=True)
    ap.add_argument("--weights-dir", default=str(REPO_ROOT / "weights"))
    ap.add_argument("--models", default=",".join(SM75_MODELS))
    ap.add_argument("--warmup", type=int, default=25)
    ap.add_argument("--iters", type=int, default=120)
    ap.add_argument("--skip-multires", action="store_true")
    ap.add_argument("--skip-prims", action="store_true")
    ap.add_argument("--skip-4k-s10", action="store_true")
    ap.add_argument("--run-trt", default="")
    ap.add_argument("--run-torch", action="store_true")
    ap.add_argument("--cool-s", type=float, default=0.0, help="Cooldown sleep between models (useful for laptops)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    trt_models = [m.strip() for m in args.run_trt.split(",") if m.strip()]
    wdir = Path(args.weights_dir)
    topo = _device_topology()
    git_head = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() or "f627e28"
    print(f"[sm75 HEAD={git_head}] topo={topo}", flush=True)

    # Auto-skip 4k_s10 if VRAM <= 7000 MiB (e.g. RTX 2060 6GB) unless explicitly desired
    vram_mib = int(topo.get("total_global_mem_mib") or 0)
    auto_skip_4k_s10 = args.skip_4k_s10 or (0 < vram_mib <= 7000)

    print("[1/6] Fallback probe (NEO_RIFE_FORCE_SM75_TC=0) ...", flush=True)
    fb_wp = wdir / WEIGHT_FILE[models[0]]
    fallback_res = _check_fallback_sm75(fb_wp) if fb_wp.is_file() else {"status": "missing_weight"}
    print(f"  fallback={fallback_res}", flush=True)

    print("[2/6] Roofline (GEMM + D2D) ...", flush=True)
    roof = measure_roofline()
    print(f"  roofline={roof}", flush=True)

    ring_n = 16 if vram_mib > 8000 else 12
    ring_1080 = _make_synth_pool(1920, 1080, n=ring_n)
    stress_pairs = _make_stress_pairs(1080, 1920)
    sampler = TelemetrySampler(interval_s=0.10)

    results_1080: dict[str, Any] = {}
    print(f"[3/6] 1080p sm_75 matrix ({len(models)} models, ring={ring_n}, 100ms telemetry) ...", flush=True)
    try:
        for idx, m in enumerate(models):
            if idx > 0 and args.cool_s > 0:
                time.sleep(args.cool_s)
            wp = wdir / WEIGHT_FILE[m]
            if not wp.is_file():
                results_1080[m] = {"status": "missing", "reason": f"missing {wp.name}"}
                continue
            try:
                r_auto, outs_auto = _bench_1080p_mode(wp, ring_1080, stress_pairs, "fp16", "auto", args.warmup, args.iters, sampler)
                r_off, outs_off = _bench_1080p_mode(wp, ring_1080, stress_pairs, "fp16", "off", args.warmup, args.iters, sampler)
                r_f32, outs_f32 = _bench_1080p_mode(wp, ring_1080, stress_pairs, "fp32", "off", args.warmup, min(args.iters, 80), sampler)
                acc = {k: _accuracy_metrics(outs_auto[k], outs_f32[k]) for k in outs_auto}
                acc_ao = _accuracy_metrics(outs_auto["ring"], outs_off["ring"])
                t_auto = r_auto["seq_gpu"]["median_ms"]
                t_off = r_off["seq_gpu"]["median_ms"]
                t_f32 = r_f32["seq_gpu"]["median_ms"]
                results_1080[m] = {
                    "status": "ok",
                    "fp16_auto": r_auto,
                    "fp16_off": r_off,
                    "fp32_off": r_f32,
                    "speedup_autotune_over_off": _round(t_off / t_auto, 4),
                    "speedup_fp16_over_fp32": _round(t_f32 / t_auto, 4),
                    "accuracy_fp16_vs_fp32": acc,
                    "accuracy_auto_vs_off_ring": acc_ao,
                }
                tel = r_auto["telemetry"]
                print(
                    f"  [{m:10s}] f16_auto={t_auto:.3f}ms (syn={r_auto['synth_gpu']['median_ms']:.3f} at={r_auto['last_autotune_ms']}ms) "
                    f"f16_off={t_off:.3f}ms (a/o={t_off/t_auto:.3f}x) f32_off={t_f32:.3f}ms (f16={t_f32/t_auto:.2f}x) "
                    f"ring={acc['ring']['psnr_u8_db']}dB(max={acc['ring']['max_lsb_u8']},0LSB={acc['ring']['zero_lsb_pct']}%) "
                    f"thin={acc['slowpan_thinlines']['psnr_u8_db']}dB dark={acc['dark_gradient']['psnr_u8_db']}dB "
                    f"clk={tel.get('avg_clk_gr_mhz')}MHz pwr={tel.get('avg_power_w')}W",
                    flush=True,
                )
            except Exception as exc:
                results_1080[m] = {"status": "error", "reason": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-1000:]}
                print(f"  [{m:10s}] ERROR: {exc}", flush=True)

        multires: dict[str, Any] = {}
        if not args.skip_multires:
            print(f"[4/6] Multi-resolution sweep (auto vs off, skip_4k_s10={auto_skip_4k_s10}) ...", flush=True)
            pools = {rname: _make_synth_pool(w, h, n=(4 if w >= 3840 else 8)) for rname, w, h, _ in RESOLUTIONS}
            for m in models:
                wp = wdir / WEIGHT_FILE[m]
                if not wp.is_file():
                    continue
                try:
                    mr_a = _bench_multires(wp, "auto", pools, skip_4k_s10=auto_skip_4k_s10)
                    mr_o = _bench_multires(wp, "off", pools, skip_4k_s10=auto_skip_4k_s10)
                    multires[m] = {"auto": mr_a, "off": mr_o}
                    parts = []
                    for rn, _, _, _ in RESOLUTIONS:
                        if mr_a[rn].get("status") == "ok" and mr_o[rn].get("status") == "ok":
                            ta, to = mr_a[rn]["seq_gpu_median_ms"], mr_o[rn]["seq_gpu_median_ms"]
                            parts.append(f"{rn}={ta:.2f}({to/ta:.2f}x)")
                        else:
                            parts.append(f"{rn}={mr_a[rn].get('status')}")
                    print(f"  [mr {m:10s}] " + " ".join(parts), flush=True)
                except Exception as exc:
                    multires[m] = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}

        prims: dict[str, Any] = {}
        if not args.skip_prims:
            print("[5/6] Per-primitive 1080p breakdown (fp16_auto vs fp16_off vs fp32_off) ...", flush=True)
            for m in models:
                wp = wdir / WEIGHT_FILE[m]
                if not wp.is_file():
                    continue
                try:
                    p_a = _profile_prims(wp, "auto", "fp16")
                    p_o = _profile_prims(wp, "off", "fp16")
                    p_3 = _profile_prims(wp, "off", "fp32")
                    prims[m] = {"fp16_auto": p_a, "fp16_off": p_o, "fp32_off": p_3}
                    bc = p_a["by_category"]
                    top5 = " ".join(f"{k}={v['ms']:.2f}ms({v['pct']:.1f}%)" for k, v in list(bc.items())[:5])
                    print(f"  [prim {m:10s}] auto={p_a['total_kernel_ms']:.2f}ms off={p_o['total_kernel_ms']:.2f}ms f32={p_3['total_kernel_ms']:.2f}ms | {top5}", flush=True)
                except Exception as exc:
                    prims[m] = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}

        baselines: dict[str, Any] = {"cuda_trt": {}, "torch_fp16": {}}
        if trt_models:
            print(f"[6/6a] Same-machine TensorRT baseline ({trt_models}) ...", flush=True)
            for m in trt_models:
                wp = wdir / WEIGHT_FILE[m]
                if not wp.is_file():
                    continue
                try:
                    baselines["cuda_trt"][m] = _bench_trt_1080p(wp, ring_1080, sampler)
                    print(f"  [TRT {m:10s}] seq={baselines['cuda_trt'][m]['seq_gpu']['median_ms']:.3f}ms init={baselines['cuda_trt'][m]['cold_init_s']}s", flush=True)
                except Exception as exc:
                    baselines["cuda_trt"][m] = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}
                    print(f"  [TRT {m:10s}] ERROR: {exc}", flush=True)

        if args.run_torch:
            print("[6/6b] Same-machine PyTorch FP16 baseline ...", flush=True)
            for m in models:
                wp = wdir / WEIGHT_FILE[m]
                if not wp.is_file():
                    continue
                try:
                    baselines["torch_fp16"][m] = _bench_torch_fp16(wp, m, ring_1080, sampler)
                    print(f"  [Torch {m:10s}] seq={baselines['torch_fp16'][m]['seq_gpu']['median_ms']:.3f}ms", flush=True)
                except Exception as exc:
                    baselines["torch_fp16"][m] = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}
                    print(f"  [Torch {m:10s}] ERROR: {exc}", flush=True)
    finally:
        sampler.close()

    report = {
        "schema": 1,
        "version": f"v0.5.1_sm75_{git_head}",
        "git_head": git_head,
        "hardware": args.hardware,
        "measured_at": _iso_now(),
        "topology": topo,
        "software": software_info(),
        "fallback_probe": fallback_res,
        "roofline": roof,
        "results_1080p": results_1080,
        "multires": multires,
        "primitive_breakdown": prims,
        "baselines_1080p": baselines,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] sm_75 report -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
