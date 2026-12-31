"""Cross-GPU v5 validation & Micro-Autotuner profiler (commit 16dd5e4+).

Measures on any sm_80+ NVIDIA GPU (5070 Ti, L4, A100, H100, G4/RTX PRO 6000):
1. GPU topology & Roofline (cuBLAS FP16 GEMM 4096/8192 + 256 MiB D2D GB/s).
2. 1080p head-to-head (16-frame VRAM ring, cudaEvent GPU Median/IQR/P95, 250 ms pynvml telemetry):
   - v5_f16_auto (autotune="auto", acc_mode="fp16", NEO_RIFE_COARSE_MIP=1):
     records cold_init_s, first_autotune_ms, full be.tactics dict, seq (1x enc) & dynamic-t synth (0x enc).
   - v5_f16_off  (autotune="off",  acc_mode="fp16", NEO_RIFE_COARSE_MIP=1): analytic baseline.
   - v5_f32_auto (autotune="auto", acc_mode="fp32", NEO_RIFE_COARSE_MIP=1): plus f16 vs f32 PSNR & max_diff.
   - v5_f16_nomip (optional Part D A/B on core models with NEO_RIFE_COARSE_MIP=0).
3. Multi-resolution sweep (480p, 720p, 1080p, 2k, 4k_s05, 4k_s10) for autotune="auto" vs "off",
   with a mandatory >=120 ms GPU clock wake-up loop before each resolution's timing to prevent idle-clock drift.
4. Per-primitive CUDA Event breakdown at 1080p (wrapping both _tcmod and _mod launches):
   ResConv, FusedWarpConv0 (mip2/nobox/box), Conv0_1_s2, LastConvD2S4, FinalWarpBlend, FusedEncode, MipDown.
"""
from __future__ import annotations

import argparse
import json
import os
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

CORE_MODELS = ["4.7", "4.15_lite", "4.18", "4.22_lite", "4.25", "4.25_heavy", "4.26", "4.26_heavy"]
PRIM_MODELS = ["4.15_lite", "4.18", "4.25", "4.25_heavy", "4.26", "4.26_heavy"]
MIP_AB_MODELS = ["4.15_lite", "4.25", "4.25_heavy", "4.26", "4.26_heavy"]
RESOLUTIONS = [
    ("480p", 854, 480, 1.0),
    ("720p", 1280, 720, 1.0),
    ("1080p", 1920, 1080, 1.0),
    ("2k", 2048, 1080, 1.0),
    ("4k_s05", 3840, 2160, 0.5),
    ("4k_s10", 3840, 2160, 1.0),
]


def _psnr_u8(a: np.ndarray, b: np.ndarray) -> tuple[float, int]:
    diff = np.abs(a.astype(np.float32) - b.astype(np.float32))
    max_d = int(np.max(diff))
    mse = float(np.mean(diff * diff))
    psnr = 99.99 if mse <= 1e-12 else float(10.0 * np.log10((255.0 * 255.0) / mse))
    return _round(psnr, 2), max_d


def _gpu_wakeup(rife: Any, rt: Any, dev_in: list[Any], dev_out: Any, min_sec: float = 0.12) -> None:
    """Keep GPU busy for >=min_sec so boost clocks stabilize out of idle before timing."""
    n = len(dev_in)
    t0 = time.perf_counter()
    i = 0
    while (time.perf_counter() - t0) < min_sec or i < 12:
        rife.interpolate_pair(dev_in[i % n], dev_in[(i + 1) % n], 0.5, out=dev_out, cache_keys=(50000 + i, 50001 + i))
        i += 1
    rt.cudaDeviceSynchronize()


def _import_rife_cls():
    try:
        from neon_rife import NeonRife
        return NeonRife
    except ImportError:
        from neo_rife import NeoRife
        return NeoRife


def _bench_1080p_mode(
    weight_path: Path,
    ring_frames: list[np.ndarray],
    acc_mode: str,
    autotune: str,
    warmup: int,
    iters: int,
    sampler: TelemetrySampler,
    coarse_mip: str = "1",
) -> tuple[dict[str, Any], np.ndarray]:
    from cuda.bindings import runtime as rt  # type: ignore
    RifeCls = _import_rife_cls()

    prev_mip = os.environ.get("NEON_RIFE_COARSE_MIP")
    prev_legacy_mip = os.environ.get("NEO_RIFE_COARSE_MIP")
    os.environ["NEON_RIFE_COARSE_MIP"] = coarse_mip
    os.environ["NEO_RIFE_COARSE_MIP"] = coarse_mip
    h, w, _ = ring_frames[0].shape
    try:
        t0_init = time.perf_counter()
        rife = RifeCls(weight_path, backend="cuda_fused", scale=1.0, acc_mode=acc_mode, autotune=autotune)
        cold_init_s = time.perf_counter() - t0_init
    finally:
        if prev_mip is None:
            os.environ.pop("NEON_RIFE_COARSE_MIP", None)
        else:
            os.environ["NEON_RIFE_COARSE_MIP"] = prev_mip
        if prev_legacy_mip is None:
            os.environ.pop("NEO_RIFE_COARSE_MIP", None)
        else:
            os.environ["NEO_RIFE_COARSE_MIP"] = prev_legacy_mip

    be = rife._backend
    dev_in = [_CudaRgbBuf(rt, f) for f in ring_frames]
    dev_out = _CudaRgbBuf(rt, np.zeros((h, w, 3), dtype=np.uint8))
    n = len(dev_in)
    try:
        # First call triggers autotuner (if enabled) + graph capture
        t_first0 = time.perf_counter()
        out_sample = rife.interpolate_pair(ring_frames[0], ring_frames[1], 0.5)
        rt.cudaDeviceSynchronize()
        first_call_ms = (time.perf_counter() - t_first0) * 1000.0
        first_autotune_ms = getattr(be, "last_autotune_ms", None)
        tactics_raw = getattr(be, "tactics", None)
        tactics = dict(tactics_raw) if isinstance(tactics_raw, dict) else None

        # Warmup on 16-frame ring (>=120ms + warmup iters)
        rife.invalidate_cache()
        _gpu_wakeup(rife, rt, dev_in, dev_out, min_sec=0.12)
        for i in range(warmup):
            rife.interpolate_pair(dev_in[i % n], dev_in[(i + 1) % n], 0.5, out=dev_out, cache_keys=(i, i + 1))
        rt.cudaDeviceSynchronize()

        stream = int(getattr(be, "_default_stream", 0))
        assert stream != 0, "Expected non-zero _default_stream"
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
        for i in range(min(iters, 150)):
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
            "coarse_mip": bool(getattr(be, "_use_coarse_mip", coarse_mip == "1")),
            "cold_init_s": _round(cold_init_s, 4),
            "first_call_ms": _round(first_call_ms, 2),
            "last_autotune_ms": _round(float(first_autotune_ms), 2) if first_autotune_ms is not None else None,
            "tactics": tactics,
            "seq_gpu": sg_st,
            "seq_host": sh_st,
            "synth_gpu": sy_st,
            "energy_mj_per_frame": _round(avg_pwr * sh_st["median_ms"], 2) if avg_pwr > 0 else None,
            "telemetry": tele,
        }
        return res, out_sample
    finally:
        for b in dev_in:
            b.close()
        dev_out.close()
        rife.close()


def _bench_multires(
    weight_path: Path,
    autotune: str,
    pools: dict[str, list[np.ndarray]],
) -> dict[str, Any]:
    from cuda.bindings import runtime as rt  # type: ignore
    RifeCls = _import_rife_cls()

    out: dict[str, Any] = {}
    for rname, w, h, sc in RESOLUTIONS:
        rife = RifeCls(weight_path, backend="cuda_fused", scale=sc, acc_mode="fp16", autotune=autotune)
        be = rife._backend
        pool = pools[rname]
        dev_in = [_CudaRgbBuf(rt, f) for f in pool]
        dev_out = _CudaRgbBuf(rt, np.zeros((h, w, 3), dtype=np.uint8))
        n = len(dev_in)
        try:
            # Mandatory >=120 ms GPU wake-up (after CPU pool alloc / res switch) + autotune
            _gpu_wakeup(rife, rt, dev_in, dev_out, min_sec=0.12)
            for i in range(15):
                rife.interpolate_pair(dev_in[i % n], dev_in[(i + 1) % n], 0.5, out=dev_out, cache_keys=(i, i + 1))
            rt.cudaDeviceSynchronize()
            at_ms = getattr(be, "last_autotune_ms", None)
            tactics_raw = getattr(be, "tactics", None)
            stream = int(getattr(be, "_default_stream", 0))
            _, ev0 = rt.cudaEventCreate()
            _, ev1 = rt.cudaEventCreate()
            iters = 40 if w >= 3840 else 80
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
                "seq_gpu_median_ms": st["median_ms"],
                "seq_gpu_iqr_ms": st["iqr_ms"],
                "seq_gpu_p95_ms": st["p95_ms"],
                "last_autotune_ms": _round(float(at_ms), 2) if at_ms is not None else None,
            }
            if rname in ("480p", "720p", "1080p", "4k_s05") and isinstance(tactics_raw, dict):
                rec["tactics"] = dict(tactics_raw)
            out[rname] = rec
        finally:
            for b in dev_in:
                b.close()
            dev_out.close()
            rife.close()
    return out


def _categorize_kernel(kname: str) -> str:
    kl = kname.lower()
    if "final_warp" in kl or "final" in kl or "blend" in kl:
        return "FinalWarpBlend"
    if "resconv" in kl or "splitk" in kl:
        return "ResConv"
    if "mip_down" in kl or "downsample" in kl or "half_mip" in kl:
        return "MipDown"
    if "warp" in kl or "mip2" in kl:
        return "FusedWarpConv0"
    if "lastconv" in kl or "d2s4" in kl:
        return "LastConvD2S4"
    if "enc" in kl or "conv_s1_" in kl or "pack_" in kl:
        return "FusedEncode"
    if "conv3x3_s2" in kl or "conv0_1" in kl or "conv_s2" in kl or "s2_" in kl:
        return "Conv0_1_s2"
    return f"Other:{kname}"


def _profile_prims_v5(weight_path: Path, autotune: str, acc_mode: str, coarse_mip: str = "1") -> dict[str, Any]:
    """Run per-primitive profiler with v5 autotune on 1080p (wraps both _tcmod and _mod)."""
    RifeCls = _import_rife_cls()

    prev_mip = os.environ.get("NEON_RIFE_COARSE_MIP")
    prev_legacy_mip = os.environ.get("NEO_RIFE_COARSE_MIP")
    os.environ["NEON_RIFE_COARSE_MIP"] = coarse_mip
    os.environ["NEO_RIFE_COARSE_MIP"] = coarse_mip
    pool = _make_synth_pool(1920, 1080, n=4)
    try:
        rife = RifeCls(weight_path, backend="cuda_fused", scale=1.0, use_cuda_graph=False, acc_mode=acc_mode, autotune=autotune)
    finally:
        if prev_mip is None:
            os.environ.pop("NEON_RIFE_COARSE_MIP", None)
        else:
            os.environ["NEON_RIFE_COARSE_MIP"] = prev_mip
        if prev_legacy_mip is None:
            os.environ.pop("NEO_RIFE_COARSE_MIP", None)
        else:
            os.environ["NEO_RIFE_COARSE_MIP"] = prev_legacy_mip

    try:
        _ = rife.interpolate_pair(pool[0], pool[1], 0.5)
        be = rife._backend
        from cuda.bindings import runtime as rt  # type: ignore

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

        iters = 20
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hardware", required=True)
    ap.add_argument("--weights-dir", default=str(REPO_ROOT / "weights"))
    ap.add_argument("--models", default=",".join(CORE_MODELS))
    ap.add_argument("--warmup", type=int, default=40)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--skip-multires", action="store_true")
    ap.add_argument("--skip-prims", action="store_true")
    ap.add_argument("--skip-mip-ab", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    wdir = Path(args.weights_dir)
    topo = _device_topology()
    print(f"[v5 topo] {topo}", flush=True)

    print("[1/5] Roofline ...", flush=True)
    roof = measure_roofline()
    print(f"  roofline={roof}", flush=True)

    ring_1080 = _make_synth_pool(1920, 1080, n=16)
    sampler = TelemetrySampler(interval_s=0.25)

    results_1080: dict[str, Any] = {}
    mip_ab: dict[str, Any] = {}
    print(f"[2/5] 1080p v5 A/B ({len(models)} models: f16_auto vs f16_off vs f32_auto) ...", flush=True)
    try:
        for m in models:
            wp = wdir / WEIGHT_FILE[m]
            if not wp.is_file():
                results_1080[m] = {"status": "missing", "reason": f"missing {wp.name}"}
                continue
            entry: dict[str, Any] = {}
            try:
                r_auto, out_auto = _bench_1080p_mode(wp, ring_1080, "fp16", "auto", args.warmup, args.iters, sampler, coarse_mip="1")
                r_off, out_off = _bench_1080p_mode(wp, ring_1080, "fp16", "off", args.warmup, args.iters, sampler, coarse_mip="1")
                r_f32, out_f32 = _bench_1080p_mode(wp, ring_1080, "fp32", "auto", args.warmup, args.iters, sampler, coarse_mip="1")
                p_f16_f32, d_f16_f32 = _psnr_u8(out_auto, out_f32)
                p_auto_off, d_auto_off = _psnr_u8(out_auto, out_off)
                t_auto = r_auto["seq_gpu"]["median_ms"]
                t_off = r_off["seq_gpu"]["median_ms"]
                t_f32 = r_f32["seq_gpu"]["median_ms"]
                entry = {
                    "status": "ok",
                    "v5_f16_auto": r_auto,
                    "v5_f16_off": r_off,
                    "v5_f32_auto": r_f32,
                    "speedup_autotune_over_off": _round(t_off / t_auto, 4),
                    "speedup_f16_over_f32": _round(t_f32 / t_auto, 4),
                    "parity_f16_vs_f32_db": p_f16_f32,
                    "parity_f16_vs_f32_max_diff": d_f16_f32,
                    "parity_auto_vs_off_db": p_auto_off,
                    "parity_auto_vs_off_max_diff": d_auto_off,
                }
                print(
                    f"  [{m:10s}] f16_auto={t_auto:.3f}ms (syn={r_auto['synth_gpu']['median_ms']:.3f} at={r_auto['last_autotune_ms']}ms) "
                    f"f16_off={t_off:.3f}ms (auto={t_off/t_auto:.3f}x) "
                    f"f32={t_f32:.3f}ms (f16={t_f32/t_auto:.2f}x) "
                    f"parity={p_f16_f32}dB(max={d_f16_f32}) clk={r_auto['telemetry'].get('avg_clk_gr_mhz')}MHz pwr={r_auto['telemetry'].get('avg_power_w')}W",
                    flush=True,
                )

                if (not args.skip_mip_ab) and (m in MIP_AB_MODELS):
                    r_nomip, out_nomip = _bench_1080p_mode(wp, ring_1080, "fp16", "auto", args.warmup, min(args.iters, 150), sampler, coarse_mip="0")
                    t_nomip = r_nomip["seq_gpu"]["median_ms"]
                    p_mip, d_mip = _psnr_u8(out_auto, out_nomip)
                    mip_ab[m] = {
                        "mip1_seq_ms": t_auto,
                        "mip0_seq_ms": t_nomip,
                        "mip1_synth_ms": r_auto["synth_gpu"]["median_ms"],
                        "mip0_synth_ms": r_nomip["synth_gpu"]["median_ms"],
                        "speedup_mip_over_box": _round(t_nomip / t_auto, 4),
                        "delta_ms": _round(t_nomip - t_auto, 4),
                        "psnr_mip1_vs_mip0_db": p_mip,
                        "max_diff_u8": d_mip,
                    }
                    print(
                        f"    [mip A/B {m:10s}] mip1={t_auto:.3f}ms vs mip0={t_nomip:.3f}ms "
                        f"(gain={t_nomip-t_auto:+.3f}ms, {t_nomip/t_auto:.3f}x, psnr={p_mip}dB)",
                        flush=True,
                    )
            except Exception as exc:
                entry = {"status": "error", "reason": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-1000:]}
                print(f"  [{m:10s}] ERROR: {exc}", flush=True)
            results_1080[m] = entry
    finally:
        sampler.close()

    multires: dict[str, Any] = {}
    if not args.skip_multires:
        print("[3/5] Multi-resolution sweep (auto vs off, with >=120ms per-res GPU wake-up) ...", flush=True)
        pools = {rname: _make_synth_pool(w, h, n=(8 if w >= 3840 else 12)) for rname, w, h, _ in RESOLUTIONS}
        for m in PRIM_MODELS:
            if m not in models:
                continue
            wp = wdir / WEIGHT_FILE[m]
            if not wp.is_file():
                continue
            try:
                mr_auto = _bench_multires(wp, "auto", pools)
                mr_off = _bench_multires(wp, "off", pools)
                multires[m] = {"auto": mr_auto, "off": mr_off}
                s_parts = " ".join(
                    f"{rn}={mr_auto[rn]['seq_gpu_median_ms']:.2f}({mr_off[rn]['seq_gpu_median_ms']/mr_auto[rn]['seq_gpu_median_ms']:.2f}x)"
                    for rn, _, _, _ in RESOLUTIONS
                )
                print(f"  [mr {m:10s}] {s_parts}", flush=True)
            except Exception as exc:
                multires[m] = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}
                print(f"  [mr {m:10s}] ERROR: {exc}", flush=True)

    prims: dict[str, Any] = {}
    if not args.skip_prims:
        print("[4/5] Per-primitive 1080p breakdown (v5 f16_auto vs f16_off vs f32_auto) ...", flush=True)
        for m in PRIM_MODELS:
            if m not in models:
                continue
            wp = wdir / WEIGHT_FILE[m]
            if not wp.is_file():
                continue
            try:
                p_auto = _profile_prims_v5(wp, "auto", "fp16", coarse_mip="1")
                p_off = _profile_prims_v5(wp, "off", "fp16", coarse_mip="1")
                p_f32 = _profile_prims_v5(wp, "auto", "fp32", coarse_mip="1")
                prims[m] = {"f16_auto": p_auto, "f16_off": p_off, "f32_auto": p_f32}
                bc = p_auto["by_category"]
                top5 = " ".join(f"{k}={v['ms']:.3f}ms({v['pct']:.1f}%)" for k, v in list(bc.items())[:5])
                print(
                    f"  [prim {m:10s}] auto={p_auto['total_kernel_ms']:.3f}ms off={p_off['total_kernel_ms']:.3f}ms f32={p_f32['total_kernel_ms']:.3f}ms | {top5}",
                    flush=True,
                )
            except Exception as exc:
                prims[m] = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}
                print(f"  [prim {m:10s}] ERROR: {exc}", flush=True)

    report = {
        "schema": 1,
        "version": "v5_16dd5e4",
        "hardware": args.hardware,
        "measured_at": _iso_now(),
        "topology": topo,
        "software": software_info(),
        "roofline": roof,
        "results_1080p": results_1080,
        "mip_ab_1080p": mip_ab,
        "multires": multires,
        "primitive_breakdown": prims,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[5/5 DONE] v5 cross-GPU report -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
