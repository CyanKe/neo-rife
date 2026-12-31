"""Final v0.5.1 release verification: same-process 3-round A/B/A/B interleaved benchmark.

Design highlights (community-protocol hardened):
* Single-process 3-round A/B/A/B interleaving per (resolution, model):
    neon_f16 (v0.5.1 acc_mode=fp16, autotune=auto)
    -> neon_f32 (v0.5.1 acc_mode=fp32, autotune=off)
    -> tas_fp16 (tas_kernels FP16, incl. 4K frameScale=0.5 / scale=0.5 same-graph)
    -> tas_int8 (tas_kernels INT8, if supported by installed tas_kernels)
    -> libaji_cuda (libaji native CUDA aji_infer_rife_ids 1x encode, native scale=1.0)
  Round 0 is warmup/cold-check; Rounds 1..2 are pooled for official Median (IQR) & P95.
* High-frequency NVML telemetry (default 50 ms, configurable 50-100 ms) + mandatory
  minimum measurement window (--min-sample-s 0.75) so fast GPUs (A100 / 5070 Ti Laptop)
  always collect >=12 NVML samples per round (prevents n_samples=1).
* Covers the 4 core models (4.15_lite, 4.25, 4.26, 4.26_heavy) at 1080p (scale=1.0),
  4K (scale=0.5), and optional native 4K (scale=1.0).
* Forward-compatible with post-migration `neon_rife` (`NeonRife`, `NEON_RIFE_*`) as well
  as pre-migration `neo_rife` (`NeoRife`, `NEO_RIFE_*`).

Usage (run ONLY after v0.5.1 freeze green light):
    python benchmarks/eval_final_interleaved.py \\
        --hardware 5070ti \\
        --out benchmarks/results/v051_final_5070ti.json
"""
from __future__ import annotations

import argparse
import ctypes as C
import gc
import inspect
import json
import os
import statistics
import subprocess
import sys
import time
import traceback
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(BENCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from bench_community import (  # noqa: E402
    TelemetrySampler,
    _CudaRgbBuf,
    _device_topology,
    _iso_now,
    _stats,
    sha256_file,
)
from eval_fused_ab import _make_synth_pool, measure_roofline  # noqa: E402
from eval_pareto import WEIGHT_FILE, _round, software_info  # noqa: E402

# Exact 1080p (1088x1920 padded) sequential 2x (1x encode + 1x synth) GFLOPs audited from state_dict MACs
MODEL_GFLOPS_1080P: dict[str, float] = {
    "4.15_lite": 103.4,
    "4.18": 207.1,
    "4.22_lite": 99.6,
    "4.25": 86.5,
    "4.25_heavy": 287.5,
    "4.26": 86.5,
    "4.26_heavy": 96.1,
}

# Dense (non-sparse) FP16-accumulate Tensor Core FLOPs per SM per clock cycle
TC_FP16_ACC_FLOPS_PER_SM_CYCLE: dict[int, int] = {
    75: 1024,   # Turing (RTX 20 / T4)
    80: 2048,   # Ampere GA100 (A100)
    86: 1024,   # Ampere GA10x (RTX 30 / A10)
    89: 1024,   # Ada AD10x (RTX 40 / L4 / L40S)
    90: 4096,   # Hopper GH100 (H100 / H200)
    100: 8192,  # Blackwell datacenter (B200)
    120: 1024,  # Blackwell GB20x (RTX 50 / RTX PRO 6000)
}

TAS_VARIANTS: dict[str, str] = {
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

CORE4_MODELS = ["4.15_lite", "4.25", "4.26", "4.26_heavy"]
DEFAULT_BACKENDS = ["neon_f16", "neon_f32", "tas_fp16", "tas_int8", "libaji_cuda"]
RES_PRESETS: dict[str, tuple[int, int, float]] = {
    "1080p": (1920, 1080, 1.0),
    "4k_s05": (3840, 2160, 0.5),
    "4k_s10": (3840, 2160, 1.0),
}
LIBAJI_MODELS: dict[str, tuple[int, str]] = {
    "4.15_lite": (4151, "rife_v4.15_lite"),
    "4.18": (418, "rife_v4.18"),
    "4.22_lite": (4221, "rife_v4.22_lite"),
    "4.25": (425, "rife_v4.25"),
    "4.26": (426, "rife_v4.26"),
    "4.26_heavy": (4262, "rife_v4.26_heavy"),
}


def _import_rife_cls():
    """Import NeonRife (post-migration) with fallback to NeoRife (pre-migration)."""
    try:
        import neon_rife as pkg  # type: ignore

        return pkg.NeonRife, "neon_rife", getattr(pkg, "__version__", "unknown")
    except ImportError:
        import neo_rife as pkg  # type: ignore

        return pkg.NeoRife, "neo_rife", getattr(pkg, "__version__", "unknown")


def _load_safetensors_np(path: Path) -> dict[str, np.ndarray]:
    try:
        from neon_rife.weights import load_safetensors_state_dict  # type: ignore
    except ImportError:
        from neo_rife.weights import load_safetensors_state_dict  # type: ignore
    return load_safetensors_state_dict(path)


def _load_tas_sd(path: Path) -> dict[str, Any]:
    import torch

    if path.suffix.lower() == ".safetensors":
        return {k: torch.from_numpy(np.array(v, copy=True)) for k, v in _load_safetensors_np(path).items()}
    sd = torch.load(str(path), map_location="cpu", weights_only=True)
    out = {}
    for k, v in sd.items():
        nk = k[7:] if k.startswith("module.") else k
        if nk.startswith("teacher.") or nk.startswith("caltime."):
            continue
        out[nk] = v
    return out


def _cool_between_rounds(cool_s: float, cool_to_temp: float, sampler: TelemetrySampler) -> None:
    if cool_to_temp > 0:
        t0 = time.perf_counter()
        while (time.perf_counter() - t0) < 90.0:
            try:
                q = sampler.query_once()
                if q["temp_c"] <= cool_to_temp:
                    break
            except Exception:
                break
            time.sleep(1.0)
    elif cool_s > 0:
        time.sleep(cool_s)


def _run_neon_round(
    weight_path: Path,
    ring_frames: list[np.ndarray],
    scale: float,
    acc_mode: str,
    autotune: str,
    warmup: int,
    min_iters: int,
    min_sample_s: float,
    sampler: TelemetrySampler,
) -> dict[str, Any]:
    from cuda.bindings import runtime as rt  # type: ignore

    RifeCls, pkg_name, pkg_ver = _import_rife_cls()
    h, w, _ = ring_frames[0].shape

    t0 = time.perf_counter()
    rife = RifeCls(weight_path, backend="cuda_fused", scale=scale, acc_mode=acc_mode, autotune=autotune)
    cold_init_s = time.perf_counter() - t0
    be = rife._backend

    dev_in = [_CudaRgbBuf(rt, f) for f in ring_frames]
    dev_out = _CudaRgbBuf(rt, np.zeros((h, w, 3), dtype=np.uint8))
    n = len(dev_in)
    try:
        # First call triggers autotuner + graph capture
        t_first0 = time.perf_counter()
        rife.interpolate_pair(dev_in[0], dev_in[1], 0.5, out=dev_out, cache_keys=(10, 11))
        rt.cudaDeviceSynchronize()
        first_call_ms = (time.perf_counter() - t_first0) * 1000.0
        at_ms = getattr(be, "last_autotune_ms", None)
        tactics_raw = getattr(be, "tactics", None)
        tactics = dict(tactics_raw) if isinstance(tactics_raw, dict) else None

        # >=150 ms clock wake-up + warmup iters
        rife.invalidate_cache()
        tw0 = time.perf_counter()
        wi = 0
        while (time.perf_counter() - tw0) < 0.15 or wi < warmup:
            rife.interpolate_pair(dev_in[wi % n], dev_in[(wi + 1) % n], 0.5, out=dev_out, cache_keys=(1000 + wi, 1001 + wi))
            wi += 1
        rt.cudaDeviceSynchronize()

        stream = int(getattr(be, "_default_stream", 0))
        _, ev0 = rt.cudaEventCreate()
        _, ev1 = rt.cudaEventCreate()
        seq_gpu: list[float] = []
        seq_host: list[float] = []
        with sampler:
            ts0 = time.perf_counter()
            i = 0
            while i < min_iters or (time.perf_counter() - ts0) < min_sample_s:
                k = 50000 + i
                t_h0 = time.perf_counter()
                rt.cudaEventRecord(ev0, stream)
                rife.interpolate_pair(dev_in[k % n], dev_in[(k + 1) % n], 0.5, out=dev_out, cache_keys=(k, k + 1))
                rt.cudaEventRecord(ev1, stream)
                rt.cudaStreamSynchronize(stream)
                seq_host.append((time.perf_counter() - t_h0) * 1000.0)
                _, gms = rt.cudaEventElapsedTime(ev0, ev1)
                seq_gpu.append(float(gms))
                i += 1
        tele = sampler.summary()

        # Dynamic-t pure synth (0x encode)
        rife.interpolate_pair(dev_in[0], dev_in[1], 0.5, out=dev_out, cache_keys=(999000, 999001))
        rt.cudaStreamSynchronize(stream)
        syn_gpu: list[float] = []
        t_sched = (0.25, 0.5, 0.75)
        for j in range(min(min_iters, 120)):
            rt.cudaEventRecord(ev0, stream)
            rife.interpolate_pair(dev_in[0], dev_in[1], t_sched[j % 3], out=dev_out, cache_keys=(999000, 999001))
            rt.cudaEventRecord(ev1, stream)
            rt.cudaStreamSynchronize(stream)
            _, gms = rt.cudaEventElapsedTime(ev0, ev1)
            syn_gpu.append(float(gms))

        rt.cudaEventDestroy(ev0)
        rt.cudaEventDestroy(ev1)
        return {
            "status": "ok",
            "package": f"{pkg_name} {pkg_ver}",
            "acc_mode": getattr(be, "acc_mode", acc_mode),
            "autotune": autotune,
            "cold_init_s": _round(cold_init_s, 4),
            "first_call_ms": _round(first_call_ms, 2),
            "last_autotune_ms": _round(float(at_ms), 2) if at_ms is not None else None,
            "tactics": tactics,
            "seq_gpu_raw": seq_gpu,
            "seq_host_raw": seq_host,
            "synth_gpu_raw": syn_gpu,
            "seq_gpu": _stats(seq_gpu),
            "seq_host": _stats(seq_host),
            "synth_gpu": _stats(syn_gpu),
            "telemetry": tele,
        }
    finally:
        for b in dev_in:
            b.close()
        dev_out.close()
        rife.close()


def _run_tas_round(
    weight_path: Path,
    model: str,
    ring_frames: list[np.ndarray],
    scale: float,
    use_int8: bool,
    warmup: int,
    min_iters: int,
    min_sample_s: float,
    sampler: TelemetrySampler,
) -> dict[str, Any]:
    import torch
    import tas_kernels
    import tas_kernels.rife as tr

    variant = TAS_VARIANTS.get(model)
    supported = tuple(getattr(tr, "SUPPORTED", ()) or ())
    if variant is None or (supported and variant not in supported):
        return {"status": "unsupported", "reason": f"tas_kernels has no variant for {model}"}

    sig = inspect.signature(tr.RifeModel.__init__)
    params = set(sig.parameters.keys())
    kw: dict[str, Any] = {"half": True, "variant": variant}

    # Precision mode (FP16 vs INT8)
    if use_int8:
        if "int8" in params:
            kw["int8"] = True
        elif "quant" in params:
            kw["quant"] = "int8"
        elif "precision" in params:
            kw["precision"] = "int8"
        else:
            return {"status": "unsupported", "reason": f"tas_kernels {getattr(tas_kernels, '__version__', '?')} lacks INT8 arg (params={sorted(params)})"}

    # Scale handling: explicitly pass `scale` (controls RIFE flow scale!) and `frameScale` when supported,
    # and record runtime attributes `m_obj.scale` / `m_obj.frameScale` for self-auditing.
    scale_kw_parts: list[str] = []
    h, w, _ = ring_frames[0].shape
    if "scale" in params:
        kw["scale"] = scale
        scale_kw_parts.append(f"scale={scale}")
    if "frameScale" in params:
        kw["frameScale"] = scale
        scale_kw_parts.append(f"frameScale={scale}")
    elif "frame_scale" in params:
        kw["frame_scale"] = scale
        scale_kw_parts.append(f"frame_scale={scale}")
    scale_kw_used = ",".join(scale_kw_parts) if scale_kw_parts else None
    if scale_kw_used is None:
        if abs(scale - 1.0) > 1e-6:
            if max(w, h) >= 3840 and abs(scale - 0.5) < 1e-6:
                scale_kw_used = "auto_4k_s05_internal"
            else:
                return {"status": "unsupported", "reason": f"tas_kernels lacks scale={scale} arg (params={sorted(params)})"}
        elif max(w, h) >= 3840:
            return {"status": "unsupported", "reason": "tas_kernels forces scale=0.5 at 4K without explicit scale=1.0 override"}

    t0 = time.perf_counter()
    sd = _load_tas_sd(weight_path)
    m_obj = tr.RifeModel(sd, h, w, **kw)
    cold_init_s = time.perf_counter() - t0
    del sd
    torch.cuda.empty_cache()

    dtype = m_obj.dtype
    pool_t = [
        torch.from_numpy(np.ascontiguousarray(f)).to("cuda").permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(dtype).contiguous()
        for f in ring_frames
    ]
    out_buf = torch.empty((1, 3, h, w), device="cuda", dtype=dtype)
    n = len(pool_t)
    try:
        with torch.inference_mode():
            m_obj.reset(pool_t[0])
            tw0 = time.perf_counter()
            wi = 1
            while (time.perf_counter() - tw0) < 0.15 or wi <= warmup:
                m_obj.pair(pool_t[wi % n])
                m_obj.flow(0.5, out=out_buf)
                wi += 1
            torch.cuda.synchronize()

            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            seq_gpu: list[float] = []
            seq_host: list[float] = []
            with sampler:
                ts0 = time.perf_counter()
                i = 0
                g = wi
                while i < min_iters or (time.perf_counter() - ts0) < min_sample_s:
                    fr = pool_t[g % n]
                    t_h0 = time.perf_counter()
                    ev0.record()
                    m_obj.pair(fr)
                    m_obj.flow(0.5, out=out_buf)
                    ev1.record()
                    torch.cuda.synchronize()
                    seq_host.append((time.perf_counter() - t_h0) * 1000.0)
                    seq_gpu.append(float(ev0.elapsed_time(ev1)))
                    g += 1
                    i += 1
            tele = sampler.summary()

            syn_gpu: list[float] = []
            t_sched = (0.25, 0.5, 0.75)
            for j in range(min(min_iters, 120)):
                ev0.record()
                m_obj.flow(t_sched[j % 3], out=out_buf)
                ev1.record()
                torch.cuda.synchronize()
                syn_gpu.append(float(ev0.elapsed_time(ev1)))

        return {
            "status": "ok",
            "tas_kernels_version": getattr(tas_kernels, "__version__", None),
            "variant": variant,
            "int8": use_int8,
            "scale_kw": scale_kw_used,
            "actual_scale": getattr(m_obj, "scale", None),
            "actual_frameScale": getattr(m_obj, "frameScale", None),
            "init_params": sorted(params),
            "cold_init_s": _round(cold_init_s, 4),
            "seq_gpu_raw": seq_gpu,
            "seq_host_raw": seq_host,
            "synth_gpu_raw": syn_gpu,
            "seq_gpu": _stats(seq_gpu),
            "seq_host": _stats(seq_host),
            "synth_gpu": _stats(syn_gpu),
            "telemetry": tele,
        }
    finally:
        del m_obj, pool_t, out_buf
        gc.collect()
        torch.cuda.empty_cache()


def _run_libaji_round(
    libaji_dir: Path,
    libaji_src: Path,
    model_dir: Path,
    cuda_runtime: Path,
    model: str,
    width: int,
    height: int,
    scale: float,
    ring_n: int,
    warmup: int,
    min_iters: int,
    min_sample_s: float,
    sampler: TelemetrySampler,
) -> dict[str, Any]:
    if abs(scale - 1.0) > 1e-6:
        return {"status": "unsupported", "reason": f"libaji native CUDA only supports scale=1.0 (requested scale={scale})"}
    if model not in LIBAJI_MODELS:
        return {"status": "unsupported", "reason": f"libaji has no model code for {model}"}
    code, stem = LIBAJI_MODELS[model]
    eff_model_dir = model_dir
    onnx_path = eff_model_dir / f"{stem}.onnx"
    if not onnx_path.is_file() and (model_dir / "rife" / f"{stem}.onnx").is_file():
        eff_model_dir = model_dir / "rife"
        onnx_path = eff_model_dir / f"{stem}.onnx"
    lib_path = libaji_dir / ("libaji_cuda.dll" if os.name == "nt" else "libaji_cuda.so")
    if not lib_path.is_file():
        return {"status": "unsupported", "reason": f"missing {lib_path}"}
    if not onnx_path.is_file():
        return {"status": "unsupported", "reason": f"missing ONNX {onnx_path.name} in {model_dir}"}

    if str(libaji_src / "sanity") not in sys.path:
        sys.path.insert(0, str(libaji_src / "sanity"))
    from temporal_workspace import Backend, Device, I, P, S, bind, check, pixels

    conf_text = "\n".join([
        "[global]",
        "config_version=2",
        "backend=CUDA",
        "native=on",
        "logging=yes",
        "[slot_1]",
        "profile_name=bench",
        "chain_1_min_resolution=0x0",
        "chain_1_max_resolution=0x0",
        "chain_1_min_fps=0",
        "chain_1_max_fps=0",
        "chain_1_rife=yes",
        f"chain_1_rife_model={code}",
        "chain_1_rife_ensemble=no",
        "chain_1_rife_factor_numerator=2",
        "chain_1_rife_factor_denominator=1",
        "chain_1_rife_before_upscale=yes",
    ]) + "\n"

    with ExitStack() as stack:
        dev = Device(cuda_runtime, stack)
        ins = [dev.frame(width, height, 1, stack) for _ in range(ring_n)]
        out_f = dev.frame(width, height, 1, stack)
        for i, fr in enumerate(ins):
            dev.upload(fr, pixels(width, height, i, False))
        conf = Path(stack.enter_context(TemporaryDirectory())) / "bench.conf"
        conf.write_text(conf_text, encoding="utf-8")

        t0 = time.perf_counter()
        api = Backend(lib_path, conf, eff_model_dir, stack, 1, Path("/bin/false"), cached_only=False)
        ow, oh = I(), I()
        rc = api.configure(api.ctx, width, height, 24000 / 1001, C.byref(ow), C.byref(oh))
        cold_init_s = time.perf_counter() - t0
        log_txt = api.log(api.ctx).decode(errors="replace")
        if rc != 0 or (ow.value, oh.value) != (width, height):
            return {"status": "unsupported", "reason": f"libaji configure rc={rc}: {api.error(api.ctx)!r}"}
        if "native kernels: " not in log_txt.lower() or "native kernels not used" in log_txt.lower():
            return {"status": "error", "reason": "libaji did not use native CUDA kernels", "log": log_txt[-400:]}

        has_ids = api.rife_ids is not None
        ev_create = bind(dev.lib, "cudaEventCreate", I, C.POINTER(P))
        ev_destroy = bind(dev.lib, "cudaEventDestroy", I, P)
        ev_rec = bind(dev.lib, "cudaEventRecord", I, P, P)
        ev_sync = bind(dev.lib, "cudaEventSynchronize", I, P)
        ev_elap = bind(dev.lib, "cudaEventElapsedTime", I, C.POINTER(C.c_float), P, P)
        ev0, ev1 = P(), P()
        check(ev_create(C.byref(ev0)))
        check(ev_create(C.byref(ev1)))
        stack.callback(ev_destroy, ev0)
        stack.callback(ev_destroy, ev1)

        def call_seq(k: int, t_val: float = 0.5) -> None:
            fa = C.byref(ins[k % ring_n])
            fb = C.byref(ins[(k + 1) % ring_n])
            fo = C.byref(out_f)
            if has_ids:
                api.ok(api.rife_ids(api.ctx, fa, k, fb, k + 1, t_val, fo, dev.stream, 0))
            else:
                api.ok(api.rife(api.ctx, fa, fb, t_val, fo, dev.stream))

        def call_synth(t_val: float) -> None:
            fa = C.byref(ins[0])
            fb = C.byref(ins[1])
            fo = C.byref(out_f)
            if has_ids:
                api.ok(api.rife_ids(api.ctx, fa, 999000, fb, 999001, t_val, fo, dev.stream, 0))
            else:
                api.ok(api.rife(api.ctx, fa, fb, t_val, fo, dev.stream))

        # Warmup (>=150 ms)
        tw0 = time.perf_counter()
        wi = 0
        while (time.perf_counter() - tw0) < 0.15 or wi < warmup:
            call_seq(100 + wi, 0.5)
            wi += 1
        check(dev.sync(dev.stream))

        seq_gpu: list[float] = []
        seq_host: list[float] = []
        ms = C.c_float()
        with sampler:
            ts0 = time.perf_counter()
            i = 0
            while i < min_iters or (time.perf_counter() - ts0) < min_sample_s:
                fid = 50000 + i
                t_h0 = time.perf_counter()
                check(ev_rec(ev0, dev.stream))
                call_seq(fid, 0.5)
                check(ev_rec(ev1, dev.stream))
                check(ev_sync(ev1))
                seq_host.append((time.perf_counter() - t_h0) * 1000.0)
                check(ev_elap(C.byref(ms), ev0, ev1))
                seq_gpu.append(float(ms.value))
                i += 1
        tele = sampler.summary()

        syn_gpu: list[float] = []
        t_sched = (0.25, 0.5, 0.75)
        call_synth(0.5)
        check(dev.sync(dev.stream))
        for j in range(min(min_iters, 120)):
            check(ev_rec(ev0, dev.stream))
            call_synth(t_sched[j % 3])
            check(ev_rec(ev1, dev.stream))
            check(ev_sync(ev1))
            check(ev_elap(C.byref(ms), ev0, ev1))
            syn_gpu.append(float(ms.value))

        return {
            "status": "ok",
            "cold_init_s": _round(cold_init_s, 4),
            "seq_gpu_raw": seq_gpu,
            "seq_host_raw": seq_host,
            "synth_gpu_raw": syn_gpu,
            "seq_gpu": _stats(seq_gpu),
            "seq_host": _stats(seq_host),
            "synth_gpu": _stats(syn_gpu),
            "telemetry": tele,
        }


def _aggregate_rounds(rounds_list: list[dict[str, Any]], drop_first: bool = True) -> dict[str, Any]:
    ok_rounds = [r for r in rounds_list if r.get("status") == "ok"]
    if not ok_rounds:
        return rounds_list[0] if rounds_list else {"status": "error", "reason": "no rounds"}
    used = ok_rounds[1:] if (drop_first and len(ok_rounds) > 1) else ok_rounds
    seq_gpu = [v for r in used for v in r["seq_gpu_raw"]]
    seq_host = [v for r in used for v in r["seq_host_raw"]]
    syn_gpu = [v for r in used for v in r["synth_gpu_raw"]]

    sg = _stats(seq_gpu)
    sh = _stats(seq_host)
    sy = _stats(syn_gpu)
    tels = [r["telemetry"] for r in used if isinstance(r.get("telemetry"), dict)]
    n_samples_tot = sum(int(t.get("n_samples") or 0) for t in tels)
    clks = [float(t["avg_clk_gr_mhz"]) for t in tels if t.get("avg_clk_gr_mhz") is not None]
    pwrs = [float(t["avg_power_w"]) for t in tels if t.get("avg_power_w") is not None]
    tmps = [float(t["max_temp_c"]) for t in tels if t.get("max_temp_c") is not None]
    avg_pwr = statistics.mean(pwrs) if pwrs else 0.0

    # Strip raw per-iter arrays from per-round archive to keep JSON compact
    per_round_summary = []
    for idx, r in enumerate(rounds_list):
        c = {k: v for k, v in r.items() if not k.endswith("_raw")}
        c["round"] = idx
        per_round_summary.append(c)

    ref = used[-1]
    out: dict[str, Any] = {
        "status": "ok",
        "rounds_total": len(rounds_list),
        "rounds_used": len(used),
        "cold_init_s": ok_rounds[0].get("cold_init_s"),
        "seq_gpu": sg,
        "seq_host": sh,
        "synth_gpu": sy,
        "energy_mj_per_frame": _round(avg_pwr * sg["median_ms"], 2) if avg_pwr > 0 else None,
        "telemetry_summary": {
            "n_samples_total": n_samples_tot,
            "min_round_samples": min((int(t.get("n_samples") or 0) for t in tels), default=0),
            "avg_clk_gr_mhz": _round(statistics.mean(clks), 1) if clks else None,
            "avg_power_w": _round(avg_pwr, 2) if pwrs else None,
            "max_temp_c": _round(max(tmps), 1) if tmps else None,
            "all_isothermal_valid": all(bool(t.get("isothermal_valid", True)) for t in tels),
            "all_mclk_stable": all(bool(t.get("mclk_stable", True)) for t in tels),
        },
        "per_round": per_round_summary,
    }
    for extra_k in ("package", "acc_mode", "autotune", "tactics", "tas_kernels_version", "variant", "int8", "scale_kw"):
        if extra_k in ref:
            out[extra_k] = ref[extra_k]
    return out


def _measure_cublas_fp16_acc_8192() -> dict[str, Any]:
    """Best-effort true CUBLAS_COMPUTE_16F 8192^2 GEMM peak via cublasGemmEx (avoids PyTorch FP32-acc half-rate on consumer GPUs)."""
    try:
        import torch

        if not torch.cuda.is_available():
            return {}
        base = Path(torch.__file__).parent
        pat = "cublas64*.dll" if os.name == "nt" else "libcublas.so*"
        dll_path = next(base.rglob(pat), None)
        if dll_path is None:
            return {}
        cb = C.WinDLL(str(dll_path)) if os.name == "nt" else C.CDLL(str(dll_path))
        handle = C.c_void_p()
        if cb.cublasCreate_v2(C.byref(handle)) != 0:
            return {}
        try:
            n = 8192
            a = torch.randn((n, n), device="cuda", dtype=torch.float16) * 0.01
            b = torch.randn((n, n), device="cuda", dtype=torch.float16) * 0.01
            c = torch.empty((n, n), device="cuda", dtype=torch.float16)
            al = torch.tensor([1.0], dtype=torch.float16)
            bt = torch.tensor([0.0], dtype=torch.float16)
            # CUDA_R_16F=2, CUBLAS_COMPUTE_16F=64, CUBLAS_GEMM_DEFAULT_TENSOR_OP=99
            def _run() -> int:
                return int(cb.cublasGemmEx(
                    handle, 0, 0, n, n, n,
                    C.c_void_p(al.data_ptr()),
                    C.c_void_p(a.data_ptr()), 2, n,
                    C.c_void_p(b.data_ptr()), 2, n,
                    C.c_void_p(bt.data_ptr()),
                    C.c_void_p(c.data_ptr()), 2, n,
                    64, 99,
                ))

            for _ in range(5):
                if _run() != 0:
                    return {}
            torch.cuda.synchronize()
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ts: list[float] = []
            for _ in range(15):
                ev0.record()
                _run()
                ev1.record()
                ev1.synchronize()
                ts.append(float(ev0.elapsed_time(ev1)))
            med = statistics.median(ts)
            tflops = (2.0 * (n ** 3)) / (med * 1e-3) / 1e12
            del a, b, c
            torch.cuda.empty_cache()
            return {
                "gemm_fp16_acc_8192_ms": _round(med, 4),
                "gemm_fp16_acc_8192_tflops": _round(tflops, 2),
            }
        finally:
            cb.cublasDestroy_v2(handle)
    except Exception:
        return {}


def _measure_roofline_extended() -> dict[str, Any]:
    out = measure_roofline()
    extra = _measure_cublas_fp16_acc_8192()
    if extra:
        out.update(extra)
    return out


def _compute_roofline_summary(
    results: dict[str, Any],
    topo: dict[str, Any],
    roofline: dict[str, Any],
) -> dict[str, Any]:
    sm_count = int(topo.get("sm_count") or 0)
    sm_arch = int(topo.get("sm_arch") or 0)
    flops_per_sm = TC_FP16_ACC_FLOPS_PER_SM_CYCLE.get(sm_arch)
    gemm_f16_acc = roofline.get("gemm_fp16_acc_8192_tflops")
    gemm_default = roofline.get("gemm_fp16_8192_tflops") or roofline.get("gemm_fp16_4096_tflops")

    per_model: dict[str, Any] = {}
    r1080 = results.get("1080p", {})
    for m, mdata in r1080.items():
        if not isinstance(mdata, dict) or m not in MODEL_GFLOPS_1080P:
            continue
        nf16 = mdata.get("neon_f16", {})
        if not isinstance(nf16, dict) or nf16.get("status") != "ok":
            continue
        ms = float(nf16["seq_gpu"]["median_ms"])
        gf = MODEL_GFLOPS_1080P[m]
        eff_tf = gf / ms
        clk_mhz = (nf16.get("telemetry_summary") or {}).get("avg_clk_gr_mhz")
        actual_clk_peak_tf = None
        pct_actual_clk = None
        if sm_count > 0 and flops_per_sm and clk_mhz and float(clk_mhz) > 0:
            actual_clk_peak_tf = sm_count * flops_per_sm * (float(clk_mhz) / 1000.0) / 1000.0
            pct_actual_clk = (eff_tf / actual_clk_peak_tf) * 100.0
        per_model[m] = {
            "gflops_1080p": gf,
            "neon_f16_ms": _round(ms, 3),
            "effective_tflops": _round(eff_tf, 2),
            "avg_clk_gr_mhz": _round(float(clk_mhz), 1) if clk_mhz else None,
            "actual_clock_fp16_acc_peak_tflops": _round(actual_clk_peak_tf, 2) if actual_clk_peak_tf else None,
            "pct_actual_clock_fp16_acc": _round(pct_actual_clk, 1) if pct_actual_clk is not None else None,
            "pct_measured_gemm_fp16_acc": _round((eff_tf / float(gemm_f16_acc)) * 100.0, 1) if gemm_f16_acc else None,
            "pct_measured_gemm_default": _round((eff_tf / float(gemm_default)) * 100.0, 1) if gemm_default else None,
        }
    return {
        "hardware_measured": roofline,
        "tc_fp16_acc_flops_per_sm_cycle": flops_per_sm,
        "models_1080p": per_model,
    }


def _format_markdown(report: dict[str, Any]) -> str:
    hw = report["hardware"]
    topo = report["topology"]
    lines = [
        f"# NeonRIFE v0.5.1 Final Interleaved Verification — {topo.get('name', hw)}",
        "",
        f"- **HEAD**: `{report['git_head']}` | **Rounds**: {report['config']['rounds']} (A/B/A/B same-process, round 0 dropped) | **NVML interval**: `{report['config']['telemetry_ms']} ms` | **Min window**: `{report['config']['min_sample_s']} s`",
        "",
    ]
    for rtag, rdata in report["results"].items():
        lines.append(f"## {rtag}")
        lines.append("")
        lines.append("| Model | NeonRIFE `f16` (ms) | NeonRIFE `f32` (ms) | TAS FP16 (ms) | TAS INT8 (ms) | libaji (ms) | `f16` vs TAS FP16 | `f16` vs libaji | NVML samples (min) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m, mdata in rdata.items():
            def _ms(b: str) -> str:
                r = mdata.get(b, {})
                if r.get("status") != "ok":
                    return "—"
                return f"{r['seq_gpu']['median_ms']:.3f} ({r['seq_gpu']['iqr_ms']:.3f})"

            f16 = mdata.get("neon_f16", {}).get("seq_gpu", {}).get("median_ms")
            tf16 = mdata.get("tas_fp16", {}).get("seq_gpu", {}).get("median_ms")
            aj = mdata.get("libaji_cuda", {}).get("seq_gpu", {}).get("median_ms")
            sp_tas = f"**{tf16 / f16:.2f}×**" if (f16 and tf16) else "—"
            sp_aji = f"**{aj / f16:.2f}×**" if (f16 and aj) else "—"
            min_s = min(
                (r.get("telemetry_summary", {}).get("min_round_samples", 999) for r in mdata.values() if isinstance(r, dict) and r.get("status") == "ok"),
                default=0,
            )
            lines.append(f"| `{m}` | **{_ms('neon_f16')}** | {_ms('neon_f32')} | {_ms('tas_fp16')} | {_ms('tas_int8')} | {_ms('libaji_cuda')} | {sp_tas} | {sp_aji} | {min_s} |")
        lines.append("")

    rf_sum = report.get("roofline_summary") or {}
    rf_models = rf_sum.get("models_1080p") or {}
    if rf_models:
        hw_m = rf_sum.get("hardware_measured") or {}
        meta_parts = []
        if hw_m.get("d2d_bw_gbps"):
            meta_parts.append(f"256 MiB D2D: `{hw_m['d2d_bw_gbps']} GB/s`")
        if hw_m.get("gemm_fp16_acc_8192_tflops"):
            meta_parts.append(f"8192² cuBLAS FP16-acc GEMM: `{hw_m['gemm_fp16_acc_8192_tflops']} TFLOP/s`")
        if hw_m.get("gemm_fp16_8192_tflops"):
            meta_parts.append(f"8192² default GEMM: `{hw_m['gemm_fp16_8192_tflops']} TFLOP/s`")
        lines.append("## Hardware Roofline Summary (1080p)")
        lines.append("")
        if meta_parts:
            lines.append("- " + " | ".join(meta_parts))
            lines.append("")
        lines.append("| Model | 1080p GFLOPs | NeonRIFE `f16` (ms) | Effective TFLOP/s | Actual-Clock FP16-acc Peak (TF) | % of Actual-Clock Peak | % of Measured GEMM |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for m, rm in rf_models.items():
            peak_s = f"{rm['actual_clock_fp16_acc_peak_tflops']:.1f} (@ {rm['avg_clk_gr_mhz']:.0f} MHz)" if rm.get("actual_clock_fp16_acc_peak_tflops") else "—"
            pct_clk = f"**{rm['pct_actual_clock_fp16_acc']:.1f}%**" if rm.get("pct_actual_clock_fp16_acc") is not None else "—"
            pct_gemm = (
                f"{rm['pct_measured_gemm_fp16_acc']:.1f}% (f16-acc)"
                if rm.get("pct_measured_gemm_fp16_acc") is not None
                else (f"{rm['pct_measured_gemm_default']:.1f}% (default)" if rm.get("pct_measured_gemm_default") is not None else "—")
            )
            lines.append(
                f"| `{m}` | {rm['gflops_1080p']:.1f} | {rm['neon_f16_ms']:.3f} | **{rm['effective_tflops']:.2f}** | {peak_s} | {pct_clk} | {pct_gemm} |"
            )
        lines.append("")

    prims = report.get("primitive_breakdown_1080p") or {}
    if prims:
        lines.append("## Per-Primitive Breakdown (1080p, `neon_f16`)")
        lines.append("")
        for m, pd in prims.items():
            by_cat = pd.get("by_category") or {}
            if not by_cat:
                continue
            parts = [f"`{k}` {v['ms']:.3f} ms ({v['pct']:.1f}%)" for k, v in by_cat.items()]
            lines.append(f"- **`{m}`** (total kernel sum `{pd.get('total_kernel_ms')} ms`): " + " · ".join(parts))
        lines.append("")

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hardware", required=True, help="Hardware tag, e.g. 5070ti, l4, a100")
    ap.add_argument("--models", default=",".join(CORE4_MODELS))
    ap.add_argument("--resolutions", default="1080p,4k_s05", help="Comma-separated: 1080p,4k_s05,4k_s10")
    ap.add_argument("--backends", default=",".join(DEFAULT_BACKENDS))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--min-iters", type=int, default=120)
    ap.add_argument("--min-sample-s", type=float, default=0.75, help="Minimum timed window per round to guarantee >=12 NVML samples")
    ap.add_argument("--telemetry-ms", type=int, default=50, help="NVML polling interval in ms (50-100 ms recommended)")
    ap.add_argument("--cool-s", type=float, default=3.0, help="Cooldown seconds between interleaved rounds")
    ap.add_argument("--cool-to-temp", type=float, default=0.0, help="Optional target GPU temp (C) between rounds")
    ap.add_argument("--weights-dir", default=str(REPO_ROOT / "weights"))
    ap.add_argument("--libaji-dir", default="")
    ap.add_argument("--libaji-src", default="")
    ap.add_argument("--libaji-models-dir", default="")
    ap.add_argument("--cuda-runtime", default="")
    ap.add_argument("--skip-roofline", action="store_true", help="Skip GPU D2D bandwidth + cuBLAS GEMM roofline probe")
    ap.add_argument("--profile-primitives", action="store_true", help="Also run 1080p per-primitive CUDA Event hotspot breakdown after interleaved rounds")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    res_list = [r.strip() for r in args.resolutions.split(",") if r.strip()]
    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    wdir = Path(args.weights_dir)

    topo = _device_topology()
    git_head = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    weights_sha = {}
    for m in models:
        wp = wdir / WEIGHT_FILE[m]
        if wp.is_file():
            weights_sha[m] = {"file": wp.name, "sha256": sha256_file(wp)}

    # Probe backend availability upfront
    avail: dict[str, tuple[bool, str]] = {}
    for b in backends:
        if b in ("neon_f16", "neon_f32"):
            try:
                _, pn, pv = _import_rife_cls()
                avail[b] = (True, f"{pn} {pv}")
            except Exception as exc:
                avail[b] = (False, f"import failed: {exc}")
        elif b in ("tas_fp16", "tas_int8"):
            try:
                import tas_kernels  # type: ignore
                import tas_kernels.rife  # noqa: F401

                avail[b] = (True, f"tas_kernels {getattr(tas_kernels, '__version__', '?')}")
            except Exception as exc:
                avail[b] = (False, f"tas_kernels unavailable: {exc}")
        elif b == "libaji_cuda":
            ok_aji = bool(args.libaji_dir and args.libaji_src and args.libaji_models_dir and args.cuda_runtime)
            avail[b] = (ok_aji, "configured" if ok_aji else "paths not provided (--libaji-dir/--libaji-src/--libaji-models-dir/--cuda-runtime)")
        else:
            avail[b] = (False, f"unknown backend {b}")

    print(f"[final_interleaved HEAD={git_head}] hw={args.hardware} topo={topo.get('name')} nvml={args.telemetry_ms}ms min_win={args.min_sample_s}s", flush=True)
    print(f"  backends={avail}", flush=True)

    roofline: dict[str, Any] = {}
    if not args.skip_roofline:
        print("[roofline] Measuring D2D bandwidth & cuBLAS GEMM peak ...", flush=True)
        roofline = _measure_roofline_extended()
        print(f"  roofline={roofline}", flush=True)

    sampler = TelemetrySampler(interval_s=max(0.05, args.telemetry_ms / 1000.0))
    results: dict[str, dict[str, Any]] = {}
    try:
        for rtag in res_list:
            w, h, sc = RES_PRESETS[rtag]
            ring_n = 8 if w >= 3840 else 16
            ring = _make_synth_pool(w, h, n=ring_n)
            results[rtag] = {}
            print(f"\n=== {rtag} ({w}x{h}, scale={sc}, ring={ring_n}) ===", flush=True)

            for m in models:
                wp = wdir / WEIGHT_FILE[m]
                if not wp.is_file():
                    results[rtag][m] = {"status": "missing", "reason": f"missing {wp.name}"}
                    continue

                per_backend_rounds: dict[str, list[dict[str, Any]]] = {b: [] for b in backends}
                for r_idx in range(args.rounds):
                    if r_idx > 0:
                        _cool_between_rounds(args.cool_s, args.cool_to_temp, sampler)
                    print(f"  [{rtag} {m}] Round {r_idx + 1}/{args.rounds} ...", flush=True)
                    for b in backends:
                        ok_b, why_b = avail[b]
                        if not ok_b:
                            if r_idx == 0:
                                per_backend_rounds[b].append({"status": "unavailable", "reason": why_b})
                            continue
                        if per_backend_rounds[b] and per_backend_rounds[b][0].get("status") == "unsupported":
                            continue
                        try:
                            if b == "neon_f16":
                                r = _run_neon_round(wp, ring, sc, "fp16", "auto", args.warmup, args.min_iters, args.min_sample_s, sampler)
                            elif b == "neon_f32":
                                r = _run_neon_round(wp, ring, sc, "fp32", "off", args.warmup, args.min_iters, args.min_sample_s, sampler)
                            elif b == "tas_fp16":
                                r = _run_tas_round(wp, m, ring, sc, False, args.warmup, args.min_iters, args.min_sample_s, sampler)
                            elif b == "tas_int8":
                                r = _run_tas_round(wp, m, ring, sc, True, args.warmup, args.min_iters, args.min_sample_s, sampler)
                            elif b == "libaji_cuda":
                                r = _run_libaji_round(
                                    Path(args.libaji_dir), Path(args.libaji_src), Path(args.libaji_models_dir),
                                    Path(args.cuda_runtime), m, w, h, sc, ring_n,
                                    args.warmup, args.min_iters, args.min_sample_s, sampler,
                                )
                            else:
                                r = {"status": "unsupported", "reason": b}
                        except Exception as exc:
                            r = {"status": "error", "reason": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-800:]}
                        per_backend_rounds[b].append(r)
                        if r.get("status") == "ok":
                            tel = r.get("telemetry", {})
                            print(
                                f"    {b:12s}: seq={r['seq_gpu']['median_ms']:.3f}ms (iqr={r['seq_gpu']['iqr_ms']:.3f}) "
                                f"syn={r['synth_gpu']['median_ms']:.3f}ms clk={tel.get('avg_clk_gr_mhz')}MHz "
                                f"pwr={tel.get('avg_power_w')}W n_nvml={tel.get('n_samples')}",
                                flush=True,
                            )
                        else:
                            print(f"    {b:12s}: {r.get('status')} ({r.get('reason')})", flush=True)

                results[rtag][m] = {b: _aggregate_rounds(rlist, drop_first=(args.rounds > 1)) for b, rlist in per_backend_rounds.items()}
    finally:
        sampler.close()

    roofline_summary = _compute_roofline_summary(results, topo, roofline)
    if roofline_summary.get("models_1080p"):
        print("\n=== Hardware Roofline Summary (1080p) ===", flush=True)
        for m, rm in roofline_summary["models_1080p"].items():
            pct_s = f"{rm['pct_actual_clock_fp16_acc']:.1f}% actual-clk FP16-acc" if rm.get("pct_actual_clock_fp16_acc") is not None else "n/a"
            print(f"  {m:10s}: {rm['neon_f16_ms']:.3f} ms -> {rm['effective_tflops']:.2f} TF ({pct_s})", flush=True)

    primitive_breakdown_1080p: dict[str, Any] = {}
    if args.profile_primitives:
        from eval_v5_crossgpu import _profile_prims_v5  # noqa: E402

        print("\n=== Per-Primitive Breakdown (1080p, neon_f16) ===", flush=True)
        for m in models:
            wp = wdir / WEIGHT_FILE[m]
            if not wp.is_file():
                continue
            try:
                pd = _profile_prims_v5(wp, "auto", "fp16", coarse_mip="1")
                primitive_breakdown_1080p[m] = pd
                top3 = ", ".join(f"{k}={v['pct']:.1f}%" for k, v in list((pd.get("by_category") or {}).items())[:4])
                print(f"  {m:10s}: sum={pd.get('total_kernel_ms')} ms ({top3})", flush=True)
            except Exception as exc:
                primitive_breakdown_1080p[m] = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}

    report = {
        "schema": 1,
        "protocol": "v051_final_interleaved_ab",
        "git_head": git_head,
        "hardware": args.hardware,
        "measured_at": _iso_now(),
        "topology": topo,
        "software": software_info(),
        "roofline": roofline,
        "roofline_summary": roofline_summary,
        "primitive_breakdown_1080p": primitive_breakdown_1080p or None,
        "config": {
            "models": models,
            "resolutions": res_list,
            "backends": backends,
            "rounds": args.rounds,
            "warmup": args.warmup,
            "min_iters": args.min_iters,
            "min_sample_s": args.min_sample_s,
            "telemetry_ms": args.telemetry_ms,
            "cool_s": args.cool_s,
            "cool_to_temp": args.cool_to_temp,
        },
        "weights_sha256": weights_sha,
        "results": results,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_p = out_p.with_suffix(".md")
    md_p.write_text(_format_markdown(report), encoding="utf-8")
    print(f"\n[DONE] JSON -> {out_p}\n[DONE] MD   -> {md_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
