"""Community-protocol benchmark for libaji (AnimeJaNai-Inference) native CUDA RIFE kernels.

Follows the exact same anti-cheat discipline as bench_community.py:
- 16-frame VRAM ring buffer (high-entropy real or deterministic frames)
- 3 rounds (drops round 0 warmup), Median (IQR) & P95
- Dual timers: cudaEvent GPU ms + perf_counter Host-sync ms
- Live 250 ms pynvml telemetry (SM clock, MCLK, power, mJ/frame, temp, isothermal check)
- Transparent encode accounting:
    * sequential 1x encode + 1x synth via `aji_infer_rife_ids` (monotonic consecutive IDs i, i+1)
    * pure synth / multi-t 0x encode + 1x synth via `aji_infer_rife_ids` (same pair, t in {0.25, 0.5, 0.75})
    * stateless 2x encode + 1x synth via `aji_infer_rife` (matches libaji's release_bench.py)
- Multi-resolution sweep (480p, 720p, 1080p, 2k, 4k)
- Verifies `native kernels:` in libaji configure log (zero TensorRT fallback).
"""
from __future__ import annotations

import argparse
import ctypes as C
import datetime as _dt
import json
import os
import statistics
import sys
import time
import traceback
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
for _p in (str(REPO_ROOT), str(BENCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from bench_community import TelemetrySampler, _device_topology, _iso_now, _stats, sha256_file  # noqa: E402
from eval_pareto import _round  # noqa: E402

# Map NeoRIFE benchmark labels -> (libaji rife_model code, vs-mlrt non-padded onnx stem)
# Note: per libaji src/aji_conf.cpp aji_rife_model_name(), 4.25_heavy has no model code (4252 maps to rife_v4.25).
LIBAJI_MODELS: dict[str, tuple[int, str]] = {
    "4.7": (47, "rife_v4.7"),
    "4.8.1": (48, "rife_v4.8"),
    "4.15_lite": (4151, "rife_v4.15_lite"),
    "4.18": (418, "rife_v4.18"),
    "4.22_lite": (4221, "rife_v4.22_lite"),
    "4.25": (425, "rife_v4.25"),
    "4.26": (426, "rife_v4.26"),
    "4.26_heavy": (4262, "rife_v4.26_heavy"),
}

RESOLUTIONS = [
    ("480p", 854, 480),
    ("720p", 1280, 720),
    ("1080p", 1920, 1080),
    ("2k", 2048, 1080),
    ("4k", 3840, 2160),
]


def _make_conf(code: int, backend: str = "CUDA") -> str:
    return "\n".join([
        "[global]",
        "config_version=2",
        f"backend={backend}",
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


def _ran_native(log_text: str) -> bool:
    low = log_text.lower()
    return "native kernels: " in low and "native kernels not used" not in low


def _extract_native_desc(log_text: str) -> str:
    for line in log_text.splitlines():
        if "native kernels:" in line.lower():
            return line.strip()
    return ""


def bench_one_libaji(
    libaji_dir: Path,
    libaji_src: Path,
    model_dir: Path,
    cuda_runtime: Path,
    model_label: str,
    width: int,
    height: int,
    ring_frames: int,
    warmup: int,
    iters: int,
    sampler: TelemetrySampler,
    measure_stateless: bool = True,
    measure_switch: bool = False,
) -> dict[str, Any]:
    if model_label not in LIBAJI_MODELS:
        return {"status": "unsupported", "reason": f"libaji aji_rife_model_name has no code for {model_label}"}
    code, stem = LIBAJI_MODELS[model_label]
    onnx_path = model_dir / f"{stem}.onnx"
    if not onnx_path.is_file():
        return {"status": "unsupported", "reason": f"missing ONNX {onnx_path.name}"}

    if str(libaji_src / "sanity") not in sys.path:
        sys.path.insert(0, str(libaji_src / "sanity"))
    from temporal_workspace import Backend, Device, I, P, S, bind, check, pixels

    lib_path = libaji_dir / "libaji_cuda.so"
    if not lib_path.is_file():
        return {"status": "error", "reason": f"missing {lib_path}"}

    with ExitStack() as stack:
        dev = Device(cuda_runtime, stack)
        ins = [dev.frame(width, height, 1, stack) for _ in range(ring_frames)]
        out_f = dev.frame(width, height, 1, stack)
        for i, fr in enumerate(ins):
            dev.upload(fr, pixels(width, height, i, False))

        mem_fn = bind(dev.lib, "cudaMemGetInfo", I, C.POINTER(S), C.POINTER(S))
        free_b, total_b = S(), S()
        check(mem_fn(C.byref(free_b), C.byref(total_b)))
        init_free = free_b.value

        conf = Path(stack.enter_context(TemporaryDirectory())) / "bench.conf"
        conf.write_text(_make_conf(code, "CUDA"), encoding="utf-8")

        t_init0 = time.perf_counter()
        api = Backend(lib_path, conf, model_dir, stack, 1, Path("/bin/false"), cached_only=False)
        ow, oh = I(), I()
        rc = api.configure(api.ctx, width, height, 24000 / 1001, C.byref(ow), C.byref(oh))
        cold_init_s = time.perf_counter() - t_init0
        log_text = api.log(api.ctx).decode(errors="replace")
        if rc != 0 or (ow.value, oh.value) != (width, height):
            return {"status": "unsupported", "reason": f"configure rc={rc}: {api.error(api.ctx)!r}"}
        if not _ran_native(log_text):
            return {"status": "unsupported", "reason": f"native kernels not used: {log_text[-300:]}"}

        has_ids = api.rife_ids is not None
        ev0, ev1 = P(), P()
        ev_create = bind(dev.lib, "cudaEventCreate", I, C.POINTER(P))
        ev_destroy = bind(dev.lib, "cudaEventDestroy", I, P)
        ev_record = bind(dev.lib, "cudaEventRecord", I, P, P)
        ev_sync = bind(dev.lib, "cudaEventSynchronize", I, P)
        ev_elapsed = bind(dev.lib, "cudaEventElapsedTime", I, C.POINTER(C.c_float), P, P)
        check(ev_create(C.byref(ev0)))
        check(ev_create(C.byref(ev1)))
        stack.callback(ev_destroy, ev0)
        stack.callback(ev_destroy, ev1)

        def call_seq(k: int, t_val: float = 0.5) -> None:
            fa = C.byref(ins[k % ring_frames])
            fb = C.byref(ins[(k + 1) % ring_frames])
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
                api.ok(api.rife_ids(api.ctx, fa, 999900, fb, 999901, t_val, fo, dev.stream, 0))
            else:
                api.ok(api.rife(api.ctx, fa, fb, t_val, fo, dev.stream))

        def call_stateless(k: int) -> None:
            fa = C.byref(ins[k % ring_frames])
            fb = C.byref(ins[(k + 1) % ring_frames])
            fo = C.byref(out_f)
            api.ok(api.rife(api.ctx, fa, fb, 0.5, fo, dev.stream))

        # Warmup
        for i in range(warmup):
            call_seq(i, 0.5)
        check(dev.sync(dev.stream))

        check(mem_fn(C.byref(free_b), C.byref(total_b)))
        vram_delta_mb = (init_free - free_b.value) / (1024 * 1024)

        # Sequential (1x encode + 1x synth via aji_infer_rife_ids)
        seq_host: list[float] = []
        seq_gpu: list[float] = []
        ms_c = C.c_float()
        base = warmup + 100
        with sampler:
            for i in range(iters):
                t0 = time.perf_counter()
                check(ev_record(ev0, dev.stream))
                call_seq(base + i, 0.5)
                check(ev_record(ev1, dev.stream))
                check(ev_sync(ev1))
                seq_host.append((time.perf_counter() - t0) * 1000.0)
                check(ev_elapsed(C.byref(ms_c), ev0, ev1))
                seq_gpu.append(float(ms_c.value))
        tele = sampler.summary()

        # Pure synth / multi-t (0x encode + 1x synth via aji_infer_rife_ids with same IDs & rotating t)
        synth_host: list[float] = []
        synth_gpu: list[float] = []
        if has_ids:
            call_synth(0.5)
            check(dev.sync(dev.stream))
            t_sched = (0.25, 0.5, 0.75)
            for i in range(iters):
                tv = t_sched[i % 3]
                t0 = time.perf_counter()
                check(ev_record(ev0, dev.stream))
                call_synth(tv)
                check(ev_record(ev1, dev.stream))
                check(ev_sync(ev1))
                synth_host.append((time.perf_counter() - t0) * 1000.0)
                check(ev_elapsed(C.byref(ms_c), ev0, ev1))
                synth_gpu.append(float(ms_c.value))

        # Stateless 2x encode + 1x synth (aji_infer_rife, matching release_bench.py)
        stateless_host: list[float] = []
        stateless_gpu: list[float] = []
        if measure_stateless:
            for i in range(min(warmup, 20)):
                call_stateless(i)
            check(dev.sync(dev.stream))
            for i in range(min(iters, 150)):
                t0 = time.perf_counter()
                check(ev_record(ev0, dev.stream))
                call_stateless(2000 + i)
                check(ev_record(ev1, dev.stream))
                check(ev_sync(ev1))
                stateless_host.append((time.perf_counter() - t0) * 1000.0)
                check(ev_elapsed(C.byref(ms_c), ev0, ev1))
                stateless_gpu.append(float(ms_c.value))

        switch_ms = None
        if measure_switch:
            ow2, oh2 = I(), I()
            t_sw = time.perf_counter()
            rc2 = api.configure(api.ctx, 1280, 720, 24000 / 1001, C.byref(ow2), C.byref(oh2))
            if rc2 == 0:
                sw_a = dev.frame(1280, 720, 1, stack)
                sw_b = dev.frame(1280, 720, 1, stack)
                sw_o = dev.frame(1280, 720, 1, stack)
                api.ok(api.rife(api.ctx, C.byref(sw_a), C.byref(sw_b), 0.5, C.byref(sw_o), dev.stream))
                check(dev.sync(dev.stream))
                switch_ms = _round((time.perf_counter() - t_sw) * 1000.0, 2)

        return {
            "status": "ok",
            "cold_init_s": _round(cold_init_s, 4),
            "resize_switch_ms": switch_ms,
            "vram_delta_mb": _round(vram_delta_mb, 1),
            "native_desc": _extract_native_desc(log_text),
            "encode_mode": "1x_encode_rife_ids_seq / 0x_encode_dynamic_t / +NV12<->RGB_pad64" if has_ids else "2x_encode_stateless",
            "pad_rule": f"mod64 ({((width + 63) // 64) * 64}x{((height + 63) // 64) * 64}, NV12->RGB->RIFE->NV12)",
            "seq_host_samples": seq_host,
            "seq_gpu_samples": seq_gpu,
            "synth_host_samples": synth_host,
            "synth_gpu_samples": synth_gpu,
            "stateless_host_samples": stateless_host,
            "stateless_gpu_samples": stateless_gpu,
            "telemetry": tele,
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--libaji-dir", default="/content/libaji")
    ap.add_argument("--libaji-src", default="/content/libaji-src")
    ap.add_argument("--model-dir", default="/content/libaji_models_v2/rife")
    ap.add_argument("--cuda-runtime", default="/usr/local/cuda-13.0/targets/x86_64-linux/lib/libcudart.so.13")
    ap.add_argument("--models", default="4.7,4.8.1,4.15_lite,4.18,4.22_lite,4.25,4.25_heavy,4.26,4.26_heavy")
    ap.add_argument("--ring-frames", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--multires", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    libaji_dir = Path(args.libaji_dir)
    libaji_src = Path(args.libaji_src)
    model_dir = Path(args.model_dir)
    cuda_rt = Path(args.cuda_runtime)
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    topo = _device_topology()
    sampler = TelemetrySampler(interval_s=0.25)

    onnx_sha: dict[str, str] = {}
    for m in models:
        if m in LIBAJI_MODELS:
            p = model_dir / f"{LIBAJI_MODELS[m][1]}.onnx"
            if p.is_file():
                onnx_sha[m] = sha256_file(p)

    per_model_rounds: dict[str, list[dict[str, Any]]] = {m: [] for m in models}
    try:
        for r_idx in range(args.rounds):
            print(f"\n===== LIBAJI 1080p ROUND {r_idx + 1}/{args.rounds} =====", flush=True)
            for m in models:
                try:
                    res = bench_one_libaji(
                        libaji_dir, libaji_src, model_dir, cuda_rt,
                        m, 1920, 1080, args.ring_frames, args.warmup, args.iters,
                        sampler, measure_stateless=(r_idx == args.rounds - 1), measure_switch=(r_idx == 0),
                    )
                except Exception as exc:
                    res = {"status": "error", "reason": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-800:]}
                res["round"] = r_idx
                per_model_rounds[m].append(res)
                if res["status"] == "ok":
                    med_seq = statistics.median(res["seq_gpu_samples"])
                    med_syn = statistics.median(res["synth_gpu_samples"]) if res["synth_gpu_samples"] else None
                    med_2x = statistics.median(res["stateless_gpu_samples"]) if res["stateless_gpu_samples"] else None
                    tl = res["telemetry"]
                    print(
                        f"  [R{r_idx} {m:10s}] seq(1x-enc)={med_seq:.3f}ms synth(0x-enc)={med_syn} "
                        f"stateless(2x-enc)={med_2x} clk={tl.get('avg_clk_gr_mhz')}MHz pwr={tl.get('avg_power_w')}W",
                        flush=True,
                    )
                else:
                    print(f"  [R{r_idx} {m:10s}] {res['status']}: {res.get('reason')}", flush=True)

        summary_rows: list[dict[str, Any]] = []
        for m in models:
            rds = per_model_rounds[m]
            ok_rds = [r for r in rds if r.get("status") == "ok"]
            if not ok_rds:
                summary_rows.append({"model": m, "backend": "libaji_cuda", "status": rds[0]["status"], "reason": rds[0].get("reason")})
                continue
            scored = [r for r in ok_rds if r["round"] >= 1] if len(ok_rds) > 1 else ok_rds
            seq_h = [x for r in scored for x in r["seq_host_samples"]]
            seq_g = [x for r in scored for x in r["seq_gpu_samples"]]
            syn_h = [x for r in scored for x in r["synth_host_samples"]]
            syn_g = [x for r in scored for x in r["synth_gpu_samples"]]
            st_h = [x for r in ok_rds for x in r.get("stateless_host_samples", [])]
            st_g = [x for r in ok_rds for x in r.get("stateless_gpu_samples", [])]
            sh_st = _stats(seq_h)
            sg_st = _stats(seq_g)
            tels = [r["telemetry"] for r in scored if r.get("telemetry", {}).get("n_samples", 0) > 0]
            avg_pwr = sum(t["avg_power_w"] for t in tels) / len(tels) if tels else 0.0
            avg_clk = sum(t["avg_clk_gr_mhz"] for t in tels) / len(tels) if tels else 0.0
            avg_mclk = sum(t["avg_clk_mem_mhz"] for t in tels) / len(tels) if tels else 0.0
            max_dev = max((t["clk_gr_max_dev_mhz"] for t in tels), default=0.0)
            iso_ok = all(t.get("isothermal_valid", False) for t in tels) if tels else False
            peak_vram = max((t["peak_mem_mib"] for t in tels), default=0.0)
            max_temp = max((t["max_temp_c"] for t in tels), default=0.0)

            summary_rows.append({
                "model": m,
                "backend": "libaji_cuda",
                "status": "ok",
                "rounds_scored": len(scored),
                "cold_init_s": ok_rds[0]["cold_init_s"],
                "resize_switch_ms": ok_rds[0].get("resize_switch_ms"),
                "vram_delta_mb": ok_rds[0].get("vram_delta_mb"),
                "native_desc": ok_rds[0].get("native_desc"),
                "encode_mode": ok_rds[0]["encode_mode"],
                "pad_rule": ok_rds[0]["pad_rule"],
                "seq_host": sh_st,
                "seq_gpu": sg_st,
                "synth_host": _stats(syn_h) if syn_h else None,
                "synth_gpu": _stats(syn_g) if syn_g else None,
                "stateless_2x_host": _stats(st_h) if st_h else None,
                "stateless_2x_gpu": _stats(st_g) if st_g else None,
                "energy_mj_per_frame": _round(avg_pwr * sh_st["median_ms"], 2),
                "telemetry": {
                    "avg_clk_gr_mhz": _round(avg_clk, 1),
                    "clk_gr_max_dev_mhz": _round(max_dev, 1),
                    "avg_clk_mem_mhz": _round(avg_mclk, 1),
                    "avg_power_w": _round(avg_pwr, 2),
                    "max_temp_c": _round(max_temp, 1),
                    "peak_mem_mib": _round(peak_vram, 1),
                    "isothermal_valid": iso_ok,
                },
            })

        multires_rows: dict[str, dict[str, Any]] = {}
        if args.multires:
            print("\n===== LIBAJI MULTI-RES SWEEP =====", flush=True)
            for m in models:
                if m not in LIBAJI_MODELS or not (model_dir / f"{LIBAJI_MODELS[m][1]}.onnx").is_file():
                    continue
                multires_rows[m] = {}
                for rname, rw, rh in RESOLUTIONS:
                    try:
                        res = bench_one_libaji(
                            libaji_dir, libaji_src, model_dir, cuda_rt,
                            m, rw, rh, min(args.ring_frames, 8), 20, 80,
                            sampler, measure_stateless=False, measure_switch=False,
                        )
                    except Exception as exc:
                        res = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}
                    if res["status"] == "ok":
                        multires_rows[m][rname] = {
                            "status": "ok",
                            "seq_gpu_ms": _round(statistics.median(res["seq_gpu_samples"]), 3),
                            "seq_host_ms": _round(statistics.median(res["seq_host_samples"]), 3),
                            "synth_gpu_ms": _round(statistics.median(res["synth_gpu_samples"]), 3) if res["synth_gpu_samples"] else None,
                            "vram_delta_mb": res.get("vram_delta_mb"),
                        }
                        print(f"  [multires {m:10s} {rname:6s}] seq_gpu={multires_rows[m][rname]['seq_gpu_ms']}ms synth={multires_rows[m][rname]['synth_gpu_ms']}ms", flush=True)
                    else:
                        multires_rows[m][rname] = {"status": res["status"], "reason": res.get("reason")}
                        print(f"  [multires {m:10s} {rname:6s}] {res['status']}: {res.get('reason')}", flush=True)
    finally:
        sampler.close()

    report = {
        "schema": 1,
        "protocol": "community_hardcore_v1",
        "backend": "libaji_cuda_v0.35.1",
        "measured_at": _iso_now(),
        "topology": topo,
        "onnx_sha256": onnx_sha,
        "config": {
            "width": 1920,
            "height": 1080,
            "ring_frames": args.ring_frames,
            "rounds": args.rounds,
            "warmup": args.warmup,
            "iters": args.iters,
        },
        "summary_rows": summary_rows,
        "multires": multires_rows,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] libaji report -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
