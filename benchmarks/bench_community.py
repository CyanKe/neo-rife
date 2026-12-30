"""Community-grade reproducible VFI benchmark suite (Doom9 / Enhance Everything! / AnimeJaNai protocol).

Implements strict, anti-cheat benchmarking standards for NeoRIFE (CudaFusedBackend v3 f16/f32 &
CudaTrtBackend) against TAS 3.2 -kernel (FP16 / INT8) and PyTorch FP16:

1. Dual-Track Thermal & Telemetry Discipline (Track A isothermal locked-clock / cloud-isothermal
   fallback; Track B default full-boost steady-state), polling NVML (zero-spawn overhead) or
   nvidia-smi at 250 ms for SM clock, MCLK, power (W), temp (C), VRAM, and throttle bitmask.
2. Strict A/B/A/B 3-round interleaved execution across backends with inter-round cooldown;
   drops round 0 (warmup round) and reports Median (IQR) and P95 plus avg clock, power & mJ/frame.
3. Anti-L2-cheat VRAM ring buffer (>= 16 real/high-entropy frames, ~200+ MB resident on GPU),
   explicit weight SHA-256 table, transparent encode accounting (sequential 1x-enc+1x-synth vs
   multi-t dynamic t in {0.25, 0.5, 0.75} 0x-enc+1x-synth vs stateless 2x-enc), internal padded
   dimensions, cold-init & resolution-switch latency, and dual timers (cudaEvent GPU ms +
   perf_counter host-sync ms).
4. Optional Mode-2 real video pipeline throughput benchmark (>=1000 frames decode -> VFI -> null).
5. Exports complete JSON + ready-to-post community Markdown report.

Usage examples:
    python benchmarks/bench_community.py --track B --models 4.15_lite,4.18,4.25,4.26,4.26_heavy
    python benchmarks/bench_community.py --track A --lock-clock 2100 --video clip_1080p.mp4
    python benchmarks/bench_community.py --track B --e2e-video clip_1080p24_1200f.mp4 --out results/community_l4.json
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import inspect
import json
import os
import platform
import statistics
import subprocess
import sys
import threading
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

from eval_pareto import LABELS, WEIGHT_FILE, _round, software_info  # noqa: E402
from neo_rife.spec import compute_pad_dims, compute_work_dims, spec_for  # noqa: E402

ALL_BACKENDS = ["neo_rife_f16", "neo_rife_f32", "tas_fp16", "tas_int8", "neo_rife_trt", "torch_fp16"]
DEFAULT_CORE_MODELS = ["4.7", "4.8.1", "4.15_lite", "4.18", "4.22_lite", "4.25", "4.25_heavy", "4.26", "4.26_heavy"]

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

# NVML throttle bitmasks (nvmlClocksThrottleReason*)
_THROTTLE_SW_POWER_CAP = 0x00000004
_THROTTLE_HW_SLOWDOWN = 0x00000008
_THROTTLE_SW_THERMAL = 0x00000020
_THROTTLE_HW_THERMAL = 0x00000040
_THROTTLE_HW_POWER_BRAKE = 0x00000080


def _iso_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- Telemetry (NVML first, nvidia-smi fallback)
class TelemetrySampler:
    """250 ms telemetry sampler (SM clock, MCLK, power, temp, VRAM, throttle bitmask).

    Prefers pynvml (in-process C call, zero subprocess / WDDM jitter); falls back to nvidia-smi.
    """

    def __init__(self, interval_s: float = 0.25, gpu_index: int = 0):
        self.interval_s = interval_s
        self.gpu_index = gpu_index
        self.samples: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen | None = None
        self._nvml = None
        self._handle = None
        self.backend = "nvidia-smi"
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
            self._nvml = pynvml
            self.backend = "pynvml"
        except Exception:
            self._nvml = None
            self._handle = None

    def query_once(self) -> dict[str, Any]:
        if self._nvml is not None and self._handle is not None:
            nv = self._nvml
            h = self._handle
            clk_gr = float(nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_GRAPHICS))
            clk_mem = float(nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM))
            power_w = float(nv.nvmlDeviceGetPowerUsage(h)) / 1000.0
            temp_c = float(nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU))
            mem_mib = float(nv.nvmlDeviceGetMemoryInfo(h).used) / (1024.0 * 1024.0)
            try:
                th = int(nv.nvmlDeviceGetCurrentClocksThrottleReasons(h))
            except Exception:
                th = 0
            return {
                "t": time.perf_counter(),
                "clk_gr_mhz": clk_gr,
                "clk_mem_mhz": clk_mem,
                "power_w": power_w,
                "temp_c": temp_c,
                "mem_used_mib": mem_mib,
                "throttle_mask": th,
            }

        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={self.gpu_index}",
                "--query-gpu=clocks.gr,clocks.mem,power.draw,temperature.gpu,memory.used,clocks_throttle_reasons.active",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip().splitlines()[0]
        vals = [x.strip() for x in out.split(",")]
        th_raw = vals[5]
        try:
            th = int(th_raw, 16) if th_raw.lower().startswith("0x") else int(th_raw)
        except Exception:
            th = 0
        return {
            "t": time.perf_counter(),
            "clk_gr_mhz": float(vals[0]),
            "clk_mem_mhz": float(vals[1]),
            "power_w": float(vals[2]),
            "temp_c": float(vals[3]),
            "mem_used_mib": float(vals[4]),
            "throttle_mask": th,
        }

    def __enter__(self) -> "TelemetrySampler":
        self.samples.clear()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        if self._nvml is not None:
            while not self._stop.is_set():
                t0 = time.perf_counter()
                try:
                    self.samples.append(self.query_once())
                except Exception:
                    pass
                rem = self.interval_s - (time.perf_counter() - t0)
                if rem > 0:
                    self._stop.wait(rem)
            return

        # Single persistent nvidia-smi -lms process (zero per-sample CreateProcess / WDDM jitter)
        ms_int = max(100, int(round(self.interval_s * 1000.0)))
        proc = None
        try:
            proc = subprocess.Popen(
                [
                    "nvidia-smi",
                    f"--id={self.gpu_index}",
                    "--query-gpu=clocks.gr,clocks.mem,power.draw,temperature.gpu,memory.used,clocks_throttle_reasons.active",
                    "--format=csv,noheader,nounits",
                    "-lms", str(ms_int),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
            self._proc = proc
            assert proc.stdout is not None
            for line in proc.stdout:
                if self._stop.is_set():
                    break
                vals = [x.strip() for x in line.strip().split(",")]
                if len(vals) < 6:
                    continue
                try:
                    th_raw = vals[5]
                    th = int(th_raw, 16) if th_raw.lower().startswith("0x") else int(th_raw)
                    self.samples.append({
                        "t": time.perf_counter(),
                        "clk_gr_mhz": float(vals[0]),
                        "clk_mem_mhz": float(vals[1]),
                        "power_w": float(vals[2]),
                        "temp_c": float(vals[3]),
                        "mem_used_mib": float(vals[4]),
                        "throttle_mask": th,
                    })
                except Exception:
                    pass
        finally:
            self._proc = None
            if proc is not None:
                try:
                    proc.terminate()
                    proc.wait(timeout=2.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass

    def __exit__(self, *args: Any) -> None:
        self._stop.set()
        if self._proc is not None:
            try:
                self._proc.terminate()
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def close(self) -> None:
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml = None

    def summary(self) -> dict[str, Any]:
        if not self.samples:
            return {"n_samples": 0, "isothermal_valid": False}
        # Trim boundary samples when enough samples exist
        s = self.samples[1:-1] if len(self.samples) >= 5 else self.samples
        gr = [x["clk_gr_mhz"] for x in s]
        mc = [x["clk_mem_mhz"] for x in s]
        pw = [x["power_w"] for x in s]
        tp = [x["temp_c"] for x in s]
        mm = [x["mem_used_mib"] for x in s]
        th = [x["throttle_mask"] for x in s]

        med_gr = statistics.median(gr)
        max_dev_gr = max(abs(x - med_gr) for x in gr)
        mclk_stable = (max(mc) - min(mc)) <= 1.0
        any_sw_power_cap = any(m & _THROTTLE_SW_POWER_CAP for m in th)
        any_hw_thermal = any(m & _THROTTLE_HW_THERMAL for m in th)
        any_sw_thermal = any(m & _THROTTLE_SW_THERMAL for m in th)
        any_hw_slow = any(m & (_THROTTLE_HW_SLOWDOWN | _THROTTLE_HW_POWER_BRAKE) for m in th)
        valid = (not any_sw_power_cap) and (not any_hw_thermal) and (max_dev_gr <= 30.0) and mclk_stable
        return {
            "telemetry_backend": self.backend,
            "n_samples": len(s),
            "avg_clk_gr_mhz": _round(sum(gr) / len(gr), 1),
            "median_clk_gr_mhz": _round(med_gr, 1),
            "clk_gr_max_dev_mhz": _round(max_dev_gr, 1),
            "avg_clk_mem_mhz": _round(sum(mc) / len(mc), 1),
            "mclk_stable": bool(mclk_stable),
            "avg_power_w": _round(sum(pw) / len(pw), 2),
            "max_power_w": _round(max(pw), 2),
            "avg_temp_c": _round(sum(tp) / len(tp), 1),
            "max_temp_c": _round(max(tp), 1),
            "peak_mem_mib": _round(max(mm), 1),
            "throttle_sw_power_cap": bool(any_sw_power_cap),
            "throttle_hw_thermal": bool(any_hw_thermal),
            "throttle_sw_thermal": bool(any_sw_thermal),
            "throttle_hw_slowdown": bool(any_hw_slow),
            "isothermal_valid": bool(valid),
        }


def try_lock_clocks(mhz: int | None, gpu_index: int = 0) -> dict[str, Any]:
    if not mhz or mhz <= 0:
        return {"requested": False, "locked": False, "mode": "track_b_default_boost"}
    cp = subprocess.run(
        ["nvidia-smi", f"-i", str(gpu_index), "-lgc", f"{mhz},{mhz}"],
        capture_output=True, text=True,
    )
    if cp.returncode == 0:
        return {"requested": True, "locked": True, "mhz": mhz, "mode": "track_a_locked_clock"}
    return {
        "requested": True,
        "locked": False,
        "mhz": mhz,
        "mode": "cloud_isothermal_fallback",
        "reason": (cp.stderr or cp.stdout).strip()[:200],
    }


def unlock_clocks(gpu_index: int = 0) -> None:
    subprocess.run(["nvidia-smi", "-i", str(gpu_index), "-rgc"], capture_output=True, text=True)


def wait_cooldown(sampler: TelemetrySampler, target_c: float, timeout_s: float = 90.0) -> dict[str, Any]:
    if target_c <= 0:
        return {"waited_s": 0.0, "temp_c": None}
    t0 = time.perf_counter()
    last_t = None
    while time.perf_counter() - t0 < timeout_s:
        try:
            last_t = sampler.query_once()["temp_c"]
            if last_t <= target_c + 1.0:
                break
        except Exception:
            break
        time.sleep(1.0)
    return {"waited_s": _round(time.perf_counter() - t0, 1), "temp_c": last_t}


# --------------------------------------------------------------------------- GPU Ring Buffer & Helpers
def _device_topology() -> dict[str, Any]:
    driver = ""
    try:
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True, timeout=10,
        ).strip().splitlines()[0].strip()
    except Exception:
        pass
    try:
        from cuda.bindings import runtime as rt

        err, props = rt.cudaGetDeviceProperties(0)
        assert int(err) == 0, f"cudaGetDeviceProperties failed: {err}"
        name = props.name.decode("utf-8", errors="replace").strip("\x00") if isinstance(props.name, (bytes, bytearray)) else str(props.name)
        sm_maj, sm_min = int(props.major), int(props.minor)
        sm_cnt = int(props.multiProcessorCount)
        l2_b = int(props.l2CacheSize)
        vram_mib = int(round(int(props.totalGlobalMem) / (1024 * 1024)))
    except Exception:
        import torch

        props = torch.cuda.get_device_properties(0)
        name = str(props.name)
        sm_maj, sm_min = int(props.major), int(props.minor)
        sm_cnt = int(props.multi_processor_count)
        l2_b = int(getattr(props, "L2_cache_size", 0))
        vram_mib = int(round(int(props.total_memory) / (1024 * 1024)))
    return {
        "name": name,
        "sm_major": sm_maj,
        "sm_minor": sm_min,
        "sm_arch": sm_maj * 10 + sm_min,
        "sm_count": sm_cnt,
        "l2_cache_bytes": l2_b,
        "total_global_mem_mib": vram_mib,
        "driver": driver,
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
    }


def load_ring_frames(w: int, h: int, n_frames: int, video_path: str | None) -> tuple[list[np.ndarray], str]:
    """Load >=16 distinct RGB uint8 frames (from real video if given, else deterministic high-entropy frames)."""
    if video_path and Path(video_path).is_file():
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video_path),
            "-vf", f"scale={w}:{h}", "-frames:v", str(n_frames),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]
        raw = subprocess.check_output(cmd)
        fbytes = w * h * 3
        frames = [
            np.ascontiguousarray(np.frombuffer(raw[i * fbytes : (i + 1) * fbytes], dtype=np.uint8).reshape(h, w, 3).copy())
            for i in range(min(n_frames, len(raw) // fbytes))
        ]
        if len(frames) >= n_frames:
            return frames, f"video:{Path(video_path).name}"

    rng = np.random.default_rng(20261229)
    y = np.linspace(0.0, 2.0 * np.pi, h, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 2.0 * np.pi, w, dtype=np.float32)[None, :]
    frames = []
    for i in range(n_frames):
        ph = float(i) * 0.23
        r = np.sin(5.0 * x + ph) * 55.0 + np.cos(3.0 * y - ph) * 45.0 + 128.0
        g = np.cos(4.0 * x - 2.5 * y + ph * 1.1) * 60.0 + 128.0
        b = np.sin(6.0 * (x + y) - ph * 1.4) * 50.0 + 128.0
        noise = rng.integers(-12, 13, size=(h, w, 3), dtype=np.int16)
        fr = np.clip(np.stack([r, g, b], axis=-1).astype(np.int16) + noise, 0, 255).astype(np.uint8)
        frames.append(np.ascontiguousarray(fr))
    return frames, f"synthetic_high_entropy_ring_{n_frames}f"


class _CudaRgbBuf:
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


def _stats(samples: list[float]) -> dict[str, Any]:
    s = sorted(samples)
    n = len(s)
    med = statistics.median(s)
    q25 = s[int(0.25 * (n - 1))]
    q75 = s[int(0.75 * (n - 1))]
    p95 = s[min(n - 1, int(0.95 * n))]
    return {
        "n": n,
        "median_ms": _round(med, 3),
        "iqr_ms": _round(q75 - q25, 3),
        "p95_ms": _round(p95, 3),
        "mean_ms": _round(sum(s) / n, 3),
        "min_ms": _round(s[0], 3),
    }


def _load_tas_sd(path: Path):
    import torch

    if path.suffix.lower() == ".safetensors":
        from neo_rife.weights import load_safetensors_state_dict

        return {k: torch.from_numpy(np.array(v, copy=True)) for k, v in load_safetensors_state_dict(path).items()}
    sd = torch.load(str(path), map_location="cpu", weights_only=True)
    return {
        (k[7:] if k.startswith("module.") else k): v
        for k, v in sd.items()
        if not (k[7:] if k.startswith("module.") else k).startswith(("teacher.", "caltime."))
    }


# --------------------------------------------------------------------------- Backend Runners (Single Round)
def run_one_round_neorife(
    backend_id: str,
    weight_path: Path,
    model: str,
    ring_frames: list[np.ndarray],
    scale: float,
    trt_cache: Path,
    warmup: int,
    iters: int,
    sampler: TelemetrySampler,
    measure_switch: bool = False,
) -> dict[str, Any]:
    from cuda.bindings import runtime as rt
    from neo_rife import NeoRife

    h, w, _ = ring_frames[0].shape
    be_arg = "cuda_trt" if backend_id == "neo_rife_trt" else "cuda_fused"
    acc_arg = "fp32" if backend_id == "neo_rife_f32" else ("fp16" if backend_id == "neo_rife_f16" else None)

    t_init0 = time.perf_counter()
    kw: dict[str, Any] = {"backend": be_arg, "scale": scale}
    if be_arg == "cuda_trt":
        kw["cache_dir"] = trt_cache
    if acc_arg is not None:
        kw["acc_mode"] = acc_arg
    rife = NeoRife(weight_path, **kw)
    cold_init_s = time.perf_counter() - t_init0

    spec = rife._backend.spec
    w_pad, h_pad = compute_pad_dims(w, h, spec.modulo)
    w_f, h_f = compute_work_dims(w, h, scale, spec)

    dev_in = [_CudaRgbBuf(rt, f) for f in ring_frames]
    dev_out = _CudaRgbBuf(rt, np.zeros((h, w, 3), dtype=np.uint8))
    n = len(dev_in)
    t_schedule = (0.25, 0.5, 0.75)

    try:
        # Warmup sequential (triggers graph capture + warms clocks)
        rife.invalidate_cache()
        for i in range(warmup):
            rife.interpolate_pair(dev_in[i % n], dev_in[(i + 1) % n], 0.5, out=dev_out, cache_keys=(i, i + 1))
        rt.cudaDeviceSynchronize()

        # Sequential (1x encode + 1x synth) with dual timers (cudaEvent + perf_counter) & live telemetry
        seq_host_ms: list[float] = []
        seq_gpu_ms: list[float] = []
        _, ev0 = rt.cudaEventCreate()
        _, ev1 = rt.cudaEventCreate()
        stream = int(getattr(rife._backend, "_default_stream", 0))
        assert stream != 0, "Expected non-zero backend _default_stream"

        with sampler:
            base = warmup + 100
            for i in range(iters):
                k = base + i
                t0 = time.perf_counter()
                rt.cudaEventRecord(ev0, stream)
                rife.interpolate_pair(dev_in[k % n], dev_in[(k + 1) % n], 0.5, out=dev_out, cache_keys=(k, k + 1))
                rt.cudaEventRecord(ev1, stream)
                rt.cudaStreamSynchronize(stream)
                seq_host_ms.append((time.perf_counter() - t0) * 1000.0)
                _, gms = rt.cudaEventElapsedTime(ev0, ev1)
                seq_gpu_ms.append(float(gms))
        tele_seq = sampler.summary()

        # Pure synth / multi-t (0x encode + 1x synth, rotating t in {0.25, 0.5, 0.75} -> proves no hidden flow cache)
        rife.interpolate_pair(dev_in[0], dev_in[1], 0.5, out=dev_out, cache_keys=(999900, 999901))
        rt.cudaStreamSynchronize(stream)
        synth_host_ms: list[float] = []
        synth_gpu_ms: list[float] = []
        for i in range(iters):
            tv = t_schedule[i % len(t_schedule)]
            t0 = time.perf_counter()
            rt.cudaEventRecord(ev0, stream)
            rife.interpolate_pair(dev_in[0], dev_in[1], tv, out=dev_out, cache_keys=(999900, 999901))
            rt.cudaEventRecord(ev1, stream)
            rt.cudaStreamSynchronize(stream)
            synth_host_ms.append((time.perf_counter() - t0) * 1000.0)
            _, gms = rt.cudaEventElapsedTime(ev0, ev1)
            synth_gpu_ms.append(float(gms))

        rt.cudaEventDestroy(ev0)
        rt.cudaEventDestroy(ev1)

        switch_ms = None
        if measure_switch:
            # Dynamic resolution switch latency: current -> 1280x720 -> current
            sw_a = np.zeros((720, 1280, 3), dtype=np.uint8)
            sw_b = np.full((720, 1280, 3), 128, dtype=np.uint8)
            t_sw = time.perf_counter()
            _ = rife.interpolate_pair(sw_a, sw_b, 0.5)
            rt.cudaDeviceSynchronize()
            switch_ms = _round((time.perf_counter() - t_sw) * 1000.0, 2)

        return {
            "status": "ok",
            "cold_init_s": _round(cold_init_s, 4),
            "resize_switch_ms": switch_ms,
            "encode_mode": "1x_encode_cached_seq / 0x_encode_dynamic_t_synth",
            "pad_rule": f"mod{spec.modulo} replicate ({w_pad}x{h_pad}, work={w_f}x{h_f})",
            "seq_host_samples": seq_host_ms,
            "seq_gpu_samples": seq_gpu_ms,
            "synth_host_samples": synth_host_ms,
            "synth_gpu_samples": synth_gpu_ms,
            "telemetry": tele_seq,
        }
    finally:
        for b in dev_in:
            b.close()
        dev_out.close()
        rife.close()


def run_one_round_tas(
    backend_id: str,
    weight_path: Path,
    model: str,
    ring_frames: list[np.ndarray],
    scale: float,
    warmup: int,
    iters: int,
    sampler: TelemetrySampler,
    measure_switch: bool = False,
) -> dict[str, Any]:
    import torch
    import tas_kernels.rife as tr

    variant = TAS_VARIANTS.get(model)
    supported = tuple(getattr(tr, "SUPPORTED", ()) or ())
    if variant is None or (supported and variant not in supported):
        return {"status": "unsupported", "reason": f"tas_kernels does not support {model}"}

    sig = inspect.signature(tr.RifeModel.__init__)
    use_int8 = backend_id == "tas_int8"
    if use_int8 and "int8" not in sig.parameters and "quant" not in sig.parameters:
        return {"status": "unsupported", "reason": "installed tas_kernels RifeModel has no INT8 mode parameter"}
    if abs(scale - 1.0) > 1e-6 and "scale" not in sig.parameters:
        return {"status": "unsupported", "reason": f"tas_kernels RifeModel lacks scale={scale} parameter"}

    h, w, _ = ring_frames[0].shape
    t_init0 = time.perf_counter()
    sd = _load_tas_sd(weight_path)
    kw: dict[str, Any] = {"half": True, "variant": variant}
    if abs(scale - 1.0) > 1e-6 and "scale" in sig.parameters:
        kw["scale"] = scale
    if use_int8:
        if "int8" in sig.parameters:
            kw["int8"] = True
        elif "quant" in sig.parameters:
            kw["quant"] = "int8"
    m_obj = tr.RifeModel(sd, h, w, **kw)
    cold_init_s = time.perf_counter() - t_init0
    del sd
    torch.cuda.empty_cache()

    dtype = m_obj.dtype
    pool_t = [
        torch.from_numpy(np.ascontiguousarray(f)).to("cuda").permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(dtype).contiguous()
        for f in ring_frames
    ]
    out_buf = torch.empty((1, 3, h, w), device="cuda", dtype=dtype)
    n = len(pool_t)
    t_schedule = (0.25, 0.5, 0.75)

    try:
        with torch.inference_mode():
            m_obj.reset(pool_t[0])
            for i in range(1, warmup + 1):
                m_obj.pair(pool_t[i % n])
                m_obj.flow(0.5, out=out_buf)
            torch.cuda.synchronize()

            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            seq_host_ms: list[float] = []
            seq_gpu_ms: list[float] = []
            with sampler:
                g = 1 + warmup
                for _ in range(iters):
                    fr = pool_t[g % n]
                    t0 = time.perf_counter()
                    ev0.record()
                    m_obj.pair(fr)
                    m_obj.flow(0.5, out=out_buf)
                    ev1.record()
                    torch.cuda.synchronize()
                    seq_host_ms.append((time.perf_counter() - t0) * 1000.0)
                    seq_gpu_ms.append(float(ev0.elapsed_time(ev1)))
                    g += 1
            tele_seq = sampler.summary()

            synth_host_ms: list[float] = []
            synth_gpu_ms: list[float] = []
            for i in range(iters):
                tv = t_schedule[i % len(t_schedule)]
                t0 = time.perf_counter()
                ev0.record()
                m_obj.flow(tv, out=out_buf)
                ev1.record()
                torch.cuda.synchronize()
                synth_host_ms.append((time.perf_counter() - t0) * 1000.0)
                synth_gpu_ms.append(float(ev0.elapsed_time(ev1)))

        return {
            "status": "ok",
            "cold_init_s": _round(cold_init_s, 4),
            "resize_switch_ms": None,
            "encode_mode": "1x_encode_pair+flow / 0x_encode_dynamic_t_flow",
            "pad_rule": f"TAS internal ({w}x{h} fixed at init)",
            "seq_host_samples": seq_host_ms,
            "seq_gpu_samples": seq_gpu_ms,
            "synth_host_samples": synth_host_ms,
            "synth_gpu_samples": synth_gpu_ms,
            "telemetry": tele_seq,
        }
    finally:
        del m_obj, pool_t, out_buf
        torch.cuda.empty_cache()


def run_one_round_torch(
    weight_path: Path,
    ring_frames: list[np.ndarray],
    scale: float,
    warmup: int,
    iters: int,
    sampler: TelemetrySampler,
) -> dict[str, Any]:
    import torch
    from torch_rife_backend import TorchRife

    h, w, _ = ring_frames[0].shape
    pad_u = max(128, int(round(128.0 / float(scale))))
    pw = ((w - 1) // pad_u + 1) * pad_u
    ph = ((h - 1) // pad_u + 1) * pad_u

    t_init0 = time.perf_counter()
    tr = TorchRife(weight_path, device="cuda", dtype=torch.float16)
    cold_init_s = time.perf_counter() - t_init0

    pool_t = [
        torch.from_numpy(np.ascontiguousarray(f)).to("cuda").permute(2, 0, 1).unsqueeze(0).float().div_(255.0).half()
        for f in ring_frames
    ]
    n = len(pool_t)
    try:
        with torch.inference_mode():
            for i in range(warmup):
                _ = tr.interpolate(pool_t[i % n], pool_t[(i + 1) % n], 0.5, scale=scale)
            torch.cuda.synchronize()
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            seq_host_ms: list[float] = []
            seq_gpu_ms: list[float] = []
            with sampler:
                for i in range(iters):
                    t0 = time.perf_counter()
                    ev0.record()
                    _ = tr.interpolate(pool_t[i % n], pool_t[(i + 1) % n], 0.5, scale=scale)
                    ev1.record()
                    torch.cuda.synchronize()
                    seq_host_ms.append((time.perf_counter() - t0) * 1000.0)
                    seq_gpu_ms.append(float(ev0.elapsed_time(ev1)))
            tele_seq = sampler.summary()

        return {
            "status": "ok",
            "cold_init_s": _round(cold_init_s, 4),
            "resize_switch_ms": None,
            "encode_mode": "2x_encode_stateless (unmodified Practical-RIFE FP16)",
            "pad_rule": f"mod{pad_u} zero ({pw}x{ph})",
            "seq_host_samples": seq_host_ms,
            "seq_gpu_samples": seq_gpu_ms,
            "synth_host_samples": None,
            "synth_gpu_samples": None,
            "telemetry": tele_seq,
        }
    finally:
        del tr, pool_t
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- Mode 2: Real E2E Video Pipeline
def run_e2e_video_pipeline(video_path: Path, weight_path: Path, backend_id: str, max_frames: int = 1000) -> dict[str, Any]:
    """Mode-2 real video pipeline: FFmpeg decode -> VFI 2x -> Null Sink wall-clock throughput."""
    from neo_rife import NeoRife

    probe = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "json", str(video_path)],
            text=True,
        )
    )
    w = int(probe["streams"][0]["width"])
    h = int(probe["streams"][0]["height"])
    fbytes = w * h * 3

    be_arg = "cuda_trt" if backend_id == "neo_rife_trt" else "cuda_fused"
    acc_arg = "fp32" if backend_id == "neo_rife_f32" else "fp16"
    rife = NeoRife(weight_path, backend=be_arg, scale="auto", acc_mode=acc_arg if be_arg == "cuda_fused" else None)

    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video_path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    t0 = time.perf_counter()
    n_in = 0
    n_out = 0
    prev = None
    try:
        while n_in < max_frames:
            buf = proc.stdout.read(fbytes)
            if len(buf) < fbytes:
                break
            cur = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)
            if prev is not None:
                _ = rife.interpolate_pair(prev, cur, 0.5, cache_keys=(n_in - 1, n_in))
                n_out += 2
            prev = cur
            n_in += 1
    finally:
        proc.stdout.close()
        proc.terminate()
        proc.wait()
        rife.close()
    wall_s = time.perf_counter() - t0
    return {
        "video": video_path.name,
        "resolution": f"{w}x{h}",
        "input_frames": n_in,
        "output_frames_2x": n_out,
        "wall_s": _round(wall_s, 2),
        "input_fps": _round(n_in / max(wall_s, 1e-6), 2),
        "output_fps": _round(n_out / max(wall_s, 1e-6), 2),
    }


# --------------------------------------------------------------------------- Markdown Report Generator
def render_markdown(report: dict[str, Any]) -> str:
    topo = report["topology"]
    cfg = report["config"]
    lines = [
        f"# NeoRIFE Community Benchmark Report ({topo['name']} · sm_{topo['sm_arch']})",
        "",
        f"- **Date (UTC)**: `{report['measured_at']}`",
        f"- **GPU**: `{topo['name']}` (`sm_{topo['sm_arch']}`, `{topo['sm_count']} SMs`, L2 `{topo['l2_cache_bytes']//1024} KiB`, VRAM `{topo['total_global_mem_mib']} MiB`, Driver `{topo['driver']}`)",
        f"- **Track / Clock Policy**: Track `{cfg['track']}` (`{report['clock_lock']['mode']}`)",
        f"- **Resolution & Scale**: `{cfg['width']}x{cfg['height']}` (`scale={cfg['scale']}`), Ring Buffer: `{cfg['ring_frames']} frames` (`{report['ring_source']}`)",
        f"- **Protocol**: `{cfg['rounds']}` interleaved A/B/A/B rounds (round 0 dropped), `{cfg['warmup']}` warmup + `{cfg['iters']}` timed samples/round, dual timers (`cudaEvent` GPU + `perf_counter` Host-sync), `250 ms` NVML telemetry.",
        "",
        "## Weight Integrity (SHA-256)",
        "| Model | File | SHA-256 (prefix 16) |",
        "|---|---|---|",
    ]
    for m, info in report["weights_sha256"].items():
        lines.append(f"| `{m}` | `{info['file']}` | `{info['sha256'][:16]}` |")

    lines += [
        "",
        "## Table 1: Sequential 2× Playback Latency (Median [IQR] / P95, Telemetry & Energy)",
        "| Model | Backend | Encode Mode | Seq Host ms (Med [IQR] / P95) | Seq GPU ms (Med) | Synth Dynamic-t ms (Med) | Cold Init (s) | Avg Clock (MHz) | Power (W) | Energy (mJ/f) | Isothermal |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for row in report["summary_rows"]:
        if row["status"] != "ok":
            lines.append(f"| `{row['model']}` | `{row['backend']}` | — | `N/A` ({row.get('reason','')[:36]}) | — | — | — | — | — | — | — |")
            continue
        sh = row["seq_host"]
        sg = row["seq_gpu"]
        sy = row.get("synth_host")
        sy_str = f"{sy['median_ms']:.3f}" if sy else "N/A (2x enc)"
        tl = row["telemetry"]
        ok_sym = "PASS" if tl.get("isothermal_valid") else "WARN"
        lines.append(
            f"| `{row['model']}` | `{row['backend']}` | `{row['encode_mode'].split('/')[0].strip()}` | "
            f"**{sh['median_ms']:.3f}** [{sh['iqr_ms']:.3f}] / {sh['p95_ms']:.3f} | {sg['median_ms']:.3f} | "
            f"{sy_str} | {row['cold_init_s']:.3f} | {tl.get('avg_clk_gr_mhz', 0):.0f} (±{tl.get('clk_gr_max_dev_mhz', 0):.0f}) | "
            f"{tl.get('avg_power_w', 0):.1f} | {row.get('energy_mj_per_frame', 0):.1f} | {ok_sym} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--track", choices=("A", "B"), default="B")
    ap.add_argument("--lock-clock", type=int, default=0, help="Track A target SM clock MHz (0 = cloud isothermal fallback)")
    ap.add_argument("--models", default=",".join(DEFAULT_CORE_MODELS))
    ap.add_argument("--backends", default=",".join(ALL_BACKENDS))
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--ring-frames", type=int, default=16, help=">=16 frames in VRAM ring buffer (anti-L2-cheat)")
    ap.add_argument("--video", default="", help="Optional real video to populate the VRAM ring buffer")
    ap.add_argument("--e2e-video", default="", help="Optional >=1000f video for Mode-2 real decode->VFI->null pipeline")
    ap.add_argument("--rounds", type=int, default=3, help="Interleaved A/B/A/B rounds (round 0 dropped)")
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--cool-to-temp", type=float, default=0.0, help="Optional inter-round cooldown target C (e.g., 50)")
    ap.add_argument("--weights-dir", default=str(REPO_ROOT / "weights"))
    ap.add_argument("--trt-cache", default=str(REPO_ROOT / "benchmarks" / "_work" / "trt_cache"))
    ap.add_argument("--out", default=str(REPO_ROOT / "benchmarks" / "results" / "community_bench.json"))
    args = ap.parse_args()

    if args.ring_frames < 16:
        raise SystemExit("Protocol violation: --ring-frames must be >= 16 to prevent L2 cache residency cheating.")

    models = list(LABELS) if args.models == "all" else [m.strip() for m in args.models.split(",") if m.strip()]
    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    weights_dir = Path(args.weights_dir)
    trt_cache = Path(args.trt_cache)
    out_json = Path(args.out)
    out_md = out_json.with_suffix(".md")
    out_json.parent.mkdir(parents=True, exist_ok=True)

    topo = _device_topology()
    print(f"[community] GPU: {topo['name']} (sm_{topo['sm_arch']}, {topo['sm_count']} SMs, L2 {topo['l2_cache_bytes']//1024} KiB)", flush=True)

    weights_sha = {}
    for m in models:
        wp = weights_dir / WEIGHT_FILE[m]
        if wp.is_file():
            weights_sha[m] = {"file": wp.name, "size_bytes": wp.stat().st_size, "sha256": sha256_file(wp)}

    ring_frames, ring_src = load_ring_frames(args.width, args.height, args.ring_frames, args.video or None)
    sampler = TelemetrySampler(interval_s=0.25)
    lock_info = try_lock_clocks(args.lock_clock if args.track == "A" else 0)
    print(f"[community] Track {args.track} | clock={lock_info} | telemetry={sampler.backend} | ring={ring_src}", flush=True)

    # Probe available backends cleanly
    avail_notes: dict[str, str] = {}
    for b in backends:
        if b in ("tas_fp16", "tas_int8"):
            try:
                import tas_kernels.rife  # noqa: F401
            except Exception as exc:
                avail_notes[b] = f"tas_kernels unavailable: {exc}"
        elif b == "torch_fp16":
            try:
                import torch  # noqa: F401
            except Exception as exc:
                avail_notes[b] = f"torch unavailable: {exc}"

    per_key_rounds: dict[tuple[str, str], list[dict[str, Any]]] = {(m, b): [] for m in models for b in backends}

    try:
        for r_idx in range(args.rounds):
            print(f"\n===== INTERLEAVED ROUND {r_idx + 1}/{args.rounds} {'(dropped warmup round)' if r_idx == 0 and args.rounds > 1 else '(scored)'} =====", flush=True)
            if r_idx > 0 and args.cool_to_temp > 0:
                cd = wait_cooldown(sampler, args.cool_to_temp)
                print(f"  [cooldown] waited {cd['waited_s']}s -> temp={cd['temp_c']}C", flush=True)

            for m in models:
                wp = weights_dir / WEIGHT_FILE[m]
                if not wp.is_file():
                    continue
                for b in backends:
                    if b in avail_notes:
                        if r_idx == 0:
                            per_key_rounds[(m, b)].append({"status": "unsupported", "reason": avail_notes[b]})
                        continue
                    try:
                        if b in ("neo_rife_f16", "neo_rife_f32", "neo_rife_trt"):
                            res = run_one_round_neorife(
                                b, wp, m, ring_frames, args.scale, trt_cache,
                                args.warmup, args.iters, sampler, measure_switch=(r_idx == 0),
                            )
                        elif b in ("tas_fp16", "tas_int8"):
                            res = run_one_round_tas(
                                b, wp, m, ring_frames, args.scale,
                                args.warmup, args.iters, sampler, measure_switch=(r_idx == 0),
                            )
                        elif b == "torch_fp16":
                            res = run_one_round_torch(wp, ring_frames, args.scale, args.warmup, args.iters, sampler)
                        else:
                            res = {"status": "unsupported", "reason": f"unknown backend {b}"}
                    except Exception as exc:
                        res = {"status": "error", "reason": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-1000:]}
                    res["round"] = r_idx
                    per_key_rounds[(m, b)].append(res)
                    if res["status"] == "ok":
                        med_h = statistics.median(res["seq_host_samples"])
                        med_g = statistics.median(res["seq_gpu_samples"])
                        tl = res["telemetry"]
                        print(
                            f"  [R{r_idx} {m:10s} {b:12s}] host={med_h:.3f}ms gpu={med_g:.3f}ms "
                            f"clk={tl.get('avg_clk_gr_mhz')}MHz pwr={tl.get('avg_power_w')}W iso={tl.get('isothermal_valid')}",
                            flush=True,
                        )
                    else:
                        print(f"  [R{r_idx} {m:10s} {b:12s}] {res['status']}: {res.get('reason')}", flush=True)
    finally:
        if lock_info.get("locked"):
            unlock_clocks()
        sampler.close()

    # Aggregate scored rounds (drop round 0 when rounds > 1)
    summary_rows: list[dict[str, Any]] = []
    for m in models:
        for b in backends:
            rds = per_key_rounds[(m, b)]
            ok_rds = [r for r in rds if r.get("status") == "ok"]
            if not ok_rds:
                reason = rds[0].get("reason", "not run") if rds else "not run"
                summary_rows.append({"model": m, "backend": b, "status": rds[0].get("status", "unsupported") if rds else "unsupported", "reason": reason})
                continue
            scored = [r for r in ok_rds if r["round"] >= 1] if len(ok_rds) > 1 else ok_rds
            seq_h = [x for r in scored for x in r["seq_host_samples"]]
            seq_g = [x for r in scored for x in r["seq_gpu_samples"]]
            syn_h = [x for r in scored if r.get("synth_host_samples") for x in r["synth_host_samples"]]
            syn_g = [x for r in scored if r.get("synth_gpu_samples") for x in r["synth_gpu_samples"]]

            sh_st = _stats(seq_h)
            sg_st = _stats(seq_g)
            # Merge telemetry across scored rounds
            tels = [r["telemetry"] for r in scored if r.get("telemetry", {}).get("n_samples", 0) > 0]
            avg_pwr = sum(t["avg_power_w"] for t in tels) / len(tels) if tels else 0.0
            avg_clk = sum(t["avg_clk_gr_mhz"] for t in tels) / len(tels) if tels else 0.0
            max_dev = max((t["clk_gr_max_dev_mhz"] for t in tels), default=0.0)
            avg_mclk = sum(t["avg_clk_mem_mhz"] for t in tels) / len(tels) if tels else 0.0
            iso_ok = all(t.get("isothermal_valid", False) for t in tels) if tels else False
            peak_vram = max((t["peak_mem_mib"] for t in tels), default=0.0)
            max_temp = max((t["max_temp_c"] for t in tels), default=0.0)

            row = {
                "model": m,
                "backend": b,
                "status": "ok",
                "rounds_scored": len(scored),
                "cold_init_s": ok_rds[0]["cold_init_s"],
                "resize_switch_ms": ok_rds[0].get("resize_switch_ms"),
                "encode_mode": ok_rds[0]["encode_mode"],
                "pad_rule": ok_rds[0]["pad_rule"],
                "seq_host": sh_st,
                "seq_gpu": sg_st,
                "synth_host": _stats(syn_h) if syn_h else None,
                "synth_gpu": _stats(syn_g) if syn_g else None,
                "energy_mj_per_frame": _round(avg_pwr * sh_st["median_ms"], 2),
                "telemetry": {
                    "avg_clk_gr_mhz": _round(avg_clk, 1),
                    "clk_gr_max_dev_mhz": _round(max_dev, 1),
                    "avg_clk_mem_mhz": _round(avg_mclk, 1),
                    "avg_power_w": _round(avg_pwr, 2),
                    "max_temp_c": _round(max_temp, 1),
                    "peak_mem_mib": _round(peak_vram, 1),
                    "isothermal_valid": iso_ok,
                    "per_round": tels,
                },
            }
            summary_rows.append(row)

    e2e_report = None
    if args.e2e_video and Path(args.e2e_video).is_file():
        wp_426 = weights_dir / WEIGHT_FILE["4.26"]
        if wp_426.is_file():
            e2e_report = run_e2e_video_pipeline(Path(args.e2e_video), wp_426, "neo_rife_f16", max_frames=1000)

    report = {
        "schema": 1,
        "protocol": "community_hardcore_v1",
        "measured_at": _iso_now(),
        "topology": topo,
        "software": software_info(),
        "clock_lock": lock_info,
        "ring_source": ring_src,
        "config": {
            "track": args.track,
            "width": args.width,
            "height": args.height,
            "scale": args.scale,
            "ring_frames": args.ring_frames,
            "rounds": args.rounds,
            "warmup": args.warmup,
            "iters": args.iters,
            "cool_to_temp": args.cool_to_temp,
        },
        "weights_sha256": weights_sha,
        "summary_rows": summary_rows,
        "e2e_pipeline": e2e_report,
    }
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_text = render_markdown(report)
    out_md.write_text(md_text, encoding="utf-8")
    print(f"\n[DONE] JSON -> {out_json}\n[DONE] MD   -> {out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
