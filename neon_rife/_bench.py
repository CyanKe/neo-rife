"""Self-contained GPU / Metal quick benchmark for ``neon-rife --bench``.

Strictly zero PyTorch, zero CuPy, and zero external dependencies beyond
``numpy`` (and ``cuda-python`` on NVIDIA GPUs). Uses a deterministic
VRAM-resident frame ring and CUDA events (or synchronized wall-clock on
Apple Silicon Metal) to report steady-state ``1x encode + 1x synth`` latency,
interpolated FPS, D2D memory bandwidth, and actual-clock Roofline utilization.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import threading
import time
from typing import Any

import numpy as np

from . import NeonRife, __version__
from .hub import DEFAULT_MODEL, canonical_model_name, resolve_weights_path

__all__ = ["run_quick_bench", "BENCH_PROFILES"]

# Audited 1080p (1088x1920 padded) sequential 2x (1x encode + 1x synth) GFLOPs.
_MODEL_GFLOPS_1080P: dict[str, float] = {
    "4.15_lite": 103.4,
    "4.18": 207.1,
    "4.22_lite": 99.6,
    "4.25": 86.5,
    "4.25_heavy": 287.5,
    "4.26": 86.5,
    "4.26_heavy": 96.1,
}

# Dense (non-sparse) FP16-accumulate Tensor Core FLOPs per SM per clock cycle.
_TC_FP16_ACC_FLOPS_PER_SM_CYCLE: dict[int, int] = {
    75: 1024,   # Turing (RTX 20 / T4)
    80: 2048,   # Ampere GA100 (A100)
    86: 1024,   # Ampere GA10x (RTX 30 / A10)
    89: 1024,   # Ada AD10x (RTX 40 / L4 / L40S)
    90: 4096,   # Hopper GH100 (H100 / H200)
    100: 8192,  # Blackwell datacenter (B200)
    120: 1024,  # Blackwell GB20x (RTX 50)
}

BENCH_PROFILES: dict[str, tuple[int, int, float, str]] = {
    "720p": (1280, 720, 1.0, "1280x720 s=1.0"),
    "1080p_s05": (1920, 1080, 0.5, "1920x1080 s=0.5"),
    "1080p": (1920, 1080, 1.0, "1920x1080 s=1.0"),
    "4k_s05": (3840, 2160, 0.5, "3840x2160 s=0.5"),
    "4k_s10": (3840, 2160, 1.0, "3840x2160 s=1.0"),
}


class _CudaRgbView:
    """Zero-copy ``__cuda_array_interface__`` RGB24 uint8 view over ``_DeviceBuffer``."""

    def __init__(self, rt, arr_hwc_u8: np.ndarray):
        from .backends._cuda_common import _DeviceBuffer

        c_arr = np.ascontiguousarray(arr_hwc_u8, dtype=np.uint8)
        self.shape = tuple(int(d) for d in c_arr.shape)
        self._buf = _DeviceBuffer.from_array(rt, c_arr)
        self.__cuda_array_interface__ = {
            "shape": self.shape,
            "typestr": "|u1",
            "data": (int(self._buf.ptr), False),
            "version": 3,
        }

    def close(self) -> None:
        self._buf.close()


class _NvidiaSmiPoller:
    """Lightweight best-effort ``nvidia-smi`` clock/power/temp sampler (no pynvml required)."""

    def __init__(self, interval_s: float = 0.08):
        self._interval_s = interval_s
        self._exe = shutil.which("nvidia-smi")
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.clocks_mhz: list[float] = []
        self.powers_w: list[float] = []
        self.temps_c: list[float] = []
        self._gpu_id = self._resolve_gpu_id()

    @staticmethod
    def _resolve_gpu_id() -> str | None:
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if vis:
            first = vis.split(",")[0].strip()
            if first:
                return first
        return "0"

    def _sample_once(self) -> None:
        if not self._exe:
            return
        cmd = [
            self._exe,
            "--query-gpu=clocks.gr,power.draw,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
        if self._gpu_id:
            cmd.extend(["-i", self._gpu_id])
        kwargs: dict[str, Any] = {"capture_output": True, "text": True, "timeout": 1.5}
        if sys.platform == "win32":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.run(cmd, **kwargs)
            if proc.returncode != 0:
                return
            line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                try:
                    self.clocks_mhz.append(float(parts[0]))
                except ValueError:
                    pass
                try:
                    self.powers_w.append(float(parts[1]))
                except ValueError:
                    pass
                try:
                    self.temps_c.append(float(parts[2]))
                except ValueError:
                    pass
        except Exception:
            pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            t0 = time.perf_counter()
            self._sample_once()
            rem = self._interval_s - (time.perf_counter() - t0)
            if rem > 0.005:
                self._stop.wait(rem)

    def __enter__(self) -> "_NvidiaSmiPoller":
        if self._exe:
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return False

    def summary(self) -> dict[str, float | int | None]:
        return {
            "n_samples": max(len(self.clocks_mhz), len(self.powers_w)),
            "avg_clk_mhz": round(statistics.fmean(self.clocks_mhz), 1) if self.clocks_mhz else None,
            "avg_power_w": round(statistics.fmean(self.powers_w), 2) if self.powers_w else None,
            "max_temp_c": round(max(self.temps_c), 1) if self.temps_c else None,
        }


def _make_synth_ring(width: int, height: int, n_frames: int) -> list[np.ndarray]:
    """Build deterministic textured RGB24 frames with horizontal motion (fast vectorized numpy)."""
    x = np.linspace(0.0, 20.0 * np.pi, width, dtype=np.float32)[None, :]
    y = np.linspace(0.0, 12.0 * np.pi, height, dtype=np.float32)[:, None]
    r0 = ((0.5 + 0.45 * np.sin(x) * np.cos(y)) * 255.0).astype(np.uint8)
    g0 = ((0.5 + 0.45 * np.cos(0.7 * x + 0.5 * y)) * 255.0).astype(np.uint8)
    b0 = np.broadcast_to(
        np.linspace(24, 232, width, dtype=np.uint8)[None, :], (height, width)
    ).copy()
    base = np.stack((r0, g0, b0), axis=-1)
    frames: list[np.ndarray] = []
    for k in range(n_frames):
        shift = (k * 9) % width
        frames.append(np.ascontiguousarray(np.roll(base, shift, axis=1)))
    return frames


def _measure_d2d_bw_gbps(rt, free_bytes: int) -> float | None:
    """Measure pure ``cuda-python`` device-to-device memory bandwidth (GB/s)."""
    from .backends._cuda_common import _DeviceBuffer, _check_rt

    nbytes = 256 << 20
    if free_bytes > 0 and free_bytes < (1500 << 20):
        nbytes = 128 << 20
    if free_bytes > 0 and free_bytes < (512 << 20):
        return None

    src = dst = None
    ev0 = ev1 = None
    try:
        src = _DeviceBuffer(rt, nbytes)
        dst = _DeviceBuffer(rt, nbytes)
        d2d = rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice
        _, ev0 = rt.cudaEventCreate()
        _, ev1 = rt.cudaEventCreate()
        for _ in range(5):
            _check_rt(rt, rt.cudaMemcpyAsync(dst.ptr, src.ptr, nbytes, d2d, 0), "d2d warmup")
        _check_rt(rt, rt.cudaDeviceSynchronize(), "d2d warmup sync")

        times_ms: list[float] = []
        for _ in range(25):
            _check_rt(rt, rt.cudaEventRecord(ev0, 0), "d2d ev0")
            _check_rt(rt, rt.cudaMemcpyAsync(dst.ptr, src.ptr, nbytes, d2d, 0), "d2d copy")
            _check_rt(rt, rt.cudaEventRecord(ev1, 0), "d2d ev1")
            _check_rt(rt, rt.cudaEventSynchronize(ev1), "d2d sync")
            _, ms = rt.cudaEventElapsedTime(ev0, ev1)
            times_ms.append(float(ms))
        med_ms = statistics.median(times_ms)
        if med_ms <= 0.0:
            return None
        return round((2.0 * nbytes) / (med_ms * 1e-3) / 1e9, 1)
    except Exception:
        return None
    finally:
        for ev in (ev0, ev1):
            if ev is not None:
                try:
                    rt.cudaEventDestroy(ev)
                except Exception:
                    pass
        for b in (src, dst):
            if b is not None:
                b.close()


def _detect_apple_chip() -> str:
    try:
        proc = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return f"Apple Silicon ({platform.machine()})"


def _infer_model_key(model_arg: str, weights_path: Path) -> str | None:
    alias = canonical_model_name(model_arg)
    if alias:
        return alias
    stem = weights_path.stem.lower().replace("-", "_")
    for key in sorted(_MODEL_GFLOPS_1080P.keys(), key=len, reverse=True):
        compact = key.replace(".", "")
        if key in stem or compact in stem:
            return key
    return None


def _bench_cuda_profile(
    rife: NeonRife,
    rt,
    profile_name: str,
    width: int,
    height: int,
    scale: float,
    *,
    ring_size: int,
    sample_seconds: float,
    min_iters: int,
    model_key: str | None,
    sm_code: int,
    sm_count: int,
) -> dict[str, Any]:
    be = rife.backend
    if hasattr(be, "scale"):
        # Recreate backend scale cleanly if needed via public NeonRife per profile
        pass
    frames = _make_synth_ring(width, height, ring_size)
    dev_in = [_CudaRgbView(rt, f) for f in frames]
    dev_out = _CudaRgbView(rt, np.zeros((height, width, 3), dtype=np.uint8))
    ev0 = ev1 = None
    try:
        # First call triggers autotuner + graph capture
        t_first0 = time.perf_counter()
        rife.interpolate_pair(dev_in[0], dev_in[1], 0.5, out=dev_out, cache_keys=(10, 11))
        rt.cudaDeviceSynchronize()
        first_call_ms = (time.perf_counter() - t_first0) * 1000.0
        at_ms = getattr(be, "last_autotune_ms", None)

        # Warmup clocks & graphs (>= 200 ms)
        rife.invalidate_cache()
        tw0 = time.perf_counter()
        wi = 0
        while (time.perf_counter() - tw0) < 0.25 or wi < 12:
            rife.interpolate_pair(
                dev_in[wi % ring_size],
                dev_in[(wi + 1) % ring_size],
                0.5,
                out=dev_out,
                cache_keys=(1000 + wi, 1001 + wi),
            )
            wi += 1
        rt.cudaDeviceSynchronize()

        stream = int(getattr(be, "_default_stream", 0))
        _, ev0 = rt.cudaEventCreate()
        _, ev1 = rt.cudaEventCreate()
        seq_ms: list[float] = []
        with _NvidiaSmiPoller(interval_s=0.08) as poller:
            ts0 = time.perf_counter()
            i = 0
            while i < min_iters or (time.perf_counter() - ts0) < sample_seconds:
                k = 50000 + i
                rt.cudaEventRecord(ev0, stream)
                rife.interpolate_pair(
                    dev_in[k % ring_size],
                    dev_in[(k + 1) % ring_size],
                    0.5,
                    out=dev_out,
                    cache_keys=(k, k + 1),
                )
                rt.cudaEventRecord(ev1, stream)
                rt.cudaStreamSynchronize(stream)
                _, gms = rt.cudaEventElapsedTime(ev0, ev1)
                seq_ms.append(float(gms))
                i += 1
        tele = poller.summary()

        # Dynamic-t pure synth (0x encode): warm up all 3 timesteps before timing
        t_sched = (0.25, 0.5, 0.75)
        for t_w in t_sched:
            rife.interpolate_pair(dev_in[0], dev_in[1], t_w, out=dev_out, cache_keys=(999000, 999001))
        rt.cudaStreamSynchronize(stream)
        syn_ms: list[float] = []
        for j in range(min(min_iters, 60)):
            rt.cudaEventRecord(ev0, stream)
            rife.interpolate_pair(
                dev_in[0],
                dev_in[1],
                t_sched[j % 3],
                out=dev_out,
                cache_keys=(999000, 999001),
            )
            rt.cudaEventRecord(ev1, stream)
            rt.cudaStreamSynchronize(stream)
            _, gms = rt.cudaEventElapsedTime(ev0, ev1)
            syn_ms.append(float(gms))

        med_seq = statistics.median(seq_ms)
        med_syn = statistics.median(syn_ms)
        fps = 1000.0 / max(1e-6, med_seq)
        avg_w = tele["avg_power_w"]
        avg_clk = tele["avg_clk_mhz"]
        mj_f = round(avg_w * med_seq, 1) if isinstance(avg_w, float) else None
        f_per_j = round(1000.0 / mj_f, 2) if (mj_f is not None and mj_f > 0) else None

        eff_tf = None
        ceil_tf = None
        roof_pct = None
        acc_mode = str(getattr(be, "acc_mode", "fp16"))
        if profile_name == "1080p" and model_key in _MODEL_GFLOPS_1080P:
            eff_tf = round(_MODEL_GFLOPS_1080P[model_key] / med_seq, 2)
            fpc = _TC_FP16_ACC_FLOPS_PER_SM_CYCLE.get(sm_code)
            if acc_mode == "fp16" and fpc and sm_count > 0 and isinstance(avg_clk, float) and avg_clk > 0:
                ceil_tf = round(sm_count * fpc * (avg_clk / 1000.0) / 1000.0, 1)
                if ceil_tf > 0:
                    roof_pct = round(100.0 * eff_tf / ceil_tf, 1)

        return {
            "profile": profile_name,
            "width": width,
            "height": height,
            "scale": scale,
            "iters": len(seq_ms),
            "first_call_ms": round(first_call_ms, 1),
            "autotune_ms": round(float(at_ms), 1) if at_ms is not None else None,
            "seq_median_ms": round(med_seq, 3),
            "interp_fps": round(fps, 1),
            "synth_median_ms": round(med_syn, 3),
            "avg_power_w": avg_w,
            "energy_mj_per_frame": mj_f,
            "frames_per_joule": f_per_j,
            "avg_clk_mhz": avg_clk,
            "max_temp_c": tele["max_temp_c"],
            "effective_tflops": eff_tf,
            "tc_ceiling_tflops": ceil_tf,
            "roofline_pct": roof_pct,
        }
    finally:
        for ev in (ev0, ev1):
            if ev is not None:
                try:
                    rt.cudaEventDestroy(ev)
                except Exception:
                    pass
        for b in dev_in:
            b.close()
        dev_out.close()


def _bench_host_profile(
    rife: NeonRife,
    profile_name: str,
    width: int,
    height: int,
    scale: float,
    *,
    ring_size: int,
    sample_seconds: float,
    min_iters: int,
) -> dict[str, Any]:
    frames = _make_synth_ring(width, height, ring_size)
    t_first0 = time.perf_counter()
    _ = rife.interpolate_pair(frames[0], frames[1], 0.5, cache_keys=(10, 11))
    first_call_ms = (time.perf_counter() - t_first0) * 1000.0

    rife.invalidate_cache()
    for wi in range(4):
        _ = rife.interpolate_pair(
            frames[wi % ring_size],
            frames[(wi + 1) % ring_size],
            0.5,
            cache_keys=(1000 + wi, 1001 + wi),
        )

    seq_ms: list[float] = []
    ts0 = time.perf_counter()
    i = 0
    while i < min_iters or (time.perf_counter() - ts0) < sample_seconds:
        k = 50000 + i
        t0 = time.perf_counter()
        _ = rife.interpolate_pair(
            frames[k % ring_size],
            frames[(k + 1) % ring_size],
            0.5,
            cache_keys=(k, k + 1),
        )
        seq_ms.append((time.perf_counter() - t0) * 1000.0)
        i += 1

    _ = rife.interpolate_pair(frames[0], frames[1], 0.5, cache_keys=(999000, 999001))
    syn_ms: list[float] = []
    t_sched = (0.25, 0.5, 0.75)
    for j in range(min(min_iters, 24)):
        t0 = time.perf_counter()
        _ = rife.interpolate_pair(
            frames[0],
            frames[1],
            t_sched[j % 3],
            cache_keys=(999000, 999001),
        )
        syn_ms.append((time.perf_counter() - t0) * 1000.0)

    med_seq = statistics.median(seq_ms)
    med_syn = statistics.median(syn_ms)
    return {
        "profile": profile_name,
        "width": width,
        "height": height,
        "scale": scale,
        "iters": len(seq_ms),
        "first_call_ms": round(first_call_ms, 1),
        "autotune_ms": None,
        "seq_median_ms": round(med_seq, 3),
        "interp_fps": round(1000.0 / max(1e-6, med_seq), 1),
        "synth_median_ms": round(med_syn, 3),
        "avg_power_w": None,
        "energy_mj_per_frame": None,
        "frames_per_joule": None,
        "avg_clk_mhz": None,
        "max_temp_c": None,
        "effective_tflops": None,
        "tc_ceiling_tflops": None,
        "roofline_pct": None,
    }


def _fmt_opt(val: Any, fmt: str, fallback: str = "—") -> str:
    if val is None:
        return fallback
    return fmt.format(val)


def run_quick_bench(
    model: str = DEFAULT_MODEL,
    *,
    profiles: list[str] | None = None,
    sample_seconds: float = 1.5,
    acc_mode: str | None = None,
    cache_dir: Path | None = None,
    no_cuda_graph: bool = False,
    json_out: Path | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    """Run a self-contained NeonRIFE GPU / Metal benchmark and print a summary table."""
    weights_path = resolve_weights_path(model, cache_dir=cache_dir, quiet=quiet)
    model_key = _infer_model_key(model, weights_path)

    is_mac_arm = sys.platform == "darwin" and platform.machine() == "arm64"
    if not profiles:
        profiles = ["1080p_s05", "1080p"] if is_mac_arm else ["1080p", "4k_s05"]

    for pname in profiles:
        if pname not in BENCH_PROFILES:
            raise ValueError(
                f"Unknown bench profile {pname!r}. Supported: {', '.join(BENCH_PROFILES.keys())}"
            )

    t_init0 = time.perf_counter()
    # Probe backend & device metadata once using the first profile's scale
    first_scale = BENCH_PROFILES[profiles[0]][2]
    probe_rife = NeonRife(
        weights_path,
        scale=first_scale,
        cache_dir=cache_dir,
        use_cuda_graph=not no_cuda_graph,
        acc_mode=acc_mode,
    )
    cold_init_s = time.perf_counter() - t_init0
    be_cls_name = type(probe_rife.backend).__name__
    is_cuda = be_cls_name in ("CudaFusedBackend", "CudaTrtBackend")
    eff_acc_mode = str(getattr(probe_rife.backend, "acc_mode", acc_mode or "fp16"))

    hw_info: dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "neon_rife": __version__,
        "backend": be_cls_name,
        "acc_mode": eff_acc_mode,
        "model": model_key or weights_path.name,
        "weights": weights_path.name,
        "cold_init_s": round(cold_init_s, 3),
    }

    rt = None
    sm_code = 0
    sm_count = 0
    total_vram_gb = 0.0
    d2d_bw_gbps: float | None = None

    if is_cuda:
        from .backends._cuda_common import _gpu_device_info, _import_cuda

        _, rt = _import_cuda()
        dev = _gpu_device_info(rt)
        maj, minor = dev["sm"]
        sm_code = maj * 10 + minor
        sm_count = int(dev["sm_count"])
        free_b = total_b = 0
        try:
            err, free_b, total_b = rt.cudaMemGetInfo()
            if int(err) == 0:
                total_vram_gb = round(total_b / float(1 << 30), 2)
        except Exception:
            pass
        d2d_bw_gbps = _measure_d2d_bw_gbps(rt, free_b)
        hw_info.update(
            {
                "device": dev["name"],
                "sm": f"sm_{sm_code}",
                "sm_count": sm_count,
                "vram_gb": total_vram_gb,
                "d2d_bw_gbps": d2d_bw_gbps,
            }
        )
    else:
        hw_info.update(
            {
                "device": _detect_apple_chip() if is_mac_arm else platform.processor() or "CPU/Host",
                "sm": "metal" if is_mac_arm else "host",
                "sm_count": None,
                "vram_gb": None,
                "d2d_bw_gbps": None,
            }
        )

    rows: list[dict[str, Any]] = []
    try:
        for idx, pname in enumerate(profiles):
            w, h, sc, _label = BENCH_PROFILES[pname]
            if idx == 0:
                rife = probe_rife
            else:
                rife = NeonRife(
                    weights_path,
                    scale=sc,
                    cache_dir=cache_dir,
                    use_cuda_graph=not no_cuda_graph,
                    acc_mode=acc_mode,
                )
            try:
                if is_cuda and rt is not None:
                    if w >= 3840:
                        ring_n = 8
                    elif total_vram_gb and total_vram_gb <= 6.5:
                        ring_n = 12
                    else:
                        ring_n = 16
                    min_it = 30 if (w >= 3840 and sc >= 1.0) else 60
                    row = _bench_cuda_profile(
                        rife,
                        rt,
                        pname,
                        w,
                        h,
                        sc,
                        ring_size=ring_n,
                        sample_seconds=sample_seconds,
                        min_iters=min_it,
                        model_key=model_key,
                        sm_code=sm_code,
                        sm_count=sm_count,
                    )
                else:
                    ring_n = 6 if w >= 3840 else 8
                    row = _bench_host_profile(
                        rife,
                        pname,
                        w,
                        h,
                        sc,
                        ring_size=ring_n,
                        sample_seconds=sample_seconds,
                        min_iters=16,
                    )
                rows.append(row)
            finally:
                if idx != 0:
                    rife.close()
    finally:
        probe_rife.close()

    report: dict[str, Any] = {"hardware": hw_info, "results": rows}

    if not quiet:
        sm_part = f" ({hw_info['sm']}, {sm_count} SM, {total_vram_gb:.1f} GB)" if is_cuda else ""
        bw_part = f" | D2D BW: {d2d_bw_gbps:.1f} GB/s" if d2d_bw_gbps else ""
        print(f"\n### NeonRIFE v{__version__} Quick Benchmark")
        print(
            f"- **Device**: {hw_info['device']}{sm_part}{bw_part}\n"
            f"- **Engine**: `{be_cls_name}` (`acc_mode={eff_acc_mode}`) | "
            f"**Model**: `{hw_info['model']}` (`{hw_info['weights']}`) | "
            f"**Load**: `{cold_init_s:.2f}s`\n"
        )
        print(
            "| Profile | Scale | Seq Median (ms) | Interp FPS | Synth-only (ms) | "
            "Power (W) | Energy (mJ/f) | Clock (MHz) | Roofline |"
        )
        print("|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for r in rows:
            if r["roofline_pct"] is not None:
                roof = f"{r['effective_tflops']:.1f} / {r['tc_ceiling_tflops']:.1f} TF ({r['roofline_pct']:.1f}%)"
            elif r["effective_tflops"] is not None:
                roof = f"{r['effective_tflops']:.1f} TF"
            else:
                roof = "—"
            print(
                f"| `{r['profile']}` ({r['width']}x{r['height']}) | {r['scale']} | "
                f"**{r['seq_median_ms']:.2f}** | **{r['interp_fps']:.1f}** | "
                f"{r['synth_median_ms']:.2f} | "
                f"{_fmt_opt(r['avg_power_w'], '{:.1f}')} | "
                f"{_fmt_opt(r['energy_mj_per_frame'], '{:.0f}')} | "
                f"{_fmt_opt(r['avg_clk_mhz'], '{:.0f}')} | {roof} |"
            )
        print(
            "\n> Protocol: VRAM-resident synthetic frame ring, sequential `1x encode + 1x synth` "
            "median latency (`cudaEvent` on NVIDIA); `Interp FPS = 1000 / ms`."
        )

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if not quiet:
            print(f"[neon-rife] Saved benchmark JSON to {json_out}")

    return report
