"""NeoRIFE Pareto benchmark evaluator (Stage 1 sweep + Stage 2 core matrix).

What one (backend, material, model) run measures
------------------------------------------------
* **Quality** -- decodes the 30 fps even-frame input stream, interpolates the
  missing odd frame at t=0.5 for every consecutive pair, writes the prediction
  stream losslessly (FFV1) and compares it against the untouched 30 fps odd-frame
  ground truth with FFmpeg's PSNR / SSIM / libvmaf filters.  The VMAF model is
  chosen with the exact TensorVMAF Get-RecommendedModel rule (resolution +
  frame rate).  The prediction stream is never re-encoded lossily.
* **Latency** -- after >= 10 warmup pairs, a CUDA-resident ring of frames is fed
  through ``interpolate_pair(..., cache_keys=(k, k+1))`` so every call encodes
  exactly one new frame and reuses the previous frame's cached features (the
  same pattern as ``NeoRife.interpolate_sequence``).  Each call is synchronised
  with ``cudaDeviceSynchronize``; the per-call wall time is reported as
  ``seq_ms`` (mean) / median / p95.  Decode + encode IO are excluded.
* **Memory** -- ``benchmarks/gpu_monitor.py`` (nvidia-smi sampler) runs for the
  whole model evaluation; peak memory.used and the delta vs. baseline are kept.
* **Params** -- exact element count of the state dict (millions).

All numbers in the output JSON are measurements from this run.  Unsupported
models are recorded with ``status: "unsupported"`` and null metrics.

Usage (GPU venv):
    set NEO_RIFE_TRT_PATH=D:\\VSCODE\\TensorRT\\runtime\\cuda13\\bin;D:\\VSCODE\\TensorRT\\runtime\\vapoursynth\\vs-plugins\\vsmlrt-cuda
    D:\\VSCODE\\TensorRIFE\\.venv\\Scripts\\python.exe benchmarks\\eval_pareto.py ^
        --backend neo_rife --stage stage1 --hardware 5070ti --material live_action ^
        --models all --out benchmarks\\results\\stage1_5070ti.json
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(BENCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

WORK = REPO_ROOT / "benchmarks" / "_work"
RESULTS = REPO_ROOT / "benchmarks" / "results"
TENSORVMAF_MODELS = Path(os.environ.get("TENSORVMAF_MODELS", r"D:\VSCODE\TensorVMAF\models"))

from check_weights import MODELS as WEIGHT_MODELS  # noqa: E402

LABELS = [lab for _, lab in WEIGHT_MODELS]
WEIGHT_FILE = {lab: fname for fname, lab in WEIGHT_MODELS}

MATERIALS = {
    "live_action": {
        "name": "live_action",
        "source": r"D:\Chrome Download\IMG_3232.MOV",
        "slice": "last 15 s: source frame indices 1377..2276 (900 frames @60fps -> 450 even inputs + 450 odd GT)",
        "even": WORK / "even_30fps.mkv",
        "gt": WORK / "gt_odd_30fps.mkv",
        "width": 1920,
        "height": 1080,
        "input_frames": 450,
        "gt_frames": 450,
        "comparison_pairs": 449,
    },
    "vivian_1080p": {
        "name": "vivian_1080p",
        "source": str(REPO_ROOT / "test_data" / "clips" / "vivian_1080p60_240f.mp4"),
        "slice": "full 4 s: 240 frames @60fps -> 120 even inputs + 120 odd GT (119 pairs)",
        "even": WORK / "clips" / "vivian_even_30fps.mkv",
        "gt": WORK / "clips" / "vivian_gt_odd_30fps.mkv",
        "width": 1920,
        "height": 1080,
        "input_frames": 120,
        "gt_frames": 120,
        "comparison_pairs": 119,
    },
    "evernight_4k": {
        "name": "evernight_4k",
        "source": str(REPO_ROOT / "test_data" / "clips" / "evernight_4k60_240f.mp4"),
        "slice": "full 4 s: 240 frames @60fps (4K) -> 120 even inputs + 120 odd GT (119 pairs)",
        "even": WORK / "clips" / "evernight_even_30fps.mkv",
        "gt": WORK / "clips" / "evernight_gt_odd_30fps.mkv",
        "width": 3840,
        "height": 2160,
        "input_frames": 120,
        "gt_frames": 120,
        "comparison_pairs": 119,
    },
}

VMAF_ENGINE = "ffmpeg 9.1 libvmaf (CPU)"


# --------------------------------------------------------------------------- utils
def _iso_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def _round(x, nd=3):
    if x is None:
        return None
    x = float(x)
    if x != x or x in (float("inf"), float("-inf")):
        return None
    return round(x, nd)


def choose_vmaf_model(width: int, height: int, fps: float) -> tuple[str, str]:
    """Exact mirror of TensorVMAF ``Get-RecommendedModel`` (scripts/vmaf-core.ps1)."""
    is_hfr = fps >= 45.0
    is_hires = max(width, height) >= 2200
    if is_hires and is_hfr:
        name = "vmaf_v1.0.16_hfr_1d5h_2160.json"
    elif is_hires:
        name = "vmaf_v1.0.16_1d5h_2160.json"
    elif is_hfr:
        name = "vmaf_v1.0.16_hfr_3d0h.json"
    else:
        name = "vmaf_v1.0.16_3d0h.json"
    why = f"max(W,H)={max(width, height)} ({'>=2200' if is_hires else '<2200'}), fps={fps:g} ({'>=45' if is_hfr else '<45'})"
    return name, why


def _nvidia_smi(query: str) -> str | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=15,
        ).strip().splitlines()
        return out[0].strip() if out else None
    except Exception:
        return None


def hardware_info(hw_id: str) -> dict:
    """Descriptive metadata (names/driver only, no fake numbers)."""
    if hw_id == "5070ti":
        info = {
            "id": "5070ti",
            "name": "RTX 5070 Ti",
            "device": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
            "vram_nominal": "12 GB",
            "measured": True,
            "note": "本机：RTX 5070 Ti Laptop 12GB (sm_120)",
        }
    elif hw_id == "2060":
        info = {"id": "2060", "name": "RTX 2060 6GB", "vram_nominal": "6 GB", "measured": False}
    elif hw_id == "m3":
        info = {"id": "m3", "name": "Apple M3 Air", "vram_nominal": "16 GB unified", "measured": False}
    else:
        info = {"id": hw_id, "name": hw_id, "measured": False}
    if hw_id == "5070ti":
        q = _nvidia_smi("name,memory.total,driver_version")
        if q:
            parts = [p.strip() for p in q.split(",")]
            if len(parts) >= 3:
                info["device"] = parts[0]
                try:
                    info["vram_total_mib"] = int(float(parts[1]))
                except ValueError:
                    pass
                info["driver"] = parts[2]
        info["host_platform"] = platform.platform()
    return info


def software_info() -> dict:
    info = {"python": platform.python_version(), "platform": platform.platform()}
    for mod in ("tensorrt", "torch"):
        try:
            m = __import__(mod)
            info[mod + "_version"] = getattr(m, "__version__", None)
        except Exception:
            pass
    try:
        import neo_rife

        info["neo_rife"] = neo_rife.__version__
    except Exception:
        pass
    try:
        info["ffmpeg"] = subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]
    except Exception:
        pass
    return info


# --------------------------------------------------------------------------- IO
def raw_frame_iter(path: Path, width: int, height: int, fps: float | None = None):
    """Yield HWC uint8 RGB frames decoded losslessly from ``path`` via an ffmpeg pipe."""
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-fps_mode", "passthrough", "-",
    ]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=1 << 25)
    nbytes = width * height * 3
    finished = False
    try:
        while True:
            buf = p.stdout.read(nbytes)
            if len(buf) < nbytes:
                finished = True
                break
            yield np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 3)
    finally:
        try:
            p.stdout.close()
        except Exception:
            pass
        if finished:
            err = p.stderr.read().decode("utf-8", "replace") if p.stderr else ""
            rc = p.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg rawvideo decode failed ({rc}): {err[-500:]}")
        else:
            # Consumer stopped early (--max-pairs smoke run / error): stop the decoder quietly.
            if p.poll() is None:
                p.terminate()
            try:
                p.wait(timeout=5)
            except Exception:
                p.kill()


class RawMkvWriter:
    """Pipe HWC uint8 RGB frames into a lossless FFV1/yuv420p Matroska file."""

    def __init__(self, path: Path, width: int, height: int, fps: float = 30.0):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._w, self._h = width, height
        self.count = 0
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
            "-r", str(fps), "-i", "-", "-an",
            "-c:v", "ffv1", "-level", "3", "-g", "1", "-slices", "24",
            "-slicecrc", "1", "-pix_fmt", "yuv420p", str(path),
        ]
        self._p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, frame: np.ndarray) -> None:
        assert frame.shape == (self._h, self._w, 3) and frame.dtype == np.uint8
        self._p.stdin.write(np.ascontiguousarray(frame).tobytes())
        self.count += 1

    def close(self) -> None:
        try:
            self._p.stdin.close()
        except Exception:
            pass
        err = self._p.stderr.read().decode("utf-8", "replace")
        rc = self._p.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg FFV1 encode failed ({rc}): {err[-500:]}")


def probe_video(path: Path) -> dict:
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
             "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames,pix_fmt,codec_name,duration",
             "-of", "json", str(path)], text=True, timeout=120)
        s = json.loads(out)["streams"][0]
        return {
            "width": s.get("width"), "height": s.get("height"),
            "fps": s.get("r_frame_rate"), "nb_frames": int(s.get("nb_read_frames", 0)),
            "pix_fmt": s.get("pix_fmt"), "codec": s.get("codec_name"),
            "duration": s.get("duration"),
        }
    except Exception as exc:
        return {"error": str(exc)}


# --------------------------------------------------------------------------- metrics
def compute_metrics(pred: Path, gt: Path, width: int, height: int, fps: float,
                    n_frames: int, run_dir: Path) -> dict:
    """PSNR / SSIM / libvmaf on the lossless prediction vs odd-frame GT."""
    run_dir.mkdir(parents=True, exist_ok=True)
    vmaf_model, vmaf_why = choose_vmaf_model(width, height, fps)
    model_src = TENSORVMAF_MODELS / vmaf_model
    if not model_src.is_file():
        raise FileNotFoundError(f"TensorVMAF model not found: {model_src}")
    local_model = run_dir / "active_model.json"
    shutil.copyfile(model_src, local_model)

    nul = "NUL" if os.name == "nt" else "-"
    trim = f"trim=end_frame={n_frames},setpts=PTS-STARTPTS"
    threads = max(2, (os.cpu_count() or 4) - 2)

    # ---- VMAF
    vmaf_json = run_dir / "vmaf.json"
    graph = (
        f"[0:v]{trim},format=yuv420p[dist];[1:v]{trim},format=yuv420p[ref];"
        f"[dist][ref]libvmaf=model=path=active_model.json:n_threads={threads}:n_subsample=1:"
        f"log_path={vmaf_json.name}:log_fmt=json"
    )
    t0 = time.perf_counter()
    cp = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-nostdin", "-y", "-i", str(pred), "-i", str(gt),
         "-lavfi", graph, "-f", "null", nul],
        cwd=str(run_dir), capture_output=True, text=True,
    )
    (run_dir / "vmaf.ffmpeg.log").write_text(cp.stderr[-20000:], encoding="utf-8")
    if cp.returncode != 0 or not vmaf_json.is_file():
        raise RuntimeError(f"libvmaf failed ({cp.returncode}): {cp.stderr[-800:]}")
    vj = json.loads(vmaf_json.read_text(encoding="utf-8"))
    pooled = vj.get("pooled_metrics", {}).get("vmaf", {})
    vmaf_secs = time.perf_counter() - t0

    # ---- PSNR
    psnr_log = run_dir / "psnr.log"
    cp = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-nostdin", "-y", "-i", str(pred), "-i", str(gt),
         "-lavfi", f"[0:v]{trim},format=yuv420p[d];[1:v]{trim},format=yuv420p[r];[d][r]psnr=stats_file={psnr_log.name}",
         "-f", "null", nul], cwd=str(run_dir), capture_output=True, text=True)
    (run_dir / "psnr.ffmpeg.log").write_text(cp.stderr[-20000:], encoding="utf-8")
    if cp.returncode != 0:
        raise RuntimeError(f"psnr failed ({cp.returncode}): {cp.stderr[-800:]}")
    m = re.search(r"average:\s*([0-9.]+|inf)", cp.stderr)
    psnr_avg = float(m.group(1)) if m and m.group(1) != "inf" else None

    # ---- SSIM
    cp = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-nostdin", "-y", "-i", str(pred), "-i", str(gt),
         "-lavfi", f"[0:v]{trim},format=yuv420p[d];[1:v]{trim},format=yuv420p[r];[d][r]ssim",
         "-f", "null", nul], cwd=str(run_dir), capture_output=True, text=True)
    (run_dir / "ssim.ffmpeg.log").write_text(cp.stderr[-20000:], encoding="utf-8")
    if cp.returncode != 0:
        raise RuntimeError(f"ssim failed ({cp.returncode}): {cp.stderr[-800:]}")
    m = re.search(r"All:\s*([0-9.]+)", cp.stderr)
    ssim_all = float(m.group(1)) if m else None

    return {
        "vmaf": _round(pooled.get("mean"), 4),
        "vmaf_harmonic_mean": _round(pooled.get("harmonic_mean"), 4),
        "vmaf_min": _round(pooled.get("min"), 4),
        "vmaf_max": _round(pooled.get("max"), 4),
        "vmaf_model": vmaf_model,
        "vmaf_model_rule": vmaf_why,
        "vmaf_engine": VMAF_ENGINE,
        "psnr_db": _round(psnr_avg, 4),
        "ssim": _round(ssim_all, 6),
        "metrics_frames": n_frames,
        "vmaf_compute_s": _round(vmaf_secs, 2),
    }


# --------------------------------------------------------------------------- timing
def timing_neo_rife(rife, pool_frames: list[np.ndarray], width: int, height: int,
                    iters: int, warmup: int) -> dict:
    """CUDA-resident sequential-stream latency for the NeoRIFE backend."""
    from cuda.bindings import runtime as rt

    def rc(err):
        return int(err[0] if isinstance(err, tuple) else err)

    class _View:
        def __init__(self, ptr: int, shape, typestr: str = "|u1"):
            self.__cuda_array_interface__ = {
                "shape": shape, "typestr": typestr, "data": (ptr, False), "version": 3,
            }

    n = len(pool_frames)
    nbytes = width * height * 3
    ptrs: list[int] = []
    try:
        for f in pool_frames:
            err, p = rt.cudaMalloc(nbytes)
            if rc(err) != 0:
                raise RuntimeError(f"cudaMalloc failed: {err}")
            ptrs.append(int(p))
            err = rt.cudaMemcpy(int(p), f.ctypes.data, nbytes, rt.cudaMemcpyKind.cudaMemcpyHostToDevice)
            if rc(err) != 0:
                raise RuntimeError(f"cudaMemcpy H2D failed: {err}")
        err, po = rt.cudaMalloc(nbytes)
        if rc(err) != 0:
            raise RuntimeError(f"cudaMalloc out failed: {err}")
        po = int(po)
        views = [_View(p, (height, width, 3)) for p in ptrs]
        outv = _View(po, (height, width, 3))
        rc(rt.cudaDeviceSynchronize())

        key_base = 1_000_000
        g = 0
        # Warmup: >= 10 pairs, fresh keys so one new frame gets encoded per call.
        for _ in range(warmup):
            rife.interpolate_pair(views[g % n], views[(g + 1) % n], 0.5, out=outv,
                                  cache_keys=(key_base + g, key_base + g + 1))
            g += 1
        rc(rt.cudaDeviceSynchronize())

        times: list[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            rife.interpolate_pair(views[g % n], views[(g + 1) % n], 0.5, out=outv,
                                  cache_keys=(key_base + g, key_base + g + 1))
            rc(rt.cudaDeviceSynchronize())
            times.append((time.perf_counter() - t0) * 1000.0)
            g += 1

        # Synthesis-only: same keys/cache -> 0 new encodes (diagnostic).
        synth: list[float] = []
        last_prev, last_cur = key_base + g - 2, key_base + g - 1
        for _ in range(max(20, iters // 2)):
            t0 = time.perf_counter()
            rife.interpolate_pair(views[(g - 1) % n], views[g % n], 0.5, out=outv,
                                  cache_keys=(last_prev, last_cur))
            rc(rt.cudaDeviceSynchronize())
            synth.append((time.perf_counter() - t0) * 1000.0)

        times_sorted = sorted(times)
        p95 = times_sorted[min(len(times_sorted) - 1, int(0.95 * len(times_sorted)))]
        stats = {
            "seq_ms": _round(sum(times) / len(times), 3),
            "seq_ms_median": _round(statistics.median(times), 3),
            "seq_ms_min": _round(min(times), 3),
            "seq_ms_p95": _round(p95, 3),
            "seq_ms_max": _round(max(times), 3),
            "seq_ms_std": _round(statistics.pstdev(times), 3),
            "synth_ms": _round(sum(synth) / len(synth), 3) if synth else None,
            "timing_iters": len(times),
            "timing_warmup": warmup,
            "timing_frames_pool": n,
            "timing_source": "CUDA-resident uint8 HWC frames, one cached encode per pair, cudaDeviceSynchronize each call",
        }
        return stats
    finally:
        for p in ptrs:
            try:
                rt.cudaFree(int(p))
            except Exception:
                pass
        try:
            rt.cudaFree(po)
        except Exception:
            pass


# --------------------------------------------------------------------------- backend: NeoRIFE
def eval_neo_rife(args, model: str, weight_path: Path, check_rec: dict | None) -> dict:
    from neo_rife import NeoRife
    from gpu_monitor import GpuMonitor

    rec: dict = {
        "model": model, "weight_file": weight_path.name,
        "backend": "neo_rife", "hardware": args.hardware, "material": args.material,
        "status": "pending", "reason": None,
    }
    if check_rec is not None:
        rec["params_m"] = check_rec.get("params_m")
        rec["param_spec"] = {
            k: check_rec.get(k) for k in ("c_enc", "c_feat", "n_blocks", "scales", "activation", "c_mid", "n_convblocks")
        }
    if check_rec is not None and check_rec.get("neo_rife_runnable") is False:
        rec["status"] = "unsupported"
        rec["reason"] = (
            "NeoRIFE v0.2 split-ONNX exporter 不支持该权重结构（遗留 IFNet 命名 / 未知布局）："
            + str(check_rec.get("probe_error") or check_rec.get("spec_error"))[:300]
        )
        return rec

    mat = MATERIALS[args.material]
    even_path, gt_path = mat["even"], mat["gt"]
    if not even_path.is_file() or not gt_path.is_file():
        rec["reason"] = f"material files missing: {even_path} / {gt_path}"
        return rec

    width, height = args.width, args.height
    pred_dir = WORK / "pred" / f"{args.hardware}_{args.backend}_{args.material}"
    pred_path = pred_dir / f"{model}_odd_pred.mkv"
    metric_dir = WORK / "metrics_runs" / f"{args.hardware}_{args.backend}_{args.material}_{model}"
    cache_dir = WORK / "trt_cache"

    n_pairs_max = args.max_pairs if args.max_pairs > 0 else 10 ** 9
    t_start = time.perf_counter()
    mon = GpuMonitor(interval_s=0.05)
    mon.__enter__()
    try:
        t0 = time.perf_counter()
        rife = NeoRife(weight_path, scale=args.scale, cache_dir=cache_dir)
        rec["engine_ready_s"] = _round(time.perf_counter() - t0, 2)

        # ---------------- quality pass: stream pairs -> lossless FFV1 predictions
        writer = RawMkvWriter(pred_path, width, height, fps=30.0)
        pool: list[np.ndarray] = []
        tq = time.perf_counter()
        it = raw_frame_iter(even_path, width, height)
        try:
            prev = next(it)
            n_done = 0
            k = 0
            while n_done < n_pairs_max:
                try:
                    cur = next(it)
                except StopIteration:
                    break
                if len(pool) < args.pool:
                    pool.append(prev.copy())
                out = rife.interpolate_pair(prev, cur, 0.5, cache_keys=(k, k + 1))
                writer.write(out)
                prev = cur
                n_done += 1
                k += 1
                if n_done % 50 == 0:
                    print(f"    quality pass: {n_done} pairs", flush=True)
            if len(pool) < args.pool:
                pool.append(prev.copy())
        finally:
            try:
                writer.close()
            except Exception:
                pass
            it.close()
        rec["quality_pass_s"] = _round(time.perf_counter() - tq, 2)
        rec["pairs"] = n_done
        rec["encode_hits_after_quality"] = int(getattr(rife, "encode_hits", 0))
        rec["encode_runs_after_quality"] = int(getattr(rife, "encode_runs", 0))

        # ---------------- timing pass (CUDA-resident ring; IO excluded)
        t_tm = time.perf_counter()
        tm = timing_neo_rife(rife, pool, width, height, iters=args.iters, warmup=args.warmup)
        rec.update(tm)
        rec["encode_hits_after_timing"] = int(getattr(rife, "encode_hits", 0))
        rec["encode_runs_after_timing"] = int(getattr(rife, "encode_runs", 0))
        rec["timing_wall_s"] = _round(time.perf_counter() - t_tm, 2)
    except Exception as exc:
        import traceback

        rec["status"] = "error"
        rec["reason"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-4000:]
    finally:
        try:
            rife.close()  # type: ignore[name-defined]
        except Exception:
            pass
        mon.__exit__()
        gpu_stats = mon.summary()

    rec["gpu_stats"] = gpu_stats
    rec["peak_mem_mib"] = gpu_stats.get("peak_mem_mib")
    rec["baseline_mem_mib"] = gpu_stats.get("baseline_mem_mib")
    rec["vram_delta_mib"] = gpu_stats.get("vram_delta_mib")
    rec["avg_power_w"] = gpu_stats.get("avg_power_w")

    if rec.get("status") != "error" and rec.get("pairs"):
        # ---------------- metrics on the lossless prediction stream
        try:
            pv = probe_video(pred_path)
            rec["pred_probe"] = pv
            if pv.get("nb_frames") != rec["pairs"]:
                raise RuntimeError(f"prediction frame count {pv.get('nb_frames')} != pairs {rec['pairs']}")
            t_m = time.perf_counter()
            rec.update(compute_metrics(pred_path, gt_path, width, height, 30.0,
                                       n_frames=rec["pairs"], run_dir=metric_dir))
            rec["metrics_wall_s"] = _round(time.perf_counter() - t_m, 2)
            rec["status"] = "ok"
        except Exception as exc:
            import traceback

            rec["status"] = "error"
            rec["reason"] = f"metrics: {type(exc).__name__}: {exc}"
            rec["traceback"] = traceback.format_exc()[-4000:]

    rec["eval_wall_s"] = _round(time.perf_counter() - t_start, 2)
    rec["measured_at"] = _iso_now()
    if rec.get("status") == "ok" and not args.keep_pred:
        try:
            pred_path.unlink(missing_ok=True)
        except OSError:
            pass
    return rec


# --------------------------------------------------------------------------- output
def load_output(path: Path) -> dict:
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_output(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="neo_rife", choices=["neo_rife", "torch_fp16", "vsmlrt", "tas_kernel"])
    ap.add_argument("--stage", default="stage1")
    ap.add_argument("--hardware", default="5070ti")
    ap.add_argument("--material", default="live_action", choices=sorted(MATERIALS))
    ap.add_argument("--models", default="all", help="comma separated labels or 'all'")
    ap.add_argument("--out", default=str(RESULTS / "stage1_5070ti.json"))
    ap.add_argument("--scale", default="1.0")
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--pool", type=int, default=32)
    ap.add_argument("--max-pairs", type=int, default=0, help="0 = all pairs (normally 449)")
    ap.add_argument("--keep-pred", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args(argv)

    out_path = Path(args.out)
    payload = load_output(out_path)
    if args.models.strip() == "all":
        models = list(LABELS)
    else:
        models = [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = [m for m in models if m not in LABELS]
    if unknown:
        raise SystemExit(f"unknown models: {unknown}")

    # weights_check.json is the source of truth for native runnability.
    check_by_label: dict = {}
    ck = RESULTS / "weights_check.json"
    if ck.is_file():
        for r in json.loads(ck.read_text(encoding="utf-8")).get("weights", []):
            check_by_label[r.get("label")] = r

    mat_cfg = MATERIALS[args.material]
    if args.width <= 0:
        args.width = int(mat_cfg.get("width", 1920))
    if args.height <= 0:
        args.height = int(mat_cfg.get("height", 1080))
    if args.scale != "auto":
        try:
            args.scale = float(args.scale)
        except ValueError:
            pass
    in_f = int(mat_cfg.get("input_frames", 450))
    gt_f = int(mat_cfg.get("gt_frames", 450))
    cmp_p = int(mat_cfg.get("comparison_pairs", 449))

    payload.update({
        "schema": 1,
        "stage": args.stage,
        "backend": args.backend,
        "hardware": args.hardware,
        "material": args.material,
        "hardware_info": hardware_info(args.hardware),
        "software": software_info(),
        "clip": {
            "source": mat_cfg["source"],
            "slice": mat_cfg["slice"],
            "width": args.width, "height": args.height,
            "input_fps": 30.0, "output_fps": 30.0,
            "input_frames": in_f, "gt_frames": gt_f, "comparison_pairs": cmp_p,
            "note": f"even frames 0,2,...,{(in_f - 1) * 2} -> predict odd 1,3,...,{in_f * 2 - 1}; the last odd frame has no following even frame and is not scored",
        },
        "settings": {
            "scale": args.scale, "warmup": args.warmup, "timing_iters": args.iters,
            "timing_frame_pool": args.pool, "max_pairs": args.max_pairs,
        },
        "updated_at": _iso_now(),
        "generated_at": payload.get("generated_at") or _iso_now(),
    })
    results = {r["model"]: r for r in payload.get("results", [])}

    for i, model in enumerate(models, 1):
        if args.skip_existing and model in results and results[model].get("status") == "ok":
            print(f"[{i}/{len(models)}] {model}: skip existing ok", flush=True)
            continue
        print(f"[{i}/{len(models)}] {model} ({args.backend})", flush=True)
        weight_path = REPO_ROOT / "weights" / WEIGHT_FILE[model]
        if args.backend == "neo_rife":
            rec = eval_neo_rife(args, model, weight_path, check_by_label.get(model))
        else:
            rec = {
                "model": model, "weight_file": weight_path.name, "backend": args.backend,
                "hardware": args.hardware, "material": args.material,
                "status": "not_implemented", "reason": f"backend {args.backend} not available in this build",
            }
        print(f"    -> {rec.get('status')} {'' if rec.get('status')=='ok' else rec.get('reason','')}".strip(), flush=True)
        if rec.get("status") == "ok":
            print(
                f"    seq_ms={rec.get('seq_ms')} median={rec.get('seq_ms_median')} "
                f"vmaf={rec.get('vmaf')} psnr={rec.get('psnr_db')} ssim={rec.get('ssim')} "
                f"peak={rec.get('peak_mem_mib')} MiB",
                flush=True,
            )
        results[model] = rec
        ordered = [results[m] for m in LABELS if m in results]
        payload["results"] = ordered
        payload["count"] = len(ordered)
        save_output(out_path, payload)

    payload["results"] = [results[m] for m in LABELS if m in results]
    payload["count"] = len(payload["results"])
    save_output(out_path, payload)
    print(f"wrote {out_path} ({len(payload['results'])} records)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
