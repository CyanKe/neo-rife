"""vs-mlrt (VapourSynth + TensorRT FP16) backend evaluator on the same clip.

Run with the TensorRIFE venv (VapourSynth 73 + vs-mlrt 15.16 + TensorRT 10.16):

    D:\\VSCODE\\TensorRIFE\\.venv\\Scripts\\python.exe benchmarks\\eval_vsmlrt.py ^
        --models 4.25,4.26,4.26_26_heavy --out benchmarks\\results\\stage2_5070ti_vsmlrt.json

Pipeline (the same one the earlier head2head .vpy used):
    ffms2.Source(even_30fps.mkv) -> resize RGBS (matrix 709) -> AddBorders to 64-multiple
    -> vsmlrt.RIFE(multi=2, RIFEModel.v4_26, Backend.TRT(fp16, static_shape)) -> crop 1920x1080
    -> resize YUV420P8 -> write raw YUV to lossless FFV1 -> FFmpeg PSNR/SSIM/libvmaf vs odd GT.

``seq_ms`` is the VapourSynth ``get_frame`` wall time per interpolated (odd) output
frame: it includes the ffms2 decode + RGBS conversion of the VapourSynth graph
(no encoder/disk write IO).  This is the practical vs-mlrt pipeline latency; it is
not a pure kernel-only number and is labelled as such in the record.

The bundled trtexec.exe breaks when ``TRTEXEC_LOG_FILE`` is set (it exits with
garbage and no log), so the vsmlrt backend is created with ``log=False``.  If
vsmlrt's own trtexec command still fails, we fall back to a plain trtexec build
(``--skipInference --fp16 --shapes=input:1x11x1088x1920``) to the exact engine
path vsmlrt expects, then retry.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

VS_BASE = r"D:\VSCODE\TensorRT\runtime\vapoursynth"
if VS_BASE not in os.environ.get("PATH", ""):
    os.environ["PATH"] = (
        os.path.join(VS_BASE, "vs-plugins", "vsmlrt-cuda") + ";"
        + r"D:\VSCODE\TensorRT\runtime\cuda13\bin;" + VS_BASE + ";" + os.environ.get("PATH", "")
    )

import vapoursynth as vs  # noqa: E402
core = vs.core
core.std.LoadPlugin(path=os.path.join(VS_BASE, "vs-plugins", "vstrt.dll"))
core.std.LoadPlugin(path=os.path.join(VS_BASE, "vs-plugins", "ffms2.dll"))
if os.path.join(VS_BASE, "vs-scripts") not in sys.path:
    sys.path.insert(0, os.path.join(VS_BASE, "vs-scripts"))
import vsmlrt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(BENCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_pareto import (  # noqa: E402
    LABELS, WEIGHT_FILE, MATERIALS, WORK, RESULTS,
    raw_frame_iter, compute_metrics, probe_video,
    _iso_now, _round, hardware_info, load_output, save_output,
)

# benchmark label -> vsmlrt RIFEModel enum member / onnx file prefix
VS_MODELS = {
    "4.15_lite": ("v4_15_lite", "rife_v4.15_lite.onnx"),
    "4.17_lite": ("v4_17_lite", "rife_v4.17_lite.onnx"),
    "4.18": ("v4_18", "rife_v4.18.onnx"),
    "4.20": ("v4_20", "rife_v4.20.onnx"),
    "4.22": ("v4_22", "rife_v4.22.onnx"),
    "4.22_lite": ("v4_22_lite", "rife_v4.22_lite.onnx"),
    "4.25_lite": ("v4_25_lite", "rife_v4.25_lite.onnx"),
    "4.25": ("v4_25", "rife_v4.25.onnx"),
    "4.25_heavy": ("v4_25_heavy", "rife_v4.25_heavy.onnx"),
    "4.26": ("v4_26", "rife_v4.26.onnx"),
    "4.26_heavy": ("v4_26_heavy", "rife_v4.26_heavy.onnx"),
}
# vsmlrt's RIFEMerge tile-multiple requirement per model (see vsmlrt.py):
# >=4.26 -> 64, 4.25_lite -> 128, 4.25_heavy -> 64, else 32.
TILE_MULT = {"4.25_lite": 128, "4.25_heavy": 64, "4.26": 64, "4.26_heavy": 64}
MODELS_DIR = Path(vsmlrt.models_path) / "rife"
# Engine cache lives in the repo work dir: the previous long scratch path made
# trtexec fail with "Cannot write to FileStreamWriter" when saving the engine.
VSMLRT_CACHE = WORK / "vsmlrt_cache"
TRTEXEC = Path(vsmlrt.plugins_path) / "vsmlrt-cuda" / "trtexec.exe"


class RawYuvMkvWriter:
    """Pipe YUV420P8 planes from VapourSynth frames into a lossless FFV1 MKV."""

    def __init__(self, path: Path, width: int, height: int, fps: float = 30.0):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.width, self.height = path, width, height
        self.count = 0
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
               "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{width}x{height}", "-r", str(fps),
               "-i", "-", "-an", "-c:v", "ffv1", "-level", "3", "-g", "1", "-slices", "24",
               "-slicecrc", "1", "-pix_fmt", "yuv420p", str(path)]
        self._p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, frame) -> None:
        y = np.frombuffer(frame[0], dtype=np.uint8).reshape(self.height, self.width)
        u = np.frombuffer(frame[1], dtype=np.uint8).reshape(self.height // 2, self.width // 2)
        v = np.frombuffer(frame[2], dtype=np.uint8).reshape(self.height // 2, self.width // 2)
        self._p.stdin.write(y.tobytes()); self._p.stdin.write(u.tobytes()); self._p.stdin.write(v.tobytes())
        self.count += 1

    def close(self):
        try:
            self._p.stdin.close()
        except Exception:
            pass
        err = self._p.stderr.read().decode("utf-8", "replace")
        rc = self._p.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg FFV1 encode failed ({rc}): {err[-500:]}")


def _plain_trtexec_build(cmd: list[str]) -> None:
    """Fallback: build the expected engine with the TensorRT Python API.

    On this machine trtexec computes the engine but then always fails at the
    save step with ``Cannot write to FileStreamWriter`` (tried several dirs).
    The TensorRT Python API (the one TensorRIFE/TensorRT already use) writes the
    same FP16 static engine fine, so use it as the fallback and write to the
    exact ``--saveEngine`` path that vsmlrt asked for.
    """
    save = [a for a in cmd if a.startswith("--saveEngine=")][0].split("=", 1)[1]
    onnx = [a for a in cmd if a.startswith("--onnx=")][0].split("=", 1)[1]
    shapes = [a for a in cmd if a.startswith("--shapes=")][0].split("=", 1)[1]  # input:1x11x1088x1920
    dims = tuple(int(x) for x in shapes.split(":", 1)[1].split("x"))
    if Path(save).is_file() and Path(save).stat().st_size > 1024 * 1024:
        return
    print("    Python TensorRT API build ->", Path(save).name, flush=True)
    tr_root = r"D:\VSCODE\TensorRIFE"
    if tr_root not in sys.path:
        sys.path.insert(0, tr_root)
    from engine import interp  # TensorRIFE's TensorRT bindings

    interp._ensure_gpu_libs()
    trt = interp.trt
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx)):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("ONNX parse failed: " + "; ".join(errs))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    if builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    profile = builder.create_optimization_profile()
    inp_name = network.get_input(0).name
    profile.set_shape(inp_name, dims, dims, dims)
    config.add_optimization_profile(profile)
    t0 = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("build_serialized_network returned None")
    Path(save).parent.mkdir(parents=True, exist_ok=True)
    with open(save, "wb") as f:
        f.write(memoryview(serialized))
    print("    Python TRT engine build ok (%.1fs, %.1f MB)" % (
        time.perf_counter() - t0, Path(save).stat().st_size / 1e6), flush=True)


def _make_rife(padded, model_enum):
    """Call vsmlrt.RIFE; if its trtexec step fails, build with plain trtexec and retry once."""
    backend = vsmlrt.Backend.TRT(
        fp16=True, num_streams=1, static_shape=True, workspace=2048,
        engine_folder=str(VSMLRT_CACHE), log=False,
        custom_env={k: os.environ[k] for k in ("SystemRoot", "PATH", "TEMP", "TMP", "USERPROFILE", "WINDIR", "COMSPEC") if k in os.environ},
    )
    try:
        return vsmlrt.RIFE(padded, multi=2, model=model_enum, backend=backend)
    except subprocess.CalledProcessError as exc:
        _plain_trtexec_build([str(a) for a in exc.cmd])
        backend2 = vsmlrt.Backend.TRT(
            fp16=True, num_streams=1, static_shape=True, workspace=2048,
            engine_folder=str(VSMLRT_CACHE), log=False,
            custom_env={k: os.environ[k] for k in ("SystemRoot", "PATH", "TEMP", "TMP", "USERPROFILE", "WINDIR", "COMSPEC") if k in os.environ},
        )
        return vsmlrt.RIFE(padded, multi=2, model=model_enum, backend=backend2)


def eval_vsmlrt(args, model: str, check_rec: dict | None) -> dict:
    from gpu_monitor import GpuMonitor

    rec: dict = {
        "model": model, "backend": "vsmlrt", "hardware": args.hardware, "material": args.material,
        "status": "pending", "reason": None,
        "note": "vs-mlrt v15.16 (VapourSynth R73 + TensorRT 10.16 monolithic ONNX FP16)",
    }
    if check_rec is not None:
        rec["params_m"] = check_rec.get("params_m")
    if model not in VS_MODELS:
        rec["status"] = "unsupported"
        rec["reason"] = f"vs-mlrt package has no RIFE model for {model}"
        return rec
    enum_name, onnx_name = VS_MODELS[model]
    onnx_path = MODELS_DIR / onnx_name
    if not onnx_path.is_file():
        rec["status"] = "unsupported"
        rec["reason"] = f"ONNX not available in vs-mlrt models dir: {onnx_name}"
        return rec
    if not hasattr(vsmlrt.RIFEModel, enum_name):
        rec["status"] = "unsupported"
        rec["reason"] = f"vsmlrt.RIFEModel has no member {enum_name}"
        return rec
    rec["weight_file"] = onnx_name
    rec["variant"] = enum_name

    mat = MATERIALS[args.material]
    even_path, gt_path = mat["even"], mat["gt"]
    width, height = args.width, args.height
    pred_dir = WORK / "pred" / f"{args.hardware}_vsmlrt_{args.material}"
    pred_path = pred_dir / f"{model}_odd_pred.mkv"
    metric_dir = WORK / "metrics_runs" / f"{args.hardware}_vsmlrt_{args.material}_{model}"
    n_pairs_max = args.max_pairs if args.max_pairs > 0 else 10 ** 9

    t_start = time.perf_counter()
    mon = GpuMonitor(interval_s=0.05)
    mon.__enter__()
    writer = None
    try:
        # 256 MB made VapourSynth thrash and re-run RIFE (~520 ms/frame);
        # the default 4 GB cache gives the true sequential ~37 ms/frame path.
        core.max_cache_size = 4096
        t0 = time.perf_counter()
        src = core.ffms2.Source(source=str(even_path))
        rgb = src.resize.Bicubic(format=vs.RGBS, matrix_in_s="709")
        mult = TILE_MULT.get(model, 32)
        pad_w, pad_h = (-width) % mult, (-height) % mult
        pad_multiple = mult
        padded = core.std.AddBorders(rgb, right=pad_w, bottom=pad_h) if (pad_w or pad_h) else rgb
        enum = getattr(vsmlrt.RIFEModel, enum_name)
        res = _make_rife(padded, enum)
        if pad_w or pad_h:
            res = core.std.CropRel(res, right=pad_w, bottom=pad_h)
        yuv = res.resize.Bicubic(format=vs.YUV420P8, matrix_s="709")
        rec["engine_ready_s"] = _round(time.perf_counter() - t0, 2)

        # ---- warmup / first 20 pairs (also written) ----
        writer = RawYuvMkvWriter(pred_path, width, height, fps=30.0)
        tq = time.perf_counter()
        n_warm = min(20, n_pairs_max)
        for k in range(n_warm):
            f = yuv.get_frame(2 * k + 1)
            writer.write(f)
        rec["warmup_pairs"] = n_warm

        # ---- timed sequential pass (odd interpolated frames) ----
        times = []
        k = n_warm
        while k < n_pairs_max and k < 449:
            t1 = time.perf_counter()
            f = yuv.get_frame(2 * k + 1)
            times.append((time.perf_counter() - t1) * 1000.0)
            writer.write(f)
            k += 1
            if k % 50 == 0:
                print(f"    pass: {k} interp frames", flush=True)
        rec["quality_pass_s"] = _round(time.perf_counter() - tq, 2)
        rec["pairs"] = writer.count
        writer.close(); writer = None
        del yuv, res, padded, rgb, src

        ts = sorted(times)
        p95 = ts[min(len(ts) - 1, int(0.95 * len(ts)))] if ts else None
        rec.update({
            "seq_ms": _round(sum(times) / len(times), 3) if times else None,
            "seq_ms_median": _round(statistics.median(times), 3) if times else None,
            "seq_ms_min": _round(min(times), 3) if times else None,
            "seq_ms_p95": _round(p95, 3) if ts else None,
            "seq_ms_max": _round(max(times), 3) if times else None,
            "seq_ms_std": _round(statistics.pstdev(times), 3) if times else None,
            "timing_iters": len(times),
            "timing_warmup": n_warm,
            "timing_source": "VapourSynth get_frame wall time per interpolated (odd) output frame: includes ffms2 decode + RGBS conversion of the VapourSynth graph; RIFE TRT FP16 inference is inside. No encoder/disk-write IO. Not a pure-kernel number.",
        })
    except Exception as exc:
        rec["status"] = "error"
        rec["reason"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-4000:]
    finally:
        if writer is not None:
            try:
                writer.close()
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="stage2")
    ap.add_argument("--hardware", default="5070ti")
    ap.add_argument("--material", default="live_action")
    ap.add_argument("--models", default="all")
    ap.add_argument("--out", default=str(RESULTS / "stage2_5070ti_vsmlrt.json"))
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--keep-pred", action="store_true")
    args = ap.parse_args(argv)

    out_path = Path(args.out)
    payload = load_output(out_path)
    models = list(LABELS) if args.models.strip() == "all" else [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = [m for m in models if m not in LABELS]
    if unknown:
        raise SystemExit(f"unknown models: {unknown}")

    check_by_label: dict = {}
    ck = RESULTS / "weights_check.json"
    if ck.is_file():
        for r in json.loads(ck.read_text(encoding="utf-8")).get("weights", []):
            check_by_label[r.get("label")] = r

    payload.update({
        "schema": 1, "stage": args.stage, "backend": "vsmlrt",
        "hardware": args.hardware, "material": args.material,
        "hardware_info": hardware_info(args.hardware),
        "software": {"python": sys.version.split()[0], "vs": str(getattr(vs, "__version__", "")), "vsmlrt": vsmlrt.__version__},
        "clip": {
            "source": MATERIALS[args.material]["source"], "slice": MATERIALS[args.material]["slice"],
            "width": args.width, "height": args.height, "input_fps": 30.0, "output_fps": 30.0,
            "input_frames": 450, "gt_frames": 450, "comparison_pairs": 449,
            "note": "even frames 0,2,...,898 -> predict odd 1,3,...,899; the last odd frame (899) has no following even frame and is not scored",
        },
        "settings": {
            "scale": 1.0, "multi": 2, "fp16": True, "static_shape": True, "workspace": 2048,
            "pad": "right/bottom zero-padding to the vsmlrt tile-multiple per model (32/64/128; usually 1920x1088, 4.25_lite 1920x1152) then crop",
            "engine_folder": str(VSMLRT_CACHE), "num_streams": 1,
            "note": "vs-mlrt v15.16 RIFE on VapourSynth R73, TensorRT 10.16 monolithic ONNX FP16; "
                    "seq_ms is VapourSynth get_frame wall time (includes ffms2 decode + RGBS conversion).",
        },
        "updated_at": _iso_now(), "generated_at": payload.get("generated_at") or _iso_now(),
    })
    results = {r["model"]: r for r in payload.get("results", [])}

    for i, model in enumerate(models, 1):
        print(f"[{i}/{len(models)}] {model} (vsmlrt)", flush=True)
        rec = eval_vsmlrt(args, model, check_by_label.get(model))
        print(f"    -> {rec.get('status')} {'' if rec.get('status')=='ok' else rec.get('reason','')}".strip(), flush=True)
        if rec.get("status") == "ok":
            print(
                f"    seq_ms={rec.get('seq_ms')} median={rec.get('seq_ms_median')} "
                f"vmaf={rec.get('vmaf')} psnr={rec.get('psnr_db')} ssim={rec.get('ssim')} "
                f"peak={rec.get('peak_mem_mib')} MiB", flush=True,
            )
        results[model] = rec
        payload["results"] = [results[m] for m in LABELS if m in results]
        payload["count"] = len(payload["results"])
        save_output(out_path, payload)

    payload["results"] = [results[m] for m in LABELS if m in results]
    payload["count"] = len(payload["results"])
    save_output(out_path, payload)
    print(f"wrote {out_path} ({len(payload['results'])} records)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
