"""DAVIS-90 multi-scene continuous video VFI benchmark evaluator.

Evaluates all 90 continuous sequences in DAVIS-2017/DAVIS-90 (6,208 frames total,
3,029 odd-frame ground-truth pairs across diverse motion/occlusion scenes):
  even frames f[0], f[2], ... -> interpolate odd frames f[1], f[3], ...

Metrics per scene and across all 90 scenes (macro-average & frame-weighted):
* RGB PSNR (dB) and 11x11 Gaussian RGB SSIM (``metrics_vfi.py``, zero-diff vs skimage)
* VMAF via FFmpeg ``libvmaf`` using TensorVMAF's ``vmaf_v1.0.16_3d0h.json`` (parallel
  worker pool feeding lossless rawvideo; odd-width scenes like ``cat-girl`` 911x480
  use ``yuv444p`` so no pixel is cropped)
* Pure CUDA-resident sequential latency ``seq_ms`` (854x480, cache-reusing), peak
  VRAM and average GPU power.

Supports backends: ``neo_rife``, ``torch_fp16``, ``tas_kernel``.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(BENCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_pareto import (  # noqa: E402
    LABELS, WEIGHT_FILE, WORK, RESULTS, TENSORVMAF_MODELS,
    choose_vmaf_model, timing_neo_rife,
    _iso_now, _round, hardware_info, software_info, load_output, save_output,
)
from metrics_vfi import psnr_ssim_rgb  # noqa: E402

# Prevent OpenCV internal thread oversubscription when we parallelize across frames.
cv2.setNumThreads(1)

DAVIS_SEQ_ROOT = WORK / "datasets" / "davis90" / "Davis90"


def discover_scenes() -> list[dict]:
    if not DAVIS_SEQ_ROOT.is_dir():
        raise FileNotFoundError(f"DAVIS-90 directory not found: {DAVIS_SEQ_ROOT}")
    scenes: list[dict] = []
    for entry in sorted(DAVIS_SEQ_ROOT.iterdir()):
        if not entry.is_dir():
            continue
        files = sorted(
            p for p in entry.iterdir()
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
        )
        if len(files) < 3:
            continue
        im0 = cv2.imread(str(files[0]), cv2.IMREAD_COLOR)
        if im0 is None:
            raise RuntimeError(f"Failed to read {files[0]}")
        h, w = im0.shape[:2]
        n_pairs = (len(files) - 1) // 2
        scenes.append({
            "name": entry.name,
            "files": files,
            "width": w,
            "height": h,
            "n_frames": len(files),
            "n_pairs": n_pairs,
        })
    # Group by (width, height) so resolution-bound backends only build once per shape.
    scenes.sort(key=lambda s: (0 if (s["width"], s["height"]) == (854, 480) else 1, s["width"], s["height"], s["name"]))
    return scenes


def _read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"cv2.imread failed: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _run_vmaf_one(task: dict, vmaf_model_src: Path, n_threads: int) -> tuple[str, float | None, str | None]:
    name = task["name"]
    pred_raw: Path = task["pred_raw"]
    gt_raw: Path = task["gt_raw"]
    w, h = task["width"], task["height"]
    run_dir: Path = task["run_dir"]
    run_dir.mkdir(parents=True, exist_ok=True)
    local_model = run_dir / "active_model.json"
    shutil.copyfile(vmaf_model_src, local_model)

    pix_fmt = "yuv420p" if (w % 2 == 0 and h % 2 == 0) else "yuv444p"
    vmaf_json = run_dir / "vmaf.json"
    nul = "NUL" if os.name == "nt" else "-"
    graph = (
        f"[0:v]format={pix_fmt}[dist];[1:v]format={pix_fmt}[ref];"
        f"[dist][ref]libvmaf=model=path=active_model.json:n_threads={n_threads}:n_subsample=1:"
        f"log_path={vmaf_json.name}:log_fmt=json"
    )
    try:
        cp = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostats", "-nostdin", "-y",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "30", "-i", str(pred_raw),
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "30", "-i", str(gt_raw),
                "-lavfi", graph, "-f", "null", nul,
            ],
            cwd=str(run_dir),
            capture_output=True,
            text=True,
        )
        if cp.returncode != 0 or not vmaf_json.is_file():
            return name, None, f"libvmaf rc={cp.returncode}: {cp.stderr[-400:]}"
        vj = json.loads(vmaf_json.read_text(encoding="utf-8"))
        mean_val = vj.get("pooled_metrics", {}).get("vmaf", {}).get("mean")
        return name, float(mean_val) if mean_val is not None else None, None
    finally:
        pred_raw.unlink(missing_ok=True)
        gt_raw.unlink(missing_ok=True)
        shutil.rmtree(run_dir, ignore_errors=True)


def _compute_all_vmaf(vmaf_tasks: list[dict], workers: int = 8) -> tuple[dict[str, float], str, str]:
    vmaf_model, vmaf_why = choose_vmaf_model(854, 480, 30.0)
    model_src = TENSORVMAF_MODELS / vmaf_model
    if not model_src.is_file():
        raise FileNotFoundError(f"TensorVMAF model not found: {model_src}")

    n_threads = max(1, (os.cpu_count() or 8) // max(workers, 1))
    scores: dict[str, float] = {}
    errors: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_vmaf_one, t, model_src, n_threads) for t in vmaf_tasks]
        for fut in concurrent.futures.as_completed(futs):
            name, val, err = fut.result()
            if err is not None or val is None:
                errors.append(f"{name}: {err}")
            else:
                scores[name] = val
    if errors:
        raise RuntimeError(f"VMAF failed on {len(errors)} scenes; first: {errors[0]}")
    return scores, vmaf_model, vmaf_why


def _finalize_scene_stats(per_scene: dict[str, dict], vmaf_scores: dict[str, float] | None,
                          vmaf_model: str | None, vmaf_why: str | None) -> dict:
    if vmaf_scores is not None:
        for name, val in vmaf_scores.items():
            per_scene[name]["vmaf"] = _round(val, 4)

    n_scenes = len(per_scene)
    total_pairs = sum(int(s["n_pairs"]) for s in per_scene.values())
    macro_psnr = sum(s["psnr_db"] for s in per_scene.values()) / n_scenes
    macro_ssim = sum(s["ssim"] for s in per_scene.values()) / n_scenes
    fw_psnr = sum(s["psnr_db"] * s["n_pairs"] for s in per_scene.values()) / total_pairs
    fw_ssim = sum(s["ssim"] * s["n_pairs"] for s in per_scene.values()) / total_pairs

    out = {
        "scenes_evaluated": n_scenes,
        "pairs": total_pairs,
        "psnr_db": _round(macro_psnr, 4),
        "ssim": _round(macro_ssim, 6),
        "frame_weighted_psnr_db": _round(fw_psnr, 4),
        "frame_weighted_ssim": _round(fw_ssim, 6),
    }
    if vmaf_scores is not None:
        macro_vmaf = sum(vmaf_scores[n] for n in per_scene) / n_scenes
        fw_vmaf = sum(vmaf_scores[n] * per_scene[n]["n_pairs"] for n in per_scene) / total_pairs
        out["vmaf"] = _round(macro_vmaf, 4)
        out["frame_weighted_vmaf"] = _round(fw_vmaf, 4)
        out["vmaf_model"] = vmaf_model
        out["vmaf_model_rule"] = vmaf_why
        out["vmaf_engine"] = "ffmpeg 9.1 libvmaf (CPU)"
    return out


def eval_neo_davis(args, model: str, weight_path: Path, scenes: list[dict], check_rec: dict | None) -> dict:
    from neo_rife import NeoRife
    from gpu_monitor import GpuMonitor

    rec: dict = {
        "model": model, "weight_file": weight_path.name,
        "backend": "neo_rife", "hardware": args.hardware, "material": "davis90",
        "timing_resolution": "854x480", "scale": 1.0,
        "status": "pending", "reason": None,
    }
    if check_rec is not None:
        rec["params_m"] = check_rec.get("params_m")
    if check_rec is not None and check_rec.get("neo_rife_runnable") is False:
        rec["status"] = "unsupported"
        rec["reason"] = "NeoRIFE v0.2 exporter unsupported: " + str(check_rec.get("spec_error"))[:240]
        return rec

    tmp_root = WORK / "davis_tmp" / f"{args.hardware}_neo_rife_{model}"
    cache_dir = WORK / "trt_cache"

    t_start = time.perf_counter()
    mon = GpuMonitor(interval_s=0.05)
    mon.__enter__()
    rife = None
    per_scene: dict[str, dict] = {}
    vmaf_tasks: list[dict] = []
    pool_480: list[np.ndarray] = []
    try:
        t0 = time.perf_counter()
        rife = NeoRife(weight_path, scale=1.0, cache_dir=cache_dir)
        rec["engine_ready_s"] = _round(time.perf_counter() - t0, 2)

        tq = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as mpool:
            for sc in scenes:
                rife.invalidate_cache()
                name, w, h = sc["name"], sc["width"], sc["height"]
                files = sc["files"]
                n_pairs = sc["n_pairs"]
                futs: list[concurrent.futures.Future] = []

                pred_raw = tmp_root / f"{name}_pred.raw"
                gt_raw = tmp_root / f"{name}_gt.raw"
                if not args.no_vmaf:
                    pred_raw.parent.mkdir(parents=True, exist_ok=True)
                    fp = open(pred_raw, "wb")
                    fg = open(gt_raw, "wb")
                else:
                    fp = fg = None
                try:
                    prev = _read_rgb(files[0])
                    if (w, h) == (854, 480) and len(pool_480) < args.pool:
                        pool_480.append(prev.copy())
                    for k in range(n_pairs):
                        gt = _read_rgb(files[2 * k + 1])
                        nxt = _read_rgb(files[2 * k + 2])
                        if (w, h) == (854, 480) and len(pool_480) < args.pool:
                            pool_480.append(nxt.copy())
                        pred = rife.interpolate_pair(prev, nxt, 0.5, cache_keys=(k, k + 1))
                        futs.append(mpool.submit(psnr_ssim_rgb, pred, gt))
                        if fp is not None and fg is not None:
                            fp.write(np.ascontiguousarray(pred).tobytes())
                            fg.write(np.ascontiguousarray(gt).tobytes())
                        prev = nxt
                finally:
                    if fp is not None:
                        fp.close()
                    if fg is not None:
                        fg.close()

                pairs_res = [f.result() for f in futs]
                psnrs = [r[0] for r in pairs_res]
                ssims = [r[1] for r in pairs_res]
                per_scene[name] = {
                    "width": w, "height": h, "n_pairs": n_pairs,
                    "psnr_db": _round(sum(psnrs) / len(psnrs), 4),
                    "ssim": _round(sum(ssims) / len(ssims), 6),
                }
                if not args.no_vmaf:
                    vmaf_tasks.append({
                        "name": name, "pred_raw": pred_raw, "gt_raw": gt_raw,
                        "width": w, "height": h, "run_dir": tmp_root / f"vmaf_{name}",
                    })
        rec["quality_pass_s"] = _round(time.perf_counter() - tq, 2)

        rife.invalidate_cache()
        tm = timing_neo_rife(rife, pool_480, 854, 480, iters=args.iters, warmup=args.warmup)
        rec.update(tm)
    except Exception as exc:
        rec["status"] = "error"
        rec["reason"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-3000:]
    finally:
        if rife is not None:
            try:
                rife.close()
            except Exception:
                pass
        mon.__exit__()
        gpu_stats = mon.summary()

    rec["gpu_stats"] = gpu_stats
    rec["peak_mem_mib"] = gpu_stats.get("peak_mem_mib")
    rec["vram_delta_mib"] = gpu_stats.get("vram_delta_mib")
    rec["avg_power_w"] = gpu_stats.get("avg_power_w")

    if rec.get("status") != "error":
        try:
            tm0 = time.perf_counter()
            if not args.no_vmaf:
                vmaf_scores, vmaf_model, vmaf_why = _compute_all_vmaf(vmaf_tasks, workers=args.vmaf_workers)
            else:
                vmaf_scores = vmaf_model = vmaf_why = None
            rec.update(_finalize_scene_stats(per_scene, vmaf_scores, vmaf_model, vmaf_why))
            rec["per_scene"] = per_scene
            rec["vmaf_wall_s"] = _round(time.perf_counter() - tm0, 2)
            rec["status"] = "ok"
        except Exception as exc:
            rec["status"] = "error"
            rec["reason"] = f"vmaf: {type(exc).__name__}: {exc}"
            rec["traceback"] = traceback.format_exc()[-3000:]
    shutil.rmtree(tmp_root, ignore_errors=True)
    rec["eval_wall_s"] = _round(time.perf_counter() - t_start, 2)
    rec["measured_at"] = _iso_now()
    return rec


def eval_torch_davis(args, model: str, weight_path: Path, scenes: list[dict], check_rec: dict | None) -> dict:
    import torch
    from gpu_monitor import GpuMonitor
    from torch_rife_backend import TorchRife

    rec: dict = {
        "model": model, "weight_file": weight_path.name,
        "backend": "torch_fp16", "hardware": args.hardware, "material": "davis90",
        "timing_resolution": "854x480", "scale": 1.0,
        "status": "pending", "reason": None,
    }
    if check_rec is not None:
        rec["params_m"] = check_rec.get("params_m")

    def to_t(frame: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(frame)).to("cuda").permute(2, 0, 1).unsqueeze(0).float().div_(255.0).half()

    def to_f(out: torch.Tensor) -> np.ndarray:
        return out[0].detach().clamp(0.0, 1.0).permute(1, 2, 0).mul(255.0).round().to(torch.uint8).cpu().numpy()

    tmp_root = WORK / "davis_tmp" / f"{args.hardware}_torch_fp16_{model}"

    t_start = time.perf_counter()
    mon = GpuMonitor(interval_s=0.05)
    mon.__enter__()
    tr = None
    per_scene: dict[str, dict] = {}
    vmaf_tasks: list[dict] = []
    pool_480: list[np.ndarray] = []
    try:
        t0 = time.perf_counter()
        tr = TorchRife(weight_path, device="cuda", dtype=torch.float16)
        rec["engine_ready_s"] = _round(time.perf_counter() - t0, 2)

        tq = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as mpool:
            for sc in scenes:
                name, w, h = sc["name"], sc["width"], sc["height"]
                files = sc["files"]
                n_pairs = sc["n_pairs"]
                futs: list[concurrent.futures.Future] = []

                pred_raw = tmp_root / f"{name}_pred.raw"
                gt_raw = tmp_root / f"{name}_gt.raw"
                if not args.no_vmaf:
                    pred_raw.parent.mkdir(parents=True, exist_ok=True)
                    fp = open(pred_raw, "wb")
                    fg = open(gt_raw, "wb")
                else:
                    fp = fg = None
                try:
                    prev = _read_rgb(files[0])
                    prev_t = to_t(prev)
                    if (w, h) == (854, 480) and len(pool_480) < args.pool:
                        pool_480.append(prev.copy())
                    for k in range(n_pairs):
                        gt = _read_rgb(files[2 * k + 1])
                        nxt = _read_rgb(files[2 * k + 2])
                        if (w, h) == (854, 480) and len(pool_480) < args.pool:
                            pool_480.append(nxt.copy())
                        nxt_t = to_t(nxt)
                        with torch.inference_mode():
                            out = tr.interpolate(prev_t, nxt_t, 0.5)
                        pred = to_f(out)
                        del out
                        futs.append(mpool.submit(psnr_ssim_rgb, pred, gt))
                        if fp is not None and fg is not None:
                            fp.write(np.ascontiguousarray(pred).tobytes())
                            fg.write(np.ascontiguousarray(gt).tobytes())
                        prev_t = nxt_t
                    del prev_t
                finally:
                    if fp is not None:
                        fp.close()
                    if fg is not None:
                        fg.close()

                pairs_res = [f.result() for f in futs]
                psnrs = [r[0] for r in pairs_res]
                ssims = [r[1] for r in pairs_res]
                per_scene[name] = {
                    "width": w, "height": h, "n_pairs": n_pairs,
                    "psnr_db": _round(sum(psnrs) / len(psnrs), 4),
                    "ssim": _round(sum(ssims) / len(ssims), 6),
                }
                if not args.no_vmaf:
                    vmaf_tasks.append({
                        "name": name, "pred_raw": pred_raw, "gt_raw": gt_raw,
                        "width": w, "height": h, "run_dir": tmp_root / f"vmaf_{name}",
                    })
        rec["quality_pass_s"] = _round(time.perf_counter() - tq, 2)

        pool_t = [to_t(f) for f in pool_480]
        n = len(pool_t)
        for i in range(args.warmup):
            with torch.inference_mode():
                _ = tr.interpolate(pool_t[i % n], pool_t[(i + 1) % n], 0.5)
        torch.cuda.synchronize()
        times = []
        for i in range(args.iters):
            a, b = pool_t[i % n], pool_t[(i + 1) % n]
            ts0 = time.perf_counter()
            with torch.inference_mode():
                _ = tr.interpolate(a, b, 0.5)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - ts0) * 1000.0)
        ts = sorted(times)
        rec.update({
            "seq_ms": _round(sum(times) / len(times), 3),
            "seq_ms_median": _round(statistics.median(times), 3),
            "seq_ms_p95": _round(ts[min(len(ts) - 1, int(0.95 * len(ts)))], 3),
            "timing_iters": len(times),
        })
    except Exception as exc:
        rec["status"] = "error"
        rec["reason"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-3000:]
    finally:
        try:
            del tr
            torch.cuda.empty_cache()
        except Exception:
            pass
        mon.__exit__()
        gpu_stats = mon.summary()

    rec["gpu_stats"] = gpu_stats
    rec["peak_mem_mib"] = gpu_stats.get("peak_mem_mib")
    rec["vram_delta_mib"] = gpu_stats.get("vram_delta_mib")
    rec["avg_power_w"] = gpu_stats.get("avg_power_w")

    if rec.get("status") != "error":
        try:
            tm0 = time.perf_counter()
            if not args.no_vmaf:
                vmaf_scores, vmaf_model, vmaf_why = _compute_all_vmaf(vmaf_tasks, workers=args.vmaf_workers)
            else:
                vmaf_scores = vmaf_model = vmaf_why = None
            rec.update(_finalize_scene_stats(per_scene, vmaf_scores, vmaf_model, vmaf_why))
            rec["per_scene"] = per_scene
            rec["vmaf_wall_s"] = _round(time.perf_counter() - tm0, 2)
            rec["status"] = "ok"
        except Exception as exc:
            rec["status"] = "error"
            rec["reason"] = f"vmaf: {type(exc).__name__}: {exc}"
            rec["traceback"] = traceback.format_exc()[-3000:]
    shutil.rmtree(tmp_root, ignore_errors=True)
    rec["eval_wall_s"] = _round(time.perf_counter() - t_start, 2)
    rec["measured_at"] = _iso_now()
    return rec


def eval_tas_davis(args, model: str, weight_path: Path, scenes: list[dict], check_rec: dict | None) -> dict:
    import torch
    import tas_kernels
    import tas_kernels.rife as tr
    from gpu_monitor import GpuMonitor
    from eval_tas_kernel import TAS_VARIANTS, _load_state_dict, _to_tensor, _out_to_frame

    rec: dict = {
        "model": model, "weight_file": weight_path.name,
        "backend": "tas_kernel", "hardware": args.hardware, "material": "davis90",
        "timing_resolution": "854x480", "scale": 1.0,
        "status": "pending", "reason": None,
        "tas_kernels_version": getattr(tas_kernels, "__version__", None),
    }
    if check_rec is not None:
        rec["params_m"] = check_rec.get("params_m")
    variant = TAS_VARIANTS.get(model)
    if variant is None:
        rec["status"] = "unsupported"
        rec["reason"] = f"tas-kernels has no variant for {model}"
        return rec
    rec["variant"] = variant

    tmp_root = WORK / "davis_tmp" / f"{args.hardware}_tas_kernel_{model}"

    t_start = time.perf_counter()
    mon = GpuMonitor(interval_s=0.05)
    mon.__enter__()
    sd = None
    model_obj = None
    cur_shape: tuple[int, int] | None = None
    per_scene: dict[str, dict] = {}
    vmaf_tasks: list[dict] = []
    pool_480: list[np.ndarray] = []
    try:
        t0 = time.perf_counter()
        sd = _load_state_dict(weight_path)
        model_obj = tr.RifeModel(sd, 480, 854, half=True, variant=variant)
        cur_shape = (854, 480)
        rec["engine_ready_s"] = _round(time.perf_counter() - t0, 2)

        tq = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as mpool:
            for sc in scenes:
                name, w, h = sc["name"], sc["width"], sc["height"]
                if cur_shape != (w, h):
                    del model_obj
                    torch.cuda.empty_cache()
                    model_obj = tr.RifeModel(sd, h, w, half=True, variant=variant)
                    cur_shape = (w, h)
                dtype = model_obj.dtype
                files = sc["files"]
                n_pairs = sc["n_pairs"]
                futs: list[concurrent.futures.Future] = []

                pred_raw = tmp_root / f"{name}_pred.raw"
                gt_raw = tmp_root / f"{name}_gt.raw"
                if not args.no_vmaf:
                    pred_raw.parent.mkdir(parents=True, exist_ok=True)
                    fp = open(pred_raw, "wb")
                    fg = open(gt_raw, "wb")
                else:
                    fp = fg = None
                try:
                    prev = _read_rgb(files[0])
                    if (w, h) == (854, 480) and len(pool_480) < args.pool:
                        pool_480.append(prev.copy())
                    with torch.inference_mode():
                        model_obj.reset(_to_tensor(prev, dtype))
                    for k in range(n_pairs):
                        gt = _read_rgb(files[2 * k + 1])
                        nxt = _read_rgb(files[2 * k + 2])
                        if (w, h) == (854, 480) and len(pool_480) < args.pool:
                            pool_480.append(nxt.copy())
                        with torch.inference_mode():
                            model_obj.pair(_to_tensor(nxt, dtype))
                            out = model_obj.flow(0.5)
                        if isinstance(out, (list, tuple)):
                            out = out[0]
                        pred = _out_to_frame(out)
                        del out
                        futs.append(mpool.submit(psnr_ssim_rgb, pred, gt))
                        if fp is not None and fg is not None:
                            fp.write(np.ascontiguousarray(pred).tobytes())
                            fg.write(np.ascontiguousarray(gt).tobytes())
                finally:
                    if fp is not None:
                        fp.close()
                    if fg is not None:
                        fg.close()

                pairs_res = [f.result() for f in futs]
                psnrs = [r[0] for r in pairs_res]
                ssims = [r[1] for r in pairs_res]
                per_scene[name] = {
                    "width": w, "height": h, "n_pairs": n_pairs,
                    "psnr_db": _round(sum(psnrs) / len(psnrs), 4),
                    "ssim": _round(sum(ssims) / len(ssims), 6),
                }
                if not args.no_vmaf:
                    vmaf_tasks.append({
                        "name": name, "pred_raw": pred_raw, "gt_raw": gt_raw,
                        "width": w, "height": h, "run_dir": tmp_root / f"vmaf_{name}",
                    })
        rec["quality_pass_s"] = _round(time.perf_counter() - tq, 2)

        if cur_shape != (854, 480):
            del model_obj
            torch.cuda.empty_cache()
            model_obj = tr.RifeModel(sd, 480, 854, half=True, variant=variant)
            cur_shape = (854, 480)
        dtype = model_obj.dtype
        pool_t = [_to_tensor(f, dtype) for f in pool_480]
        n = len(pool_t)
        out_buf = torch.empty((1, 3, 480, 854), device="cuda", dtype=dtype)
        with torch.inference_mode():
            model_obj.reset(pool_t[0])
            for i in range(1, args.warmup + 1):
                model_obj.pair(pool_t[i % n])
                model_obj.flow(0.5, out=out_buf)
        torch.cuda.synchronize()
        times = []
        g = 1 + args.warmup
        with torch.inference_mode():
            for _ in range(args.iters):
                ts0 = time.perf_counter()
                model_obj.pair(pool_t[g % n])
                model_obj.flow(0.5, out=out_buf)
                torch.cuda.synchronize()
                times.append((time.perf_counter() - ts0) * 1000.0)
                g += 1
        ts = sorted(times)
        rec.update({
            "seq_ms": _round(sum(times) / len(times), 3),
            "seq_ms_median": _round(statistics.median(times), 3),
            "seq_ms_p95": _round(ts[min(len(ts) - 1, int(0.95 * len(ts)))], 3),
            "timing_iters": len(times),
        })
    except Exception as exc:
        rec["status"] = "error"
        rec["reason"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-3000:]
    finally:
        try:
            del model_obj, sd
            torch.cuda.empty_cache()
        except Exception:
            pass
        mon.__exit__()
        gpu_stats = mon.summary()

    rec["gpu_stats"] = gpu_stats
    rec["peak_mem_mib"] = gpu_stats.get("peak_mem_mib")
    rec["vram_delta_mib"] = gpu_stats.get("vram_delta_mib")
    rec["avg_power_w"] = gpu_stats.get("avg_power_w")

    if rec.get("status") != "error":
        try:
            tm0 = time.perf_counter()
            if not args.no_vmaf:
                vmaf_scores, vmaf_model, vmaf_why = _compute_all_vmaf(vmaf_tasks, workers=args.vmaf_workers)
            else:
                vmaf_scores = vmaf_model = vmaf_why = None
            rec.update(_finalize_scene_stats(per_scene, vmaf_scores, vmaf_model, vmaf_why))
            rec["per_scene"] = per_scene
            rec["vmaf_wall_s"] = _round(time.perf_counter() - tm0, 2)
            rec["status"] = "ok"
        except Exception as exc:
            rec["status"] = "error"
            rec["reason"] = f"vmaf: {type(exc).__name__}: {exc}"
            rec["traceback"] = traceback.format_exc()[-3000:]
    shutil.rmtree(tmp_root, ignore_errors=True)
    rec["eval_wall_s"] = _round(time.perf_counter() - t_start, 2)
    rec["measured_at"] = _iso_now()
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="neo_rife", choices=["neo_rife", "torch_fp16", "tas_kernel"])
    ap.add_argument("--hardware", default="5070ti")
    ap.add_argument("--models", default="all")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--pool", type=int, default=32)
    ap.add_argument("--vmaf-workers", type=int, default=8)
    ap.add_argument("--no-vmaf", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    scenes = discover_scenes()
    out_path = Path(args.out) if args.out else (RESULTS / f"davis90_{args.hardware}_{args.backend}.json")
    models = list(LABELS) if args.models.strip() == "all" else [m.strip() for m in args.models.split(",") if m.strip()]

    check_by_label = {}
    ck = RESULTS / "weights_check.json"
    if ck.is_file():
        for r in json.loads(ck.read_text(encoding="utf-8")).get("weights", []):
            check_by_label[r.get("label")] = r

    payload = load_output(out_path)
    payload.update({
        "schema": 1,
        "stage": "davis90",
        "backend": args.backend,
        "hardware": args.hardware,
        "material": "davis90",
        "hardware_info": hardware_info(args.hardware),
        "software": software_info(),
        "dataset": {
            "name": "DAVIS-90",
            "source": "zhengqp/video_interpolation/test/Davis90.zip",
            "scenes": len(scenes),
            "total_frames": sum(s["n_frames"] for s in scenes),
            "total_odd_pairs": sum(s["n_pairs"] for s in scenes),
            "metric_definition": "Macro-average across 90 scenes; RGB PSNR & 11x11 Gaussian RGB SSIM (valid border) + TensorVMAF v1.0.16_3d0h",
        },
        "settings": {"scale": 1.0, "warmup": args.warmup, "timing_iters": args.iters, "timing_resolution": "854x480"},
        "updated_at": _iso_now(),
        "generated_at": payload.get("generated_at") or _iso_now(),
    })
    results = {r["model"]: r for r in payload.get("results", [])}

    fn = {"neo_rife": eval_neo_davis, "torch_fp16": eval_torch_davis, "tas_kernel": eval_tas_davis}[args.backend]
    for i, model in enumerate(models, 1):
        if args.skip_existing and model in results and results[model].get("status") == "ok":
            print(f"[{i}/{len(models)}] {model}: skip ok", flush=True)
            continue
        print(f"[{i}/{len(models)}] {model} (davis90 / {args.backend})", flush=True)
        wp = REPO_ROOT / "weights" / WEIGHT_FILE[model]
        rec = fn(args, model, wp, scenes, check_by_label.get(model))
        if rec.get("status") == "ok":
            print(
                f"    -> ok seq_ms={rec.get('seq_ms')} vmaf={rec.get('vmaf')} "
                f"psnr={rec.get('psnr_db')} ssim={rec.get('ssim')} ({rec.get('eval_wall_s')}s)",
                flush=True,
            )
        else:
            print(f"    -> {rec.get('status')} {rec.get('reason', '')}", flush=True)
        results[model] = rec
        payload["results"] = [results[m] for m in LABELS if m in results]
        payload["count"] = len(payload["results"])
        save_output(out_path, payload)

    print(f"wrote {out_path} ({payload['count']} records)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
