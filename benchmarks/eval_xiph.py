"""Canonical Xiph-2K / Xiph-4K-Crop / Native Xiph-4K VFI benchmark evaluator.

Evaluates all 8 standard Niklaus Xiph sequences (49 odd pairs per clip = 392 pairs total):
  BoxingPractice, Crosswalk, DrivingPOV, FoodMarket, FoodMarket2,
  RitualDance, SquareAndTimelapse, Tango

Protocols:
* ``xiph_2k``      -- 2048x1080 area-resized (paper "Xiph-2K"), scale=1.0, TensorVMAF v1.0.16_3d0h
* ``xiph_4k_crop`` -- 2048x1080 center-cropped from 4K (paper "Xiph-4K"), scale=1.0, TensorVMAF v1.0.16_3d0h
* ``xiph_4k``      -- 4096x2160 native 4K, scale=auto (0.5), TensorVMAF v1.0.16_1d5h_2160

Backends: ``neo_rife``, ``torch_fp16``, ``tas_kernel``.
Each clip is evaluated cleanly with cache reset between clips; per-clip and
overall 8-clip macro-average VMAF / PSNR / SSIM are saved to JSON.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(BENCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_pareto import (  # noqa: E402
    LABELS, WEIGHT_FILE, WORK, RESULTS,
    RawMkvWriter, raw_frame_iter, compute_metrics, timing_neo_rife,
    _iso_now, _round, hardware_info, software_info, load_output, save_output,
)
from fetch_xiph import CLIPS, XIPH_ROOT  # noqa: E402

PROTOCOLS = {
    "xiph_2k": {"subdir": "2k", "width": 2048, "height": 1080, "default_scale": "1.0"},
    "xiph_4k_crop": {"subdir": "4k_crop", "width": 2048, "height": 1080, "default_scale": "1.0"},
    "xiph_4k": {"subdir": "4k", "width": 4096, "height": 2160, "default_scale": "auto"},
}


def _clip_paths(protocol: str) -> list[tuple[str, Path, Path]]:
    sub = XIPH_ROOT / PROTOCOLS[protocol]["subdir"]
    out = []
    for name, _ in CLIPS:
        ev = sub / f"{name}_even.mkv"
        gt = sub / f"{name}_gt_odd.mkv"
        if not ev.is_file() or not gt.is_file():
            raise FileNotFoundError(f"Missing Xiph clip files for {protocol}/{name}: {ev}")
        out.append((name, ev, gt))
    return out


def _aggregate_clips(per_clip: dict[str, dict]) -> dict:
    vals_v = [c["vmaf"] for c in per_clip.values() if c.get("vmaf") is not None]
    vals_p = [c["psnr_db"] for c in per_clip.values() if c.get("psnr_db") is not None]
    vals_s = [c["ssim"] for c in per_clip.values() if c.get("ssim") is not None]
    first = next(iter(per_clip.values()))
    return {
        "vmaf": _round(sum(vals_v) / len(vals_v), 4) if vals_v else None,
        "psnr_db": _round(sum(vals_p) / len(vals_p), 4) if vals_p else None,
        "ssim": _round(sum(vals_s) / len(vals_s), 6) if vals_s else None,
        "vmaf_model": first.get("vmaf_model"),
        "vmaf_model_rule": first.get("vmaf_model_rule"),
        "vmaf_engine": first.get("vmaf_engine"),
        "pairs": sum(int(c.get("metrics_frames", 0)) for c in per_clip.values()),
        "clips_evaluated": len(per_clip),
    }


def eval_neo_xiph(args, model: str, weight_path: Path, check_rec: dict | None) -> dict:
    from neo_rife import NeoRife
    from gpu_monitor import GpuMonitor

    proto = PROTOCOLS[args.protocol]
    width, height = proto["width"], proto["height"]
    scale = args.scale if args.scale != "auto" else "auto"
    if scale != "auto":
        scale = float(scale)

    rec: dict = {
        "model": model, "weight_file": weight_path.name,
        "backend": "neo_rife", "hardware": args.hardware, "material": args.protocol,
        "width": width, "height": height, "scale": scale,
        "status": "pending", "reason": None,
    }
    if check_rec is not None:
        rec["params_m"] = check_rec.get("params_m")
    if check_rec is not None and check_rec.get("neo_rife_runnable") is False:
        rec["status"] = "unsupported"
        rec["reason"] = "NeoRIFE v0.2 exporter unsupported: " + str(check_rec.get("spec_error"))[:240]
        return rec

    clips = _clip_paths(args.protocol)
    pred_dir = WORK / "pred" / f"{args.hardware}_neo_rife_{args.protocol}" / model
    metric_root = WORK / "metrics_runs" / f"{args.hardware}_neo_rife_{args.protocol}_{model}"
    cache_dir = WORK / "trt_cache"

    t_start = time.perf_counter()
    mon = GpuMonitor(interval_s=0.05)
    mon.__enter__()
    rife = None
    per_clip: dict[str, dict] = {}
    pred_paths: list[tuple[str, Path, Path, int]] = []
    pool: list[np.ndarray] = []
    try:
        t0 = time.perf_counter()
        rife = NeoRife(weight_path, scale=scale, cache_dir=cache_dir)
        rec["engine_ready_s"] = _round(time.perf_counter() - t0, 2)

        tq = time.perf_counter()
        for cname, ev_path, gt_path in clips:
            rife.invalidate_cache()
            p_path = pred_dir / f"{cname}_odd_pred.mkv"
            writer = RawMkvWriter(p_path, width, height, fps=30.0)
            it = raw_frame_iter(ev_path, width, height)
            n_done = 0
            try:
                prev = next(it)
                k = 0
                for cur in it:
                    if len(pool) < args.pool:
                        pool.append(prev.copy())
                    out = rife.interpolate_pair(prev, cur, 0.5, cache_keys=(k, k + 1))
                    writer.write(out)
                    prev = cur
                    n_done += 1
                    k += 1
                if len(pool) < args.pool:
                    pool.append(prev.copy())
            finally:
                writer.close()
                it.close()
            pred_paths.append((cname, p_path, gt_path, n_done))
        rec["quality_pass_s"] = _round(time.perf_counter() - tq, 2)

        tm = timing_neo_rife(rife, pool, width, height, iters=args.iters, warmup=args.warmup)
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

    if rec.get("status") != "error" and pred_paths:
        try:
            tm0 = time.perf_counter()
            for cname, p_path, gt_path, n_done in pred_paths:
                per_clip[cname] = compute_metrics(
                    p_path, gt_path, width, height, 30.0, n_frames=n_done,
                    run_dir=metric_root / cname,
                )
                if not args.keep_pred:
                    p_path.unlink(missing_ok=True)
            rec.update(_aggregate_clips(per_clip))
            rec["per_clip"] = per_clip
            rec["metrics_wall_s"] = _round(time.perf_counter() - tm0, 2)
            rec["status"] = "ok"
        except Exception as exc:
            rec["status"] = "error"
            rec["reason"] = f"metrics: {type(exc).__name__}: {exc}"
            rec["traceback"] = traceback.format_exc()[-3000:]

    rec["eval_wall_s"] = _round(time.perf_counter() - t_start, 2)
    rec["measured_at"] = _iso_now()
    return rec


def eval_torch_xiph(args, model: str, weight_path: Path, check_rec: dict | None) -> dict:
    import torch
    from gpu_monitor import GpuMonitor
    from torch_rife_backend import TorchRife

    proto = PROTOCOLS[args.protocol]
    width, height = proto["width"], proto["height"]
    rec: dict = {
        "model": model, "weight_file": weight_path.name,
        "backend": "torch_fp16", "hardware": args.hardware, "material": args.protocol,
        "width": width, "height": height, "scale": 1.0,
        "status": "pending", "reason": None,
    }
    if check_rec is not None:
        rec["params_m"] = check_rec.get("params_m")

    clips = _clip_paths(args.protocol)
    pred_dir = WORK / "pred" / f"{args.hardware}_torch_fp16_{args.protocol}" / model
    metric_root = WORK / "metrics_runs" / f"{args.hardware}_torch_fp16_{args.protocol}_{model}"

    def to_t(frame: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(frame)).to("cuda").permute(2, 0, 1).unsqueeze(0).float().div_(255.0).half()

    def to_f(out: torch.Tensor) -> np.ndarray:
        return out[0].detach().clamp(0.0, 1.0).permute(1, 2, 0).mul(255.0).round().to(torch.uint8).cpu().numpy()

    t_start = time.perf_counter()
    mon = GpuMonitor(interval_s=0.05)
    mon.__enter__()
    tr = None
    per_clip: dict[str, dict] = {}
    pred_paths: list[tuple[str, Path, Path, int]] = []
    pool: list[np.ndarray] = []
    try:
        t0 = time.perf_counter()
        tr = TorchRife(weight_path, device="cuda", dtype=torch.float16)
        rec["engine_ready_s"] = _round(time.perf_counter() - t0, 2)

        tq = time.perf_counter()
        for cname, ev_path, gt_path in clips:
            p_path = pred_dir / f"{cname}_odd_pred.mkv"
            writer = RawMkvWriter(p_path, width, height, fps=30.0)
            it = raw_frame_iter(ev_path, width, height)
            n_done = 0
            try:
                prev = next(it)
                for cur in it:
                    if len(pool) < args.pool:
                        pool.append(prev.copy())
                    with torch.inference_mode():
                        out = tr.interpolate(to_t(prev), to_t(cur), 0.5)
                    writer.write(to_f(out))
                    del out
                    prev = cur
                    n_done += 1
                if len(pool) < args.pool:
                    pool.append(prev.copy())
            finally:
                writer.close()
                it.close()
            pred_paths.append((cname, p_path, gt_path, n_done))
        rec["quality_pass_s"] = _round(time.perf_counter() - tq, 2)

        pool_t = [to_t(f) for f in pool]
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

    if rec.get("status") != "error" and pred_paths:
        try:
            tm0 = time.perf_counter()
            for cname, p_path, gt_path, n_done in pred_paths:
                per_clip[cname] = compute_metrics(
                    p_path, gt_path, width, height, 30.0, n_frames=n_done,
                    run_dir=metric_root / cname,
                )
                if not args.keep_pred:
                    p_path.unlink(missing_ok=True)
            rec.update(_aggregate_clips(per_clip))
            rec["per_clip"] = per_clip
            rec["metrics_wall_s"] = _round(time.perf_counter() - tm0, 2)
            rec["status"] = "ok"
        except Exception as exc:
            rec["status"] = "error"
            rec["reason"] = f"metrics: {type(exc).__name__}: {exc}"
            rec["traceback"] = traceback.format_exc()[-3000:]

    rec["eval_wall_s"] = _round(time.perf_counter() - t_start, 2)
    rec["measured_at"] = _iso_now()
    return rec


def eval_tas_xiph(args, model: str, weight_path: Path, check_rec: dict | None) -> dict:
    import torch
    import tas_kernels
    import tas_kernels.rife as tr
    from gpu_monitor import GpuMonitor
    from eval_tas_kernel import TAS_VARIANTS, _load_state_dict, _to_tensor, _out_to_frame

    proto = PROTOCOLS[args.protocol]
    width, height = proto["width"], proto["height"]
    rec: dict = {
        "model": model, "weight_file": weight_path.name,
        "backend": "tas_kernel", "hardware": args.hardware, "material": args.protocol,
        "width": width, "height": height, "scale": 1.0,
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

    clips = _clip_paths(args.protocol)
    pred_dir = WORK / "pred" / f"{args.hardware}_tas_kernel_{args.protocol}" / model
    metric_root = WORK / "metrics_runs" / f"{args.hardware}_tas_kernel_{args.protocol}_{model}"

    t_start = time.perf_counter()
    mon = GpuMonitor(interval_s=0.05)
    mon.__enter__()
    model_obj = None
    per_clip: dict[str, dict] = {}
    pred_paths: list[tuple[str, Path, Path, int]] = []
    pool: list[np.ndarray] = []
    try:
        t0 = time.perf_counter()
        sd = _load_state_dict(weight_path)
        model_obj = tr.RifeModel(sd, height, width, half=True, variant=variant)
        del sd
        torch.cuda.empty_cache()
        dtype = model_obj.dtype
        rec["engine_ready_s"] = _round(time.perf_counter() - t0, 2)

        tq = time.perf_counter()
        for cname, ev_path, gt_path in clips:
            p_path = pred_dir / f"{cname}_odd_pred.mkv"
            writer = RawMkvWriter(p_path, width, height, fps=30.0)
            it = raw_frame_iter(ev_path, width, height)
            n_done = 0
            try:
                prev = next(it)
                with torch.inference_mode():
                    model_obj.reset(_to_tensor(prev, dtype))
                for cur in it:
                    if len(pool) < args.pool:
                        pool.append(prev.copy())
                    with torch.inference_mode():
                        model_obj.pair(_to_tensor(cur, dtype))
                        out = model_obj.flow(0.5)
                    if isinstance(out, (list, tuple)):
                        out = out[0]
                    writer.write(_out_to_frame(out))
                    del out
                    prev = cur
                    n_done += 1
                if len(pool) < args.pool:
                    pool.append(prev.copy())
            finally:
                writer.close()
                it.close()
            pred_paths.append((cname, p_path, gt_path, n_done))
        rec["quality_pass_s"] = _round(time.perf_counter() - tq, 2)

        pool_t = [_to_tensor(f, dtype) for f in pool]
        n = len(pool_t)
        out_buf = torch.empty((1, 3, height, width), device="cuda", dtype=dtype)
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
            del model_obj
            torch.cuda.empty_cache()
        except Exception:
            pass
        mon.__exit__()
        gpu_stats = mon.summary()

    rec["gpu_stats"] = gpu_stats
    rec["peak_mem_mib"] = gpu_stats.get("peak_mem_mib")
    rec["vram_delta_mib"] = gpu_stats.get("vram_delta_mib")
    rec["avg_power_w"] = gpu_stats.get("avg_power_w")

    if rec.get("status") != "error" and pred_paths:
        try:
            tm0 = time.perf_counter()
            for cname, p_path, gt_path, n_done in pred_paths:
                per_clip[cname] = compute_metrics(
                    p_path, gt_path, width, height, 30.0, n_frames=n_done,
                    run_dir=metric_root / cname,
                )
                if not args.keep_pred:
                    p_path.unlink(missing_ok=True)
            rec.update(_aggregate_clips(per_clip))
            rec["per_clip"] = per_clip
            rec["metrics_wall_s"] = _round(time.perf_counter() - tm0, 2)
            rec["status"] = "ok"
        except Exception as exc:
            rec["status"] = "error"
            rec["reason"] = f"metrics: {type(exc).__name__}: {exc}"
            rec["traceback"] = traceback.format_exc()[-3000:]

    rec["eval_wall_s"] = _round(time.perf_counter() - t_start, 2)
    rec["measured_at"] = _iso_now()
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol", required=True, choices=sorted(PROTOCOLS))
    ap.add_argument("--backend", default="neo_rife", choices=["neo_rife", "torch_fp16", "tas_kernel"])
    ap.add_argument("--hardware", default="5070ti")
    ap.add_argument("--models", default="all")
    ap.add_argument("--scale", default="")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--pool", type=int, default=16)
    ap.add_argument("--keep-pred", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    proto = PROTOCOLS[args.protocol]
    if not args.scale:
        args.scale = proto["default_scale"]
    out_path = Path(args.out) if args.out else (RESULTS / f"{args.protocol}_{args.hardware}_{args.backend}.json")

    models = list(LABELS) if args.models.strip() == "all" else [m.strip() for m in args.models.split(",") if m.strip()]
    check_by_label = {}
    ck = RESULTS / "weights_check.json"
    if ck.is_file():
        for r in json.loads(ck.read_text(encoding="utf-8")).get("weights", []):
            check_by_label[r.get("label")] = r

    payload = load_output(out_path)
    payload.update({
        "schema": 1,
        "stage": "xiph",
        "backend": args.backend,
        "hardware": args.hardware,
        "material": args.protocol,
        "hardware_info": hardware_info(args.hardware),
        "software": software_info(),
        "clip": {
            "source": "Xiph.org Derf's Collection (Niklaus 8 canonical 4K 60fps sequences, first 100 frames each)",
            "clips": [n for n, _ in CLIPS],
            "width": proto["width"], "height": proto["height"],
            "input_fps": 30.0, "output_fps": 30.0,
            "comparison_pairs": 8 * 49,
        },
        "settings": {"scale": args.scale, "warmup": args.warmup, "timing_iters": args.iters},
        "updated_at": _iso_now(),
        "generated_at": payload.get("generated_at") or _iso_now(),
    })
    results = {r["model"]: r for r in payload.get("results", [])}

    fn = {"neo_rife": eval_neo_xiph, "torch_fp16": eval_torch_xiph, "tas_kernel": eval_tas_xiph}[args.backend]
    for i, model in enumerate(models, 1):
        if args.skip_existing and model in results and results[model].get("status") == "ok":
            print(f"[{i}/{len(models)}] {model}: skip ok", flush=True)
            continue
        print(f"[{i}/{len(models)}] {model} ({args.protocol} / {args.backend})", flush=True)
        wp = REPO_ROOT / "weights" / WEIGHT_FILE[model]
        rec = fn(args, model, wp, check_by_label.get(model))
        if rec.get("status") == "ok":
            print(
                f"    -> ok seq_ms={rec.get('seq_ms')} vmaf={rec.get('vmaf')} "
                f"psnr={rec.get('psnr_db')} ssim={rec.get('ssim')} ({rec.get('eval_wall_s')}s)",
                flush=True,
            )
        else:
            print(f"    -> {rec.get('status')} {rec.get('reason','')}", flush=True)
        results[model] = rec
        payload["results"] = [results[m] for m in LABELS if m in results]
        payload["count"] = len(payload["results"])
        save_output(out_path, payload)

    print(f"wrote {out_path} ({payload['count']} records)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
