"""SNU-FILM 4-tier (Easy / Medium / Hard / Extreme) VFI benchmark evaluator.

Evaluates all 4 canonical motion-magnitude difficulty splits (310 triplets each,
1,240 triplets total):
* ``easy``    (1/120 s step, 1-frame gap)
* ``medium``  (1/60 s step,  3-frame gap)
* ``hard``    (1/30 s step,  7-frame gap)
* ``extreme`` (1/15 s step, 15-frame gap)

Metrics:
* RGB PSNR (dB) and 11x11 Gaussian RGB SSIM (``metrics_vfi.py``, zero-diff vs skimage)
  per tier and 4-tier macro-average.
* Pure CUDA-resident sequential latency ``seq_ms`` (1280x720, cache-reusing) and
  cold-pair latency ``pair_ms`` (1280x720, both frames freshly encoded), peak VRAM,
  and average GPU power.

Supports backends: ``neo_rife``, ``torch_fp16``, ``tas_kernel``.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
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
    LABELS, WEIGHT_FILE, WORK, RESULTS,
    timing_neo_rife,
    _iso_now, _round, hardware_info, software_info, load_output, save_output,
)
from metrics_vfi import psnr_ssim_rgb  # noqa: E402

cv2.setNumThreads(1)

SNU_ROOT = WORK / "datasets" / "snu_film"
TIERS = ("easy", "medium", "hard", "extreme")


def load_triplets() -> list[dict]:
    """Load all 4 splits; attach frame shape so resolution-bound backends can group."""
    triplets: list[dict] = []
    shape_cache: dict[Path, tuple[int, int]] = {}
    for tier in TIERS:
        sp = SNU_ROOT / f"test-{tier}.txt"
        if not sp.is_file():
            raise FileNotFoundError(f"Missing SNU-FILM split file: {sp}")
        for idx, line in enumerate(sp.read_text(encoding="utf-8").splitlines()):
            line = line.strip()
            if not line:
                continue
            p0, p1, p2 = [SNU_ROOT / tok.removeprefix("data/SNU-FILM/").lstrip("/") for tok in line.split()]
            for p in (p0, p1, p2):
                if not p.is_file():
                    raise FileNotFoundError(f"Missing SNU-FILM frame: {p}")
            if p0 not in shape_cache:
                im = cv2.imread(str(p0), cv2.IMREAD_COLOR)
                if im is None:
                    raise RuntimeError(f"Failed to read {p0}")
                shape_cache[p0] = (im.shape[1], im.shape[0])
            w, h = shape_cache[p0]
            triplets.append({
                "tier": tier,
                "idx": idx,
                "p0": p0,
                "p1": p1,
                "p2": p2,
                "width": w,
                "height": h,
            })
    # Group by resolution for fast resolution-bound backend execution; tie-break by tier/idx.
    triplets.sort(key=lambda t: (0 if (t["width"], t["height"]) == (1280, 720) else 1, t["width"], t["height"], t["tier"], t["idx"]))
    return triplets


def _read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"cv2.imread failed: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _aggregate_tiers(scores: dict[str, dict[str, list[float]]]) -> dict:
    tiers_out: dict[str, dict] = {}
    for tier in TIERS:
        ps = scores[tier]["psnr"]
        ss = scores[tier]["ssim"]
        tiers_out[tier] = {
            "count": len(ps),
            "psnr_db": _round(sum(ps) / len(ps), 4),
            "ssim": _round(sum(ss) / len(ss), 6),
        }
    return {
        "tiers": tiers_out,
        "psnr_db": _round(sum(tiers_out[t]["psnr_db"] for t in TIERS) / len(TIERS), 4),
        "ssim": _round(sum(tiers_out[t]["ssim"] for t in TIERS) / len(TIERS), 6),
        "easy_psnr_db": tiers_out["easy"]["psnr_db"],
        "medium_psnr_db": tiers_out["medium"]["psnr_db"],
        "hard_psnr_db": tiers_out["hard"]["psnr_db"],
        "extreme_psnr_db": tiers_out["extreme"]["psnr_db"],
        "easy_ssim": tiers_out["easy"]["ssim"],
        "medium_ssim": tiers_out["medium"]["ssim"],
        "hard_ssim": tiers_out["hard"]["ssim"],
        "extreme_ssim": tiers_out["extreme"]["ssim"],
        "total_triplets": sum(tiers_out[t]["count"] for t in TIERS),
    }


def eval_neo_snu(args, model: str, weight_path: Path, triplets: list[dict], check_rec: dict | None) -> dict:
    from neo_rife import NeoRife
    from gpu_monitor import GpuMonitor

    rec: dict = {
        "model": model, "weight_file": weight_path.name,
        "backend": "neo_rife", "hardware": args.hardware, "material": "snu_film",
        "timing_resolution": "1280x720", "scale": 1.0,
        "status": "pending", "reason": None,
    }
    if check_rec is not None:
        rec["params_m"] = check_rec.get("params_m")
    if check_rec is not None and check_rec.get("neo_rife_runnable") is False:
        rec["status"] = "unsupported"
        rec["reason"] = "NeoRIFE v0.2 exporter unsupported: " + str(check_rec.get("spec_error"))[:240]
        return rec

    cache_dir = WORK / "trt_cache"
    scores = {t: {"psnr": [], "ssim": []} for t in TIERS}
    pool_720: list[np.ndarray] = []

    t_start = time.perf_counter()
    mon = GpuMonitor(interval_s=0.05)
    mon.__enter__()
    rife = None
    try:
        t0 = time.perf_counter()
        rife = NeoRife(weight_path, scale=1.0, cache_dir=cache_dir)
        rec["engine_ready_s"] = _round(time.perf_counter() - t0, 2)

        tq = time.perf_counter()
        pending: list[tuple[str, concurrent.futures.Future]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as mpool:
            for g_idx, trp in enumerate(triplets):
                f0 = _read_rgb(trp["p0"])
                gt = _read_rgb(trp["p1"])
                f2 = _read_rgb(trp["p2"])
                if (trp["width"], trp["height"]) == (1280, 720) and len(pool_720) < args.pool:
                    pool_720.append(f0.copy())
                    if len(pool_720) < args.pool:
                        pool_720.append(f2.copy())
                # Independent pair: pass unique cache_keys so frames never cross-hit.
                pred = rife.interpolate_pair(f0, f2, 0.5, cache_keys=(2 * g_idx, 2 * g_idx + 1))
                pending.append((trp["tier"], mpool.submit(psnr_ssim_rgb, pred, gt)))
                if len(pending) >= 64:
                    for tier_k, fut in pending:
                        p_val, s_val = fut.result()
                        scores[tier_k]["psnr"].append(p_val)
                        scores[tier_k]["ssim"].append(s_val)
                    pending.clear()
            for tier_k, fut in pending:
                p_val, s_val = fut.result()
                scores[tier_k]["psnr"].append(p_val)
                scores[tier_k]["ssim"].append(s_val)
        rec["quality_pass_s"] = _round(time.perf_counter() - tq, 2)

        rife.invalidate_cache()
        tm = timing_neo_rife(rife, pool_720, 1280, 720, iters=args.iters, warmup=args.warmup)
        rec.update(tm)
        rec.update(_aggregate_tiers(scores))
        rec["status"] = "ok"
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
    rec["eval_wall_s"] = _round(time.perf_counter() - t_start, 2)
    rec["measured_at"] = _iso_now()
    return rec


def eval_torch_snu(args, model: str, weight_path: Path, triplets: list[dict], check_rec: dict | None) -> dict:
    import torch
    from gpu_monitor import GpuMonitor
    from torch_rife_backend import TorchRife

    rec: dict = {
        "model": model, "weight_file": weight_path.name,
        "backend": "torch_fp16", "hardware": args.hardware, "material": "snu_film",
        "timing_resolution": "1280x720", "scale": 1.0,
        "status": "pending", "reason": None,
    }
    if check_rec is not None:
        rec["params_m"] = check_rec.get("params_m")

    def to_t(frame: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(frame)).to("cuda").permute(2, 0, 1).unsqueeze(0).float().div_(255.0).half()

    def to_f(out: torch.Tensor) -> np.ndarray:
        return out[0].detach().clamp(0.0, 1.0).permute(1, 2, 0).mul(255.0).round().to(torch.uint8).cpu().numpy()

    scores = {t: {"psnr": [], "ssim": []} for t in TIERS}
    pool_720: list[np.ndarray] = []

    t_start = time.perf_counter()
    mon = GpuMonitor(interval_s=0.05)
    mon.__enter__()
    tr = None
    try:
        t0 = time.perf_counter()
        tr = TorchRife(weight_path, device="cuda", dtype=torch.float16)
        rec["engine_ready_s"] = _round(time.perf_counter() - t0, 2)

        tq = time.perf_counter()
        pending: list[tuple[str, concurrent.futures.Future]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as mpool:
            for trp in triplets:
                f0 = _read_rgb(trp["p0"])
                gt = _read_rgb(trp["p1"])
                f2 = _read_rgb(trp["p2"])
                if (trp["width"], trp["height"]) == (1280, 720) and len(pool_720) < args.pool:
                    pool_720.append(f0.copy())
                    if len(pool_720) < args.pool:
                        pool_720.append(f2.copy())
                with torch.inference_mode():
                    out = tr.interpolate(to_t(f0), to_t(f2), 0.5)
                pred = to_f(out)
                del out
                pending.append((trp["tier"], mpool.submit(psnr_ssim_rgb, pred, gt)))
                if len(pending) >= 64:
                    for tier_k, fut in pending:
                        p_val, s_val = fut.result()
                        scores[tier_k]["psnr"].append(p_val)
                        scores[tier_k]["ssim"].append(s_val)
                    pending.clear()
            for tier_k, fut in pending:
                p_val, s_val = fut.result()
                scores[tier_k]["psnr"].append(p_val)
                scores[tier_k]["ssim"].append(s_val)
        rec["quality_pass_s"] = _round(time.perf_counter() - tq, 2)

        pool_t = [to_t(f) for f in pool_720]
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
        rec.update(_aggregate_tiers(scores))
        rec["status"] = "ok"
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
    rec["eval_wall_s"] = _round(time.perf_counter() - t_start, 2)
    rec["measured_at"] = _iso_now()
    return rec


def eval_tas_snu(args, model: str, weight_path: Path, triplets: list[dict], check_rec: dict | None) -> dict:
    import torch
    import tas_kernels
    import tas_kernels.rife as tr
    from gpu_monitor import GpuMonitor
    from eval_tas_kernel import TAS_VARIANTS, _load_state_dict, _to_tensor, _out_to_frame

    rec: dict = {
        "model": model, "weight_file": weight_path.name,
        "backend": "tas_kernel", "hardware": args.hardware, "material": "snu_film",
        "timing_resolution": "1280x720", "scale": 1.0,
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

    scores = {t: {"psnr": [], "ssim": []} for t in TIERS}
    pool_720: list[np.ndarray] = []

    t_start = time.perf_counter()
    mon = GpuMonitor(interval_s=0.05)
    mon.__enter__()
    sd = None
    model_obj = None
    cur_shape: tuple[int, int] | None = None
    try:
        t0 = time.perf_counter()
        sd = _load_state_dict(weight_path)
        model_obj = tr.RifeModel(sd, 720, 1280, half=True, variant=variant)
        cur_shape = (1280, 720)
        rec["engine_ready_s"] = _round(time.perf_counter() - t0, 2)

        tq = time.perf_counter()
        pending: list[tuple[str, concurrent.futures.Future]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as mpool:
            for trp in triplets:
                w, h = trp["width"], trp["height"]
                if cur_shape != (w, h):
                    del model_obj
                    torch.cuda.empty_cache()
                    model_obj = tr.RifeModel(sd, h, w, half=True, variant=variant)
                    cur_shape = (w, h)
                dtype = model_obj.dtype
                f0 = _read_rgb(trp["p0"])
                gt = _read_rgb(trp["p1"])
                f2 = _read_rgb(trp["p2"])
                if (w, h) == (1280, 720) and len(pool_720) < args.pool:
                    pool_720.append(f0.copy())
                    if len(pool_720) < args.pool:
                        pool_720.append(f2.copy())
                with torch.inference_mode():
                    model_obj.reset(_to_tensor(f0, dtype))
                    model_obj.pair(_to_tensor(f2, dtype))
                    out = model_obj.flow(0.5)
                if isinstance(out, (list, tuple)):
                    out = out[0]
                pred = _out_to_frame(out)
                del out
                pending.append((trp["tier"], mpool.submit(psnr_ssim_rgb, pred, gt)))
                if len(pending) >= 64:
                    for tier_k, fut in pending:
                        p_val, s_val = fut.result()
                        scores[tier_k]["psnr"].append(p_val)
                        scores[tier_k]["ssim"].append(s_val)
                    pending.clear()
            for tier_k, fut in pending:
                p_val, s_val = fut.result()
                scores[tier_k]["psnr"].append(p_val)
                scores[tier_k]["ssim"].append(s_val)
        rec["quality_pass_s"] = _round(time.perf_counter() - tq, 2)

        if cur_shape != (1280, 720):
            del model_obj
            torch.cuda.empty_cache()
            model_obj = tr.RifeModel(sd, 720, 1280, half=True, variant=variant)
            cur_shape = (1280, 720)
        dtype = model_obj.dtype
        pool_t = [_to_tensor(f, dtype) for f in pool_720]
        n = len(pool_t)
        out_buf = torch.empty((1, 3, 720, 1280), device="cuda", dtype=dtype)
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
        rec.update(_aggregate_tiers(scores))
        rec["status"] = "ok"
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
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    triplets = load_triplets()
    out_path = Path(args.out) if args.out else (RESULTS / f"snu_film_{args.hardware}_{args.backend}.json")
    models = list(LABELS) if args.models.strip() == "all" else [m.strip() for m in args.models.split(",") if m.strip()]

    check_by_label = {}
    ck = RESULTS / "weights_check.json"
    if ck.is_file():
        for r in json.loads(ck.read_text(encoding="utf-8")).get("weights", []):
            check_by_label[r.get("label")] = r

    payload = load_output(out_path)
    payload.update({
        "schema": 1,
        "stage": "snu_film",
        "backend": args.backend,
        "hardware": args.hardware,
        "material": "snu_film",
        "hardware_info": hardware_info(args.hardware),
        "software": software_info(),
        "dataset": {
            "name": "SNU-FILM",
            "source": "xypeng9903/SNU_FILM",
            "tiers": list(TIERS),
            "triplets_per_tier": 310,
            "total_triplets": len(triplets),
            "metric_definition": "RGB PSNR (dB) and 11x11 Gaussian RGB SSIM (valid border), 4-tier macro-average",
        },
        "settings": {"scale": 1.0, "warmup": args.warmup, "timing_iters": args.iters, "timing_resolution": "1280x720"},
        "updated_at": _iso_now(),
        "generated_at": payload.get("generated_at") or _iso_now(),
    })
    results = {r["model"]: r for r in payload.get("results", [])}

    fn = {"neo_rife": eval_neo_snu, "torch_fp16": eval_torch_snu, "tas_kernel": eval_tas_snu}[args.backend]
    for i, model in enumerate(models, 1):
        if args.skip_existing and model in results and results[model].get("status") == "ok":
            print(f"[{i}/{len(models)}] {model}: skip ok", flush=True)
            continue
        print(f"[{i}/{len(models)}] {model} (snu_film / {args.backend})", flush=True)
        wp = REPO_ROOT / "weights" / WEIGHT_FILE[model]
        rec = fn(args, model, wp, triplets, check_by_label.get(model))
        if rec.get("status") == "ok":
            print(
                f"    -> ok seq_ms={rec.get('seq_ms')} avg_psnr={rec.get('psnr_db')} "
                f"[E={rec.get('easy_psnr_db')} M={rec.get('medium_psnr_db')} "
                f"H={rec.get('hard_psnr_db')} X={rec.get('extreme_psnr_db')}] "
                f"avg_ssim={rec.get('ssim')} ({rec.get('eval_wall_s')}s)",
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
