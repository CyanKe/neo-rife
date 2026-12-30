"""TAS 3.2 ``-kernel`` backend evaluator (TheAnimeScripter / tas-kernels 0.8.0, proprietary).

Run with the Python 3.14 environment that has ``tas_kernels`` installed (the
prior head-to-head scratch env on this machine):

    <scratch>\\head2head\\py314\\Scripts\\python.exe benchmarks\\eval_tas_kernel.py ^
        --hardware 5070ti --material live_action --models 4.26,4.26_heavy ^
        --out benchmarks\\results\\stage2_5070ti_tas_kernel.json

Same protocol as ``eval_pareto.py``: lossless FFV1 prediction stream -> FFmpeg
PSNR/SSIM/libvmaf against the odd-frame GT; CUDA-synchronised per-pair latency
(one ``pair()`` + ``flow()`` per interpolated frame, cache re-use as in the TAS
driver contract: reset() seeds the anchor, then every pair() advances one frame).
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
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(BENCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_pareto import (  # noqa: E402
    LABELS, WEIGHT_FILE, MATERIALS, WORK, RESULTS,
    RawMkvWriter, raw_frame_iter, compute_metrics, probe_video,
    _iso_now, _round, hardware_info, load_output, save_output,
)

# tas-kernels 0.8.0 variant names (SUPPORTED tuple) for our benchmark labels.
TAS_VARIANTS = {
    "4.15_lite": "rife4.15-lite",
    "4.16_lite": "rife4.16-lite",  # not in the 15-model list, kept for reference
    "4.15": "rife4.15",
    "4.17": "rife4.17",
    "4.18": "rife4.18",
    "4.20": "rife4.20",
    "4.21": "rife4.21",
    "4.22": "rife4.22",
    "4.22_lite": "rife4.22-lite",
    "4.25": "rife4.25",
    "4.25_lite": "rife4.25-lite",
    "4.25_heavy": "rife4.25-heavy",
    "4.26": "rife4.26",
    "4.26_heavy": "rife4.26-heavy",
}


def _load_state_dict(path: Path):
    """Load the checkpoint with the canonical unprefixed inference keys.

    Official ``flownet.pkl`` files were saved from DDP wrappers and often carry
    ``module.`` prefixes plus training-only ``teacher.*`` / ``caltime.*``
    tensors (4.18 / 4.20 / 4.22 / 4.25 / 4.25_lite).  TAS's ``RifeModel``
    expects the plain inference state dict, so strip the wrapper prefix and the
    unused training tensors here (same normalization for every model).
    """
    if path.suffix.lower() == ".safetensors":
        from neo_rife.weights import load_safetensors_state_dict

        return {k: torch.from_numpy(np.array(v, copy=True)) for k, v in load_safetensors_state_dict(path).items()}
    sd = torch.load(str(path), map_location="cpu", weights_only=True)
    out = {}
    for k, v in sd.items():
        nk = k[7:] if k.startswith("module.") else k
        if nk.startswith("teacher.") or nk.startswith("caltime."):
            continue
        out[nk] = v
    return out


def _to_tensor(frame: np.ndarray, dtype) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(frame)).to("cuda")
    return t.permute(2, 0, 1).unsqueeze(0).float().div(255.0).to(dtype).contiguous()


def _out_to_frame(out: torch.Tensor) -> np.ndarray:
    o = out[0].detach().clamp(0.0, 1.0).permute(1, 2, 0).mul(255.0).round().to(torch.uint8)
    return o.cpu().numpy()


def eval_tas(args, model: str, weight_path: Path, check_rec: dict | None) -> dict:
    from gpu_monitor import GpuMonitor
    import tas_kernels
    import tas_kernels.rife as tr

    rec: dict = {
        "model": model, "weight_file": weight_path.name,
        "backend": "tas_kernel", "hardware": args.hardware, "material": args.material,
        "status": "pending", "reason": None,
        "tas_kernels_version": getattr(tas_kernels, "__version__", None),
        "note": "TAS 3.2 -kernel (TheAnimeScripter, tas-kernels 0.8.0, proprietary license)",
    }
    if check_rec is not None:
        rec["params_m"] = check_rec.get("params_m")

    variant = TAS_VARIANTS.get(model)
    if variant is None:
        rec["status"] = "unsupported"
        rec["reason"] = f"tas-kernels 0.8.0 has no RIFE variant for model {model}"
        return rec
    supported = tuple(getattr(tr, "SUPPORTED", ()) or ())
    if supported and variant not in supported:
        rec["status"] = "unsupported"
        rec["reason"] = f"tas-kernels 0.8.0 SUPPORTED does not include {variant}"
        return rec
    rec["variant"] = variant

    mat = MATERIALS[args.material]
    even_path, gt_path = mat["even"], mat["gt"]
    width, height = args.width, args.height
    pred_dir = WORK / "pred" / f"{args.hardware}_tas_kernel_{args.material}"
    pred_path = pred_dir / f"{model}_odd_pred.mkv"
    metric_dir = WORK / "metrics_runs" / f"{args.hardware}_tas_kernel_{args.material}_{model}"
    n_pairs_max = args.max_pairs if args.max_pairs > 0 else 10 ** 9

    t_start = time.perf_counter()
    mon = GpuMonitor(interval_s=0.05)
    mon.__enter__()
    model_obj = None
    try:
        t0 = time.perf_counter()
        sd = _load_state_dict(weight_path)
        model_obj = tr.RifeModel(sd, height, width, half=True, variant=variant)
        del sd
        torch.cuda.empty_cache()
        dtype = model_obj.dtype
        rec["engine_ready_s"] = _round(time.perf_counter() - t0, 2)
        rec["dtype"] = str(dtype)

        out_buf = None

        # ---------------- quality pass
        writer = RawMkvWriter(pred_path, width, height, fps=30.0)
        pool: list[np.ndarray] = []
        tq = time.perf_counter()
        it = raw_frame_iter(even_path, width, height)
        n_done = 0
        try:
            prev = next(it)
            with torch.inference_mode():
                model_obj.reset(_to_tensor(prev, dtype))
            while n_done < n_pairs_max:
                try:
                    cur = next(it)
                except StopIteration:
                    break
                if len(pool) < args.pool:
                    pool.append(prev.copy())
                cur_t = _to_tensor(cur, dtype)
                with torch.inference_mode():
                    paired = model_obj.pair(cur_t)
                    if paired is False:
                        raise RuntimeError("TAS pair() returned False (no pair ready)")
                    out = model_obj.flow(0.5)
                if isinstance(out, (list, tuple)):
                    out = out[0]
                if out is None:
                    raise RuntimeError("TAS flow() returned None")
                writer.write(_out_to_frame(out))
                del out
                prev = cur
                n_done += 1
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
        rec["torch_peak_allocated_mib"] = _round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
        rec["torch_peak_reserved_mib"] = _round(torch.cuda.max_memory_reserved() / 1024 ** 2, 1)

        # ---------------- timing pass: CUDA-resident ring, pair()+flow() per step
        pool_t = [_to_tensor(f, dtype) for f in pool]
        n = len(pool_t)
        out_buf = torch.empty((1, 3, height, width), device="cuda", dtype=dtype)
        with torch.inference_mode():
            model_obj.reset(pool_t[0])
            for i in range(1, args.warmup + 1):
                model_obj.pair(pool_t[i % n])
                model_obj.flow(0.5, out=out_buf)
        torch.cuda.synchronize()
        g = 1 + args.warmup
        times: list[float] = []
        with torch.inference_mode():
            for _ in range(args.iters):
                frame = pool_t[g % n]
                t0 = time.perf_counter()
                model_obj.pair(frame)
                model_obj.flow(0.5, out=out_buf)
                torch.cuda.synchronize()
                times.append((time.perf_counter() - t0) * 1000.0)
                g += 1
        ts = sorted(times)
        p95 = ts[min(len(ts) - 1, int(0.95 * len(ts)))]
        rec.update({
            "seq_ms": _round(sum(times) / len(times), 3),
            "seq_ms_median": _round(statistics.median(times), 3),
            "seq_ms_min": _round(min(times), 3),
            "seq_ms_p95": _round(p95, 3),
            "seq_ms_max": _round(max(times), 3),
            "seq_ms_std": _round(statistics.pstdev(times), 3),
            "timing_iters": len(times),
            "timing_warmup": args.warmup,
            "timing_frames_pool": n,
            "timing_source": "TAS RifeModel: pair()+flow(0.5) per pair (streaming cached anchor), "
                             "torch.cuda.synchronize each call, decode/encode IO excluded, half=True",
            "amp_dtype": "float16",
        })
    except Exception as exc:
        rec["status"] = "error"
        rec["reason"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-4000:]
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
    ap.add_argument("--out", default=str(RESULTS / "stage2_5070ti_tas_kernel.json"))
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--pool", type=int, default=32)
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
        "schema": 1,
        "stage": args.stage,
        "backend": "tas_kernel",
        "hardware": args.hardware,
        "material": args.material,
        "hardware_info": hardware_info(args.hardware),
        "software": {"python": sys.version.split()[0], "torch": torch.__version__,
                     "cuda": torch.version.cuda},
        "clip": {
            "source": MATERIALS[args.material]["source"],
            "slice": MATERIALS[args.material]["slice"],
            "width": args.width, "height": args.height,
            "input_fps": 30.0, "output_fps": 30.0,
            "input_frames": 450, "gt_frames": 450, "comparison_pairs": 449,
            "note": "even frames 0,2,...,898 -> predict odd 1,3,...,899; the last odd frame (899) has no following even frame and is not scored",
        },
        "settings": {
            "scale": 1.0, "half": True, "warmup": args.warmup, "timing_iters": args.iters,
            "timing_frame_pool": args.pool, "max_pairs": args.max_pairs,
            "note": "TAS 3.2 -kernel: tas-kernels 0.8.0 RifeModel(variant=..., half=True), native 1080p buffers",
        },
        "updated_at": _iso_now(),
        "generated_at": payload.get("generated_at") or _iso_now(),
    })
    results = {r["model"]: r for r in payload.get("results", [])}

    for i, model in enumerate(models, 1):
        print(f"[{i}/{len(models)}] {model} (tas_kernel)", flush=True)
        weight_path = REPO_ROOT / "weights" / WEIGHT_FILE[model]
        rec = eval_tas(args, model, weight_path, check_by_label.get(model))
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
