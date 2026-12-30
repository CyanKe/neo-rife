"""PyTorch FP16 baseline evaluator (same protocol as eval_pareto.py --backend neo_rife).

Run with a Python that has torch + CUDA (system Python 3.12 here):

    C:\\Users\\Castle25\\AppData\\Local\\Programs\\Python\\Python312\\python.exe ^
        benchmarks\\eval_torch_fp16.py --hardware 5070ti --material live_action ^
        --models all --out benchmarks\\results\\stage2_5070ti_torch_fp16.json

All numbers are measured: quality = FFmpeg PSNR/SSIM/libvmaf on the lossless
FFV1 prediction stream vs. the odd-frame GT; latency = CUDA-synchronised
sequential forward on CUDA-resident FP16 tensors (decode/encode IO excluded).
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
    _iso_now, _round, hardware_info, software_info, load_output, save_output,
)
from torch_rife_backend import TorchRife  # noqa: E402


def _frame_to_tensor(frame: np.ndarray) -> torch.Tensor:
    # HWC uint8 RGB -> (1,3,H,W) float16 in [0,1] on CUDA
    t = torch.from_numpy(np.ascontiguousarray(frame)).to("cuda")
    t = t.permute(2, 0, 1).unsqueeze(0).to(torch.float32).div_(255.0).to(torch.float16)
    return t


def _tensor_to_frame(out: torch.Tensor) -> np.ndarray:
    # out-of-place only: ``out`` is an inference-mode tensor and cannot be mutated outside inference_mode
    o = out[0].detach().clamp(0.0, 1.0).permute(1, 2, 0).mul(255.0).round().to(torch.uint8)
    return o.cpu().numpy()


def eval_torch(args, model: str, weight_path: Path, check_rec: dict | None) -> dict:
    from gpu_monitor import GpuMonitor

    rec: dict = {
        "model": model, "weight_file": weight_path.name,
        "backend": "torch_fp16", "hardware": args.hardware, "material": args.material,
        "status": "pending", "reason": None,
    }
    if check_rec is not None:
        rec["params_m"] = check_rec.get("params_m")
        rec["param_spec"] = {
            k: check_rec.get(k) for k in ("c_enc", "c_feat", "n_blocks", "scales", "activation", "c_mid", "n_convblocks")
        }

    mat = MATERIALS[args.material]
    even_path, gt_path = mat["even"], mat["gt"]
    width, height = args.width, args.height
    pred_dir = WORK / "pred" / f"{args.hardware}_torch_fp16_{args.material}"
    pred_path = pred_dir / f"{model}_odd_pred.mkv"
    metric_dir = WORK / "metrics_runs" / f"{args.hardware}_torch_fp16_{args.material}_{model}"
    n_pairs_max = args.max_pairs if args.max_pairs > 0 else 10 ** 9

    t_start = time.perf_counter()
    mon = GpuMonitor(interval_s=0.05)
    mon.__enter__()
    tr = None
    try:
        t0 = time.perf_counter()
        tr = TorchRife(weight_path, device="cuda", dtype=torch.float16)
        rec["engine_ready_s"] = _round(time.perf_counter() - t0, 2)
        rec["skipped_training_keys"] = len(getattr(tr, "skipped_keys", []))

        # ---------------- quality pass
        writer = RawMkvWriter(pred_path, width, height, fps=30.0)
        pool: list[np.ndarray] = []
        tq = time.perf_counter()
        it = raw_frame_iter(even_path, width, height)
        n_done = 0
        try:
            prev = next(it)
            while n_done < n_pairs_max:
                try:
                    cur = next(it)
                except StopIteration:
                    break
                if len(pool) < args.pool:
                    pool.append(prev.copy())
                with torch.inference_mode():
                    out = tr.interpolate(_frame_to_tensor(prev), _frame_to_tensor(cur), 0.5)
                writer.write(_tensor_to_frame(out))
                prev = cur
                n_done += 1
                del out
                if n_done % 50 == 0:
                    print(f"    quality pass: {n_done} pairs", flush=True)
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

        # ---------------- timing pass: CUDA-resident FP16 tensors, sequential ring
        pool_t = [_frame_to_tensor(f) for f in pool]
        n = len(pool_t)
        for _ in range(args.warmup):
            with torch.inference_mode():
                out = tr.interpolate(_frame_to_tensor(pool[0]), _frame_to_tensor(pool[1]), 0.5)
            del out
        torch.cuda.synchronize()
        g = 0
        times: list[float] = []
        for _ in range(args.iters):
            a = pool_t[g % n]
            b = pool_t[(g + 1) % n]
            t0 = time.perf_counter()
            with torch.inference_mode():
                out = tr.interpolate(a, b, 0.5)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
            del out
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
            "timing_source": "CUDA-resident FP16 tensors, torch.cuda.synchronize each call, "
                             "one full forward per pair (incl. 128-multiple zero padding), decode/encode IO excluded",
            "amp_dtype": "float16",
        })
    except Exception as exc:
        rec["status"] = "error"
        rec["reason"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-4000:]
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
    ap.add_argument("--out", default=str(RESULTS / "stage2_5070ti_torch_fp16.json"))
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
        "backend": "torch_fp16",
        "hardware": args.hardware,
        "material": args.material,
        "hardware_info": hardware_info(args.hardware),
        "software": software_info(),
        "clip": {
            "source": MATERIALS[args.material]["source"],
            "slice": MATERIALS[args.material]["slice"],
            "width": args.width, "height": args.height,
            "input_fps": 30.0, "output_fps": 30.0,
            "input_frames": 450, "gt_frames": 450, "comparison_pairs": 449,
            "note": "even frames 0,2,...,898 -> predict odd 1,3,...,899; the last odd frame (899) has no following even frame and is not scored",
        },
        "settings": {
            "scale": 1.0, "warmup": args.warmup, "timing_iters": args.iters,
            "timing_frame_pool": args.pool, "max_pairs": args.max_pairs,
            "dtype": "float16",
            "padding": "ceil(H/128)*128 x ceil(W/128)*128 zero pad then crop (official Practical-RIFE inference rule)",
            "note": "PyTorch FP16 baseline uses the official Practical-RIFE PyTorch IFNet architecture; "
                    "NeoRIFE uses TRT FP16 with FP32 warp coordinates — outputs are measured independently.",
        },
        "updated_at": _iso_now(),
        "generated_at": payload.get("generated_at") or _iso_now(),
    })
    results = {r["model"]: r for r in payload.get("results", [])}

    for i, model in enumerate(models, 1):
        print(f"[{i}/{len(models)}] {model} (torch_fp16)", flush=True)
        weight_path = REPO_ROOT / "weights" / WEIGHT_FILE[model]
        rec = eval_torch(args, model, weight_path, check_by_label.get(model))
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
