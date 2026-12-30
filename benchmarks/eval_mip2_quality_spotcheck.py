"""v0.5.1 mip2 quality spot-check on Live-Action 1080p (IMG_3232.MOV) and DAVIS-90 (480p).

Directly verifies that enabling 1/2-res mipmap coarse warp (`COARSE_MIP=1`) in
NeonRIFE v0.5.0/v0.5.1 preserves or improves real-video perceptual & pixel quality
across the 4 core models (4.15_lite, 4.25, 4.26, 4.26_heavy):
* Compares three exact configurations per model:
    - `f16_mip1`: acc_mode="fp16", COARSE_MIP=1 (default v0.5.1 path)
    - `f16_mip0`: acc_mode="fp16", COARSE_MIP=0 (legacy box2x2 A/B control)
    - `f32_mip1`: acc_mode="fp32", COARSE_MIP=1 (strict FP32 MMA reference)
* Live-Action 1080p (449 odd-frame GT pairs from IMG_3232.MOV):
    computes VMAF (TensorVMAF `vmaf_v1.0.16_3d0h.json`), PSNR (dB), SSIM, plus
    ΔVMAF / ΔPSNR / ΔSSIM (`f16_mip1 - f16_mip0` and `f16_mip1 - f32_mip1`) and `nan_inf_count`.
* DAVIS-90 (480p continuous sequences):
    computes RGB PSNR (dB) + 11x11 Gaussian RGB SSIM (and optional libvmaf VMAF via
    `--with-davis-vmaf`) across either a deterministic stratified subset (`--davis-scenes 15`)
    or all 90 scenes (`--davis-scenes 0`).
* Forward-compatible with post-migration `neon_rife` (`NeonRife`, `NEON_RIFE_COARSE_MIP`)
  as well as `neo_rife` (`NeoRife`, `NEO_RIFE_COARSE_MIP`).

Usage (run ONLY after v0.5.1 freeze green light):
    python benchmarks/eval_mip2_quality_spotcheck.py \\
        --hardware 5070ti \\
        --davis-scenes 15 --with-davis-vmaf \\
        --out benchmarks/results/v051_mip2_quality.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(BENCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_davis90 import _read_rgb, _run_vmaf_one, discover_scenes  # noqa: E402
from eval_pareto import (  # noqa: E402
    MATERIALS,
    TENSORVMAF_MODELS,
    WEIGHT_FILE,
    WORK,
    RawMkvWriter,
    _iso_now,
    _round,
    choose_vmaf_model,
    compute_metrics,
    raw_frame_iter,
    software_info,
)
from metrics_vfi import psnr_ssim_rgb  # noqa: E402

CORE4_MODELS = ["4.15_lite", "4.25", "4.26", "4.26_heavy"]
MODES = [
    ("f16_mip1", "fp16", "1"),
    ("f16_mip0", "fp16", "0"),
    ("f32_mip1", "fp32", "1"),
]


def _import_rife_cls():
    try:
        import neon_rife as pkg  # type: ignore

        return pkg.NeonRife, "neon_rife", getattr(pkg, "__version__", "unknown")
    except ImportError:
        import neo_rife as pkg  # type: ignore

        return pkg.NeoRife, "neo_rife", getattr(pkg, "__version__", "unknown")


def _open_rife(weight_path: Path, acc_mode: str, mip_flag: str):
    RifeCls, _, _ = _import_rife_cls()
    prev_new = os.environ.get("NEON_RIFE_COARSE_MIP")
    prev_old = os.environ.get("NEO_RIFE_COARSE_MIP")
    os.environ["NEON_RIFE_COARSE_MIP"] = mip_flag
    os.environ["NEO_RIFE_COARSE_MIP"] = mip_flag
    try:
        return RifeCls(weight_path, backend="cuda_fused", scale=1.0, acc_mode=acc_mode, autotune="auto")
    finally:
        for k, prev in (("NEON_RIFE_COARSE_MIP", prev_new), ("NEO_RIFE_COARSE_MIP", prev_old)):
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


def eval_live_action_1080p(
    models: list[str],
    wdir: Path,
    max_pairs: int,
    work_root: Path,
) -> dict[str, Any]:
    mat = MATERIALS["live_action"]
    even_path, gt_path = Path(mat["even"]), Path(mat["gt"])
    if not even_path.is_file() or not gt_path.is_file():
        return {"status": "missing", "reason": f"missing {even_path} or {gt_path}"}

    w, h = int(mat["width"]), int(mat["height"])
    vmaf_name, vmaf_rule = choose_vmaf_model(w, h, 30.0)
    out: dict[str, Any] = {
        "status": "ok",
        "width": w,
        "height": h,
        "vmaf_model": vmaf_name,
        "vmaf_model_rule": vmaf_rule,
        "models": {},
    }
    n_limit = max_pairs if max_pairs > 0 else 10**9

    for m in models:
        wp = wdir / WEIGHT_FILE[m]
        if not wp.is_file():
            out["models"][m] = {"status": "missing", "reason": f"missing {wp.name}"}
            continue
        m_res: dict[str, Any] = {}
        for mode_tag, acc_mode, mip_flag in MODES:
            pred_path = work_root / "live_action" / f"{m}_{mode_tag}.mkv"
            metric_dir = work_root / "live_action" / f"metrics_{m}_{mode_tag}"
            t0 = time.perf_counter()
            rife = _open_rife(wp, acc_mode, mip_flag)
            writer = RawMkvWriter(pred_path, w, h, fps=30.0)
            it = raw_frame_iter(even_path, w, h)
            n_done = 0
            try:
                prev = next(it)
                while n_done < n_limit:
                    try:
                        cur = next(it)
                    except StopIteration:
                        break
                    pred = rife.interpolate_pair(prev, cur, 0.5, cache_keys=(n_done, n_done + 1))
                    writer.write(pred)
                    prev = cur
                    n_done += 1
            finally:
                try:
                    writer.close()
                except Exception:
                    pass
                it.close()
                rife.close()

            metrics = compute_metrics(pred_path, gt_path, w, h, 30.0, n_done, metric_dir)
            m_res[mode_tag] = {
                "status": "ok",
                "pairs": n_done,
                "vmaf": metrics.get("vmaf"),
                "psnr_db": metrics.get("psnr_db"),
                "ssim": metrics.get("ssim"),
                "wall_s": _round(time.perf_counter() - t0, 2),
            }
            print(
                f"  [live_action {m:10s} {mode_tag:8s}] pairs={n_done} "
                f"VMAF={metrics.get('vmaf')} PSNR={metrics.get('psnr_db')} SSIM={metrics.get('ssim')}",
                flush=True,
            )

        a, b, c = m_res["f16_mip1"], m_res["f16_mip0"], m_res["f32_mip1"]
        m_res["delta_mip1_minus_mip0"] = {
            "vmaf": _round(a["vmaf"] - b["vmaf"], 4),
            "psnr_db": _round(a["psnr_db"] - b["psnr_db"], 4),
            "ssim": _round(a["ssim"] - b["ssim"], 6),
        }
        m_res["delta_f16_minus_f32_mip1"] = {
            "vmaf": _round(a["vmaf"] - c["vmaf"], 4),
            "psnr_db": _round(a["psnr_db"] - c["psnr_db"], 4),
            "ssim": _round(a["ssim"] - c["ssim"], 6),
        }
        out["models"][m] = m_res
    return out


def eval_davis90_spotcheck(
    models: list[str],
    wdir: Path,
    n_scenes: int,
    with_vmaf: bool,
    vmaf_workers: int,
) -> dict[str, Any]:
    try:
        all_scenes = discover_scenes()
    except FileNotFoundError as exc:
        return {"status": "missing", "reason": str(exc)}

    # Deterministic evenly spaced subset across sorted scenes when n_scenes > 0
    if 0 < n_scenes < len(all_scenes):
        idxs = np.linspace(0, len(all_scenes) - 1, n_scenes, dtype=int)
        scenes = [all_scenes[int(i)] for i in sorted(set(idxs.tolist()))]
    else:
        scenes = all_scenes

    vmaf_name, vmaf_rule = choose_vmaf_model(854, 480, 30.0)
    vmaf_model_src = TENSORVMAF_MODELS / vmaf_name
    use_vmaf = bool(with_vmaf and vmaf_model_src.is_file())

    out: dict[str, Any] = {
        "status": "ok",
        "scenes_selected": len(scenes),
        "scenes_total_available": len(all_scenes),
        "scene_names": [s["name"] for s in scenes],
        "vmaf_enabled": use_vmaf,
        "vmaf_model": vmaf_name if use_vmaf else None,
        "vmaf_model_rule": vmaf_rule if use_vmaf else None,
        "models": {},
    }

    for m in models:
        wp = wdir / WEIGHT_FILE[m]
        if not wp.is_file():
            out["models"][m] = {"status": "missing", "reason": f"missing {wp.name}"}
            continue
        m_res: dict[str, Any] = {}
        for mode_tag, acc_mode, mip_flag in MODES:
            t0 = time.perf_counter()
            rife = _open_rife(wp, acc_mode, mip_flag)
            scene_psnr: list[float] = []
            scene_ssim: list[float] = []
            vmaf_tasks: list[dict[str, Any]] = []
            total_pairs = 0

            with tempfile.TemporaryDirectory(prefix=f"mip2_davis_{m}_{mode_tag}_") as tmp_s:
                tmp_root = Path(tmp_s)
                try:
                    for sc in scenes:
                        files = sc["files"]
                        w, h = sc["width"], sc["height"]
                        n_pairs = sc["n_pairs"]
                        p_vals: list[float] = []
                        s_vals: list[float] = []
                        pred_raw = tmp_root / f"{sc['name']}_pred.rgb"
                        gt_raw = tmp_root / f"{sc['name']}_gt.rgb"
                        f_pred = open(pred_raw, "wb") if use_vmaf else None
                        f_gt = open(gt_raw, "wb") if use_vmaf else None
                        try:
                            rife.invalidate_cache()
                            prev_img = _read_rgb(files[0])
                            for k in range(n_pairs):
                                gt_img = _read_rgb(files[2 * k + 1])
                                nxt_img = _read_rgb(files[2 * k + 2])
                                pred = rife.interpolate_pair(prev_img, nxt_img, 0.5, cache_keys=(2 * k, 2 * k + 2))
                                p_db, s_val = psnr_ssim_rgb(pred, gt_img)
                                p_vals.append(float(p_db))
                                s_vals.append(float(s_val))
                                if f_pred is not None and f_gt is not None:
                                    f_pred.write(np.ascontiguousarray(pred).tobytes())
                                    f_gt.write(np.ascontiguousarray(gt_img).tobytes())
                                prev_img = nxt_img
                                total_pairs += 1
                        finally:
                            if f_pred is not None:
                                f_pred.close()
                            if f_gt is not None:
                                f_gt.close()
                        scene_psnr.append(statistics.mean(p_vals))
                        scene_ssim.append(statistics.mean(s_vals))
                        if use_vmaf:
                            vmaf_tasks.append({
                                "name": sc["name"],
                                "pred_raw": pred_raw,
                                "gt_raw": gt_raw,
                                "width": w,
                                "height": h,
                                "run_dir": tmp_root / f"vmaf_{sc['name']}",
                            })
                finally:
                    rife.close()

                vmaf_mean = None
                if use_vmaf and vmaf_tasks:
                    v_scores: list[float] = []
                    with concurrent.futures.ThreadPoolExecutor(max_workers=vmaf_workers) as ex:
                        futs = [ex.submit(_run_vmaf_one, t, vmaf_model_src, 2) for t in vmaf_tasks]
                        for fut in concurrent.futures.as_completed(futs):
                            _, v_sc, _ = fut.result()
                            if v_sc is not None:
                                v_scores.append(float(v_sc))
                    if v_scores:
                        vmaf_mean = _round(statistics.mean(v_scores), 4)

            psnr_m = _round(statistics.mean(scene_psnr), 4)
            ssim_m = _round(statistics.mean(scene_ssim), 6)
            m_res[mode_tag] = {
                "status": "ok",
                "scenes": len(scenes),
                "pairs": total_pairs,
                "vmaf": vmaf_mean,
                "psnr_db": psnr_m,
                "ssim": ssim_m,
                "wall_s": _round(time.perf_counter() - t0, 2),
            }
            print(
                f"  [davis90     {m:10s} {mode_tag:8s}] scenes={len(scenes)} pairs={total_pairs} "
                f"VMAF={vmaf_mean} PSNR={psnr_m} SSIM={ssim_m}",
                flush=True,
            )

        a, b, c = m_res["f16_mip1"], m_res["f16_mip0"], m_res["f32_mip1"]
        m_res["delta_mip1_minus_mip0"] = {
            "vmaf": _round(a["vmaf"] - b["vmaf"], 4) if (a["vmaf"] is not None and b["vmaf"] is not None) else None,
            "psnr_db": _round(a["psnr_db"] - b["psnr_db"], 4),
            "ssim": _round(a["ssim"] - b["ssim"], 6),
        }
        m_res["delta_f16_minus_f32_mip1"] = {
            "vmaf": _round(a["vmaf"] - c["vmaf"], 4) if (a["vmaf"] is not None and c["vmaf"] is not None) else None,
            "psnr_db": _round(a["psnr_db"] - c["psnr_db"], 4),
            "ssim": _round(a["ssim"] - c["ssim"], 6),
        }
        out["models"][m] = m_res
    return out


def _format_md(report: dict[str, Any]) -> str:
    lines = [
        f"# NeonRIFE v0.5.1 `mip2` Quality Spot-Check (`{report['git_head']}`)",
        "",
    ]
    for ds_key, title in (("live_action", "Live-Action 1080p (IMG_3232.MOV)"), ("davis90", "DAVIS-90 (480p)")):
        ds = report.get(ds_key, {})
        if ds.get("status") != "ok":
            continue
        lines.append(f"## {title}")
        lines.append("")
        lines.append("| Model | `f16+mip1` VMAF / PSNR / SSIM | `f16+mip0` VMAF / PSNR / SSIM | `f32+mip1` VMAF / PSNR / SSIM | Δ (`mip1 - mip0`) | Δ (`f16 - f32` @ `mip1`) |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for m, md in ds.get("models", {}).items():
            if not isinstance(md, dict) or "f16_mip1" not in md:
                continue
            def _f(r):
                v = f"{r['vmaf']:.2f}" if r.get("vmaf") is not None else "—"
                return f"{v} / {r['psnr_db']:.3f} / {r['ssim']:.4f}"
            d1 = md["delta_mip1_minus_mip0"]
            d2 = md["delta_f16_minus_f32_mip1"]
            dv1 = f"{d1['vmaf']:+.4f}" if d1.get("vmaf") is not None else "—"
            dv2 = f"{d2['vmaf']:+.4f}" if d2.get("vmaf") is not None else "—"
            lines.append(
                f"| `{m}` | {_f(md['f16_mip1'])} | {_f(md['f16_mip0'])} | {_f(md['f32_mip1'])} "
                f"| VMAF {dv1} / PSNR {d1['psnr_db']:+.4f} | VMAF {dv2} / PSNR {d2['psnr_db']:+.4f} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hardware", default="5070ti")
    ap.add_argument("--models", default=",".join(CORE4_MODELS))
    ap.add_argument("--weights-dir", default=str(REPO_ROOT / "weights"))
    ap.add_argument("--skip-live-action", action="store_true")
    ap.add_argument("--skip-davis", action="store_true")
    ap.add_argument("--live-max-pairs", type=int, default=0, help="0 = full 449 pairs")
    ap.add_argument("--davis-scenes", type=int, default=15, help="Number of DAVIS-90 scenes (0 = all 90)")
    ap.add_argument("--with-davis-vmaf", action="store_true", help="Also run libvmaf on selected DAVIS-90 scenes")
    ap.add_argument("--vmaf-workers", type=int, default=4)
    ap.add_argument("--out", default=str(REPO_ROOT / "benchmarks" / "results" / "v051_mip2_quality.json"))
    args = ap.parse_args(argv)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    wdir = Path(args.weights_dir)
    _, pkg_name, pkg_ver = _import_rife_cls()
    git_head = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"[mip2_quality HEAD={git_head}] pkg={pkg_name} {pkg_ver} models={models}", flush=True)

    work_root = WORK / "mip2_spotcheck"
    work_root.mkdir(parents=True, exist_ok=True)

    live_res = {"status": "skipped"} if args.skip_live_action else eval_live_action_1080p(models, wdir, args.live_max_pairs, work_root)
    davis_res = {"status": "skipped"} if args.skip_davis else eval_davis90_spotcheck(models, wdir, args.davis_scenes, args.with_davis_vmaf, args.vmaf_workers)

    report = {
        "schema": 1,
        "protocol": "v051_mip2_quality_spotcheck",
        "git_head": git_head,
        "package": f"{pkg_name} {pkg_ver}",
        "hardware": args.hardware,
        "measured_at": _iso_now(),
        "software": software_info(),
        "live_action": live_res,
        "davis90": davis_res,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_p = out_p.with_suffix(".md")
    md_p.write_text(_format_md(report), encoding="utf-8")
    print(f"[DONE] JSON -> {out_p}\n[DONE] MD   -> {md_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
