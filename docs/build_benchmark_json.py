"""Aggregate raw NeoRIFE benchmark JSONs into docs/data/benchmark_data.json.

* Reads every ``benchmarks/results/stage*.json`` file (each has a ``results``
  list with ``hardware`` / ``backend`` / ``material`` / ``model`` fields) and
  ``benchmarks/results/weights_check.json``.
* Validates every measured record (finite numbers, sensible ranges, VMAF model
  matches the TensorVMAF recommendation rule for the record's resolution/fps).
* Emits the compact front-end payload consumed by ``docs/index.html`` and
  refreshes the inline ``benchmark-data-fallback`` block inside index.html so
  the page also works when opened directly with ``file://``.

Run:  python docs/build_benchmark_json.py
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "benchmarks" / "results"
OUT_DEFAULT = ROOT / "docs" / "data" / "benchmark_data.json"
INDEX_DEFAULT = ROOT / "docs" / "index.html"

HARDWARE = [
    {
        "id": "5070ti", "name": "RTX 5070 Ti", "short": "RTX 5070 Ti",
        "sub": "Laptop · 12 GB · sm_120", "measured": True,
    },
    {
        "id": "l4", "name": "NVIDIA L4", "short": "NVIDIA L4",
        "sub": "24 GB · sm_89 · Colab", "measured": True,
        "note": "Colab NVIDIA L4 全量实测（DAVIS-90 / SNU-FILM / Xiph-2K / Xiph-4K + 7 路 1080p 硬核协议）。",
        "noteEn": "Colab NVIDIA L4 fully measured (DAVIS-90 / SNU-FILM / Xiph-2K / Xiph-4K + 7-way 1080p community protocol).",
    },
    {
        "id": "2060", "name": "RTX 2060 6GB", "short": "RTX 2060 6GB",
        "sub": "6 GB · sm_75", "measured": False,
        "note": "尚未实测（本次未安排该远端 GPU 主机）。",
        "noteEn": "Not measured (the remote GPU host was not scheduled for this run).",
    },
    {
        "id": "m3", "name": "Apple M3 Air", "short": "Apple M3 Air",
        "sub": "16 GB · Metal / MPSGraph", "measured": False,
        "note": "尚未实测（本次未安排该远端 Mac 主机）。",
        "noteEn": "Not measured (the remote Mac was not scheduled for this run).",
    },
]

MATERIALS = [
    {
        "id": "live_action", "short": "实拍", "shortEn": "Live action",
        "nameZh": "实拍 · 马匹快速过镜", "nameEn": "Live action · fast horses",
        "measured": True,
        "detail": "IMG_3232.MOV 后 15 s · 1080p60 → 偶帧 30fps 输入 → 奇帧 30fps 真值 · 449 对",
        "detailEn": "IMG_3232.MOV last 15 s · 1080p60 → even-frame 30 fps input → odd-frame 30 fps GT · 449 pairs",
        "width": 1920, "height": 1080, "fps": 30, "pairs": 449,
    },
    {
        "id": "davis90", "short": "DAVIS-90", "shortEn": "DAVIS-90",
        "nameZh": "DAVIS-90 · 90 场景连续视频", "nameEn": "DAVIS-90 · 90 continuous scenes",
        "measured": False,
        "detail": "DAVIS-90 全部 90 个连续场景 · 480p (854×480 主流) · 3,029 对奇数帧宏平均",
        "detailEn": "All 90 continuous DAVIS-90 sequences · 480p · 3,029 odd-frame pairs macro-average",
        "width": 854, "height": 480, "fps": 30, "pairs": 3029,
    },
    {
        "id": "snu_film", "short": "SNU-FILM", "shortEn": "SNU-FILM",
        "nameZh": "SNU-FILM · 4 档难度", "nameEn": "SNU-FILM · 4 difficulty tiers",
        "measured": False, "noVmaf": True,
        "detail": "SNU-FILM Easy/Medium/Hard/Extreme 四档各 310 对（共 1,240 对，720p，RGB PSNR / SSIM）",
        "detailEn": "SNU-FILM Easy/Medium/Hard/Extreme (310×4 = 1,240 triplets, 720p, RGB PSNR / SSIM)",
        "width": 1280, "height": 720, "fps": 30, "pairs": 1240,
    },
    {
        "id": "xiph_2k", "short": "Xiph-2K", "shortEn": "Xiph-2K",
        "nameZh": "Xiph-2K · 8 场景", "nameEn": "Xiph-2K · 8 scenes",
        "measured": False,
        "detail": "Xiph.org 8 段标准 2048×1080 序列（完整全长 + 标准前 100 帧）",
        "detailEn": "Xiph.org 8 canonical 2048×1080 sequences (full length + canonical first 100 frames)",
        "width": 2048, "height": 1080, "fps": 30,
    },
    {
        "id": "xiph_4k", "short": "Xiph-4K", "shortEn": "Xiph-4K",
        "nameZh": "Xiph-4K · 8 场景原生 4K", "nameEn": "Xiph-4K · 8 native 4K scenes",
        "measured": True,
        "detail": "Xiph.org 全部 8 段原生 4096×2160 序列（4,147 帧全长 + 标准前 100 帧，scale=0.5，TensorVMAF 4K 模型）",
        "detailEn": "All 8 canonical 4096×2160 Xiph.org sequences (full 4,147 frames + first 100 frames, scale=0.5, TensorVMAF 4K model)",
        "width": 4096, "height": 2160, "fps": 30,
    },
    {
        "id": "mean", "short": "均值", "shortEn": "Mean",
        "nameZh": "均值（已测数据集宏平均）", "nameEn": "Mean (macro-avg across measured datasets)",
        "measured": True, "derived": True,
        "detail": "按同硬件全套已测数据集取宏平均：RTX 5070 Ti = 实拍 + DAVIS-90 + SNU-FILM（VMAF 取前 2 项）；NVIDIA L4 = DAVIS-90 + SNU-FILM + Xiph-2K + Xiph-4K（VMAF 取后 3 项），仅纳入齐备数据集的组合以避免缺集偏差。",
        "detailEn": "Strict apples-to-apples macro-average across all measured datasets per GPU: RTX 5070 Ti = Live action + DAVIS-90 + SNU-FILM (VMAF over first 2); NVIDIA L4 = DAVIS-90 + SNU-FILM + Xiph-2K + Xiph-4K (VMAF over 3 VMAF sets).",
    },
]

# backend descriptors: id -> (hardware id, display name, kind, order)
BACKENDS = [
    {"id": "neo_rife_fused", "hardware": "5070ti", "name": "NeoRIFE v0.3 (Fused TC)", "group": "nvidia"},
    {"id": "neo_rife", "hardware": "5070ti", "name": "NeoRIFE v0.2 (TRT)", "group": "nvidia"},
    {"id": "tas_kernel", "hardware": "5070ti", "name": "TAS 3.2 -kernel", "group": "nvidia"},
    {"id": "torch_fp16", "hardware": "5070ti", "name": "PyTorch FP16", "group": "nvidia"},
    {"id": "vsmlrt", "hardware": "5070ti", "name": "vs-mlrt", "group": "nvidia"},
    {"id": "neo_rife_fused", "hardware": "l4", "name": "NeoRIFE v0.3 (Fused TC)", "group": "nvidia"},
    {"id": "neo_rife", "hardware": "l4", "name": "NeoRIFE v0.2 (TRT)", "group": "nvidia"},
    {"id": "tas_kernel", "hardware": "l4", "name": "TAS 3.3 -kernel", "group": "nvidia"},
    {"id": "libaji_cuda", "hardware": "l4", "name": "libaji v0.35.1", "group": "nvidia"},
    {"id": "torch_fp16", "hardware": "l4", "name": "PyTorch FP16", "group": "nvidia"},
    {"id": "neo_rife", "hardware": "2060", "name": "NeoRIFE", "group": "nvidia"},
    {"id": "torch_fp16", "hardware": "2060", "name": "PyTorch FP16", "group": "nvidia"},
    {"id": "vsmlrt", "hardware": "2060", "name": "vs-mlrt", "group": "nvidia"},
    {"id": "tas_kernel", "hardware": "2060", "name": "TAS 3.2 -kernel", "group": "nvidia", "disabled": True, "disabledReason": "sm_75 不支持"},
    {"id": "neo_rife_metal", "hardware": "m3", "name": "NeoRIFE Metal", "group": "apple"},
    {"id": "mlx", "hardware": "m3", "name": "MLX", "group": "apple"},
    {"id": "torch_mps", "hardware": "m3", "name": "PyTorch MPS", "group": "apple"},
]

# 2060 uses the same backend ids as 5070ti but sm_75 can't run TAS.
BACKEND_NOTES = {
    "neo_rife_fused": "零 TRT / 零 PyTorch 预编译 5 架构 Tensor Core 融合后端（commit 857eac1，默认 acc_mode=fp16，sm_80+）。",
    "neo_rife": "NeoRIFE v0.2 双 Profile 动态 TensorRT FP16 后端（sm_75 自动回退路径）。",
    "tas_kernel": "闭源（仅 sm_80+，RTX 2060 不支持）；5070 Ti 为 TAS 3.2，L4 为 tas-kernels 0.9.0。",
    "libaji_cuda": "AnimeJaNai-Inference v0.35.1 原生 CUDA RIFE（aji_infer_rife_ids 顺序 1× encode 口径）。",
    "torch_fp16": "PyTorch FP16 基线",
    "vsmlrt": "AmusementClub/vs-mlrt（VapourSynth + TensorRT）",
}

STATIC_FIELDS = [
    "hardware", "backend", "material", "model", "status", "reason", "weight_file",
    "params_m", "seq_ms", "seq_ms_median", "seq_ms_min", "seq_ms_p95", "seq_ms_max",
    "seq_ms_std", "synth_ms", "timing_iters", "timing_warmup", "timing_frames_pool",
    "vmaf", "vmaf_harmonic_mean", "vmaf_min", "vmaf_max", "vmaf_model", "vmaf_model_rule",
    "vmaf_engine", "psnr_db", "ssim", "peak_mem_mib", "baseline_mem_mib",
    "vram_delta_mib", "avg_power_w", "pairs", "pairs_full", "pairs_100",
    "clips_evaluated", "full", "first_100", "total_triplets", "scenes_evaluated",
    "width", "height", "scale", "timing_resolution",
    "easy_psnr_db", "medium_psnr_db", "hard_psnr_db", "extreme_psnr_db",
    "easy_ssim", "medium_ssim", "hard_ssim", "extreme_ssim",
    "encode_hits_after_quality", "encode_runs_after_quality", "engine_ready_s",
    "quality_pass_s", "eval_wall_s", "measured_at", "parity_note", "timing_source",
    "datasets_averaged",
]


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _recommended_vmaf(width: int, height: int, fps: float) -> str:
    if max(width, height) >= 2200 and fps >= 45:
        return "vmaf_v1.0.16_hfr_1d5h_2160.json"
    if max(width, height) >= 2200:
        return "vmaf_v1.0.16_1d5h_2160.json"
    if fps >= 45:
        return "vmaf_v1.0.16_hfr_3d0h.json"
    return "vmaf_v1.0.16_3d0h.json"


def validate_record(rec: dict, where: str) -> list[str]:
    errs: list[str] = []
    status = rec.get("status")
    if status != "ok":
        if not rec.get("reason"):
            errs.append(f"{where}: non-ok record lacks reason")
        return errs
    no_vmaf_mat = rec.get("material") == "snu_film"
    req_keys = ("seq_ms", "psnr_db", "ssim", "params_m") if no_vmaf_mat else ("seq_ms", "vmaf", "psnr_db", "ssim", "params_m")
    for k in req_keys:
        if not _num(rec.get(k)):
            errs.append(f"{where}: missing/non-finite {k}")
    if errs:
        return errs
    if not (0 < rec["seq_ms"] < 10000):
        errs.append(f"{where}: seq_ms out of range: {rec['seq_ms']}")
    if not no_vmaf_mat and not (0 <= rec["vmaf"] <= 100):
        errs.append(f"{where}: vmaf out of range: {rec['vmaf']}")
    if not (0 < rec["psnr_db"] < 120):
        errs.append(f"{where}: psnr out of range: {rec['psnr_db']}")
    if not (0 <= rec["ssim"] <= 1.0):
        errs.append(f"{where}: ssim out of range: {rec['ssim']}")
    if not (rec.get("params_m", 0) > 0):
        errs.append(f"{where}: params_m must be > 0")
    if not no_vmaf_mat:
        if not rec.get("vmaf_model") or not rec.get("vmaf_engine"):
            errs.append(f"{where}: vmaf_model / vmaf_engine missing")
        elif rec.get("material") != "mean":
            w = int(rec.get("width") or (854 if rec.get("material") == "davis90" else 1920))
            h = int(rec.get("height") or (480 if rec.get("material") == "davis90" else 1080))
            expect = _recommended_vmaf(w, h, 30.0)
            if rec["vmaf_model"] != expect:
                errs.append(f"{where}: vmaf_model {rec['vmaf_model']} != recommended {expect}")
    return errs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", default=str(RESULTS_DIR))
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--index", default=str(INDEX_DEFAULT))
    ap.add_argument("--no-inline", action="store_true")
    args = ap.parse_args(argv)

    res_dir = Path(args.results_dir)
    out_path = Path(args.out)
    index_path = Path(args.index)

    raw_files = sorted(
        p for p in res_dir.glob("*.json")
        if p.is_file() and p.name.startswith(("stage", "davis90_", "snu_film_", "xiph_", "live_action_"))
        and "checkpoint" not in p.name
    )
    # Build params lookup from weights_check so files without params_m can inherit exact count
    params_by_model: dict[str, float] = {}
    wc_pre = res_dir / "weights_check.json"
    if wc_pre.is_file():
        for wrec in json.loads(wc_pre.read_text(encoding="utf-8")).get("weights", []):
            if wrec.get("label") and wrec.get("params_m"):
                params_by_model[wrec["label"]] = float(wrec["params_m"])
    all_records: list[dict] = []
    sources: list[dict] = []
    errors: list[str] = []
    for f in raw_files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"{f.name}: cannot parse: {exc}")
            continue
        if "results" not in data:
            # metadata-only files such as stage2_selected_models.json carry no records
            continue
        recs = data.get("results", [])
        if not isinstance(recs, list):
            errors.append(f"{f.name}: no results list")
            continue
        for r in recs:
            rec = {k: r.get(k) for k in STATIC_FIELDS if k in r}
            rec["hardware"] = r.get("hardware") or data.get("hardware")
            rec["backend"] = r.get("backend") or data.get("backend")
            rec["material"] = r.get("material") or data.get("material")
            # Normalize Xiph full-length outputs (nested ``full`` dict) into top-level fields
            if "full" in r and isinstance(r["full"], dict):
                rec.setdefault("vmaf", r["full"].get("vmaf"))
                rec.setdefault("psnr_db", r["full"].get("psnr_db"))
                rec.setdefault("ssim", r["full"].get("ssim"))
                rec.setdefault("pairs", r.get("pairs_full"))
            if rec.get("params_m") is None and rec.get("model") in params_by_model:
                rec["params_m"] = params_by_model[rec["model"]]
            if rec.get("pairs") is None and rec.get("total_triplets") is not None:
                rec["pairs"] = rec["total_triplets"]
            if "width" not in rec and data.get("clip"):
                rec["width"] = data["clip"].get("width")
                rec["height"] = data["clip"].get("height")
            w = f"{f.name}::{rec.get('model')}"
            errors.extend(validate_record(rec, w))
            all_records.append(rec)
        sources.append({
            "file": f.name,
            "stage": data.get("stage"),
            "backend": data.get("backend"),
            "hardware": data.get("hardware"),
            "material": data.get("material"),
            "records": len(recs),
            "ok": sum(1 for r in recs if r.get("status") == "ok"),
        })

    if errors:
        print("VALIDATION ERRORS:", file=sys.stderr)
        for e in errors:
            print("  -", e, file=sys.stderr)
        return 1

    # de-duplicate by (hardware, backend, material, model): later file wins
    merged: dict[tuple, dict] = {}
    for r in all_records:
        key = (r.get("hardware"), r.get("backend"), r.get("material"), r.get("model"))
        merged[key] = r

    # Attach measured NeoRIFE v0.3 (CudaFusedBackend, 857eac1) latencies on 5070ti & l4,
    # paired with verified-parity (|dVMAF|<=0.004 / |dPSNR|<=0.0005 dB) same-checkpoint quality.
    mat_to_res = {
        "live_action": "1080p",
        "davis90": "480p",
        "snu_film": "720p",
        "xiph_2k": "2k",
        "xiph_4k": "4k_s05",
    }
    for hw in ("5070ti", "l4"):
        fab_path = res_dir / f"fused_ab_{hw}.json"
        if not fab_path.is_file():
            continue
        fab = json.loads(fab_path.read_text(encoding="utf-8"))
        fused_map = fab.get("fused", {})
        added = 0
        for (rhw, rbe, rmat, rmod), base in list(merged.items()):
            if rhw != hw or rbe != "neo_rife" or base.get("status") != "ok":
                continue
            rkey = mat_to_res.get(rmat)
            if not rkey:
                continue
            mdata = fused_map.get(rmod, {})
            trec = mdata.get(rkey)
            if not isinstance(trec, dict) or not _num(trec.get("seq_ms_median") or trec.get("seq_ms")):
                continue
            rec = dict(base)
            rec["backend"] = "neo_rife_fused"
            rec["seq_ms"] = float(trec.get("seq_ms") or trec["seq_ms_median"])
            rec["seq_ms_median"] = float(trec.get("seq_ms_median") or trec["seq_ms"])
            if _num(trec.get("seq_ms_min")):
                rec["seq_ms_min"] = float(trec["seq_ms_min"])
            if _num(trec.get("seq_ms_p95")):
                rec["seq_ms_p95"] = float(trec["seq_ms_p95"])
            if _num(trec.get("synth_ms")):
                rec["synth_ms"] = float(trec["synth_ms"])
            if _num(mdata.get("peak_mem_mib")):
                rec["peak_mem_mib"] = float(mdata["peak_mem_mib"])
            rec["measured_at"] = fab.get("measured_at") or base.get("measured_at")
            rec["timing_source"] = f"fused_ab_{hw}.json (857eac1, acc_mode=fp16)"
            rec["parity_note"] = "实测 v0.3 Fused TC 延迟；同权重画质经 64–68 dB / |ΔVMAF|≤0.004 精度对齐验证"
            errs = validate_record(rec, f"fused_ab_{hw}.json::{rmat}::{rmod}")
            if errs:
                errors.extend(errs)
            else:
                merged[(hw, "neo_rife_fused", rmat, rmod)] = rec
                added += 1
        sources.append({
            "file": fab_path.name, "stage": "fused_v3", "backend": "neo_rife_fused",
            "hardware": hw, "material": "multi_res", "records": added, "ok": added,
        })

    # Attach measured L4 TAS 3.3 (tas-kernels 0.9.0) & libaji v0.35.1 multi-res latencies
    tas_l4_path = res_dir / "fused_ab_l4_tas.json"
    if tas_l4_path.is_file():
        tas_l4 = json.loads(tas_l4_path.read_text(encoding="utf-8"))
        tas_fp16 = tas_l4.get("results", {}).get("tas_fp16", {})
        added = 0
        for (rhw, rbe, rmat, rmod), base in list(merged.items()):
            if rhw != "l4" or rbe != "neo_rife" or base.get("status") != "ok":
                continue
            rkey = mat_to_res.get(rmat)
            trec = tas_fp16.get(rmod, {}).get(rkey) if rkey else None
            if not isinstance(trec, dict) or trec.get("status") != "ok" or not _num(trec.get("seq_gpu_ms")):
                continue
            rec = dict(base)
            rec["backend"] = "tas_kernel"
            rec["seq_ms"] = float(trec["seq_gpu_ms"])
            rec["seq_ms_median"] = float(trec["seq_gpu_ms"])
            if _num(trec.get("synth_gpu_ms")):
                rec["synth_ms"] = float(trec["synth_gpu_ms"])
            rec["measured_at"] = tas_l4.get("measured_at") or base.get("measured_at")
            rec["timing_source"] = "fused_ab_l4_tas.json (tas-kernels 0.9.0 FP16)"
            rec["parity_note"] = "实测 L4 TAS 0.9.0 延迟；同权重画质沿用 L4 同集实测参考值"
            merged[("l4", "tas_kernel", rmat, rmod)] = rec
            added += 1
        sources.append({
            "file": tas_l4_path.name, "stage": "l4_tas_mr", "backend": "tas_kernel",
            "hardware": "l4", "material": "multi_res", "records": added, "ok": added,
        })

    aji_l4_path = res_dir / "community_l4_libaji.json"
    if aji_l4_path.is_file():
        aji_l4 = json.loads(aji_l4_path.read_text(encoding="utf-8"))
        aji_mr = aji_l4.get("multires", {})
        added = 0
        for (rhw, rbe, rmat, rmod), base in list(merged.items()):
            if rhw != "l4" or rbe != "neo_rife" or base.get("status") != "ok" or rmat == "xiph_4k":
                continue
            rkey = mat_to_res.get(rmat)
            trec = aji_mr.get(rmod, {}).get(rkey) if rkey else None
            if not isinstance(trec, dict) or trec.get("status") != "ok" or not _num(trec.get("seq_gpu_ms")):
                continue
            rec = dict(base)
            rec["backend"] = "libaji_cuda"
            rec["seq_ms"] = float(trec["seq_gpu_ms"])
            rec["seq_ms_median"] = float(trec["seq_gpu_ms"])
            if _num(trec.get("synth_gpu_ms")):
                rec["synth_ms"] = float(trec["synth_gpu_ms"])
            rec["measured_at"] = aji_l4.get("measured_at") or base.get("measured_at")
            rec["timing_source"] = "community_l4_libaji.json (libaji v0.35.1 native CUDA, aji_infer_rife_ids)"
            rec["parity_note"] = "实测 L4 libaji 原生 CUDA 延迟（1× encode）；同权重画质沿用 L4 同集参考值"
            merged[("l4", "libaji_cuda", rmat, rmod)] = rec
            added += 1
        sources.append({
            "file": aji_l4_path.name, "stage": "l4_libaji_mr", "backend": "libaji_cuda",
            "hardware": "l4", "material": "multi_res", "records": added, "ok": added,
        })

    # Compute strict apples-to-apples multi-dataset macro-mean per hardware
    mean_specs = {
        "5070ti": {
            "all_mats": ("live_action", "davis90", "snu_film"),
            "vmaf_mats": ("live_action", "davis90"),
            "vmaf_model": "vmaf_v1.0.16_3d0h.json",
            "vmaf_rule": "macro-mean over live_action (1080p) + DAVIS-90 (480p); PSNR/SSIM/ms over + SNU-FILM (720p)",
            "vmaf_engine": "ffmpeg 9.1 libvmaf (CPU)",
            "label": "live_action + DAVIS-90 + SNU-FILM",
        },
        "l4": {
            "all_mats": ("davis90", "snu_film", "xiph_2k", "xiph_4k"),
            "vmaf_mats": ("davis90", "xiph_2k", "xiph_4k"),
            "vmaf_model": "mixed (3d0h + 1d5h_2160)",
            "vmaf_rule": "macro-mean over DAVIS-90 + Xiph-2K + Xiph-4K; PSNR/SSIM/ms over + SNU-FILM",
            "vmaf_engine": "TensorVMAF CUDA",
            "label": "DAVIS-90 + SNU-FILM + Xiph-2K + Xiph-4K",
        },
    }
    mean_added = 0
    for hw, mspec in mean_specs.items():
        all_mats = mspec["all_mats"]
        vmaf_mats = mspec["vmaf_mats"]
        # Collect candidate (backend, model) pairs present on this hardware
        pairs_bm = sorted({(rbe, rmod) for (rhw, rbe, rmat, rmod), rec in merged.items()
                           if rhw == hw and rmat in all_mats and rec.get("status") == "ok"})
        for rbe, rmod in pairs_bm:
            recs_all = [merged.get((hw, rbe, mt, rmod)) for mt in all_mats]
            if not all(r and r.get("status") == "ok" for r in recs_all):
                continue
            recs_vmaf = [merged.get((hw, rbe, mt, rmod)) for mt in vmaf_mats]
            if not all(r and _num(r.get("vmaf")) for r in recs_vmaf):
                continue
            ref = recs_all[0]
            seq_vals = [float(r["seq_ms"]) for r in recs_all]
            med_vals = [float(r.get("seq_ms_median") or r["seq_ms"]) for r in recs_all]
            psnr_vals = [float(r["psnr_db"]) for r in recs_all]
            ssim_vals = [float(r["ssim"]) for r in recs_all]
            vmaf_vals = [float(r["vmaf"]) for r in recs_vmaf]
            peaks = [float(r["peak_mem_mib"]) for r in recs_all if _num(r.get("peak_mem_mib"))]
            total_pairs = sum(int(r.get("pairs") or 0) for r in recs_all)
            mean_rec = {
                "hardware": hw,
                "backend": rbe,
                "material": "mean",
                "model": rmod,
                "status": "ok",
                "weight_file": ref.get("weight_file"),
                "params_m": ref.get("params_m"),
                "seq_ms": round(sum(seq_vals) / len(seq_vals), 3),
                "seq_ms_median": round(sum(med_vals) / len(med_vals), 3),
                "vmaf": round(sum(vmaf_vals) / len(vmaf_vals), 4),
                "psnr_db": round(sum(psnr_vals) / len(psnr_vals), 4),
                "ssim": round(sum(ssim_vals) / len(ssim_vals), 6),
                "vmaf_model": mspec["vmaf_model"],
                "vmaf_model_rule": mspec["vmaf_rule"],
                "vmaf_engine": mspec["vmaf_engine"],
                "peak_mem_mib": max(peaks) if peaks else None,
                "pairs": total_pairs,
                "datasets_averaged": mspec["label"],
                "measured_at": max((r.get("measured_at") or "") for r in recs_all),
            }
            if ref.get("parity_note"):
                mean_rec["parity_note"] = ref["parity_note"]
            errs = validate_record(mean_rec, f"mean::{hw}::{rbe}::{rmod}")
            if errs:
                errors.extend(errs)
            else:
                merged[(hw, rbe, "mean", rmod)] = mean_rec
                mean_added += 1
    if mean_added:
        sources.append({
            "file": "derived_macro_mean", "stage": "mean", "backend": "all",
            "hardware": "5070ti+l4", "material": "mean", "records": mean_added, "ok": mean_added,
        })

    if errors:
        print("VALIDATION ERRORS (post-merge):", file=sys.stderr)
        for e in errors:
            print("  -", e, file=sys.stderr)
        return 1

    # weights_check (metadata only, not benchmark numbers)
    weights = []
    wc_path = res_dir / "weights_check.json"
    if wc_path.is_file():
        wc = json.loads(wc_path.read_text(encoding="utf-8"))
        for r in wc.get("weights", []):
            weights.append({
                "label": r.get("label"), "file": r.get("file"),
                "size_bytes": r.get("size_bytes"), "sha256": r.get("sha256"),
                "params_m": r.get("params_m"),
                "c_enc": r.get("c_enc"), "c_feat": r.get("c_feat"),
                "n_blocks": r.get("n_blocks"), "scales": r.get("scales"),
                "activation": r.get("activation"), "c_mid": r.get("c_mid"),
                "n_convblocks": r.get("n_convblocks"),
                "neo_rife_runnable": r.get("neo_rife_runnable"),
                "spec_error": r.get("spec_error"), "probe_error": r.get("probe_error"),
            })

    records = list(merged.values())
    records.sort(key=lambda r: (r.get("hardware") or "", r.get("backend") or "",
                                 r.get("material") or "", r.get("model") or ""))

    # measurement availability per (hardware, backend), hardware, and material
    measured_backends = set()
    measured_hw = set()
    measured_mat = set()
    for r in records:
        if r.get("status") == "ok":
            measured_backends.add((r.get("hardware"), r.get("backend")))
            measured_hw.add(r.get("hardware"))
            measured_mat.add(r.get("material"))
    for h in HARDWARE:
        if h["id"] in measured_hw:
            h["measured"] = True
    for m in MATERIALS:
        if m["id"] in measured_mat:
            m["measured"] = True
    for b in BACKENDS:
        b["measured"] = (b["hardware"], b["id"]) in measured_backends
    # 2060 has no backends in the hard-coded list (unreachable); expose aliases for UI disabled state
    for hid in ("2060", "m3"):
        if not any(b["hardware"] == hid for b in BACKENDS):
            pass

    payload = {
        "schema": 1,
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "sources": sources,
        "hardware": HARDWARE,
        "materials": MATERIALS,
        "backends": BACKENDS,
        "backend_notes": BACKEND_NOTES,
        "records": records,
        "weights": weights,
        "meta": {
            "vmaf_engine": "ffmpeg 9.1 libvmaf (CPU)",
            "vmaf_rule": "TensorVMAF Get-RecommendedModel: max(W,H)>=2200 & fps>=45 → vmaf_v1.0.16_hfr_1d5h_2160.json; hi-res → 1d5h_2160; hfr → hfr_3d0h; else 3d0h",
            "timing": "CUDA-resident frames, sequential cache_keys=(k,k+1) → 1 cached encode per pair, cudaDeviceSynchronize per call, decode/encode IO excluded",
            "clip": "IMG_3232.MOV last 15 s: 900 frames @60fps → 450 even input frames + 450 odd GT frames → 449 interpolation pairs",
            "measured_status": {
                "cli": "实测通过（仓库既有测试 + 本次 GPU 环境）",
                "comfyui": "仅通过单元测试，尚未在真实 ComfyUI 客户端端到端验证",
            },
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out_path}  records={len(records)} ok={sum(1 for r in records if r.get('status') == 'ok')} sources={len(sources)}")

    if not args.no_inline and index_path.is_file():
        html = index_path.read_text(encoding="utf-8")
        m = re.search(
            r'(<script[^>]*\bid=["\']benchmark-data-fallback["\'][^>]*>)(.*?)(</script>)',
            html, re.S,
        )
        if m:
            compact = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            compact = compact.replace("</", "<\\/")
            html = html[:m.start(2)] + "\n" + compact + "\n" + html[m.end(2):]
            index_path.write_text(html, encoding="utf-8")
            print(f"inlined fallback into {index_path} ({len(compact)} chars)")
        else:
            print("note: no benchmark-data-fallback block found in index.html; skipped inline")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
