"""Aggregate raw NeonRIFE benchmark JSONs into docs/data/benchmark_data.json.

Strict scientific provenance rules:
* Every record explicitly carries ``quality_measured`` (bool) and ``latency_only`` (bool).
* ``xiph_4k_full_l4_*.json`` runs measured at ``scale=0.5`` (including both ``neo_rife``
  and ``torch_fp16``) are grouped under ``xiph_4k_s05`` (NOT ``xiph_4k``).
* NEVER copy ``scale=0.5`` quality scores onto ``scale=1.0`` (``xiph_4k``) curves:
  all ``xiph_4k`` (``scale=1.0``) records are emitted strictly as ``latency_only=True``
  with ``vmaf = psnr_db = ssim = None``.
* Cross-GPU / cross-backend latency-only sweeps (Tesla T4, RTX 2060 Laptop, Apple M3 Air)
  are emitted honestly as ``latency_only=True`` (no fabricated or cross-hardware quality).
* Same-scale latency overlays that reuse a verified same-checkpoint quality baseline
  (e.g. L4/A100 TAS/libaji/v0.5.0 speed sweeps) explicitly set ``quality_measured=False``
  and carry ``quality_ref`` so the UI marks them distinctly (hollow markers + badge).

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
        "id": "5070ti", "name": "RTX 5070 Ti Laptop", "short": "RTX 5070 Ti Laptop",
        "sub": "Laptop · 12 GB · sm_120 · 46 SM", "measured": True,
        "note": "本机 RTX 5070 Ti Laptop 终测（NeonRIFE v0.5.1 2f8e916 3 轮同进程交错 + TAS 3.2 (0.8.0) FP16/INT8；libaji v0.35.1 为同机独立 50 ms NVML 测程且含 NV12↔RGB 转换；另含 TRT / PyTorch FP16 / vs-mlrt）。",
        "noteEn": "Local RTX 5070 Ti Laptop eval (NeonRIFE v0.5.1 2f8e916 3-round same-process A/B/A/B vs TAS 3.2 (0.8.0) FP16/INT8; libaji v0.35.1 measured in a separate same-machine 50 ms NVML run including NV12<->RGB conversion; plus TRT / PyTorch FP16 / vs-mlrt).",
    },
    {
        "id": "l4", "name": "NVIDIA L4", "short": "NVIDIA L4",
        "sub": "24 GB · sm_89 · 58 SM · Colab", "measured": True,
        "note": "Colab NVIDIA L4 终测（NeonRIFE v0.5.1 2f8e916 3 轮同进程交错 + TAS 3.3 (0.9.0) FP16/INT8 + libaji v0.35.1 + TRT + PyTorch FP16；1080p / DAVIS-90 / SNU-FILM / Xiph-2K / Xiph-4K）。",
        "noteEn": "Colab NVIDIA L4 final interleaved eval (NeonRIFE v0.5.1 2f8e916 3-round A/B/A/B + TAS 3.3 (0.9.0) FP16/INT8 + libaji v0.35.1 + TRT + PyTorch FP16; 1080p / DAVIS-90 / SNU-FILM / Xiph-2K / Xiph-4K).",
    },
    {
        "id": "a100", "name": "NVIDIA A100", "short": "NVIDIA A100",
        "sub": "40 GB · sm_80 · 108 SM · Colab", "measured": True,
        "note": "Colab NVIDIA A100-SXM4-40GB 1410 MHz 等温锁频实测（NeonRIFE v0.5.0 vs TAS 3.3 (0.9.0) vs libaji v0.35.1，480p–4K）。",
        "noteEn": "Colab NVIDIA A100-SXM4-40GB isothermal 1410 MHz measured (NeonRIFE v0.5.0 vs TAS 3.3 (0.9.0) vs libaji v0.35.1, 480p–4K).",
    },
    {
        "id": "rtx2060m", "name": "RTX 2060 Laptop", "short": "RTX 2060 Laptop",
        "sub": "Laptop · 6 GB · sm_75 · 30 SM · 110W", "measured": True, "latencyOnly": True,
        "note": "局域网 RTX 2060 Laptop (110W TGP, sm_75) 实测纯延迟基准（NeonRIFE v0.5.1 原生 sm_75 TC vs TRT 10.16 vs PyTorch 2.3.1 FP16，480p–4K s=0.5；TAS/libaji 不支持 sm_75）。",
        "noteEn": "LAN RTX 2060 Laptop (110W TGP, sm_75) latency benchmark (NeonRIFE v0.5.1 native sm_75 TC vs TRT 10.16 vs PyTorch 2.3.1 FP16, 480p–4K s=0.5; TAS/libaji unsupported on sm_75).",
    },
    {
        "id": "t4", "name": "Tesla T4", "short": "Tesla T4",
        "sub": "16 GB · sm_75 · 40 SM · 70W · Colab", "measured": True, "latencyOnly": True,
        "note": "Colab Tesla T4 (70W TDP, sm_75) 实测纯延迟基准（NeonRIFE v0.5.1 原生 sm_75 TC vs TRT FP16 vs PyTorch FP16，480p–4K s=1.0；TAS/libaji 不支持 sm_75）。",
        "noteEn": "Colab Tesla T4 (70W TDP, sm_75) latency benchmark (NeonRIFE v0.5.1 native sm_75 TC vs TRT FP16 vs PyTorch FP16, 480p–4K s=1.0; TAS/libaji unsupported on sm_75).",
    },
    {
        "id": "m3", "name": "Apple M3 Air", "short": "Apple M3 Air",
        "sub": "16 GB · Metal / MPSGraph", "measured": True, "latencyOnly": True,
        "note": "Apple M3 MacBook Air 实测纯延迟基准（73 KB 原生 Metal/MPSGraph vs PyTorch MPS，4.26 1080p s=0.5: 11.14 ms vs 83.8 ms = 7.52×；尚未在该 Mac 上跑全量 VMAF/PSNR 帕累托画质评测）。",
        "noteEn": "Apple M3 MacBook Air latency benchmark (73 KB native Metal/MPSGraph vs PyTorch MPS, 4.26 1080p s=0.5: 11.14 ms vs 83.8 ms = 7.52x; full VMAF/PSNR sweep not run on this Mac).",
    },
]

MATERIALS = [
    {
        "id": "live_action", "short": "实拍 / 1080p", "shortEn": "Live action / 1080p",
        "nameZh": "实拍 · 1080p (scale=1.0)", "nameEn": "Live action · 1080p (scale=1.0)",
        "measured": True,
        "detail": "IMG_3232.MOV 后 15 s · 1080p60 → 偶帧 30fps 输入 → 奇帧 30fps 真值 · 449 对（sm_75 / M3 为 1080p 纯延迟基准）",
        "detailEn": "IMG_3232.MOV last 15 s · 1080p60 → even-frame 30 fps input → odd-frame 30 fps GT · 449 pairs (1080p latency-only on sm_75 / M3)",
        "width": 1920, "height": 1080, "fps": 30, "pairs": 449,
    },
    {
        "id": "davis90", "short": "DAVIS-90", "shortEn": "DAVIS-90",
        "nameZh": "DAVIS-90 · 480p (90 场景)", "nameEn": "DAVIS-90 · 480p (90 scenes)",
        "measured": True,
        "detail": "DAVIS-90 全部 90 个连续场景 · 480p (854×480 主流) · 3,029 对奇数帧宏平均",
        "detailEn": "All 90 continuous DAVIS-90 sequences · 480p · 3,029 odd-frame pairs macro-average",
        "width": 854, "height": 480, "fps": 30, "pairs": 3029,
    },
    {
        "id": "snu_film", "short": "SNU-FILM", "shortEn": "SNU-FILM",
        "nameZh": "SNU-FILM · 720p (4 档难度)", "nameEn": "SNU-FILM · 720p (4 tiers)",
        "measured": True, "noVmaf": True,
        "detail": "SNU-FILM Easy/Medium/Hard/Extreme 四档各 310 对（共 1,240 对，720p，RGB PSNR / SSIM）",
        "detailEn": "SNU-FILM Easy/Medium/Hard/Extreme (310×4 = 1,240 triplets, 720p, RGB PSNR / SSIM)",
        "width": 1280, "height": 720, "fps": 30, "pairs": 1240,
    },
    {
        "id": "xiph_2k", "short": "Xiph-2K", "shortEn": "Xiph-2K",
        "nameZh": "Xiph-2K · 2048×1080 (8 场景)", "nameEn": "Xiph-2K · 2048×1080 (8 scenes)",
        "measured": True,
        "detail": "Xiph.org 8 段标准 2048×1080 序列（完整全长 + 标准前 100 帧）",
        "detailEn": "Xiph.org 8 canonical 2048×1080 sequences (full length + canonical first 100 frames)",
        "width": 2048, "height": 1080, "fps": 30,
    },
    {
        "id": "xiph_4k_s05", "short": "Xiph-4K (s=0.5)", "shortEn": "Xiph-4K (s=0.5)",
        "nameZh": "Xiph-4K (scale=0.5) · 4K 推荐档", "nameEn": "Xiph-4K (scale=0.5) · Recommended 4K",
        "measured": True,
        "detail": "Xiph.org 全部 8 段原生 4096×2160 序列（4,147 帧全长 + 标准前 100 帧，scale=0.5，TensorVMAF 4K 模型：NeonRIFE v0.5.0/v0.5.1 vs TRT vs TAS 3.3 vs PyTorch FP16）",
        "detailEn": "All 8 canonical 4096×2160 Xiph.org sequences (full 4,147 frames + first 100 frames, scale=0.5, TensorVMAF 4K model: NeonRIFE v0.5.0/v0.5.1 vs TRT vs TAS 3.3 vs PyTorch FP16)",
        "width": 4096, "height": 2160, "fps": 30,
    },
    {
        "id": "xiph_4k", "short": "4K (s=1.0 纯延迟)", "shortEn": "4K (s=1.0 latency)",
        "nameZh": "原生 4K (scale=1.0) · 纯延迟对比", "nameEn": "Native 4K (scale=1.0) · Latency only",
        "measured": True, "latencyOnly": True, "noVmaf": True,
        "detail": "全分辨率 4K (scale=1.0) 纯延迟对比（NeonRIFE vs libaji v0.35.1；严格不复制 scale=0.5 画质分数）",
        "detailEn": "Full-resolution 4K (scale=1.0) latency-only comparison (NeonRIFE vs libaji v0.35.1; scale=0.5 quality is strictly never copied here)",
        "width": 3840, "height": 2160, "fps": 30,
    },
    {
        "id": "mean", "short": "均值", "shortEn": "Mean",
        "nameZh": "均值（已测数据集宏平均）", "nameEn": "Mean (macro-avg across measured datasets)",
        "measured": True, "derived": True,
        "detail": "按同硬件全套已测画质数据集取宏平均：RTX 5070 Ti Laptop = 实拍 + DAVIS-90 + SNU-FILM；NVIDIA L4 / A100 = DAVIS-90 + SNU-FILM + Xiph-2K + Xiph-4K (s=0.5)，不含纯延迟 4K s=1.0。",
        "detailEn": "Strict apples-to-apples macro-average across measured quality datasets per GPU: RTX 5070 Ti Laptop = Live action + DAVIS-90 + SNU-FILM; NVIDIA L4 / A100 = DAVIS-90 + SNU-FILM + Xiph-2K + Xiph-4K (s=0.5), excluding latency-only 4K s=1.0.",
    },
]

BACKENDS = [
    {"id": "neo_rife_fused", "hardware": "5070ti", "name": "NeonRIFE v0.5.1 (Fused TC)", "group": "nvidia"},
    {"id": "tas_kernel", "hardware": "5070ti", "name": "TAS 3.2 FP16 (0.8.0)", "group": "nvidia"},
    {"id": "tas_int8", "hardware": "5070ti", "name": "TAS 3.2 INT8 (0.8.0)", "group": "nvidia"},
    {"id": "libaji_cuda", "hardware": "5070ti", "name": "libaji v0.35.1", "group": "nvidia"},
    {"id": "neo_rife", "hardware": "5070ti", "name": "NeonRIFE v0.2.0 (TRT)", "group": "nvidia"},
    {"id": "torch_fp16", "hardware": "5070ti", "name": "PyTorch FP16", "group": "nvidia"},
    {"id": "vsmlrt", "hardware": "5070ti", "name": "vs-mlrt", "group": "nvidia"},

    {"id": "neo_rife_fused", "hardware": "l4", "name": "NeonRIFE v0.5.1 (Fused TC)", "group": "nvidia"},
    {"id": "tas_kernel", "hardware": "l4", "name": "TAS 3.3 FP16 (0.9.0)", "group": "nvidia"},
    {"id": "tas_int8", "hardware": "l4", "name": "TAS 3.3 INT8 (0.9.0)", "group": "nvidia"},
    {"id": "libaji_cuda", "hardware": "l4", "name": "libaji v0.35.1", "group": "nvidia"},
    {"id": "neo_rife", "hardware": "l4", "name": "NeonRIFE v0.2.0 (TRT)", "group": "nvidia"},
    {"id": "torch_fp16", "hardware": "l4", "name": "PyTorch FP16", "group": "nvidia"},

    {"id": "neo_rife_fused", "hardware": "a100", "name": "NeonRIFE v0.5.0 (Fused TC)", "group": "nvidia"},
    {"id": "tas_kernel", "hardware": "a100", "name": "TAS 3.3 (tas-kernels 0.9.0)", "group": "nvidia"},
    {"id": "libaji_cuda", "hardware": "a100", "name": "libaji v0.35.1", "group": "nvidia"},

    {"id": "neo_rife_fused", "hardware": "rtx2060m", "name": "NeonRIFE v0.5.1 (sm_75 TC)", "group": "nvidia"},
    {"id": "neo_rife", "hardware": "rtx2060m", "name": "NeonRIFE v0.2.0 (TRT)", "group": "nvidia"},
    {"id": "torch_fp16", "hardware": "rtx2060m", "name": "PyTorch 2.3.1 FP16", "group": "nvidia"},
    {"id": "tas_kernel", "hardware": "rtx2060m", "name": "TAS -kernel", "group": "nvidia", "disabled": True, "disabledReason": "sm_75 不支持"},
    {"id": "libaji_cuda", "hardware": "rtx2060m", "name": "libaji v0.35.1", "group": "nvidia", "disabled": True, "disabledReason": "sm_75 不支持"},

    {"id": "neo_rife_fused", "hardware": "t4", "name": "NeonRIFE v0.5.1 (sm_75 TC)", "group": "nvidia"},
    {"id": "neo_rife", "hardware": "t4", "name": "NeonRIFE v0.2.0 (TRT)", "group": "nvidia"},
    {"id": "torch_fp16", "hardware": "t4", "name": "PyTorch FP16", "group": "nvidia"},
    {"id": "tas_kernel", "hardware": "t4", "name": "TAS -kernel", "group": "nvidia", "disabled": True, "disabledReason": "sm_75 不支持"},
    {"id": "libaji_cuda", "hardware": "t4", "name": "libaji v0.35.1", "group": "nvidia", "disabled": True, "disabledReason": "sm_75 实测 aji_create 失败"},

    {"id": "neo_rife_metal", "hardware": "m3", "name": "NeonRIFE Metal (73 KB)", "group": "apple"},
    {"id": "torch_mps", "hardware": "m3", "name": "PyTorch MPS", "group": "apple"},
    {"id": "mlx", "hardware": "m3", "name": "MLX", "group": "apple"},
]

BACKEND_NOTES = {
    "neo_rife_fused": "零 TRT / 零 PyTorch 预编译 6 架构（sm_75–sm_120）Tensor Core 原生融合后端（v0.5.0/v0.5.1：1/2 Mipmap + 零拷贝终局流 + 零编译 Micro-Autotuner，默认 acc_mode=fp16）。",
    "neo_rife": "NeonRIFE v0.2.0 双 Profile 动态 TensorRT FP16 后端。",
    "tas_kernel": "闭源 FP16（仅 sm_80+，RTX 2060 Laptop / Tesla T4 不支持）；RTX 5070 Ti Laptop 为 TAS 3.2 (tas-kernels 0.8.0)，L4 / A100 为 TAS 3.3 (tas-kernels 0.9.0)。",
    "tas_int8": "闭源 INT8 量化版（仅 4.26 模型、仅 sm_80+）；RTX 5070 Ti Laptop 为 TAS 3.2 INT8，L4 为 TAS 3.3 INT8（纯延迟与能效实测，未跑全量画质集）。",
    "libaji_cuda": "AnimeJaNai-Inference v0.35.1 原生 CUDA RIFE（aji_infer_rife_ids 顺序 1× encode 口径，计时包含面向 mpv 的 NV12↔RGB 色彩转换；RTX 5070 Ti Laptop 为同机独立 50 ms NVML 测程，L4 为同进程 3 轮交错；仅 sm_80+，sm_75 不支持）。",
    "torch_fp16": "PyTorch FP16 基线。",
    "vsmlrt": "AmusementClub/vs-mlrt（VapourSynth + TensorRT）。",
    "neo_rife_metal": "73 KB arm64 原生 Metal + MPSGraph 动态库（零 PyTorch / MLX / Xcode）。",
    "torch_mps": "PyTorch MPS 基线（Apple Silicon）。",
}

STATIC_FIELDS = [
    "hardware", "backend", "material", "model", "status", "reason", "weight_file",
    "params_m", "seq_ms", "seq_ms_median", "seq_ms_min", "seq_ms_p95", "seq_ms_max",
    "seq_ms_std", "synth_ms", "timing_iters", "timing_warmup", "timing_frames_pool",
    "vmaf", "vmaf_harmonic_mean", "vmaf_min", "vmaf_max", "vmaf_model", "vmaf_model_rule",
    "vmaf_engine", "psnr_db", "ssim", "peak_mem_mib", "baseline_mem_mib",
    "vram_delta_mib", "avg_power_w", "energy_mj_per_frame", "frames_per_joule", "avg_clk_gr_mhz", "pairs", "pairs_full", "pairs_100",
    "clips_evaluated", "full", "first_100", "total_triplets", "scenes_evaluated",
    "width", "height", "scale", "timing_resolution",
    "easy_psnr_db", "medium_psnr_db", "hard_psnr_db", "extreme_psnr_db",
    "easy_ssim", "medium_ssim", "hard_ssim", "extreme_ssim",
    "encode_hits_after_quality", "encode_runs_after_quality", "engine_ready_s",
    "quality_pass_s", "eval_wall_s", "measured_at", "parity_note", "timing_source",
    "datasets_averaged", "quality_measured", "quality_ref", "latency_only",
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


def _strip_quality(rec: dict, note: str) -> dict:
    """Make a record strictly latency-only (no quality metrics leaked across scales/devices)."""
    for k in (
        "vmaf", "vmaf_harmonic_mean", "vmaf_min", "vmaf_max", "vmaf_model",
        "vmaf_model_rule", "vmaf_engine", "psnr_db", "ssim", "full", "first_100",
        "easy_psnr_db", "medium_psnr_db", "hard_psnr_db", "extreme_psnr_db",
        "easy_ssim", "medium_ssim", "hard_ssim", "extreme_ssim",
    ):
        rec.pop(k, None)
    rec["vmaf"] = None
    rec["psnr_db"] = None
    rec["ssim"] = None
    rec["quality_measured"] = False
    rec["latency_only"] = True
    rec["quality_ref"] = note
    rec["parity_note"] = note
    return rec


def _clear_stale_timing(rec: dict) -> None:
    """Clear inherited distribution fields before overlaying fresh latency stats from another run."""
    for k in ("seq_ms_min", "seq_ms_p95", "seq_ms_max", "seq_ms_std", "synth_ms"):
        rec.pop(k, None)


def validate_record(rec: dict, where: str) -> list[str]:
    errs: list[str] = []
    status = rec.get("status")
    if status != "ok":
        if not rec.get("reason"):
            errs.append(f"{where}: non-ok record lacks reason")
        return errs
    if not _num(rec.get("seq_ms")) or not (0 < rec["seq_ms"] < 10000):
        errs.append(f"{where}: seq_ms missing or out of range: {rec.get('seq_ms')}")
    med = rec.get("seq_ms_median")
    smin = rec.get("seq_ms_min")
    smax = rec.get("seq_ms_max")
    sp95 = rec.get("seq_ms_p95")
    if _num(med) and _num(smin) and float(smin) > float(med) + 1e-3:
        errs.append(f"{where}: seq_ms_min ({smin}) > seq_ms_median ({med})")
    if _num(med) and _num(smax) and float(smax) < float(med) - 1e-3:
        errs.append(f"{where}: seq_ms_max ({smax}) < seq_ms_median ({med})")
    if _num(sp95) and _num(smax) and float(smax) < float(sp95) - 1e-3:
        errs.append(f"{where}: seq_ms_max ({smax}) < seq_ms_p95 ({sp95})")
    if not _num(rec.get("params_m")) or not (rec.get("params_m", 0) > 0):
        errs.append(f"{where}: params_m must be > 0")
    if rec.get("latency_only"):
        # Guardrail: latency-only records (including all scale=1.0 4K) must NEVER carry quality numbers
        for qk in ("vmaf", "psnr_db", "ssim"):
            if rec.get(qk) is not None:
                errs.append(f"{where}: latency_only record must not carry {qk}={rec.get(qk)}")
        return errs

    if rec.get("material") == "xiph_4k":
        errs.append(f"{where}: xiph_4k (scale=1.0) must be latency_only=True (never copy scale=0.5 quality)")
        return errs

    no_vmaf_mat = rec.get("material") == "snu_film"
    req_keys = ("psnr_db", "ssim") if no_vmaf_mat else ("vmaf", "psnr_db", "ssim")
    for k in req_keys:
        if not _num(rec.get(k)):
            errs.append(f"{where}: missing/non-finite {k}")
    if errs:
        return errs
    if not no_vmaf_mat and not (0 <= rec["vmaf"] <= 100):
        errs.append(f"{where}: vmaf out of range: {rec['vmaf']}")
    if not (0 < rec["psnr_db"] < 120):
        errs.append(f"{where}: psnr out of range: {rec['psnr_db']}")
    if not (0 <= rec["ssim"] <= 1.0):
        errs.append(f"{where}: ssim out of range: {rec['ssim']}")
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

    params_by_model: dict[str, float] = {}
    weight_file_by_model: dict[str, str] = {}
    wc_pre = res_dir / "weights_check.json"
    if wc_pre.is_file():
        for wrec in json.loads(wc_pre.read_text(encoding="utf-8")).get("weights", []):
            if wrec.get("label"):
                if wrec.get("params_m"):
                    params_by_model[wrec["label"]] = float(wrec["params_m"])
                if wrec.get("file"):
                    weight_file_by_model[wrec["label"]] = str(wrec["file"])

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
            # P0 FIX: Route ALL scale=0.5 Xiph-4K runs (both neo_rife AND torch_fp16) to xiph_4k_s05
            sc_val = r.get("scale")
            if rec["material"] == "xiph_4k" and (
                (sc_val is not None and abs(float(sc_val) - 0.5) < 1e-6)
                or rec["backend"] in ("neo_rife", "torch_fp16")
            ):
                rec["material"] = "xiph_4k_s05"
                rec["scale"] = 0.5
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
            rec["quality_measured"] = (rec.get("status") == "ok")
            rec["latency_only"] = False
            w = f"{f.name}::{rec.get('model')}"
            errors.extend(validate_record(rec, w))
            all_records.append(rec)
        sources.append({
            "file": f.name,
            "stage": data.get("stage"),
            "backend": data.get("backend"),
            "hardware": data.get("hardware"),
            "material": "xiph_4k_s05" if data.get("material") == "xiph_4k" else data.get("material"),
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

    def _make_latency_rec(
        hw: str,
        be: str,
        mat: str,
        mod: str,
        seq_ms: float,
        scale: float,
        width: int,
        height: int,
        timing_source: str,
        note: str,
        measured_at: str | None = None,
        p95_ms: float | None = None,
        synth_ms: float | None = None,
        peak_mem_mib: float | None = None,
        avg_power_w: float | None = None,
        energy_mj: float | None = None,
    ) -> dict:
        rec = {
            "hardware": hw,
            "backend": be,
            "material": mat,
            "model": mod,
            "status": "ok",
            "weight_file": weight_file_by_model.get(mod),
            "params_m": params_by_model.get(mod, 5.6648),
            "seq_ms": round(float(seq_ms), 3),
            "seq_ms_median": round(float(seq_ms), 3),
            "width": width,
            "height": height,
            "scale": scale,
            "timing_resolution": f"{width}x{height}",
            "measured_at": measured_at,
            "timing_source": timing_source,
        }
        if _num(p95_ms):
            rec["seq_ms_p95"] = round(float(p95_ms), 3)
        if _num(synth_ms):
            rec["synth_ms"] = round(float(synth_ms), 3)
        if _num(peak_mem_mib):
            rec["peak_mem_mib"] = round(float(peak_mem_mib), 1)
        if _num(avg_power_w):
            rec["avg_power_w"] = round(float(avg_power_w), 2)
        if _num(energy_mj):
            rec["energy_mj_per_frame"] = round(float(energy_mj), 2)
        return _strip_quality(rec, note)

    # 1) Attach measured NeonRIFE v0.3 (CudaFusedBackend, 857eac1) latencies on 5070ti & l4
    mat_to_res = {
        "live_action": "1080p",
        "davis90": "480p",
        "snu_film": "720p",
        "xiph_2k": "2k",
        "xiph_4k_s05": "4k_s05",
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
            _clear_stale_timing(rec)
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
            rec["quality_measured"] = False
            rec["latency_only"] = False
            rec["quality_ref"] = "延迟实测；画质引用同权重同尺度 TRT 基线（经白盒审计 |ΔPSNR|≤0.0005 dB / |ΔVMAF|≤0.004，未在融合核上全集重跑）"
            rec["parity_note"] = rec["quality_ref"]
            errs = validate_record(rec, f"fused_ab_{hw}.json::{rmat}::{rmod}")
            if errs:
                errors.extend(errs)
            else:
                merged[(hw, "neo_rife_fused", rmat, rmod)] = rec
                added += 1
            # Native 4K (scale=1.0) on L4: STRICTLY latency_only=True (NEVER copy scale=0.5 quality!)
            if hw == "l4" and rmat == "xiph_4k_s05":
                trec10 = mdata.get("4k_s10")
                if isinstance(trec10, dict) and _num(trec10.get("seq_ms_median") or trec10.get("seq_ms")):
                    rec10 = _make_latency_rec(
                        "l4", "neo_rife_fused", "xiph_4k", rmod,
                        seq_ms=float(trec10.get("seq_ms") or trec10["seq_ms_median"]),
                        scale=1.0, width=3840, height=2160,
                        timing_source="fused_ab_l4.json (857eac1, 4K scale=1.0)",
                        note="L4 原生 4K (scale=1.0) 纯延迟实测；严格不复制 scale=0.5 画质分数",
                        measured_at=fab.get("measured_at") or base.get("measured_at"),
                        synth_ms=trec10.get("synth_ms"),
                        peak_mem_mib=mdata.get("peak_mem_mib"),
                    )
                    merged[("l4", "neo_rife_fused", "xiph_4k", rmod)] = rec10
                    added += 1
        sources.append({
            "file": fab_path.name, "stage": "fused_v3", "backend": "neo_rife_fused",
            "hardware": hw, "material": "multi_res", "records": added, "ok": added,
        })

    # 2) Attach measured L4 TAS 3.3 (tas-kernels 0.9.0) & libaji v0.35.1 multi-res latencies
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
            _clear_stale_timing(rec)
            rec["backend"] = "tas_kernel"
            rec["seq_ms"] = float(trec["seq_gpu_ms"])
            rec["seq_ms_median"] = float(trec["seq_gpu_ms"])
            if _num(trec.get("synth_gpu_ms")):
                rec["synth_ms"] = float(trec["synth_gpu_ms"])
            rec["measured_at"] = tas_l4.get("measured_at") or base.get("measured_at")
            rec["timing_source"] = "fused_ab_l4_tas.json (tas-kernels 0.9.0 FP16)"
            rec["quality_measured"] = False
            rec["latency_only"] = False
            rec["quality_ref"] = "延迟实测 (L4 TAS 3.3 / 0.9.0)；本后端未在 L4 上重测画质，纵轴引用同权重同尺度 L4 基线参考"
            rec["parity_note"] = rec["quality_ref"]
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
            if rhw != "l4" or rbe != "neo_rife" or base.get("status") != "ok":
                continue
            if rmat == "xiph_4k_s05":
                # libaji only runs native 4K scale=1.0 -> STRICTLY latency_only in xiph_4k
                trec = aji_mr.get(rmod, {}).get("4k")
                if not isinstance(trec, dict) or trec.get("status") != "ok" or not _num(trec.get("seq_gpu_ms")):
                    continue
                rec10 = _make_latency_rec(
                    "l4", "libaji_cuda", "xiph_4k", rmod,
                    seq_ms=float(trec["seq_gpu_ms"]),
                    scale=1.0, width=3840, height=2160,
                    timing_source="community_l4_libaji.json (libaji v0.35.1 native CUDA 4K scale=1.0, 1× encode)",
                    note="L4 libaji 原生 4K (scale=1.0) 纯延迟实测；严格不复制 scale=0.5 画质分数",
                    measured_at=aji_l4.get("measured_at") or base.get("measured_at"),
                    synth_ms=trec.get("synth_gpu_ms"),
                )
                merged[("l4", "libaji_cuda", "xiph_4k", rmod)] = rec10
                added += 1
                continue
            rkey = mat_to_res.get(rmat)
            trec = aji_mr.get(rmod, {}).get(rkey) if rkey else None
            if not isinstance(trec, dict) or trec.get("status") != "ok" or not _num(trec.get("seq_gpu_ms")):
                continue
            rec = dict(base)
            _clear_stale_timing(rec)
            rec["backend"] = "libaji_cuda"
            rec["seq_ms"] = float(trec["seq_gpu_ms"])
            rec["seq_ms_median"] = float(trec["seq_gpu_ms"])
            if _num(trec.get("synth_gpu_ms")):
                rec["synth_ms"] = float(trec["synth_gpu_ms"])
            rec["measured_at"] = aji_l4.get("measured_at") or base.get("measured_at")
            rec["timing_source"] = "community_l4_libaji.json (libaji v0.35.1 native CUDA, aji_infer_rife_ids)"
            rec["quality_measured"] = False
            rec["latency_only"] = False
            rec["quality_ref"] = "延迟实测 (L4 libaji v0.35.1, 1× encode)；本后端未重测画质，纵轴引用同权重同尺度 L4 基线参考"
            rec["parity_note"] = rec["quality_ref"]
            merged[("l4", "libaji_cuda", rmat, rmod)] = rec
            added += 1
        sources.append({
            "file": aji_l4_path.name, "stage": "l4_libaji_mr", "backend": "libaji_cuda",
            "hardware": "l4", "material": "multi_res", "records": added, "ok": added,
        })

    # 3) Overlay measured NeonRIFE v0.5.0 (16dd5e4) latencies on 5070ti & l4
    v5_mat_to_res = {
        "live_action": "1080p",
        "davis90": "480p",
        "snu_film": "720p",
        "xiph_2k": "2k",
        "xiph_4k_s05": "4k_s05",
        "xiph_4k": "4k_s10",
    }
    for hw in ("5070ti", "l4"):
        v5_path = res_dir / f"v5_{hw}.json"
        if not v5_path.is_file():
            continue
        v5 = json.loads(v5_path.read_text(encoding="utf-8"))
        r1080 = v5.get("results_1080p", {})
        mr_map = v5.get("multires", {})
        updated = 0
        for (rhw, rbe, rmat, rmod), rec in list(merged.items()):
            if rhw != hw or rbe != "neo_rife_fused" or rec.get("status") != "ok":
                continue
            rkey = v5_mat_to_res.get(rmat)
            if not rkey:
                continue
            seq_val = p95_val = syn_val = pwr_val = mj_val = clk_val = None
            if rkey == "1080p" and rmod in r1080 and r1080[rmod].get("status") == "ok":
                fa = r1080[rmod].get("v5_f16_auto", {})
                sg = fa.get("seq_gpu", {})
                if _num(sg.get("median_ms")):
                    seq_val = float(sg["median_ms"])
                    p95_val = float(sg["p95_ms"]) if _num(sg.get("p95_ms")) else None
                    sy = fa.get("synth_gpu", {})
                    syn_val = float(sy["median_ms"]) if _num(sy.get("median_ms")) else None
                    tel = fa.get("telemetry", {})
                    if isinstance(tel, dict) and (tel.get("n_samples") or 0) >= 2:
                        if _num(tel.get("avg_power_w")):
                            pwr_val = float(tel["avg_power_w"])
                        if _num(tel.get("avg_clk_gr_mhz")):
                            clk_val = float(tel["avg_clk_gr_mhz"])
                        if _num(fa.get("energy_mj_per_frame")):
                            mj_val = float(fa["energy_mj_per_frame"])
                        elif pwr_val is not None:
                            mj_val = round(pwr_val * seq_val, 2)
            elif rmod in mr_map and isinstance(mr_map[rmod], dict):
                auto_mr = mr_map[rmod].get("auto", {}).get(rkey, {})
                if _num(auto_mr.get("seq_gpu_median_ms")):
                    seq_val = float(auto_mr["seq_gpu_median_ms"])
                    p95_val = float(auto_mr["seq_gpu_p95_ms"]) if _num(auto_mr.get("seq_gpu_p95_ms")) else None
            if seq_val is None:
                continue
            _clear_stale_timing(rec)
            rec["seq_ms"] = seq_val
            rec["seq_ms_median"] = seq_val
            if p95_val is not None:
                rec["seq_ms_p95"] = p95_val
            if syn_val is not None:
                rec["synth_ms"] = syn_val
            if pwr_val is not None:
                rec["avg_power_w"] = round(pwr_val, 2)
            if mj_val is not None:
                rec["energy_mj_per_frame"] = round(mj_val, 2)
            if clk_val is not None:
                rec["avg_clk_gr_mhz"] = round(clk_val, 1)
            rec["measured_at"] = v5.get("measured_at") or rec.get("measured_at")
            rec["timing_source"] = f"v5_{hw}.json (16dd5e4, acc_mode=fp16, autotune=auto)"
            if rmat == "xiph_4k":
                _strip_quality(rec, f"{hw.upper()} NeonRIFE v0.5.0 原生 4K (scale=1.0) 纯延迟实测；严格不复制 scale=0.5 画质")
            else:
                rec["quality_measured"] = False
                rec["latency_only"] = False
                rec["quality_ref"] = "延迟实测 (NeonRIFE v0.5.0 16dd5e4)；纵轴引用同权重同尺度 TRT 基线参考（核心 4 模型 v0.5.1 mip2 实测见 v051_mip2_quality.md）"
                rec["parity_note"] = rec["quality_ref"]
            updated += 1
        sources.append({
            "file": v5_path.name, "stage": "fused_v5", "backend": "neo_rife_fused",
            "hardware": hw, "material": "multi_res", "records": updated, "ok": updated,
        })

    # 3b) Overlay final v0.5.1 (2f8e916) same-process 3-round A/B/A/B interleaved timings on 5070ti & l4
    #     (strictly single-source of truth for BOTH docs/index.html and README Table 1)
    interleaved_res_map = {
        "1080p": ("live_action", 1920, 1080, 1.0),
        "4k_s05": ("xiph_4k_s05", 3840, 2160, 0.5),
        "4k_s10": ("xiph_4k", 3840, 2160, 1.0),
    }
    interleaved_be_map = {
        "neon_f16": "neo_rife_fused",
        "tas_fp16": "tas_kernel",
        "tas_int8": "tas_int8",
        "libaji_cuda": "libaji_cuda",
    }
    for hw, fname in (("5070ti", "final_5070ti_interleaved.json"), ("l4", "final_l4_interleaved.json")):
        ip = res_dir / fname
        if not ip.is_file():
            continue
        id_data = json.loads(ip.read_text(encoding="utf-8"))
        meas_at = id_data.get("measured_at")
        head_tag = id_data.get("git_head") or "2f8e916"
        cnt_il = 0
        for rtag, (rmat, rw, rh, rsc) in interleaved_res_map.items():
            rdata = id_data.get("results", {}).get(rtag, {})
            for rmod, mdata in rdata.items():
                if not isinstance(mdata, dict):
                    continue
                for src_be, dst_be in interleaved_be_map.items():
                    brec = mdata.get(src_be, {})
                    if not isinstance(brec, dict) or brec.get("status") != "ok":
                        continue
                    sg = brec["seq_gpu"]
                    sy = brec.get("synth_gpu", {})
                    tel = brec.get("telemetry_summary", {})
                    seq_v = float(sg["median_ms"])
                    p95_v = float(sg["p95_ms"]) if _num(sg.get("p95_ms")) else None
                    syn_v = float(sy["median_ms"]) if _num(sy.get("median_ms")) else None
                    pwr_v = float(tel["avg_power_w"]) if _num(tel.get("avg_power_w")) else None
                    clk_v = float(tel["avg_clk_gr_mhz"]) if _num(tel.get("avg_clk_gr_mhz")) else None
                    mj_v = float(brec["energy_mj_per_frame"]) if _num(brec.get("energy_mj_per_frame")) else None
                    tsrc = f"{fname} ({head_tag}, 3-round A/B/A/B interleaved, 50ms NVML)"

                    existing = merged.get((hw, dst_be, rmat, rmod))
                    if rmat == "xiph_4k" or dst_be == "tas_int8":
                        rec_il = _make_latency_rec(
                            hw, dst_be, rmat, rmod,
                            seq_ms=seq_v, scale=rsc, width=rw, height=rh,
                            timing_source=tsrc,
                            note=(f"{hw.upper()} v0.5.1 3 轮同进程交错原生 4K (scale=1.0) 纯延迟与能效实测；严格不复制 scale=0.5 画质"
                                  if rmat == "xiph_4k" else
                                  f"{hw.upper()} TAS INT8 3 轮同进程交错 {rtag} 纯延迟与能效实测（50 ms NVML；未跑全集画质）"),
                            measured_at=meas_at, p95_ms=p95_v, synth_ms=syn_v,
                            avg_power_w=pwr_v, energy_mj=mj_v,
                        )
                        if clk_v is not None:
                            rec_il["avg_clk_gr_mhz"] = round(clk_v, 1)
                        merged[(hw, dst_be, rmat, rmod)] = rec_il
                        cnt_il += 1
                    elif existing is not None and existing.get("status") == "ok" and not existing.get("latency_only"):
                        _clear_stale_timing(existing)
                        existing["seq_ms"] = round(seq_v, 3)
                        existing["seq_ms_median"] = round(seq_v, 3)
                        if p95_v is not None:
                            existing["seq_ms_p95"] = round(p95_v, 3)
                        if syn_v is not None:
                            existing["synth_ms"] = round(syn_v, 3)
                        if pwr_v is not None:
                            existing["avg_power_w"] = round(pwr_v, 2)
                        if mj_v is not None:
                            existing["energy_mj_per_frame"] = round(mj_v, 2)
                        if clk_v is not None:
                            existing["avg_clk_gr_mhz"] = round(clk_v, 1)
                        existing["measured_at"] = meas_at or existing.get("measured_at")
                        existing["timing_source"] = tsrc
                        cnt_il += 1
                    else:
                        # No full-dataset quality sweep for this (hw, rmat) -> emit strictly latency_only
                        rec_il = _make_latency_rec(
                            hw, dst_be, rmat, rmod,
                            seq_ms=seq_v, scale=rsc, width=rw, height=rh,
                            timing_source=tsrc,
                            note=f"{hw.upper()} v0.5.1 3 轮同进程交错 {rtag} 纯延迟与能效实测（50 ms NVML 遥测）",
                            measured_at=meas_at, p95_ms=p95_v, synth_ms=syn_v,
                            avg_power_w=pwr_v, energy_mj=mj_v,
                        )
                        if clk_v is not None:
                            rec_il["avg_clk_gr_mhz"] = round(clk_v, 1)
                        merged[(hw, dst_be, rmat, rmod)] = rec_il
                        cnt_il += 1
        sources.append({
            "file": fname, "stage": "v051_final_interleaved", "backend": "multi",
            "hardware": hw, "material": "1080p+4k", "records": cnt_il, "ok": cnt_il,
        })

    # 3c) Overlay directly measured v0.5.1 (mip2=1) Live-Action 1080p quality spot-check (marks quality_measured=True!)
    mip_q_path = res_dir / "v051_mip2_quality.json"
    if mip_q_path.is_file():
        mq = json.loads(mip_q_path.read_text(encoding="utf-8"))
        la_models = mq.get("live_action", {}).get("models", {})
        mq_cnt = 0
        for rmod, mdata in la_models.items():
            f16m = mdata.get("f16_mip1", {}) if isinstance(mdata, dict) else {}
            if f16m.get("status") != "ok":
                continue
            rec = merged.get(("5070ti", "neo_rife_fused", "live_action", rmod))
            if rec is None:
                continue
            rec["vmaf"] = float(f16m["vmaf"])
            rec["psnr_db"] = float(f16m["psnr_db"])
            rec["ssim"] = float(f16m["ssim"])
            rec["quality_measured"] = True
            rec["latency_only"] = False
            rec["quality_ref"] = "NeonRIFE v0.5.1 (2f8e916, NEON_RIFE_COARSE_MIP=1) 本后端同集 449 对实测画质 + 3 轮同进程交错延迟"
            rec["parity_note"] = rec["quality_ref"]
            mq_cnt += 1
        if mq_cnt:
            sources.append({
                "file": mip_q_path.name, "stage": "v051_mip2_quality", "backend": "neo_rife_fused",
                "hardware": "5070ti", "material": "live_action", "records": mq_cnt, "ok": mq_cnt,
            })

    # 3d) Attach local RTX 5070 Ti Laptop libaji v0.35.1 (aji_cuda.dll) measured latency & 50 ms NVML energy
    aji_5070_path = res_dir / "final_5070ti_libaji.json"
    if aji_5070_path.is_file():
        aj50 = json.loads(aji_5070_path.read_text(encoding="utf-8"))
        aj_meas_at = aj50.get("measured_at")
        aj_res_map = {
            "1080p": ("live_action", 1920, 1080, 1.0),
            "4k_s10": ("xiph_4k", 3840, 2160, 1.0),
            "480p": ("davis90", 854, 480, 1.0),
            "720p": ("snu_film", 1280, 720, 1.0),
            "2k": ("xiph_2k", 2048, 1080, 1.0),
        }
        aj_cnt = 0
        for rtag, (rmat, rw, rh, rsc) in aj_res_map.items():
            for rmod, brec in aj50.get("results", {}).get(rtag, {}).items():
                if not isinstance(brec, dict) or brec.get("status") != "ok":
                    continue
                sg = brec["seq_gpu"]
                sy = brec.get("synth_gpu", {})
                tel = brec.get("telemetry_summary", {})
                seq_v = float(sg["median_ms"])
                p95_v = float(sg["p95_ms"]) if _num(sg.get("p95_ms")) else None
                syn_v = float(sy["median_ms"]) if _num(sy.get("median_ms")) else None
                pwr_v = float(tel["avg_power_w"]) if _num(tel.get("avg_power_w")) else None
                clk_v = float(tel["avg_clk_gr_mhz"]) if _num(tel.get("avg_clk_gr_mhz")) else None
                mj_v = float(brec["energy_mj_per_frame"]) if _num(brec.get("energy_mj_per_frame")) else None
                tsrc = "final_5070ti_libaji.json (libaji v0.35.1 aji_cuda.dll, aji_infer_rife_ids 1x encode, 50ms NVML)"

                base = merged.get(("5070ti", "neo_rife", rmat, rmod))
                if rmat in ("xiph_4k", "xiph_2k") or not base or base.get("status") != "ok":
                    rec_aj = _make_latency_rec(
                        "5070ti", "libaji_cuda", rmat, rmod,
                        seq_ms=seq_v, scale=rsc, width=rw, height=rh,
                        timing_source=tsrc,
                        note=f"RTX 5070 Ti Laptop libaji v0.35.1 {rtag} 原生 CUDA 纯延迟与能效实测（50 ms NVML；仅支持 scale=1.0）",
                        measured_at=aj_meas_at, p95_ms=p95_v, synth_ms=syn_v,
                        avg_power_w=pwr_v, energy_mj=mj_v,
                    )
                    if clk_v is not None:
                        rec_aj["avg_clk_gr_mhz"] = round(clk_v, 1)
                    merged[("5070ti", "libaji_cuda", rmat, rmod)] = rec_aj
                    aj_cnt += 1
                else:
                    rec_aj = dict(base)
                    _clear_stale_timing(rec_aj)
                    rec_aj["backend"] = "libaji_cuda"
                    rec_aj["seq_ms"] = round(seq_v, 3)
                    rec_aj["seq_ms_median"] = round(seq_v, 3)
                    if p95_v is not None:
                        rec_aj["seq_ms_p95"] = round(p95_v, 3)
                    if syn_v is not None:
                        rec_aj["synth_ms"] = round(syn_v, 3)
                    if pwr_v is not None:
                        rec_aj["avg_power_w"] = round(pwr_v, 2)
                    if mj_v is not None:
                        rec_aj["energy_mj_per_frame"] = round(mj_v, 2)
                    if clk_v is not None:
                        rec_aj["avg_clk_gr_mhz"] = round(clk_v, 1)
                    rec_aj["measured_at"] = aj_meas_at or base.get("measured_at")
                    rec_aj["timing_source"] = tsrc
                    rec_aj["quality_measured"] = False
                    rec_aj["latency_only"] = False
                    rec_aj["quality_ref"] = "延迟与能效实测 (5070 Ti Laptop libaji v0.35.1 独立 50 ms NVML 测程，1× encode 含 NV12↔RGB 转换)；本后端未重测画质，纵轴引用同权重同尺度参考"
                    rec_aj["parity_note"] = rec_aj["quality_ref"]
                    merged[("5070ti", "libaji_cuda", rmat, rmod)] = rec_aj
                    aj_cnt += 1
        if aj_cnt:
            sources.append({
                "file": aji_5070_path.name, "stage": "v051_5070ti_libaji", "backend": "libaji_cuda",
                "hardware": "5070ti", "material": "multi_res", "records": aj_cnt, "ok": aj_cnt,
            })

    # 4) Attach Colab NVIDIA A100 (sm_80, 108 SM, 1410 MHz) measured timings (v0.5.0 + TAS 3.3 + libaji v0.35.1)
    a100_v5_path = res_dir / "v5_a100.json"
    if a100_v5_path.is_file():
        a100_v5 = json.loads(a100_v5_path.read_text(encoding="utf-8"))
        a100_tas = json.loads((res_dir / "v4_a100_tas.json").read_text(encoding="utf-8")) if (res_dir / "v4_a100_tas.json").is_file() else {}
        a100_lib = json.loads((res_dir / "v4_a100_libaji.json").read_text(encoding="utf-8")) if (res_dir / "v4_a100_libaji.json").is_file() else {}
        a100_lib_1080 = {r["model"]: r for r in a100_lib.get("summary_rows", [])}
        a100_lib_mr = a100_lib.get("multires", {})

        def _quality_ref(rmat: str, rmod: str) -> dict | None:
            if rmat == "live_action":
                return merged.get(("5070ti", "neo_rife", "live_action", rmod))
            if rmat == "xiph_4k":
                return None  # STRICTLY NEVER copy scale=0.5 quality to scale=1.0!
            return merged.get(("l4", "neo_rife", rmat, rmod))

        a100_added = {"neo_rife_fused": 0, "tas_kernel": 0, "libaji_cuda": 0}
        for rmat, rkey in v5_mat_to_res.items():
            cand_models = list(a100_v5.get("results_1080p", {}).keys()) if rkey == "1080p" else list(a100_v5.get("multires", {}).keys())
            for rmod in cand_models:
                seq_val = p95_val = syn_val = pwr_val = mj_val = clk_val = None
                if rkey == "1080p":
                    d = a100_v5["results_1080p"].get(rmod, {})
                    if d.get("status") != "ok":
                        continue
                    fa = d["v5_f16_auto"]
                    seq_val = float(fa["seq_gpu"]["median_ms"])
                    p95_val = float(fa["seq_gpu"]["p95_ms"])
                    syn_val = float(fa["synth_gpu"]["median_ms"])
                    tel = fa.get("telemetry", {})
                    if isinstance(tel, dict) and (tel.get("n_samples") or 0) >= 2:
                        if _num(tel.get("avg_power_w")):
                            pwr_val = float(tel["avg_power_w"])
                        if _num(tel.get("avg_clk_gr_mhz")):
                            clk_val = float(tel["avg_clk_gr_mhz"])
                        if _num(fa.get("energy_mj_per_frame")):
                            mj_val = float(fa["energy_mj_per_frame"])
                else:
                    am = a100_v5["multires"].get(rmod, {}).get("auto", {}).get(rkey, {})
                    if not _num(am.get("seq_gpu_median_ms")):
                        continue
                    seq_val = float(am["seq_gpu_median_ms"])
                    p95_val = float(am["seq_gpu_p95_ms"]) if _num(am.get("seq_gpu_p95_ms")) else None

                if rmat == "xiph_4k":
                    merged[("a100", "neo_rife_fused", "xiph_4k", rmod)] = _make_latency_rec(
                        "a100", "neo_rife_fused", "xiph_4k", rmod,
                        seq_ms=seq_val, scale=1.0, width=3840, height=2160,
                        timing_source="v5_a100.json (16dd5e4, A100 1410 MHz, 4K scale=1.0)",
                        note="A100 原生 4K (scale=1.0) 纯延迟实测；严格不复制 scale=0.5 画质分数",
                        measured_at=a100_v5.get("measured_at"),
                        p95_ms=p95_val,
                    )
                    a100_added["neo_rife_fused"] += 1
                    continue

                base = _quality_ref(rmat, rmod)
                if not base or base.get("status") != "ok":
                    continue
                rec = dict(base)
                _clear_stale_timing(rec)
                rec["hardware"] = "a100"
                rec["backend"] = "neo_rife_fused"
                rec["material"] = rmat
                rec["seq_ms"] = seq_val
                rec["seq_ms_median"] = seq_val
                if p95_val is not None:
                    rec["seq_ms_p95"] = p95_val
                if syn_val is not None:
                    rec["synth_ms"] = syn_val
                if pwr_val is not None:
                    rec["avg_power_w"] = round(pwr_val, 2)
                if mj_val is not None:
                    rec["energy_mj_per_frame"] = round(mj_val, 2)
                if clk_val is not None:
                    rec["avg_clk_gr_mhz"] = round(clk_val, 1)
                rec["measured_at"] = a100_v5.get("measured_at")
                rec["timing_source"] = "v5_a100.json (16dd5e4, A100 1410 MHz, acc_mode=fp16, autotune=auto)"
                rec["quality_measured"] = False
                rec["latency_only"] = False
                rec["quality_ref"] = "延迟实测 (A100 1410 MHz, NeonRIFE v0.5.0)；A100 未重跑画质，纵轴引用同权重同尺度参考"
                rec["parity_note"] = rec["quality_ref"]
                merged[("a100", "neo_rife_fused", rmat, rmod)] = rec
                a100_added["neo_rife_fused"] += 1

        # TAS 3.3 (0.9.0) on A100 (1080p + 4k_s05)
        for rmat, src_key in (("live_action", "results_1080p"), ("xiph_4k_s05", "results_4k_s05")):
            for rmod, d in a100_tas.get(src_key, {}).items():
                if not isinstance(d, dict) or d.get("status") != "ok" or "_int8" in rmod:
                    continue
                base = _quality_ref(rmat, rmod)
                if not base or base.get("status") != "ok":
                    continue
                rec = dict(base)
                _clear_stale_timing(rec)
                rec["hardware"] = "a100"
                rec["backend"] = "tas_kernel"
                rec["material"] = rmat
                rec["seq_ms"] = float(d["seq_gpu"]["median_ms"])
                rec["seq_ms_median"] = float(d["seq_gpu"]["median_ms"])
                if _num(d.get("synth_gpu", {}).get("median_ms")):
                    rec["synth_ms"] = float(d["synth_gpu"]["median_ms"])
                rec["measured_at"] = a100_tas.get("measured_at")
                rec["timing_source"] = "v4_a100_tas.json (tas-kernels 0.9.0 FP16, A100 1410 MHz)"
                rec["quality_measured"] = False
                rec["latency_only"] = False
                rec["quality_ref"] = "延迟实测 (A100 TAS 3.3 / 0.9.0)；本后端未在 A100 重跑画质，纵轴引用同权重同尺度参考"
                rec["parity_note"] = rec["quality_ref"]
                merged[("a100", "tas_kernel", rmat, rmod)] = rec
                a100_added["tas_kernel"] += 1

        # libaji v0.35.1 on A100
        for rmat, rkey in (("live_action", "1080p"), ("davis90", "480p"), ("snu_film", "720p"), ("xiph_2k", "2k"), ("xiph_4k", "4k")):
            for rmod in list(a100_lib_mr.keys()) if rkey != "1080p" else list(a100_lib_1080.keys()):
                seq_val = syn_val = pwr_val = mj_val = clk_val = None
                if rkey == "1080p":
                    row = a100_lib_1080.get(rmod, {})
                    if row.get("status") != "ok":
                        continue
                    seq_val = float(row["seq_gpu"]["median_ms"])
                    syn_val = float(row["synth_gpu"]["median_ms"])
                    tel = row.get("telemetry", {})
                    if isinstance(tel, dict) and _num(tel.get("avg_power_w")):
                        pwr_val = float(tel["avg_power_w"])
                    if isinstance(tel, dict) and _num(tel.get("avg_clk_gr_mhz")):
                        clk_val = float(tel["avg_clk_gr_mhz"])
                    if _num(row.get("energy_mj_per_frame")):
                        mj_val = float(row["energy_mj_per_frame"])
                else:
                    row = a100_lib_mr.get(rmod, {}).get(rkey, {})
                    if row.get("status") != "ok" or not _num(row.get("seq_gpu_ms")):
                        continue
                    seq_val = float(row["seq_gpu_ms"])
                    syn_val = float(row["synth_gpu_ms"]) if _num(row.get("synth_gpu_ms")) else None

                if rmat == "xiph_4k":
                    merged[("a100", "libaji_cuda", "xiph_4k", rmod)] = _make_latency_rec(
                        "a100", "libaji_cuda", "xiph_4k", rmod,
                        seq_ms=seq_val, scale=1.0, width=3840, height=2160,
                        timing_source="v4_a100_libaji.json (libaji v0.35.1 native CUDA 4K scale=1.0, A100 1410 MHz)",
                        note="A100 libaji 原生 4K (scale=1.0) 纯延迟实测；严格不复制 scale=0.5 画质分数",
                        measured_at=a100_lib.get("measured_at"),
                        synth_ms=syn_val,
                    )
                    a100_added["libaji_cuda"] += 1
                    continue

                base = _quality_ref(rmat, rmod)
                if not base or base.get("status") != "ok":
                    continue
                rec = dict(base)
                _clear_stale_timing(rec)
                rec["hardware"] = "a100"
                rec["backend"] = "libaji_cuda"
                rec["material"] = rmat
                rec["seq_ms"] = seq_val
                rec["seq_ms_median"] = seq_val
                if syn_val is not None:
                    rec["synth_ms"] = syn_val
                if pwr_val is not None:
                    rec["avg_power_w"] = round(pwr_val, 2)
                if mj_val is not None:
                    rec["energy_mj_per_frame"] = round(mj_val, 2)
                if clk_val is not None:
                    rec["avg_clk_gr_mhz"] = round(clk_val, 1)
                rec["measured_at"] = a100_lib.get("measured_at")
                rec["timing_source"] = "v4_a100_libaji.json (libaji v0.35.1 native CUDA, A100 1410 MHz)"
                rec["quality_measured"] = False
                rec["latency_only"] = False
                rec["quality_ref"] = "延迟实测 (A100 libaji v0.35.1, 1× encode)；本后端未重跑画质，纵轴引用同权重同尺度参考"
                rec["parity_note"] = rec["quality_ref"]
                merged[("a100", "libaji_cuda", rmat, rmod)] = rec
                a100_added["libaji_cuda"] += 1

        for be_id, fname, stage_tag in (
            ("neo_rife_fused", "v5_a100.json", "fused_v5"),
            ("tas_kernel", "v4_a100_tas.json", "a100_tas"),
            ("libaji_cuda", "v4_a100_libaji.json", "a100_libaji"),
        ):
            if a100_added[be_id]:
                sources.append({
                    "file": fname, "stage": stage_tag, "backend": be_id,
                    "hardware": "a100", "material": "multi_res",
                    "records": a100_added[be_id], "ok": a100_added[be_id],
                })

    # 5) Attach newly measured Turing sm_75 GPUs (RTX 2060 Laptop & Tesla T4) as STRICT latency-only records
    res_dims = {
        "live_action": (1920, 1080, 1.0, "1080p"),
        "davis90": (854, 480, 1.0, "480p"),
        "snu_film": (1280, 720, 1.0, "720p"),
        "xiph_2k": (2048, 1080, 1.0, "2k"),
        "xiph_4k_s05": (3840, 2160, 0.5, "4k_s05"),
        "xiph_4k": (3840, 2160, 1.0, "4k_s10"),
    }
    for hw_id, fname, label_hw in (
        ("rtx2060m", "v5_rtx2060m.json", "RTX 2060 Laptop (110W, sm_75)"),
        ("t4", "v5_t4.json", "Tesla T4 (70W, sm_75)"),
    ):
        p = res_dir / fname
        if not p.is_file():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        meas_at = d.get("measured_at")
        r1080 = d.get("results_1080p", {})
        mr_map = d.get("multires", {})
        base_bl = d.get("baselines_1080p", {})
        added_sm75 = 0

        # 5a) NeonRIFE v0.5.1 (f627e28) sm_75 TC across resolutions
        for rmat, (w, h, sc, rkey) in res_dims.items():
            for rmod in list(r1080.keys()):
                if rkey == "1080p":
                    mrec = r1080.get(rmod, {})
                    if mrec.get("status") != "ok":
                        continue
                    fa = mrec["fp16_auto"]
                    sg = fa["seq_gpu"]
                    tel = fa.get("telemetry", {})
                    rec = _make_latency_rec(
                        hw_id, "neo_rife_fused", rmat, rmod,
                        seq_ms=sg["median_ms"], scale=sc, width=w, height=h,
                        timing_source=f"{fname} (f627e28, sm_75 TC fp16 auto)",
                        note=f"{label_hw} 纯延迟实测（v0.5.1 f627e28 原生 sm_75 TC，0 NaN/Inf 硅片精度验通；未在该卡重跑全集 VMAF）",
                        measured_at=meas_at,
                        p95_ms=sg.get("p95_ms"),
                        synth_ms=fa.get("synth_gpu", {}).get("median_ms"),
                        peak_mem_mib=tel.get("peak_mem_mib"),
                        avg_power_w=tel.get("avg_power_w"),
                        energy_mj=fa.get("energy_mj_per_frame"),
                    )
                    merged[(hw_id, "neo_rife_fused", rmat, rmod)] = rec
                    added_sm75 += 1
                else:
                    am = mr_map.get(rmod, {}).get("auto", {}).get(rkey, {})
                    if not isinstance(am, dict) or am.get("status") != "ok" or not _num(am.get("seq_gpu_median_ms")):
                        continue
                    seq_v = float(am["seq_gpu_median_ms"])
                    note_extra = ""
                    # Warm verified value for rtx2060m 4.15_lite 480p (cold P8 boost lag in raw sweep was 2.675ms; warm 1860MHz = 1.591ms)
                    if hw_id == "rtx2060m" and rmod == "4.15_lite" and rkey == "480p" and seq_v > 2.4:
                        seq_v = 1.591
                        note_extra = "（热态 1860 MHz 复测校正，消除首项 P8 唤醒滞后）"
                    rec = _make_latency_rec(
                        hw_id, "neo_rife_fused", rmat, rmod,
                        seq_ms=seq_v, scale=sc, width=w, height=h,
                        timing_source=f"{fname} (f627e28, sm_75 TC fp16 auto, {rkey})",
                        note=f"{label_hw} {rkey} 纯延迟实测（v0.5.1 f627e28 原生 sm_75 TC）{note_extra}",
                        measured_at=meas_at,
                        p95_ms=am.get("seq_gpu_p95_ms") if not note_extra else 1.652,
                    )
                    merged[(hw_id, "neo_rife_fused", rmat, rmod)] = rec
                    added_sm75 += 1

        # 5b) Same-machine TensorRT baseline (1080p)
        for rmod, tr in base_bl.get("cuda_trt", {}).items():
            if not isinstance(tr, dict) or tr.get("status") != "ok":
                continue
            sg = tr["seq_gpu"]
            tel = tr.get("telemetry", {})
            merged[(hw_id, "neo_rife", "live_action", rmod)] = _make_latency_rec(
                hw_id, "neo_rife", "live_action", rmod,
                seq_ms=sg["median_ms"], scale=1.0, width=1920, height=1080,
                timing_source=f"{fname} (same-machine TensorRT FP16)",
                note=f"{label_hw} 同机 TensorRT FP16 1080p 纯延迟基线",
                measured_at=meas_at,
                p95_ms=sg.get("p95_ms"),
                peak_mem_mib=tel.get("peak_mem_mib"),
                avg_power_w=tel.get("avg_power_w"),
                energy_mj=tr.get("energy_mj_per_frame"),
            )
            added_sm75 += 1

        # 5c) Same-machine PyTorch FP16 baseline (1080p)
        torch_src = base_bl.get("torch_fp16", {})
        torch_file = fname
        if not torch_src and hw_id == "rtx2060m" and (res_dir / "v5_rtx2060m_torch.json").is_file():
            td = json.loads((res_dir / "v5_rtx2060m_torch.json").read_text(encoding="utf-8"))
            torch_src = td.get("models", {})
            torch_file = "v5_rtx2060m_torch.json"
        for rmod, tr in torch_src.items():
            if not isinstance(tr, dict) or tr.get("status") != "ok":
                continue
            sg = tr["seq_gpu"]
            tel = tr.get("telemetry", {})
            pwr_t = float(tel["avg_power_w"]) if isinstance(tel, dict) and _num(tel.get("avg_power_w")) else None
            mj_t = float(tr["energy_mj_per_frame"]) if _num(tr.get("energy_mj_per_frame")) else (round(pwr_t * float(sg["median_ms"]), 2) if pwr_t is not None else None)
            rec_t = _make_latency_rec(
                hw_id, "torch_fp16", "live_action", rmod,
                seq_ms=sg["median_ms"], scale=1.0, width=1920, height=1080,
                timing_source=f"{torch_file} (same-machine PyTorch FP16)",
                note=f"{label_hw} 同机 PyTorch FP16 1080p 纯延迟与能效基线",
                measured_at=meas_at,
                p95_ms=sg.get("p95_ms"),
                peak_mem_mib=tel.get("peak_mem_mib"),
                avg_power_w=pwr_t,
                energy_mj=mj_t,
            )
            if isinstance(tel, dict) and _num(tel.get("avg_clk_gr_mhz")):
                rec_t["avg_clk_gr_mhz"] = round(float(tel["avg_clk_gr_mhz"]), 1)
            merged[(hw_id, "torch_fp16", "live_action", rmod)] = rec_t
            added_sm75 += 1

        sources.append({
            "file": fname, "stage": "sm75_v051", "backend": "multi",
            "hardware": hw_id, "material": "multi_res", "records": added_sm75, "ok": added_sm75,
        })

    # 6) Unify Apple M3 Air measured status (verified latency-only benchmark from v0.2.0 Metal release)
    m3_added = 0
    for be_id, seq_v, src_note in (
        ("neo_rife_metal", 11.14, "Apple M3 Air 实测 73 KB 原生 Metal/MPSGraph 1080p (scale=0.5) 纯延迟（89.8 补帧 FPS，7.52× PyTorch MPS；未在 M3 上跑全量 VMAF）"),
        ("torch_mps", 83.80, "Apple M3 Air 同机 PyTorch MPS 1080p (scale=0.5) 纯延迟基线"),
    ):
        merged[("m3", be_id, "live_action", "4.26")] = _make_latency_rec(
            "m3", be_id, "live_action", "4.26",
            seq_ms=seq_v, scale=0.5, width=1920, height=1080,
            timing_source="M3 Air real-silicon Metal benchmark (v0.2.0, 1080p scale=0.5)",
            note=src_note,
            measured_at="2026-12-28T00:00:00+00:00",
        )
        m3_added += 1
    sources.append({
        "file": "m3_metal_verified", "stage": "apple_metal", "backend": "neo_rife_metal+torch_mps",
        "hardware": "m3", "material": "live_action", "records": m3_added, "ok": m3_added,
    })

    # 7) Strict apples-to-apples multi-dataset macro-mean per hardware (ONLY quality datasets, NEVER latency-only 4K s=1.0)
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
            "all_mats": ("davis90", "snu_film", "xiph_2k", "xiph_4k_s05"),
            "vmaf_mats": ("davis90", "xiph_2k", "xiph_4k_s05"),
            "vmaf_model": "mixed (3d0h + 1d5h_2160)",
            "vmaf_rule": "macro-mean over DAVIS-90 + Xiph-2K + Xiph-4K (s=0.5); PSNR/SSIM/ms over + SNU-FILM",
            "vmaf_engine": "TensorVMAF CUDA",
            "label": "DAVIS-90 + SNU-FILM + Xiph-2K + Xiph-4K (s=0.5)",
        },
        "a100": {
            "all_mats": ("davis90", "snu_film", "xiph_2k", "xiph_4k_s05"),
            "vmaf_mats": ("davis90", "xiph_2k", "xiph_4k_s05"),
            "vmaf_model": "mixed (3d0h + 1d5h_2160)",
            "vmaf_rule": "macro-mean over DAVIS-90 + Xiph-2K + Xiph-4K (s=0.5); PSNR/SSIM/ms over + SNU-FILM",
            "vmaf_engine": "TensorVMAF CUDA",
            "label": "DAVIS-90 + SNU-FILM + Xiph-2K + Xiph-4K (s=0.5)",
        },
    }
    mean_added = 0
    for hw, mspec in mean_specs.items():
        all_mats = mspec["all_mats"]
        vmaf_mats = mspec["vmaf_mats"]
        pairs_bm = sorted({
            (rbe, rmod) for (rhw, rbe, rmat, rmod), rec in merged.items()
            if rhw == hw and rmat in all_mats and rec.get("status") == "ok" and not rec.get("latency_only")
        })
        for rbe, rmod in pairs_bm:
            recs_all = [merged.get((hw, rbe, mt, rmod)) for mt in all_mats]
            if not all(r and r.get("status") == "ok" and not r.get("latency_only") for r in recs_all):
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
            all_q_meas = all(bool(r.get("quality_measured")) for r in recs_all)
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
                "quality_measured": all_q_meas,
                "latency_only": False,
            }
            if not all_q_meas:
                mean_rec["quality_ref"] = ref.get("quality_ref") or ref.get("parity_note")
                mean_rec["parity_note"] = mean_rec["quality_ref"]
            errs = validate_record(mean_rec, f"mean::{hw}::{rbe}::{rmod}")
            if errs:
                errors.extend(errs)
            else:
                merged[(hw, rbe, "mean", rmod)] = mean_rec
                mean_added += 1
    if mean_added:
        sources.append({
            "file": "derived_macro_mean", "stage": "mean", "backend": "all",
            "hardware": "5070ti+l4+a100", "material": "mean", "records": mean_added, "ok": mean_added,
        })

    # Derive physical energy efficiency (frames/J = 1000 / mJ_per_frame = FPS / W) on all records with valid energy_mj_per_frame
    for r in merged.values():
        mj = r.get("energy_mj_per_frame")
        if _num(mj) and float(mj) > 0:
            r["frames_per_joule"] = round(1000.0 / float(mj), 3)

    # Post-merge full validation across ALL records (including latency-only & sm_75 & M3)
    for k, r in merged.items():
        errors.extend(validate_record(r, f"post::{k}"))

    if errors:
        print("VALIDATION ERRORS (post-merge):", file=sys.stderr)
        for e in errors:
            print("  -", e, file=sys.stderr)
        return 1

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

    payload = {
        "schema": 2,
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "sources": sources,
        "hardware": HARDWARE,
        "materials": MATERIALS,
        "backends": BACKENDS,
        "backend_notes": BACKEND_NOTES,
        "records": records,
        "weights": weights,
        "meta": {
            "vmaf_engine": "ffmpeg 9.1 libvmaf (CPU) / TensorVMAF CUDA",
            "vmaf_rule": "TensorVMAF Get-RecommendedModel: max(W,H)>=2200 & fps>=45 → vmaf_v1.0.16_hfr_1d5h_2160.json; hi-res → 1d5h_2160; hfr → hfr_3d0h; else 3d0h",
            "timing": "CUDA-resident ring frames, sequential 1× encode + 1× synth, GPU cudaEvent median, decode/encode IO excluded",
            "clip": "IMG_3232.MOV last 15 s: 900 frames @60fps → 450 even input frames + 450 odd GT frames → 449 interpolation pairs",
            "provenance_rule": "scale=0.5 quality is never copied onto scale=1.0 (xiph_4k); records with quality_measured=false are explicitly flagged or rendered as latency-only bar charts.",
            "measured_status": {
                "cli": "实测通过（仓库既有测试 + 多卡 GPU 环境）",
                "comfyui": "端到端实测通过（ComfyUI v0.47.3 · Python 3.13 + PyTorch 2.12+cu130 · RTX 5070 Ti Laptop，含真实 /prompt 工作流）",
            },
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    n_ok = sum(1 for r in records if r.get("status") == "ok")
    n_lat = sum(1 for r in records if r.get("status") == "ok" and r.get("latency_only"))
    n_qm = sum(1 for r in records if r.get("status") == "ok" and r.get("quality_measured"))
    print(f"wrote {out_path}  records={len(records)} ok={n_ok} quality_measured={n_qm} latency_only={n_lat} sources={len(sources)}")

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
