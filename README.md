<p align="center">
  <img src="docs/assets/banner.webp" alt="NeonRIFE Banner" width="100%">
</p>

<p align="center">
  <b>English</b> · <a href="README.zh-CN.md">简体中文</a> · <a href="https://cyanke.github.io/neon-rife/">Interactive Showcase</a> · <a href="benchmarks/results/f16_audit/audit_summary.md">v0.5.1 White-Box Audit</a>
</p>

# NeonRIFE

**Clean-Room, MIT-Licensed, Zero-PyTorch · Zero-TensorRT · Zero-ONNX · Zero-CuPy · Zero-MLX Universal RIFE 4.x Engine**

> **Naming & Disambiguation**: Unified under **NeonRIFE** (GitHub: [`CyanKe/neon-rife`](https://github.com/CyanKe/neon-rife) · Package/Class: `neon-rife` / `neon_rife` / `NeonRife` · Env: `NEON_RIFE_*`, backwards-compatible with legacy `NEO_RIFE_*`). Independent clean-room engine for official **Practical-RIFE 4.x** (`4.7`–`4.26_heavy`); unrelated to `55ai`'s `NeoRIFE 1.5` ONNX weights.

**NeonRIFE v0.5.1 (`2f8e916`)** runs natively on **all 6 NVIDIA Tensor Core architectures (`sm_75`–`sm_120`: Turing RTX 20 / T4, Ampere RTX 30 / A100, Ada RTX 40 / L4, Hopper H100, Blackwell RTX 50) + `compute_80` PTX** with **zero TensorRT, zero ONNX, zero PyTorch, and zero runtime compilation** (`<0.2 s` cold start, `0 f16 spill` on `sm_80`–`sm_120`). It covers all **15 Practical-RIFE 4.x models** at any dynamic `(H, W)` and any `t` / per-pixel `t_map`. Apple Silicon (M1–M4+) runs a **73 KB** native `Metal / MPSGraph` dylib.

📊 **Interactive Benchmark & Pareto Showcase**: [cyanke.github.io/neon-rife](https://cyanke.github.io/neon-rife/) · 🔬 **692.5B White-Box Audit**: [`audit_summary.md`](benchmarks/results/f16_audit/audit_summary.md) · 🧪 **Interleaved Repro Suite**: [`benchmarks/eval_final_interleaved.py`](benchmarks/eval_final_interleaved.py)

<details>
<summary>🎨 Technical Comic Guide: How NeonRIFE Reaches the Hardware Roofline (Episodes 1–4 · EN / 中文)</summary>

| Episode 1 (EN) | Episode 2 (EN) |
| :---: | :---: |
| ![Episode 1 (EN)](docs/figure/comic%231_en.jpeg) | ![Episode 2 (EN)](docs/figure/comic%232_en.jpeg) |
| **Episode 3 (EN)** | **Episode 4 (EN)** |
| ![Episode 3 (EN)](docs/figure/comic%233_en.jpeg) | ![Episode 4 (EN)](docs/figure/comic%234_en.jpeg) |

<details>
<summary>切换中文版（第 1–4 话全套：底层原理 + 白盒审计 + 跨卡实测）</summary>

| 第 1 话 | 第 2 话 |
| :---: | :---: |
| ![第 1 话 (中文)](docs/figure/comic%231_zh.jpeg) | ![第 2 话 (中文)](docs/figure/comic%232_zh.jpeg) |
| **第 3 话** | **第 4 话** |
| ![第 3 话 (中文)](docs/figure/comic%233_zh.jpeg) | ![第 4 话 (中文)](docs/figure/comic%234_zh.jpeg) |

</details>

</details>

---

## Why NeonRIFE v0.5.1

- **6-Arch Native Zero-TRT / Zero-ONNX (`sm_75`–`sm_120`)**: `pip install neon-rife[cuda]` needs only `cuda-python` + `numpy`. Loads precompiled cubins in **`<0.2 s`** (vs `58–113 s` TRT engine builds), switches dynamic resolutions in `8–20 ms`, and auto-infers `RifeSpec` across all 15 `.pth / .pkl / .safetensors` RIFE 4.x models.
- **Only Native Zero-TRT Tensor Core Engine on Turing `sm_75`**: Neither `TAS` nor `libaji v0.35.1` supports `sm_75`. NeonRIFE v0.5.1's `2× mma.m16n8k8` shim reaches **`75.6%`** of cuBLAS 8192² FP16 GEMM peak on **RTX 2060 Laptop** (**1.84×–2.76×** faster than TensorRT 10.16, **6.3×–14.6×** faster than PyTorch FP16) with automatic non-TC GTX 16 guard.
- **Zero-Compile Micro-Autotuner (`tactics_v5.json`)**: Selects optimal precompiled kernels per `(GPU, shape)` in `35–140 ms` (`0.0 ms` cache hit), with T4 low-TDP `4x16` guard and `sm_75` small-encoder `enc_d2s2` FP32 fast path.
- **v0.5 Roofline Stack + Strict FP32 Spatial Guardrails**: 1/2-res mipmap coarse warp (`mip2`, toggle via `NEON_RIFE_COARSE_MIP=0`), zero-copy final warp+blend (`ΔPSNR = 0.000 dB`), high-SM 2D-swizzled `ResConv` + Split-K, and full-frame CUDA Graph. Warp coordinates, bilinear weights, flow accumulation, Split-K reduction, and final blend stay strictly FP32 even in default `acc_mode="fp16"`.

---

## Table 1: Cross-GPU Performance & Energy (Strictly Synced with [Interactive Showcase](https://cyanke.github.io/neon-rife/))

<p align="center">
  <img src="docs/assets/bench_v5_summary.svg" alt="NeonRIFE v0.5.1 6-Arch Cross-GPU Latency Comparison" width="100%">
</p>

> **Protocol**: All numbers are strictly single-sourced from `docs/data/benchmark_data.json` and the final JSONs (`final_5070ti_interleaved.json`, `final_5070ti_libaji.json`, `final_l4_interleaved.json`, `v5_a100.json`, `v5_rtx2060m.json`, `v5_t4.json`). **RTX 5070 Ti Laptop** & **NVIDIA L4** use **same-process 3-round A/B/A/B interleaving** (round 0 dropped, 16-frame VRAM ring, **50 ms NVML** ≥10–53 samples/round, sequential `1× encode + 1× synth` GPU `cudaEvent` median + `mJ/frame`). **4K `s=0.5` Graph Note**: `TAS` is invoked with `frameScale=0.5` (`TAS 3.3` on L4) or `scale=0.5, frameScale=0.5` (`TAS 3.2` on RTX 5070 Ti Laptop), yet still runs `encode()` at full 4K (matching official Practical-RIFE); NeonRIFE downsamples to 1080p before `encode()` + pyramid and warps at 4K at final blend—delivering both `1.50×–2.43×` speedup and `+0.9–+3.7 VMAF` on Xiph-4K. For strict identical full-4K compute-graph parity, see the **`4K s=1.0`** rows below. Baselines: **`TAS 3.2 (tas-kernels 0.8.0)`** (RTX 5070 Ti Laptop), **`TAS 3.3 (tas-kernels 0.9.0)`** (L4 / A100), **`libaji v0.35.1`** (`aji_infer_rife_ids` `1× encode`, `scale=1.0` only), **`TRT`** (`v0.2.0` TensorRT FP16), **`PyTorch FP16`**.

| Hardware · Resolution (`4.26` / `4.26_heavy`) | **NeonRIFE v0.5.1** *(ms · mJ/f)* | TAS FP16 *(ms · mJ/f)* | TAS INT8 *(`4.26`)* | `libaji 0.35.1` *(or TRT)* | Highlight |
|---|---:|---:|---:|---:|---|
| **RTX 5070 Ti Laptop** · 1080p *(A/B/A/B)* | **2.15** *(317)* / **2.85** *(464)* | 2.59 *(420)* / 3.70 *(627)* | 2.34 *(385)* | 4.63 *(727)* / 6.19 *(966)* | **1.21× / 1.30× TAS** · **1.09× INT8** · **2.15× / 2.17× libaji** |
| **RTX 5070 Ti Laptop** · 4K `s=0.5` *(A/B/A/B)* | **2.62** *(421)* / **3.45** *(572)* | 5.40 *(919)* / 8.19 *(1368)* | 5.16 *(886)* | — *(s=1.0 only)* | **382 FPS · 2.06× / 2.37× TAS FP16** · **1.97× INT8** |
| **RTX 5070 Ti Laptop** · 4K `s=1.0` *(A/B/A/B)* | **9.68** *(1680)* / **11.35** *(2003)* | 10.00 *(1733)* / 14.75 *(2583)* | 10.08 *(1707)* | 17.44 *(2875)* / 23.31 *(3968)* | **1.03× / 1.30× TAS** · **1.80× / 2.05× libaji** *(4/4 wins)* |
| **NVIDIA L4** · 1080p *(72W A/B/A/B)* | **3.63** *(264)* / **4.95** *(356)* | 3.59 *(258)* / 5.88 *(425)* | 3.59 *(259)* | 8.00 *(574)* / 10.97 *(791)* | **2.21× / 2.22× libaji** · **1.19× TAS `4.26h`** |
| **NVIDIA L4** · 4K `s=0.5` *(72W A/B/A/B)* | **4.50** *(324)* / **5.89** *(423)* | 8.97 *(645)* / 14.28 *(1028)* | 9.00 *(647)* | — *(s=1.0 only)* | **1.99× / 2.43× TAS FP16** · **2.00× INT8** |
| **NVIDIA L4** · 4K `s=1.0` *(72W A/B/A/B)* | **17.11** *(1234)* / **22.77** *(1646)* | 15.94 *(1149)* / 26.24 *(1889)* | 15.97 *(1149)* | 32.51 *(2336)* / 44.98 *(3233)* | **1.90× / 1.98× libaji** · **1.15× TAS `4.26h`** |
| **NVIDIA A100** · 1080p *(1410 MHz, v0.5.0)* | **1.59** / **1.99 ms** | 1.35 / 1.96 ms | 1.35 ms | 3.41 / 4.22 ms | **2.14× libaji** · `4.26h` `synth` beats TAS (`1.69` vs `1.78`) |
| **NVIDIA A100** · 4K `s=0.5` *(1410 MHz)* | **1.85** / **2.24 ms** | 2.78 / 4.03 ms | 2.77 ms | — *(s=1.0 only)* | **541 / 446 FPS · 1.50× / 1.80× TAS 3.3** |
| **RTX 2060 Laptop** · 1080p *(`sm_75`, 110W)* | **6.28** *(680)* / **7.63** *(820)* | *unsupported* | *unsupported* | **TRT:** 12.07 / 21.02 ms | **1.92× / 2.76× TRT · 11.4× / 14.6× Torch** *(75.6% peak)* |
| **RTX 2060 Laptop** · 4K `s=0.5` *(`sm_75`)* | **7.59** / **8.96 ms** | *unsupported* | *unsupported* | *libaji unsupported* | **132 / 112 FPS** inside 6 GB VRAM |
| **Tesla T4** · 1080p *(`sm_75`, 70W)* | **8.42** *(572)* / **10.31** *(702)* | *unsupported* | *unsupported* | **TRT:** 14.65 / 24.26 ms | **1.74× / 2.35× TRT · 8.1× / 10.1× Torch** |
| **Apple M3 Air** · 1080p `s=0.5` *(`4.26`)* | **11.14 ms** | — | — | **MPS:** 83.8 ms | **179.5 FPS · 7.52× PyTorch MPS** *(73 KB Metal)* |

<details>
<summary>📋 Full Interleaved Logs, 4.15_lite / 4.25 Numbers, Xiph-4K VMAF & Repro Commands</summary>

- **Full 4-Model Interleaved Tables**: [`final_5070ti_interleaved.md`](benchmarks/results/final_5070ti_interleaved.md) (`4.15_lite` 1080p **2.24** vs TAS 2.90 **1.30×**; `4.25` **2.17** vs 2.59 **1.19×**; 4K `s=0.5` **2.79 / 2.80** vs 5.44 / 5.36 **1.95× / 1.92×**) · [`final_l4_interleaved.md`](benchmarks/results/final_l4_interleaved.md) (`4.15_lite` 1080p **3.98** vs TAS 4.06 **1.02×** vs libaji 7.79 **1.96×**; 4K `s=0.5` **4.96 / 4.52** vs 8.62 / 8.93 **1.74× / 1.98×**).
- **Turing `sm_75` Dual-Card Report**: [`v5_sm75_feedback.md`](benchmarks/results/v5_sm75_feedback.md) (RTX 2060 Laptop 110W + Colab Tesla T4 70W, 7 models, Roofline TFLOP/s & accuracy).
- **Xiph-4K Full 8-Scene Quality (`scale=0.5`, 4,131 pairs, `TensorVMAF CUDA`)**: `4.15_lite` **42.95** (Torch 42.02), `4.18` **43.18** (41.81), `4.25` **42.54** (40.91), `4.26` **42.34** (41.12), `4.26_heavy` **42.73** (41.13).

```bash
# Same-process 3-round A/B/A/B interleaved verification (50 ms NVML, ms + mJ/frame)
python benchmarks/eval_final_interleaved.py --hardware my_gpu --out benchmarks/results/final_my_gpu.json

# mip2 real-video quality spot-check (Live-Action 1080p + DAVIS-90)
python benchmarks/eval_mip2_quality_spotcheck.py --hardware my_gpu --davis-scenes 15 --with-davis-vmaf
```

</details>

---

## Table 2: White-Box `f16`-acc Audit (v0.5.1 `2f8e916`, `NEON_RIFE_COARSE_MIP=1`) & Real-Video Quality

Zero-intrusion bit-exact (`max_abs_diff = 0.0`) audit over **692.5B** intermediate FP16 MMA outputs + **1.26B** Split-K partial writes across 4 models × 9 adversarial/real 1080p scenes + all 30 distinct v5 FP16 kernels (**`0 NaN / 0 Inf`**, global worst peak **`399.25` → `>=164.1×`** headroom to `65504`; realistic scenes **`2,320×–25,028×`** headroom):

| Scenario (`4.26` 1080p, Pad-Matched vs No-TF32 `PyTorch FP32`) | Peak FP16 Acc *(Headroom)* | `f16+mip1` vs `f32+mip1` | **`Neon f16+mip1`** *(default)* | **`Neon f16+mip0`** *(`COARSE_MIP=0`)* | `PyTorch FP16` *(control)* |
|---|---:|---:|---:|---:|---:|
| **All 4 Models × 9 Scenes** *(692.5B MMA + 1.26B Split-K)* | **79.9–399.3** *(**164.1×–820.1×**)* | `0 NaN / 0 Inf` | CUDA Graph exact match | — | — |
| **Live-Action 1080p** *(`IMG_3232`, 449 pairs, real GT)* | — | ΔVMAF ≤ 0.0014 | **VMAF 69.05** *(+0.037 vs mip0)* | VMAF 69.02 | — |
| **DAVIS-90** *(15 scenes, 467 pairs, 480p real GT)* | — | ΔVMAF ≤ 0.0019 | **VMAF 62.58** *(+0.039 vs mip0)* | VMAF 62.54 | — |
| `s2_dark_gradient` *(10-bit max 0.43 LSB, zero banding)* | 4.90 *(13,362×)* | **100.10 dB** *(100% ≤1 LSB)* | **95.04 dB** *(`ΔtL1 0.0026`)* | **95.06 dB** *(`0.0026`)* | 90.00 dB *(`0.0058`)* |
| `s7_real_vivian` *(real 1080p anime)* | 11.66 *(5,620×)* | **96.44 dB** *(100% ≤1 LSB)* | **82.24 dB** *(`ΔtL1 0.0112`)* | **84.86 dB** *(`0.0095`)* | 80.26 dB *(`0.0159`)* |
| `s1_slowpan_anime` *(1.5px synthetic razor-sharp ink)* | 10.15 *(6,455×)* | **92.78 dB** *(100% ≤1 LSB)* | **60.59 dB** *(mip1 vs mip0: **60.71**)* | **76.67 dB** *(`0.0217`)* | 74.05 dB *(`0.0333`)* |
| `s3_highfreq_thinlines` *(Nyquist checkerboard)* | 42.50 *(1,541×)* | **30.85 dB** *(Left 43.3 / Star 52.7)* | **15.98 dB** *(`f32+mip1`: **15.97**)* | 15.68 dB | 34.30 dB |

- **Transparent `mip2` Disclosure (`NEON_RIFE_COARSE_MIP=1` vs `0`)**:
  - On **real video** (`IMG_3232.MOV` 4/4 models `+0.036` to `+0.046` VMAF & positive PSNR/SSIM; DAVIS-90 `+0.009` to `+0.039` VMAF on 3/4 models; `s7_real_vivian` `4.26` `82.24` vs Torch FP16 `80.26 dB`; `s2_dark_gradient` `95.04` vs `90.00 dB`), `COARSE_MIP=1` is faster and matches or beats baselines.
  - On **synthetic razor-sharp 1.5px anime line pans (`s1_slowpan_anime`)**, `COARSE_MIP=1` drops reference parity against `PyTorch FP32` from **`76.67 dB`** (`mip0`) to **`60.59 dB`** (`mip1 vs mip0 = 60.71 dB`; `4.26_heavy`: `56.55 dB`). Because **`Neon f32+mip1` is identical (`60.57 dB`)**, **100% of this delta is 2×2 mipmap grid phase shift along moving 1.5px contours (0% from FP16 MMA)**. Set `NEON_RIFE_COARSE_MIP=0` whenever maximum reference parity on synthetic thin-line cel animation is prioritized over speed.
  - On **aliased Nyquist checkerboards (`s3_highfreq_thinlines`)**, `Neon f16+mip1` (`15.98 dB`) and `Neon f32+mip1` (`15.97 dB`) drop identically (isolated to `Right_Nyquist_Checkerboards = 12.45 dB`; `Left_1_2px_Credits` `f16 vs f32 = 43.26 dB`, `Center_Siemens_Star = 52.70 dB`), caused by coarse-pyramid resampling order sensitivity to Nyquist aliasing rather than FP16 accumulation.

<details>
<summary>🔍 Full Audit Report, mip2 Real-Video Spot-Check & 33 Lossless Visual Proof PNGs</summary>

- Full v0.5.1 white-box audit (including replicate-pad & official zero-pad tables): [`benchmarks/results/f16_audit/audit_summary.md`](benchmarks/results/f16_audit/audit_summary.md)
- Live-Action 1080p + DAVIS-90 `mip2` spot-check (4 models × 3 modes): [`benchmarks/results/v051_mip2_quality.md`](benchmarks/results/v051_mip2_quality.md)
- Key 400% worst-patch 4-up visual panels (`[A | B | diff16x | diff64x]`):
  - `s1` `f16 vs f32` (`mip1`): [`426_s1_slowpan_anime_f16_vs_f32_mip1_crop400_panel.png`](benchmarks/results/f16_audit/visuals/426_s1_slowpan_anime_f16_vs_f32_mip1_crop400_panel.png) · `mip1 vs mip0`: [`426_s1_slowpan_anime_mip1_vs_mip0_crop400_panel.png`](benchmarks/results/f16_audit/visuals/426_s1_slowpan_anime_mip1_vs_mip0_crop400_panel.png)
  - `s2` dark gradient (`f16 vs f32`): [`426_s2_dark_gradient_f16_vs_f32_mip1_crop400_panel.png`](benchmarks/results/f16_audit/visuals/426_s2_dark_gradient_f16_vs_f32_mip1_crop400_panel.png) · `s7` real anime (`mip1 vs mip0`): [`426_s7_real_vivian_mip1_vs_mip0_crop400_panel.png`](benchmarks/results/f16_audit/visuals/426_s7_real_vivian_mip1_vs_mip0_crop400_panel.png)
- Full 33-PNG lossless archive: [`benchmarks/results/f16_audit/visuals/`](benchmarks/results/f16_audit/visuals/).

</details>

---

## Install & Quick Start

```bash
pip install neon-rife[cuda]   # NVIDIA sm_75–sm_120 (zero TensorRT, zero ONNX, zero PyTorch; only cuda-python + numpy)
pip install neon-rife         # Apple Silicon (macOS arm64, 73 KB Metal dylib, zero ML deps)
```

```python
import numpy as np
from neon_rife import NeonRife

# Optional env vars: NEON_RIFE_ACC_MODE=fp32, NEON_RIFE_COARSE_MIP=0 (legacy NEO_RIFE_* still supported)
with NeonRife("weights/rife426.pth", scale="auto") as rife:
    f0 = np.zeros((1080, 1920, 3), dtype=np.uint8)
    f1 = np.zeros((1080, 1920, 3), dtype=np.uint8)
    mid = rife.interpolate_pair(f0, f1, timesteps=0.5)
    mids = rife.interpolate_pair(f0, f1, timesteps=[0.25, 0.5, 0.75])            # cached encode + mipmap
    mid_drba = rife.interpolate_pair(f0, f1, 0.5, t_map=np.full((1080, 1920), 0.5, np.float32))
```

```bash
neon-rife -i input.mp4 -o output_60fps.mp4 -m rife426.pth -x 2 --scale auto
```

- **Supported Models & Weights**: All 15 official Practical-RIFE 4.x checkpoints (`4.7`, `4.8.1`, `4.9`, `4.13_lite`, `4.15_lite`, `4.17_lite`, `4.18`, `4.20`, `4.22`, `4.22_lite`, `4.25_lite`, `4.25`, `4.25_heavy`, `4.26`, `4.26_heavy`). No third-party weights are bundled—download official `.pth` / `.pkl` checkpoints from upstream [`hzwer/ECCV2022-RIFE`](https://github.com/hzwer/ECCV2022-RIFE) (model links in its README).
- **2D Anime DRBA Example**: [`examples/drba_tmap_demo.py`](examples/drba_tmap_demo.py).
- **Verification Status & ComfyUI**: Python SDK & CLI verified end-to-end across 6 real GPUs; **ComfyUI custom node (`NeonRifeVFI`)** verified end-to-end on live **ComfyUI v0.47.3** (Python 3.13, PyTorch 2.12+cu130, RTX 5070 Ti Laptop: `0.0 s` plugin import, `0.17 s` cold start, `5.81 ms/pair` 720p CPU `IMAGE` / `2.96 ms/pair` zero-copy CUDA, live `/prompt` graph `LoadImage → ImageBatch → NeonRifeVFI → SaveImage`). Clone into `ComfyUI/custom_nodes/neon-rife`, install `requirements.txt` (includes `ProgressBar`, cancel-interrupt support, and `soft_empty_cache()` VRAM coexistence), and drag [`examples/comfyui_neon_rife_workflow.json`](examples/comfyui_neon_rife_workflow.json) onto the canvas.

<details>
<summary>📝 Recent Release Changelog (v0.1.0 → v0.5.1 <code>2f8e916</code>)</summary>

- **v0.5.1 (`2f8e916` & `f627e28`) — Official `neon_rife` Package, 6-Arch Native Turing `sm_75` & Zero-TRT/ONNX Decoupling**:
  - Migrated Python package, class, and CLI to `neon_rife` / `NeonRife` / `neon-rife` with dual `NEON_RIFE_*` + legacy `NEO_RIFE_*` env support; decoupled `pip install neon-rife[cuda]` from TensorRT and ONNX (`cuda-python` + `numpy` only).
  - Added native Turing `sm_75` Tensor Core shim (`2× mma.m16n8k8`) + non-TC GTX 16 hardware guard + T4 low-TDP `4x16` guard + `sm_75` small-encoder `enc_d2s2` FP32 fast path (**1.74×–2.76×** TRT, **6.3×–14.6×** PyTorch FP16 on RTX 2060 Laptop & Tesla T4).
  - Completed v0.5.1 (`NEON_RIFE_COARSE_MIP=1`) 692.5B + 1.26B Split-K white-box audit (`0 NaN / 0 Inf`, all 30 v5 kernels verified) and same-process 3-round A/B/A/B interleaved benchmarks on RTX 5070 Ti Laptop & Colab L4.
- **v0.5.0 (`16dd5e4`) — Half-Res Mipmap, Zero-Copy Final Flow & High-SM Scaling**:
  - Added 1/2-res anti-aliased mipmaps (`mip2`, toggleable via `NEON_RIFE_COARSE_MIP=0`), zero-copy `tc_final_warp_blend_coarse_*` (`ΔPSNR = 0.000 dB`), 2D L2 swizzle + `4x16` tail-wave `ResConv`, high-SM Split-K (`ks=8/12`), and hardened `tactics_v5.json` Micro-Autotuner (**36/36 wins** on A100).
- **v0.4.0 (`350245d`) — Universal Roofline Kernels & Zero-Compile Micro-Autotuner**:
  - Unlocked `100 KB` SMEM carveout, `cp.async.ca` 2-stage pipelining, 2D L2 swizzle, wide-channel `ResConv` tiles (`wide48/64`) with **0 `f16` spill** across `sm_80`–`sm_120`, and zero-compile Micro-Autotuner (`autotune="auto"`).
- **v0.3.0 (`857eac1` & `b9b0db4`) — Zero-TRT Universal Tensor Core Backend & White-Box Audit**:
  - Replaced TensorRT on `sm_80+` with a single precompiled 5-primitive Tensor Core fatbin (`<0.2 s` cold start, all 15 RIFE 4.x models), end-to-end `f16`-acc MMA, dynamic Split-K, and full-frame CUDA Graph.
- **v0.2.0 (`87bb264`) — Native Apple Silicon Metal / MPSGraph**:
  - Shipped a 73 KB `arm64` native Metal/MPSGraph dylib (up to `7.52×` PyTorch MPS on M3 Air) and native per-pixel 2D `float32` `t_map` for DRBA pipelines.
- **v0.1.0 (`e9bf75b`) — Initial Release**:
  - Pure `cuda-python` + dual-profile dynamic TensorRT FP16 + CUDA Graph RIFE engine, Python SDK, CLI, and ComfyUI custom node.

</details>

## License

MIT License — see [LICENSE](LICENSE). Includes upstream Practical-RIFE MIT attribution.
