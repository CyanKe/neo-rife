<p align="center">
  <img src="docs/assets/banner.webp" alt="NeonRIFE Banner" width="100%">
</p>

<p align="center">
  <b>English</b> · <a href="README.zh-CN.md">简体中文</a> · <a href="https://cyanke.github.io/neon-rife/">Interactive Showcase</a> · <a href="benchmarks/results/f16_audit/audit_summary.md">v0.5.1 White-Box Audit</a>
</p>

# NeonRIFE

**Clean-Room MIT RIFE 4.x Video Frame Interpolation Engine — No PyTorch or TensorRT Required (NVIDIA RTX 20–50 / T4 / L4 / A100 / H100 & Apple Silicon)**

> **Naming & Disambiguation**: Unified under **NeonRIFE** (GitHub: [`CyanKe/neon-rife`](https://github.com/CyanKe/neon-rife) · Package/Class: `neon-rife` / `neon_rife` / `NeonRife` · Env: `NEON_RIFE_*`, backwards-compatible with legacy `NEO_RIFE_*`). Independent clean-room engine for official **Practical-RIFE 4.x** (`4.7`–`4.26_heavy`); unrelated to `55ai`'s `NeoRIFE 1.5` ONNX weights.

**NeonRIFE v0.5.1** *(kernel commit `2f8e916`)* is a standalone video frame interpolation engine for **NVIDIA Tensor Core GPUs (RTX 20/30/40/50, Tesla T4, L4, A100, H100)** and **Apple Silicon (M1–M4+)**. It replaces multi-gigabyte PyTorch environments and slow per-resolution TensorRT engine builds with precompiled kernels that load models in **`<0.2 s`** on a warm CUDA context (*`~0.9 s`* fresh-process cold CUDA init) and run all **15 official Practical-RIFE 4.x checkpoints** at any dynamic `(H, W)` resolution and arbitrary `t` / per-pixel `t_map`. Apple Silicon ships a **73 KB** native `Metal / MPSGraph` dylib.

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

- **Lightweight & Zero Engine Build Wait**: `pip install neon-rife[cuda]` installs only `cuda-python` + `numpy` (no PyTorch, TensorRT, ONNX, or CuPy needed on RTX 20–50 / T4 / L4 / A100 / H100). Warm-context model loading takes **`<0.2 s`** (`~0.9 s` fresh-process CUDA init, vs `58–113 s` TensorRT builds), switching resolutions takes `8–20 ms`, and `RifeSpec` auto-detects all 15 official `.pth / .pkl / .safetensors` RIFE 4.x weights.
- **Turing (`sm_75`) Native Zero-TRT Tensor Core Support**: Unlike closed-source `tas-kernels` (Ampere+ only) and `libaji v0.35.1`'s built-in zero-TRT CUDA kernels (which fall back to TensorRT/TRT-RTX engine builds on `sm_75`, with no open-source license in the repo), NeonRIFE runs precompiled native Tensor Core kernels directly on Turing under MIT. On **RTX 2060 Laptop (110W)**, NeonRIFE v0.5.1 runs **1.84×–2.76×** faster than TensorRT 10.16 and **6.3×–14.6×** faster than PyTorch FP16—reaching up to **`75.6%`** of measured cuBLAS 8192² `FP32-acc` GEMM peak on `4.25_heavy` (`40.1%` of native `FP16-acc` silicon peak; `52.6%` / `48.1%` cuBLAS peak on `4.26` / `4.26_heavy`)—with automatic fallback guard for non-Tensor-Core GTX 16 GPUs.
- **Zero-Compile Micro-Autotuner (`tactics_v5.json`)**: Benchmarks precompiled kernel variants per `(GPU, shape)` in `35–140 ms` (`0.0 ms` cache hit) to adapt across laptop GPUs, 72W L4, and 108-SM A100 without runtime compilation.
- **Strict FP32 Spatial Guardrails & Transparent Controls**: Even in default `acc_mode="fp16"`, all warp coordinates, bilinear weights, flow accumulation, Split-K reductions, and final blending stay strictly FP32. Half-resolution coarse-layer mipmap warp (`mip2`) can be disabled anytime via `NEON_RIFE_COARSE_MIP=0`.

<details>
<summary>⚙️ Architecture & Kernel Details (for CUDA / GPU Developers)</summary>

- **6-Architecture Precompiled Fatbin**: Covers `sm_75` (Turing), `sm_80` / `sm_86` (Ampere), `sm_89` (Ada), `sm_90` (Hopper), and `sm_120` (Blackwell) + `compute_80` forward-compatible PTX.
- **5 Universal Tensor Core Primitives**: `EncConv0` + fused downsample, `FusedWarpConv0` (fuses flow sampling + warp + block conv0 to eliminate inter-block HBM traffic), `ResConv` (2D L2 CTA swizzle + `cp.async.ca` 2-stage pipeline + `100 KB` SMEM carveout + dynamic Split-K, achieving **`0 register spill` in default `fp16` kernels on `sm_80`–`sm_120`**; `sm_75` uses 1-stage synchronous loads), `LastConvD2S4` (algebraic `ConvTranspose 4×4 s=2 → Conv 3×3 + DepthToSpace`), and zero-copy `tc_final_warp_blend_coarse` (`ΔPSNR = 0.000 dB`), captured inside a single full-frame CUDA Graph.
- **Turing `sm_75` Details**: Native `2× mma.m16n8k8` compatibility shim + non-TC GTX 16 hardware probe guard + Tesla T4 70W low-TDP `4x16` tile guard + `sm_75` small-encoder `enc_d2s2` FP32 fast path.

**Measured 5-GPU Hardware Roofline & Bottlenecks (Stock Clocks, 1080p `1× encode + 1× synth`)**

| GPU *(Stock SM · Arch · Steady Clock)* | D2D BW | Actual-Clock `FP16-acc` TC Ceiling | `4.26` *(86.5 GF)* | `4.25_heavy` *(287.5 GF)* | Primary Remaining Bottleneck |
|---|---:|---:|---:|---:|---|
| **RTX 5070 Ti Laptop** *(46 SM, `sm_120`, 2.49 / 2.38 GHz)* | 511 GB/s | 117.1 / 112.3 TF | 40.3 TF (**34.4%**) | **61.0 TF (54.3%)** | Compute/BW balanced (`ResConv` 48.7% · `FusedWarpConv0` 17.3%) |
| **NVIDIA L4** *(58 SM, `sm_89`, 72W, 1.14 GHz)* | 230 GB/s | 67.4 / 67.7 TF | 23.9 TF (**35.4%**) | **36.2 TF (53.5%)** | 230 GB/s memory BW + 72W TDP envelope |
| **NVIDIA A100** *(108 SM, `sm_80`, 1.41 GHz)* | 1374 GB/s | 311.9 TF | 54.4 TF (**17.4%**) | **92.9 TF (29.8%)** | Coarse-block wave starvation (`17×30` across 108 SMs at 1080p) |
| **RTX 2060 Laptop** *(30 SM, `sm_75`, 110W, 1.71 / 1.61 GHz)* | 225 GB/s | 52.4 / 49.4 TF *(26.2 TF `FP32-acc` GEMM)* | 13.8 TF (**26.3%**) | **19.8 TF (40.1%)** | `sm_75` lacks `cp.async` (1-stage sync load latency; ~6–14% headroom) |
| **Tesla T4** *(40 SM, `sm_75`, 70W, 0.94 / 0.82 GHz)* | 236 GB/s | 38.4 / 33.8 TF *(23.4 TF `FP32-acc` GEMM)* | 10.3 TF (**26.8%**) | **14.4 TF (42.5%)** | 70W TDP throttling + `sm_75` 1-stage load latency |

> *Roofline Note*: Theoretical dense `FP16-acc` TC ceiling is computed at each model's measured steady-state SM clock (`SM × FLOPs/SM/cycle × clock_GHz`; on consumer Turing/Ada/Blackwell GPUs, `torch.matmul` defaults to half-rate `FP32-acc`, so `4.25_heavy` on RTX 2060 Laptop reaches `40.1%` of native `FP16-acc` silicon peak and `75.6%` of measured cuBLAS 8192² `FP32-acc` GEMM).

</details>

---

## Table 1: Cross-GPU Performance & Energy (Strictly Synced with [Interactive Showcase](https://cyanke.github.io/neon-rife/))

<p align="center">
  <img src="docs/assets/bench_v5_summary.svg" alt="NeonRIFE v0.5.1 6-Arch Cross-GPU Latency Comparison" width="100%">
</p>

> **Protocol**: All numbers are single-sourced from `docs/data/benchmark_data.json` and the raw JSONs (`final_5070ti_interleaved.json`, `final_5070ti_libaji.json`, `final_l4_interleaved.json`, `v5_a100.json`, `v5_rtx2060m.json`, `v5_t4.json`). **RTX 5070 Ti Laptop** (vs TAS) & **NVIDIA L4** (vs TAS & libaji) use **same-process 3-round A/B/A/B interleaving** (round 0 dropped, 16-frame VRAM ring, **50 ms NVML**, sequential `1× encode + 1× synth` GPU `cudaEvent` median + `mJ/f`). **`libaji` Disclosure**: `libaji v0.35.1` (`aji_infer_rife_ids`, `scale=1.0` only) targets mpv playback and its timed call includes GPU **NV12↔RGB** color conversion (whereas NeonRIFE and TAS consume GPU-resident RGB tensors); on RTX 5070 Ti Laptop, `libaji` was measured in a separate same-machine 50 ms NVML run (`final_5070ti_libaji.json`, not interleaved in the same process as TAS 3.2). **4K `s=0.5` Graph Note**: `TAS` is invoked with `frameScale=0.5` (`TAS 3.3` on L4) or `scale=0.5, frameScale=0.5` (`TAS 3.2` on RTX 5070 Ti Laptop), yet still runs `encode()` at full 4K (matching official Practical-RIFE); NeonRIFE downsamples to 1080p before `encode()` + pyramid and warps at 4K at final blend—delivering `1.50×–2.43×` speedup over TAS and `+0.9–+3.7 VMAF` over PyTorch FP16 on Xiph-4K. For strict identical full-4K compute-graph parity, see the **`4K s=1.0`** rows below. Baselines: **`TAS 3.2 (tas-kernels 0.8.0)`** (RTX 5070 Ti Laptop), **`TAS 3.3 (tas-kernels 0.9.0)`** (L4 / A100), **`libaji v0.35.1`**, **`TRT`** (`v0.2.0` TensorRT FP16), **`PyTorch FP16`**.

| Hardware · Resolution (`4.26` / `4.26_heavy`) | **NeonRIFE v0.5.1** *(ms · mJ/f)* | TAS FP16 *(ms · mJ/f)* | TAS INT8 *(`4.26`)* | `libaji 0.35.1` *(or TRT)* | Highlight |
|---|---:|---:|---:|---:|---|
| **RTX 5070 Ti Laptop** · 1080p *(A/B/A/B)* | **2.15** *(317)* / **2.85** *(464)* | 2.59 *(420)* / 3.70 *(627)* | 2.34 *(385)* | 4.63 *(727)* / 6.19 *(966)*† | **1.21× / 1.30× TAS 3.2** · FP16 vs INT8 **1.09×** · **2.15× / 2.17× libaji**† |
| **RTX 5070 Ti Laptop** · 4K `s=0.5` *(A/B/A/B)* | **2.62** *(421)* / **3.45** *(572)* | 5.40 *(919)* / 8.19 *(1368)* | 5.16 *(886)* | — *(s=1.0 only)* | **382 FPS · 2.06× / 2.37× TAS 3.2** · **1.97× INT8** |
| **RTX 5070 Ti Laptop** · 4K `s=1.0` *(A/B/A/B)* | **9.68** *(1680)* / **11.35** *(2003)* | 10.00 *(1733)* / 14.75 *(2583)* | 10.08 *(1707)* | 17.44 *(2875)* / 23.31 *(3968)*† | **1.03× / 1.30× TAS 3.2** · **1.80× / 2.05× libaji**† *(5070 Ti Laptop 4/4 native 4K wins)* |
| **NVIDIA L4** · 1080p *(72W A/B/A/B)* | **3.63** *(264)* / **4.95** *(356)* | 3.59 *(258)* / 5.88 *(425)* | 3.59 *(259)* | 8.00 *(574)* / 10.97 *(791)* | **2.21× / 2.22× libaji** · **1.19× TAS 3.3 `4.26_heavy`** *(TAS 3.3 `4.26` 1.01×)* |
| **NVIDIA L4** · 4K `s=0.5` *(72W A/B/A/B)* | **4.50** *(324)* / **5.89** *(423)* | 8.97 *(645)* / 14.28 *(1028)* | 9.00 *(647)* | — *(s=1.0 only)* | **1.99× / 2.43× TAS 3.3** · **2.00× INT8** |
| **NVIDIA L4** · 4K `s=1.0` *(72W A/B/A/B)* | **17.11** *(1234)* / **22.77** *(1646)* | 15.94 *(1149)* / 26.24 *(1889)* | 15.97 *(1149)* | 32.51 *(2336)* / 44.98 *(3233)* | **1.90× / 1.98× libaji** · **1.15× TAS 3.3 `4.26_heavy`** *(TAS 3.3 `4.26` 1.07×)* |
| **NVIDIA A100** · 1080p *(1410 MHz, v0.5.0)* | **1.59** / **1.99 ms** | 1.35 / 1.96 ms | 1.35 ms | 3.41 / 4.22 ms | **2.14× libaji** · `4.26_heavy` `synth` beats TAS (`1.69` vs `1.78`) |
| **NVIDIA A100** · 4K `s=0.5` *(1410 MHz)* | **1.85** / **2.24 ms** | 2.78 / 4.03 ms | 2.77 ms | — *(s=1.0 only)* | **541 / 446 FPS · 1.50× / 1.80× TAS 3.3** |
| **RTX 2060 Laptop** · 1080p *(`sm_75`, 110W)* | **6.28** *(680)* / **7.63** *(820)* | *unsupported* | *unsupported* | **TRT:** 12.07 / 21.02 ms | **1.92× / 2.76× TRT · 11.4× / 14.6× Torch** *(52.6% / 48.1% peak; `4.25_heavy` 75.6%)* |
| **RTX 2060 Laptop** · 4K `s=0.5` *(`sm_75`)* | **7.59** / **8.96 ms** | *unsupported* | *unsupported* | *— (s=1.0 / TRT on sm_75)* | **132 / 112 FPS** inside 6 GB VRAM |
| **Tesla T4** · 1080p *(`sm_75`, 70W)* | **8.42** *(572)* / **10.31** *(702)* | *unsupported* | *unsupported* | **TRT:** 14.65 / 24.26 ms | **1.74× / 2.35× TRT · 8.1× / 10.1× Torch** |
| **Apple M3 Air** · 1080p `s=0.5` *(`4.26`)* | **11.14 ms** | — | — | **MPS:** 83.8 ms | **89.8 interp FPS (`1000/11.14`) · 7.52× PyTorch MPS** *(73 KB Metal)* |

> *Glossary*: `1× encode + 1× synth` = sequential video steady-state cost per interpolated frame (reusing the previous frame's encoded features); `FPS` = `1000 / ms` (interpolated frames per second); `mJ/f` = millijoules per interpolated frame (`avg_power_w × seq_ms`); `†` = separate same-machine 50 ms NVML run for `libaji` on RTX 5070 Ti Laptop (includes NV12↔RGB conversion).

<details>
<summary>📋 Full Interleaved Logs, Zero-Copy NVDEC→NeonRIFE→NVENC Test, Xiph-4K VMAF & Repro Commands</summary>

- **Zero-Copy Video Pipeline (`PyNvVideoCodec` NVDEC → NeonRIFE `4.26` → 2× NVENC HEVC, RTX 5070 Ti Laptop)**: [`benchmarks/bench_e2e_nvdec_nvenc.py`](benchmarks/bench_e2e_nvdec_nvenc.py) · [`benchmarks/results/e2e_5070ti_nvdec_nvenc.json`](benchmarks/results/e2e_5070ti_nvdec_nvenc.json) *(standalone script, null-sink raw bitstream; built-in `neon-rife` CLI uses FFmpeg CPU pipe for portability)*:
  - **4K `s=0.5` (HEVC `P4/high_quality`)**: **`126.7 out FPS`** (`15.78 ms/pair`) vs `137.0 out FPS` (`14.60 ms/pair`) pure zero-AI hardware codec ceiling (**`92.5%`** of codec limit; `+1.18 ms/pair` net wall-time delta due to SM/NVENC hardware overlap; synced breakdown: NVENC `74.1%` vs NeonRIFE `21.8%`).
  - **1080p `s=1.0` (HEVC `P4/high_quality` / `P1/low_latency`)**: **`359.6 out FPS`** vs `501.2 out FPS` codec ceiling (**`71.7%`**), and **`428.2 out FPS`** on `P1/low_latency`.
- **Full 4-Model Interleaved Tables**: [`final_5070ti_interleaved.md`](benchmarks/results/final_5070ti_interleaved.md) (`4.15_lite` 1080p **2.24** vs TAS 2.90 **1.30×**; `4.25` **2.17** vs 2.59 **1.19×**; 4K `s=0.5` **2.79 / 2.80** vs 5.44 / 5.36 **1.95× / 1.92×**) · [`final_l4_interleaved.md`](benchmarks/results/final_l4_interleaved.md) (`4.15_lite` 1080p **3.98** vs TAS 4.06 **1.02×** vs libaji 7.79 **1.96×**; 4K `s=0.5` **4.96 / 4.52** vs 8.62 / 8.93 **1.74× / 1.98×**).
- **Turing `sm_75` Dual-Card Report**: [`v5_sm75_feedback.md`](benchmarks/results/v5_sm75_feedback.md) (RTX 2060 Laptop 110W + Colab Tesla T4 70W, 7 models, Roofline TFLOP/s & accuracy).
- **Xiph-4K Full 8-Scene Quality (`scale=0.5`, 4,131 pairs, `TensorVMAF CUDA`)**: `4.15_lite` **42.95** (Torch 42.02), `4.18` **43.18** (41.81), `4.25` **42.54** (40.91), `4.26` **42.34** (41.12), `4.26_heavy` **42.73** (41.13).

```bash
# Same-process 3-round A/B/A/B interleaved verification (50 ms NVML: ms, mJ/frame, hardware Roofline & optional per-primitive breakdown)
# Place official RIFE weights (rife415_lite / rife425 / rife426 / rife426_heavy .pth) in weights/ first
python benchmarks/eval_final_interleaved.py --hardware my_gpu --profile-primitives --out benchmarks/results/final_my_gpu.json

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
<summary>🔍 Full Audit Report, mip2 Real-Video Spot-Check & 12 Lossless Visual Proof PNGs</summary>

- Full v0.5.1 white-box audit (including replicate-pad & official zero-pad tables): [`benchmarks/results/f16_audit/audit_summary.md`](benchmarks/results/f16_audit/audit_summary.md)
- Live-Action 1080p + DAVIS-90 `mip2` spot-check (4 models × 3 modes): [`benchmarks/results/v051_mip2_quality.md`](benchmarks/results/v051_mip2_quality.md)
- Key 400% worst-patch 4-up visual panels (`[A | B | diff16x | diff64x]`):
  - `s1` `f16 vs f32` (`mip1`): [`426_s1_slowpan_anime_f16_vs_f32_mip1_crop400_panel.png`](benchmarks/results/f16_audit/visuals/426_s1_slowpan_anime_f16_vs_f32_mip1_crop400_panel.png) · `mip1 vs mip0`: [`426_s1_slowpan_anime_mip1_vs_mip0_crop400_panel.png`](benchmarks/results/f16_audit/visuals/426_s1_slowpan_anime_mip1_vs_mip0_crop400_panel.png)
  - `s2` dark gradient (`f16 vs f32`): [`426_s2_dark_gradient_f16_vs_f32_mip1_crop400_panel.png`](benchmarks/results/f16_audit/visuals/426_s2_dark_gradient_f16_vs_f32_mip1_crop400_panel.png) · `s7` real anime (`mip1 vs mip0`): [`426_s7_real_vivian_mip1_vs_mip0_crop400_panel.png`](benchmarks/results/f16_audit/visuals/426_s7_real_vivian_mip1_vs_mip0_crop400_panel.png)
- Full 12-PNG lossless archive: [`benchmarks/results/f16_audit/visuals/`](benchmarks/results/f16_audit/visuals/).

</details>

---

## Install & Quick Start

```bash
# 1. Install (NVIDIA RTX 20–50 / T4 / L4 / A100 / H100 — only cuda-python + numpy)
pip install neon-rife[cuda]   # Apple Silicon (73 KB native Metal): pip install neon-rife
                              # Non-TC GTX 16 / pre-Turing fallback: pip install neon-rife[trt]

# 2. Out-of-the-box CLI (auto-downloads & SHA-256 verifies RIFE 4.26 once on first use)
neon-rife -i input.mp4 -o output_60fps.mp4   # 2× default, auto NVENC / Apple VideoToolbox / libx264
neon-rife --bench                            # 20-second GPU / Metal quick benchmark + Roofline table
neon-rife --list-models                      # show built-in aliases (4.26, 4.26_heavy, 4.25, 4.25_lite, 4.25_heavy)
```

```python
import numpy as np
from neon_rife import NeonRife

# Pass a built-in alias ("4.26" default, auto-cached) or any local .pth / .pkl / .safetensors path
# Optional env vars: NEON_RIFE_ACC_MODE=fp32, NEON_RIFE_COARSE_MIP=0, HF_ENDPOINT=https://hf-mirror.com
with NeonRife("4.26", scale="auto") as rife:
    f0 = np.zeros((1080, 1920, 3), dtype=np.uint8)
    f1 = np.zeros((1080, 1920, 3), dtype=np.uint8)
    mid = rife.interpolate_pair(f0, f1, timesteps=0.5)
    mids = rife.interpolate_pair(f0, f1, timesteps=[0.25, 0.5, 0.75])            # cached encode + mipmap
    mid_drba = rife.interpolate_pair(f0, f1, 0.5, t_map=np.full((1080, 1920), 0.5, np.float32))
```

- **Supported Models & Auto-Cached Weights**: All 15 official Practical-RIFE 4.x checkpoints (`4.7`, `4.8.1`, `4.9`, `4.13_lite`, `4.15_lite`, `4.17_lite`, `4.18`, `4.20`, `4.22`, `4.22_lite`, `4.25_lite`, `4.25`, `4.25_heavy`, `4.26`, `4.26_heavy`). No third-party weights are bundled in the wheel: built-in aliases (`4.26`, `4.26_heavy`, `4.25`, `4.25_lite`, `4.25_heavy`) auto-download & SHA-256 verify MIT `.safetensors` from [`Comfy-Org/frame_interpolation`](https://huggingface.co/Comfy-Org/frame_interpolation) into `~/.cache/neon_rife/weights/` (also supports `blocks.{k}.` ComfyUI safetensors directly; set `NEON_RIFE_OFFLINE=1` to disable downloads), and any of the 15 checkpoints can be passed via local file path from upstream [`hzwer/Practical-RIFE`](https://github.com/hzwer/Practical-RIFE).
- **2D Anime DRBA Example**: [`examples/drba_tmap_demo.py`](examples/drba_tmap_demo.py).
- **Verification Status & ComfyUI**: Python SDK & CLI verified end-to-end across 6 real GPUs; **ComfyUI custom node (`NeonRifeVFI`)** verified end-to-end on live **ComfyUI v0.47.3** (Python 3.13, PyTorch 2.12+cu130, RTX 5070 Ti Laptop: `0.0 s` plugin import, `0.17 s` cold start, `5.81 ms/pair` 720p CPU `IMAGE` / `2.96 ms/pair` zero-copy CUDA, live `/prompt` graph `LoadImage → ImageBatch → NeonRifeVFI → SaveImage`). Clone into `ComfyUI/custom_nodes/neon-rife`, install `requirements.txt` (includes `ProgressBar`, cancel-interrupt support, and `soft_empty_cache()` VRAM coexistence), and drag [`examples/comfyui_neon_rife_workflow.json`](examples/comfyui_neon_rife_workflow.json) onto the canvas.

<details>
<summary>📝 Recent Release Changelog (v0.1.0 → v0.5.3)</summary>

- **v0.5.3 — 6-Arch Zero-Spill Micro-Kernel Optimizations (`sm_75` 2-Stage Prefetch, K-Loop SMEM Skip Reuse & `sm_80+` `C=32/64` Tuning)**:
  - Added **Turing `sm_75` 2-stage half-interleaved register prefetch** across all wide `f16` ResConv kernels (`wide32`, `wide48_8x16`, `wide64_4x16`, `wide64_8x16`, `splitk`) to overlap GMEM loads with Tensor Core MMA without hardware `cp.async`: **`-6.4%` to `-12.7%`** per-kernel speedups and **`-1.3%` to `-2.6%`** end-to-end latency reduction (with up to **`-3.3%`** lower `mJ/frame`) on stock 70W Tesla T4 (`4.18` / `4.25_heavy` / `4K s=1.0`).
  - Added **all-arch K-loop rotation SMEM skip reuse** across wide `f16` ResConv kernels, keeping each CTA's output-channel skip slice resident in SMEM at loop exit and eliminating all epilogue GMEM `__ldg` skip reads at zero extra SMEM.
  - Architecture-specialized `tc_resconv_32_f16` (`2×4` on `<sm_80`, `4×2` on `>=sm_80`) and added zero-extra-SMEM 2-half pipelined loading to `tc_resconv_64_4x16_f16` (bit-exact `bit_diff=0`, **`-5.2%` to `-8.1%`** single-kernel gains on `sm_120`, zero regression on `sm_75`).
  - Rebuilt precompiled 6-arch (`sm_75–sm_120` + `compute_80` PTX) `neo_rife_tc_kernels.fatbin` with **0 bytes register spill** verified across every `f16` ResConv kernel on all 6 architectures.
- **v0.5.2 — Out-of-the-Box CLI, Auto-Cached Weights, Apple VideoToolbox & Built-in `--bench`**:
  - Added zero-dependency model alias resolver & SHA-256 verified auto-downloader (`neon_rife.hub`, stdlib only) for `4.26` (default), `4.26_heavy`, `4.25`, `4.25_lite`, and `4.25_heavy` via `Comfy-Org/frame_interpolation` (`HF_ENDPOINT` & `NEON_RIFE_OFFLINE=1` supported); CLI `-m` now defaults to `4.26` for 2-line quick start.
  - Added `blocks.{k}.` → `block{k}.` key normalization in `weights.py` for bit-exact compatibility with official ComfyUI `.safetensors` checkpoints.
  - Added macOS `h264_videotoolbox` / `hevc_videotoolbox` hardware encoding in `neon-rife --codec auto`, plus built-in `neon-rife --bench` (VRAM-resident ring, D2D bandwidth, NVML/nvidia-smi telemetry & actual-clock Roofline table) and `--list-models`.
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

## Community Links & License

- [LINUX DO](https://linux.do/) — 真诚、友善、团结、专业的新理想型技术社区
- MIT License — see [LICENSE](LICENSE). Includes upstream Practical-RIFE MIT attribution.
