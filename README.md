<p align="center">
  <img src="docs/figure/banner.jpeg" alt="NeonRIFE Banner" width="100%">
</p>

# NeonRIFE (`neo-rife` v0.3)

**Clean-Room, MIT-Licensed, Zero-PyTorch · Zero-TensorRT · Zero-CuPy · Zero-MLX Universal RIFE 4.x Engine**

> **Naming & Disambiguation**: The project is transitioning its public name to **NeonRIFE**. During the v0.3 cycle, the Python package, module, class, and CLI remain `neo-rife` / `neo_rife` / `NeoRife` for backwards compatibility. This is an independent, clean-room low-level CUDA & Metal inference engine for official **Practical-RIFE 4.x** checkpoints (`4.7`–`4.26_heavy`) and is **unrelated** to `55ai`'s `NeoRIFE 1.5` ONNX weights.

**NeonRIFE v0.3 (`CudaFusedBackend`, commit `857eac1`)** replaces TensorRT entirely on NVIDIA Ampere / Ada / Hopper / Blackwell (`sm_80`–`sm_120`) with a single precompiled **`~13.1 MiB`** multi-architecture fatbin (`sm_80 / sm_86 / sm_89 / sm_90 / sm_120` + `compute_80` PTX) delivering **`<0.2 s` cold start**, **zero runtime compilation**, and **all 15 Practical-RIFE 4.x architectures** (`4.7` through `4.26_heavy`) at arbitrary dynamic `(H, W)` and arbitrary timestep `t` / per-pixel `t_map`. On Turing (`sm_75`, e.g., RTX 2060 / Tesla T4) it automatically falls back to `CudaTrtBackend`, and on Apple Silicon (M1–M4+) it ships a **73 KB** native `arm64` `Metal / MPSGraph` dynamic library with zero PyTorch / MLX / Xcode.

- 📊 **Interactive Pareto Showcase (GitHub Pages)**: [`docs/index.html`](docs/index.html) (RTX 5070 Ti + Colab NVIDIA L4 across Live Action 1080p, DAVIS-90, SNU-FILM, full 8-scene Xiph-2K & Xiph-4K).
- 🔬 **Full White-Box FP16-Acc Audit (692.54B MMA outputs)**: [`benchmarks/results/f16_audit/audit_summary.md`](benchmarks/results/f16_audit/audit_summary.md) & [`audit_report.json`](benchmarks/results/f16_audit/audit_report.json).
- 🧪 **Reproducible Community Benchmark Suite**: [`benchmarks/bench_community.py`](benchmarks/bench_community.py).

<details>
<summary>🎨 Comic Guide: How NeonRIFE Reaches the Hardware Roofline (Episodes 1–3 · EN / 中文)</summary>

#### English Edition

| Episode 1 | Episode 2 | Episode 3 |
| :---: | :---: | :---: |
| ![Episode 1 (EN)](docs/figure/comic%231_en.jpeg) | ![Episode 2 (EN)](docs/figure/comic%232_en.jpeg) | ![Episode 3 (EN)](docs/figure/comic%233_en.jpeg) |

<details>
<summary>切换中文版漫画（第 1–3 话；第 4 话待后续全卡实测补齐）</summary>

| 第 1 话 | 第 2 话 | 第 3 话 |
| :---: | :---: | :---: |
| ![第 1 话 (中文)](docs/figure/comic%231_zh.jpeg) | ![第 2 话 (中文)](docs/figure/comic%232_zh.jpeg) | ![第 3 话 (中文)](docs/figure/comic%233_zh.jpeg) |

</details>

*(Episode 4 will be added after multi-GPU verification completes.)*

</details>

---

## v0.3 (`857eac1`) Architecture Highlights

1. **Zero-TRT, Zero-PyTorch, Zero-Compile**: Clean-room MIT implementation (zero external closed-source or unlicensed code). One `~13.1 MiB` precompiled fatbin (`sm_80/86/89/90/120` + `compute_80` PTX) gives **`0.05–0.21 s` cold start** (vs `58–83 s` TensorRT engine build) and **`8–20 ms` dynamic resolution switching**.
2. **Universal 15-Model & Dynamic-Shape Support**: `RifeSpec` automatically infers topology (`c_enc`, `c_feat`, `n_blocks`, `scales`, `modulo`, `LeakyRelu`/`PRelu`) directly from `.pth`, `.pkl`, or `.safetensors` — covering all **15 Practical-RIFE 4.x models** (`4.7`–`4.26_heavy`), arbitrary dynamic `(H, W)` (480p / 720p / 1080p / portrait / odd sizes / 2K / 4K), `scale`, and arbitrary `t` / 2D `float32` `t_map`.
3. **Five Tensor Core Kernel Breakthroughs**:
   - **Single-Wave 320-Thread `FusedWarpConv0`** (`c4/c8/c16`, `box/nobox`, `nt1..nt8`): de-interleaved SMEM zero-bank-conflict `ldmatrix.x4` reaching **79%–84%** of RTX 5070 Ti's 539 GB/s HBM physical lower bound on `4.26` / `4.26_heavy` `b4 warp0`.
   - **End-to-End 5-Family `f16`-acc Tensor Core Primitives**: `FusedWarpConv0`, `Conv3x3_s2`, `ResConv`, `LastConvD2S4`, and `EncD2S2` with `ldmatrix.x4` + `cp.async`.
   - **Dynamic Split-K `ResConv`**: queries `sm_count` at runtime under `CUDA Graph` (`sm_80+`) and splits the K dimension on coarse pyramid blocks (`b0`/`b1`) to saturate idle SMs — zero extra global reads, FP16 partial sums resident in L2, vectorized FP32 reduction.
   - **Full-Frame CUDA Graph**: captures the entire pyramid and final warp+blend into a single graph launch, eliminating Windows WDDM launch overhead.
   - **Zero Register Spill**: all 70+ kernels on `sm_120` compile with **0 register spill**; all hot-path `f16` kernels on `sm_80/86/89` (including Colab L4) compile with **0 spill**.
4. **Hardware & Numerical Guardrails (Transparent Contract)**:
   - **GPU Support**: Default `acc_mode="fp16"` requires **NVIDIA Ampere `sm_80+`** (RTX 30/40/50, Ada L4/L40S, A100/H100/B200+). **Turing `sm_75`** (RTX 20 / Tesla T4) automatically falls back to `CudaTrtBackend`.
   - **FP32 Spatial & Reduction Path**: Even in default `acc_mode="fp16"`, **warp coordinates, bilinear/`box2x2` weights, optical-flow accumulation, epilogues, Split-K reduction, and final warp+blend remain strictly FP32**. Switch to strict FP32 MMA accumulation anytime via `acc_mode="fp32"` or `NEO_RIFE_ACC_MODE=fp32`. Read-only diagnostics are exposed on the backend via `.acc_mode`, `.sm_version`, and `.sm_count`.
   - **Legacy PReLU Note**: Legacy PReLU checkpoints (`4.7` / `4.13` / `4.14`) run `ResConv` on the FP32 accumulation path in v0.3 while `FusedWarpConv0`, `Conv3x3_s2`, and `LastConv` already use `f16`-acc.

---

## Benchmarks — Table 1: Community Hardcore Performance Protocol

All Table 1A & 1B numbers were collected with [`benchmarks/bench_community.py`](benchmarks/bench_community.py) & [`benchmarks/bench_libaji.py`](benchmarks/bench_libaji.py) following strict anti-cheat rules:
- **Anti-L2-Cheat Ring Buffer**: `≥ 16` resident 1080p frames in VRAM (~200+ MB, well above 36–48 MiB L2), rotating `(i % N, (i+1) % N)`.
- **3-Round Interleaved A/B/A/B**: drops Round 0 (warmup), reports **GPU `cudaEvent` Median (IQR)** alongside live **250 ms NVML (`pynvml`) telemetry** (SM clock, MCLK, power, `mJ/frame`).
- **Transparent Encode Accounting**: primary numbers are sequential `2×` playback (**`1× encode + 1× synth`**), verified alongside dynamic `t ∈ {0.25, 0.5, 0.75}` pure synthesis (**`0× encode + 1× synth`**). For `libaji v0.35.1` (`libaji_cuda.so` native CUDA), we benchmarked its fastest feature-cached **`aji_infer_rife_ids`** (`1× encode`) API (note: `libaji`'s ABI includes GPU NV12↔RGB + mod-64 padding).

### Table 1A: RTX 5070 Ti Laptop GPU (`sm_120`, 12 GB, 574.9 GB/s D2D, Windows 11, Track B) — 1080p

| Model | **NeonRIFE v3 `f16`** (ms) | NeonRIFE v3 `f32` (ms) | TAS 3.2 FP16 (ms) | TAS 3.2 INT8 (ms) | NeoRIFE v0.2 TRT (ms) | PyTorch FP16 (ms) | `f16` vs TAS FP16 | Cold Init (`v3` / `TRT`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `4.7` | **3.276** (0.18) | 4.733 (0.19) | N/A | N/A | 5.516 (0.09) | 27.584 (0.52) | *TAS N/A* | **0.14 s** / 82.3 s |
| `4.8.1` | **3.354** (0.07) | 4.727 (0.04) | N/A | N/A | 5.510 (0.15) | 27.547 (0.51) | *TAS N/A* | **0.07 s** / 58.5 s |
| `4.15_lite` | **2.390** (0.04) | 3.283 (0.08) | 3.048 (0.03) | N/A | 4.573 (0.12) | 26.421 (0.65) | **1.28×** | **0.05 s** / 62.5 s |
| `4.18` | **3.970** (0.12) | 5.500 (0.18) | 5.369 (0.07) | N/A | 7.009 (0.20) | 37.062 (0.52) | **1.35×** | **0.17 s** / cached |
| `4.22_lite` | **2.324** (0.08) | 3.140 (0.06) | 2.959 (0.09) | N/A | 4.483 (0.10) | 27.455 (0.56) | **1.27×** | **0.07 s** / 63.4 s |
| `4.25` | **2.277** (0.04) | 3.022 (0.09) | 2.707 (0.06) | N/A | 4.376 (0.32) | 31.593 (0.77) | **1.19×** | **0.08 s** / 72.3 s |
| `4.25_heavy` | **5.020** (0.20) | 7.287 (0.23) | 6.700 (0.20) | N/A | 7.346 (0.22) | 38.128 (0.58) | **1.33×** | **0.21 s** / 75.3 s |
| `4.26` | **2.274** (0.04) | 2.994 (0.08) | 2.708 (0.06) | 2.315 (0.07) | 4.398 (0.28) | 31.552 (0.81) | **1.19×** *(beats INT8)* | **0.08 s** / 74.9 s |
| `4.26_heavy` | **3.002** (0.20) | 3.720 (0.05) | 3.714 (0.31) | N/A | 6.345 (0.18) | 40.764 (0.76) | **1.24×** | **0.09 s** / 82.7 s |

*Dynamic `1080p → 720p` resize switch: NeonRIFE v3 `7.9–19.8 ms` (vs TRT `18.9–37.4 ms`; TAS requires model re-init). Telemetry (`4.26`): NeonRIFE `v3 f16` `2327 MHz / 159.0 W / 364.9 mJ/frame`, `0× enc` multi-t synth `2.057 ms`.*

### Table 1B: Colab NVIDIA L4 (`sm_89`, 24 GB, 230.6 GB/s D2D, 72W PCIe TDP, Linux) — 1080p 7-Way

| Model | **NeonRIFE v3 `f16`** (ms) | NeonRIFE v3 `f32` (ms) | TAS `0.9.0` FP16 (ms) | TAS `0.9.0` INT8 (ms) | `libaji v0.35.1` (`1× enc`, ms) | NeoRIFE v0.2 TRT (ms) | PyTorch FP16 (ms) | `f16` vs `libaji` | `f16` vs TRT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4.7` | **6.273** (0.32) | 7.041 (0.25) | N/A | N/A | 9.614 (0.35) | 9.116 (0.27) | 34.663 (0.48) | **1.53×** | **1.45×** |
| `4.8.1` | **6.242** (0.21) | 7.004 (0.25) | N/A | N/A | 9.637 (0.35) | 9.056 (0.23) | 34.607 (0.36) | **1.54×** | **1.45×** |
| `4.15_lite` | 4.410 (0.19) | 5.000 (0.12) | **4.100** (0.16) | N/A | 7.821 (0.12) | 7.975 (0.22) | 32.365 (0.34) | **1.77×** | **1.81×** |
| `4.18` | 7.630 (0.45) | 8.380 (0.18) | **7.122** (0.55) | N/A | 10.518 (0.27) | 11.950 (0.26) | 47.988 (0.40) | **1.38×** | **1.57×** |
| `4.22_lite` | 4.282 (0.09) | 4.692 (0.11) | **3.828** (0.10) | N/A | 8.012 (0.16) | 8.049 (0.27) | 35.316 (0.28) | **1.87×** | **1.88×** |
| `4.25` | 4.022 (0.18) | 4.487 (0.06) | **3.575** (0.11) | N/A | 8.336 (0.16) | 7.905 (0.19) | 39.913 (0.21) | **2.07×** | **1.97×** |
| `4.25_heavy` | 9.468 (0.65) | 10.430 (0.40) | **7.865** (0.21) | N/A | N/A | 12.042 (0.23) | 49.510 (0.44) | *libaji N/A* | **1.27×** |
| `4.26` | 4.007 (0.18) | 4.490 (0.08) | 3.591 (0.10) | **3.589** (0.10) | 7.999 (0.16) | 7.911 (0.17) | 40.037 (0.33) | **2.00×** | **1.97×** |
| `4.26_heavy` | **5.793** (0.15) | 6.150 (0.15) | 5.826 (0.22) | N/A | 10.982 (0.20) | 16.072 (0.31) | 73.213 (0.21) | **1.90×** | **2.77×** |

*L4 telemetry note: 250 ms NVML telemetry shows `NeonRIFE v3 f16` saturates L4's 72W PCIe slot TDP wall (`1026–1219 MHz` vs `f32` `1127–1241 MHz` and `PyTorch` `1276–1414 MHz`). Energy on `4.26`: **268.4 mJ/frame** vs `libaji` `569.1 mJ/frame` vs `TRT` `563.1 mJ/frame` vs `PyTorch` `2,915.4 mJ/frame` (**10.9× lower energy**). Dynamic resize switch on L4: NeonRIFE `14.9–20.0 ms` vs `libaji` `98.8–218.6 ms`.*

### Table 1C: Native 4K (`scale=0.5`) Throughput & Full 8-Scene Xiph-4K Quality (4,147 Frames)

| Model | 5070 Ti **`v3 f16`** (ms) | L4 **`v3 f16`** (ms) | L4 `TAS 0.9.0` (ms)\* | L4 `TRT v0.2` (ms) | L4 `PyTorch FP16` (ms) | Xiph-4K Full VMAF (`Neo / Torch`) | Xiph-4K Full PSNR (dB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `4.15_lite` | **2.92** | **5.55** | 8.67 | 9.21 | 139.99 | **42.95** / 42.02 | 28.43 |
| `4.18` | **4.83** | **8.84** | 14.70 | 13.39 | 192.18 | **43.18** / 41.81 | 28.40 |
| `4.22_lite` | **3.04** | **5.46** | 8.76 | 9.27 | — | **42.34** / — | 28.35 |
| `4.25` | **2.94** | **5.19** | 8.89 | 9.33 | 173.40 | **42.54** / 40.91 | 28.34 |
| `4.25_heavy` | **6.40** | **10.51** | 12.96 | 13.68 | 212.16 | **42.19** / 40.99 | 28.33 |
| `4.26` | **3.02** *(331 FPS)* | **5.22** | 8.96 | 9.26 | 178.03 | **42.34** / 41.12 | 28.31 |
| `4.26_heavy` | **3.71** | **7.07** | 13.92 | 17.50 | 240.31 | **42.73** / 41.13 | 28.40 |

*\*On L4 4K, `tas-kernels 0.9.0` reports identical latency for `scale=0.5` and `scale=1.0` (forced internal 4K downscale); NeonRIFE v3 `f16` outperforms TAS `0.9.0` by **1.23×–1.97×** across all 7 models at 4K `scale=0.5`, and beats official Practical-RIFE PyTorch FP16 by **13×–19×** with **+0.9 to +3.7 VMAF** (`TensorVMAF CUDA`, `vmaf_v1.0.16_1d5h_2160.json`).*

### Apple Silicon (M3 MacBook Air, 16 GB, Fanless) — Native Metal / MPSGraph (73 KB)

| Model & Resolution | PyTorch 2.16 MPS FP16 | MLX + Custom Metal | **NeonRIFE Native Metal (73 KB)** | Speedup vs PyTorch MPS | 2× Output FPS |
| --- | :---: | :---: | :---: | :---: | :---: |
| `4.22_lite` 720p `s=1.0` | 58.19 ms | 43.48 ms | **20.60 ms** (`synth 19.01 ms`) | **2.82×** | **97.1 fps** |
| `4.22_lite` 1080p `s=1.0` | 129.97 ms | 94.87 ms | **43.73 ms** (`synth 40.13 ms`) | **2.97×** | **45.7 fps** |
| `4.22_lite` 1080p `s=0.5` | 70.93 ms | 25.01 ms | **12.50 ms** (`synth 11.59 ms`) | **5.67×** | **160.0 fps** |
| `4.26` 1080p `s=1.0` | 133.73 ms | 93.89 ms | **41.15 ms** (`synth 37.65 ms`) | **3.25×** | **48.6 fps** |
| `4.26` 1080p `s=0.5` | 83.79 ms | — | **11.14 ms** (`synth 10.34 ms`) | **7.52×** | **179.5 fps** |
| `4.26_heavy` 1080p `s=0.5` | — | — | **15.62 ms** (`synth 13.71 ms`) | — | **128.0 fps** |

### One-Command Reproducibility

```bash
# Reproduce Table 1 (16-frame VRAM ring, 3 interleaved rounds, 250 ms NVML telemetry, SHA-256)
python benchmarks/bench_community.py --track B --models 4.7,4.8.1,4.15_lite,4.18,4.22_lite,4.25,4.25_heavy,4.26,4.26_heavy

# Locked-clock isothermal Track A (admin / sudo)
python benchmarks/bench_community.py --track A --lock-clock 2100 --video clip_1080p.mp4
```

---

## Benchmarks — Table 2: White-Box `f16`-acc Numerical Audit & 6-Category Stress Suite

To verify that default `acc_mode="fp16"` (`mma.sync.aligned.m16n8k16...f16.f16.f16.f16`) cannot silently overflow or degrade real/adversarial video, every intermediate K-loop MMA accumulator output and every Split-K FP16 partial-sum write was instrumented with a **zero-intrusion bit-exact audit fatbin (`bit_exact = True`, `max_abs_diff = 0.0`)** across 4 models × 9 stress/real scenarios (1920×1080, RTX 5070 Ti):

### Table 2A: Global Accumulator Headroom (**692.54 Billion** Audited MMA Outputs)

| Model (Production Split-K) | Audited MMA Outputs | Global Max `|acc|` | `p99.99` | Headroom (`65504 / max`) | Split-K Partial Max (`headroom`) | NaN / Inf | Worst Layer & Scenario |
|---|---:|---:|---:|---:|---:|---:|---|
| `4.26` | 157,455,507,456 | **251.25** | 17.69 | **260.7×** | 18.11 (**3,617×**) | **0 / 0** | `s5_extreme_hardcut:b3.conv0_1` |
| `4.26_heavy` | 182,016,036,864 | **399.25** | 24.90 | **164.1×** | 25.25 (**2,594×**) | **0 / 0** | `s5_extreme_hardcut:b3.conv0_1` |
| `4.25` | 157,455,507,456 | **200.75** | 14.54 | **326.3×** | 8.80 (**7,440×**) | **0 / 0** | `s5_extreme_hardcut:b3.conv0_1` |
| `4.15_lite` | 195,615,019,008 | **79.69** | 15.11 | **822.0×** | 9.13 (**7,172×**) | **0 / 0** | `s5_extreme_hardcut:b2.conv0_1` |

*Across realistic & heavy-noise scenes (`s1_slowpan_anime`, `s2_dark_gradient`, `s4a_heavy_grain_motion`, `s4b_full_white_noise`, `s7_real_vivian`), peak `|acc|` stays in **`2.63 – 25.11`** (**`2,609× – 24,898×`** headroom). CUDA Graph execution matched eager execution bit-for-bit.*

### Table 2B: 4-Way Accuracy & Temporal Stability (`4.26`, 1080p, vs Strict TF32-Off `PyTorch FP32`)

| Scenario | `Neo f16 vs Neo f32` PSNR / `<=1-LSB` / `10b Max` | `Neo f16 vs T32` (pad-matched) PSNR / `ΔtL1` | `Neo f32 vs T32` (pad-matched) PSNR / `ΔtL1` | `Torch FP16 vs T32` PSNR / `ΔtL1` |
|---|---:|---:|---:|---:|
| `s1_slowpan_anime` | **92.78 dB** / **100.000%** / 3.90 LSB | **76.67 dB** / **0.0217** | 76.75 dB / 0.0216 | 74.05 dB / 0.0333 |
| `s2_dark_gradient` | **100.10 dB** / **100.000%** / **0.43 LSB** | **95.05 dB** / **0.0026** | 94.82 dB / 0.0026 | 90.00 dB / 0.0058 |
| `s6_dense_multi_t_s1` | **94.41 dB** / **100.000%** / 2.39 LSB | **76.34 dB** / **0.0089** | 76.39 dB / 0.0088 | 76.23 dB / 0.0188 |
| `s7_real_vivian` (1080p anime) | **96.54 dB** / **100.000%** / 1.29 LSB | **84.86 dB** / **0.0095** | 85.03 dB / 0.0093 | 80.26 dB / 0.0159 |

- **Real 1080p Live Action (`IMG_3232.MOV`, 449 pairs, FFV1 + `libvmaf`)**: `Neo f16 vs Neo f32` `|ΔPSNR| ≤ 0.0003 dB`, `|ΔVMAF| ≤ 0.0017`.
- **Closer to FP32 than PyTorch FP16**: On slow-pan anime, 10-bit dark gradients, dense `t=0.1..0.9`, and real anime, `Neo f16` beats `PyTorch FP16` by **`+2.6 to +7.6 dB`** across tested models with **`1.5×–2.5×` lower temporal flicker (`ΔtL1`)** because all warp coordinates, bilinear sampling, and blending stay strictly FP32.
- **Transparent Padding & High-Frequency Notes**:
  - Official `TorchRife` pads `1080 → 1152` with 72 px bottom `zero-pad` (`pad_unit=128`), whereas NeonRIFE pads `1080 → 1088/1120` with `replicate-pad` (`mod 32/64`); full tables for **both** replicate-pad-matched and official zero-pad (full-frame + 32 px interior crop) are in [`audit_summary.md`](benchmarks/results/f16_audit/audit_summary.md).
  - On `s3_highfreq_thinlines` and `s4a_heavy_grain_motion`, `Neo f16` and `Neo f32` track within `≤ 0.02 dB` relative to `PyTorch FP32` (spatial breakdown on `4.26`: **Left 1–2 px credits `42.85 dB`**, **Center 72-spoke Siemens star `50.61 dB`**, Right periodic Nyquist checkerboard `24.45 dB` due to fused coarse `box2x2` ordering & periodic aliasing rather than `f16` accumulation).

<details>
<summary>🔍 Visual Audit Proofs (400% Crops & 16× Amplified Diff Panels — RIFE 4.26)</summary>

- **Slow-Pan Anime (`s1`, 92.78 dB, 100% ≤ 1-LSB)**: [`426_s1_slowpan_anime_crop400_panel.png`](benchmarks/results/f16_audit/visuals/426_s1_slowpan_anime_crop400_panel.png)
- **10-bit Dark Gradient (`s2`, 100.10 dB, max 0.43 10-bit LSB)**: [`426_s2_dark_gradient_crop400_panel.png`](benchmarks/results/f16_audit/visuals/426_s2_dark_gradient_crop400_panel.png)
- **High-Freq Thin Lines / Siemens Star (`s3`)**: [`426_s3_highfreq_thinlines_crop400_panel.png`](benchmarks/results/f16_audit/visuals/426_s3_highfreq_thinlines_crop400_panel.png)
- All 21 lossless PNGs are stored in [`benchmarks/results/f16_audit/visuals/`](benchmarks/results/f16_audit/visuals/).

</details>

---

## Installation

```bash
# NVIDIA GPUs (Windows / Linux, sm_80+ zero-TRT fused TC; sm_75 auto-fallback to TRT)
pip install neo-rife[cuda]

# Apple Silicon (macOS arm64 — zero extra ML deps!)
pip install neo-rife
```

### ComfyUI Custom Node

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/CyanKe/neo-rife.git
pip install -e neo-rife[cuda]
```

> **Verification Status**: The Python SDK and `neo-rife` CLI are verified end-to-end on real GPUs; the ComfyUI node (`NeoRifeVFI`) has passed unit tests and has not yet been end-to-end verified inside a live ComfyUI client.

---

## Quick Start

### Python API (with optional `acc_mode` & DRBA `t_map`)

```python
import numpy as np
from neo_rife import NeoRife

# sm_80+ automatically selects CudaFusedBackend (acc_mode="fp16", <0.2s cold start).
# Pass acc_mode="fp32" or set NEO_RIFE_ACC_MODE=fp32 for strict FP32 MMA accumulation.
with NeoRife("weights/rife426.pth", scale="auto") as rife:
    frame0 = np.zeros((1080, 1920, 3), dtype=np.uint8)
    frame1 = np.zeros((1080, 1920, 3), dtype=np.uint8)
    mid = rife.interpolate_pair(frame0, frame1, timesteps=0.5)

    # Multi-t automatically reuses cached encoder features:
    mids = rife.interpolate_pair(frame0, frame1, timesteps=[0.25, 0.5, 0.75])

    # Native per-pixel 2D float32 t_map for external 2D-anime DRBA pipelines:
    t_map = np.full((1080, 1920), 0.5, dtype=np.float32)
    mid_drba = rife.interpolate_pair(frame0, frame1, timesteps=0.5, t_map=t_map)
```

See the minimal 15-line DRBA integration example in [`examples/drba_tmap_demo.py`](examples/drba_tmap_demo.py).

### CLI

```bash
neo-rife -i input.mp4 -o output_60fps.mp4 -m rife426.pth -x 2 --scale auto
```

---

## Supported Models (All 15 Practical-RIFE 4.x Checkpoints Verified)

| Family / Models | `c_enc` | `c_feat` | Blocks / Scales | Modulo | `CudaFusedBackend` (v0.3) |
| --- | :---: | :---: | :---: | :---: | :---: |
| `4.7`, `4.8.1`, `4.9` | 0 | 8 | 4 · `(8, 4, 2, 1)` | 32 | Supported (PReLU `ResConv` FP32-acc) |
| `4.13_lite`, `4.15_lite`, `4.17_lite` | 4 | 0 | 4 · `(8, 4, 2, 1)` | 32 | Supported (`c4`) |
| `4.18`, `4.20`, `4.22` | 8 | 8 | 4 · `(8, 4, 2, 1)` | 32 | Supported (`c8`) |
| `4.22_lite`, `4.25_lite` | 4 | 8 | 4 · `(8, 4, 2, 1)` | 32 | Supported (`c4`) |
| `4.25`, `4.26` | 4 | 8 | 5 · `(16, 8, 4, 2, 1)` | 64 | Supported (`c4`) |
| `4.25_heavy`, `4.26_heavy` | 16 | 8 | 5 · `(16, 8, 4, 2, 1)` | 64 | Supported (`c16`) |

*(No third-party weights are bundled. Supply your own MIT-licensed Practical-RIFE `.pth`, `.pkl`, `.safetensors`, or `.onnx` checkpoints.)*

## Roadmap

- **v0.1.0**: Pure `cuda-python` + TensorRT FP16 + CUDA Graph backend (`sm_75`–`sm_120`), Python SDK, CLI, ComfyUI node.
- **v0.2.0**: Native Apple Silicon Metal + MPSGraph backend (73 KB `arm64` dylib, zero MLX/PyTorch/Xcode) & per-pixel `t_map`.
- **v0.3.0 (`857eac1`)**: Zero-TRT universal 5-primitive Tensor Core `CudaFusedBackend` (all 15 RIFE 4.x models, `<0.2 s` cold start, `692.5B` MMA white-box audit).
- **Upcoming (v0.4)**: Multi-architecture Micro-Autotuner & expanded cross-GPU verification across Colab `L4 / A100 / H100 / RTX PRO 6000 (G4)`.

## License

MIT License — see [LICENSE](LICENSE). Includes upstream Practical-RIFE MIT attribution.
