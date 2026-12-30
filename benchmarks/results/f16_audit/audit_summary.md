# NeoRIFE CudaFusedBackend (HEAD 857eac1) — White-Box FP16-Accumulate Safety & 6-Category Adversarial Audit

- **GPU**: NVIDIA GeForce RTX 5070 Ti Laptop GPU (`sm_120`, 46 SMs)
- **Zero-Intrusion Instrumentation Verification**: `bit_exact=True`, `max_abs_diff=0.0` (audit fatbin is bit-for-bit identical to production)
- **PyTorch Reference**: PyTorch `2.8.0.dev20250503+cu128` with `allow_tf32_matmul=False`, `allow_tf32_cudnn=False` (strict 23-bit IEEE-754 FP32)
- **Padding Note**: Official `TorchRife` pads `1080 -> 1152` with **72px bottom zero-pad** (`pad_unit=128`), while `CudaFusedBackend` pads `1080 -> 1088` with **8px bottom replicate-pad** (`modulo=64/32`). Both **official zero-pad** (full-frame + 32px interior crop) AND **pad-matched replicate-pad** metrics are reported below.

## Part 1: Zero-Intrusion White-Box `f16`-acc Accumulator Headroom Audit

Every intermediate `mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16` accumulator output (inside the K-loop, before later K-tile cancellation) and every `tc_resconv_wide32_f16_splitk` FP16 partial-sum write was audited across all 6 adversarial categories (plus real 1080p clip `vivian_1080p60_240f.mp4`).

### 1A. Global & Split-K Summary Across Models

| Model / Mode | Audited MMA Outputs | Max `|acc|` | `p99.9` | `p99.99` | Headroom (`65504 / max`) | Split-K Partial Max (`headroom`) | NaN/Inf (MMA / SK / Out) | Worst Layer & Scenario |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `4.26_fullk` | 157,455,507,456 | **250.75** | 9.61 | 17.70 | **261.2x** | — | 0 / 0 / 0 | `s5_extreme_hardcut:b3.conv0_1(32->64)` |
| `4.26_splitk` | 157,455,507,456 | **251.25** | 9.61 | 17.69 | **260.7x** | 18.11 (3,617x) | 0 / 0 / 0 | `s5_extreme_hardcut:b3.conv0_1(32->64)` |
| `4.26_splitk` (CUDA Graph verify) | 157,455,507,456 | **251.25** | 9.61 | 17.69 | **260.7x** | 18.11 (3,617x) | 0 / 0 / 0 | verified exact match |
| `4.26_heavy_fullk` | 182,016,036,864 | **399.25** | 11.60 | 24.90 | **164.1x** | — | 0 / 0 / 0 | `s5_extreme_hardcut:b3.conv0_1(32->64)` |
| `4.26_heavy_splitk` | 182,016,036,864 | **399.25** | 11.60 | 24.90 | **164.1x** | 25.25 (2,594x) | 0 / 0 / 0 | `s5_extreme_hardcut:b3.conv0_1(32->64)` |
| `4.26_heavy_splitk` (CUDA Graph verify) | 182,016,036,864 | **399.25** | 11.60 | 24.90 | **164.1x** | 25.25 (2,594x) | 0 / 0 / 0 | verified exact match |
| `4.25_splitk` | 157,455,507,456 | **200.75** | 8.42 | 14.54 | **326.3x** | 8.80 (7,440x) | 0 / 0 / 0 | `s5_extreme_hardcut:b3.conv0_1(32->64)` |
| `4.25_splitk` (CUDA Graph verify) | 157,455,507,456 | **200.75** | 8.42 | 14.54 | **326.3x** | 8.80 (7,440x) | 0 / 0 / 0 | verified exact match |
| `4.15_lite_splitk` | 195,615,019,008 | **79.69** | 5.53 | 15.11 | **822.0x** | 9.13 (7,172x) | 0 / 0 / 0 | `s5_extreme_hardcut:b2.conv0_1(32->64)` |
| `4.15_lite_splitk` (CUDA Graph verify) | 195,615,019,008 | **79.69** | 5.53 | 15.11 | **822.0x** | 9.13 (7,172x) | 0 / 0 / 0 | verified exact match |

### 1B. Per-Operator-Family Breakdown — RIFE 4.26 (Production Split-K)

| Operator Family | Launches | Total MMA Outputs | Max `|acc|` | `p99.9` | `p99.99` | Headroom | NaN/Inf | Worst Case |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Conv3x3_s2` | 318 | 6,111,461,376 | **251.250** | 7.476 | 21.065 | **260.7x** | 0 | `s5_extreme_hardcut:b3.conv0_1(32->64)` |
| `EncD2S2` | 46 | 3,459,317,760 | **6.227** | 2.941 | 4.478 | **10,520.1x** | 0 | `s3_highfreq_thinlines:enc.cnn3_d2s2(c_enc=4)` |
| `Encode_Conv3x3_s1` | 92 | 6,918,635,520 | **9.789** | 4.560 | 6.641 | **6,691.6x** | 0 | `s3_highfreq_thinlines:enc.cnn2(C=16)` |
| `FusedWarpConv0` | 212 | 13,983,289,344 | **70.562** | 10.403 | 17.129 | **928.3x** | 0 | `s5_extreme_hardcut:b3.warp_conv0(C_out=32)` |
| `LastConvD2S4` | 265 | 30,512,369,664 | **57.031** | 14.144 | 22.816 | **1,148.6x** | 0 | `s6_dense_multi_t_s3:b4.lastconv(32->5)` |
| `ResConv_ConvS1` | 1,272 | 82,903,302,144 | **46.469** | 3.503 | 7.949 | **1,409.6x** | 0 | `s5_extreme_hardcut:b3.cb0(C=64)` |
| `ResConv_SplitK` | 848 | 13,567,131,648 | **18.109** | 1.005 | 1.987 | **3,617.1x** | 0 | `s6_dense_multi_t_s3:b1.cb2(C=128)` |
| `Split-K Partial Writes (ws_u32)` | 848 | 345,984,000 | **18.109** | 1.609 | 3.052 | **3,617.1x** | 0 | `s6_dense_multi_t_s3:b1.cb2(C=128)` |

### 1B. Per-Operator-Family Breakdown — RIFE 4.26_heavy (Production Split-K)

| Operator Family | Launches | Total MMA Outputs | Max `|acc|` | `p99.9` | `p99.99` | Headroom | NaN/Inf | Worst Case |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Conv3x3_s2` | 318 | 6,310,748,160 | **399.250** | 10.156 | 52.629 | **164.1x** | 0 | `s5_extreme_hardcut:b3.conv0_1(32->64)` |
| `EncD2S2` | 46 | 13,837,271,040 | **5.477** | 2.373 | 4.212 | **11,960.8x** | 0 | `s3_highfreq_thinlines:enc.cnn3_d2s2(c_enc=16)` |
| `Encode_Conv3x3_s1` | 92 | 6,918,635,520 | **8.367** | 2.546 | 3.875 | **7,828.7x** | 0 | `s3_highfreq_thinlines:enc.cnn2(C=16)` |
| `FusedWarpConv0` | 212 | 27,966,578,688 | **199.000** | 20.885 | 33.071 | **329.2x** | 0 | `s5_extreme_hardcut:b3.warp_conv0(C_out=32)` |
| `LastConvD2S4` | 265 | 30,512,369,664 | **61.906** | 13.037 | 21.781 | **1,058.1x** | 0 | `s3_highfreq_thinlines:b3.lastconv(64->13)` |
| `ResConv_ConvS1` | 1,272 | 82,903,302,144 | **70.938** | 4.622 | 12.690 | **923.4x** | 0 | `s5_extreme_hardcut:b3.cb0(C=64)` |
| `ResConv_SplitK` | 848 | 13,567,131,648 | **25.562** | 1.796 | 3.569 | **2,562.5x** | 0 | `s3_highfreq_thinlines:b1.cb6(C=128)` |
| `Split-K Partial Writes (ws_u32)` | 848 | 345,984,000 | **25.250** | 2.473 | 4.673 | **2,594.2x** | 0 | `s3_highfreq_thinlines:b1.cb6(C=128)` |

### 1C. Top-8 Highest-Magnitude Layers (4.26 & 4.26_heavy, Production Split-K)

| Model | Layer | Kernel | Max `|acc|` | `p99.9` | `p99.99` | Headroom | Worst Scenario |
|---|---|---|---:|---:|---:|---:|---|
| 4.26 | `b3.conv0_1(32->64)` | `tc_conv3x3_s2_32to64_f16` | **251.25** | 11.47 | 35.29 | **260.7x** | `s5_extreme_hardcut` |
| 4.26 | `b3.warp_conv0(C_out=32)` | `tc_fused_warp_conv0_c4_f16_box_nt2` | **70.56** | 10.87 | 29.32 | **928.3x** | `s5_extreme_hardcut` |
| 4.26 | `b4.lastconv(32->5)` | `tc_lastconv_32to5_d2s4_f16` | **57.03** | 18.67 | 25.12 | **1,148.6x** | `s6_dense_multi_t_s3` |
| 4.26 | `b0.lastconv(192->13)` | `tc_lastconv_d2s4_general_f16` | **55.59** | 10.25 | 30.35 | **1,178.3x** | `s6_dense_multi_t_s3` |
| 4.26 | `b3.cb0(C=64)` | `tc_resconv_64_f16` | **46.47** | 7.87 | 17.18 | **1,409.6x** | `s5_extreme_hardcut` |
| 4.26 | `b3.lastconv(64->13)` | `tc_lastconv_d2s4_general_f16` | **42.50** | 9.00 | 12.56 | **1,541.3x** | `s6_dense_multi_t_s3` |
| 4.26 | `b3.cb1(C=64)` | `tc_resconv_64_f16` | **34.12** | 3.33 | 5.63 | **1,919.5x** | `s5_extreme_hardcut` |
| 4.26 | `b4.warp_conv0(C_out=16)` | `tc_fused_warp_conv0_c4_f16_nobox_nt1` | **27.69** | 10.77 | 13.34 | **2,365.8x** | `s6_dense_multi_t_s3` |
| 4.26_heavy | `b3.conv0_1(32->64)` | `tc_conv3x3_s2_32to64_f16` | **399.25** | 23.47 | 92.02 | **164.1x** | `s5_extreme_hardcut` |
| 4.26_heavy | `b3.warp_conv0(C_out=32)` | `tc_fused_warp_conv0_c16_f16_box_nt2` | **199.00** | 16.46 | 28.67 | **329.2x** | `s5_extreme_hardcut` |
| 4.26_heavy | `b1.conv0_1(64->128)` | `tc_conv3x3_s2_general_f16` | **93.00** | 7.96 | 12.94 | **704.3x** | `s3_highfreq_thinlines` |
| 4.26_heavy | `b3.cb0(C=64)` | `tc_resconv_64_f16` | **70.94** | 10.94 | 31.08 | **923.4x** | `s5_extreme_hardcut` |
| 4.26_heavy | `b3.lastconv(64->13)` | `tc_lastconv_d2s4_general_f16` | **61.91** | 10.58 | 19.76 | **1,058.1x** | `s3_highfreq_thinlines` |
| 4.26_heavy | `b4.lastconv(32->5)` | `tc_lastconv_32to5_d2s4_f16` | **60.66** | 15.52 | 25.35 | **1,079.9x** | `s3_highfreq_thinlines` |
| 4.26_heavy | `b4.warp_conv0(C_out=16)` | `tc_fused_warp_conv0_c16_f16_nobox_nt1` | **55.97** | 23.56 | 33.37 | **1,170.4x** | `s6_dense_multi_t_s3` |
| 4.26_heavy | `b3.cb1(C=64)` | `tc_resconv_64_f16` | **47.56** | 6.93 | 24.14 | **1,377.2x** | `s5_extreme_hardcut` |

### 1D. Per-Scenario Worst-Case `max(|acc|)` & Headroom (Production Split-K)

| Scenario | 4.26 Max (`headroom`) | 4.26_heavy Max (`headroom`) | 4.25 Max (`headroom`) | 4.15_lite Max (`headroom`) |
|---|---:|---:|---:|---:|
| `s1_slowpan_anime` | 11.35 (5,770x) | 13.82 (4,740x) | 11.01 (5,951x) | 12.77 (5,128x) |
| `s2_dark_gradient` | 4.90 (13,362x) | 6.42 (10,200x) | 4.32 (15,176x) | 2.63 (24,898x) |
| `s3_highfreq_thinlines` | 48.38 (1,354x) | 202.25 (324x) | 44.44 (1,474x) | 44.59 (1,469x) |
| `s4a_heavy_grain_motion` | 20.09 (3,260x) | 13.73 (4,772x) | 21.36 (3,067x) | 14.59 (4,488x) |
| `s4b_full_white_noise` | 25.03 (2,617x) | 25.11 (2,609x) | 23.92 (2,738x) | 23.23 (2,819x) |
| `s5_extreme_hardcut` | 251.25 (261x) | 399.25 (164x) | 200.75 (326x) | 79.69 (822x) |
| `s6_dense_multi_t_s1` | 44.78 (1,463x) | 32.75 (2,000x) | 41.94 (1,562x) | 14.20 (4,612x) |
| `s6_dense_multi_t_s3` | 86.44 (758x) | 55.97 (1,170x) | 53.34 (1,228x) | 45.09 (1,453x) |
| `s7_real_vivian` | 12.04 (5,441x) | 14.15 (4,630x) | 11.57 (5,661x) | 19.59 (3,343x) |

## Part 3: 4-Way Accuracy & Temporal Stability Audit (1920x1080)

### 3A. Model `4.26` — Core Comparison: `NeoRIFE f16 vs NeoRIFE f32` (Pure MMA-Accumulation Delta)

| Scenario | PSNR (dB) | SSIM | f32 MAE | Max 8b LSB (f32 / q) | p99.99 8b LSB | 0-LSB % | <=1-LSB % | Max 10b LSB (f32) | p99.99 10b LSB | `ΔtL1` (8b LSB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s1_slowpan_anime` | **92.78** | 1.0000000 | 0.0000023 | 0.97 / 1 | 0.242 | 99.94% | 100.000% | 3.90 | 0.972 | 0.00058 |
| `s2_dark_gradient` | **100.10** | 1.0000000 | 0.0000041 | 0.11 / 1 | 0.061 | 99.90% | 100.000% | 0.43 | 0.246 | 0.00103 |
| `s3_highfreq_thinlines` | **29.12** | 0.9910275 | 0.0080490 | 255.00 / 255 | 238.440 | 73.05% | 82.966% | 1023.00 | 956.565 | 2.05249 |
| `s4a_heavy_grain_motion` | **37.68** | 0.9799926 | 0.0040147 | 118.67 / 119 | 59.651 | 64.40% | 87.100% | 476.06 | 239.305 | 0.93795 |
| `s4b_full_white_noise` | **26.69** | 0.7671254 | 0.0735389 | 246.67 / 247 | 228.526 | 40.94% | 53.343% | 989.57 | 916.794 | 15.58706 |
| `s5_extreme_hardcut` | **54.32** | 0.9997506 | 0.0005537 | 215.78 / 216 | 63.368 | 89.54% | 98.646% | 865.66 | 254.216 | 0.14120 |
| `s6_dense_multi_t_s1` | **94.41** | 1.0000000 | 0.0000021 | 0.60 / 1 | 0.207 | 99.95% | 100.000% | 2.39 | 0.833 | 0.00074 |
| `s6_dense_multi_t_s3` | **35.52** | 0.9977106 | 0.0034680 | 255.00 / 255 | 235.514 | 82.00% | 91.400% | 1023.00 | 944.826 | 1.31291 |
| `s7_real_vivian` | **96.54** | 0.9999999 | 0.0000073 | 0.32 / 1 | 0.054 | 99.74% | 100.000% | 1.29 | 0.217 | 0.00187 |

### 3B. Model `4.26` — 4-Way vs PyTorch FP32 (Pad-Matched Replicate-Pad, Full-Frame)

| Scenario | `Neo f16 vs T32` PSNR / SSIM / `ΔtL1(8b)` / `<=1LSB` | `Neo f32 vs T32` PSNR / SSIM / `ΔtL1(8b)` / `<=1LSB` | `Torch FP16 vs T32` PSNR / SSIM / `ΔtL1(8b)` / `<=1LSB` |
|---|---|---|---|
| `s1_slowpan_anime` | 76.67 dB / 0.999988 / 0.0217 / 99.99% | 76.75 dB / 0.999988 / 0.0216 / 99.99% | 74.05 dB / 0.999962 / 0.0333 / 100.00% |
| `s2_dark_gradient` | 95.05 dB / 1.000000 / 0.0026 / 100.00% | 94.82 dB / 1.000000 / 0.0026 / 100.00% | 90.00 dB / 0.999999 / 0.0058 / 100.00% |
| `s3_highfreq_thinlines` | 15.68 dB / 0.860145 / 15.9881 / 61.86% | 15.66 dB / 0.859970 / 16.0242 / 61.89% | 34.30 dB / 0.997552 / 1.1683 / 86.63% |
| `s4a_heavy_grain_motion` | 23.62 dB / 0.545519 / 8.5100 / 27.58% | 23.64 dB / 0.547101 / 8.4881 / 27.66% | 39.96 dB / 0.988220 / 0.6901 / 90.46% |
| `s4b_full_white_noise` | 11.49 dB / 0.487146 / 34.2639 / 14.87% | 11.46 dB / 0.480466 / 34.5371 / 14.79% | 27.90 dB / 0.929851 / 6.8697 / 60.82% |
| `s5_extreme_hardcut` | 41.09 dB / 0.997740 / 0.5625 / 89.44% | 40.97 dB / 0.997693 / 0.5687 / 89.43% | 53.95 dB / 0.999687 / 0.1798 / 97.92% |
| `s6_dense_multi_t_s1` | 76.34 dB / 0.999987 / 0.0089 / 99.99% | 76.39 dB / 0.999987 / 0.0088 / 100.00% | 76.23 dB / 0.999976 / 0.0188 / 100.00% |
| `s6_dense_multi_t_s3` | 19.00 dB / 0.937619 / 10.4865 / 71.31% | 18.96 dB / 0.937473 / 10.4885 / 71.33% | 37.49 dB / 0.998528 / 1.0731 / 92.07% |
| `s7_real_vivian` | 84.86 dB / 0.999999 / 0.0095 / 100.00% | 85.03 dB / 0.999999 / 0.0093 / 100.00% | 80.26 dB / 0.999993 / 0.0159 / 100.00% |

### 3C. Model `4.26` — vs Official Zero-Pad PyTorch FP32 (`pad_unit=128`): Full-Frame vs 32px Interior Crop

| Scenario | `Neo f16 vs T32(off)` Full / Int32 PSNR | `Neo f32 vs T32(off)` Full / Int32 PSNR | `Torch FP16 vs T32(off)` Full / Int32 PSNR | Pure Pad Delta (`T32 rep vs off`) Full / Int32 PSNR |
|---|---:|---:|---:|---:|
| `s1_slowpan_anime` | 72.92 / 74.59 dB | 72.97 / 74.66 dB | 74.03 / 74.00 dB | 75.12 / 78.41 dB |
| `s2_dark_gradient` | 80.61 / 80.28 dB | 80.62 / 80.30 dB | 89.63 / 89.45 dB | 80.73 / 80.40 dB |
| `s3_highfreq_thinlines` | 13.79 / 14.03 dB | 13.81 / 14.05 dB | 35.45 / 35.41 dB | 16.96 / 17.64 dB |
| `s4a_heavy_grain_motion` | 22.96 / 23.05 dB | 22.96 / 23.04 dB | 39.33 / 39.42 dB | 27.15 / 27.47 dB |
| `s4b_full_white_noise` | 11.20 / 11.06 dB | 11.22 / 11.07 dB | 27.94 / 27.75 dB | 16.87 / 16.93 dB |
| `s5_extreme_hardcut` | 32.01 / 32.48 dB | 32.06 / 32.54 dB | 52.66 / 52.74 dB | 42.17 / 42.60 dB |
| `s6_dense_multi_t_s1` | 71.70 / 72.86 dB | 71.75 / 72.92 dB | 76.29 / 76.29 dB | 73.41 / 75.50 dB |
| `s6_dense_multi_t_s3` | 17.64 / 17.81 dB | 17.62 / 17.79 dB | 37.41 / 37.35 dB | 22.82 / 23.81 dB |
| `s7_real_vivian` | 77.68 / 80.92 dB | 77.71 / 80.98 dB | 80.26 / 80.19 dB | 78.60 / 83.21 dB |

### 3A. Model `4.26_heavy` — Core Comparison: `NeoRIFE f16 vs NeoRIFE f32` (Pure MMA-Accumulation Delta)

| Scenario | PSNR (dB) | SSIM | f32 MAE | Max 8b LSB (f32 / q) | p99.99 8b LSB | 0-LSB % | <=1-LSB % | Max 10b LSB (f32) | p99.99 10b LSB | `ΔtL1` (8b LSB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s1_slowpan_anime` | **94.24** | 1.0000000 | 0.0000019 | 2.63 / 3 | 0.210 | 99.95% | 100.000% | 10.55 | 0.842 | 0.00048 |
| `s2_dark_gradient` | **111.79** | 1.0000000 | 0.0000011 | 0.03 / 1 | 0.011 | 99.97% | 100.000% | 0.12 | 0.046 | 0.00028 |
| `s3_highfreq_thinlines` | **30.49** | 0.9896596 | 0.0092528 | 255.00 / 255 | 255.000 | 77.13% | 85.013% | 1023.00 | 1023.000 | 2.35918 |
| `s4a_heavy_grain_motion` | **48.46** | 0.9978275 | 0.0010846 | 84.12 / 84 | 26.867 | 82.27% | 96.462% | 337.45 | 107.784 | 0.26908 |
| `s4b_full_white_noise` | **28.85** | 0.9874362 | 0.0101238 | 254.99 / 255 | 199.890 | 47.10% | 77.264% | 1022.98 | 801.912 | 2.40275 |
| `s5_extreme_hardcut` | **48.52** | 0.9986935 | 0.0008517 | 255.00 / 255 | 204.927 | 88.82% | 97.842% | 1023.00 | 822.120 | 0.21717 |
| `s6_dense_multi_t_s1` | **95.82** | 1.0000000 | 0.0000017 | 0.83 / 1 | 0.204 | 99.96% | 100.000% | 3.35 | 0.817 | 0.00058 |
| `s6_dense_multi_t_s3` | **38.78** | 0.9989234 | 0.0024747 | 238.75 / 239 | 125.850 | 84.05% | 92.425% | 957.81 | 504.879 | 0.91277 |
| `s7_real_vivian` | **96.42** | 0.9999999 | 0.0000066 | 0.83 / 1 | 0.081 | 99.75% | 100.000% | 3.35 | 0.327 | 0.00169 |

### 3B. Model `4.26_heavy` — 4-Way vs PyTorch FP32 (Pad-Matched Replicate-Pad, Full-Frame)

| Scenario | `Neo f16 vs T32` PSNR / SSIM / `ΔtL1(8b)` / `<=1LSB` | `Neo f32 vs T32` PSNR / SSIM / `ΔtL1(8b)` / `<=1LSB` | `Torch FP16 vs T32` PSNR / SSIM / `ΔtL1(8b)` / `<=1LSB` |
|---|---|---|---|
| `s1_slowpan_anime` | 78.25 dB / 0.999989 / 0.0207 / 100.00% | 78.35 dB / 0.999989 / 0.0206 / 100.00% | 75.09 dB / 0.999971 / 0.0297 / 100.00% |
| `s2_dark_gradient` | 90.64 dB / 1.000000 / 0.0041 / 100.00% | 90.73 dB / 1.000000 / 0.0041 / 100.00% | 91.00 dB / 0.999999 / 0.0051 / 100.00% |
| `s3_highfreq_thinlines` | 21.93 dB / 0.951327 / 6.8375 / 72.33% | 22.03 dB / 0.952199 / 6.7085 / 72.36% | 39.80 dB / 0.998977 / 0.6880 / 91.22% |
| `s4a_heavy_grain_motion` | 30.31 dB / 0.876205 / 3.1155 / 60.26% | 30.32 dB / 0.876435 / 3.1114 / 60.32% | 45.98 dB / 0.996155 / 0.3666 / 95.04% |
| `s4b_full_white_noise` | 12.82 dB / 0.737364 / 23.4896 / 18.77% | 12.90 dB / 0.741625 / 23.1817 / 18.97% | 31.73 dB / 0.993268 / 1.8706 / 80.62% |
| `s5_extreme_hardcut` | 39.57 dB / 0.996000 / 0.9477 / 85.15% | 39.61 dB / 0.995845 / 0.9473 / 85.22% | 51.14 dB / 0.999068 / 0.3208 / 94.43% |
| `s6_dense_multi_t_s1` | 77.29 dB / 0.999987 / 0.0084 / 100.00% | 77.34 dB / 0.999987 / 0.0084 / 100.00% | 75.90 dB / 0.999974 / 0.0206 / 100.00% |
| `s6_dense_multi_t_s3` | 27.82 dB / 0.988415 / 3.7952 / 79.42% | 27.92 dB / 0.988882 / 3.7301 / 79.44% | 45.98 dB / 0.999813 / 0.3952 / 95.95% |
| `s7_real_vivian` | 84.91 dB / 0.999999 / 0.0093 / 100.00% | 85.14 dB / 0.999999 / 0.0090 / 100.00% | 80.55 dB / 0.999994 / 0.0153 / 100.00% |

### 3C. Model `4.26_heavy` — vs Official Zero-Pad PyTorch FP32 (`pad_unit=128`): Full-Frame vs 32px Interior Crop

| Scenario | `Neo f16 vs T32(off)` Full / Int32 PSNR | `Neo f32 vs T32(off)` Full / Int32 PSNR | `Torch FP16 vs T32(off)` Full / Int32 PSNR | Pure Pad Delta (`T32 rep vs off`) Full / Int32 PSNR |
|---|---:|---:|---:|---:|
| `s1_slowpan_anime` | 71.05 / 75.79 dB | 71.07 / 75.86 dB | 75.07 / 75.02 dB | 71.93 / 79.52 dB |
| `s2_dark_gradient` | 88.50 / 88.37 dB | 88.57 / 88.45 dB | 91.01 / 90.86 dB | 93.89 / 94.05 dB |
| `s3_highfreq_thinlines` | 16.43 / 16.78 dB | 16.46 / 16.81 dB | 39.36 / 39.44 dB | 17.67 / 18.20 dB |
| `s4a_heavy_grain_motion` | 26.93 / 27.20 dB | 26.93 / 27.20 dB | 46.03 / 46.28 dB | 28.60 / 28.92 dB |
| `s4b_full_white_noise` | 10.41 / 10.49 dB | 10.45 / 10.53 dB | 31.41 / 31.35 dB | 12.02 / 12.13 dB |
| `s5_extreme_hardcut` | 30.05 / 30.75 dB | 30.36 / 31.07 dB | 51.39 / 51.16 dB | 38.10 / 38.72 dB |
| `s6_dense_multi_t_s1` | 72.34 / 75.22 dB | 72.34 / 75.24 dB | 75.89 / 75.88 dB | 74.09 / 79.56 dB |
| `s6_dense_multi_t_s3` | 19.76 / 20.42 dB | 19.73 / 20.38 dB | 46.00 / 46.33 dB | 20.08 / 20.79 dB |
| `s7_real_vivian` | 78.33 / 81.31 dB | 78.37 / 81.39 dB | 80.55 / 80.49 dB | 79.40 / 83.73 dB |

### 3A. Model `4.25` — Core Comparison: `NeoRIFE f16 vs NeoRIFE f32` (Pure MMA-Accumulation Delta)

| Scenario | PSNR (dB) | SSIM | f32 MAE | Max 8b LSB (f32 / q) | p99.99 8b LSB | 0-LSB % | <=1-LSB % | Max 10b LSB (f32) | p99.99 10b LSB | `ΔtL1` (8b LSB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s1_slowpan_anime` | **92.38** | 1.0000000 | 0.0000021 | 2.76 / 3 | 0.255 | 99.95% | 100.000% | 11.08 | 1.021 | 0.00053 |
| `s2_dark_gradient` | **115.20** | 1.0000000 | 0.0000008 | 0.02 / 1 | 0.010 | 99.98% | 100.000% | 0.07 | 0.041 | 0.00022 |
| `s3_highfreq_thinlines` | **33.08** | 0.9977888 | 0.0041358 | 255.00 / 255 | 206.589 | 78.85% | 88.902% | 1023.00 | 828.785 | 1.05460 |
| `s4b_full_white_noise` | **33.32** | 0.8065179 | 0.0638611 | 247.80 / 247 | 226.198 | 44.37% | 55.553% | 994.10 | 907.452 | 13.67320 |
| `s7_real_vivian` | **97.24** | 0.9999999 | 0.0000068 | 0.19 / 1 | 0.050 | 99.77% | 100.000% | 0.78 | 0.201 | 0.00173 |

### 3B. Model `4.25` — 4-Way vs PyTorch FP32 (Pad-Matched Replicate-Pad, Full-Frame)

| Scenario | `Neo f16 vs T32` PSNR / SSIM / `ΔtL1(8b)` / `<=1LSB` | `Neo f32 vs T32` PSNR / SSIM / `ΔtL1(8b)` / `<=1LSB` | `Torch FP16 vs T32` PSNR / SSIM / `ΔtL1(8b)` / `<=1LSB` |
|---|---|---|---|
| `s1_slowpan_anime` | 76.82 dB / 0.999988 / 0.0219 / 100.00% | 76.86 dB / 0.999988 / 0.0218 / 100.00% | 74.24 dB / 0.999964 / 0.0327 / 100.00% |
| `s2_dark_gradient` | 97.39 dB / 1.000000 / 0.0025 / 100.00% | 97.47 dB / 1.000000 / 0.0025 / 100.00% | 90.81 dB / 0.999999 / 0.0052 / 100.00% |
| `s3_highfreq_thinlines` | 18.77 dB / 0.942668 / 8.8754 / 68.28% | 18.84 dB / 0.943458 / 8.7322 / 68.44% | 41.00 dB / 0.999569 / 0.4681 / 93.33% |
| `s4b_full_white_noise` | 19.01 dB / 0.560138 / 26.0588 / 30.45% | 19.01 dB / 0.559503 / 26.0869 / 30.47% | 33.22 dB / 0.947346 / 5.6046 / 64.67% |
| `s7_real_vivian` | 84.90 dB / 0.999999 / 0.0095 / 100.00% | 85.08 dB / 0.999999 / 0.0093 / 100.00% | 80.34 dB / 0.999993 / 0.0155 / 100.00% |

### 3C. Model `4.25` — vs Official Zero-Pad PyTorch FP32 (`pad_unit=128`): Full-Frame vs 32px Interior Crop

| Scenario | `Neo f16 vs T32(off)` Full / Int32 PSNR | `Neo f32 vs T32(off)` Full / Int32 PSNR | `Torch FP16 vs T32(off)` Full / Int32 PSNR | Pure Pad Delta (`T32 rep vs off`) Full / Int32 PSNR |
|---|---:|---:|---:|---:|
| `s1_slowpan_anime` | 72.96 / 74.66 dB | 72.97 / 74.68 dB | 74.20 / 74.18 dB | 75.30 / 79.19 dB |
| `s2_dark_gradient` | 91.32 / 91.44 dB | 91.31 / 91.42 dB | 90.81 / 90.66 dB | 92.43 / 92.61 dB |
| `s3_highfreq_thinlines` | 14.31 / 14.72 dB | 14.36 / 14.78 dB | 41.22 / 41.08 dB | 15.74 / 16.39 dB |
| `s4b_full_white_noise` | 18.02 / 18.52 dB | 18.03 / 18.53 dB | 32.70 / 32.54 dB | 21.50 / 24.02 dB |
| `s7_real_vivian` | 77.94 / 82.59 dB | 77.97 / 82.68 dB | 80.34 / 80.28 dB | 78.95 / 86.64 dB |

### 3A. Model `4.15_lite` — Core Comparison: `NeoRIFE f16 vs NeoRIFE f32` (Pure MMA-Accumulation Delta)

| Scenario | PSNR (dB) | SSIM | f32 MAE | Max 8b LSB (f32 / q) | p99.99 8b LSB | 0-LSB % | <=1-LSB % | Max 10b LSB (f32) | p99.99 10b LSB | `ΔtL1` (8b LSB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s1_slowpan_anime` | **92.07** | 1.0000000 | 0.0000024 | 1.23 / 1 | 0.305 | 99.94% | 100.000% | 4.92 | 1.226 | 0.00062 |
| `s2_dark_gradient` | **117.02** | 1.0000000 | 0.0000008 | 0.01 / 1 | 0.004 | 99.98% | 100.000% | 0.03 | 0.015 | 0.00020 |
| `s3_highfreq_thinlines` | **32.80** | 0.9752403 | 0.0129143 | 255.00 / 255 | 254.999 | 78.62% | 89.177% | 1023.00 | 1022.996 | 3.29306 |
| `s4b_full_white_noise` | **24.68** | 0.9145548 | 0.0395975 | 228.94 / 229 | 168.181 | 10.05% | 24.709% | 918.43 | 674.701 | 9.50290 |
| `s7_real_vivian` | **89.22** | 0.9999990 | 0.0000103 | 1.83 / 2 | 0.357 | 99.68% | 100.000% | 7.34 | 1.432 | 0.00262 |

### 3B. Model `4.15_lite` — 4-Way vs PyTorch FP32 (Pad-Matched Replicate-Pad, Full-Frame)

| Scenario | `Neo f16 vs T32` PSNR / SSIM / `ΔtL1(8b)` / `<=1LSB` | `Neo f32 vs T32` PSNR / SSIM / `ΔtL1(8b)` / `<=1LSB` | `Torch FP16 vs T32` PSNR / SSIM / `ΔtL1(8b)` / `<=1LSB` |
|---|---|---|---|
| `s1_slowpan_anime` | 78.91 dB / 0.999989 / 0.0204 / 100.00% | 79.06 dB / 0.999989 / 0.0203 / 100.00% | 73.94 dB / 0.999961 / 0.0340 / 100.00% |
| `s2_dark_gradient` | 97.98 dB / 1.000000 / 0.0024 / 100.00% | 98.02 dB / 1.000000 / 0.0024 / 100.00% | 90.34 dB / 0.999999 / 0.0056 / 100.00% |
| `s3_highfreq_thinlines` | 19.58 dB / 0.918709 / 10.4317 / 74.13% | 19.56 dB / 0.918339 / 10.4515 / 74.24% | 38.08 dB / 0.996027 / 1.0168 / 93.36% |
| `s4b_full_white_noise` | 10.97 dB / 0.265603 / 49.5053 / 2.58% | 10.97 dB / 0.265173 / 49.5208 / 2.57% | 29.53 dB / 0.972117 / 5.1052 / 40.89% |
| `s7_real_vivian` | 82.78 dB / 0.999997 / 0.0102 / 100.00% | 83.98 dB / 0.999998 / 0.0095 / 100.00% | 79.56 dB / 0.999992 / 0.0167 / 100.00% |

### 3C. Model `4.15_lite` — vs Official Zero-Pad PyTorch FP32 (`pad_unit=128`): Full-Frame vs 32px Interior Crop

| Scenario | `Neo f16 vs T32(off)` Full / Int32 PSNR | `Neo f32 vs T32(off)` Full / Int32 PSNR | `Torch FP16 vs T32(off)` Full / Int32 PSNR | Pure Pad Delta (`T32 rep vs off`) Full / Int32 PSNR |
|---|---:|---:|---:|---:|
| `s1_slowpan_anime` | 75.42 / 77.20 dB | 75.51 / 77.33 dB | 73.94 / 73.93 dB | 78.12 / 82.62 dB |
| `s2_dark_gradient` | 97.31 / 97.77 dB | 97.34 / 97.81 dB | 90.34 / 90.21 dB | 105.71 / 113.56 dB |
| `s3_highfreq_thinlines` | 18.98 / 19.81 dB | 18.97 / 19.80 dB | 39.78 / 40.18 dB | 25.58 / 27.97 dB |
| `s4b_full_white_noise` | 10.75 / 10.80 dB | 10.75 / 10.80 dB | 29.44 / 29.33 dB | 16.38 / 16.79 dB |
| `s7_real_vivian` | 74.89 / 79.63 dB | 75.06 / 80.21 dB | 79.55 / 79.46 dB | 75.66 / 82.80 dB |

## Part 4: Visual Proof Artifacts (RIFE 4.26)

| Scenario | Worst Pixel `(y, x)` | Worst `|f16 - f32|` (8b LSB) | Crop Box `[y0, y1, x0, x1]` | Files |
|---|---|---:|---|---|
| `s1_slowpan_anime` | `[563, 891]` | 0.5600 | `[499, 627, 827, 955]` | `426_s1_slowpan_anime_crop400_panel.png`, `426_s1_slowpan_anime_diff16x.png` |
| `s2_dark_gradient` | `[810, 1479]` | 0.1077 | `[746, 874, 1415, 1543]` | `426_s2_dark_gradient_crop400_panel.png`, `426_s2_dark_gradient_diff16x.png` |
| `s3_highfreq_thinlines` | `[493, 1709]` | 255.0000 | `[429, 557, 1645, 1773]` | `426_s3_highfreq_thinlines_crop400_panel.png`, `426_s3_highfreq_thinlines_diff16x.png` |

### 3D. Spatial Root-Cause Breakdown of `s3_highfreq_thinlines` (`4.26`, `NeoRIFE f16 vs f32`)

| Spatial Panel (`1920x1080`) | PSNR (dB) | f32 MAE | Max 8b LSB | 0-LSB % | <=1-LSB % |
|---|---:|---:|---:|---:|---:|
| `Left_1_2px_Credits_Grid` | **42.85** | 0.001184 | 238.28 | 87.48% | 96.209% |
| `Center_72spoke_Siemens_Star` | **50.61** | 0.000174 | 181.55 | 98.34% | 99.363% |
| `Right_Nyquist_Checkerboards` | **24.45** | 0.022790 | 255.00 | 33.32% | 53.326% |
