# NeonRIFE v0.5.1 (`2f8e916`, `NEON_RIFE_COARSE_MIP=1`) — White-Box FP16-Accumulate Safety & 9-Scenario Adversarial Audit

- **Release / Commit**: `NeonRIFE v0.5.1` (`HEAD 2f8e916`, `NEON_RIFE_COARSE_MIP=1` production default, `autotune="auto"`)
- **GPU**: NVIDIA GeForce RTX 5070 Ti Laptop GPU (`sm_120`, 46 SMs)
- **Zero-Intrusion Instrumentation Verification**: `bit_exact=True`, `max_abs_diff=0.0` across `4.26` & `4.26_heavy` (`s1`, `s3`, `s5`, `s7`) — audit fatbin is bit-for-bit identical to production `neo_rife_tc_kernels.fatbin`
- **PyTorch Reference**: PyTorch `2.8.0.dev20250503+cu128` with `allow_tf32_matmul=False`, `allow_tf32_cudnn=False` (strict 23-bit IEEE-754 FP32)
- **Input Continuity**: 100% bit-identical to the v0.3 audit (`stress_gen.py`, 9 scenarios, 1920x1080 float32 CHW `[0, 1]`, 46 unique encoded frames, 53 total inferences per 9-scenario model)
- **Padding Note**: Official `TorchRife` pads `1080 -> 1152` with **72px bottom zero-pad** (`pad_unit=128`), while `NeonRife` pads `1080 -> 1088` with **8px bottom replicate-pad** (`modulo=64/32`). Both **pad-matched replicate-pad** AND **official zero-pad** (full-frame + 32px interior crop) metrics are reported below.

## Executive Summary & Key Findings (`v0.5.1`, `2f8e916`, `NEON_RIFE_COARSE_MIP=1`)

1. **White-Box FP16-Accumulate Numerical Safety (PASS — Zero NaN/Inf, >=164.1x Headroom)**: Across all 4 models (`4.26`, `4.26_heavy`, `4.25`, `4.15_lite`) × all 9 adversarial 1080p scenarios under authentic RTX 5070 Ti `autotune="auto"` tactics, **692,542,070,784 (692.5B)** intermediate FP16 MMA outputs and **1,259,381,760 (1.26B)** Split-K partial writes were audited with bit-exact zero intrusion (`max_abs_diff = 0.0`). Global worst `max(|acc|) = 399.25` (**164.1x** headroom to `65504`, `4.26_heavy` `s5_extreme_hardcut:b3.conv0_1(32->64)`), **0 NaN / 0 Inf**, exact CUDA Graph verification match on all 4 models, and all 30 distinct v5 FP16 kernels (including `mip2`, `wide64_4x16`, `wide64_8x16`, `wide48_8x16`, `48_4x16`, `64_4x16`, `splitk` + `ws_u32`, `s2_general_32_f16`, `s2_general_f16`) individually verified with `0 NaN/Inf`.
2. **Pure MMA Accumulation Precision (`Neon f16+mip1 vs Neon f32+mip1`) Remains Near-Lossless**: On all well-posed content (`s1`, `s2`, `s6_s1`, `s7`), FP16 MMA accumulation matches strict FP32 MMA at **89.44–117.05 dB** (`92.78–100.10 dB` on `4.26`; `94.18–112.01 dB` on `4.26_heavy`), **100.000% `<=1-LSB`**, zero 10-bit dark-gradient banding (`s2` Max 10b LSB `0.03–0.43`). On ill-posed/Nyquist inputs (`s3`, `s4a`, `s4b`, `s5`), `f16+mip1 vs f32+mip1` is actually **+0.7 to +5.5 dB higher** than v0.3 (`mip=0`).
3. **Transparent `mip2` Impact Finding (`NEON_RIFE_COARSE_MIP=1` vs `0` & Comparison vs `Torch FP16`)**:
   - **Dark Gradients (`s2_dark_gradient`)**: `mip1 vs mip0` is **110.16–116.86 dB** (Max 10b LSB `0.03–0.14`) — zero banding impact. `Neon f16+mip1` still beats `Torch FP16` vs `T32 (rep)` by **+5.0 to +7.6 dB** on `4.26` (`95.04` vs `90.00`), `4.25` (`97.38` vs `90.81`), and `4.15_lite` (`97.96` vs `90.34`), and matches on `4.26_heavy` (`90.64` vs `91.00`, lower `ΔtL1` `0.0041` vs `0.0051`).
   - **Real 1080p Anime (`s7_real_vivian`)**: On `4.26` and `4.25`, `mip1 vs mip0` is **85.69 / 85.94 dB** (Max `3.54 / 2.52` 8b LSB, `99.999–100.000% <=1-LSB`), and **`Neon f16+mip1` still beats `Torch FP16` vs `T32 (rep)`** (`82.24` vs `80.26 dB` on `4.26`; `82.46` vs `80.34 dB` on `4.25`). On `4.26_heavy` (`c_enc=16`) and `4.15_lite`, `mip1 vs mip0` is **79.35 / 78.61 dB** (Max `8.56 / 3.97` 8b LSB, `99.995–99.998% <=1-LSB`), causing `Neon f16+mip1 vs T32 (rep)` to sit ~2 dB below `Torch FP16` (`78.26` vs `80.55 dB` on `4.26_heavy`; `77.54` vs `79.56 dB` on `4.15_lite`) while retaining better temporal stability `ΔtL1` (`0.0133` vs `0.0153` and `0.0152` vs `0.0167`).
   - **Synthetic Razor-Sharp Anime Ink Pan (`s1_slowpan_anime` & `s6_dense_multi_t_s1`) — IMPORTANT DISCLOSURE**: Under `COARSE_MIP=1`, `mip1 vs mip0` drops to **60.71 dB** (`4.26`, Max `37.83` 8b LSB, `99.835% <=1-LSB`), **56.55 dB** (`4.26_heavy`, Max `78.41` 8b LSB, `99.752% <=1-LSB`), **60.04 dB** (`4.25`), and **65.70 dB** (`4.15_lite`). Consequently, **`Neon f16+mip1` no longer beats `Torch FP16` vs `T32 (rep)` on `s1_slowpan_anime` (`56.50–65.47 dB` vs `73.94–75.09 dB`) or `s6_dense_multi_t_s1` (`65.52–68.57 dB` vs `75.90–76.23 dB`)**. Because `Neon f32+mip1 vs T32 (rep)` is identical (`60.57` vs `60.59 dB` on `4.26`), **100% of this shift is caused by `mip2` coarse pre-downsampling (`WARP_MODE=2`), and 0% by FP16 MMA accumulation**. Visual diff (`426_s1_slowpan_anime_mip1_vs_mip0_diff16x.png`) confirms the delta is strictly confined to a 1–2px band along moving 1.5px synthetic ink contours (shift-variant fixed 2x2 mip grid smoothing vs `box2x2`'s shift-invariant full-res bilinear image + centered 3x3 feature filter). Users requiring maximum reference parity with PyTorch FP32 on thin-line cel animation can set `NEON_RIFE_COARSE_MIP=0` to immediately restore `76.67–78.91 dB` (beating `Torch FP16` by `+2.6` to `+5.0 dB`).
   - **Adversarial Nyquist / Grain (`s3_highfreq_thinlines`, `s4a_heavy_grain_motion`)**: Spatial breakdown on `s3` (`4.26`) shows `Neon f16+mip1 vs f32+mip1` is **43.26 dB** on `Left_1_2px_Credits_Grid`, **52.70 dB** on `Center_72spoke_Siemens_Star`, and **26.30 dB** on the aliased `Right_Nyquist_Checkerboards`; vs `T32 (rep)`, `Neon f16+mip1` (`15.98 dB` on `s3`, `24.06 dB` on `s4a`) actually slightly edges out `Neon f16+mip0` (`15.68 dB` on `s3`, `23.62 dB` on `s4a`) on `4.26`, while trailing `Torch FP16` (`34.30 dB` / `39.97 dB`) due to RIFE's known extreme sensitivity of coarse-pyramid bilinear/mip resampling order to ill-posed Nyquist/grain patterns (identical for both `f16` and `f32` NeonRIFE).

## Part 1: Zero-Intrusion White-Box `f16`-acc Accumulator Headroom Audit (`v0.5.1`, `COARSE_MIP=1`)

Every intermediate `mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16` accumulator output inside the K-loop (before later K-tile cancellation) and every `tc_resconv_wide32_f16_splitk` FP16 partial-sum write (`ws_u32`) was audited across all 9 adversarial scenarios (including `vivian_1080p60_240f.mp4`) under authentic production v0.5.1 `autotune="auto"` tactics.

> **Part 1 Headline (`v0.5.1`, `2f8e916`, `COARSE_MIP=1`)**: **692,542,070,784** intermediate FP16 MMA outputs (**692.5B**) + **1,259,381,760** Split-K partial writes audited across all 4 models × 9 scenarios; global worst `max(|acc|) = 399.25` (**164.1x** headroom to FP16 max `65504`); **0 NaN / 0 Inf**; CUDA Graph verified exact match across all 4 models.

### 1A. Global & Split-K Summary Across All 4 Models (`v0.5.1`, `COARSE_MIP=1`, `autotune="auto"`)

| Model / Execution | Audited MMA Outputs | Max `|acc|` (`hex`) | `p99.9` | `p99.99` | Headroom (`65504 / max`) | Split-K Partial Max (`headroom`) | NaN/Inf (MMA / SK / Out) | Worst Layer & Scenario |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `4.26` (eager per-kernel) | 157,455,507,456 | **251.25** (`0x5bda`) | 9.52 | 17.57 | **260.7x** | 18.11 (3,617.1x) | 0 / 0 / 0 | `s5_extreme_hardcut:b3.conv0_1(32->64)` |
| `4.26` (CUDA Graph verify) | 157,455,507,456 | **251.25** (`0x5bda`) | 9.52 | 17.57 | **260.7x** | 18.11 (3,617.1x) | 0 / 0 / 0 | exact match (enc:2, synth:2) |
| `4.26_heavy` (eager per-kernel) | 182,016,036,864 | **399.25** (`0x5e3d`) | 11.53 | 24.71 | **164.1x** | 24.69 (2,653.3x) | 0 / 0 / 0 | `s5_extreme_hardcut:b3.conv0_1(32->64)` |
| `4.26_heavy` (CUDA Graph verify) | 182,016,036,864 | **399.25** (`0x5e3d`) | 11.53 | 24.71 | **164.1x** | 24.69 (2,653.3x) | 0 / 0 / 0 | exact match (enc:2, synth:2) |
| `4.25` (eager per-kernel) | 157,455,507,456 | **200.75** (`0x5a46`) | 8.39 | 14.40 | **326.3x** | 9.00 (7,278.2x) | 0 / 0 / 0 | `s5_extreme_hardcut:b3.conv0_1(32->64)` |
| `4.25` (CUDA Graph verify) | 157,455,507,456 | **200.75** (`0x5a46`) | 8.39 | 14.40 | **326.3x** | 9.00 (7,278.2x) | 0 / 0 / 0 | exact match (enc:2, synth:2) |
| `4.15_lite` (eager per-kernel) | 195,615,019,008 | **79.88** (`0x54fe`) | 5.53 | 15.12 | **820.1x** | 9.13 (7,172.4x) | 0 / 0 / 0 | `s5_extreme_hardcut:b2.conv0_1(32->64)` |
| `4.15_lite` (CUDA Graph verify) | 195,615,019,008 | **79.88** (`0x54fe`) | 5.53 | 15.12 | **820.1x** | 9.13 (7,172.4x) | 0 / 0 / 0 | exact match (enc:2, synth:2) |

### 1A-bis. Active v0.5.1 Production `autotune="auto"` Tactics on RTX 5070 Ti (`sm_120`, `COARSE_MIP=1`)

| Model | Selected Tactics (`rcw` / `rcs` / `s2` / `w0`) |
|---|---|
| `4.26` | `rcs:136x240x64=f16_8x16`, `rcs:272x480x32=f16`, `rcw:17x30x192=splitk_3`, `rcw:34x60x128=splitk_2`, `rcw:68x120x96=wide32`, `s2:136x240x48x96=f16_64`, `s2:272x480x32x64=f16`, `s2:34x60x96x192=f16_32`, `s2:544x960x16x32=f16`, `s2:68x120x16x96=f16_32`, `s2:68x120x64x128=f16_64`, `w0:c4:b0:1088x1920x16:f8=f16`, `w0:c4:m2:136x240x64:f8=f16`, `w0:c4:m2:272x480x48:f8=f16`, `w0:c4:m2:544x960x32:f8=f16` |
| `4.26_heavy` | `rcs:136x240x64=f16_8x16`, `rcs:272x480x32=f16`, `rcw:17x30x192=splitk_3`, `rcw:34x60x128=splitk_2`, `rcw:68x120x96=wide32`, `s2:136x240x48x96=f16_64`, `s2:272x480x32x64=f16`, `s2:34x60x96x192=f16_32`, `s2:544x960x16x32=f16`, `s2:68x120x48x96=f16_32`, `s2:68x120x64x128=f16_64`, `w0:c16:b0:1088x1920x16:f8=f16`, `w0:c16:m2:136x240x64:f8=f16`, `w0:c16:m2:272x480x48:f8=f16`, `w0:c16:m2:544x960x32:f8=f16` |
| `4.25` | `rcs:136x240x64=f16_8x16`, `rcs:272x480x32=f16`, `rcw:17x30x192=splitk_3`, `rcw:34x60x128=splitk_2`, `rcw:68x120x96=wide32`, `s2:136x240x48x96=f16_64`, `s2:272x480x32x64=f16`, `s2:34x60x96x192=f16_32`, `s2:544x960x16x32=f16`, `s2:68x120x16x96=f16_32`, `s2:68x120x64x128=f16_64`, `w0:c4:b0:1088x1920x16:f8=f16`, `w0:c4:m2:136x240x64:f8=f16`, `w0:c4:m2:272x480x48:f8=f16`, `w0:c4:m2:544x960x32:f8=f16` |
| `4.15_lite` | `rcs:136x240x64=f16_8x16`, `rcs:272x480x48=f16_8x16`, `rcw:34x60x128=splitk_2`, `rcw:68x120x96=wide32`, `s2:136x240x16x64=f16_64`, `s2:136x240x48x96=f16_64`, `s2:272x480x32x64=f16`, `s2:544x960x32x48=f16`, `s2:68x120x64x128=f16_64`, `w0:c4:b0:1088x1920x32:f0=f16`, `w0:c4:m2:272x480x48:f0=f16`, `w0:c4:m2:544x960x32:f0=f16` |

### 1B. Per-Operator-Family Breakdown — RIFE `4.26` (`v0.5.1`, `COARSE_MIP=1`)

| Operator Family | Launches | Total MMA Outputs | Max `|acc|` | `p99.9` | `p99.99` | Headroom | NaN/Inf | Worst Case | Active Kernels |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `Conv3x3_s2` | 318 | 6,111,461,376 | **251.250** | 7.458 | 21.043 | **260.7x** | 0 | `s5_extreme_hardcut:b3.conv0_1(32->64)` | `tc_conv3x3_s2_16to32_f16`, `tc_conv3x3_s2_32to64_f16`, `tc_conv3x3_s2_general_32_f16`, `tc_conv3x3_s2_general_f16` |
| `EncD2S2` | 46 | 3,459,317,760 | **6.227** | 2.926 | 4.361 | **10,520.1x** | 0 | `s3_highfreq_thinlines:enc.cnn3_d2s2(c_enc=4)` | `tc_enc_d2s2_packed_c4_f16` |
| `Encode_Conv3x3_s1` | 92 | 6,918,635,520 | **9.789** | 4.593 | 6.645 | **6,691.6x** | 0 | `s3_highfreq_thinlines:enc.cnn2(C=16)` | `tc_conv3x3_s1_16_f16` |
| `FusedWarpConv0` | 212 | 13,983,289,344 | **70.562** | 10.390 | 17.109 | **928.3x** | 0 | `s5_extreme_hardcut:b3.warp_conv0(C_out=32)` | `tc_fused_warp_conv0_c4_f16_mip2_nt2`, `tc_fused_warp_conv0_c4_f16_mip2_nt3`, `tc_fused_warp_conv0_c4_f16_mip2_nt4`, `tc_fused_warp_conv0_c4_f16_nobox_nt1` |
| `LastConvD2S4` | 265 | 30,512,369,664 | **56.688** | 13.935 | 22.791 | **1,155.5x** | 0 | `s6_dense_multi_t_s3:b4.lastconv(32->5)` | `tc_lastconv_32to5_d2s4_f16`, `tc_lastconv_d2s4_general_f16` |
| `ResConv_ConvS1` | 1,272 | 82,903,302,144 | **46.469** | 3.533 | 7.938 | **1,409.6x** | 0 | `s5_extreme_hardcut:b3.cb0(C=64)` | `tc_resconv_32_f16`, `tc_resconv_64_f16`, `tc_resconv_wide32_f16` |
| `ResConv_SplitK` | 848 | 13,567,131,648 | **18.109** | 1.002 | 1.982 | **3,617.1x** | 0 | `s6_dense_multi_t_s3:b1.cb2(C=128)` | `tc_resconv_wide32_f16_splitk` |
| `Split-K Partial Writes (ws_u32)` | 848 | 345,984,000 | **18.109** | 1.606 | 3.043 | **3,617.1x** | 0 | `s6_dense_multi_t_s3:b1.cb2(C=128)` | `tc_resconv_wide32_f16_splitk` |

### 1B. Per-Operator-Family Breakdown — RIFE `4.26_heavy` (`v0.5.1`, `COARSE_MIP=1`)

| Operator Family | Launches | Total MMA Outputs | Max `|acc|` | `p99.9` | `p99.99` | Headroom | NaN/Inf | Worst Case | Active Kernels |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `Conv3x3_s2` | 318 | 6,310,748,160 | **399.250** | 10.093 | 52.604 | **164.1x** | 0 | `s5_extreme_hardcut:b3.conv0_1(32->64)` | `tc_conv3x3_s2_16to32_f16`, `tc_conv3x3_s2_32to64_f16`, `tc_conv3x3_s2_general_32_f16`, `tc_conv3x3_s2_general_f16` |
| `EncD2S2` | 46 | 13,837,271,040 | **5.477** | 2.367 | 4.054 | **11,960.8x** | 0 | `s3_highfreq_thinlines:enc.cnn3_d2s2(c_enc=16)` | `tc_enc_d2s2_packed_c16_f16` |
| `Encode_Conv3x3_s1` | 92 | 6,918,635,520 | **8.367** | 2.563 | 3.875 | **7,828.7x** | 0 | `s3_highfreq_thinlines:enc.cnn2(C=16)` | `tc_conv3x3_s1_16_f16` |
| `FusedWarpConv0` | 212 | 27,966,578,688 | **199.000** | 20.833 | 32.438 | **329.2x** | 0 | `s5_extreme_hardcut:b3.warp_conv0(C_out=32)` | `tc_fused_warp_conv0_c16_f16_mip2_nt2`, `tc_fused_warp_conv0_c16_f16_mip2_nt3`, `tc_fused_warp_conv0_c16_f16_mip2_nt4`, `tc_fused_warp_conv0_c16_f16_nobox_nt1` |
| `LastConvD2S4` | 265 | 30,512,369,664 | **61.844** | 13.199 | 21.296 | **1,059.2x** | 0 | `s3_highfreq_thinlines:b3.lastconv(64->13)` | `tc_lastconv_32to5_d2s4_f16`, `tc_lastconv_d2s4_general_f16` |
| `ResConv_ConvS1` | 1,272 | 82,903,302,144 | **70.938** | 4.607 | 12.653 | **923.4x** | 0 | `s5_extreme_hardcut:b3.cb0(C=64)` | `tc_resconv_32_f16`, `tc_resconv_64_f16`, `tc_resconv_wide32_f16` |
| `ResConv_SplitK` | 848 | 13,567,131,648 | **25.000** | 1.793 | 3.558 | **2,620.2x** | 0 | `s3_highfreq_thinlines:b1.cb6(C=128)` | `tc_resconv_wide32_f16_splitk` |
| `Split-K Partial Writes (ws_u32)` | 848 | 345,984,000 | **24.688** | 2.472 | 4.656 | **2,653.3x** | 0 | `s3_highfreq_thinlines:b1.cb6(C=128)` | `tc_resconv_wide32_f16_splitk` |

### 1B. Per-Operator-Family Breakdown — RIFE `4.25` (`v0.5.1`, `COARSE_MIP=1`)

| Operator Family | Launches | Total MMA Outputs | Max `|acc|` | `p99.9` | `p99.99` | Headroom | NaN/Inf | Worst Case | Active Kernels |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `Conv3x3_s2` | 318 | 6,111,461,376 | **200.750** | 8.076 | 23.874 | **326.3x** | 0 | `s5_extreme_hardcut:b3.conv0_1(32->64)` | `tc_conv3x3_s2_16to32_f16`, `tc_conv3x3_s2_32to64_f16`, `tc_conv3x3_s2_general_32_f16`, `tc_conv3x3_s2_general_f16` |
| `EncD2S2` | 46 | 3,459,317,760 | **6.723** | 3.235 | 4.804 | **9,743.8x** | 0 | `s3_highfreq_thinlines:enc.cnn3_d2s2(c_enc=4)` | `tc_enc_d2s2_packed_c4_f16` |
| `Encode_Conv3x3_s1` | 92 | 6,918,635,520 | **10.328** | 4.522 | 6.852 | **6,342.3x** | 0 | `s3_highfreq_thinlines:enc.cnn2(C=16)` | `tc_conv3x3_s1_16_f16` |
| `FusedWarpConv0` | 212 | 13,983,289,344 | **72.750** | 10.587 | 15.050 | **900.4x** | 0 | `s5_extreme_hardcut:b3.warp_conv0(C_out=32)` | `tc_fused_warp_conv0_c4_f16_mip2_nt2`, `tc_fused_warp_conv0_c4_f16_mip2_nt3`, `tc_fused_warp_conv0_c4_f16_mip2_nt4`, `tc_fused_warp_conv0_c4_f16_nobox_nt1` |
| `LastConvD2S4` | 265 | 30,512,369,664 | **45.312** | 11.509 | 18.956 | **1,445.6x** | 0 | `s3_highfreq_thinlines:b4.lastconv(32->5)` | `tc_lastconv_32to5_d2s4_f16`, `tc_lastconv_d2s4_general_f16` |
| `ResConv_ConvS1` | 1,272 | 82,903,302,144 | **50.906** | 3.528 | 8.389 | **1,286.8x** | 0 | `s5_extreme_hardcut:b3.cb0(C=64)` | `tc_resconv_32_f16`, `tc_resconv_64_f16`, `tc_resconv_wide32_f16` |
| `ResConv_SplitK` | 848 | 13,567,131,648 | **9.000** | 0.955 | 1.826 | **7,278.2x** | 0 | `s6_dense_multi_t_s3:b1.cb2(C=128)` | `tc_resconv_wide32_f16_splitk` |
| `Split-K Partial Writes (ws_u32)` | 848 | 345,984,000 | **9.000** | 1.502 | 2.728 | **7,278.2x** | 0 | `s6_dense_multi_t_s3:b1.cb2(C=128)` | `tc_resconv_wide32_f16_splitk` |

### 1B. Per-Operator-Family Breakdown — RIFE `4.15_lite` (`v0.5.1`, `COARSE_MIP=1`)

| Operator Family | Launches | Total MMA Outputs | Max `|acc|` | `p99.9` | `p99.99` | Headroom | NaN/Inf | Worst Case | Active Kernels |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `Conv3x3_s2` | 265 | 9,964,339,200 | **79.875** | 5.433 | 9.701 | **820.1x** | 0 | `s5_extreme_hardcut:b2.conv0_1(32->64)` | `tc_conv3x3_s2_32to48_f16`, `tc_conv3x3_s2_32to64_f16`, `tc_conv3x3_s2_general_f16` |
| `EncD2S2` | 46 | 3,459,317,760 | **12.805** | 5.119 | 6.600 | **5,115.6x** | 0 | `s3_highfreq_thinlines:enc.cnn3_d2s2(c_enc=4)` | `tc_enc_d2s2_packed_c4_f16` |
| `Encode_Conv3x3_s1` | 92 | 6,918,635,520 | **7.516** | 3.019 | 4.572 | **8,715.7x** | 0 | `s3_highfreq_thinlines:enc.cnn2(C=16)` | `tc_conv3x3_s1_16_f16` |
| `FusedWarpConv0` | 159 | 21,423,329,280 | **44.781** | 13.967 | 21.509 | **1,462.8x** | 0 | `s6_dense_multi_t_s3:b2.warp_conv0(C_out=32)` | `tc_fused_warp_conv0_c4_f16_mip2_nt2`, `tc_fused_warp_conv0_c4_f16_mip2_nt3`, `tc_fused_warp_conv0_c4_f16_nobox_nt2` |
| `LastConvD2S4` | 212 | 22,585,835,520 | **35.781** | 6.674 | 11.584 | **1,830.7x** | 0 | `s3_highfreq_thinlines:b3.lastconv(48->5)` | `tc_lastconv_c5_d2s4_f16` |
| `ResConv_ConvS1` | 1,272 | 122,760,658,944 | **30.469** | 3.367 | 6.446 | **2,149.9x** | 0 | `s5_extreme_hardcut:b2.cb0(C=64)` | `tc_resconv_48_f16`, `tc_resconv_64_f16`, `tc_resconv_wide32_f16` |
| `ResConv_SplitK` | 424 | 8,502,902,784 | **9.133** | 0.897 | 1.742 | **7,172.4x** | 0 | `s5_extreme_hardcut:b0.cb7(C=128)` | `tc_resconv_wide32_f16_splitk` |
| `Split-K Partial Writes (ws_u32)` | 424 | 221,429,760 | **9.133** | 1.329 | 2.532 | **7,172.4x** | 0 | `s5_extreme_hardcut:b0.cb7(C=128)` | `tc_resconv_wide32_f16_splitk` |

### 1C. Top-8 Highest-Magnitude Layers (`4.26` & `4.26_heavy`, `v0.5.1`, `COARSE_MIP=1`)

| Model | Layer | Kernel(s) | Max `|acc|` | `p99.9` | `p99.99` | Headroom | Worst Scenario |
|---|---|---|---:|---:|---:|---:|---|
| `4.26` | `b3.conv0_1(32->64)` | `tc_conv3x3_s2_32to64_f16` | **251.25** | 11.46 | 35.23 | **260.7x** | `s5_extreme_hardcut` |
| `4.26` | `b3.warp_conv0(C_out=32)` | `tc_fused_warp_conv0_c4_f16_mip2_nt2` | **70.56** | 10.89 | 29.31 | **928.3x** | `s5_extreme_hardcut` |
| `4.26` | `b4.lastconv(32->5)` | `tc_lastconv_32to5_d2s4_f16` | **56.69** | 18.58 | 25.05 | **1,155.5x** | `s6_dense_multi_t_s3` |
| `4.26` | `b0.lastconv(192->13)` | `tc_lastconv_d2s4_general_f16` | **55.59** | 10.23 | 30.35 | **1,178.3x** | `s6_dense_multi_t_s3` |
| `4.26` | `b3.cb0(C=64)` | `tc_resconv_64_f16` | **46.47** | 7.86 | 17.16 | **1,409.6x** | `s5_extreme_hardcut` |
| `4.26` | `b3.lastconv(64->13)` | `tc_lastconv_d2s4_general_f16` | **42.38** | 8.86 | 12.32 | **1,545.8x** | `s6_dense_multi_t_s3` |
| `4.26` | `b3.cb1(C=64)` | `tc_resconv_64_f16` | **34.12** | 3.32 | 5.60 | **1,919.5x** | `s5_extreme_hardcut` |
| `4.26` | `b4.warp_conv0(C_out=16)` | `tc_fused_warp_conv0_c4_f16_nobox_nt1` | **27.58** | 10.77 | 13.30 | **2,375.2x** | `s6_dense_multi_t_s3` |
| `4.26_heavy` | `b3.conv0_1(32->64)` | `tc_conv3x3_s2_32to64_f16` | **399.25** | 23.40 | 92.01 | **164.1x** | `s5_extreme_hardcut` |
| `4.26_heavy` | `b3.warp_conv0(C_out=32)` | `tc_fused_warp_conv0_c16_f16_mip2_nt2` | **199.00** | 16.52 | 28.65 | **329.2x** | `s5_extreme_hardcut` |
| `4.26_heavy` | `b1.conv0_1(64->128)` | `tc_conv3x3_s2_general_f16` | **92.44** | 7.98 | 12.85 | **708.6x** | `s3_highfreq_thinlines` |
| `4.26_heavy` | `b3.cb0(C=64)` | `tc_resconv_64_f16` | **70.94** | 10.94 | 31.07 | **923.4x** | `s5_extreme_hardcut` |
| `4.26_heavy` | `b3.lastconv(64->13)` | `tc_lastconv_d2s4_general_f16` | **61.84** | 10.41 | 19.57 | **1,059.2x** | `s3_highfreq_thinlines` |
| `4.26_heavy` | `b4.warp_conv0(C_out=16)` | `tc_fused_warp_conv0_c16_f16_nobox_nt1` | **56.81** | 23.47 | 32.68 | **1,153.0x** | `s6_dense_multi_t_s3` |
| `4.26_heavy` | `b4.lastconv(32->5)` | `tc_lastconv_32to5_d2s4_f16` | **54.19** | 15.91 | 24.33 | **1,208.8x** | `s3_highfreq_thinlines` |
| `4.26_heavy` | `b3.cb1(C=64)` | `tc_resconv_64_f16` | **47.56** | 6.93 | 24.12 | **1,377.2x** | `s5_extreme_hardcut` |

### 1D. Per-Scenario Worst-Case `max(|acc|)` & Headroom Across All 4 Models (`v0.5.1`, `COARSE_MIP=1`)

| Scenario | `4.26` Max (`headroom`) | `4.26_heavy` Max (`headroom`) | `4.25` Max (`headroom`) | `4.15_lite` Max (`headroom`) |
|---|---:|---:|---:|---:|
| `s1_slowpan_anime` | 10.15 (6,454.6x) | 14.01 (4,676.2x) | 10.84 (6,045.1x) | 12.77 (5,131.3x) |
| `s2_dark_gradient` | 4.90 (13,361.8x) | 6.42 (10,200.1x) | 4.34 (15,093.6x) | 2.62 (25,028.4x) |
| `s3_highfreq_thinlines` | 42.50 (1,541.3x) | 202.25 (323.9x) | 45.31 (1,445.6x) | 44.41 (1,475.1x) |
| `s4a_heavy_grain_motion` | 20.02 (3,272.6x) | 14.79 (4,429.2x) | 20.75 (3,156.8x) | 12.79 (5,121.9x) |
| `s4b_full_white_noise` | 24.88 (2,633.3x) | 28.23 (2,320.0x) | 23.31 (2,809.8x) | 23.11 (2,834.5x) |
| `s5_extreme_hardcut` | 251.25 (260.7x) | 399.25 (164.1x) | 200.75 (326.3x) | 79.88 (820.1x) |
| `s6_dense_multi_t_s1` | 44.81 (1,461.7x) | 32.75 (2,000.1x) | 41.94 (1,561.9x) | 14.19 (4,617.0x) |
| `s6_dense_multi_t_s3` | 86.06 (761.1x) | 56.81 (1,153.0x) | 52.38 (1,250.7x) | 44.78 (1,462.8x) |
| `s7_real_vivian` | 11.66 (5,619.6x) | 12.17 (5,381.6x) | 11.71 (5,593.4x) | 19.22 (3,408.3x) |

### 1E. Explicit New v5 Kernel Coverage Verification (`s3_highfreq_thinlines` + `s5_extreme_hardcut`)

Every v5 `f16`-acc kernel family — including variants not picked by RTX 5070 Ti `autotune="auto"` (`wide64_4x16`, `wide64_8x16`, `wide48_8x16`, `48_4x16`, `64_4x16`, `splitk`, `general_32_f16`, `general_f16`, `mip2`) — was forced and white-box audited on the two highest-magnitude adversarial scenarios (`s3` + `s5`):

| Kernel | Launches | Audited MMA Outputs | Max `|acc|` | `p99.9` | `p99.99` | Headroom | NaN/Inf | Worst Run |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `tc_conv3x3_s1_16_f16` | 144 | 10,829,168,640 | **9.789** | 5.165 | 7.161 | **6,691.6x** | 0 | `4.26:s3_highfreq_thinlines` |
| `tc_conv3x3_s2_16to32_f16` | 40 | 1,504,051,200 | **16.531** | 8.828 | 10.030 | **3,962.4x** | 0 | `4.26_heavy:s3_highfreq_thinlines` |
| `tc_conv3x3_s2_32to48_f16` | 20 | 2,256,076,800 | **13.336** | 6.519 | 7.882 | **4,911.8x** | 0 | `4.15_lite:s3_highfreq_thinlines` |
| `tc_conv3x3_s2_32to64_f16` | 60 | 2,256,076,800 | **398.750** | 30.860 | 91.684 | **164.3x** | 0 | `4.26_heavy:s5_extreme_hardcut` |
| `tc_conv3x3_s2_general_32_f16` | 130 | 1,215,774,720 | **92.438** | 7.783 | 12.795 | **708.6x** | 0 | `4.26_heavy:s3_highfreq_thinlines` |
| `tc_conv3x3_s2_general_f16` | 90 | 1,178,173,440 | **26.328** | 6.989 | 11.093 | **2,488.0x** | 0 | `4.26:s5_extreme_hardcut` |
| `tc_enc_d2s2_packed_c16_f16` | 12 | 3,609,722,880 | **5.477** | 3.035 | 4.699 | **11,960.8x** | 0 | `4.26_heavy:s3_highfreq_thinlines` |
| `tc_enc_d2s2_packed_c4_f16` | 60 | 4,512,153,600 | **12.805** | 5.318 | 6.612 | **5,115.6x** | 0 | `4.15_lite:s3_highfreq_thinlines` |
| `tc_fused_warp_conv0_c16_f16_mip2_nt2` | 10 | 1,504,051,200 | **198.750** | 23.408 | 48.045 | **329.6x** | 0 | `4.26_heavy:s5_extreme_hardcut` |
| `tc_fused_warp_conv0_c16_f16_mip2_nt3` | 10 | 564,019,200 | **27.562** | 17.367 | 25.934 | **2,376.6x** | 0 | `4.26_heavy:s3_highfreq_thinlines` |
| `tc_fused_warp_conv0_c16_f16_mip2_nt4` | 10 | 200,540,160 | **30.953** | 15.528 | 28.038 | **2,116.2x** | 0 | `4.26_heavy:s3_highfreq_thinlines` |
| `tc_fused_warp_conv0_c16_f16_nobox_nt1` | 10 | 3,008,102,400 | **55.500** | 23.581 | 32.568 | **1,180.2x** | 0 | `4.26_heavy:s3_highfreq_thinlines` |
| `tc_fused_warp_conv0_c4_f16_mip2_nt2` | 50 | 3,760,128,000 | **70.438** | 22.266 | 40.462 | **930.0x** | 0 | `4.26:s5_extreme_hardcut` |
| `tc_fused_warp_conv0_c4_f16_mip2_nt3` | 50 | 1,410,048,000 | **24.875** | 12.156 | 18.008 | **2,633.3x** | 0 | `4.15_lite:s3_highfreq_thinlines` |
| `tc_fused_warp_conv0_c4_f16_mip2_nt4` | 30 | 300,810,240 | **19.250** | 9.859 | 11.581 | **3,402.8x** | 0 | `4.26:s5_extreme_hardcut` |
| `tc_fused_warp_conv0_c4_f16_nobox_nt1` | 30 | 4,512,153,600 | **23.828** | 11.777 | 13.334 | **2,749.0x** | 0 | `4.26:s5_extreme_hardcut` |
| `tc_fused_warp_conv0_c4_f16_nobox_nt2` | 20 | 6,016,204,800 | **33.719** | 7.468 | 14.595 | **1,942.7x** | 0 | `4.15_lite:s5_extreme_hardcut` |
| `tc_lastconv_32to5_d2s4_f16` | 40 | 7,520,256,000 | **54.406** | 22.175 | 27.784 | **1,204.0x** | 0 | `4.26_heavy:s3_highfreq_thinlines` |
| `tc_lastconv_c5_d2s4_f16` | 80 | 8,522,956,800 | **35.781** | 8.712 | 15.340 | **1,830.7x** | 0 | `4.15_lite:s3_highfreq_thinlines` |
| `tc_lastconv_d2s4_general_f16` | 160 | 15,507,947,520 | **61.812** | 7.972 | 19.096 | **1,059.7x** | 0 | `4.26_heavy:s3_highfreq_thinlines` |
| `tc_resconv_32_f16` | 320 | 24,064,819,200 | **41.438** | 8.026 | 18.456 | **1,580.8x** | 0 | `4.26_heavy:s3_highfreq_thinlines` |
| `tc_resconv_48_4x16_f16` | 80 | 13,536,460,800 | **18.562** | 4.799 | 10.258 | **3,528.8x** | 0 | `4.15_lite:s3_highfreq_thinlines` |
| `tc_resconv_48_f16` | 80 | 13,536,460,800 | **18.562** | 4.799 | 10.258 | **3,528.8x** | 0 | `4.15_lite:s3_highfreq_thinlines` |
| `tc_resconv_64_4x16_f16` | 240 | 18,048,614,400 | **70.938** | 7.217 | 19.972 | **923.4x** | 0 | `4.26_heavy:s5_extreme_hardcut` |
| `tc_resconv_64_f16` | 240 | 18,048,614,400 | **46.406** | 5.674 | 13.090 | **1,411.5x** | 0 | `4.26:s5_extreme_hardcut` |
| `tc_resconv_wide32_f16` | 80 | 3,609,722,880 | **10.156** | 2.710 | 3.851 | **6,449.6x** | 0 | `4.26:s5_extreme_hardcut` |
| `tc_resconv_wide32_f16_splitk` | 160 | 2,559,836,160 | **11.445** | 2.396 | 4.251 | **5,723.2x** | 0 | `4.26_heavy:s5_extreme_hardcut` |
| `tc_resconv_wide32_f16_splitk::ws_u32` | 160 | 57,446,400 | **11.445** | 3.081 | 5.351 | **5,723.2x** | 0 | `4.26_heavy:s5_extreme_hardcut` |
| `tc_resconv_wide48_8x16_f16` | 480 | 19,110,297,600 | **17.906** | 3.025 | 4.900 | **3,658.2x** | 0 | `4.26_heavy:s3_highfreq_thinlines` |
| `tc_resconv_wide64_4x16_f16` | 320 | 5,768,478,720 | **27.562** | 3.219 | 6.046 | **2,376.6x** | 0 | `4.26_heavy:s3_highfreq_thinlines` |
| `tc_resconv_wide64_8x16_f16` | 240 | 4,459,069,440 | **7.961** | 2.197 | 3.642 | **8,228.2x** | 0 | `4.15_lite:s5_extreme_hardcut` |

## Part 2: 5-Way Accuracy & `mip2` Impact Matrix (1920x1080, Strict No-TF32 PyTorch FP32 Reference)

Five configurations compared on identical 1920x1080 float32 CHW `[0, 1]` inputs (`scale=1.0`, `autotune="auto"`):
1. `Neon f16+mip1` — v0.5.1 production default (`acc_mode="fp16"`, `NEON_RIFE_COARSE_MIP=1`)
2. `Neon f32+mip1` — strict FP32 MMA accumulation under `mip2` (`acc_mode="fp32"`, `NEON_RIFE_COARSE_MIP=1`)
3. `Neon f16+mip0` — legacy `box2x2` baseline (`acc_mode="fp16"`, `NEON_RIFE_COARSE_MIP=0`)
4. `PyTorch FP32` — strict no-TF32 IEEE-754 FP32 reference (both pad-matched replicate-pad `1088x1920` AND official zero-pad `1152x1920`)
5. `PyTorch FP16` — industry FP16 control baseline (pad-matched for each reference)

### 2A. Model `4.26` — Pure MMA Accumulation Delta: `Neon f16+mip1 vs Neon f32+mip1` (`v0.5.1`)

| Scenario | PSNR (dB) | SSIM | f32 MAE | Max 8b LSB (f32 / q) | p99.99 8b LSB | 0-LSB % | <=1-LSB % | Max 10b LSB (f32) | p99.99 10b LSB | `ΔtL1` (8b LSB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s1_slowpan_anime` | **92.78** | 1.0000000 | 0.0000023 | 1.76 / 2 | 0.256 | 99.94% | 100.000% | 7.05 | 1.028 | 0.00058 |
| `s2_dark_gradient` | **100.10** | 1.0000000 | 0.0000041 | 0.11 / 1 | 0.061 | 99.90% | 100.000% | 0.43 | 0.244 | 0.00104 |
| `s3_highfreq_thinlines` | **30.85** | 0.9936811 | 0.0065790 | 255.00 / 255 | 225.678 | 74.42% | 84.671% | 1023.00 | 905.365 | 1.67762 |
| `s4a_heavy_grain_motion` | **42.15** | 0.9929033 | 0.0020699 | 127.14 / 127 | 46.101 | 76.47% | 93.004% | 510.06 | 184.947 | 0.49734 |
| `s4b_full_white_noise` | **28.28** | 0.9552312 | 0.0225644 | 241.19 / 241 | 208.364 | 45.36% | 64.831% | 967.60 | 835.908 | 5.16816 |
| `s5_extreme_hardcut` | **55.94** | 0.9997862 | 0.0005153 | 195.83 / 196 | 58.343 | 89.81% | 98.897% | 785.63 | 234.060 | 0.13141 |
| `s6_dense_multi_t_s1` | **94.31** | 1.0000000 | 0.0000021 | 1.76 / 2 | 0.256 | 99.95% | 100.000% | 7.05 | 1.028 | 0.00077 |
| `s6_dense_multi_t_s3` | **36.17** | 0.9981007 | 0.0031009 | 255.00 / 255 | 197.756 | 82.73% | 92.141% | 1023.00 | 793.350 | 1.43437 |
| `s7_real_vivian` | **96.44** | 0.9999999 | 0.0000074 | 0.47 / 1 | 0.057 | 99.74% | 100.000% | 1.89 | 0.228 | 0.00189 |

### 2B. Model `4.26` — Pure `mip2` vs `box2x2` Delta: `Neon f16+mip1 vs Neon f16+mip0` (`v0.5.1`)

| Scenario | PSNR (dB) | SSIM | f32 MAE | Max 8b LSB (f32 / q) | p99.99 8b LSB | 0-LSB % | <=1-LSB % | Max 10b LSB (f32) | p99.99 10b LSB | `ΔtL1` (8b LSB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s1_slowpan_anime` | **60.71** | 0.9999841 | 0.0000452 | 37.83 / 37 | 11.685 | 99.43% | 99.835% | 151.77 | 46.879 | 0.01147 |
| `s2_dark_gradient` | **111.82** | 1.0000000 | 0.0000014 | 0.02 / 1 | 0.009 | 99.96% | 100.000% | 0.09 | 0.036 | 0.00035 |
| `s3_highfreq_thinlines` | **15.72** | 0.8687389 | 0.0618040 | 255.00 / 255 | 255.000 | 58.04% | 61.449% | 1023.00 | 1023.000 | 15.75808 |
| `s4a_heavy_grain_motion` | **22.49** | 0.4204017 | 0.0516733 | 208.15 / 209 | 93.488 | 7.72% | 19.890% | 835.07 | 375.053 | 10.30494 |
| `s4b_full_white_noise` | **9.29** | 0.3441605 | 0.2226450 | 253.49 / 254 | 245.715 | 3.18% | 9.069% | 1016.93 | 985.750 | 45.77149 |
| `s5_extreme_hardcut` | **39.44** | 0.9974029 | 0.0021904 | 251.25 / 251 | 184.839 | 84.41% | 93.078% | 1007.97 | 741.531 | 0.55854 |
| `s6_dense_multi_t_s1` | **74.40** | 0.9999941 | 0.0000190 | 32.96 / 33 | 12.645 | 99.71% | 99.944% | 132.24 | 50.729 | 0.00689 |
| `s6_dense_multi_t_s3` | **22.89** | 0.9558598 | 0.0255809 | 255.00 / 255 | 255.000 | 67.30% | 75.295% | 1023.00 | 1023.000 | 12.11306 |
| `s7_real_vivian` | **85.69** | 0.9999989 | 0.0000174 | 3.54 / 4 | 0.670 | 99.43% | 99.999% | 14.22 | 2.686 | 0.00443 |

### 2C. Model `4.26` — 4-Way vs PyTorch FP32 (Pad-Matched Replicate-Pad `1088x1920`, Full-Frame)

| Scenario | `Neon f16+mip1 vs T32` PSNR / SSIM / `ΔtL1(8b)` / `<=1LSB` | `Neon f32+mip1 vs T32` PSNR / SSIM / `ΔtL1(8b)` / `<=1LSB` | `Neon f16+mip0 vs T32` PSNR / SSIM / `ΔtL1(8b)` / `<=1LSB` | `Torch FP16 vs T32` PSNR / SSIM / `ΔtL1(8b)` / `<=1LSB` |
|---|---|---|---|---|
| `s1_slowpan_anime` | 60.59 dB / 0.999972 / 0.0315 / 99.83% | 60.57 dB / 0.999972 / 0.0315 / 99.83% | 76.67 dB / 0.999988 / 0.0217 / 99.99% | 74.05 dB / 0.999962 / 0.0333 / 100.00% |
| `s2_dark_gradient` | 95.04 dB / 1.000000 / 0.0026 / 100.00% | 94.81 dB / 1.000000 / 0.0026 / 100.00% | 95.06 dB / 1.000000 / 0.0026 / 100.00% | 90.00 dB / 0.999999 / 0.0058 / 100.00% |
| `s3_highfreq_thinlines` | 15.98 dB / 0.866240 / 15.1765 / 62.43% | 15.97 dB / 0.866316 / 15.1662 / 62.50% | 15.68 dB / 0.860114 / 15.9889 / 61.85% | 34.30 dB / 0.997552 / 1.1683 / 86.63% |
| `s4a_heavy_grain_motion` | 24.06 dB / 0.602926 / 7.6197 / 35.26% | 24.07 dB / 0.603715 / 7.6070 / 35.33% | 23.62 dB / 0.545581 / 8.5088 / 27.57% | 39.97 dB / 0.988223 / 0.6900 / 90.46% |
| `s4b_full_white_noise` | 10.70 dB / 0.480455 / 36.6824 / 12.76% | 10.66 dB / 0.477050 / 36.8983 / 12.66% | 11.49 dB / 0.487064 / 34.2748 / 14.86% | 27.90 dB / 0.929881 / 6.8676 / 60.82% |
| `s5_extreme_hardcut` | 38.81 dB / 0.996769 / 0.7917 / 87.21% | 38.78 dB / 0.996694 / 0.7986 / 87.20% | 41.07 dB / 0.997742 / 0.5635 / 89.39% | 53.95 dB / 0.999687 / 0.1798 / 97.92% |
| `s6_dense_multi_t_s1` | 68.57 dB / 0.999981 / 0.0101 / 99.94% | 68.60 dB / 0.999981 / 0.0101 / 99.94% | 76.36 dB / 0.999987 / 0.0047 / 100.00% | 76.23 dB / 0.999976 / 0.0177 / 100.00% |
| `s6_dense_multi_t_s3` | 19.07 dB / 0.937268 / 14.4237 / 70.44% | 19.04 dB / 0.937111 / 14.4381 / 70.47% | 19.00 dB / 0.937625 / 14.4528 / 71.31% | 37.49 dB / 0.998528 / 1.3347 / 92.07% |
| `s7_real_vivian` | 82.24 dB / 0.999998 / 0.0112 / 100.00% | 82.32 dB / 0.999998 / 0.0110 / 100.00% | 84.86 dB / 0.999999 / 0.0095 / 100.00% | 80.26 dB / 0.999993 / 0.0159 / 100.00% |

### 2D. Model `4.26` — 4-Way vs Official Zero-Pad PyTorch FP32 (`pad_unit=128`): Full-Frame vs 32px Interior Crop

| Scenario | `Neon f16+mip1` Full / Int32 | `Neon f32+mip1` Full / Int32 | `Neon f16+mip0` Full / Int32 | `Torch FP16` Full / Int32 | Pure Pad Delta (`T32 rep vs off`) Full / Int32 |
|---|---:|---:|---:|---:|---:|
| `s1_slowpan_anime` | 60.46 / 60.16 dB | 60.43 / 60.14 dB | 72.92 / 74.59 dB | 74.03 / 74.00 dB | 75.12 / 78.41 dB |
| `s2_dark_gradient` | 80.62 / 80.29 dB | 80.62 / 80.30 dB | 80.61 / 80.28 dB | 89.63 / 89.45 dB | 80.73 / 80.40 dB |
| `s3_highfreq_thinlines` | 13.86 / 14.09 dB | 13.89 / 14.11 dB | 13.79 / 14.03 dB | 35.45 / 35.41 dB | 16.96 / 17.64 dB |
| `s4a_heavy_grain_motion` | 23.25 / 23.35 dB | 23.25 / 23.35 dB | 22.96 / 23.04 dB | 39.33 / 39.42 dB | 27.15 / 27.47 dB |
| `s4b_full_white_noise` | 10.52 / 10.39 dB | 10.49 / 10.36 dB | 11.20 / 11.05 dB | 27.94 / 27.75 dB | 16.87 / 16.93 dB |
| `s5_extreme_hardcut` | 31.28 / 31.70 dB | 31.36 / 31.79 dB | 32.02 / 32.49 dB | 52.66 / 52.74 dB | 42.17 / 42.60 dB |
| `s6_dense_multi_t_s1` | 65.91 / 66.18 dB | 65.94 / 66.20 dB | 71.71 / 72.87 dB | 76.29 / 76.29 dB | 73.41 / 75.50 dB |
| `s6_dense_multi_t_s3` | 17.91 / 18.10 dB | 17.89 / 18.07 dB | 17.64 / 17.81 dB | 37.41 / 37.35 dB | 22.82 / 23.81 dB |
| `s7_real_vivian` | 77.18 / 79.86 dB | 77.20 / 79.90 dB | 77.68 / 80.93 dB | 80.26 / 80.19 dB | 78.60 / 83.21 dB |

### 2A. Model `4.26_heavy` — Pure MMA Accumulation Delta: `Neon f16+mip1 vs Neon f32+mip1` (`v0.5.1`)

| Scenario | PSNR (dB) | SSIM | f32 MAE | Max 8b LSB (f32 / q) | p99.99 8b LSB | 0-LSB % | <=1-LSB % | Max 10b LSB (f32) | p99.99 10b LSB | `ΔtL1` (8b LSB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s1_slowpan_anime` | **94.18** | 1.0000000 | 0.0000018 | 3.07 / 3 | 0.220 | 99.95% | 100.000% | 12.30 | 0.883 | 0.00047 |
| `s2_dark_gradient` | **112.01** | 1.0000000 | 0.0000011 | 0.02 / 1 | 0.010 | 99.97% | 100.000% | 0.09 | 0.042 | 0.00027 |
| `s3_highfreq_thinlines` | **33.03** | 0.9929730 | 0.0073995 | 255.00 / 255 | 255.000 | 78.59% | 86.693% | 1023.00 | 1023.000 | 1.88653 |
| `s4a_heavy_grain_motion` | **49.02** | 0.9980974 | 0.0009818 | 78.33 / 78 | 26.337 | 84.04% | 96.724% | 314.26 | 105.659 | 0.24377 |
| `s4b_full_white_noise` | **30.16** | 0.9936441 | 0.0072673 | 254.99 / 255 | 205.787 | 53.23% | 83.175% | 1022.98 | 825.568 | 1.76354 |
| `s5_extreme_hardcut` | **49.26** | 0.9986866 | 0.0008275 | 255.00 / 255 | 210.561 | 89.14% | 98.032% | 1023.00 | 844.722 | 0.21100 |
| `s6_dense_multi_t_s1` | **96.15** | 1.0000000 | 0.0000016 | 0.92 / 1 | 0.203 | 99.96% | 100.000% | 3.71 | 0.812 | 0.00060 |
| `s6_dense_multi_t_s3` | **41.01** | 0.9994710 | 0.0020162 | 254.77 / 255 | 105.650 | 84.64% | 92.925% | 1022.09 | 423.842 | 0.87239 |
| `s7_real_vivian` | **96.42** | 0.9999999 | 0.0000066 | 1.04 / 1 | 0.081 | 99.75% | 100.000% | 4.17 | 0.326 | 0.00168 |

### 2B. Model `4.26_heavy` — Pure `mip2` vs `box2x2` Delta: `Neon f16+mip1 vs Neon f16+mip0` (`v0.5.1`)

| Scenario | PSNR (dB) | SSIM | f32 MAE | Max 8b LSB (f32 / q) | p99.99 8b LSB | 0-LSB % | <=1-LSB % | Max 10b LSB (f32) | p99.99 10b LSB | `ΔtL1` (8b LSB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s1_slowpan_anime` | **56.55** | 0.9999590 | 0.0000723 | 78.41 / 78 | 19.187 | 99.26% | 99.752% | 314.55 | 76.972 | 0.01835 |
| `s2_dark_gradient` | **110.16** | 1.0000000 | 0.0000010 | 0.03 / 1 | 0.023 | 99.97% | 100.000% | 0.14 | 0.094 | 0.00026 |
| `s3_highfreq_thinlines` | **16.90** | 0.8890375 | 0.0501309 | 255.00 / 255 | 255.000 | 64.23% | 68.721% | 1023.00 | 1023.000 | 12.78094 |
| `s4a_heavy_grain_motion` | **26.70** | 0.7241603 | 0.0262584 | 171.05 / 172 | 76.711 | 16.10% | 39.257% | 686.20 | 307.745 | 5.56177 |
| `s4b_full_white_noise` | **11.37** | 0.6319790 | 0.1451314 | 255.00 / 255 | 253.811 | 5.12% | 14.382% | 1023.00 | 1018.231 | 30.48888 |
| `s5_extreme_hardcut` | **39.09** | 0.9967465 | 0.0023971 | 255.00 / 255 | 223.703 | 82.79% | 91.511% | 1023.00 | 897.444 | 0.61127 |
| `s6_dense_multi_t_s1` | **70.47** | 0.9999833 | 0.0000352 | 71.89 / 72 | 18.330 | 99.57% | 99.891% | 288.40 | 73.534 | 0.01229 |
| `s6_dense_multi_t_s3` | **21.61** | 0.9557242 | 0.0262021 | 255.00 / 255 | 255.000 | 68.56% | 75.332% | 1023.00 | 1023.000 | 10.84792 |
| `s7_real_vivian` | **79.35** | 0.9999931 | 0.0000295 | 8.56 / 8 | 1.208 | 98.95% | 99.995% | 34.34 | 4.847 | 0.00752 |

### 2C. Model `4.26_heavy` — 4-Way vs PyTorch FP32 (Pad-Matched Replicate-Pad `1088x1920`, Full-Frame)

| Scenario | `Neon f16+mip1 vs T32` PSNR / SSIM / `ΔtL1(8b)` / `<=1LSB` | `Neon f32+mip1 vs T32` PSNR / SSIM / `ΔtL1(8b)` / `<=1LSB` | `Neon f16+mip0 vs T32` PSNR / SSIM / `ΔtL1(8b)` / `<=1LSB` | `Torch FP16 vs T32` PSNR / SSIM / `ΔtL1(8b)` / `<=1LSB` |
|---|---|---|---|---|
| `s1_slowpan_anime` | 56.50 dB / 0.999948 / 0.0377 / 99.75% | 56.51 dB / 0.999948 / 0.0377 / 99.75% | 78.25 dB / 0.999989 / 0.0207 / 100.00% | 75.09 dB / 0.999971 / 0.0297 / 100.00% |
| `s2_dark_gradient` | 90.64 dB / 1.000000 / 0.0041 / 100.00% | 90.71 dB / 1.000000 / 0.0041 / 100.00% | 90.64 dB / 1.000000 / 0.0041 / 100.00% | 91.00 dB / 0.999999 / 0.0051 / 100.00% |
| `s3_highfreq_thinlines` | 17.25 dB / 0.903381 / 11.6920 / 69.54% | 17.36 dB / 0.905256 / 11.4645 / 69.65% | 21.93 dB / 0.951339 / 6.8365 / 72.33% | 39.80 dB / 0.998977 / 0.6880 / 91.22% |
| `s4a_heavy_grain_motion` | 27.23 dB / 0.756202 / 5.0602 / 43.38% | 27.23 dB / 0.755922 / 5.0642 / 43.34% | 30.31 dB / 0.876070 / 3.1179 / 60.24% | 45.98 dB / 0.996156 / 0.3666 / 95.05% |
| `s4b_full_white_noise` | 13.05 dB / 0.722915 / 23.4931 / 19.71% | 13.05 dB / 0.722449 / 23.5104 / 19.69% | 12.83 dB / 0.737733 / 23.4677 / 18.78% | 31.73 dB / 0.993270 / 1.8705 / 80.62% |
| `s5_extreme_hardcut` | 36.48 dB / 0.994589 / 1.1469 / 83.63% | 36.81 dB / 0.994733 / 1.1338 / 83.58% | 39.56 dB / 0.996011 / 0.9458 / 85.16% | 51.14 dB / 0.999068 / 0.3208 / 94.43% |
| `s6_dense_multi_t_s1` | 65.52 dB / 0.999970 / 0.0149 / 99.89% | 65.53 dB / 0.999970 / 0.0149 / 99.89% | 77.28 dB / 0.999987 / 0.0041 / 100.00% | 75.90 dB / 0.999974 / 0.0198 / 100.00% |
| `s6_dense_multi_t_s3` | 21.29 dB / 0.954326 / 10.9738 / 74.46% | 21.26 dB / 0.954230 / 11.0176 / 74.43% | 27.82 dB / 0.988395 / 4.7090 / 79.42% | 45.98 dB / 0.999813 / 0.4407 / 95.95% |
| `s7_real_vivian` | 78.26 dB / 0.999992 / 0.0133 / 100.00% | 78.29 dB / 0.999992 / 0.0132 / 100.00% | 84.90 dB / 0.999999 / 0.0093 / 100.00% | 80.55 dB / 0.999994 / 0.0153 / 100.00% |

### 2D. Model `4.26_heavy` — 4-Way vs Official Zero-Pad PyTorch FP32 (`pad_unit=128`): Full-Frame vs 32px Interior Crop

| Scenario | `Neon f16+mip1` Full / Int32 | `Neon f32+mip1` Full / Int32 | `Neon f16+mip0` Full / Int32 | `Torch FP16` Full / Int32 | Pure Pad Delta (`T32 rep vs off`) Full / Int32 |
|---|---:|---:|---:|---:|---:|
| `s1_slowpan_anime` | 56.34 / 56.06 dB | 56.34 / 56.07 dB | 71.06 / 75.80 dB | 75.07 / 75.02 dB | 71.93 / 79.52 dB |
| `s2_dark_gradient` | 88.52 / 88.38 dB | 88.59 / 88.45 dB | 88.49 / 88.37 dB | 91.01 / 90.86 dB | 93.89 / 94.05 dB |
| `s3_highfreq_thinlines` | 16.06 / 16.35 dB | 16.10 / 16.38 dB | 16.43 / 16.78 dB | 39.36 / 39.44 dB | 17.67 / 18.20 dB |
| `s4a_heavy_grain_motion` | 25.60 / 25.87 dB | 25.60 / 25.87 dB | 26.93 / 27.20 dB | 46.03 / 46.29 dB | 28.60 / 28.92 dB |
| `s4b_full_white_noise` | 10.00 / 10.08 dB | 9.99 / 10.08 dB | 10.41 / 10.49 dB | 31.41 / 31.35 dB | 12.02 / 12.13 dB |
| `s5_extreme_hardcut` | 27.60 / 28.28 dB | 27.86 / 28.53 dB | 30.03 / 30.74 dB | 51.39 / 51.16 dB | 38.10 / 38.72 dB |
| `s6_dense_multi_t_s1` | 64.04 / 64.21 dB | 64.03 / 64.20 dB | 72.34 / 75.22 dB | 75.89 / 75.88 dB | 74.09 / 79.56 dB |
| `s6_dense_multi_t_s3` | 19.68 / 20.26 dB | 19.62 / 20.18 dB | 19.77 / 20.42 dB | 46.00 / 46.33 dB | 20.08 / 20.79 dB |
| `s7_real_vivian` | 75.56 / 76.68 dB | 75.56 / 76.69 dB | 78.32 / 81.31 dB | 80.55 / 80.49 dB | 79.40 / 83.73 dB |

### 2A. Model `4.25` — Pure MMA Accumulation Delta: `Neon f16+mip1 vs Neon f32+mip1` (`v0.5.1`)

| Scenario | PSNR (dB) | SSIM | f32 MAE | Max 8b LSB (f32 / q) | p99.99 8b LSB | 0-LSB % | <=1-LSB % | Max 10b LSB (f32) | p99.99 10b LSB | `ΔtL1` (8b LSB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s1_slowpan_anime` | **93.44** | 1.0000000 | 0.0000020 | 1.45 / 2 | 0.221 | 99.95% | 100.000% | 5.83 | 0.886 | 0.00051 |
| `s2_dark_gradient` | **115.25** | 1.0000000 | 0.0000008 | 0.02 / 1 | 0.008 | 99.98% | 100.000% | 0.06 | 0.032 | 0.00021 |
| `s3_highfreq_thinlines` | **34.86** | 0.9986207 | 0.0034669 | 255.00 / 255 | 177.482 | 79.56% | 89.548% | 1023.00 | 712.018 | 0.88404 |
| `s4b_full_white_noise` | **37.04** | 0.9695786 | 0.0169569 | 244.52 / 244 | 203.312 | 51.35% | 69.974% | 980.97 | 815.640 | 3.93089 |
| `s7_real_vivian` | **97.11** | 0.9999999 | 0.0000068 | 0.27 / 1 | 0.062 | 99.77% | 100.000% | 1.07 | 0.247 | 0.00173 |

### 2B. Model `4.25` — Pure `mip2` vs `box2x2` Delta: `Neon f16+mip1 vs Neon f16+mip0` (`v0.5.1`)

| Scenario | PSNR (dB) | SSIM | f32 MAE | Max 8b LSB (f32 / q) | p99.99 8b LSB | 0-LSB % | <=1-LSB % | Max 10b LSB (f32) | p99.99 10b LSB | `ΔtL1` (8b LSB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s1_slowpan_anime` | **60.04** | 0.9999810 | 0.0000482 | 50.64 / 50 | 13.680 | 99.42% | 99.824% | 203.15 | 54.879 | 0.01224 |
| `s2_dark_gradient` | **116.37** | 1.0000000 | 0.0000007 | 0.01 / 1 | 0.007 | 99.98% | 100.000% | 0.06 | 0.029 | 0.00017 |
| `s3_highfreq_thinlines` | **16.61** | 0.9052279 | 0.0470196 | 255.00 / 255 | 255.000 | 62.45% | 67.121% | 1023.00 | 1023.000 | 11.98719 |
| `s4b_full_white_noise` | **17.40** | 0.5354153 | 0.1351003 | 254.45 / 255 | 243.129 | 12.73% | 25.357% | 1020.81 | 975.375 | 27.75640 |
| `s7_real_vivian` | **85.94** | 0.9999990 | 0.0000175 | 2.52 / 3 | 0.496 | 99.43% | 100.000% | 10.12 | 1.991 | 0.00446 |

### 2C. Model `4.25` — 4-Way vs PyTorch FP32 (Pad-Matched Replicate-Pad `1088x1920`, Full-Frame)

| Scenario | `Neon f16+mip1 vs T32` PSNR / SSIM / `ΔtL1(8b)` / `<=1LSB` | `Neon f32+mip1 vs T32` PSNR / SSIM / `ΔtL1(8b)` / `<=1LSB` | `Neon f16+mip0 vs T32` PSNR / SSIM / `ΔtL1(8b)` / `<=1LSB` | `Torch FP16 vs T32` PSNR / SSIM / `ΔtL1(8b)` / `<=1LSB` |
|---|---|---|---|---|
| `s1_slowpan_anime` | 59.92 dB / 0.999969 / 0.0325 / 99.82% | 59.92 dB / 0.999969 / 0.0325 / 99.82% | 76.84 dB / 0.999988 / 0.0219 / 100.00% | 74.24 dB / 0.999964 / 0.0327 / 100.00% |
| `s2_dark_gradient` | 97.38 dB / 1.000000 / 0.0025 / 100.00% | 97.46 dB / 1.000000 / 0.0025 / 100.00% | 97.39 dB / 1.000000 / 0.0025 / 100.00% | 90.81 dB / 0.999999 / 0.0052 / 100.00% |
| `s3_highfreq_thinlines` | 18.72 dB / 0.934908 / 8.6319 / 68.60% | 18.81 dB / 0.935854 / 8.5155 / 68.73% | 18.76 dB / 0.942654 / 8.8788 / 68.28% | 41.00 dB / 0.999569 / 0.4681 / 93.33% |
| `s4b_full_white_noise` | 19.22 dB / 0.589987 / 25.1958 / 26.50% | 19.25 dB / 0.589137 / 25.2092 / 26.47% | 18.99 dB / 0.559225 / 26.1024 / 30.43% | 33.23 dB / 0.947363 / 5.6035 / 64.68% |
| `s7_real_vivian` | 82.46 dB / 0.999998 / 0.0110 / 100.00% | 82.56 dB / 0.999998 / 0.0108 / 100.00% | 84.90 dB / 0.999999 / 0.0095 / 100.00% | 80.34 dB / 0.999993 / 0.0155 / 100.00% |

### 2D. Model `4.25` — 4-Way vs Official Zero-Pad PyTorch FP32 (`pad_unit=128`): Full-Frame vs 32px Interior Crop

| Scenario | `Neon f16+mip1` Full / Int32 | `Neon f32+mip1` Full / Int32 | `Neon f16+mip0` Full / Int32 | `Torch FP16` Full / Int32 | Pure Pad Delta (`T32 rep vs off`) Full / Int32 |
|---|---:|---:|---:|---:|---:|
| `s1_slowpan_anime` | 59.80 / 59.48 dB | 59.80 / 59.48 dB | 72.96 / 74.67 dB | 74.20 / 74.18 dB | 75.30 / 79.19 dB |
| `s2_dark_gradient` | 91.34 / 91.44 dB | 91.32 / 91.43 dB | 91.32 / 91.43 dB | 90.81 / 90.66 dB | 92.43 / 92.61 dB |
| `s3_highfreq_thinlines` | 14.04 / 14.42 dB | 14.11 / 14.49 dB | 14.31 / 14.72 dB | 41.22 / 41.08 dB | 15.74 / 16.39 dB |
| `s4b_full_white_noise` | 18.42 / 19.05 dB | 18.44 / 19.09 dB | 18.02 / 18.51 dB | 32.70 / 32.54 dB | 21.50 / 24.02 dB |
| `s7_real_vivian` | 77.46 / 81.45 dB | 77.48 / 81.53 dB | 77.93 / 82.59 dB | 80.34 / 80.28 dB | 78.95 / 86.64 dB |

### 2A. Model `4.15_lite` — Pure MMA Accumulation Delta: `Neon f16+mip1 vs Neon f32+mip1` (`v0.5.1`)

| Scenario | PSNR (dB) | SSIM | f32 MAE | Max 8b LSB (f32 / q) | p99.99 8b LSB | 0-LSB % | <=1-LSB % | Max 10b LSB (f32) | p99.99 10b LSB | `ΔtL1` (8b LSB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s1_slowpan_anime` | **92.80** | 1.0000000 | 0.0000023 | 1.04 / 1 | 0.255 | 99.94% | 100.000% | 4.19 | 1.023 | 0.00059 |
| `s2_dark_gradient` | **117.05** | 1.0000000 | 0.0000008 | 0.01 / 1 | 0.004 | 99.98% | 100.000% | 0.03 | 0.015 | 0.00020 |
| `s3_highfreq_thinlines` | **37.73** | 0.9888496 | 0.0069249 | 255.00 / 255 | 254.996 | 82.11% | 92.496% | 1023.00 | 1022.986 | 1.76581 |
| `s4b_full_white_noise` | **32.17** | 0.9870668 | 0.0149111 | 213.67 / 213 | 117.863 | 20.62% | 45.645% | 857.19 | 472.840 | 3.70496 |
| `s7_real_vivian` | **89.44** | 0.9999991 | 0.0000101 | 1.96 / 2 | 0.338 | 99.69% | 100.000% | 7.86 | 1.354 | 0.00258 |

### 2B. Model `4.15_lite` — Pure `mip2` vs `box2x2` Delta: `Neon f16+mip1 vs Neon f16+mip0` (`v0.5.1`)

| Scenario | PSNR (dB) | SSIM | f32 MAE | Max 8b LSB (f32 / q) | p99.99 8b LSB | 0-LSB % | <=1-LSB % | Max 10b LSB (f32) | p99.99 10b LSB | `ΔtL1` (8b LSB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s1_slowpan_anime` | **65.70** | 0.9999950 | 0.0000234 | 41.40 / 41 | 7.297 | 99.62% | 99.923% | 166.09 | 29.274 | 0.00594 |
| `s2_dark_gradient` | **116.86** | 1.0000000 | 0.0000008 | 0.01 / 1 | 0.004 | 99.98% | 100.000% | 0.03 | 0.015 | 0.00020 |
| `s3_highfreq_thinlines` | **18.17** | 0.9071480 | 0.0476000 | 255.00 / 255 | 255.000 | 62.77% | 69.487% | 1023.00 | 1023.000 | 12.13606 |
| `s4b_full_white_noise` | **10.61** | 0.2177790 | 0.2348160 | 254.97 / 255 | 252.885 | 0.80% | 2.351% | 1022.87 | 1014.516 | 52.01102 |
| `s7_real_vivian` | **78.61** | 0.9999884 | 0.0000359 | 3.97 / 4 | 1.031 | 98.95% | 99.998% | 15.93 | 4.137 | 0.00908 |

### 2C. Model `4.15_lite` — 4-Way vs PyTorch FP32 (Pad-Matched Replicate-Pad `1088x1920`, Full-Frame)

| Scenario | `Neon f16+mip1 vs T32` PSNR / SSIM / `ΔtL1(8b)` / `<=1LSB` | `Neon f32+mip1 vs T32` PSNR / SSIM / `ΔtL1(8b)` / `<=1LSB` | `Neon f16+mip0 vs T32` PSNR / SSIM / `ΔtL1(8b)` / `<=1LSB` | `Torch FP16 vs T32` PSNR / SSIM / `ΔtL1(8b)` / `<=1LSB` |
|---|---|---|---|---|
| `s1_slowpan_anime` | 65.47 dB / 0.999984 / 0.0254 / 99.92% | 65.50 dB / 0.999984 / 0.0253 / 99.92% | 78.91 dB / 0.999989 / 0.0204 / 100.00% | 73.94 dB / 0.999961 / 0.0340 / 100.00% |
| `s2_dark_gradient` | 97.96 dB / 1.000000 / 0.0024 / 100.00% | 98.01 dB / 1.000000 / 0.0024 / 100.00% | 97.98 dB / 1.000000 / 0.0024 / 100.00% | 90.34 dB / 0.999999 / 0.0056 / 100.00% |
| `s3_highfreq_thinlines` | 20.24 dB / 0.937818 / 9.0975 / 71.52% | 20.24 dB / 0.937827 / 9.0792 / 71.65% | 19.59 dB / 0.918698 / 10.4344 / 74.11% | 38.08 dB / 0.996027 / 1.0168 / 93.36% |
| `s4b_full_white_noise` | 11.94 dB / 0.432880 / 42.5880 / 3.58% | 11.94 dB / 0.432602 / 42.6160 / 3.57% | 10.97 dB / 0.265698 / 49.5029 / 2.58% | 29.53 dB / 0.972118 / 5.1055 / 40.89% |
| `s7_real_vivian` | 77.54 dB / 0.999987 / 0.0152 / 100.00% | 77.75 dB / 0.999987 / 0.0148 / 100.00% | 82.92 dB / 0.999997 / 0.0101 / 100.00% | 79.56 dB / 0.999992 / 0.0167 / 100.00% |

### 2D. Model `4.15_lite` — 4-Way vs Official Zero-Pad PyTorch FP32 (`pad_unit=128`): Full-Frame vs 32px Interior Crop

| Scenario | `Neon f16+mip1` Full / Int32 | `Neon f32+mip1` Full / Int32 | `Neon f16+mip0` Full / Int32 | `Torch FP16` Full / Int32 | Pure Pad Delta (`T32 rep vs off`) Full / Int32 |
|---|---:|---:|---:|---:|---:|
| `s1_slowpan_anime` | 65.25 / 65.01 dB | 65.27 / 65.04 dB | 75.42 / 77.20 dB | 73.94 / 73.93 dB | 78.12 / 82.62 dB |
| `s2_dark_gradient` | 97.30 / 97.77 dB | 97.34 / 97.81 dB | 97.31 / 97.78 dB | 90.34 / 90.21 dB | 105.71 / 113.56 dB |
| `s3_highfreq_thinlines` | 19.48 / 20.09 dB | 19.49 / 20.09 dB | 18.98 / 19.81 dB | 39.78 / 40.18 dB | 25.58 / 27.97 dB |
| `s4b_full_white_noise` | 11.53 / 11.61 dB | 11.53 / 11.61 dB | 10.75 / 10.80 dB | 29.44 / 29.33 dB | 16.38 / 16.79 dB |
| `s7_real_vivian` | 73.64 / 76.49 dB | 73.73 / 76.67 dB | 74.92 / 79.72 dB | 79.55 / 79.46 dB | 75.66 / 82.80 dB |

### 2E. Transparent Spatial Root-Cause Breakdown — `s3_highfreq_thinlines` (`4.26`, `v0.5.1`)

| Comparison | Spatial Panel (`1920x1080`) | PSNR (dB) | f32 MAE | Max 8b LSB | 0-LSB % | <=1-LSB % |
|---|---|---:|---:|---:|---:|---:|
| Neon `f16+mip1` vs `f32+mip1` | `Left_1_2px_Credits_Grid` | **43.26** | 0.001105 | 231.87 | 88.86% | 97.052% |
| Neon `f16+mip1` vs `f32+mip1` | `Center_72spoke_Siemens_Star` | **52.70** | 0.000146 | 113.29 | 98.50% | 99.462% |
| Neon `f16+mip1` vs `f32+mip1` | `Right_Nyquist_Checkerboards` | **26.30** | 0.018485 | 255.00 | 35.91% | 57.498% |
| Neon `f16+mip1` vs `f16+mip0` | `Left_1_2px_Credits_Grid` | **16.52** | 0.045086 | 255.00 | 67.39% | 70.572% |
| Neon `f16+mip1` vs `f16+mip0` | `Center_72spoke_Siemens_Star` | **27.60** | 0.004172 | 255.00 | 96.45% | 96.871% |
| Neon `f16+mip1` vs `f16+mip0` | `Right_Nyquist_Checkerboards` | **12.63** | 0.136154 | 255.00 | 10.28% | 16.904% |
| Neon `f16+mip1` vs `T32 (rep)` | `Left_1_2px_Credits_Grid` | **18.38** | 0.033487 | 255.00 | 68.20% | 71.898% |
| Neon `f16+mip1` vs `T32 (rep)` | `Center_72spoke_Siemens_Star` | **28.74** | 0.003476 | 255.00 | 96.55% | 96.979% |
| Neon `f16+mip1` vs `T32 (rep)` | `Right_Nyquist_Checkerboards` | **12.45** | 0.141601 | 255.00 | 9.99% | 18.412% |
| Neon `f16+mip0` vs `T32 (rep)` | `Left_1_2px_Credits_Grid` | **18.79** | 0.030519 | 255.00 | 69.24% | 73.140% |
| Neon `f16+mip0` vs `T32 (rep)` | `Center_72spoke_Siemens_Star` | **30.07** | 0.002846 | 255.00 | 96.66% | 97.126% |
| Neon `f16+mip0` vs `T32 (rep)` | `Right_Nyquist_Checkerboards` | **11.85** | 0.154756 | 255.00 | 8.57% | 15.297% |
| `Torch FP16` vs `T32 (rep)` | `Left_1_2px_Credits_Grid` | **47.61** | 0.000647 | 247.90 | 91.07% | 98.213% |
| `Torch FP16` vs `T32 (rep)` | `Center_72spoke_Siemens_Star` | **57.00** | 0.000100 | 81.67 | 98.64% | 99.610% |
| `Torch FP16` vs `T32 (rep)` | `Right_Nyquist_Checkerboards` | **29.64** | 0.012999 | 255.00 | 38.50% | 62.067% |

### 2F. Transparent Breakdown — `s4a_heavy_grain_motion` (`4.26` & `4.26_heavy`, `v0.5.1`)

| Model | Comparison | PSNR (dB) | SSIM | f32 MAE | Max 8b LSB | `<=1-LSB %` | `ΔtL1` (8b LSB) |
|---|---|---:|---:|---:|---:|---:|---:|
| `4.26` | Neon `f16+mip1` vs `f32+mip1` | **42.15** | 0.992903 | 0.002070 | 127.14 | 93.00% | 0.4973 |
| `4.26` | Neon `f16+mip1` vs `f16+mip0` | **22.49** | 0.420402 | 0.051673 | 208.15 | 19.89% | 10.3049 |
| `4.26` | Neon `f16+mip1` vs `T32 (rep)` | **24.06** | 0.602926 | 0.037702 | 180.49 | 35.26% | 7.6197 |
| `4.26` | Neon `f32+mip1` vs `T32 (rep)` | **24.07** | 0.603715 | 0.037636 | 177.02 | 35.33% | 7.6070 |
| `4.26` | Neon `f16+mip0` vs `T32 (rep)` | **23.62** | 0.545581 | 0.042062 | 202.77 | 27.57% | 8.5088 |
| `4.26` | `Torch FP16` vs `T32 (rep)` | **39.97** | 0.988223 | 0.002904 | 105.54 | 90.46% | 0.6900 |
| `4.26_heavy` | Neon `f16+mip1` vs `f32+mip1` | **49.02** | 0.998097 | 0.000982 | 78.33 | 96.72% | 0.2438 |
| `4.26_heavy` | Neon `f16+mip1` vs `f16+mip0` | **26.70** | 0.724160 | 0.026258 | 171.05 | 39.26% | 5.5618 |
| `4.26_heavy` | Neon `f16+mip1` vs `T32 (rep)` | **27.23** | 0.756202 | 0.023779 | 170.33 | 43.38% | 5.0602 |
| `4.26_heavy` | Neon `f32+mip1` vs `T32 (rep)` | **27.23** | 0.755922 | 0.023800 | 169.52 | 43.34% | 5.0642 |
| `4.26_heavy` | Neon `f16+mip0` vs `T32 (rep)` | **30.31** | 0.876070 | 0.014161 | 159.76 | 60.24% | 3.1179 |
| `4.26_heavy` | `Torch FP16` vs `T32 (rep)` | **45.98** | 0.996156 | 0.001490 | 77.68 | 95.05% | 0.3666 |

## Part 3: Visual Proof Artifacts (`4.26`, `v0.5.1`)

Lossless PNGs saved under `visuals/` (`diff16x` full-frame 1920x1080 + 400% nearest-neighbor worst-patch 4-up side-by-side panels `[A | B | diff16x | diff64x]`):

| Comparison | Scenario | Worst Frame | Worst Pixel `(y, x)` | Worst `|A - B|` (8b LSB) | Crop Box `[y0, y1, x0, x1]` | Files |
|---|---|---:|---|---:|---|---|
| `f16_vs_f32_mip1` | `s1_slowpan_anime` | 0 | `[529, 831]` | **1.7579** | `[465, 593, 767, 895]` | `426_s1_slowpan_anime_f16_vs_f32_mip1_crop400_panel.png`, `426_s1_slowpan_anime_f16_vs_f32_mip1_diff16x.png` |
| `mip1_vs_mip0` | `s1_slowpan_anime` | 6 | `[513, 722]` | **37.8311** | `[449, 577, 658, 786]` | `426_s1_slowpan_anime_mip1_vs_mip0_crop400_panel.png`, `426_s1_slowpan_anime_mip1_vs_mip0_diff16x.png` |
| `f16_vs_f32_mip1` | `s2_dark_gradient` | 0 | `[810, 1479]` | **0.1076** | `[746, 874, 1415, 1543]` | `426_s2_dark_gradient_f16_vs_f32_mip1_crop400_panel.png`, `426_s2_dark_gradient_f16_vs_f32_mip1_diff16x.png` |
| `mip1_vs_mip0` | `s2_dark_gradient` | 3 | `[562, 661]` | **0.0221** | `[498, 626, 597, 725]` | `426_s2_dark_gradient_mip1_vs_mip0_crop400_panel.png`, `426_s2_dark_gradient_mip1_vs_mip0_diff16x.png` |
| `f16_vs_f32_mip1` | `s3_highfreq_thinlines` | 0 | `[493, 1709]` | **255.0000** | `[429, 557, 1645, 1773]` | `426_s3_highfreq_thinlines_f16_vs_f32_mip1_crop400_panel.png`, `426_s3_highfreq_thinlines_f16_vs_f32_mip1_diff16x.png` |
| `mip1_vs_mip0` | `s7_real_vivian` | 2 | `[1046, 1160]` | **3.5446** | `[952, 1080, 1096, 1224]` | `426_s7_real_vivian_mip1_vs_mip0_crop400_panel.png`, `426_s7_real_vivian_mip1_vs_mip0_diff16x.png` |

