# NeoRIFE Community Benchmark Report (NVIDIA GeForce RTX 5070 Ti Laptop GPU · sm_120)

- **Date (UTC)**: `2026-12-29T12:45:19.316642+00:00`
- **GPU**: `NVIDIA GeForce RTX 5070 Ti Laptop GPU` (`sm_120`, `46 SMs`, L2 `36864 KiB`, VRAM `12200 MiB`, Driver `621.40`)
- **Track / Clock Policy**: Track `B` (`track_b_default_boost`)
- **Resolution & Scale**: `1920x1080` (`scale=1.0`), Ring Buffer: `16 frames` (`video:even_30fps.mkv`)
- **Protocol**: `3` interleaved A/B/A/B rounds (round 0 dropped), `50` warmup + `300` timed samples/round, dual timers (`cudaEvent` GPU + `perf_counter` Host-sync), `250 ms` NVML telemetry.

## Weight Integrity (SHA-256)
| Model | File | SHA-256 (prefix 16) |
|---|---|---|
| `4.7` | `rife47.pth` | `6a8a825ab2750558` |
| `4.8.1` | `rife48.pth` | `7456a34db870a27d` |
| `4.15_lite` | `rife415_lite.pth` | `54fe3fb51efb880f` |
| `4.18` | `rife418.pth` | `955fc8b552417ae4` |
| `4.22_lite` | `rife422_lite.pth` | `43bcc14897c624b8` |
| `4.25` | `rife425.pth` | `6615790efd627772` |
| `4.25_heavy` | `rife425_heavy.safetensors` | `aaaac0230d26a38c` |
| `4.26` | `rife426.pth` | `f772aa3d9889b298` |
| `4.26_heavy` | `rife426_heavy.pth` | `b5029769651890b4` |

## Table 1: Sequential 2× Playback Latency (Median [IQR] / P95, Telemetry & Energy)
| Model | Backend | Encode Mode | Seq Host ms (Med [IQR] / P95) | Seq GPU ms (Med) | Synth Dynamic-t ms (Med) | Cold Init (s) | Avg Clock (MHz) | Power (W) | Energy (mJ/f) | Isothermal |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `4.7` | `neo_rife_f16` | `1x_encode_cached_seq` | **3.302** [0.177] / 3.697 | 3.276 | 3.250 | 0.142 | 2164 (±1054) | 154.8 | 511.0 | WARN |
| `4.7` | `neo_rife_f32` | `1x_encode_cached_seq` | **4.757** [0.201] / 5.066 | 4.733 | 4.601 | 0.065 | 2526 (±12) | 162.4 | 772.7 | PASS |
| `4.7` | `tas_fp16` | — | `N/A` (tas_kernels does not support 4.7) | — | — | — | — | — | — | — |
| `4.7` | `tas_int8` | — | `N/A` (tas_kernels does not support 4.7) | — | — | — | — | — | — | — |
| `4.7` | `neo_rife_trt` | `1x_encode_cached_seq` | **5.539** [0.090] / 5.923 | 5.516 | 5.334 | 82.300 | 2509 (±37) | 161.3 | 893.4 | WARN |
| `4.7` | `torch_fp16` | `2x_encode_stateless (unmodified Practical-RIFE FP16)` | **27.650** [0.519] / 28.424 | 27.584 | N/A (2x enc) | 0.128 | 2589 (±8) | 124.5 | 3442.3 | PASS |
| `4.8.1` | `neo_rife_f16` | `1x_encode_cached_seq` | **3.377** [0.091] / 3.684 | 3.354 | 3.289 | 0.067 | 2229 (±870) | 161.6 | 545.9 | WARN |
| `4.8.1` | `neo_rife_f32` | `1x_encode_cached_seq` | **4.748** [0.082] / 5.147 | 4.727 | 4.600 | 0.066 | 2514 (±142) | 160.6 | 762.4 | WARN |
| `4.8.1` | `tas_fp16` | — | `N/A` (tas_kernels does not support 4.8.1) | — | — | — | — | — | — | — |
| `4.8.1` | `tas_int8` | — | `N/A` (tas_kernels does not support 4.8.1) | — | — | — | — | — | — | — |
| `4.8.1` | `neo_rife_trt` | `1x_encode_cached_seq` | **5.542** [0.186] / 5.981 | 5.510 | 5.371 | 58.459 | 2528 (±22) | 158.8 | 879.8 | PASS |
| `4.8.1` | `torch_fp16` | `2x_encode_stateless (unmodified Practical-RIFE FP16)` | **27.609** [0.520] / 28.415 | 27.547 | N/A (2x enc) | 0.047 | 2592 (±8) | 123.9 | 3420.1 | PASS |
| `4.15_lite` | `neo_rife_f16` | `1x_encode_cached_seq` | **2.415** [0.064] / 2.749 | 2.390 | 2.217 | 0.046 | 2240 (±675) | 161.5 | 390.0 | WARN |
| `4.15_lite` | `neo_rife_f32` | `1x_encode_cached_seq` | **3.306** [0.102] / 3.582 | 3.283 | 2.949 | 0.044 | 2361 (±683) | 160.2 | 529.6 | WARN |
| `4.15_lite` | `tas_fp16` | `1x_encode_pair+flow` | **3.092** [0.057] / 3.398 | 3.048 | 2.833 | 0.155 | 2456 (±195) | 135.9 | 420.1 | WARN |
| `4.15_lite` | `tas_int8` | — | `N/A` (ValueError: int8=True: no value rang) | — | — | — | — | — | — | — |
| `4.15_lite` | `neo_rife_trt` | `1x_encode_cached_seq` | **4.603** [0.142] / 4.946 | 4.573 | 4.131 | 62.511 | 2465 (±198) | 155.5 | 715.9 | WARN |
| `4.15_lite` | `torch_fp16` | `2x_encode_stateless (unmodified Practical-RIFE FP16)` | **26.486** [0.636] / 27.405 | 26.421 | N/A (2x enc) | 0.037 | 2587 (±0) | 122.0 | 3230.8 | PASS |
| `4.18` | `neo_rife_f16` | `1x_encode_cached_seq` | **4.005** [0.127] / 4.345 | 3.970 | 3.457 | 0.167 | 2240 (±802) | 157.4 | 630.4 | WARN |
| `4.18` | `neo_rife_f32` | `1x_encode_cached_seq` | **5.530** [0.189] / 5.879 | 5.500 | 4.767 | 0.075 | 2524 (±8) | 165.5 | 915.4 | PASS |
| `4.18` | `tas_fp16` | `1x_encode_pair+flow` | **5.426** [0.121] / 5.822 | 5.369 | 4.754 | 0.041 | 2507 (±593) | 141.9 | 769.8 | WARN |
| `4.18` | `tas_int8` | — | `N/A` (ValueError: int8=True: no value rang) | — | — | — | — | — | — | — |
| `4.18` | `neo_rife_trt` | `1x_encode_cached_seq` | **7.036** [0.207] / 7.434 | 7.009 | 5.920 | 0.319 | 2532 (±8) | 159.8 | 1124.6 | PASS |
| `4.18` | `torch_fp16` | `2x_encode_stateless (unmodified Practical-RIFE FP16)` | **37.134** [0.541] / 37.949 | 37.062 | N/A (2x enc) | 0.058 | 2595 (±0) | 121.2 | 4500.8 | PASS |
| `4.22_lite` | `neo_rife_f16` | `1x_encode_cached_seq` | **2.347** [0.082] / 2.617 | 2.324 | 2.182 | 0.070 | 1822 (±1268) | 106.4 | 249.7 | WARN |
| `4.22_lite` | `neo_rife_f32` | `1x_encode_cached_seq` | **3.161** [0.080] / 3.443 | 3.140 | 2.885 | 0.068 | 2309 (±810) | 157.0 | 496.2 | WARN |
| `4.22_lite` | `tas_fp16` | `1x_encode_pair+flow` | **3.002** [0.134] / 3.274 | 2.959 | 2.661 | 0.042 | 2441 (±487) | 127.4 | 382.6 | WARN |
| `4.22_lite` | `tas_int8` | — | `N/A` (ValueError: int8=True: no value rang) | — | — | — | — | — | — | — |
| `4.22_lite` | `neo_rife_trt` | `1x_encode_cached_seq` | **4.508** [0.138] / 4.835 | 4.483 | 4.074 | 63.359 | 2473 (±487) | 148.3 | 668.6 | WARN |
| `4.22_lite` | `torch_fp16` | `2x_encode_stateless (unmodified Practical-RIFE FP16)` | **27.528** [0.556] / 28.320 | 27.455 | N/A (2x enc) | 0.051 | 2595 (±0) | 122.1 | 3362.1 | PASS |
| `4.25` | `neo_rife_f16` | `1x_encode_cached_seq` | **2.298** [0.050] / 2.579 | 2.277 | 2.082 | 0.084 | 2181 (±967) | 155.4 | 357.2 | WARN |
| `4.25` | `neo_rife_f32` | `1x_encode_cached_seq` | **3.036** [0.089] / 3.348 | 3.022 | 2.727 | 0.102 | 2293 (±1072) | 151.1 | 458.6 | WARN |
| `4.25` | `tas_fp16` | `1x_encode_pair+flow` | **2.748** [0.079] / 3.028 | 2.707 | 2.405 | 0.059 | 2399 (±574) | 123.4 | 339.1 | WARN |
| `4.25` | `tas_int8` | — | `N/A` (ValueError: int8=True: no value rang) | — | — | — | — | — | — | — |
| `4.25` | `neo_rife_trt` | `1x_encode_cached_seq` | **4.408** [0.324] / 4.697 | 4.376 | 3.954 | 72.310 | 2537 (±23) | 138.6 | 610.8 | WARN |
| `4.25` | `torch_fp16` | `2x_encode_stateless (unmodified Practical-RIFE FP16)` | **31.669** [0.755] / 32.812 | 31.593 | N/A (2x enc) | 0.065 | 2595 (±8) | 117.7 | 3727.4 | PASS |
| `4.25_heavy` | `neo_rife_f16` | `1x_encode_cached_seq` | **5.055** [0.201] / 5.422 | 5.020 | 4.856 | 0.207 | 2372 (±112) | 151.5 | 765.9 | WARN |
| `4.25_heavy` | `neo_rife_f32` | `1x_encode_cached_seq` | **7.341** [0.233] / 7.751 | 7.287 | 7.091 | 0.205 | 2528 (±8) | 159.5 | 1170.7 | PASS |
| `4.25_heavy` | `tas_fp16` | `1x_encode_pair+flow` | **6.763** [0.203] / 7.193 | 6.700 | 6.544 | 0.138 | 2546 (±23) | 139.6 | 944.0 | PASS |
| `4.25_heavy` | `tas_int8` | — | `N/A` (ValueError: int8=True: no value rang) | — | — | — | — | — | — | — |
| `4.25_heavy` | `neo_rife_trt` | `1x_encode_cached_seq` | **7.377** [0.221] / 7.773 | 7.346 | 6.911 | 75.279 | 2517 (±30) | 160.4 | 1183.3 | PASS |
| `4.25_heavy` | `torch_fp16` | `2x_encode_stateless (unmodified Practical-RIFE FP16)` | **38.201** [0.577] / 39.249 | 38.128 | N/A (2x enc) | 0.168 | 2585 (±510) | 124.5 | 4757.6 | WARN |
| `4.26` | `neo_rife_f16` | `1x_encode_cached_seq` | **2.295** [0.074] / 2.566 | 2.274 | 2.080 | 0.077 | 2327 (±975) | 159.0 | 364.9 | WARN |
| `4.26` | `neo_rife_f32` | `1x_encode_cached_seq` | **3.017** [0.089] / 3.317 | 2.994 | 2.731 | 0.074 | 2331 (±822) | 152.7 | 460.7 | WARN |
| `4.26` | `tas_fp16` | `1x_encode_pair+flow` | **2.754** [0.107] / 3.021 | 2.708 | 2.402 | 0.040 | 2420 (±525) | 128.5 | 354.0 | WARN |
| `4.26` | `tas_int8` | `1x_encode_pair+flow` | **2.352** [0.074] / 2.678 | 2.315 | 2.080 | 0.124 | 2217 (±893) | 142.0 | 334.0 | WARN |
| `4.26` | `neo_rife_trt` | `1x_encode_cached_seq` | **4.421** [0.275] / 4.689 | 4.398 | 3.971 | 74.922 | 2540 (±22) | 136.2 | 602.2 | WARN |
| `4.26` | `torch_fp16` | `2x_encode_stateless (unmodified Practical-RIFE FP16)` | **31.624** [0.791] / 32.762 | 31.552 | N/A (2x enc) | 0.054 | 2595 (±0) | 117.7 | 3721.5 | PASS |
| `4.26_heavy` | `neo_rife_f16` | `1x_encode_cached_seq` | **3.017** [0.201] / 3.311 | 3.002 | 2.651 | 0.094 | 2217 (±582) | 153.3 | 462.6 | WARN |
| `4.26_heavy` | `neo_rife_f32` | `1x_encode_cached_seq` | **3.741** [0.077] / 4.011 | 3.720 | 3.308 | 0.081 | 2522 (±22) | 156.0 | 583.5 | PASS |
| `4.26_heavy` | `tas_fp16` | `1x_encode_pair+flow` | **3.790** [0.319] / 4.267 | 3.714 | 3.354 | 0.053 | 2561 (±38) | 135.4 | 513.1 | WARN |
| `4.26_heavy` | `tas_int8` | — | `N/A` (ValueError: int8=True: no value rang) | — | — | — | — | — | — | — |
| `4.26_heavy` | `neo_rife_trt` | `1x_encode_cached_seq` | **6.385** [0.193] / 6.737 | 6.345 | 5.363 | 82.702 | 2543 (±8) | 158.6 | 1012.8 | PASS |
| `4.26_heavy` | `torch_fp16` | `2x_encode_stateless (unmodified Practical-RIFE FP16)` | **40.845** [0.758] / 41.930 | 40.764 | N/A (2x enc) | 0.060 | 2595 (±8) | 140.6 | 5741.2 | PASS |
