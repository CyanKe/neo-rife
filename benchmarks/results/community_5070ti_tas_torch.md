# NeoRIFE Community Benchmark Report (NVIDIA GeForce RTX 5070 Ti Laptop GPU · sm_120)

- **Date (UTC)**: `2026-12-29T12:52:56.718433+00:00`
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
| `4.7` | `tas_fp16` | — | `N/A` (tas_kernels does not support 4.7) | — | — | — | — | — | — | — |
| `4.7` | `tas_int8` | — | `N/A` (tas_kernels does not support 4.7) | — | — | — | — | — | — | — |
| `4.7` | `torch_fp16` | `2x_encode_stateless (unmodified Practical-RIFE FP16)` | **27.650** [0.519] / 28.424 | 27.584 | N/A (2x enc) | 0.128 | 2589 (±8) | 124.5 | 3442.3 | PASS |
| `4.8.1` | `tas_fp16` | — | `N/A` (tas_kernels does not support 4.8.1) | — | — | — | — | — | — | — |
| `4.8.1` | `tas_int8` | — | `N/A` (tas_kernels does not support 4.8.1) | — | — | — | — | — | — | — |
| `4.8.1` | `torch_fp16` | `2x_encode_stateless (unmodified Practical-RIFE FP16)` | **27.609** [0.520] / 28.415 | 27.547 | N/A (2x enc) | 0.047 | 2592 (±8) | 123.9 | 3420.1 | PASS |
| `4.15_lite` | `tas_fp16` | `1x_encode_pair+flow` | **3.092** [0.057] / 3.398 | 3.048 | 2.833 | 0.155 | 2456 (±195) | 135.9 | 420.1 | WARN |
| `4.15_lite` | `tas_int8` | — | `N/A` (ValueError: int8=True: no value rang) | — | — | — | — | — | — | — |
| `4.15_lite` | `torch_fp16` | `2x_encode_stateless (unmodified Practical-RIFE FP16)` | **26.486** [0.636] / 27.405 | 26.421 | N/A (2x enc) | 0.037 | 2587 (±0) | 122.0 | 3230.8 | PASS |
| `4.18` | `tas_fp16` | `1x_encode_pair+flow` | **5.426** [0.121] / 5.822 | 5.369 | 4.754 | 0.041 | 2507 (±593) | 141.9 | 769.8 | WARN |
| `4.18` | `tas_int8` | — | `N/A` (ValueError: int8=True: no value rang) | — | — | — | — | — | — | — |
| `4.18` | `torch_fp16` | `2x_encode_stateless (unmodified Practical-RIFE FP16)` | **37.134** [0.541] / 37.949 | 37.062 | N/A (2x enc) | 0.058 | 2595 (±0) | 121.2 | 4500.8 | PASS |
| `4.22_lite` | `tas_fp16` | `1x_encode_pair+flow` | **3.002** [0.134] / 3.274 | 2.959 | 2.661 | 0.042 | 2441 (±487) | 127.4 | 382.6 | WARN |
| `4.22_lite` | `tas_int8` | — | `N/A` (ValueError: int8=True: no value rang) | — | — | — | — | — | — | — |
| `4.22_lite` | `torch_fp16` | `2x_encode_stateless (unmodified Practical-RIFE FP16)` | **27.528** [0.556] / 28.320 | 27.455 | N/A (2x enc) | 0.051 | 2595 (±0) | 122.1 | 3362.1 | PASS |
| `4.25` | `tas_fp16` | `1x_encode_pair+flow` | **2.748** [0.079] / 3.028 | 2.707 | 2.405 | 0.059 | 2399 (±574) | 123.4 | 339.1 | WARN |
| `4.25` | `tas_int8` | — | `N/A` (ValueError: int8=True: no value rang) | — | — | — | — | — | — | — |
| `4.25` | `torch_fp16` | `2x_encode_stateless (unmodified Practical-RIFE FP16)` | **31.669** [0.755] / 32.812 | 31.593 | N/A (2x enc) | 0.065 | 2595 (±8) | 117.7 | 3727.4 | PASS |
| `4.25_heavy` | `tas_fp16` | `1x_encode_pair+flow` | **6.763** [0.203] / 7.193 | 6.700 | 6.544 | 0.138 | 2546 (±23) | 139.6 | 944.0 | PASS |
| `4.25_heavy` | `tas_int8` | — | `N/A` (ValueError: int8=True: no value rang) | — | — | — | — | — | — | — |
| `4.25_heavy` | `torch_fp16` | `2x_encode_stateless (unmodified Practical-RIFE FP16)` | **38.201** [0.577] / 39.249 | 38.128 | N/A (2x enc) | 0.168 | 2585 (±510) | 124.5 | 4757.6 | WARN |
| `4.26` | `tas_fp16` | `1x_encode_pair+flow` | **2.754** [0.107] / 3.021 | 2.708 | 2.402 | 0.040 | 2420 (±525) | 128.5 | 354.0 | WARN |
| `4.26` | `tas_int8` | `1x_encode_pair+flow` | **2.352** [0.074] / 2.678 | 2.315 | 2.080 | 0.124 | 2217 (±893) | 142.0 | 334.0 | WARN |
| `4.26` | `torch_fp16` | `2x_encode_stateless (unmodified Practical-RIFE FP16)` | **31.624** [0.791] / 32.762 | 31.552 | N/A (2x enc) | 0.054 | 2595 (±0) | 117.7 | 3721.5 | PASS |
| `4.26_heavy` | `tas_fp16` | `1x_encode_pair+flow` | **3.790** [0.319] / 4.267 | 3.714 | 3.354 | 0.053 | 2561 (±38) | 135.4 | 513.1 | WARN |
| `4.26_heavy` | `tas_int8` | — | `N/A` (ValueError: int8=True: no value rang) | — | — | — | — | — | — | — |
| `4.26_heavy` | `torch_fp16` | `2x_encode_stateless (unmodified Practical-RIFE FP16)` | **40.845** [0.758] / 41.930 | 40.764 | N/A (2x enc) | 0.060 | 2595 (±8) | 140.6 | 5741.2 | PASS |
