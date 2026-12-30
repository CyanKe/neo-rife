# NeoRIFE Community Benchmark Report (NVIDIA GeForce RTX 5070 Ti Laptop GPU · sm_120)

- **Date (UTC)**: `2026-12-29T12:46:23.236616+00:00`
- **GPU**: `NVIDIA GeForce RTX 5070 Ti Laptop GPU` (`sm_120`, `46 SMs`, L2 `36864 KiB`, VRAM `12200 MiB`, Driver `621.40`)
- **Track / Clock Policy**: Track `B` (`track_b_default_boost`)
- **Resolution & Scale**: `1920x1080` (`scale=1.0`), Ring Buffer: `16 frames` (`video:even_30fps.mkv`)
- **Protocol**: `3` interleaved A/B/A/B rounds (round 0 dropped), `50` warmup + `300` timed samples/round, dual timers (`cudaEvent` GPU + `perf_counter` Host-sync), `250 ms` NVML telemetry.

## Weight Integrity (SHA-256)
| Model | File | SHA-256 (prefix 16) |
|---|---|---|
| `4.18` | `rife418.pth` | `955fc8b552417ae4` |

## Table 1: Sequential 2× Playback Latency (Median [IQR] / P95, Telemetry & Energy)
| Model | Backend | Encode Mode | Seq Host ms (Med [IQR] / P95) | Seq GPU ms (Med) | Synth Dynamic-t ms (Med) | Cold Init (s) | Avg Clock (MHz) | Power (W) | Energy (mJ/f) | Isothermal |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `4.18` | `neo_rife_f16` | `1x_encode_cached_seq` | **4.005** [0.127] / 4.345 | 3.970 | 3.457 | 0.167 | 2240 (±802) | 157.4 | 630.4 | WARN |
| `4.18` | `neo_rife_f32` | `1x_encode_cached_seq` | **5.530** [0.189] / 5.879 | 5.500 | 4.767 | 0.075 | 2524 (±8) | 165.5 | 915.4 | PASS |
| `4.18` | `neo_rife_trt` | `1x_encode_cached_seq` | **7.036** [0.207] / 7.434 | 7.009 | 5.920 | 0.319 | 2532 (±8) | 159.8 | 1124.6 | PASS |
