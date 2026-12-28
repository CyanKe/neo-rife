# NeoRIFE

**Zero-PyTorch · Zero-CuPy · NVIDIA TensorRT FP16 + CUDA Graph & Apple Silicon Native Metal/MPSGraph**

NeoRIFE is a lightweight, MIT-licensed RIFE (v4.17–v4.26+) inference engine engineered for maximum throughput, sub-pixel temporal stability, and minimal VRAM footprint across **NVIDIA GPUs (`sm_75`–`sm_120`)** and **Apple Silicon (M1–M4+, Metal / MPSGraph)**. It ships precompiled multi-architecture CUDA kernels (`sm_75`..`sm_120` + PTX) and a **73 KB** native `arm64` macOS Metal/MPSGraph library — so users never need `nvcc`, Visual Studio, Xcode, PyTorch, or MLX.

- **Zero PyTorch / Zero CuPy runtime**: uses pure `cuda-python` (driver + runtime) + `tensorrt` bindings.
- **Direct `.pth` / `.pkl` / `.safetensors` / `.onnx` loading**: strictly allow-listed zip unpickler and zero-dependency safetensors reader with automatic architecture detection (`c_enc`, `c_feat`, `n_blocks`, `scales`, `modulo`, `LeakyRelu`/`PRelu`).
- **Algebraic graph optimization**: folds residual `Mul`/`beta` directly into Conv weights, prunes dead `lastconv` channels to 20 (`5×4`), and rewrites `encode.cnn3` `ConvTranspose(4×4, s=2, p=1)` into `Conv(3×3, s=1, p=1) + DepthToSpace(2, CRD)` — shrinking the encoder engine from **75.9 MB to 0.33 MB** and cutting encoder latency in half.
- **FP32 coordinates & accumulation**: FP16 intermediate storage with FP32 warp coordinates, bilinear sampling, and sigmoid blending eliminates slow-pan flickering/shimmering.
- **Zero-allocation arbitrary resolution IO**: edge-clamped padding (`H_orig × W_orig → H_pad × W_pad`) and output cropping (`H_pad × W_pad → H_orig × W_orig`) are fused directly into the `NCHW f32`, `NHWC f32`, and `RGB24 u8` CUDA kernels.
- **Dual-purpose distribution**: installable via `pip install neo-rife` (Python SDK + `neo-rife` CLI) **and** directly usable via `git clone` into `ComfyUI/custom_nodes/neo-rife`.

---

## Benchmarks

### RTX 2060 (6 GB, Turing `sm_75`) vs `vs-mlrt`

| Pipeline | Speedup vs `vs-mlrt` | Notes |
| --- | :---: | --- |
| `vs-mlrt` TensorRT FP16 (baseline) | 1.0× | Monolithic engine with `GridSample` + `Resize` |
| **NeoRIFE** (split pure-conv TRT + fused CUDA + CUDA Graph) | **13.2×** | Fits comfortably in 6 GB VRAM via adaptive workspace |

### RTX 5070 Ti Laptop GPU (12 GB, Blackwell `sm_120`) vs ComfyUI Practical-RIFE

| Metric | ComfyUI Practical-RIFE (PyTorch) | **NeoRIFE** (TRT FP16 + CUDA Graph) | Gain |
| --- | :---: | :---: | :---: |
| Inference throughput (1080p) | 1.0× | **4.83×** | **4.83× faster** |
| Slow-pan temporal PSNR | baseline | **+11.1 dB** | Dramatically less shimmering |

### Apple M3 MacBook Air (10-Core GPU, 16 GB, Fanless) — Native Metal/MPSGraph vs MLX

| Model & Resolution | MLX + Custom Metal | **NeoRIFE Native MPSGraph + Metal (73 KB)** | Speedup vs MLX | 2× Output FPS |
| --- | :---: | :---: | :---: | :---: |
| `4.22_lite` 720p `s=1.0` | 43.48 ms | **20.60 ms** (`synth 19.01 ms`) | **2.11×** | **97.1 fps** |
| `4.22_lite` 1080p `s=1.0` | 94.87 ms | **43.73 ms** (`synth 40.13 ms`) | **2.17×** | **45.7 fps** |
| `4.22_lite` 1080p `s=0.5` | 25.01 ms | **12.50 ms** (`synth 11.59 ms`) | **2.00×** | **160.0 fps** |
| `4.26` 1080p `s=1.0` | 93.89 ms | **41.15 ms** (`synth 37.65 ms`) | **2.28×** | **48.6 fps** |
| `4.26` 1080p `s=0.5` | — | **11.14 ms** (`synth 10.34 ms`) | — | **179.5 fps** |
| `4.26_heavy` 1080p `s=0.5` | — | **15.62 ms** (`synth 13.71 ms`) | — | **128.0 fps** |

*(Compiles in `12–33 ms` on-device via macOS built-in `MetalPerformanceShadersGraph`; zero PyTorch, zero MLX, zero Xcode.)*

*(No third-party weights are bundled. Supply your own MIT-licensed Practical-RIFE `.pth`, `.safetensors`, or `.onnx` files.)*

---

## Installation

### Python SDK & CLI

```bash
# NVIDIA GPUs (Windows / Linux, sm_75 .. sm_120)
pip install neo-rife[cuda]

# Apple Silicon (macOS arm64 — zero extra ML deps!)
pip install neo-rife
```

On Windows, if TensorRT DLLs (`nvinfer_10.dll`, etc.) are stored outside `PATH` or `site-packages/tensorrt_libs`, set `NEO_RIFE_TRT_PATH` to a `;`-separated list of directories.

### ComfyUI Custom Node

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/CyanKe/neo-rife.git
pip install -e neo-rife[cuda]
```

The root `__init__.py` exports `NODE_CLASS_MAPPINGS` (`NeoRifeVFI`) without leaking into `site-packages` when installed as a wheel. `NeoRifeVFI` supports zero-copy CUDA `[N, H, W, 3]` NHWC tensors or CPU streaming (<350 MB VRAM) and optional scene-cut frame freezing.

---

## Quick Start

### Python API

```python
import numpy as np
from neo_rife import NeoRife

with NeoRife("rife426.pth", scale="auto") as rife:
    frame0 = np.zeros((1080, 1920, 3), dtype=np.uint8)
    frame1 = np.zeros((1080, 1920, 3), dtype=np.uint8)
    mid = rife.interpolate_pair(frame0, frame1, timesteps=0.5)
    # Multiple intermediate frames reuse encoder features automatically:
    mids = rife.interpolate_pair(frame0, frame1, timesteps=[0.25, 0.5, 0.75])
    # Optional per-pixel 2D float32 timestep map (e.g. spatially varying motion):
    t_map = np.full((1080, 1920), 0.5, dtype=np.float32)
    mid_custom = rife.interpolate_pair(frame0, frame1, timesteps=0.5, t_map=t_map)
    # Streaming sequence generator (1 encoder pass per input frame, constant VRAM):
    for out_frame in rife.interpolate_sequence([frame0, frame1], multiplier=2):
        pass
```

Also accepts:
- `np.ndarray` (`[H, W, 3]` `uint8` / `float32`, or `[3, H, W]` `float32`)
- CUDA arrays implementing `__cuda_array_interface__` (CuPy / Numba CUDA)
- PyTorch tensors (`torch.Tensor`, zero-copy directly on `torch.cuda.current_stream()` when on CUDA)

### CLI

```bash
neo-rife -i input.mp4 -o output_60fps.mp4 -m rife422_lite.pth -x 2 --scale auto
```

Uses `ffprobe` + `ffmpeg` rawvideo pipes with automatic `h264_nvenc` → `libx264` fallback and audio stream copy.

---

## Supported Architectures

| Preset | `c_enc` | `c_feat` | Scales | Modulo | Vectorized Kernel |
| --- | :---: | :---: | :---: | :---: | :---: |
| `4.17_lite` | 4 | 0 | `(8, 4, 2, 1)` | 32 | `c4` (`uint2`) |
| `4.22_lite` / `4.25_lite` | 4 | 8 | `(8, 4, 2, 1)` | 32 | `c4` (`uint2`) |
| `4.22` | 8 | 8 | `(8, 4, 2, 1)` | 32 | `c8` (`uint4`) |
| `4.25` / `4.26` | 4 | 8 | `(16, 8, 4, 2, 1)` | 64 | `c4` (`uint2`) |
| `4.25_heavy` / `4.26_heavy` | 16 | 8 | `(16, 8, 4, 2, 1)` | 64 | `c16` (`2× uint4`) |

Any other RIFE v4.x checkpoint (including `PRelu` 4.15/4.16 variants) is auto-detected by `infer_spec_from_state_dict()` and falls back to the generic planar CUDA kernels.

## Roadmap

- **v0.1.0**: Pure `cuda-python` + TensorRT FP16 + CUDA Graph backend (`sm_75`–`sm_120`), Python SDK, CLI, ComfyUI node.
- **v0.2.0**: Native Apple Silicon Metal + MPSGraph backend (73 KB `arm64` dylib, zero MLX/PyTorch/Xcode).

## License

MIT License — see [LICENSE](LICENSE). Includes upstream Practical-RIFE MIT attribution.
