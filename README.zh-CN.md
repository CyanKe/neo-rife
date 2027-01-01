<p align="center">
  <img src="docs/assets/banner.webp" alt="NeonRIFE Banner" width="100%">
</p>

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b> · <a href="https://cyanke.github.io/neon-rife/">在线交互展示页</a> · <a href="benchmarks/results/f16_audit/audit_summary.md">v0.5.1 白盒数值审计</a>
</p>

# NeonRIFE

**Clean-Room 原创 MIT 协议 RIFE 4.x 视频补帧引擎 — 无需 PyTorch 与 TensorRT（支持 NVIDIA RTX 20–50 / T4 / L4 / A100 / H100 与 Apple Silicon）**

> **品牌统一与消歧说明**：项目已正式更名为 **NeonRIFE**（GitHub 仓库：[`CyanKe/neon-rife`](https://github.com/CyanKe/neon-rife) · Python 包与核心类：`neon-rife` / `neon_rife` / `NeonRife` · 环境变量：`NEON_RIFE_*`，向后兼容读取旧 `NEO_RIFE_*`）。本项目是面向官方 **Practical-RIFE 4.x**（`4.7`–`4.26_heavy`）的底层原生 CUDA & Metal 引擎，与 `55ai` 的 `NeoRIFE 1.5` ONNX 权重无关。

**NeonRIFE v0.5.1** *（内核版本 `2f8e916`）* 是面向 **NVIDIA Tensor Core 显卡（RTX 20/30/40/50、Tesla T4、L4、A100、H100）** 与 **Apple Silicon（M1–M4+）** 的独立 RIFE 4.x 视频补帧引擎。用预编译融合内核替代动辄数 GB 的 PyTorch 环境和漫长的 TensorRT 建引擎等待——CUDA 上下文就绪后加载模型 **`<0.2 s`**（新进程冷启含 CUDA 初始化约 `~0.9 s`），一套引擎动态跑完全部 **15 款官方 Practical-RIFE 4.x 权重**、任意 `(H, W)` 分辨率以及任意时间戳 `t` / 逐像素 `t_map`。Apple Silicon 内置 **73 KB** 原生 `Metal / MPSGraph` 动态库。

📊 **在线速度 / 能效 / 帕累托展示页**：[cyanke.github.io/neon-rife](https://cyanke.github.io/neon-rife/) · 🔬 **692.5B 白盒数值审计**：[`audit_summary.md`](benchmarks/results/f16_audit/audit_summary.md) · 🧪 **同进程交错复现脚本**：[`benchmarks/eval_final_interleaved.py`](benchmarks/eval_final_interleaved.py)

<details>
<summary>🎨 技术科普漫画：NeonRIFE 如何逼近硬件 Roofline（第 1–4 话全套：底层原理 + 白盒审计 + 跨卡实测）</summary>

| 第 1 话 | 第 2 话 |
| :---: | :---: |
| ![第 1 话 (中文)](docs/figure/comic%231_zh.jpeg) | ![第 2 话 (中文)](docs/figure/comic%232_zh.jpeg) |
| **第 3 话** | **第 4 话** |
| ![第 3 话 (中文)](docs/figure/comic%233_zh.jpeg) | ![第 4 话 (中文)](docs/figure/comic%234_zh.jpeg) |

<details>
<summary>Switch to English Comic Edition (Episodes 1–4)</summary>

| Episode 1 (EN) | Episode 2 (EN) |
| :---: | :---: |
| ![Episode 1 (EN)](docs/figure/comic%231_en.jpeg) | ![Episode 2 (EN)](docs/figure/comic%232_en.jpeg) |
| **Episode 3 (EN)** | **Episode 4 (EN)** |
| ![Episode 3 (EN)](docs/figure/comic%233_en.jpeg) | ![Episode 4 (EN)](docs/figure/comic%234_en.jpeg) |

</details>

</details>

---

## v0.5.1 核心特性

- **极简依赖、免编译即开即用**：`pip install neon-rife[cuda]` 仅需 `cuda-python` + `numpy`（RTX 20–50 / T4 / L4 / A100 / H100 无需 PyTorch / TensorRT / ONNX / CuPy）。热上下文模型加载 **`<0.2 s`**（新进程冷启 `~0.9 s`，对比 TRT `58–113 s` 建引擎），切换动态分辨率仅 `8–20 ms`，`RifeSpec` 自动识别全部 15 款 `.pth / .pkl / .safetensors` 拓扑。
- **Turing (`sm_75`) 原生免 TRT Tensor Core 支持**：闭源 `tas-kernels` 仅面向 RTX 30+，`libaji v0.35.1` 的内置免编译 CUDA 核也不支持 `sm_75`（RTX 20 系需回退 TensorRT / TRT-RTX 建引擎，且仓库无开源许可证）；NeonRIFE 以 MIT 协议在 Turing 上直接零 TensorRT 原生跑预编译 Tensor Core 融合核。在 **RTX 2060 Laptop (110W)** 上，NeonRIFE v0.5.1 领先同机 TensorRT 10.16 **`1.84×–2.76×`**、领先 PyTorch FP16 **`6.3×–14.6×`**，在 `4.25_heavy` 上整帧有效算力最高达到本卡 cuBLAS 8192² `FP32-acc` 峰值的 **`75.6%`**（原生 `FP16-acc` 硅片峰值的 `40.1%`；`4.26` / `4.26_heavy` 为 cuBLAS 峰值的 `52.6%` / `48.1%`），并内置非 TC 显卡（GTX 16 系）自动守卫。
- **零编译 Micro-Autotuner（`tactics_v5.json`）**：首次按 `(GPU, 形状)` 在预编译候选核中实测选优仅 `35–140 ms`（缓存命中 `0.0 ms`），自适应从笔记本卡、72W L4 到 108-SM A100。
- **严格 FP32 空间精度护栏与透明开关**：即便在默认 `acc_mode="fp16"` 下，Warp 坐标、双线性权重、光流累加、Split-K 归约与终局混合均严格保持 FP32；1/2 分辨率粗层 Mipmap 采样（`mip2`）可随时通过 `NEON_RIFE_COARSE_MIP=0` 关闭。

<details>
<summary>⚙️ 底层架构与 CUDA 内核细节（面向 GPU / CUDA 开发者）</summary>

- **6 架构预编译 Fatbin**：覆盖 `sm_75`（Turing）、`sm_80` / `sm_86`（Ampere）、`sm_89`（Ada）、`sm_90`（Hopper）、`sm_120`（Blackwell）及向前兼容 `compute_80` PTX。
- **5 个通用 Tensor Core 融合原语**：`EncConv0` + 融合下采样、`FusedWarpConv0`（把上层光流采样、特征 Warp 与首层卷积融为单核，消除跨块 HBM 流量）、`ResConv`（2D L2 Swizzle + `cp.async.ca` 2-stage 流水 + `100 KB` SMEM carveout + 动态 Split-K，默认 `fp16` 核在 **`sm_80`–`sm_120` 达成 0 寄存器溢出**；`sm_75` 采用 1-stage 同步加载）、`LastConvD2S4`（`ConvTranspose 4×4 s=2` 代数改写为 `Conv 3×3 + DepthToSpace`）与零拷贝 `tc_final_warp_blend_coarse`（`ΔPSNR = 0.000 dB`），整帧压入单一 CUDA Graph。
- **Turing `sm_75` 专属优化**：原生 `2× mma.m16n8k8` 兼容垫片 + 非 TC GTX 16 硬件自检守卫 + Tesla T4 70W 低功耗 `4x16` 保护 + `sm_75` 小编码器 `enc_d2s2` FP32 加速路径。

**5 张原厂 GPU 实测 Roofline 与剩余瓶颈（1080p 顺序 `1× encode + 1× synth`）**

| 显卡 *（原厂 SM · 架构 · 实测稳态频率）* | 实测带宽 | 实测频率 `FP16-acc` TC 理论上限 | `4.26` *(86.5 GF)* | `4.25_heavy` *(287.5 GF)* | 主要剩余瓶颈 |
|---|---:|---:|---:|---:|---|
| **RTX 5070 Ti Laptop** *(46 SM, `sm_120`, 2.49 / 2.38 GHz)* | 511 GB/s | 117.1 / 112.3 TF | 40.3 TF (**34.4%**) | **61.0 TF (54.3%)** | 算力/带宽均衡（`ResConv` 48.7% · `FusedWarpConv0` 17.3%） |
| **NVIDIA L4** *(58 SM, `sm_89`, 72W, 1.14 GHz)* | 230 GB/s | 67.4 / 67.7 TF | 23.9 TF (**35.4%**) | **36.2 TF (53.5%)** | 230 GB/s 显存带宽墙 + 72W 功耗墙 |
| **NVIDIA A100** *(108 SM, `sm_80`, 1.41 GHz)* | 1374 GB/s | 311.9 TF | 54.4 TF (**17.4%**) | **92.9 TF (29.8%)** | 108 SM 跑 1080p 粗层（`17×30`）并行度与尾波受限 |
| **RTX 2060 Laptop** *(30 SM, `sm_75`, 110W, 1.71 / 1.61 GHz)* | 225 GB/s | 52.4 / 49.4 TF *(`FP32-acc` GEMM 26.2 TF)* | 13.8 TF (**26.3%**) | **19.8 TF (40.1%)** | `sm_75` 缺 `cp.async` 同步加载延迟（2-stage 预取约 6–14% 空间） |
| **Tesla T4** *(40 SM, `sm_75`, 70W, 0.94 / 0.82 GHz)* | 236 GB/s | 38.4 / 33.8 TF *(`FP32-acc` GEMM 23.4 TF)* | 10.3 TF (**26.8%**) | **14.4 TF (42.5%)** | 70W 功耗降频 + `sm_75` 1-stage 加载延迟 |

> *Roofline 口径说明*：稠密 `FP16-acc` TC 理论上限按对应模型的实测稳态核心频率计算（`SM × FLOPs/SM/cycle × clock_GHz`）；消费级 Turing/Ada/Blackwell 卡上 `torch.matmul` 默认使用半速 `FP32-acc`，因此在 RTX 2060 Laptop 上 `4.25_heavy` 占原生 `FP16-acc` 硅片峰值为 `40.1%`，占本卡 cuBLAS 8192² `FP32-acc` GEMM 实测峰值为 `75.6%`。

</details>

---

## 表 1：跨卡性能与能效总览（与 [在线交互展示页](https://cyanke.github.io/neon-rife/) 严格同源）

<p align="center">
  <img src="docs/assets/bench_v5_summary.svg" alt="NeonRIFE v0.5.1 全 6 架构跨卡延迟对比" width="100%">
</p>

> **评测协议**：本表全部数字严格同源于 `docs/data/benchmark_data.json` 与原始 JSON（`final_5070ti_interleaved.json`、`final_5070ti_libaji.json`、`final_l4_interleaved.json`、`v5_a100.json`、`v5_rtx2060m.json`、`v5_t4.json`）。**RTX 5070 Ti Laptop**（vs TAS）与 **NVIDIA L4**（vs TAS & libaji）采用 **同进程 3 轮 A/B/A/B 交错**（去 R0 合并 R1–R2，16 帧显存环，**50 ms NVML**，顺序 `1× encode + 1× synth` GPU `cudaEvent` 中位数与每帧能耗 `mJ/f`）。**`libaji` 口径说明**：`libaji v0.35.1`（`aji_infer_rife_ids`，仅 `scale=1.0`）面向 mpv 实时播放，其计时范围**包含 GPU 端 NV12↔RGB 色彩转换**（而 NeonRIFE 与 TAS 直接读取显存 RGB 张量）；在 RTX 5070 Ti Laptop 上，`libaji` 为同机独立 50 ms NVML 测程（`final_5070ti_libaji.json`，非与 TAS 3.2 同进程交错）。**4K `s=0.5` 计算图口径说明**：虽然已对 TAS 显式传入 `frameScale=0.5`（L4 `TAS 3.3`）或 `scale=0.5, frameScale=0.5`（RTX 5070 Ti Laptop `TAS 3.2`），但 TAS 仍沿用官方 Practical-RIFE 路径在 4K 全分辨率运行 `encode()`；NeonRIFE 则先降采样至 1080p 执行 `encode()` 与光流金字塔、终局再在 4K 上 Warp 混合（速度领先 TAS `1.50×–2.43×`，且 Xiph-4K 画质较 PyTorch FP16 高 `+0.9–+3.7 VMAF`）；如需严格同图全 4K 算子效率对比，请直接看紧邻的 **`4K s=1.0`** 行。基线：**`TAS 3.2 (tas-kernels 0.8.0)`**（RTX 5070 Ti Laptop）、**`TAS 3.3 (tas-kernels 0.9.0)`**（L4 / A100）、**`libaji v0.35.1`**、**`TRT`**（`v0.2.0` TensorRT FP16）、**`PyTorch FP16`**。

| 硬件 · 场景（`4.26` / `4.26_heavy`） | **NeonRIFE v0.5.1** *(ms · mJ/f)* | TAS FP16 *(ms · mJ/f)* | TAS INT8 *(`4.26`)* | `libaji 0.35.1` *(或 TRT)* | 亮点 |
|---|---:|---:|---:|---:|---|
| **RTX 5070 Ti Laptop** · 1080p *(3 轮交错)* | **2.15** *(317)* / **2.85** *(464)* | 2.59 *(420)* / 3.70 *(627)* | 2.34 *(385)* | 4.63 *(727)* / 6.19 *(966)*† | **1.21× / 1.30× TAS 3.2** · FP16 对比 INT8 **1.09×** · **2.15× / 2.17× libaji**† |
| **RTX 5070 Ti Laptop** · 4K `s=0.5` *(3 轮交错)* | **2.62** *(421)* / **3.45** *(572)* | 5.40 *(919)* / 8.19 *(1368)* | 5.16 *(886)* | — *(仅 s=1.0)* | **382 FPS · 2.06× / 2.37× TAS 3.2** · **1.97× INT8** |
| **RTX 5070 Ti Laptop** · 4K `s=1.0` *(3 轮交错)* | **9.68** *(1680)* / **11.35** *(2003)* | 10.00 *(1733)* / 14.75 *(2583)* | 10.08 *(1707)* | 17.44 *(2875)* / 23.31 *(3968)*† | **1.03× / 1.30× TAS 3.2** · **1.80× / 2.05× libaji**† *(5070 Ti Laptop 原生 4K 4/4 领先)* |
| **NVIDIA L4** · 1080p *(72W 热平衡交错)* | **3.63** *(264)* / **4.95** *(356)* | 3.59 *(258)* / 5.88 *(425)* | 3.59 *(259)* | 8.00 *(574)* / 10.97 *(791)* | **2.21× / 2.22× libaji** · `4.26_heavy` **1.19× TAS 3.3** *(TAS 3.3 `4.26` 1.01×)* |
| **NVIDIA L4** · 4K `s=0.5` *(72W 热平衡交错)* | **4.50** *(324)* / **5.89** *(423)* | 8.97 *(645)* / 14.28 *(1028)* | 9.00 *(647)* | — *(仅 s=1.0)* | **1.99× / 2.43× TAS 3.3** · **2.00× INT8** |
| **NVIDIA L4** · 4K `s=1.0` *(72W 热平衡交错)* | **17.11** *(1234)* / **22.77** *(1646)* | 15.94 *(1149)* / 26.24 *(1889)* | 15.97 *(1149)* | 32.51 *(2336)* / 44.98 *(3233)* | **1.90× / 1.98× libaji** · `4.26_heavy` **1.15× TAS 3.3** *(TAS 3.3 `4.26` 1.07×)* |
| **NVIDIA A100** · 1080p *(1410 MHz, v0.5.0)* | **1.59** / **1.99 ms** | 1.35 / 1.96 ms | 1.35 ms | 3.41 / 4.22 ms | **2.14× libaji** · `4.26_heavy` 纯 `synth` 胜 TAS (`1.69` vs `1.78`) |
| **NVIDIA A100** · 4K `s=0.5` *(1410 MHz)* | **1.85** / **2.24 ms** | 2.78 / 4.03 ms | 2.77 ms | — *(仅 s=1.0)* | **541 / 446 FPS · 1.50× / 1.80× TAS 3.3** |
| **RTX 2060 Laptop** · 1080p *(`sm_75`, 110W)* | **6.28** *(680)* / **7.63** *(820)* | *不支持* | *不支持* | **TRT:** 12.07 / 21.02 ms | **1.92× / 2.76× TRT · 11.4× / 14.6× Torch** *(52.6% / 48.1% 峰值；`4.25_heavy` 75.6%)* |
| **RTX 2060 Laptop** · 4K `s=0.5` *(`sm_75`)* | **7.59** / **8.96 ms** | *不支持* | *不支持* | *— (仅 s=1.0 / sm_75 需 TRT)* | 6 GB 显存下 **132 / 112 FPS** |
| **Tesla T4** · 1080p *(`sm_75`, 70W)* | **8.42** *(572)* / **10.31** *(702)* | *不支持* | *不支持* | **TRT:** 14.65 / 24.26 ms | **1.74× / 2.35× TRT · 8.1× / 10.1× Torch** |
| **Apple M3 Air** · 1080p `s=0.5` *(`4.26`)* | **11.14 ms** | — | — | **MPS:** 83.8 ms | **89.8 补帧 FPS (`1000/11.14`) · 7.52× PyTorch MPS** *(73 KB Metal)* |

> *术语说明*：`1× encode + 1× synth` = 连续视频每补一帧的稳态开销（复用前一帧编码特征）；`FPS` = `1000 / ms`（每秒插出帧数）；`mJ/f` = 每补一帧消耗毫焦耳（`稳态功耗 W × 单帧耗时 ms`）；`†` = RTX 5070 Ti Laptop 上 `libaji` 为同机独立 50 ms NVML 测程（含 NV12↔RGB 色彩转换）。

<details>
<summary>📋 展开查看零拷贝端到端 NVDEC→NVENC 实测、4 模型交错详表、Xiph-4K 画质与复现命令</summary>

- **零拷贝视频管线实测（`PyNvVideoCodec` NVDEC → NeonRIFE `4.26` → 2× NVENC HEVC，RTX 5070 Ti Laptop）**：[`benchmarks/bench_e2e_nvdec_nvenc.py`](benchmarks/bench_e2e_nvdec_nvenc.py) · [`benchmarks/results/e2e_5070ti_nvdec_nvenc.json`](benchmarks/results/e2e_5070ti_nvdec_nvenc.json) *（独立零拷贝脚本，裸码流不落盘封装；内置 `neon-rife` CLI 为通用性默认走 FFmpeg CPU 管道）*：
  - **4K `s=0.5`（HEVC `P4` 高画质档）**：完整 2× 补帧管线 **`126.7 输出 FPS`**（`15.78 ms/对`），对比零 AI 纯硬件编解码上限 `137.0 输出 FPS`（`14.60 ms/对`）达 **`92.5%`**（SM Tensor Core 与 NVENC 并行重叠，AI 净增墙钟仅 `+1.18 ms/对`；同步逐段 NVENC 占 `74.1%`、NeonRIFE 仅 `21.8%`）。
  - **1080p `s=1.0`（HEVC `P4` 高画质 / `P1` 极速档）**：**`359.6 输出 FPS`**（纯编解码上限 `501.2 FPS` 的 **`71.7%`**），`P1` 极速档 **`428.2 输出 FPS`**。
- **4 模型同进程交错终测详表**：[`final_5070ti_interleaved.md`](benchmarks/results/final_5070ti_interleaved.md)（`4.15_lite` 1080p **2.24** vs TAS 2.90 **1.30×**、`4.25` **2.17** vs 2.59 **1.19×**；4K `s=0.5` **2.79 / 2.80** vs 5.44 / 5.36 **1.95× / 1.92×**）· [`final_l4_interleaved.md`](benchmarks/results/final_l4_interleaved.md)（`4.15_lite` 1080p **3.98** vs TAS 4.06 **1.02×** vs libaji 7.79 **1.96×**；4K `s=0.5` **4.96 / 4.52** vs 8.62 / 8.93 **1.74× / 1.98×**）。
- **Turing `sm_75` 双卡真机报告**：[`v5_sm75_feedback.md`](benchmarks/results/v5_sm75_feedback.md)（RTX 2060 Laptop 110W + Colab Tesla T4 70W，7 模型 Roofline 算力利用率与精度验证）。
- **Xiph-4K 全量 8 场景画质（`scale=0.5`，4,131 对，`TensorVMAF CUDA`）**：`4.15_lite` **42.95**（Torch 42.02）、`4.18` **43.18**（41.81）、`4.25` **42.54**（40.91）、`4.26` **42.34**（41.12）、`4.26_heavy` **42.73**（41.13）。

```bash
# 同进程 3 轮 A/B/A/B 交错终测（50 ms NVML，自动输出 ms、mJ/frame、硬件 Roofline 与可选逐原语耗时拆解）
# 运行前请将官方 RIFE 权重（rife415_lite / rife425 / rife426 / rife426_heavy .pth）放入 weights/ 目录
python benchmarks/eval_final_interleaved.py --hardware my_gpu --profile-primitives --out benchmarks/results/final_my_gpu.json

# mip2 真实视频画质抽检（实拍 1080p + DAVIS-90）
python benchmarks/eval_mip2_quality_spotcheck.py --hardware my_gpu --davis-scenes 15 --with-davis-vmaf
```

</details>

---

## 表 2：v0.5.1 白盒 `f16` 累加器审计（`2f8e916`, `NEON_RIFE_COARSE_MIP=1`）与真实视频画质

零侵入 bit-exact（`max_abs_diff = 0.0`）插桩审计 **692.5B** 个中间 FP16 MMA 输出 + **1.26B** 个 Split-K 中间写入（4 模型 × 9 场景 + 全部 30 个独立 v5 FP16 核），**严格 `0 NaN / 0 Inf`**，全局最极端峰值 **`399.25`（距 `65504` 余量 `≥164.1×`**；真实场景余量 **`2,320×–25,028×`**）：

| 场景（`4.26` 1080p，对齐 Padding 对比关 TF32 `PyTorch FP32`） | FP16 累加峰值 *(余量)* | `f16+mip1` vs `f32+mip1` | **`Neon f16+mip1`** *(默认)* | **`Neon f16+mip0`** *(`COARSE_MIP=0`)* | `PyTorch FP16` *(对照)* |
|---|---:|---:|---:|---:|---:|
| **全 4 模型 × 9 场景** *(692.5B MMA + 1.26B Split-K)* | **79.9–399.3** *(**164.1×–820.1×**)* | `0 NaN / 0 Inf` | CUDA Graph 逐位一致 | — | — |
| **实拍 1080p** *(`IMG_3232`, 449 对真值)* | — | ΔVMAF ≤ 0.0014 | **VMAF 69.05** *(+0.037 vs mip0)* | VMAF 69.02 | — |
| **DAVIS-90** *(15 场景 467 对 480p 真值)* | — | ΔVMAF ≤ 0.0019 | **VMAF 62.58** *(+0.039 vs mip0)* | VMAF 62.54 | — |
| `s2_dark_gradient` *(10-bit 最大 0.43 LSB，零色带)* | 4.90 *(13,362×)* | **100.10 dB** *(100% ≤1 LSB)* | **95.04 dB** *(`ΔtL1 0.0026`)* | **95.06 dB** *(`0.0026`)* | 90.00 dB *(`0.0058`)* |
| `s7_real_vivian` *(真实 1080p 动漫)* | 11.66 *(5,620×)* | **96.44 dB** *(100% ≤1 LSB)* | **82.24 dB** *(`ΔtL1 0.0112`)* | **84.86 dB** *(`0.0095`)* | 80.26 dB *(`0.0159`)* |
| `s1_slowpan_anime` *(1.5px 合成极细线稿)* | 10.15 *(6,455×)* | **92.78 dB** *(100% ≤1 LSB)* | **60.59 dB** *(mip1 vs mip0: **60.71**)* | **76.67 dB** *(`0.0217`)* | 74.05 dB *(`0.0333`)* |
| `s3_highfreq_thinlines` *(Nyquist 棋盘格)* | 42.50 *(1,541×)* | **30.85 dB** *(左 43.3 / 星 52.7)* | **15.98 dB** *(`f32+mip1`: **15.97**)* | 15.68 dB | 34.30 dB |

- **关于 `NEON_RIFE_COARSE_MIP=1` vs `0` 的透明披露**：
  - **真实视频全线正向/对齐**：实拍 1080p（`IMG_3232.MOV` 449 对）4/4 模型 `mip2=1` 在 VMAF / PSNR / SSIM 上全线微幅正提升（`+0.036` 至 `+0.046 VMAF`）；DAVIS-90 抽检 3/4 正提升（`+0.009` 至 `+0.039 VMAF`）；真实 1080p 动漫 `s7_real_vivian`（`82.24` vs `Torch FP16` `80.26 dB`）与 10-bit 暗场渐变 `s2_dark_gradient`（`95.04` vs `90.00 dB`）均保持领先。
  - **合成极细线稿 (`s1_slowpan_anime`) 相位差与开关选项**：在默认 `NEON_RIFE_COARSE_MIP=1` 下，针对 1.5px 合成锐利墨线平移，`4.26` 相对 `PyTorch FP32` 降至 **`60.59 dB`**（`mip1 vs mip0 = 60.71 dB`；`4.26_heavy` 为 `56.55 dB`），而关闭后（`NEON_RIFE_COARSE_MIP=0`）为 **`76.67 dB`**（高于 `Torch FP16` 的 `74.05 dB`）。由于 **`Neon f32+mip1` 同为 `60.57 dB`**，可确认 **100% 差异源自固定 2×2 Mipmap 网格在 1.5px 运动细线边缘的相位平滑，0% 源自 FP16 MMA 累加**；对极细线稿赛璐璐动画追求最高 FP32 参考一致性时，设 `NEON_RIFE_COARSE_MIP=0` 即可立刻恢复 `76.67–78.91 dB`。
  - **Nyquist 棋盘格 (`s3_highfreq_thinlines`) 根因**：`Neon f16+mip1`（`15.98 dB`）与 `Neon f32+mip1`（`15.97 dB`）相对 `PyTorch FP32` 同等下降（集中于右侧混叠棋盘格 `12.45 dB`；左侧 1–2px 字幕区 `f16 vs f32 = 43.26 dB`、中间西门子星 `52.70 dB`），根因在于 RIFE 粗层金字塔重采样顺序对 Nyquist 周期混叠的固有敏感性，而非 FP16 累加误差。

<details>
<summary>🔍 展开查看完整 v0.5.1 审计报告、mip2 真实视频抽检与 12 张无损视觉差值图</summary>

- 完整 v0.5.1 白盒审计报告（含 replicate-pad 与官方 zero-pad 双口径）：[`benchmarks/results/f16_audit/audit_summary.md`](benchmarks/results/f16_audit/audit_summary.md)
- 实拍 1080p + DAVIS-90 `mip2` 画质抽检表（4 模型 × 3 模式）：[`benchmarks/results/v051_mip2_quality.md`](benchmarks/results/v051_mip2_quality.md)
- 核心 400% 最差局部四联视觉对比图（`[A | B | diff16x | diff64x]`）：
  - `s1` `f16 vs f32` (`mip1`)：[`426_s1_slowpan_anime_f16_vs_f32_mip1_crop400_panel.png`](benchmarks/results/f16_audit/visuals/426_s1_slowpan_anime_f16_vs_f32_mip1_crop400_panel.png) · `mip1 vs mip0`：[`426_s1_slowpan_anime_mip1_vs_mip0_crop400_panel.png`](benchmarks/results/f16_audit/visuals/426_s1_slowpan_anime_mip1_vs_mip0_crop400_panel.png)
  - `s2` 暗场渐变 (`f16 vs f32`)：[`426_s2_dark_gradient_f16_vs_f32_mip1_crop400_panel.png`](benchmarks/results/f16_audit/visuals/426_s2_dark_gradient_f16_vs_f32_mip1_crop400_panel.png) · `s7` 真实动漫 (`mip1 vs mip0`)：[`426_s7_real_vivian_mip1_vs_mip0_crop400_panel.png`](benchmarks/results/f16_audit/visuals/426_s7_real_vivian_mip1_vs_mip0_crop400_panel.png)
- 全部 12 张无损 PNG 位于 [`benchmarks/results/f16_audit/visuals/`](benchmarks/results/f16_audit/visuals/)。

</details>

---

## 安装与快速上手

```bash
# 1. 安装（NVIDIA RTX 20–50 / T4 / L4 / A100 / H100 — 仅需 cuda-python + numpy）
pip install neon-rife[cuda]   # Apple Silicon（73 KB 原生 Metal，零额外 ML 依赖）：pip install neon-rife
                              # 非 TC 显卡（GTX 16 及更老型号）可选回退：pip install neon-rife[trt]

# 2. 真正开箱即用（首次运行自动拉取并 SHA-256 校验 RIFE 4.26；国内可配 HF_ENDPOINT=https://hf-mirror.com）
neon-rife -i input.mp4 -o output_60fps.mp4   # 默认 2× 补帧，自动选 NVENC / Apple VideoToolbox / libx264
neon-rife --bench                            # 20 秒内置 GPU / Metal 自检跑分（输出耗时、FPS 与 Roofline 占比）
neon-rife --list-models                      # 查看内置自动下载模型简称（4.26 / 4.26_heavy / 4.25 / 4.25_lite / 4.25_heavy）
```

```python
import numpy as np
from neon_rife import NeonRife

# 支持直接传内置简称（默认 "4.26"，首次自动缓存）或任意本地 .pth / .pkl / .safetensors 路径
# 可选环境变量：NEON_RIFE_ACC_MODE=fp32、NEON_RIFE_COARSE_MIP=0、HF_ENDPOINT=https://hf-mirror.com
with NeonRife("4.26", scale="auto") as rife:
    f0 = np.zeros((1080, 1920, 3), dtype=np.uint8)
    f1 = np.zeros((1080, 1920, 3), dtype=np.uint8)
    mid = rife.interpolate_pair(f0, f1, timesteps=0.5)
    mids = rife.interpolate_pair(f0, f1, timesteps=[0.25, 0.5, 0.75])            # 自动复用编码与 Mipmap 缓存
    mid_drba = rife.interpolate_pair(f0, f1, 0.5, t_map=np.full((1080, 1920), 0.5, np.float32))
```

- **支持模型与自动缓存权重**：全覆盖 15 款官方 Practical-RIFE 4.x 权重（`4.7`、`4.8.1`、`4.9`、`4.13_lite`、`4.15_lite`、`4.17_lite`、`4.18`、`4.20`、`4.22`、`4.22_lite`、`4.25_lite`、`4.25`、`4.25_heavy`、`4.26`、`4.26_heavy`）。安装包本身不捆绑第三方权重：内置简称（`4.26`、`4.26_heavy`、`4.25`、`4.25_lite`、`4.25_heavy`）首次使用时自动从 Hugging Face [`Comfy-Org/frame_interpolation`](https://huggingface.co/Comfy-Org/frame_interpolation) 拉取 MIT 协议 `.safetensors` 并校验 SHA-256 缓存到 `~/.cache/neon_rife/weights/`（同步原生兼容 ComfyUI `blocks.{k}.` 命名；设 `NEON_RIFE_OFFLINE=1` 可禁网），其余 15 款权重均支持从上游 [`hzwer/Practical-RIFE`](https://github.com/hzwer/Practical-RIFE) 下载后传本地路径使用。
- **2D 动漫 DRBA 接入示例**：[`examples/drba_tmap_demo.py`](examples/drba_tmap_demo.py)。
- **实测状态与 ComfyUI 节点**：Python SDK 与 CLI 已在 6 款真实硬件上端到端验证通过；**ComfyUI 自定义节点（`NeonRifeVFI`）** 已在真实 **ComfyUI v0.47.3**（Python 3.13 + PyTorch 2.12+cu130，RTX 5070 Ti Laptop）上完成端到端实测验证（插件导入 `0.0 s`、冷启动 `0.17 s`、720p CPU `IMAGE` `5.81 ms/对` / 零拷贝 CUDA `2.96 ms/对`，真实 `/prompt` 服务器图 `LoadImage → ImageBatch → NeonRifeVFI → SaveImage` 实测导出）。克隆至 `ComfyUI/custom_nodes/neon-rife` 并安装 `requirements.txt` 后，可直接把示例工作流 [`examples/comfyui_neon_rife_workflow.json`](examples/comfyui_neon_rife_workflow.json) 拖进画布使用（内置进度条、取消中断与 `soft_empty_cache()` 显存共存）。

<details>
<summary>📝 近期版本更新日志（v0.1.0 → v0.5.3）</summary>

- **v0.5.3 — 全 6 架构零溢出微内核优化（`sm_75` 两级寄存器预取、宽层 K 循环轮转 SMEM Skip 复用与 `sm_80+` 小通道调优）**：
  - 为全部宽层 `f16` ResConv 核（`wide32`、`wide48_8x16`、`wide64_4x16`、`wide64_8x16`、`splitk`）新增 **Turing `sm_75` 两级半程交错寄存器预取**，在缺少硬件 `cp.async` 时用 MMA 计算掩盖显存加载延迟：原厂 70W **Tesla T4** 单核提速 **`6.4%–12.7%`**，`4.18` / `4.25_heavy` / `4K s=1.0` 端到端净提速 **`1.3%–2.6%`** 且单帧能耗最多降低 **`3.3%`**。
  - 全架构宽层 `f16` ResConv 引入 **K 循环轮转 SMEM Skip 复用**，使主循环收尾时输出通道对应的残差切片直接驻留 SMEM，零额外 SMEM 开销彻底消除尾声 GMEM `__ldg` 二次读取。
  - 对 `tc_resconv_32_f16` 做架构分治（`<sm_80` 保留 `2×4`、`>=sm_80` 切 `4×2`），并为 `tc_resconv_64_4x16_f16` 引入零额外 SMEM 两半流水线加载（逐 bit 恒等 `bit_diff=0`，`sm_120` 单核提速 **`5.2%–8.1%`**，`sm_75` 零回退）。
  - 重新编译 6 架构（`sm_75–sm_120` + `compute_80` PTX）生产 `neo_rife_tc_kernels.fatbin`，全部 `f16` ResConv 核在 6 大架构均验证 **0 字节寄存器溢出**。
- **v0.5.2 — 2 行开箱即用、权重自动缓存校验、macOS VideoToolbox 与内置 `--bench`**：
  - 新增纯标准库零依赖权重解析与 SHA-256 校验下载模块（`neon_rife.hub`），内置 `4.26`（默认）、`4.26_heavy`、`4.25`、`4.25_lite`、`4.25_heavy` 五款简称（支持 `HF_ENDPOINT` 镜像与 `NEON_RIFE_OFFLINE=1`）；CLI `-m` 默认设为 `4.26`。
  - 在 `weights.py` 新增 `blocks.{k}.` → `block{k}.` 键名归一化，原生逐位兼容 ComfyUI 官方 `.safetensors` 权重。
  - CLI `--codec auto` 补齐 macOS `h264_videotoolbox` / `hevc_videotoolbox` 硬编；新增 `neon-rife --bench`（零拷贝显存环 + 256 MiB D2D 带宽 + Roofline 表）与 `--list-models`。
- **v0.5.1（`2f8e916` & `f627e28`）— 正式 `neon_rife` 包名、全 6 架构 Turing `sm_75` 与零 TRT/ONNX 解耦**：
  - 正式完成 Python 包名、核心类与 CLI 迁移（`neon_rife` / `NeonRife` / `neon-rife`），支持 `NEON_RIFE_*` 与旧 `NEO_RIFE_*` 双读；`pip install neon-rife[cuda]` 彻底解耦 TensorRT 与 ONNX 依赖（仅需 `cuda-python` + `numpy`）。
  - 新增 Turing `sm_75` 原生 Tensor Core 垫片（`2× mma.m16n8k8`）、非 TC（GTX 16 系）硬件守卫、T4 低功耗 `4x16` 保护与 `sm_75` 小编码器 `enc_d2s2` FP32 加速路径（RTX 2060 Laptop & Tesla T4 领先 TRT **`1.74×–2.76×`**、领先 PyTorch FP16 **`6.3×–14.6×`**）。
  - 完成 v0.5.1（`NEON_RIFE_COARSE_MIP=1`）692.5B + 1.26B Split-K 白盒审计（`0 NaN / 0 Inf`，全部 30 个 v5 核单独验通）与 RTX 5070 Ti Laptop / Colab L4 同进程 3 轮 A/B/A/B 交错终测。
- **v0.5.0（`16dd5e4`）— 1/2 Mipmap、零拷贝终局流与高 SM 扩展**：
  - 新增 1/2 分辨率抗锯齿 Mipmap（`mip2`，可用 `NEON_RIFE_COARSE_MIP=0` 开关）、零拷贝 `tc_final_warp_blend_coarse_*`（`ΔPSNR = 0.000 dB`）、2D L2 Swizzle + `4x16` 尾波 `ResConv`、高 SM Split-K（`ks=8/12`）与强化版 `tactics_v5.json` Micro-Autotuner（A100 36/36 全胜）。
- **v0.4.0（`350245d`）— 通用 Roofline 内核与零编译 Micro-Autotuner**：
  - 解锁 `100 KB` SMEM Carveout、`cp.async.ca` 2-stage 流水、2D L2 Swizzle 与宽通道 `ResConv`（`wide48/64`），`sm_80`–`sm_120` 全部 **0 `f16` 溢出**，并引入零编译 Micro-Autotuner（`autotune="auto"`）。
- **v0.3.0（`857eac1` & `b9b0db4`）— 零 TRT 通用 Tensor Core 融合后端与白盒审计**：
  - 在 `sm_80+` 上以单份预编译 5 原语 Tensor Core fatbin 替代 TensorRT（`<0.2 s` 冷启动，全覆盖 15 款 RIFE 4.x 模型），引入全链路 `f16`-acc MMA、动态 Split-K 与整帧 CUDA Graph。
- **v0.2.0（`87bb264`）— Apple Silicon 原生 Metal / MPSGraph**：
  - 内置 73 KB `arm64` 原生 Metal / MPSGraph 动态库（M3 Air 最高 `7.52×` PyTorch MPS），并新增逐像素 2D `float32` `t_map` 供外部 DRBA 动漫补帧管线接入。
- **v0.1.0（`e9bf75b`）— 首个公开版本**：
  - 纯 `cuda-python` + 双 Profile 动态 TensorRT FP16 + CUDA Graph 推理引擎，提供 Python SDK、CLI 与 ComfyUI 节点。

</details>

## 友情链接 & 开源协议

- [LINUX DO](https://linux.do/) — 真诚、友善、团结、专业的新理想型技术社区
- MIT License — 详见 [LICENSE](LICENSE)，包含上游 Practical-RIFE MIT 署名声明。
