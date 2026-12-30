"""Zero-TensorRT, zero-PyTorch universal Tensor Core FP16 + CUDA Graph backend for NeonRIFE.

Hardware & precision notes:
  * Runs natively on NVIDIA Turing Tensor-Core GPUs (``sm_75``: GeForce RTX 20
    series, TITAN RTX, Quadro RTX, Tesla T4/T4G via compile-time ``2x mma.m16n8k8``
    + 1-stage sync ``uint4`` shims) AND Ampere / Ada / Hopper / Blackwell GPUs
    (``sm_80+``: GeForce RTX 30/40/50 series, Ada L4/L40S, A100, H100, RTX PRO
    6000 G4, B200 and newer) directly from precompiled ``neo_rife_tc_kernels.fatbin``
    + ``neo_rife_kernels.fatbin`` with zero runtime compilation and zero TensorRT/ONNX
    dependency.
  * Non-Tensor-Core ``sm_75`` GPUs (GTX 16 series, MX450/550, Quadro/NVIDIA
    T400..T2000) and pre-Turing GPUs (``< sm_75``) are screened non-destructively
    and automatically fall back to ``CudaTrtBackend``.
  * Default accumulation mode (``acc_mode="fp16"``, ``sm_75`` TC & ``sm_80+``):
    uses FP16-accumulate MMA (2x Tensor Core throughput on GeForce RTX 20/30/40/50
    & T4/L4/L40S; 0.5x accumulator registers across all supported GPUs) with
    ``ldmatrix.x4``, ``cp.async`` (``sm_80+``), single-wave 320-thread
    ``FusedWarpConv0``, and dynamic Split-K for coarse pyramid blocks, while
    preserving exact FP32 warp coordinates, optical-flow accumulation, epilogues,
    Split-K reductions, and final warp/blend.
  * Pass ``acc_mode="fp32"`` or set ``NEON_RIFE_ACC_MODE=fp32`` (legacy
    ``NEO_RIFE_ACC_MODE=fp32`` also supported) for strict FP32 MMA accumulation.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np

from .base import VfiBackend
from .._env import env_get
from ._cuda_common import (
    _FMT_NCHW_F32,
    _FMT_NHWC_F32,
    _FMT_RGB24_U8,
    _ArrayDesc,
    _DeviceBuffer,
    _KernelModule,
    _PinnedBuffer,
    _check_rt,
    _gpu_device_info,
    _gpu_sm_version,
    _import_cuda,
    _inspect_array,
    _inspect_t_map,
)
from ._tactics import (
    TacticCache,
    benchmark_candidates,
    fatbin_fingerprint,
    make_device_key,
    resolve_autotune_mode,
    resolve_tactics_cache_path,
)
from ..kernels import load_fatbin_bytes, load_tc_fatbin_bytes
from ..spec import (
    RifeSpec,
    compute_pad_dims,
    compute_work_dims,
    infer_spec_from_state_dict,
    normalize_scale,
    spec_for,
)
from ..weights import (
    _ct4x4_s2_p1_to_conv3x3_d2s_weights,
    load_pth_state_dict,
    load_safetensors_state_dict,
)

__all__ = ["CudaFusedBackend", "FusedUnsupportedError"]


class FusedUnsupportedError(RuntimeError):
    """Raised when a GPU or weight file requires falling back to ``CudaTrtBackend``."""


_SM75_NO_TC_RE = re.compile(
    r"\b(?:GTX(?:\b|\d+\b)|MX\d+\b|CMP\b|T(?:400|500|550|600|1000|1200|2000)\b)",
    re.IGNORECASE,
)
_SM75_TC_ALLOW_RE = re.compile(
    r"\b(?:RTX(?:\b|\d+[A-Z]*\b)|T4G?\b|T10\b)",
    re.IGNORECASE,
)


def _sm75_has_tensor_cores(device_name: str) -> bool:
    """Non-destructive Tensor Core guard for Turing ``sm_75`` GPUs.

    TU116/TU117 ``sm_75`` boards (GTX 16xx, MX450/550, Quadro/NVIDIA T400..T2000)
    physically omit Tensor Cores and would poison the process CUDA context with
    ``cudaErrorIllegalInstruction`` if an ``mma`` kernel were launched. Only
    TU102/TU104/TU106 Tensor-Core SKUs (RTX 20xx, TITAN RTX, Quadro RTX,
    Tesla/GRID T4/T4G/T10) pass the pre-filter. Override via
    ``NEON_RIFE_FORCE_SM75_TC=1`` (or legacy ``NEO_RIFE_FORCE_SM75_TC=1``) to
    force enable, or ``0`` to force fallback.
    """
    override = env_get("FORCE_SM75_TC", "").strip().lower()
    if override in ("1", "true", "yes", "on"):
        return True
    if override in ("0", "false", "no", "off"):
        return False
    name = (device_name or "").strip()
    if not name:
        return False
    if _SM75_NO_TC_RE.search(name):
        return False
    return bool(_SM75_TC_ALLOW_RE.search(name))


_SM75_LOW_TDP_RE = re.compile(r"\bT4G?\b", re.IGNORECASE)


def _is_low_tdp_sm75(sm_version: tuple[int, int], device_name: str) -> bool:
    """Detect 70W slot-powered Turing boards (Tesla T4 / T4G) where short autotune bursts
    can pick higher-power 4x16 ResConv kernels that throttle clocks in steady state.
    Higher-TGP Turing GPUs (e.g. 110W RTX 2060 Laptop / RTX 2070-2080 Ti) keep 4x16 enabled.
    """
    return sm_version == (7, 5) and bool(_SM75_LOW_TDP_RE.search(device_name or ""))


def _use_enc_d2s2_f16(acc_f16: bool, sm_version: tuple[int, int], c_enc: int) -> bool:
    """On Turing ``sm_75``, narrow ``c_enc <= 4`` encoders run 5-7% faster on FP32 ``enc_d2s2``."""
    return bool(acc_f16) and not (sm_version == (7, 5) and int(c_enc) <= 4)


def _probe_tensor_core_mma(rt, tcmod: _KernelModule) -> tuple[float, float, float, float]:
    """Run the 1-warp ``tc_probe_mma_sm75`` hardware self-test and return 4 float outputs."""
    fn = tcmod.get_function("tc_probe_mma_sm75")
    out_dev = _DeviceBuffer(rt, 16)
    try:
        tcmod.launch(fn, (1, 1, 1), (32, 1, 1), (out_dev,), 0)
        _check_rt(rt, rt.cudaStreamSynchronize(0), "sm75 mma probe sync")
        host = np.empty((4,), dtype=np.float32)
        d2h = rt.cudaMemcpyKind.cudaMemcpyDeviceToHost
        _check_rt(rt, rt.cudaMemcpy(host.ctypes.data, out_dev.ptr, 16, d2h), "sm75 mma probe d2h")
        return (float(host[0]), float(host[1]), float(host[2]), float(host[3]))
    finally:
        out_dev.close()


def _resolve_acc_mode(acc_mode: str | None = None) -> str:
    """Resolve Tensor Core MMA accumulation mode (``'fp16'`` default on sm_75 TC / sm_80+, or ``'fp32'``)."""
    raw = env_get("ACC_MODE", "fp16") if acc_mode is None else str(acc_mode)
    norm = raw.strip().lower()
    if norm in ("", "auto", "fp16", "f16", "1", "true"):
        return "fp16"
    if norm in ("fp32", "f32", "0", "false"):
        return "fp32"
    raise ValueError(
        f"Invalid acc_mode={acc_mode!r}. Expected 'auto', 'fp16' (RTX 20/T4/30+ default), or 'fp32'."
    )


def _select_resconv_ksplit(
    h: int,
    w: int,
    c: int,
    sm_count: int,
    *,
    acc_f16: bool = True,
    use_cuda_graph: bool = True,
) -> int:
    """Choose dynamic Split-K factor for coarse ResConv blocks based on (H, W, C, sm_count).

    Universal Roofline invariants across all SM counts (24..188 SMs):
      * Each split must process at least 2 K-chunks (64 channels) so reduce overhead
        never dominates (prevents ks=6 micro-splitting on L4/A100/H100/G4).
      * Capped at ks <= 4 and total CTAs <= 7 * sm_count.
    """
    if not acc_f16 or not use_cuda_graph or (c % 32) != 0 or c < 128:
        return 1
    gx = (w + 15) // 16
    gy = (h + 3) // 4
    n_k32 = c // 32
    base_ctas = gx * gy * n_k32
    sm = max(1, int(sm_count))
    if base_ctas >= 4 * sm:
        return 1
    cap = 7 * sm
    max_ks = min(4, n_k32 // 2)
    best = 1
    for ks in range(2, max_ks + 1):
        if (n_k32 % ks) == 0 and base_ctas * ks <= cap:
            best = ks
    if best == 1 and base_ctas < 2 * sm:
        for ks in range(2, max_ks + 1):
            if (n_k32 % ks) == 0:
                return ks
    return best


def _candidate_resconv_ksplits(
    h: int,
    w: int,
    c: int,
    sm_count: int,
    *,
    acc_f16: bool = True,
    use_cuda_graph: bool = True,
) -> list[int]:
    """Candidate Split-K factors explored by the Micro-Autotuner for wide ResConv.

    Unlocks deeper Split-K (up to ks=8 on 90+ SM A100/H100 and ks=12 on 140+ SM G4)
    and includes C=96 coarse blocks while capping L2 workspace at 16 MiB.
    """
    if not acc_f16 or not use_cuda_graph or (c % 32) != 0 or c < 96:
        return []
    gx = (w + 15) // 16
    gy = (h + 3) // 4
    n_k32 = c // 32
    base_ctas = gx * gy * n_k32
    sm = max(1, int(sm_count))
    if base_ctas >= 6 * sm:
        return []
    max_ks = min(12 if sm >= 140 else (8 if sm >= 90 else 4), n_k32)
    cta_cap = 12 * sm
    ws_cap = 16 * 1024 * 1024
    cands: list[int] = []
    for ks in range(2, max_ks + 1):
        if (n_k32 % ks) == 0 and base_ctas * ks <= cta_cap and ks * h * w * c * 2 <= ws_cap:
            cands.append(ks)
    ana = _select_resconv_ksplit(h, w, c, sm, acc_f16=acc_f16, use_cuda_graph=use_cuda_graph)
    if ana > 1 and ana not in cands and ana * h * w * c * 2 <= ws_cap:
        cands.append(ana)
        cands.sort()
    return cands


def _analytical_resconv_small_tactic(
    h: int,
    w: int,
    c: int,
    sm_count: int,
    *,
    acc_f16: bool = True,
) -> str:
    """Zero-cost Roofline tactic for Full-SMEM ResConv (C in {32, 48, 64})."""
    if not acc_f16:
        return "f32"
    if c in (48, 64):
        gx = (w + 15) // 16
        gy8 = (h + 7) // 8
        if gx * gy8 < 3 * max(1, int(sm_count)):
            return "f16_4x16"
        return "f16_8x16"
    return "f16"


def _analytical_resconv_wide_tactic(
    h: int,
    w: int,
    c: int,
    sm_count: int,
    *,
    acc_f16: bool = True,
    use_cuda_graph: bool = True,
) -> str:
    """Zero-cost universal Roofline tactic for wide ResConv (C % 32 == 0, C >= 96)."""
    if not acc_f16:
        return "wide32"
    ks = _select_resconv_ksplit(h, w, c, sm_count, acc_f16=True, use_cuda_graph=use_cuda_graph)
    if ks > 1:
        return f"splitk_{ks}"
    sm = max(1, int(sm_count))
    gx = (w + 15) // 16
    gy8 = (h + 7) // 8
    gy4 = (h + 3) // 4
    if (c % 64) == 0 and gx * gy8 * (c // 64) >= 3 * sm:
        return "wide64_8x16"
    if (c % 48) == 0 and gx * gy8 * (c // 48) >= 3 * sm:
        return "wide48_8x16"
    if (c % 64) == 0 and gx * gy4 * (c // 64) >= 3 * sm:
        return "wide64_4x16"
    return "wide32"


def _analytical_conv_s2_tactic(
    ih: int,
    iw: int,
    c_in: int,
    c_out: int,
    sm_count: int,
    *,
    acc_f16: bool = True,
) -> str:
    """Zero-cost universal Roofline tactic for Conv3x3_s2."""
    if not acc_f16:
        return "f32"
    if (c_in, c_out) in ((16, 32), (32, 48), (32, 64)):
        return "f16"
    oh, ow = ih >> 1, iw >> 1
    gx, gy = (ow + 15) // 16, (oh + 3) // 4
    ctas64 = gx * gy * ((c_out + 63) // 64)
    return "f16_64" if ctas64 >= 2 * max(1, int(sm_count)) else "f16_32"


def _pad16(n: int) -> int:
    return ((int(n) + 15) // 16) * 16


def _pad_f32_1d(arr: np.ndarray, n_pad: int) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32).reshape(-1)
    if a.size == 1 and n_pad > 1:
        out = np.full((n_pad,), float(a[0]), dtype=np.float32)
        return out
    out = np.zeros((n_pad,), dtype=np.float32)
    out[: a.size] = a
    return out


def _pack_w_tap_u32(w_oihw: np.ndarray, n_pad: int, k_pad: int) -> np.ndarray:
    """Pack FP32 ``(N, K, 3, 3)`` Conv3x3 weights into coalesced ``[K/16, 9, N/8, 64]`` uint32.

    Every ``(kt, tap, nt)`` slice is 256 bytes = two 128-byte cache lines:
      - ``[0..31]``  = warp's ``b0`` operand for ``lane = gid*4 + tg``
      - ``[32..63]`` = warp's ``b1`` operand for ``lane = gid*4 + tg``
    """
    w = np.asarray(w_oihw, dtype=np.float32)
    n_orig, k_orig, kh, kw = w.shape
    if kh != 3 or kw != 3:
        raise FusedUnsupportedError(f"Expected 3x3 conv weight, got {w.shape}")
    w_pad = np.zeros((n_pad, k_pad, 3, 3), dtype=np.float32)
    w_pad[:n_orig, :k_orig, :, :] = w
    w_t = np.ascontiguousarray(w_pad.transpose(2, 3, 0, 1).reshape(9, n_pad, k_pad))
    w16 = np.clip(w_t, -65504.0, 65504.0).astype(np.float16)
    w_u32 = np.ascontiguousarray(w16).view(np.uint32)  # (9, n_pad, k_pad // 2)
    w_blk = w_u32.reshape(9, n_pad // 8, 8, k_pad // 16, 2, 4)
    return np.ascontiguousarray(
        w_blk.transpose(3, 0, 1, 4, 2, 5).reshape(k_pad // 16, 9, n_pad // 8, 64)
    )


def _pack_enc_conv0_rgba_u32(w_oihw: np.ndarray, n_pad: int) -> np.ndarray:
    """Pack FP32 ``(C_mid, 3, 3, 3)`` into ``[n_pad, 24]`` uint32 (12 taps x 4 FP16 RGBX)."""
    w = np.asarray(w_oihw, dtype=np.float32)
    n_orig, c_in, kh, kw = w.shape
    if c_in != 3 or kh != 3 or kw != 3:
        raise FusedUnsupportedError(f"Expected (C_mid, 3, 3, 3) encode conv0 weight, got {w.shape}")
    w4 = np.zeros((n_pad, 12, 4), dtype=np.float32)
    for ky in range(3):
        for kx in range(3):
            w4[:n_orig, ky * 3 + kx, :3] = w[:, :, ky, kx]
    w16 = np.clip(w4.reshape(n_pad, 48), -65504.0, 65504.0).astype(np.float16)
    return np.ascontiguousarray(w16).view(np.uint32)


def _pack_warp_conv0_c16_u32(w_oihw: np.ndarray, n_pad: int, c_feat: int) -> np.ndarray:
    """Pack c_enc=16 block conv0.0 weights with load-time K-column permutation for zero-duplicate f1b fetch.

    Permuted K layout (64 ch):
      Pass 1 (0..31):  [0..29] = img0(3)+img1(3)+f0(16)+f1a(8), [30] = t, [31] = mask
      Pass 2 (32..63): [32..39] = f1b(8), [40..40+c_feat-1] = feat, [40+c_feat..43+c_feat] = flow
    """
    w = np.asarray(w_oihw, dtype=np.float32)
    n_orig, k_orig, kh, kw = w.shape
    expected_k = 12 + 32 + c_feat
    if kh != 3 or kw != 3 or k_orig != expected_k:
        raise FusedUnsupportedError(f"Unexpected c16 conv0.0 weight shape {w.shape} (expected K={expected_k})")
    w_perm = np.zeros((n_pad, 64, 3, 3), dtype=np.float32)
    w_perm[:n_orig, 0:30, :, :] = w[:, 0:30, :, :]
    w_perm[:n_orig, 30:32, :, :] = w[:, 38:40, :, :]
    w_perm[:n_orig, 32:40, :, :] = w[:, 30:38, :, :]
    if c_feat > 0:
        w_perm[:n_orig, 40 : 40 + c_feat, :, :] = w[:, 40 : 40 + c_feat, :, :]
    w_perm[:n_orig, 40 + c_feat : 44 + c_feat, :, :] = w[:, 40 + c_feat : 44 + c_feat, :, :]
    w_t = np.ascontiguousarray(w_perm.transpose(2, 3, 0, 1).reshape(9, n_pad, 64))
    w16 = np.clip(w_t, -65504.0, 65504.0).astype(np.float16)
    w_u32 = np.ascontiguousarray(w16).view(np.uint32)
    w_blk = w_u32.reshape(9, n_pad // 8, 8, 4, 2, 4)
    return np.ascontiguousarray(
        w_blk.transpose(3, 0, 1, 4, 2, 5).reshape(4, 9, n_pad // 8, 64)
    )


def _find_prelu_dev(
    rt,
    sd: dict[str, np.ndarray],
    spec: RifeSpec,
    candidates: tuple[str, ...],
    n_pad: int,
) -> _DeviceBuffer | None:
    if spec.activation != "prelu":
        return None
    for key in candidates:
        if key in sd:
            return _DeviceBuffer.from_array(rt, _pad_f32_1d(sd[key], n_pad))
    return None


@dataclass
class _LayerWeights:
    w: _DeviceBuffer
    b: _DeviceBuffer
    prelu: _DeviceBuffer | None = None

    def close(self) -> None:
        self.w.close()
        self.b.close()
        if self.prelu is not None:
            self.prelu.close()


@dataclass
class _EncodeWeights:
    encode_kind: str  # "head" or "seq2"
    c_mid: int        # 16-aligned
    c_enc: int
    cnn0: _LayerWeights
    cnn1: _LayerWeights | None
    cnn2: _LayerWeights | None
    cnn3: _LayerWeights

    def close(self) -> None:
        self.cnn0.close()
        if self.cnn1 is not None:
            self.cnn1.close()
        if self.cnn2 is not None:
            self.cnn2.close()
        self.cnn3.close()


@dataclass
class _BlockWeights:
    c_in_raw: int
    c_half: int   # 16-aligned
    c_main: int   # 16-aligned
    c_out: int    # 5 or 5 + c_feat
    conv0_0: _LayerWeights
    conv0_1: _LayerWeights
    convblocks: list[_LayerWeights]
    lastconv: _LayerWeights

    def close(self) -> None:
        self.conv0_0.close()
        self.conv0_1.close()
        for cb in self.convblocks:
            cb.close()
        self.lastconv.close()


def _load_state_dict(weights_path: Path) -> dict[str, np.ndarray]:
    suf = weights_path.suffix.lower()
    if suf == ".safetensors":
        return load_safetensors_state_dict(weights_path)
    if suf in (".pth", ".pkl"):
        return load_pth_state_dict(weights_path)
    raise FusedUnsupportedError(
        f"CudaFusedBackend supports .pth/.pkl/.safetensors weights directly (got {suf!r})."
    )


def _validate_fused_compatibility(sd: dict[str, np.ndarray], spec: RifeSpec) -> None:
    if spec.c_enc not in (4, 8, 16):
        raise FusedUnsupportedError(f"Unsupported c_enc={spec.c_enc} for CudaFusedBackend.")
    if spec.c_feat not in (0, 8):
        raise FusedUnsupportedError(f"Unsupported c_feat={spec.c_feat} for CudaFusedBackend.")
    if spec.encode_kind not in ("head", "seq2"):
        raise FusedUnsupportedError(f"Unsupported encode_kind={spec.encode_kind!r}.")
    if spec.n_blocks < 1 or spec.scales[-1] != 1:
        raise FusedUnsupportedError(f"Unsupported scales={spec.scales}.")
    for k in range(spec.n_blocks - 1):
        if spec.scales[k] != 2 * spec.scales[k + 1]:
            raise FusedUnsupportedError(f"Non-dyadic scales={spec.scales}.")
    if spec.encode_kind == "seq2":
        if "encode.0.weight" not in sd or "encode.1.weight" not in sd:
            raise FusedUnsupportedError("Missing seq2 encode weights.")
        if sd["encode.1.weight"].shape[2:] != (4, 4):
            raise FusedUnsupportedError("Non-4x4 encode.1 ConvTranspose.")
        if int(sd["encode.1.weight"].shape[1]) != spec.c_enc:
            raise FusedUnsupportedError(
                f"Encode c_enc mismatch: weights have {sd['encode.1.weight'].shape[1]}, spec expects {spec.c_enc}."
            )
    else:
        for i in range(3):
            if f"encode.cnn{i}.weight" not in sd or sd[f"encode.cnn{i}.weight"].shape[2:] != (3, 3):
                raise FusedUnsupportedError(f"Unsupported encode.cnn{i}.weight.")
        if "encode.cnn3.weight" not in sd or sd["encode.cnn3.weight"].shape[2:] != (4, 4):
            raise FusedUnsupportedError("Unsupported encode.cnn3.weight.")
        if int(sd["encode.cnn3.weight"].shape[1]) != spec.c_enc:
            raise FusedUnsupportedError(
                f"Encode c_enc mismatch: weights have {sd['encode.cnn3.weight'].shape[1]}, spec expects {spec.c_enc}."
            )
    expected_b0_in = 7 + 2 * spec.c_enc
    expected_bk_in = 12 + 2 * spec.c_enc + spec.c_feat
    for k in range(spec.n_blocks):
        k00 = f"block{k}.conv0.0.0.weight"
        k01 = f"block{k}.conv0.1.0.weight"
        klc = f"block{k}.lastconv.0.weight"
        if k00 not in sd or k01 not in sd or klc not in sd:
            raise FusedUnsupportedError(f"Missing required weights for block{k}.")
        if sd[k00].shape[2:] != (3, 3):
            raise FusedUnsupportedError(f"Non-3x3 block{k}.conv0.0.")
        exp_in = expected_b0_in if k == 0 else expected_bk_in
        if int(sd[k00].shape[1]) != exp_in:
            raise FusedUnsupportedError(
                f"Unexpected block{k}.conv0.0 input channels {sd[k00].shape[1]} (expected {exp_in})."
            )
        if sd[k01].shape[2:] != (3, 3):
            raise FusedUnsupportedError(f"Non-3x3 block{k}.conv0.1.")
        lc = sd[klc]
        if lc.shape[2:] != (4, 4) or lc.shape[1] % 4 != 0:
            raise FusedUnsupportedError(f"Unsupported block{k}.lastconv shape {lc.shape}.")
        if spec.should_prune_block(k) and int(lc.shape[1]) < 20:
            raise FusedUnsupportedError(f"Unexpected pruned block{k}.lastconv channels {lc.shape[1]}.")


def _upload_all_weights(
    rt,
    sd: dict[str, np.ndarray],
    spec: RifeSpec,
) -> tuple[_EncodeWeights, list[_BlockWeights]]:
    # 1) Encode weights
    if spec.encode_kind == "seq2":
        w0 = sd["encode.0.weight"]
        b0 = sd["encode.0.bias"]
        c_mid_raw = int(w0.shape[0])
        c_mid = _pad16(c_mid_raw)
        enc_cnn0 = _LayerWeights(
            w=_DeviceBuffer.from_array(rt, _pack_enc_conv0_rgba_u32(w0, c_mid)),
            b=_DeviceBuffer.from_array(rt, _pad_f32_1d(b0, c_mid)),
            prelu=None,
        )
        enc_cnn1 = enc_cnn2 = None
        w3_ct, b3_ct = sd["encode.1.weight"], sd["encode.1.bias"]
    else:
        w0 = sd["encode.cnn0.weight"]
        b0 = sd["encode.cnn0.bias"]
        c_mid_raw = int(w0.shape[0])
        c_mid = _pad16(c_mid_raw)
        enc_cnn0 = _LayerWeights(
            w=_DeviceBuffer.from_array(rt, _pack_enc_conv0_rgba_u32(w0, c_mid)),
            b=_DeviceBuffer.from_array(rt, _pad_f32_1d(b0, c_mid)),
            prelu=_find_prelu_dev(
                rt, sd, spec,
                ("encode.cnn0.1.weight", "encode.relu.weight", "encode.relu0.weight"),
                c_mid,
            ),
        )
        cnn12: list[_LayerWeights] = []
        for idx in (1, 2):
            wi = sd[f"encode.cnn{idx}.weight"]
            bi = sd[f"encode.cnn{idx}.bias"]
            cnn12.append(
                _LayerWeights(
                    w=_DeviceBuffer.from_array(rt, _pack_w_tap_u32(wi, c_mid, c_mid)),
                    b=_DeviceBuffer.from_array(rt, _pad_f32_1d(bi, c_mid)),
                    prelu=_find_prelu_dev(
                        rt, sd, spec,
                        (
                            f"encode.cnn{idx}.1.weight",
                            f"encode.relu_{idx}.weight",
                            f"encode.relu{idx}.weight",
                            "encode.relu.weight",
                        ),
                        c_mid,
                    ),
                )
            )
        enc_cnn1, enc_cnn2 = cnn12[0], cnn12[1]
        w3_ct, b3_ct = sd["encode.cnn3.weight"], sd["encode.cnn3.bias"]

    # Rewrite encode final ConvT(4x4, s=2) -> Conv(3x3, s=1) + D2S(2) and permute CRD -> DCR pixel order
    w3_crd, b3_crd, bs = _ct4x4_s2_p1_to_conv3x3_d2s_weights(w3_ct, b3_ct, fuse_d2s2_crd=False)
    assert bs == 2
    c_enc = spec.c_enc
    w3_dcr = (
        w3_crd.reshape(c_enc, 4, c_mid_raw, 3, 3)
        .transpose(1, 0, 2, 3, 4)
        .reshape(4 * c_enc, c_mid_raw, 3, 3)
    )
    b3_dcr = b3_crd.reshape(c_enc, 4).transpose(1, 0).reshape(4 * c_enc)
    enc_cnn3 = _LayerWeights(
        w=_DeviceBuffer.from_array(rt, _pack_w_tap_u32(w3_dcr, 4 * c_enc, c_mid)),
        b=_DeviceBuffer.from_array(rt, np.ascontiguousarray(b3_dcr, dtype=np.float32)),
        prelu=None,
    )
    enc_weights = _EncodeWeights(
        encode_kind=spec.encode_kind,
        c_mid=c_mid,
        c_enc=c_enc,
        cnn0=enc_cnn0,
        cnn1=enc_cnn1,
        cnn2=enc_cnn2,
        cnn3=enc_cnn3,
    )

    # 2) Block 0 .. N-1 weights
    blocks: list[_BlockWeights] = []
    for k in range(spec.n_blocks):
        w00 = sd[f"block{k}.conv0.0.0.weight"].astype(np.float32)
        b00 = sd[f"block{k}.conv0.0.0.bias"].astype(np.float32)
        w01 = sd[f"block{k}.conv0.1.0.weight"].astype(np.float32)
        b01 = sd[f"block{k}.conv0.1.0.bias"].astype(np.float32)

        c_in_raw = int(w00.shape[1])
        c_half = _pad16(int(w00.shape[0]))
        c_main = _pad16(int(w01.shape[0]))

        if k == 0:
            k0_pad = _pad16(c_in_raw)
            w00_packed = _pack_w_tap_u32(w00, c_half, k0_pad)
        elif c_enc == 4:
            w00_packed = _pack_w_tap_u32(w00, c_half, 32)
        elif c_enc == 8:
            k_pad_c8 = 48 if spec.c_feat > 0 else 32
            w00_packed = _pack_w_tap_u32(w00, c_half, k_pad_c8)
        else:  # c_enc == 16
            w00_packed = _pack_warp_conv0_c16_u32(w00, c_half, spec.c_feat)

        conv0_0 = _LayerWeights(
            w=_DeviceBuffer.from_array(rt, w00_packed),
            b=_DeviceBuffer.from_array(rt, _pad_f32_1d(b00, c_half)),
            prelu=_find_prelu_dev(rt, sd, spec, (f"block{k}.conv0.0.1.weight",), c_half),
        )
        conv0_1 = _LayerWeights(
            w=_DeviceBuffer.from_array(rt, _pack_w_tap_u32(w01, c_main, c_half)),
            b=_DeviceBuffer.from_array(rt, _pad_f32_1d(b01, c_main)),
            prelu=_find_prelu_dev(rt, sd, spec, (f"block{k}.conv0.1.1.weight",), c_main),
        )

        cbs: list[_LayerWeights] = []
        cb_idx = 0
        while f"block{k}.convblock.{cb_idx}.conv.weight" in sd:
            wc = sd[f"block{k}.convblock.{cb_idx}.conv.weight"].astype(np.float32)
            bc = sd[f"block{k}.convblock.{cb_idx}.conv.bias"].astype(np.float32)
            betak = f"block{k}.convblock.{cb_idx}.beta"
            if betak in sd:
                sc = sd[betak].reshape(-1).astype(np.float32)
                wc = wc * sc[:, None, None, None]
                bc = bc * sc
            cbs.append(
                _LayerWeights(
                    w=_DeviceBuffer.from_array(rt, _pack_w_tap_u32(wc, c_main, c_main)),
                    b=_DeviceBuffer.from_array(rt, _pad_f32_1d(bc, c_main)),
                    prelu=_find_prelu_dev(
                        rt, sd, spec, (f"block{k}.convblock.{cb_idx}.relu.weight",), c_main
                    ),
                )
            )
            cb_idx += 1

        lw = sd[f"block{k}.lastconv.0.weight"].astype(np.float32)
        lb = sd[f"block{k}.lastconv.0.bias"].astype(np.float32)
        if spec.should_prune_block(k):
            lw = np.ascontiguousarray(lw[:, :20, :, :])
            lb = np.ascontiguousarray(lb[:20])
        lw_new, lb_new, out_bs = _ct4x4_s2_p1_to_conv3x3_d2s_weights(lw, lb, fuse_d2s2_crd=True)
        assert out_bs == 4
        c_out = int(lw_new.shape[0]) // 16
        lastconv = _LayerWeights(
            w=_DeviceBuffer.from_array(rt, _pack_w_tap_u32(lw_new, 16 * c_out, c_main)),
            b=_DeviceBuffer.from_array(rt, np.ascontiguousarray(lb_new, dtype=np.float32)),
            prelu=None,
        )
        blocks.append(
            _BlockWeights(
                c_in_raw=c_in_raw,
                c_half=c_half,
                c_main=c_main,
                c_out=c_out,
                conv0_0=conv0_0,
                conv0_1=conv0_1,
                convblocks=cbs,
                lastconv=lastconv,
            )
        )

    return enc_weights, blocks


class CudaFusedBackend(VfiBackend):
    """Zero-TensorRT universal Tensor Core FP16 + CUDA Graph RIFE backend (``sm_75`` TC & ``sm_80+``)."""

    def __init__(
        self,
        weights_path: str | Path,
        *,
        spec: str | RifeSpec | None = None,
        scale: str | float = "auto",
        cache_dir: str | Path | None = None,
        use_cuda_graph: bool = True,
        acc_mode: str | None = None,
        autotune: bool | str | None = None,
    ):
        drv, rt = _import_cuda()
        self._drv = drv
        self._rt = rt

        _check_rt(rt, rt.cudaFree(0), "init primary context")
        major, minor = _gpu_sm_version(rt)
        self._sm_version = (int(major), int(minor))
        err, dev_id = rt.cudaGetDevice()
        _check_rt(rt, err, "cudaGetDevice")
        err, sm_cnt = rt.cudaDeviceGetAttribute(
            rt.cudaDeviceAttr.cudaDevAttrMultiProcessorCount, int(dev_id)
        )
        _check_rt(rt, err, "query sm count")
        self._sm_count = max(1, int(sm_cnt))
        self._dev_info = _gpu_device_info(rt)
        self._dev_info["sm"] = self._sm_version
        self._dev_info["sm_count"] = self._sm_count

        if self._sm_version < (7, 5):
            raise FusedUnsupportedError(
                f"CudaFusedBackend requires NVIDIA Turing Tensor-Core sm_75+ "
                f"(RTX 20 / T4 / RTX 30+ / L4 / A100 / H100), detected sm_{major}{minor}."
            )
        if self._sm_version == (7, 5) and not _sm75_has_tensor_cores(
            str(self._dev_info.get("name", ""))
        ):
            raise FusedUnsupportedError(
                f"Detected Turing sm_75 GPU without Tensor Cores ({self._dev_info.get('name', 'unknown')!r}); "
                f"falling back to CudaTrtBackend. Set NEON_RIFE_FORCE_SM75_TC=1 to override."
            )

        self.weights_path = Path(weights_path).expanduser().resolve()
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"RIFE weights not found: {self.weights_path}")

        self._scale_setting = normalize_scale(scale)
        self._use_cuda_graph_req = bool(use_cuda_graph)
        # Accumulation precision (supported on sm_75 TC & sm_80+):
        #   "fp16" (default): FP16 MMA accumulation (2x Tensor Core throughput on GeForce
        #                     RTX 20/30/40/50 & T4/L4/L40S; warp coords, flow, epilogues &
        #                     final blend remain exact FP32).
        #   "fp32":           Strict FP32 MMA accumulation across all convolutions.
        self._acc_mode = _resolve_acc_mode(acc_mode)
        self._acc_f16 = self._acc_mode == "fp16"
        self._autotune_mode = resolve_autotune_mode(autotune)
        self._use_coarse_mip = (
            env_get("COARSE_MIP", "1").strip().lower()
            not in ("0", "false", "no", "off")
        )
        self._cache_dir = cache_dir

        sd = _load_state_dict(self.weights_path)
        spec_override = spec_for(spec) if spec is not None else None
        self.spec = spec_override or infer_spec_from_state_dict(sd, name=self.weights_path.stem)
        _validate_fused_compatibility(sd, self.spec)

        # Load both precompiled multi-arch fatbins (0 runtime compilation!)
        tc_bytes = load_tc_fatbin_bytes()
        self._kmod = _KernelModule(drv, load_fatbin_bytes())
        self._tcmod = _KernelModule(drv, tc_bytes)
        if self._sm_version == (7, 5):
            try:
                vals = _probe_tensor_core_mma(rt, self._tcmod)
                expected = (56.0, 80.0, 56.0, 80.0)
                if not all(abs(v - e) < 1e-3 for v, e in zip(vals, expected)):
                    raise RuntimeError(f"unexpected probe output {vals} (expected {expected})")
            except Exception as exc:
                self._tcmod.close()
                self._kmod.close()
                raise FusedUnsupportedError(
                    f"Turing sm_75 Tensor Core self-test probe failed on "
                    f"{self._dev_info.get('name', 'unknown')!r}: {exc}"
                ) from exc
        self._bind_kernels()

        self._tactic_cache_path = resolve_tactics_cache_path(cache_dir)
        self._device_key = make_device_key(
            self._dev_info,
            fatbin_fingerprint(tc_bytes),
            self._acc_mode,
            self._use_cuda_graph_req,
        )
        self._tactic_cache = TacticCache(
            self._tactic_cache_path,
            self._device_key,
            ignore_existing=(self._autotune_mode == "force"),
        )
        self._tactics: dict[str, str] = {}
        self._last_autotune_ms: float = 0.0

        # Upload prepared FP16 Tensor Core weights (~50 ms total, zero disk cache!)
        self._enc_w, self._blk_w = _upload_all_weights(rt, sd, self.spec)
        del sd

        nb_flag = int(rt.cudaStreamNonBlocking)
        err, ds = rt.cudaStreamCreateWithFlags(nb_flag)
        _check_rt(rt, err, "create default stream")
        self._default_stream = int(ds)
        err, cs = rt.cudaStreamCreateWithFlags(nb_flag)
        _check_rt(rt, err, "create capture stream")
        self._capture_stream = int(cs)

        # Dynamic shape state & buffers
        self._cur_shape: tuple[int, int] | None = None
        self._h_orig = 0
        self._w_orig = 0
        self._h_pad = 0
        self._w_pad = 0
        self._h_f = 0
        self._w_f = 0
        self._is_scaled = False
        self._is_exact_2x = False
        self._flow_mul_x = np.float32(1.0)
        self._flow_mul_y = np.float32(1.0)

        self._params_dev = _DeviceBuffer(rt, 32)
        self._scene_acc_dev = _DeviceBuffer(rt, 16)
        self._scene_acc_host = _PinnedBuffer(rt, 16)

        self._img0_full_rgba: _DeviceBuffer | None = None
        self._img1_full_rgba: _DeviceBuffer | None = None
        self._img0_work_rgba: _DeviceBuffer | None = None
        self._img1_work_rgba: _DeviceBuffer | None = None
        self._img0_half_rgba: _DeviceBuffer | None = None
        self._img1_half_rgba: _DeviceBuffer | None = None
        self._f0_p: _DeviceBuffer | None = None
        self._f1_p: _DeviceBuffer | None = None
        self._f0_pb: _DeviceBuffer | None = None
        self._f1_pb: _DeviceBuffer | None = None
        self._f0_half_p: _DeviceBuffer | None = None
        self._f1_half_p: _DeviceBuffer | None = None
        self._f0_half_pb: _DeviceBuffer | None = None
        self._f1_half_pb: _DeviceBuffer | None = None
        self._act_a: _DeviceBuffer | None = None
        self._act_b: _DeviceBuffer | None = None
        self._b0_in: _DeviceBuffer | None = None
        self._splitk_ws: _DeviceBuffer | None = None
        self._b_out: list[_DeviceBuffer] = []
        self._fl_buf: list[_DeviceBuffer | None] = []

        # Host staging buffers
        self._stage_in0_dev: _DeviceBuffer | None = None
        self._stage_in1_dev: _DeviceBuffer | None = None
        self._stage_out_dev: _DeviceBuffer | None = None
        self._stage_in0_host: _PinnedBuffer | None = None
        self._stage_in1_host: _PinnedBuffer | None = None
        self._stage_out_host: _PinnedBuffer | None = None
        self._stage_tmap_dev: _DeviceBuffer | None = None
        self._stage_tmap_host: _PinnedBuffer | None = None

        # CUDA Graph caches (synthesis + 2-slot encoder graphs)
        self._use_cuda_graph = self._use_cuda_graph_req
        self._graph_seen: set[tuple[int, int, int, int]] = set()
        self._graph_cache: dict[tuple[int, int, int, int], tuple[Any, Any]] = {}
        self._graph_order: list[tuple[int, int, int, int]] = []
        self._graph_max_entries = 12
        self._enc_graph_cache: dict[tuple[int, int, int], tuple[Any, Any]] = {}

        # Cross-frame encoder cache
        self._f0_id: int | None = None
        self._f1_id: int | None = None
        self.encode_hits = 0
        self.encode_runs = 0

    def _bind_kernels(self) -> None:
        k = self._kmod.get_function
        smem_carveout_thresh = 8000 if self._sm_version < (8, 0) else 14000

        def tc(name: str):
            fn = self._tcmod.get_function(name)
            # Unlock max SMEM carveout (64 KB on sm_75; 100 KB on sm_86/89/120;
            # 164/228 KB on sm_80/90), boosting occupancy by +33% to +66%.
            if self._tcmod.get_function_smem_bytes(fn) >= smem_carveout_thresh:
                self._tcmod.set_preferred_smem_carveout(fn, 100)
            return fn

        self._k_set_params = k("rife_set_synth_params")
        self._k_pad_rgba = {
            _FMT_NCHW_F32: k("rife_nchw_f32_pad_to_rgba_f16"),
            _FMT_NHWC_F32: k("rife_nhwc_f32_pad_to_rgba_f16"),
            _FMT_RGB24_U8: k("rife_rgb24_u8_pad_to_rgba_f16"),
        }
        self._k_pad_2x_rgba = {
            _FMT_NCHW_F32: tc("tc_nchw_f32_pad_2x_dual_rgba_f16"),
            _FMT_NHWC_F32: tc("tc_nhwc_f32_pad_2x_dual_rgba_f16"),
            _FMT_RGB24_U8: tc("tc_rgb24_u8_pad_2x_dual_rgba_f16"),
        }
        self._k_ds_rgba = tc("tc_downsample_rgba_to_rgba_f16")

        self._k_final_blend = {
            _FMT_NCHW_F32: k("rife_final_warp_blend_nchw_f32"),
            _FMT_NHWC_F32: k("rife_final_warp_blend_nhwc_f32"),
            _FMT_RGB24_U8: k("rife_final_warp_blend_rgb24_u8"),
        }
        self._k_final_blend_2x2 = {
            _FMT_NCHW_F32: k("rife_final_warp_blend_nchw_f32_2x2"),
            _FMT_NHWC_F32: k("rife_final_warp_blend_nhwc_f32_2x2"),
            _FMT_RGB24_U8: k("rife_final_warp_blend_rgb24_u8_2x2"),
        }
        self._k_final_blend_coarse = {
            _FMT_NCHW_F32: tc("tc_final_warp_blend_coarse_nchw_f32"),
            _FMT_NHWC_F32: tc("tc_final_warp_blend_coarse_nhwc_f32"),
            _FMT_RGB24_U8: tc("tc_final_warp_blend_coarse_rgb24_u8"),
        }
        self._k_final_blend_coarse_2x2 = {
            _FMT_NCHW_F32: tc("tc_final_warp_blend_coarse_nchw_f32_2x2"),
            _FMT_NHWC_F32: tc("tc_final_warp_blend_coarse_nhwc_f32_2x2"),
            _FMT_RGB24_U8: tc("tc_final_warp_blend_coarse_rgb24_u8_2x2"),
        }
        self._k_scene_l1_raw = {
            _FMT_NCHW_F32: k("rife_scene_l1_diff_nchw_f32"),
            _FMT_NHWC_F32: k("rife_scene_l1_diff_nhwc_f32"),
            _FMT_RGB24_U8: k("rife_scene_l1_diff_rgb24_u8"),
        }

        # Encode kernels
        self._k_enc_conv0_nt1 = tc("tc_enc_conv0_rgba_s2_nt1")
        self._k_enc_conv0_nt2 = tc("tc_enc_conv0_rgba_s2_nt2")
        self._k_enc_d2s2 = tc(f"tc_enc_d2s2_packed_c{self.spec.c_enc}")
        self._k_enc_d2s2_f16 = tc(f"tc_enc_d2s2_packed_c{self.spec.c_enc}_f16")

        # Block 0 pack
        self._k_pack_b0 = tc(f"tc_pack_b0_nhwc_c{self.spec.c_enc}")

        # FusedWarpConv0 table for this model's c_enc
        tag = f"c{self.spec.c_enc}"
        self._k_warp_nobox = {
            1: tc(f"tc_fused_warp_conv0_{tag}_nobox_nt1"),
            2: tc(f"tc_fused_warp_conv0_{tag}_nobox_nt2"),
            4: tc(f"tc_fused_warp_conv0_{tag}_nobox_nt4"),
        }
        self._k_warp_box = {
            1: tc(f"tc_fused_warp_conv0_{tag}_box_nt1"),
            2: tc(f"tc_fused_warp_conv0_{tag}_box_nt2"),
            3: tc(f"tc_fused_warp_conv0_{tag}_box_nt3"),
            4: tc(f"tc_fused_warp_conv0_{tag}_box_nt4"),
        }
        self._k_warp_mip2 = {
            1: tc(f"tc_fused_warp_conv0_{tag}_mip2_nt1"),
            2: tc(f"tc_fused_warp_conv0_{tag}_mip2_nt2"),
            3: tc(f"tc_fused_warp_conv0_{tag}_mip2_nt3"),
            4: tc(f"tc_fused_warp_conv0_{tag}_mip2_nt4"),
        }
        self._k_warp_nobox_f16 = {
            1: tc(f"tc_fused_warp_conv0_{tag}_f16_nobox_nt1"),
            2: tc(f"tc_fused_warp_conv0_{tag}_f16_nobox_nt2"),
            4: tc(f"tc_fused_warp_conv0_{tag}_f16_nobox_nt4"),
        }
        self._k_warp_box_f16 = {
            1: tc(f"tc_fused_warp_conv0_{tag}_f16_box_nt1"),
            2: tc(f"tc_fused_warp_conv0_{tag}_f16_box_nt2"),
            3: tc(f"tc_fused_warp_conv0_{tag}_f16_box_nt3"),
            4: tc(f"tc_fused_warp_conv0_{tag}_f16_box_nt4"),
            6: tc(f"tc_fused_warp_conv0_{tag}_f16_box_nt6"),
            8: tc(f"tc_fused_warp_conv0_{tag}_f16_box_nt8"),
        }
        self._k_warp_mip2_f16 = {
            1: tc(f"tc_fused_warp_conv0_{tag}_f16_mip2_nt1"),
            2: tc(f"tc_fused_warp_conv0_{tag}_f16_mip2_nt2"),
            3: tc(f"tc_fused_warp_conv0_{tag}_f16_mip2_nt3"),
            4: tc(f"tc_fused_warp_conv0_{tag}_f16_mip2_nt4"),
            6: tc(f"tc_fused_warp_conv0_{tag}_f16_mip2_nt6"),
            8: tc(f"tc_fused_warp_conv0_{tag}_f16_mip2_nt8"),
        }

        # Conv0.1, ResConv, LastConv
        self._k_conv_s2_16to32 = tc("tc_conv3x3_s2_16to32")
        self._k_conv_s2_32to48 = tc("tc_conv3x3_s2_32to48")
        self._k_conv_s2_32to64 = tc("tc_conv3x3_s2_32to64")
        self._k_conv_s2_gen = tc("tc_conv3x3_s2_general")
        self._k_conv_s2_16to32_f16 = tc("tc_conv3x3_s2_16to32_f16")
        self._k_conv_s2_32to48_f16 = tc("tc_conv3x3_s2_32to48_f16")
        self._k_conv_s2_32to64_f16 = tc("tc_conv3x3_s2_32to64_f16")
        self._k_conv_s2_gen32_f16 = tc("tc_conv3x3_s2_general_32_f16")
        self._k_conv_s2_gen_f16 = tc("tc_conv3x3_s2_general_f16")
        self._k_conv_s1_16 = tc("tc_conv3x3_s1_16")
        self._k_conv_s1_32 = tc("tc_conv3x3_s1_32")
        self._k_conv_s1_wide32 = tc("tc_conv3x3_s1_wide32")
        self._k_conv_s1_m16 = tc("tc_conv3x3_s1_m16")
        self._k_resconv_32 = tc("tc_resconv_32")
        self._k_resconv_48 = tc("tc_resconv_48")
        self._k_resconv_64 = tc("tc_resconv_64")
        self._k_resconv_wide32 = tc("tc_resconv_wide32")
        self._k_resconv_wide64 = tc("tc_resconv_wide64")
        self._k_resconv_m16 = tc("tc_resconv_m16")
        self._k_conv_s1_16_f16 = tc("tc_conv3x3_s1_16_f16")
        self._k_conv_s1_32_f16 = tc("tc_conv3x3_s1_32_f16")
        self._k_conv_s1_wide32_f16 = tc("tc_conv3x3_s1_wide32_f16")
        self._k_resconv_32_f16 = tc("tc_resconv_32_f16")
        self._k_resconv_48_f16 = tc("tc_resconv_48_f16")
        self._k_resconv_64_f16 = tc("tc_resconv_64_f16")
        self._k_resconv_48_4x16_f16 = tc("tc_resconv_48_4x16_f16")
        self._k_resconv_64_4x16_f16 = tc("tc_resconv_64_4x16_f16")
        self._k_resconv_wide32_f16 = tc("tc_resconv_wide32_f16")
        self._k_resconv_wide64_4x16_f16 = tc("tc_resconv_wide64_4x16_f16")
        self._k_resconv_wide48_8x16_f16 = tc("tc_resconv_wide48_8x16_f16")
        self._k_resconv_wide64_8x16_f16 = tc("tc_resconv_wide64_8x16_f16")
        self._k_resconv_wide32_f16_splitk = tc("tc_resconv_wide32_f16_splitk")
        self._k_splitk_reduce_res = tc("tc_splitk_reduce_res")
        self._k_lastconv_32to5 = tc("tc_lastconv_32to5_d2s4")
        self._k_lastconv_gen = tc("tc_lastconv_d2s4_general")
        self._k_lastconv_32to5_f16 = tc("tc_lastconv_32to5_d2s4_f16")
        self._k_lastconv_c5_f16 = tc("tc_lastconv_c5_d2s4_f16")
        self._k_lastconv_gen_f16 = tc("tc_lastconv_d2s4_general_f16")

    def _clear_graphs(self) -> None:
        for _key, (g_exec, graph) in self._graph_cache.items():
            try:
                self._rt.cudaGraphExecDestroy(g_exec)
            except Exception:
                pass
            try:
                self._rt.cudaGraphDestroy(graph)
            except Exception:
                pass
        self._graph_cache.clear()
        self._graph_order.clear()
        self._graph_seen.clear()
        for _key, (g_exec, graph) in self._enc_graph_cache.items():
            try:
                self._rt.cudaGraphExecDestroy(g_exec)
            except Exception:
                pass
            try:
                self._rt.cudaGraphDestroy(graph)
            except Exception:
                pass
        self._enc_graph_cache.clear()

    def _free_shape_buffers(self) -> None:
        self._clear_graphs()
        for buf in (
            self._img0_full_rgba,
            self._img1_full_rgba,
            self._img0_half_rgba,
            self._img1_half_rgba,
            self._f0_p,
            self._f1_p,
            self._f0_pb,
            self._f1_pb,
            self._f0_half_p,
            self._f1_half_p,
            self._f0_half_pb,
            self._f1_half_pb,
            self._act_a,
            self._act_b,
            self._b0_in,
            self._splitk_ws,
        ):
            if buf is not None:
                buf.close()
        if self._is_scaled:
            for buf in (self._img0_work_rgba, self._img1_work_rgba):
                if buf is not None:
                    buf.close()
        for buf in self._b_out:
            buf.close()
        for buf in self._fl_buf:
            if buf is not None:
                buf.close()

        self._img0_full_rgba = self._img1_full_rgba = None
        self._img0_work_rgba = self._img1_work_rgba = None
        self._img0_half_rgba = self._img1_half_rgba = None
        self._f0_p = self._f1_p = None
        self._f0_pb = self._f1_pb = None
        self._f0_half_p = self._f1_half_p = None
        self._f0_half_pb = self._f1_half_pb = None
        self._act_a = self._act_b = self._b0_in = self._splitk_ws = None
        self._b_out.clear()
        self._fl_buf.clear()
        self._f0_id = self._f1_id = None

    def _ensure_shape(self, h_orig: int, w_orig: int, stream_ptr: int) -> None:
        if self._cur_shape == (h_orig, w_orig):
            return
        _check_rt(self._rt, self._rt.cudaStreamSynchronize(stream_ptr), "sync before resize")
        self._free_shape_buffers()

        mod = self.spec.modulo
        w_pad, h_pad = compute_pad_dims(w_orig, h_orig, mod)
        w_f, h_f = compute_work_dims(w_orig, h_orig, self._scale_setting, self.spec)

        self._h_orig, self._w_orig = h_orig, w_orig
        self._h_pad, self._w_pad = h_pad, w_pad
        self._h_f, self._w_f = h_f, w_f
        self._is_scaled = (w_f != w_pad) or (h_f != h_pad)
        self._is_exact_2x = self._is_scaled and (h_pad == 2 * h_f) and (w_pad == 2 * w_f)
        self._flow_mul_x = np.float32(float(w_pad) / float(w_f))
        self._flow_mul_y = np.float32(float(h_pad) / float(h_f))

        rt = self._rt
        rgba_full_bytes = h_pad * w_pad * 4 * 2
        self._img0_full_rgba = _DeviceBuffer(rt, rgba_full_bytes)
        self._img1_full_rgba = _DeviceBuffer(rt, rgba_full_bytes)
        if self._is_scaled:
            rgba_work_bytes = h_f * w_f * 4 * 2
            self._img0_work_rgba = _DeviceBuffer(rt, rgba_work_bytes)
            self._img1_work_rgba = _DeviceBuffer(rt, rgba_work_bytes)
        else:
            self._img0_work_rgba = self._img0_full_rgba
            self._img1_work_rgba = self._img1_full_rgba

        # Packed encoded features + 1/2-res anti-aliased mipmap (L2-resident for coarse warps!)
        hh_f, wh_f = h_f >> 1, w_f >> 1
        c_enc = self.spec.c_enc
        if c_enc == 4:
            self._f0_p = _DeviceBuffer(rt, h_f * w_f * 4 * 2)
            self._f1_p = _DeviceBuffer(rt, h_f * w_f * 4 * 2)
            self._f0_pb = self._f1_pb = None
        elif c_enc == 8:
            self._f0_p = _DeviceBuffer(rt, h_f * w_f * 8 * 2)
            self._f1_p = _DeviceBuffer(rt, h_f * w_f * 8 * 2)
            self._f0_pb = self._f1_pb = None
        else:  # c_enc == 16
            self._f0_p = _DeviceBuffer(rt, h_f * w_f * 8 * 2)
            self._f1_p = _DeviceBuffer(rt, h_f * w_f * 8 * 2)
            self._f0_pb = _DeviceBuffer(rt, h_f * w_f * 8 * 2)
            self._f1_pb = _DeviceBuffer(rt, h_f * w_f * 8 * 2)

        if self._use_coarse_mip:
            self._img0_half_rgba = _DeviceBuffer(rt, hh_f * wh_f * 4 * 2)
            self._img1_half_rgba = _DeviceBuffer(rt, hh_f * wh_f * 4 * 2)
            if c_enc == 4:
                self._f0_half_p = _DeviceBuffer(rt, hh_f * wh_f * 4 * 2)
                self._f1_half_p = _DeviceBuffer(rt, hh_f * wh_f * 4 * 2)
                self._f0_half_pb = self._f1_half_pb = None
            elif c_enc == 8:
                self._f0_half_p = _DeviceBuffer(rt, hh_f * wh_f * 8 * 2)
                self._f1_half_p = _DeviceBuffer(rt, hh_f * wh_f * 8 * 2)
                self._f0_half_pb = self._f1_half_pb = None
            else:
                self._f0_half_p = _DeviceBuffer(rt, hh_f * wh_f * 8 * 2)
                self._f1_half_p = _DeviceBuffer(rt, hh_f * wh_f * 8 * 2)
                self._f0_half_pb = _DeviceBuffer(rt, hh_f * wh_f * 8 * 2)
                self._f1_half_pb = _DeviceBuffer(rt, hh_f * wh_f * 8 * 2)
        else:
            self._img0_half_rgba = self._img1_half_rgba = None
            self._f0_half_p = self._f1_half_p = None
            self._f0_half_pb = self._f1_half_pb = None

        # Two shared ping-pong NHWC activation scratch buffers covering enc + all blocks
        max_act_bytes = (h_f // 2) * (w_f // 2) * self._enc_w.c_mid * 2
        for k, bw in enumerate(self._blk_w):
            div = self.spec.scales[k]
            hk, wk = h_f // div, w_f // div
            sz0 = (hk // 2) * (wk // 2) * bw.c_half * 2
            sz1 = (hk // 4) * (wk // 4) * bw.c_main * 2
            max_act_bytes = max(max_act_bytes, sz0, sz1)
        self._act_a = _DeviceBuffer(rt, max_act_bytes)
        self._act_b = _DeviceBuffer(rt, max_act_bytes)

        # Block 0 NHWC packed input
        div0 = self.spec.scales[0]
        h0, w0 = h_f // div0, w_f // div0
        k0_pad = _pad16(self._blk_w[0].c_in_raw)
        self._b0_in = _DeviceBuffer(rt, h0 * w0 * k0_pad * 2)

        # Optional tiny Split-K workspace for coarse ResConv blocks (fits in L2 cache!)
        max_sk_bytes = 0
        if self._acc_f16 and self._use_cuda_graph_req:
            for k, bw in enumerate(self._blk_w):
                div = self.spec.scales[k]
                hq, wq = (h_f // div) >> 2, (w_f // div) >> 2
                c = bw.c_main
                if self._autotune_mode == "off":
                    ks = _select_resconv_ksplit(
                        hq, wq, c, self._sm_count, acc_f16=True, use_cuda_graph=True
                    )
                    if ks > 1:
                        max_sk_bytes = max(max_sk_bytes, ks * hq * wq * c * 2)
                else:
                    ks_list = _candidate_resconv_ksplits(
                        hq, wq, c, self._sm_count, acc_f16=True, use_cuda_graph=True
                    )
                    if ks_list:
                        max_sk_bytes = max(max_sk_bytes, max(ks_list) * hq * wq * c * 2)
        if max_sk_bytes > 0:
            self._splitk_ws = _DeviceBuffer(rt, max_sk_bytes)

        # Block outputs [C_out, Hk, Wk] and intermediate flows [4, Hk, Wk]
        # Skip allocating final full-res fl_buf[-1] when n_blocks >= 2 (Part C: FinalWarpBlend
        # reads coarse fl_buf[-2] + b_out[-2] directly, saving ~16.7 MB VRAM & ~33.4 MB DRAM/frame!)
        for k, bw in enumerate(self._blk_w):
            div = self.spec.scales[k]
            hk, wk = h_f // div, w_f // div
            self._b_out.append(_DeviceBuffer(rt, bw.c_out * hk * wk * 2))
            if 0 < k < self.spec.n_blocks - 1:
                self._fl_buf.append(_DeviceBuffer(rt, 4 * hk * wk * 2))
            else:
                self._fl_buf.append(None)

        self._grid_pad_2px = ((((w_pad + 1) // 2) + 31) // 32, (h_pad + 7) // 8)
        self._grid_work_16 = ((w_f + 15) // 16, (h_f + 15) // 16)
        self._grid_work_32x8 = ((w_f + 31) // 32, (h_f + 7) // 8)
        self._grid_half_32x8 = (((w_f >> 1) + 31) // 32, ((h_f >> 1) + 7) // 8)
        self._grid_orig_16 = ((w_orig + 15) // 16, (h_orig + 15) // 16)

        self._cur_shape = (h_orig, w_orig)
        self._use_cuda_graph = self._use_cuda_graph_req
        self._f0_id = self._f1_id = None
        self._resolve_shape_tactics(stream_ptr)

    def _ensure_stage_buffers(self, nbytes: int) -> None:
        if self._stage_in0_dev is None or self._stage_in0_dev.nbytes < nbytes:
            for b in (
                self._stage_in0_dev,
                self._stage_in1_dev,
                self._stage_out_dev,
                self._stage_in0_host,
                self._stage_in1_host,
                self._stage_out_host,
            ):
                if b is not None:
                    b.close()
            self._stage_in0_dev = _DeviceBuffer(self._rt, nbytes)
            self._stage_in1_dev = _DeviceBuffer(self._rt, nbytes)
            self._stage_out_dev = _DeviceBuffer(self._rt, nbytes)
            self._stage_in0_host = _PinnedBuffer(self._rt, nbytes)
            self._stage_in1_host = _PinnedBuffer(self._rt, nbytes)
            self._stage_out_host = _PinnedBuffer(self._rt, nbytes)

    @property
    def acc_mode(self) -> str:
        """Tensor Core MMA accumulation mode: ``'fp16'`` (RTX 20/T4/30+ default) or ``'fp32'``."""
        return self._acc_mode

    @property
    def sm_version(self) -> tuple[int, int]:
        """Detected NVIDIA GPU compute capability ``(major, minor)``."""
        return self._sm_version

    @property
    def sm_count(self) -> int:
        """Detected streaming multiprocessor count."""
        return self._sm_count

    @property
    def autotune_mode(self) -> str:
        """Micro-Autotuner mode: ``'auto'``, ``'off'``, or ``'force'``."""
        return self._autotune_mode

    @property
    def tactics(self) -> dict[str, str]:
        """Active per-shape kernel tactics for the current resolution."""
        return dict(self._tactics)

    @property
    def last_autotune_ms(self) -> float:
        """Wall-clock milliseconds spent in Micro-Autotuner on the last shape change (0 if cached/off)."""
        return self._last_autotune_ms

    @property
    def tactics_cache_path(self) -> Path:
        """Path to the persistent per-GPU tactics JSON cache."""
        return self._tactic_cache_path

    def invalidate_cache(self) -> None:
        self._f0_id = None
        self._f1_id = None

    def _choose_resconv_ksplit(self, h: int, w: int, c: int) -> int:
        return _select_resconv_ksplit(
            h,
            w,
            c,
            self._sm_count,
            acc_f16=self._acc_f16,
            use_cuda_graph=self._use_cuda_graph_req,
        )

    def _launch_resconv_wide_tactic(
        self,
        tactic: str,
        lw: _LayerWeights,
        in_buf: _DeviceBuffer,
        out_buf: _DeviceBuffer,
        h: int,
        w: int,
        c: int,
        has_skip: bool,
        stream_ptr: int,
    ) -> None:
        alpha = np.float32(self.spec.leaky_alpha)
        gx = (w + 15) // 16
        if not self._acc_f16:
            if tactic == "wide64" and has_skip and (c % 64) == 0:
                self._tcmod.launch(
                    self._k_resconv_wide64,
                    (gx, (h + 3) // 4, c // 64),
                    (256,),
                    (in_buf, lw.w, lw.b, out_buf, h, w, c, alpha),
                    stream_ptr,
                )
            else:
                fn = self._k_resconv_wide32 if has_skip else self._k_conv_s1_wide32
                self._tcmod.launch(
                    fn,
                    (gx, (h + 3) // 4, c // 32),
                    (128,),
                    (in_buf, lw.w, lw.b, out_buf, h, w, c, alpha),
                    stream_ptr,
                )
            return

        if has_skip and tactic.startswith("splitk_") and self._splitk_ws is not None:
            ks = int(tactic.split("_", 1)[1])
            need_bytes = ks * h * w * c * 2
            if ks > 1 and (c // 32) % ks == 0 and self._splitk_ws.nbytes >= need_bytes:
                self._tcmod.launch(
                    self._k_resconv_wide32_f16_splitk,
                    (gx, (h + 3) // 4, (c // 32) * ks),
                    (128,),
                    (in_buf, lw.w, self._splitk_ws, h, w, c, ks),
                    stream_ptr,
                )
                total_u4 = h * w * (c >> 3)
                self._tcmod.launch(
                    self._k_splitk_reduce_res,
                    ((total_u4 + 255) // 256,),
                    (256,),
                    (self._splitk_ws, in_buf, lw.b, out_buf, h * w, c, ks, alpha),
                    stream_ptr,
                )
                return

        if has_skip and tactic == "wide64_8x16" and (c % 64) == 0:
            self._tcmod.launch(
                self._k_resconv_wide64_8x16_f16,
                (gx, (h + 7) // 8, c // 64),
                (256,),
                (in_buf, lw.w, lw.b, out_buf, h, w, c, alpha),
                stream_ptr,
            )
            return
        if has_skip and tactic == "wide48_8x16" and (c % 48) == 0:
            self._tcmod.launch(
                self._k_resconv_wide48_8x16_f16,
                (gx, (h + 7) // 8, c // 48),
                (192,),
                (in_buf, lw.w, lw.b, out_buf, h, w, c, alpha),
                stream_ptr,
            )
            return
        if has_skip and tactic == "wide64_4x16" and (c % 64) == 0:
            self._tcmod.launch(
                self._k_resconv_wide64_4x16_f16,
                (gx, (h + 3) // 4, c // 64),
                (128,),
                (in_buf, lw.w, lw.b, out_buf, h, w, c, alpha),
                stream_ptr,
            )
            return

        fn = self._k_resconv_wide32_f16 if has_skip else self._k_conv_s1_wide32_f16
        self._tcmod.launch(
            fn,
            (gx, (h + 3) // 4, c // 32),
            (128,),
            (in_buf, lw.w, lw.b, out_buf, h, w, c, alpha),
            stream_ptr,
        )

    def _launch_conv3x3_s1(
        self,
        lw: _LayerWeights,
        in_buf: _DeviceBuffer,
        out_buf: _DeviceBuffer,
        h: int,
        w: int,
        c: int,
        has_skip: bool,
        stream_ptr: int,
    ) -> None:
        alpha = np.float32(self.spec.leaky_alpha)
        gx = (w + 15) // 16
        if lw.prelu is not None:
            prelu_ptr = np.uint64(lw.prelu.ptr)
            if c == 16 and not has_skip:
                self._tcmod.launch(
                    self._k_conv_s1_16, (gx, (h + 7) // 8), (128,),
                    (in_buf, lw.w, lw.b, prelu_ptr, out_buf, h, w, alpha), stream_ptr,
                )
            else:
                fn = self._k_resconv_m16 if has_skip else self._k_conv_s1_m16
                self._tcmod.launch(
                    fn, (gx, (h + 3) // 4, (c + 31) // 32), (128,),
                    (in_buf, lw.w, lw.b, prelu_ptr, out_buf, h, w, c, alpha), stream_ptr,
                )
            return

        if (c % 32) == 0 and c >= 96:
            key = f"rcw:{h}x{w}x{c}"
            tactic = self._tactics.get(key) if has_skip else "wide32"
            if tactic is None:
                tactic = _analytical_resconv_wide_tactic(
                    h, w, c, self._sm_count,
                    acc_f16=self._acc_f16, use_cuda_graph=self._use_cuda_graph_req,
                )
            self._launch_resconv_wide_tactic(tactic, lw, in_buf, out_buf, h, w, c, has_skip, stream_ptr)
            return

        use_f16 = self._acc_f16
        rcs_tactic = ""
        if use_f16 and has_skip and c in (32, 48, 64):
            rcs_tactic = self._tactics.get(
                f"rcs:{h}x{w}x{c}",
                _analytical_resconv_small_tactic(h, w, c, self._sm_count, acc_f16=True),
            )
            use_f16 = rcs_tactic != "f32"

        if use_f16:
            if c == 16 and not has_skip:
                self._tcmod.launch(
                    self._k_conv_s1_16_f16, (gx, (h + 7) // 8), (128,),
                    (in_buf, lw.w, lw.b, out_buf, h, w, alpha), stream_ptr,
                )
                return
            if c == 32:
                fn = self._k_resconv_32_f16 if has_skip else self._k_conv_s1_32_f16
                self._tcmod.launch(
                    fn, (gx, (h + 7) // 8), (128,),
                    (in_buf, lw.w, lw.b, out_buf, h, w, alpha), stream_ptr,
                )
                return
            if c == 48 and has_skip:
                if rcs_tactic == "f16_4x16":
                    self._tcmod.launch(
                        self._k_resconv_48_4x16_f16, (gx, (h + 3) // 4), (192,),
                        (in_buf, lw.w, lw.b, out_buf, h, w, alpha), stream_ptr,
                    )
                else:
                    self._tcmod.launch(
                        self._k_resconv_48_f16, (gx, (h + 7) // 8), (192,),
                        (in_buf, lw.w, lw.b, out_buf, h, w, alpha), stream_ptr,
                    )
                return
            if c == 64 and has_skip:
                if rcs_tactic == "f16_4x16":
                    self._tcmod.launch(
                        self._k_resconv_64_4x16_f16, (gx, (h + 3) // 4), (128,),
                        (in_buf, lw.w, lw.b, out_buf, h, w, alpha), stream_ptr,
                    )
                else:
                    self._tcmod.launch(
                        self._k_resconv_64_f16, (gx, (h + 7) // 8), (256,),
                        (in_buf, lw.w, lw.b, out_buf, h, w, alpha), stream_ptr,
                    )
                return

        if c == 16 and not has_skip:
            self._tcmod.launch(
                self._k_conv_s1_16,
                (gx, (h + 7) // 8),
                (128,),
                (in_buf, lw.w, lw.b, np.uint64(0), out_buf, h, w, alpha),
                stream_ptr,
            )
        elif c == 32:
            fn = self._k_resconv_32 if has_skip else self._k_conv_s1_32
            self._tcmod.launch(
                fn,
                (gx, (h + 7) // 8),
                (256,),
                (in_buf, lw.w, lw.b, out_buf, h, w, alpha),
                stream_ptr,
            )
        elif c == 48 and has_skip:
            self._tcmod.launch(
                self._k_resconv_48,
                (gx, (h + 3) // 4),
                (192,),
                (in_buf, lw.w, lw.b, out_buf, h, w, alpha),
                stream_ptr,
            )
        elif c == 64 and has_skip:
            self._tcmod.launch(
                self._k_resconv_64,
                (gx, (h + 3) // 4),
                (256,),
                (in_buf, lw.w, lw.b, out_buf, h, w, alpha),
                stream_ptr,
            )
        else:
            fn = self._k_resconv_m16 if has_skip else self._k_conv_s1_m16
            self._tcmod.launch(
                fn,
                (gx, (h + 3) // 4, (c + 31) // 32),
                (128,),
                (in_buf, lw.w, lw.b, np.uint64(0), out_buf, h, w, c, alpha),
                stream_ptr,
            )

    def _launch_conv3x3_s2_tactic(
        self,
        tactic: str,
        lw: _LayerWeights,
        in_buf: _DeviceBuffer,
        out_buf: _DeviceBuffer,
        ih: int,
        iw: int,
        c_in: int,
        c_out: int,
        stream_ptr: int,
    ) -> None:
        oh, ow = ih >> 1, iw >> 1
        prelu_ptr = np.uint64(0 if lw.prelu is None else lw.prelu.ptr)
        alpha = np.float32(self.spec.leaky_alpha)
        gx, gy = (ow + 15) // 16, (oh + 3) // 4
        if (c_in, c_out) == (16, 32):
            fn = self._k_conv_s2_16to32_f16 if tactic == "f16" else self._k_conv_s2_16to32
            self._tcmod.launch(
                fn, (gx, gy), (128,),
                (in_buf, lw.w, lw.b, prelu_ptr, out_buf, ih, iw, alpha), stream_ptr,
            )
            return
        if (c_in, c_out) == (32, 48):
            fn = self._k_conv_s2_32to48_f16 if tactic == "f16" else self._k_conv_s2_32to48
            self._tcmod.launch(
                fn, (gx, gy), (256,),
                (in_buf, lw.w, lw.b, prelu_ptr, out_buf, ih, iw, alpha), stream_ptr,
            )
            return
        if (c_in, c_out) == (32, 64):
            fn = self._k_conv_s2_32to64_f16 if tactic == "f16" else self._k_conv_s2_32to64
            self._tcmod.launch(
                fn, (gx, gy), (256,),
                (in_buf, lw.w, lw.b, prelu_ptr, out_buf, ih, iw, alpha), stream_ptr,
            )
            return

        if tactic == "f16_64":
            gz = (c_out + 63) // 64
            self._tcmod.launch(
                self._k_conv_s2_gen_f16, (gx, gy, gz), (256,),
                (in_buf, lw.w, lw.b, prelu_ptr, out_buf, ih, iw, c_in, c_out, alpha), stream_ptr,
            )
        elif tactic == "f16_32":
            gz = (c_out + 31) // 32
            self._tcmod.launch(
                self._k_conv_s2_gen32_f16, (gx, gy, gz), (256,),
                (in_buf, lw.w, lw.b, prelu_ptr, out_buf, ih, iw, c_in, c_out, alpha), stream_ptr,
            )
        else:
            gz = (c_out + 31) // 32
            self._tcmod.launch(
                self._k_conv_s2_gen, (gx, gy, gz), (256,),
                (in_buf, lw.w, lw.b, prelu_ptr, out_buf, ih, iw, c_in, c_out, alpha), stream_ptr,
            )

    def _launch_conv3x3_s2(
        self,
        lw: _LayerWeights,
        in_buf: _DeviceBuffer,
        out_buf: _DeviceBuffer,
        ih: int,
        iw: int,
        c_in: int,
        c_out: int,
        stream_ptr: int,
    ) -> None:
        key = f"s2:{ih}x{iw}x{c_in}x{c_out}"
        tactic = self._tactics.get(key)
        if tactic is None:
            tactic = _analytical_conv_s2_tactic(
                ih, iw, c_in, c_out, self._sm_count, acc_f16=self._acc_f16
            )
        self._launch_conv3x3_s2_tactic(tactic, lw, in_buf, out_buf, ih, iw, c_in, c_out, stream_ptr)

    def _launch_warp_conv0_tactic(
        self,
        tactic: str,
        k: int,
        hb: int,
        wb: int,
        ht: int,
        wt: int,
        df_scale: np.float32,
        fl_in_scale: np.float32,
        stream_ptr: int,
    ) -> None:
        assert self._img0_work_rgba is not None and self._img1_work_rgba is not None
        assert self._f0_p is not None and self._f1_p is not None
        assert self._act_a is not None
        nxt_idx = k + 1
        bw = self._blk_w[nxt_idx]
        oh, ow = ht >> 1, wt >> 1
        fl_prev = np.uint64(0 if self._fl_buf[k] is None else self._fl_buf[k].ptr)
        fl_next_buf = self._fl_buf[nxt_idx]
        fl_next = np.uint64(0 if fl_next_buf is None else fl_next_buf.ptr)
        p_ptr = np.uint64(self._params_dev.ptr)
        c_feat = np.int32(self.spec.c_feat)
        alpha = np.float32(self.spec.leaky_alpha)
        c_enc = self.spec.c_enc
        is_coarse = (wt < self._w_f) or (ht < self._h_f)
        use_mip = is_coarse and self._use_coarse_mip
        c_out0 = bw.c_half

        if use_mip:
            assert self._img0_half_rgba is not None and self._img1_half_rgba is not None
            assert self._f0_half_p is not None and self._f1_half_p is not None
            src_img0, src_img1 = self._img0_half_rgba, self._img1_half_rgba
            src_f0, src_f1 = self._f0_half_p, self._f1_half_p
            src_f0b, src_f1b = self._f0_half_pb, self._f1_half_pb
            src_h, src_w = self._h_f >> 1, self._w_f >> 1
        else:
            src_img0, src_img1 = self._img0_work_rgba, self._img1_work_rgba
            src_f0, src_f1 = self._f0_p, self._f1_p
            src_f0b, src_f1b = self._f0_pb, self._f1_pb
            src_h, src_w = self._h_f, self._w_f

        if tactic == "f16":
            blk_w = (320,)
            if is_coarse:
                tbl = self._k_warp_mip2_f16 if use_mip else self._k_warp_box_f16
                if c_out0 == 16:
                    nt, fn = 1, tbl[1]
                elif c_out0 == 32:
                    nt, fn = 2, tbl[2]
                elif c_out0 == 48:
                    nt, fn = 3, tbl[3]
                elif c_out0 == 64:
                    nt, fn = 4, tbl[4]
                elif c_out0 == 96:
                    nt, fn = 6, tbl[6]
                else:
                    nt, fn = 8, tbl[8]
            else:
                if c_out0 == 16:
                    nt, fn = 1, self._k_warp_nobox_f16[1]
                elif c_out0 == 32:
                    nt, fn = 2, self._k_warp_nobox_f16[2]
                else:
                    nt, fn = 4, self._k_warp_nobox_f16[4]
        else:
            blk_w = (256,)
            if is_coarse:
                tbl = self._k_warp_mip2 if use_mip else self._k_warp_box
                if c_out0 == 16:
                    nt, fn = 1, tbl[1]
                elif c_out0 == 32:
                    nt, fn = 2, tbl[2]
                elif c_out0 == 48:
                    nt, fn = 3, tbl[3]
                else:
                    nt, fn = 4, tbl[4]
            else:
                if c_out0 == 16:
                    nt, fn = 1, self._k_warp_nobox[1]
                elif c_out0 == 32:
                    nt, fn = 2, self._k_warp_nobox[2]
                else:
                    nt, fn = 4, self._k_warp_nobox[4]

        gz = (c_out0 + nt * 16 - 1) // (nt * 16)
        grid_w = ((ow + 15) // 16, (oh + 3) // 4, gz)
        prelu0 = np.uint64(0 if bw.conv0_0.prelu is None else bw.conv0_0.prelu.ptr)

        if c_enc == 16:
            assert src_f0b is not None and src_f1b is not None
            self._tcmod.launch(
                fn,
                grid_w,
                blk_w,
                (
                    src_img0, src_img1,
                    src_f0, src_f0b, src_f1, src_f1b,
                    fl_prev, self._b_out[k], p_ptr,
                    bw.conv0_0.w, bw.conv0_0.b, prelu0,
                    self._act_a, fl_next,
                    src_h, src_w, hb, wb, ht, wt,
                    c_out0, c_feat, df_scale, fl_in_scale, alpha,
                ),
                stream_ptr,
            )
        else:
            self._tcmod.launch(
                fn,
                grid_w,
                blk_w,
                (
                    src_img0, src_img1,
                    src_f0, src_f1,
                    fl_prev, self._b_out[k], p_ptr,
                    bw.conv0_0.w, bw.conv0_0.b, prelu0,
                    self._act_a, fl_next,
                    src_h, src_w, hb, wb, ht, wt,
                    c_out0, c_feat, df_scale, fl_in_scale, alpha,
                ),
                stream_ptr,
            )

    def _resolve_shape_tactics(self, stream_ptr: int) -> None:
        """Resolve per-(op, shape) optimal precompiled tactics (analytical or ~50 ms Micro-Autotuner)."""
        import time as _time

        assert self._act_a is not None and self._act_b is not None and self._b0_in is not None
        self._tactics.clear()
        self._last_autotune_ms = 0.0

        # Collect unique tactic tasks needed for this (model, resolution)
        tasks: list[tuple[str, str, Any]] = []
        seen: set[str] = set()

        def add_task(key: str, kind: str, meta: Any) -> None:
            if key not in seen:
                seen.add(key)
                tasks.append((key, kind, meta))

        # Block 0 conv0.0 (Conv3x3_s2)
        div0 = self.spec.scales[0]
        h0, w0 = self._h_f // div0, self._w_f // div0
        bw0 = self._blk_w[0]
        k0_pad = _pad16(bw0.c_in_raw)
        if self._acc_f16:
            add_task(f"s2:{h0}x{w0}x{k0_pad}x{bw0.c_half}", "s2", (bw0.conv0_0, self._b0_in, self._act_a, h0, w0, k0_pad, bw0.c_half))

        for k, bw in enumerate(self._blk_w):
            div = self.spec.scales[k]
            hk, wk = self._h_f // div, self._w_f // div
            hh, wh = hk >> 1, wk >> 1
            hq, wq = hk >> 2, wk >> 2
            if self._acc_f16:
                add_task(f"s2:{hh}x{wh}x{bw.c_half}x{bw.c_main}", "s2", (bw.conv0_1, self._act_a, self._act_b, hh, wh, bw.c_half, bw.c_main))
            if bw.convblocks and bw.convblocks[0].prelu is None:
                c = bw.c_main
                if (c % 32) == 0 and c >= 96:
                    add_task(f"rcw:{hq}x{wq}x{c}", "rcw", (bw.convblocks[0], hq, wq, c))
                elif self._acc_f16 and c in (32, 48, 64):
                    add_task(f"rcs:{hq}x{wq}x{c}", "rcs", (bw.convblocks[0], hq, wq, c))

        if self._acc_f16:
            for k in range(self.spec.n_blocks - 1):
                nxt_idx = k + 1
                div_cur = self.spec.scales[k]
                div_nxt = self.spec.scales[nxt_idx]
                hb, wb = self._h_f // div_cur, self._w_f // div_cur
                ht, wt = self._h_f // div_nxt, self._w_f // div_nxt
                is_coarse = (wt < self._w_f) or (ht < self._h_f)
                mode_tag = "m2" if (is_coarse and self._use_coarse_mip) else f"b{int(is_coarse)}"
                c_out0 = self._blk_w[nxt_idx].c_half
                wkey = f"w0:c{self.spec.c_enc}:{mode_tag}:{ht}x{wt}x{c_out0}:f{self.spec.c_feat}"
                add_task(wkey, "w0", (k, hb, wb, ht, wt, np.float32(float(div_cur)), np.float32(1.0 / float(div_nxt))))

        # Fast path: analytical dispatch (0 ms)
        if self._autotune_mode == "off":
            for key, kind, meta in tasks:
                if kind == "rcw":
                    _lw, hq, wq, c = meta
                    self._tactics[key] = _analytical_resconv_wide_tactic(
                        hq, wq, c, self._sm_count,
                        acc_f16=self._acc_f16, use_cuda_graph=self._use_cuda_graph_req,
                    )
                elif kind == "rcs":
                    _lw, hq, wq, c = meta
                    self._tactics[key] = _analytical_resconv_small_tactic(
                        hq, wq, c, self._sm_count, acc_f16=self._acc_f16
                    )
                elif kind == "s2":
                    _lw, _inb, _outb, ih, iw, cin, cout = meta
                    self._tactics[key] = _analytical_conv_s2_tactic(
                        ih, iw, cin, cout, self._sm_count, acc_f16=self._acc_f16
                    )
                else:
                    self._tactics[key] = "f16" if self._acc_f16 else "f32"
            return

        # Check persistent cache first
        low_tdp_t4 = _is_low_tdp_sm75(self._sm_version, str(self._dev_info.get("name", "")))
        missing: list[tuple[str, str, Any]] = []
        for key, kind, meta in tasks:
            cached = self._tactic_cache.get(key)
            if cached is not None and low_tdp_t4:
                if kind == "rcw" and cached == "wide64_4x16":
                    cached = None
                elif kind == "rcs" and cached == "f16_4x16":
                    _lw, hq, wq, _c = meta
                    if ((wq + 15) // 16) * ((hq + 7) // 8) >= 2 * self._sm_count:
                        cached = None
            if cached is not None:
                self._tactics[key] = cached
            else:
                missing.append((key, kind, meta))

        if not missing:
            return

        # Zero newly allocated scratch buffers so timed kernels see finite inputs (no NaN/denormal distortion)
        t0 = _time.perf_counter()
        rt = self._rt
        for buf in (
            self._act_a, self._act_b, self._b0_in, self._splitk_ws,
            self._img0_work_rgba, self._img1_work_rgba,
            self._img0_half_rgba, self._img1_half_rgba,
            self._f0_p, self._f1_p, self._f0_pb, self._f1_pb,
            self._f0_half_p, self._f1_half_p, self._f0_half_pb, self._f1_half_pb,
        ):
            if buf is not None:
                _check_rt(rt, rt.cudaMemsetAsync(buf.ptr, 0, buf.nbytes, stream_ptr), "zero autotune scratch")
        for buf in self._b_out:
            _check_rt(rt, rt.cudaMemsetAsync(buf.ptr, 0, buf.nbytes, stream_ptr), "zero autotune b_out")
        for buf in self._fl_buf:
            if buf is not None:
                _check_rt(rt, rt.cudaMemsetAsync(buf.ptr, 0, buf.nbytes, stream_ptr), "zero autotune fl")
        self._kmod.launch(
            self._k_set_params, (1,), (1,),
            (np.uint64(self._params_dev.ptr), np.uint64(0), np.float32(0.5), 0, 0),
            stream_ptr,
        )

        # Wake GPU clocks out of idle P-state (~35 ms) so early candidates are not penalized
        wake_bw = self._blk_w[-1]
        wake_div = self.spec.scales[-1]
        wake_hq, wake_wq = (self._h_f // wake_div) >> 2, (self._w_f // wake_div) >> 2
        if wake_bw.convblocks:
            t_wake = _time.perf_counter()
            for _ in range(24):
                self._launch_conv3x3_s1(
                    wake_bw.convblocks[0], self._act_b, self._act_a,
                    wake_hq, wake_wq, wake_bw.c_main, True, stream_ptr,
                )
            _check_rt(rt, rt.cudaStreamSynchronize(stream_ptr), "autotune clock wake")
            while (_time.perf_counter() - t_wake) < 0.035:
                for _ in range(16):
                    self._launch_conv3x3_s1(
                        wake_bw.convblocks[0], self._act_b, self._act_a,
                        wake_hq, wake_wq, wake_bw.c_main, True, stream_ptr,
                    )
                _check_rt(rt, rt.cudaStreamSynchronize(stream_ptr), "autotune clock wake")

        def _put_default_first(names: list[str], default_name: str) -> list[str]:
            if default_name in names:
                return [default_name] + [n for n in names if n != default_name]
            return names

        cap_stream = self._capture_stream if self._use_cuda_graph_req else 0
        alpha = np.float32(self.spec.leaky_alpha)
        for key, kind, meta in missing:
            candidates: list[tuple[str, Any]] = []
            if kind == "rcw":
                lw, hq, wq, c = meta
                if self._acc_f16:
                    names = ["wide32"]
                    if (c % 64) == 0:
                        if not low_tdp_t4:
                            names.append("wide64_4x16")
                        names.append("wide64_8x16")
                    if (c % 48) == 0:
                        names.append("wide48_8x16")
                    if self._use_cuda_graph_req and self._splitk_ws is not None:
                        for ks in _candidate_resconv_ksplits(
                            hq, wq, c, self._sm_count, acc_f16=True, use_cuda_graph=True
                        ):
                            if self._splitk_ws.nbytes >= ks * hq * wq * c * 2:
                                names.append(f"splitk_{ks}")
                else:
                    names = ["wide32"] + (["wide64"] if (c % 64) == 0 else [])
                ana_rcw = _analytical_resconv_wide_tactic(
                    hq, wq, c, self._sm_count,
                    acc_f16=self._acc_f16, use_cuda_graph=self._use_cuda_graph_req,
                )
                names = _put_default_first(names, ana_rcw)
                for name in names:
                    candidates.append((
                        name,
                        lambda s, n=name, _lw=lw, _h=hq, _w=wq, _c=c: self._launch_resconv_wide_tactic(
                            n, _lw, self._act_b, self._act_a, _h, _w, _c, True, s
                        ),
                    ))
            elif kind == "rcs":
                lw, hq, wq, c = meta
                gx = (wq + 15) // 16
                ana_rcs = _analytical_resconv_small_tactic(hq, wq, c, self._sm_count, acc_f16=True)
                if c == 32:
                    cand_map = {
                        "f16": lambda s, _lw=lw, _h=hq, _w=wq, _gx=gx: self._tcmod.launch(
                            self._k_resconv_32_f16, (_gx, (_h + 7) // 8), (128,),
                            (self._act_b, _lw.w, _lw.b, self._act_a, _h, _w, alpha), s),
                        "f32": lambda s, _lw=lw, _h=hq, _w=wq, _gx=gx: self._tcmod.launch(
                            self._k_resconv_32, (_gx, (_h + 7) // 8), (256,),
                            (self._act_b, _lw.w, _lw.b, self._act_a, _h, _w, alpha), s),
                    }
                    names = _put_default_first(["f16", "f32"], ana_rcs)
                elif c == 48:
                    cand_map = {
                        "f16_8x16": lambda s, _lw=lw, _h=hq, _w=wq, _gx=gx: self._tcmod.launch(
                            self._k_resconv_48_f16, (_gx, (_h + 7) // 8), (192,),
                            (self._act_b, _lw.w, _lw.b, self._act_a, _h, _w, alpha), s),
                        "f16_4x16": lambda s, _lw=lw, _h=hq, _w=wq, _gx=gx: self._tcmod.launch(
                            self._k_resconv_48_4x16_f16, (_gx, (_h + 3) // 4), (192,),
                            (self._act_b, _lw.w, _lw.b, self._act_a, _h, _w, alpha), s),
                        "f32": lambda s, _lw=lw, _h=hq, _w=wq, _gx=gx: self._tcmod.launch(
                            self._k_resconv_48, (_gx, (_h + 3) // 4), (192,),
                            (self._act_b, _lw.w, _lw.b, self._act_a, _h, _w, alpha), s),
                    }
                    allow_4x16_rcs = (not low_tdp_t4) or (gx * ((hq + 7) // 8) < 2 * self._sm_count)
                    base_rcs = ["f16_8x16", "f16_4x16", "f32"] if allow_4x16_rcs else ["f16_8x16", "f32"]
                    names = _put_default_first(base_rcs, ana_rcs if allow_4x16_rcs else "f16_8x16")
                else:  # c == 64
                    cand_map = {
                        "f16_8x16": lambda s, _lw=lw, _h=hq, _w=wq, _gx=gx: self._tcmod.launch(
                            self._k_resconv_64_f16, (_gx, (_h + 7) // 8), (256,),
                            (self._act_b, _lw.w, _lw.b, self._act_a, _h, _w, alpha), s),
                        "f16_4x16": lambda s, _lw=lw, _h=hq, _w=wq, _gx=gx: self._tcmod.launch(
                            self._k_resconv_64_4x16_f16, (_gx, (_h + 3) // 4), (128,),
                            (self._act_b, _lw.w, _lw.b, self._act_a, _h, _w, alpha), s),
                        "f32": lambda s, _lw=lw, _h=hq, _w=wq, _gx=gx: self._tcmod.launch(
                            self._k_resconv_64, (_gx, (_h + 3) // 4), (256,),
                            (self._act_b, _lw.w, _lw.b, self._act_a, _h, _w, alpha), s),
                    }
                    allow_4x16_rcs = (not low_tdp_t4) or (gx * ((hq + 7) // 8) < 2 * self._sm_count)
                    base_rcs = ["f16_8x16", "f16_4x16", "f32"] if allow_4x16_rcs else ["f16_8x16", "f32"]
                    names = _put_default_first(base_rcs, ana_rcs if allow_4x16_rcs else "f16_8x16")
                candidates = [(n, cand_map[n]) for n in names]
            elif kind == "s2":
                lw, in_b, out_b, ih, iw, cin, cout = meta
                names = ["f16", "f32"] if (cin, cout) in ((16, 32), (32, 48), (32, 64)) else ["f16_32", "f16_64", "f32_32"]
                ana_s2 = _analytical_conv_s2_tactic(ih, iw, cin, cout, self._sm_count, acc_f16=self._acc_f16)
                names = _put_default_first(names, ana_s2)
                for name in names:
                    candidates.append((
                        name,
                        lambda s, n=name, _lw=lw, _ib=in_b, _ob=out_b, _ih=ih, _iw=iw, _ci=cin, _co=cout: self._launch_conv3x3_s2_tactic(
                            n, _lw, _ib, _ob, _ih, _iw, _ci, _co, s
                        ),
                    ))
            elif kind == "w0":
                k_idx, hb, wb, ht, wt, dfs, fls = meta
                for name in ("f16", "f32"):
                    candidates.append((
                        name,
                        lambda s, n=name, _k=k_idx, _hb=hb, _wb=wb, _ht=ht, _wt=wt, _d=dfs, _f=fls: self._launch_warp_conv0_tactic(
                            n, _k, _hb, _wb, _ht, _wt, _d, _f, s
                        ),
                    ))

            if candidates:
                winner, _timings = benchmark_candidates(
                    rt, stream_ptr, candidates, capture_stream=cap_stream
                )
                self._tactics[key] = winner
                self._tactic_cache.set(key, winner)

        _check_rt(rt, rt.cudaStreamSynchronize(stream_ptr), "sync after autotune")
        self._tactic_cache.save()
        self._last_autotune_ms = (_time.perf_counter() - t0) * 1000.0

    def _run_encode_tc(
        self,
        img_work_rgba: _DeviceBuffer,
        img_half_rgba: _DeviceBuffer | None,
        feat_pa: _DeviceBuffer,
        feat_pb: _DeviceBuffer | None,
        feat_half_pa: _DeviceBuffer | None,
        feat_half_pb: _DeviceBuffer | None,
        stream_ptr: int,
    ) -> None:
        assert self._act_a is not None and self._act_b is not None
        ew = self._enc_w
        h_f, w_f = self._h_f, self._w_f
        hh, wh = h_f >> 1, w_f >> 1
        alpha = np.float32(self.spec.leaky_alpha)

        # Scaled mode (e.g. 4K s=0.5): emit 1/2-res anti-aliased img_half inside enc CUDA graph
        if self._is_scaled and self._use_coarse_mip and img_half_rgba is not None:
            self._tcmod.launch(
                self._k_ds_rgba,
                self._grid_half_32x8,
                (32, 8),
                (img_work_rgba, img_half_rgba, h_f, w_f, hh, wh),
                stream_ptr,
            )

        # 1) cnn0: RGBX [h_f, w_f] -> NHWC [hh, wh, c_mid]
        has_act = 0 if ew.encode_kind == "seq2" else 1
        prelu0 = np.uint64(0 if ew.cnn0.prelu is None else ew.cnn0.prelu.ptr)
        gx0, gy0 = (wh + 15) // 16, (hh + 3) // 4
        if ew.c_mid == 16:
            self._tcmod.launch(
                self._k_enc_conv0_nt1,
                (gx0, gy0, 1),
                (256,),
                (img_work_rgba, ew.cnn0.w, ew.cnn0.b, prelu0, self._act_a, h_f, w_f, ew.c_mid, has_act, alpha),
                stream_ptr,
            )
        else:
            gz0 = (ew.c_mid + 31) // 32
            self._tcmod.launch(
                self._k_enc_conv0_nt2,
                (gx0, gy0, gz0),
                (256,),
                (img_work_rgba, ew.cnn0.w, ew.cnn0.b, prelu0, self._act_a, h_f, w_f, ew.c_mid, has_act, alpha),
                stream_ptr,
            )

        cur = self._act_a
        if ew.encode_kind == "head":
            assert ew.cnn1 is not None and ew.cnn2 is not None
            self._launch_conv3x3_s1(ew.cnn1, self._act_a, self._act_b, hh, wh, ew.c_mid, False, stream_ptr)
            self._launch_conv3x3_s1(ew.cnn2, self._act_b, self._act_a, hh, wh, ew.c_mid, False, stream_ptr)
            cur = self._act_a

        # 2) cnn3 + D2S(2) -> direct packed feat_pa (/ feat_pb) + optional 1/2 mipmap feat_half
        enc_f16 = _use_enc_d2s2_f16(self._acc_f16, self._sm_version, ew.c_enc)
        gx3 = (wh + 15) // 16
        gy3 = (hh + 7) // 8 if enc_f16 else (hh + 3) // 4
        fn_enc3 = self._k_enc_d2s2_f16 if enc_f16 else self._k_enc_d2s2
        fh_pa_ptr = np.uint64(0 if (not self._use_coarse_mip or feat_half_pa is None) else feat_half_pa.ptr)
        if ew.c_enc == 16:
            assert feat_pb is not None
            fh_pb_ptr = np.uint64(0 if (not self._use_coarse_mip or feat_half_pb is None) else feat_half_pb.ptr)
            self._tcmod.launch(
                fn_enc3,
                (gx3, gy3),
                (256,),
                (cur, ew.cnn3.w, ew.cnn3.b, feat_pa, feat_pb, fh_pa_ptr, fh_pb_ptr, hh, wh, ew.c_mid),
                stream_ptr,
            )
        else:
            self._tcmod.launch(
                fn_enc3,
                (gx3, gy3),
                (256,),
                (cur, ew.cnn3.w, ew.cnn3.b, feat_pa, fh_pa_ptr, hh, wh, ew.c_mid),
                stream_ptr,
            )

    def _encode_slot(
        self,
        src_ptr: int,
        src_fmt: int,
        img_full_rgba: _DeviceBuffer,
        img_work_rgba: _DeviceBuffer,
        img_half_rgba: _DeviceBuffer | None,
        feat_pa: _DeviceBuffer,
        feat_pb: _DeviceBuffer | None,
        feat_half_pa: _DeviceBuffer | None,
        feat_half_pb: _DeviceBuffer | None,
        stream_ptr: int,
    ) -> None:
        if not self._is_scaled:
            if self._use_coarse_mip and img_half_rgba is not None:
                # Single-pass input read emits BOTH full-res RGBX and 1/2-res 2x2 box-averaged RGBX!
                self._tcmod.launch(
                    self._k_pad_2x_rgba[src_fmt],
                    self._grid_half_32x8,
                    (32, 8),
                    (
                        np.uint64(src_ptr),
                        img_full_rgba,
                        img_half_rgba,
                        self._h_orig,
                        self._w_orig,
                        self._h_pad,
                        self._w_pad,
                    ),
                    stream_ptr,
                )
            else:
                self._kmod.launch(
                    self._k_pad_rgba[src_fmt],
                    self._grid_pad_2px,
                    (32, 8),
                    (
                        np.uint64(src_ptr),
                        img_full_rgba,
                        self._h_orig,
                        self._w_orig,
                        self._h_pad,
                        self._w_pad,
                    ),
                    stream_ptr,
                )
        elif self._is_exact_2x:
            self._tcmod.launch(
                self._k_pad_2x_rgba[src_fmt],
                self._grid_work_32x8,
                (32, 8),
                (
                    np.uint64(src_ptr),
                    img_full_rgba,
                    img_work_rgba,
                    self._h_orig,
                    self._w_orig,
                    self._h_pad,
                    self._w_pad,
                ),
                stream_ptr,
            )
        else:
            self._kmod.launch(
                self._k_pad_rgba[src_fmt],
                self._grid_pad_2px,
                (32, 8),
                (
                    np.uint64(src_ptr),
                    img_full_rgba,
                    self._h_orig,
                    self._w_orig,
                    self._h_pad,
                    self._w_pad,
                ),
                stream_ptr,
            )
            self._tcmod.launch(
                self._k_ds_rgba,
                self._grid_work_32x8,
                (32, 8),
                (
                    img_full_rgba,
                    img_work_rgba,
                    self._h_pad,
                    self._w_pad,
                    self._h_f,
                    self._w_f,
                ),
                stream_ptr,
            )

        if self._use_cuda_graph:
            ekey = (img_work_rgba.ptr, feat_pa.ptr, int(self._use_coarse_mip))
            e_entry = self._enc_graph_cache.get(ekey)
            if e_entry is not None:
                _check_rt(self._rt, self._rt.cudaGraphLaunch(e_entry[0], stream_ptr), "cudaGraphLaunch enc")
                self.encode_runs += 1
                return
            try:
                _check_rt(self._rt, self._rt.cudaStreamSynchronize(stream_ptr), "pre-enc-capture sync")
                mode = self._rt.cudaStreamCaptureMode.cudaStreamCaptureModeRelaxed
                _check_rt(self._rt, self._rt.cudaStreamBeginCapture(self._capture_stream, mode), "beginCapture enc")
                try:
                    self._run_encode_tc(
                        img_work_rgba, img_half_rgba, feat_pa, feat_pb,
                        feat_half_pa, feat_half_pb, self._capture_stream,
                    )
                except Exception:
                    try:
                        self._rt.cudaStreamEndCapture(self._capture_stream)
                    except Exception:
                        pass
                    raise
                err, graph = self._rt.cudaStreamEndCapture(self._capture_stream)
                _check_rt(self._rt, err, "endCapture enc")
                err, g_exec = self._rt.cudaGraphInstantiate(graph, 0)
                _check_rt(self._rt, err, "graphInstantiate enc")
                self._enc_graph_cache[ekey] = (g_exec, graph)
                _check_rt(self._rt, self._rt.cudaGraphLaunch(g_exec, stream_ptr), "cudaGraphLaunch enc")
                self.encode_runs += 1
                return
            except Exception:
                pass

        self._run_encode_tc(
            img_work_rgba, img_half_rgba, feat_pa, feat_pb,
            feat_half_pa, feat_half_pb, stream_ptr,
        )
        self.encode_runs += 1

    def _d2d_copy(self, dst: _DeviceBuffer, src: _DeviceBuffer, nbytes: int, stream_ptr: int) -> None:
        d2d = self._rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice
        _check_rt(self._rt, self._rt.cudaMemcpyAsync(dst.ptr, src.ptr, nbytes, d2d, stream_ptr), "d2d dup")

    def _prepare_pair(
        self,
        prev_idx: int | None,
        cur_idx: int | None,
        src0_ptr: int,
        src1_ptr: int,
        src_fmt: int,
        stream_ptr: int,
    ) -> None:
        assert self._img0_full_rgba is not None and self._img1_full_rgba is not None
        assert self._img0_work_rgba is not None and self._img1_work_rgba is not None
        assert self._f0_p is not None and self._f1_p is not None

        if prev_idx is not None and prev_idx == self._f1_id:
            self._f0_p, self._f1_p = self._f1_p, self._f0_p
            self._f0_pb, self._f1_pb = self._f1_pb, self._f0_pb
            self._f0_half_p, self._f1_half_p = self._f1_half_p, self._f0_half_p
            self._f0_half_pb, self._f1_half_pb = self._f1_half_pb, self._f0_half_pb
            self._img0_full_rgba, self._img1_full_rgba = self._img1_full_rgba, self._img0_full_rgba
            self._img0_half_rgba, self._img1_half_rgba = self._img1_half_rgba, self._img0_half_rgba
            if self._is_scaled:
                self._img0_work_rgba, self._img1_work_rgba = self._img1_work_rgba, self._img0_work_rgba
            else:
                self._img0_work_rgba, self._img1_work_rgba = self._img0_full_rgba, self._img1_full_rgba
            self._f0_id, self._f1_id = self._f1_id, self._f0_id

        if prev_idx is not None and prev_idx == self._f0_id:
            self.encode_hits += 1
        else:
            self._encode_slot(
                src0_ptr, src_fmt, self._img0_full_rgba, self._img0_work_rgba,
                self._img0_half_rgba, self._f0_p, self._f0_pb,
                self._f0_half_p, self._f0_half_pb, stream_ptr,
            )
            self._f0_id = prev_idx

        if cur_idx is not None and cur_idx == self._f1_id:
            self.encode_hits += 1
        elif cur_idx is not None and cur_idx == self._f0_id:
            self._d2d_copy(self._img1_full_rgba, self._img0_full_rgba, self._img0_full_rgba.nbytes, stream_ptr)
            if self._is_scaled:
                self._d2d_copy(self._img1_work_rgba, self._img0_work_rgba, self._img0_work_rgba.nbytes, stream_ptr)
            if self._img0_half_rgba is not None and self._img1_half_rgba is not None:
                self._d2d_copy(self._img1_half_rgba, self._img0_half_rgba, self._img0_half_rgba.nbytes, stream_ptr)
            self._d2d_copy(self._f1_p, self._f0_p, self._f0_p.nbytes, stream_ptr)
            if self._f0_pb is not None and self._f1_pb is not None:
                self._d2d_copy(self._f1_pb, self._f0_pb, self._f0_pb.nbytes, stream_ptr)
            if self._f0_half_p is not None and self._f1_half_p is not None:
                self._d2d_copy(self._f1_half_p, self._f0_half_p, self._f0_half_p.nbytes, stream_ptr)
            if self._f0_half_pb is not None and self._f1_half_pb is not None:
                self._d2d_copy(self._f1_half_pb, self._f0_half_pb, self._f0_half_pb.nbytes, stream_ptr)
            self._f1_id = cur_idx
            self.encode_hits += 1
        else:
            self._encode_slot(
                src1_ptr, src_fmt, self._img1_full_rgba, self._img1_work_rgba,
                self._img1_half_rgba, self._f1_p, self._f1_pb,
                self._f1_half_p, self._f1_half_pb, stream_ptr,
            )
            self._f1_id = cur_idx

    def _run_block_body(self, k: int, hk: int, wk: int, stream_ptr: int) -> None:
        """Run conv0.1 -> convblock[0..7] -> lastconv for block ``k`` (conv0.0 output in ``_act_a``)."""
        assert self._act_a is not None and self._act_b is not None
        bw = self._blk_w[k]
        hh, wh = hk >> 1, wk >> 1
        hq, wq = hk >> 2, wk >> 2

        # conv0.1: [hh, wh, c_half] -> [hq, wq, c_main]
        self._launch_conv3x3_s2(bw.conv0_1, self._act_a, self._act_b, hh, wh, bw.c_half, bw.c_main, stream_ptr)

        # convblock.0..N-1 ping-pong
        cur, nxt = self._act_b, self._act_a
        for cb in bw.convblocks:
            self._launch_conv3x3_s1(cb, cur, nxt, hq, wq, bw.c_main, True, stream_ptr)
            cur, nxt = nxt, cur

        # lastconv: [hq, wq, c_main] -> planar [c_out, hk, wk]
        gx_lc = (wq + 15) // 16
        if self._acc_f16:
            if bw.c_main == 32 and bw.c_out == 5:
                self._tcmod.launch(
                    self._k_lastconv_32to5_f16,
                    (gx_lc, (hq + 7) // 8),
                    (256,),
                    (cur, bw.lastconv.w, bw.lastconv.b, self._b_out[k], hq, wq),
                    stream_ptr,
                )
            elif bw.c_out == 5:
                self._tcmod.launch(
                    self._k_lastconv_c5_f16,
                    (gx_lc, (hq + 7) // 8),
                    (256,),
                    (cur, bw.lastconv.w, bw.lastconv.b, self._b_out[k], hq, wq, bw.c_main),
                    stream_ptr,
                )
            else:
                gz_lc = (bw.c_out + 3) // 4
                self._tcmod.launch(
                    self._k_lastconv_gen_f16,
                    (gx_lc, (hq + 3) // 4, gz_lc),
                    (128,),
                    (cur, bw.lastconv.w, bw.lastconv.b, self._b_out[k], hq, wq, bw.c_main, bw.c_out),
                    stream_ptr,
                )
        elif bw.c_main == 32 and bw.c_out == 5:
            self._tcmod.launch(
                self._k_lastconv_32to5,
                (gx_lc, (hq + 3) // 4),
                (256,),
                (cur, bw.lastconv.w, bw.lastconv.b, self._b_out[k], hq, wq),
                stream_ptr,
            )
        else:
            gz_lc = (bw.c_out + 3) // 4
            self._tcmod.launch(
                self._k_lastconv_gen,
                (gx_lc, (hq + 3) // 4, gz_lc),
                (256,),
                (cur, bw.lastconv.w, bw.lastconv.b, self._b_out[k], hq, wq, bw.c_main, bw.c_out),
                stream_ptr,
            )

    def _run_synthesize_body(self, out_ptr: int, out_fmt: int, stream_ptr: int) -> None:
        assert self._img0_full_rgba is not None and self._img1_full_rgba is not None
        assert self._img0_work_rgba is not None and self._img1_work_rgba is not None
        assert self._f0_p is not None and self._f1_p is not None
        assert self._act_a is not None and self._b0_in is not None

        p_ptr = np.uint64(self._params_dev.ptr)
        c_feat = np.int32(self.spec.c_feat)
        alpha = np.float32(self.spec.leaky_alpha)
        c_enc = self.spec.c_enc

        # --- Block 0: pack_b0_nhwc -> conv0.0 -> conv0.1 -> convblock -> lastconv ---
        div0 = self.spec.scales[0]
        h0, w0 = self._h_f // div0, self._w_f // div0
        grid_b0 = ((w0 + 15) // 16, (h0 + 15) // 16)
        if c_enc == 16:
            assert self._f0_pb is not None and self._f1_pb is not None
            self._tcmod.launch(
                self._k_pack_b0,
                grid_b0,
                (16, 16),
                (
                    self._img0_work_rgba, self._img1_work_rgba,
                    self._f0_p, self._f0_pb, self._f1_p, self._f1_pb,
                    p_ptr, self._b0_in, self._h_f, self._w_f, h0, w0,
                ),
                stream_ptr,
            )
        else:
            self._tcmod.launch(
                self._k_pack_b0,
                grid_b0,
                (16, 16),
                (
                    self._img0_work_rgba, self._img1_work_rgba,
                    self._f0_p, self._f1_p,
                    p_ptr, self._b0_in, self._h_f, self._w_f, h0, w0,
                ),
                stream_ptr,
            )
        bw0 = self._blk_w[0]
        k0_pad = _pad16(bw0.c_in_raw)
        self._launch_conv3x3_s2(bw0.conv0_0, self._b0_in, self._act_a, h0, w0, k0_pad, bw0.c_half, stream_ptr)
        self._run_block_body(0, h0, w0, stream_ptr)

        # --- Blocks 1 .. N-1: FusedWarpConv0 -> conv0.1 -> convblock -> lastconv ---
        for k in range(self.spec.n_blocks - 1):
            nxt_idx = k + 1
            div_cur = self.spec.scales[k]
            div_nxt = self.spec.scales[nxt_idx]
            hb, wb = self._h_f // div_cur, self._w_f // div_cur
            ht, wt = self._h_f // div_nxt, self._w_f // div_nxt
            df_scale = np.float32(float(div_cur))
            fl_in_scale = np.float32(1.0 / float(div_nxt))
            is_coarse = (wt < self._w_f) or (ht < self._h_f)
            mode_tag = "m2" if (is_coarse and self._use_coarse_mip) else f"b{int(is_coarse)}"
            c_out0 = self._blk_w[nxt_idx].c_half
            if self._acc_f16:
                wkey = f"w0:c{c_enc}:{mode_tag}:{ht}x{wt}x{c_out0}:f{self.spec.c_feat}"
                wtactic = self._tactics.get(wkey, "f16")
            else:
                wtactic = "f32"
            self._launch_warp_conv0_tactic(wtactic, k, hb, wb, ht, wt, df_scale, fl_in_scale, stream_ptr)
            self._run_block_body(nxt_idx, ht, wt, stream_ptr)

        # --- Final warp & blend (Part C: reads coarse fl_prev + b_prev_out directly, zero fl_buf[-1]!) ---
        if self.spec.n_blocks >= 2:
            prev_k = self.spec.n_blocks - 2
            div_prev = self.spec.scales[prev_k]
            hb_prev, wb_prev = self._h_f // div_prev, self._w_f // div_prev
            fl_prev_coarse = np.uint64(0 if self._fl_buf[prev_k] is None else self._fl_buf[prev_k].ptr)
            df_scale_prev = np.float32(float(div_prev))
            if self._is_exact_2x:
                self._tcmod.launch(
                    self._k_final_blend_coarse_2x2[out_fmt],
                    self._grid_work_16,
                    (16, 16),
                    (
                        self._img0_full_rgba,
                        self._img1_full_rgba,
                        fl_prev_coarse,
                        self._b_out[prev_k],
                        self._b_out[-1],
                        np.uint64(out_ptr),
                        self._h_orig,
                        self._w_orig,
                        self._h_pad,
                        self._w_pad,
                        self._h_f,
                        self._w_f,
                        hb_prev,
                        wb_prev,
                        df_scale_prev,
                        self._flow_mul_x,
                        self._flow_mul_y,
                    ),
                    stream_ptr,
                )
            else:
                self._tcmod.launch(
                    self._k_final_blend_coarse[out_fmt],
                    self._grid_orig_16,
                    (16, 16),
                    (
                        self._img0_full_rgba,
                        self._img1_full_rgba,
                        fl_prev_coarse,
                        self._b_out[prev_k],
                        self._b_out[-1],
                        np.uint64(out_ptr),
                        self._h_orig,
                        self._w_orig,
                        self._h_pad,
                        self._w_pad,
                        self._h_f,
                        self._w_f,
                        hb_prev,
                        wb_prev,
                        df_scale_prev,
                        self._flow_mul_x,
                        self._flow_mul_y,
                    ),
                    stream_ptr,
                )
        else:
            last_fl = self._fl_buf[-1]
            assert last_fl is not None
            if self._is_exact_2x:
                self._kmod.launch(
                    self._k_final_blend_2x2[out_fmt],
                    self._grid_work_16,
                    (16, 16),
                    (
                        self._img0_full_rgba,
                        self._img1_full_rgba,
                        np.uint64(last_fl.ptr),
                        self._b_out[-1],
                        np.uint64(out_ptr),
                        self._h_orig,
                        self._w_orig,
                        self._h_pad,
                        self._w_pad,
                        self._h_f,
                        self._w_f,
                        self._flow_mul_x,
                        self._flow_mul_y,
                    ),
                    stream_ptr,
                )
            else:
                self._kmod.launch(
                    self._k_final_blend[out_fmt],
                    self._grid_orig_16,
                    (16, 16),
                    (
                        self._img0_full_rgba,
                        self._img1_full_rgba,
                        np.uint64(last_fl.ptr),
                        self._b_out[-1],
                        np.uint64(out_ptr),
                        self._h_orig,
                        self._w_orig,
                        self._h_pad,
                        self._w_pad,
                        self._h_f,
                        self._w_f,
                        self._flow_mul_x,
                        self._flow_mul_y,
                    ),
                    stream_ptr,
                )

    def _evict_graphs_if_needed(self) -> None:
        while len(self._graph_order) >= self._graph_max_entries:
            old_key = self._graph_order.pop(0)
            entry = self._graph_cache.pop(old_key, None)
            if entry is not None:
                g_exec, graph = entry
                try:
                    self._rt.cudaGraphExecDestroy(g_exec)
                except Exception:
                    pass
                try:
                    self._rt.cudaGraphDestroy(graph)
                except Exception:
                    pass

    def _resolve_tmap_device_ptr(
        self,
        t_map_item: Any,
        stream_ptr: int,
    ) -> tuple[int, int, int, Any]:
        if t_map_item is None:
            return 0, 0, 0, None
        is_cuda, ptr, ht, wt, nbytes, keep = _inspect_t_map(t_map_item)
        if is_cuda:
            return ptr, ht, wt, keep
        if self._stage_tmap_dev is None or self._stage_tmap_dev.nbytes < nbytes:
            for b in (self._stage_tmap_dev, self._stage_tmap_host):
                if b is not None:
                    b.close()
            self._stage_tmap_dev = _DeviceBuffer(self._rt, nbytes)
            self._stage_tmap_host = _PinnedBuffer(self._rt, nbytes)
        assert self._stage_tmap_dev is not None and self._stage_tmap_host is not None
        ctypes.memmove(self._stage_tmap_host.ptr, ptr, nbytes)
        h2d = self._rt.cudaMemcpyKind.cudaMemcpyHostToDevice
        _check_rt(
            self._rt,
            self._rt.cudaMemcpyAsync(
                self._stage_tmap_dev.ptr, self._stage_tmap_host.ptr, nbytes, h2d, stream_ptr
            ),
            "h2d t_map",
        )
        return self._stage_tmap_dev.ptr, ht, wt, keep

    def _synthesize_at(
        self,
        alpha: float,
        out_ptr: int,
        out_fmt: int,
        stream_ptr: int,
        *,
        t_map_ptr: int = 0,
        ht_map: int = 0,
        wt_map: int = 0,
    ) -> None:
        assert self._f0_p is not None and self._f1_p is not None
        self._kmod.launch(
            self._k_set_params,
            (1,),
            (1,),
            (
                np.uint64(self._params_dev.ptr),
                np.uint64(t_map_ptr),
                np.float32(alpha),
                int(ht_map),
                int(wt_map),
            ),
            stream_ptr,
        )

        key = (self._f0_p.ptr, self._f1_p.ptr, int(out_ptr), out_fmt)
        if self._use_cuda_graph:
            entry = self._graph_cache.get(key)
            if entry is not None:
                g_exec, _graph = entry
                _check_rt(self._rt, self._rt.cudaGraphLaunch(g_exec, stream_ptr), "cudaGraphLaunch")
                return
            if key in self._graph_seen:
                try:
                    _check_rt(self._rt, self._rt.cudaStreamSynchronize(stream_ptr), "pre-capture sync")
                    mode = self._rt.cudaStreamCaptureMode.cudaStreamCaptureModeRelaxed
                    _check_rt(self._rt, self._rt.cudaStreamBeginCapture(self._capture_stream, mode), "beginCapture")
                    try:
                        self._run_synthesize_body(int(out_ptr), out_fmt, self._capture_stream)
                    except Exception:
                        try:
                            self._rt.cudaStreamEndCapture(self._capture_stream)
                        except Exception:
                            pass
                        raise
                    err, graph = self._rt.cudaStreamEndCapture(self._capture_stream)
                    _check_rt(self._rt, err, "endCapture")
                    err, g_exec = self._rt.cudaGraphInstantiate(graph, 0)
                    _check_rt(self._rt, err, "graphInstantiate")
                    self._evict_graphs_if_needed()
                    self._graph_cache[key] = (g_exec, graph)
                    self._graph_order.append(key)
                    _check_rt(self._rt, self._rt.cudaGraphLaunch(g_exec, stream_ptr), "cudaGraphLaunch")
                    return
                except Exception:
                    self._use_cuda_graph = False
            else:
                self._graph_seen.add(key)

        self._run_synthesize_body(int(out_ptr), out_fmt, stream_ptr)

    def _allocate_host_output(self, desc0: _ArrayDesc) -> Any:
        shape = tuple(int(d) for d in desc0.obj.shape)
        if desc0.kind == "torch":
            return desc0.obj.new_empty(shape)
        return np.empty(shape, dtype=desc0.dtype)

    def interpolate_pair(
        self,
        img0: Any,
        img1: Any,
        timesteps: float | Sequence[float] = 0.5,
        *,
        t_map: Any = None,
        out: Any = None,
        stream: int | None = None,
        cache_keys: tuple[int | None, int | None] | None = None,
    ) -> Any:
        d0 = _inspect_array(img0)
        d1 = _inspect_array(img1)
        if (d0.height, d0.width) != (d1.height, d1.width) or d0.fmt != d1.fmt:
            raise ValueError(
                f"Input frames must share shape and layout: got "
                f"({d0.height}, {d0.width}, fmt={d0.fmt}) vs ({d1.height}, {d1.width}, fmt={d1.fmt})"
            )

        scalar_mode = isinstance(timesteps, (int, float, np.floating))
        t_list = [float(timesteps)] if scalar_mode else [float(t) for t in timesteps]
        if not t_list:
            return []

        if t_map is None:
            tmap_list: list[Any] = [None] * len(t_list)
        elif isinstance(t_map, (list, tuple)):
            if len(t_map) != len(t_list):
                raise ValueError(f"len(t_map)={len(t_map)} != len(timesteps)={len(t_list)}")
            tmap_list = list(t_map)
        else:
            tmap_list = [t_map] * len(t_list)

        work_stream = int(stream) if stream is not None else (
            d0.stream if d0.stream is not None else self._default_stream
        )
        self._ensure_shape(d0.height, d0.width, work_stream)
        prev_key, cur_key = cache_keys if cache_keys is not None else (None, None)

        if d0.is_cuda and d1.is_cuda:
            self._prepare_pair(prev_key, cur_key, d0.ptr, d1.ptr, d0.fmt, work_stream)
            if out is not None:
                out_list = [out] if scalar_mode else list(out)
                if len(out_list) != len(t_list):
                    raise ValueError(f"len(out)={len(out_list)} != len(timesteps)={len(t_list)}")
                results = []
                for t_val, tm_item, target in zip(t_list, tmap_list, out_list):
                    od = _inspect_array(target)
                    if not od.is_cuda or od.fmt != d0.fmt or (od.height, od.width) != (d0.height, d0.width):
                        raise ValueError("Zero-copy CUDA 'out' must be a matching CUDA array.")
                    tm_ptr, ht_m, wt_m, _keep = self._resolve_tmap_device_ptr(tm_item, work_stream)
                    self._synthesize_at(
                        t_val, od.ptr, d0.fmt, work_stream, t_map_ptr=tm_ptr, ht_map=ht_m, wt_map=wt_m
                    )
                    results.append(target)
                return results[0] if scalar_mode else results

            results = []
            for t_val, tm_item in zip(t_list, tmap_list):
                tm_ptr, ht_m, wt_m, _keep = self._resolve_tmap_device_ptr(tm_item, work_stream)
                if d0.kind == "torch":
                    target = d0.obj.new_empty(tuple(int(d) for d in d0.obj.shape))
                    od = _inspect_array(target)
                    self._synthesize_at(
                        t_val, od.ptr, d0.fmt, work_stream, t_map_ptr=tm_ptr, ht_map=ht_m, wt_map=wt_m
                    )
                    results.append(target)
                else:
                    self._ensure_stage_buffers(d0.nbytes)
                    assert self._stage_out_dev is not None and self._stage_out_host is not None
                    self._synthesize_at(
                        t_val, self._stage_out_dev.ptr, d0.fmt, work_stream,
                        t_map_ptr=tm_ptr, ht_map=ht_m, wt_map=wt_m,
                    )
                    d2h = self._rt.cudaMemcpyKind.cudaMemcpyDeviceToHost
                    _check_rt(
                        self._rt,
                        self._rt.cudaMemcpyAsync(
                            self._stage_out_host.ptr, self._stage_out_dev.ptr, d0.nbytes, d2h, work_stream
                        ),
                        "d2h output",
                    )
                    _check_rt(self._rt, self._rt.cudaStreamSynchronize(work_stream), "sync output")
                    results.append(
                        self._stage_out_host.view_as(tuple(int(d) for d in d0.obj.shape), d0.dtype).copy()
                    )
            return results[0] if scalar_mode else results

        # CPU / mixed staging path via pinned memory
        self._ensure_stage_buffers(d0.nbytes)
        assert self._stage_in0_dev is not None and self._stage_in1_dev is not None
        assert self._stage_in0_host is not None and self._stage_in1_host is not None
        assert self._stage_out_dev is not None and self._stage_out_host is not None
        h2d = self._rt.cudaMemcpyKind.cudaMemcpyHostToDevice
        d2h = self._rt.cudaMemcpyKind.cudaMemcpyDeviceToHost

        src0_ptr = d0.ptr
        if not d0.is_cuda:
            if prev_key is None or prev_key not in (self._f0_id, self._f1_id):
                ctypes.memmove(self._stage_in0_host.ptr, d0.ptr, d0.nbytes)
                _check_rt(
                    self._rt,
                    self._rt.cudaMemcpyAsync(
                        self._stage_in0_dev.ptr, self._stage_in0_host.ptr, d0.nbytes, h2d, work_stream
                    ),
                    "h2d frame0",
                )
            src0_ptr = self._stage_in0_dev.ptr

        src1_ptr = d1.ptr
        if not d1.is_cuda:
            if cur_key is None or cur_key not in (self._f0_id, self._f1_id):
                ctypes.memmove(self._stage_in1_host.ptr, d1.ptr, d1.nbytes)
                _check_rt(
                    self._rt,
                    self._rt.cudaMemcpyAsync(
                        self._stage_in1_dev.ptr, self._stage_in1_host.ptr, d1.nbytes, h2d, work_stream
                    ),
                    "h2d frame1",
                )
            src1_ptr = self._stage_in1_dev.ptr

        self._prepare_pair(prev_key, cur_key, src0_ptr, src1_ptr, d0.fmt, work_stream)

        out_list = None
        if out is not None:
            out_list = [out] if scalar_mode else list(out)
            if len(out_list) != len(t_list):
                raise ValueError(f"len(out)={len(out_list)} != len(timesteps)={len(t_list)}")

        results = []
        for idx, (t_val, tm_item) in enumerate(zip(t_list, tmap_list)):
            target = out_list[idx] if out_list is not None else self._allocate_host_output(d0)
            od = _inspect_array(target)
            tm_ptr, ht_m, wt_m, _keep = self._resolve_tmap_device_ptr(tm_item, work_stream)
            if od.is_cuda:
                self._synthesize_at(
                    t_val, od.ptr, d0.fmt, work_stream, t_map_ptr=tm_ptr, ht_map=ht_m, wt_map=wt_m
                )
            else:
                self._synthesize_at(
                    t_val, self._stage_out_dev.ptr, d0.fmt, work_stream,
                    t_map_ptr=tm_ptr, ht_map=ht_m, wt_map=wt_m,
                )
                _check_rt(
                    self._rt,
                    self._rt.cudaMemcpyAsync(
                        self._stage_out_host.ptr, self._stage_out_dev.ptr, d0.nbytes, d2h, work_stream
                    ),
                    "d2h output",
                )
                _check_rt(self._rt, self._rt.cudaStreamSynchronize(work_stream), "sync d2h")
                ctypes.memmove(od.ptr, self._stage_out_host.ptr, d0.nbytes)
            results.append(target)

        return results[0] if scalar_mode else results

    def frame_diff_l1(self, img0: Any, img1: Any, *, step: int = 8) -> float:
        d0 = _inspect_array(img0)
        d1 = _inspect_array(img1)
        if (d0.height, d0.width) != (d1.height, d1.width) or d0.fmt != d1.fmt:
            raise ValueError("frame_diff_l1 inputs must share shape and layout.")
        step_i = max(1, int(step))

        if not d0.is_cuda and not d1.is_cuda:
            a, b = d0.obj, d1.obj
            if d0.fmt == _FMT_NCHW_F32:
                return float(np.abs(a[:, ::step_i, ::step_i] - b[:, ::step_i, ::step_i]).mean())
            if d0.fmt == _FMT_NHWC_F32:
                return float(np.abs(a[::step_i, ::step_i, :] - b[::step_i, ::step_i, :]).mean())
            return float(
                np.abs(
                    a[::step_i, ::step_i, :].astype(np.float32)
                    - b[::step_i, ::step_i, :].astype(np.float32)
                ).mean()
                / 255.0
            )

        work_stream = d0.stream if d0.stream is not None else self._default_stream
        if d0.is_cuda and d1.is_cuda:
            p0, p1 = d0.ptr, d1.ptr
        else:
            self._ensure_stage_buffers(d0.nbytes)
            assert self._stage_in0_dev is not None and self._stage_in1_dev is not None
            assert self._stage_in0_host is not None and self._stage_in1_host is not None
            h2d = self._rt.cudaMemcpyKind.cudaMemcpyHostToDevice
            if d0.is_cuda:
                p0 = d0.ptr
            else:
                ctypes.memmove(self._stage_in0_host.ptr, d0.ptr, d0.nbytes)
                _check_rt(
                    self._rt,
                    self._rt.cudaMemcpyAsync(
                        self._stage_in0_dev.ptr, self._stage_in0_host.ptr, d0.nbytes, h2d, work_stream
                    ),
                    "h2d diff0",
                )
                p0 = self._stage_in0_dev.ptr
            if d1.is_cuda:
                p1 = d1.ptr
            else:
                ctypes.memmove(self._stage_in1_host.ptr, d1.ptr, d1.nbytes)
                _check_rt(
                    self._rt,
                    self._rt.cudaMemcpyAsync(
                        self._stage_in1_dev.ptr, self._stage_in1_host.ptr, d1.nbytes, h2d, work_stream
                    ),
                    "h2d diff1",
                )
                p1 = self._stage_in1_dev.ptr

        _check_rt(self._rt, self._rt.cudaMemsetAsync(self._scene_acc_dev.ptr, 0, 16, work_stream), "zero diff acc")
        sw = max(1, (d0.width + step_i - 1) // step_i)
        sh = max(1, (d0.height + step_i - 1) // step_i)
        blocks = max(1, min(64, (sw * sh + 255) // 256))
        self._kmod.launch(
            self._k_scene_l1_raw[d0.fmt],
            (blocks,),
            (256,),
            (np.uint64(p0), np.uint64(p1), d0.height, d0.width, step_i, self._scene_acc_dev),
            work_stream,
        )
        d2h = self._rt.cudaMemcpyKind.cudaMemcpyDeviceToHost
        _check_rt(
            self._rt,
            self._rt.cudaMemcpyAsync(
                self._scene_acc_host.ptr, self._scene_acc_dev.ptr, 16, d2h, work_stream
            ),
            "d2h diff acc",
        )
        _check_rt(self._rt, self._rt.cudaStreamSynchronize(work_stream), "sync diff")
        acc = self._scene_acc_host.view_as((2,), np.dtype(np.uint64))
        total_cnt = int(acc[1])
        return 0.0 if total_cnt <= 0 else float(int(acc[0])) / (1000.0 * float(total_cnt))

    def close(self) -> None:
        self._free_shape_buffers()
        if hasattr(self, "_enc_w") and self._enc_w is not None:
            self._enc_w.close()
            self._enc_w = None  # type: ignore[assignment]
        if hasattr(self, "_blk_w"):
            for bw in self._blk_w:
                bw.close()
            self._blk_w.clear()
        for b in (
            self._stage_in0_dev,
            self._stage_in1_dev,
            self._stage_out_dev,
            self._stage_in0_host,
            self._stage_in1_host,
            self._stage_out_host,
            self._stage_tmap_dev,
            self._stage_tmap_host,
            self._params_dev,
            self._scene_acc_dev,
            self._scene_acc_host,
        ):
            if b is not None:
                b.close()
        self._stage_in0_dev = self._stage_in1_dev = self._stage_out_dev = None
        self._stage_in0_host = self._stage_in1_host = self._stage_out_host = None
        self._stage_tmap_dev = self._stage_tmap_host = None
        if self._capture_stream:
            try:
                self._rt.cudaStreamDestroy(self._capture_stream)
            except Exception:
                pass
            self._capture_stream = 0
        if self._default_stream:
            try:
                self._rt.cudaStreamDestroy(self._default_stream)
            except Exception:
                pass
            self._default_stream = 0
        if self._tcmod is not None:
            self._tcmod.close()
            self._tcmod = None  # type: ignore[assignment]
        if self._kmod is not None:
            self._kmod.close()
            self._kmod = None  # type: ignore[assignment]
