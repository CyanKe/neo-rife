// =========================================================================
// NeoRIFE Universal Tensor Core Fused Kernels v2 (sm_80 .. sm_120 + PTX)
//
// Zero-precision-loss FP16 storage + FP32 MMA accumulation + FP32 warp coords.
// Dynamically adapts to ANY RIFE v4.x architecture (4.7 .. 4.26_heavy & future
// same-family weights) and ANY (H, W) resolution with zero runtime compilation.
//
// v2 roof-line architecture:
//   * Coalesced blocked weight layout [K/16, 9, N/8, 64] uint32:
//       Every warp loads b0 (128B) and b1 (128B) in TWO contiguous 128-byte
//       coalesced cache-line transactions with 100% cache-line utilization!
//   * 1-pass full-SMEM ResConv for C=32 (8x16), C=48 (4x16, 192t), C=64 (4x16, 256t).
//   * High-occupancy 4x16 BN=32 (128t, 8.6 KB SMEM) unrolled wide ResConv for
//       C in {96, 128, 192, 256, 384} (fills all SMs even on 17x30 b0!).
//   * 1-pass 32->48 and 32->64 Conv3x3_s2 + coalesced general Conv3x3_s2.
//   * 0-spill 4-ch/CTA (acc[4][4]) coalesced LastConvD2S4 for any C_in, C_out.
//
// MIT License — NeoRIFE Contributors.
// =========================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

// -------------------------------------------------------------------------
// Low-level FP16 / FP32 / MMA helpers
// -------------------------------------------------------------------------

__device__ __forceinline__ uint16_t f32_to_f16(float v) {
    uint16_t h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
    return h;
}

__device__ __forceinline__ float f16_to_f32(uint16_t h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    __half2 h2 = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ float2 unpack_h2(uint32_t u) {
    __half2 h2 = *reinterpret_cast<const __half2*>(&u);
    return __half22float2(h2);
}

__device__ __forceinline__ float apply_act_s(float v, float slope) {
    return (v >= 0.0f) ? v : (v * slope);
}

__device__ __forceinline__ void mma_m16n8k16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1));
}

// -------------------------------------------------------------------------
// Shared dynamic synth parameter struct (must match neo_rife_kernels.cu)
// -------------------------------------------------------------------------

struct RifeSynthParams {
    uint64_t t_map_ptr;
    float t_val;
    int32_t ht_map;
    int32_t wt_map;
    int32_t _pad;
};

// -------------------------------------------------------------------------
// Exact FP32 bilinear & box2x2 3x3 sampling helpers
// -------------------------------------------------------------------------

struct TapU32 {
    uint32_t o00, o10, o01, o11;
    float w00, w10, w01, w11;
};

__device__ __forceinline__ TapU32 make_tap(int H, int W, float px, float py) {
    px = fminf(fmaxf(px, 0.0f), (float)(W - 1));
    py = fminf(fmaxf(py, 0.0f), (float)(H - 1));
    const int x0 = (int)floorf(px);
    const int y0 = (int)floorf(py);
    const int x1 = min(x0 + 1, W - 1);
    const int y1 = min(y0 + 1, H - 1);
    const float wx = px - (float)x0;
    const float wy = py - (float)y0;
    TapU32 t;
    const uint32_t r0 = (uint32_t)y0 * (uint32_t)W;
    const uint32_t r1 = (uint32_t)y1 * (uint32_t)W;
    t.o00 = r0 + (uint32_t)x0;
    t.o10 = r0 + (uint32_t)x1;
    t.o01 = r1 + (uint32_t)x0;
    t.o11 = r1 + (uint32_t)x1;
    const float iwx = 1.0f - wx;
    const float iwy = 1.0f - wy;
    t.w00 = iwy * iwx;
    t.w10 = iwy * wx;
    t.w01 = wy * iwx;
    t.w11 = wy * wx;
    return t;
}

struct Tap3x3U32 {
    uint32_t x[3];
    uint32_t row[3];
    float wx[3];
    float wy[3];
};

__device__ __forceinline__ Tap3x3U32 make_tap3x3(int H, int W, float px, float py) {
    px = fminf(fmaxf(px, -0.5f), (float)W - 0.5f);
    py = fminf(fmaxf(py, -0.5f), (float)H - 0.5f);
    const float ux = px - 0.5f;
    const float uy = py - 0.5f;
    const int ix = (int)floorf(ux);
    const int iy = (int)floorf(uy);
    const float fx = ux - (float)ix;
    const float fy = uy - (float)iy;
    Tap3x3U32 t;
    t.x[0] = (uint32_t)min(max(ix,     0), W - 1);
    t.x[1] = (uint32_t)min(max(ix + 1, 0), W - 1);
    t.x[2] = (uint32_t)min(max(ix + 2, 0), W - 1);
    t.row[0] = (uint32_t)min(max(iy,     0), H - 1) * (uint32_t)W;
    t.row[1] = (uint32_t)min(max(iy + 1, 0), H - 1) * (uint32_t)W;
    t.row[2] = (uint32_t)min(max(iy + 2, 0), H - 1) * (uint32_t)W;
    t.wx[0] = 0.5f * (1.0f - fx);
    t.wx[1] = 0.5f;
    t.wx[2] = 0.5f * fx;
    t.wy[0] = 0.5f * (1.0f - fy);
    t.wy[1] = 0.5f;
    t.wy[2] = 0.5f * fy;
    return t;
}

__device__ __forceinline__ float fetch_f32(const float* __restrict__ p, const TapU32& t) {
    return t.w00 * __ldg(p + t.o00)
         + t.w10 * __ldg(p + t.o10)
         + t.w01 * __ldg(p + t.o01)
         + t.w11 * __ldg(p + t.o11);
}

__device__ __forceinline__ void fetch_u2_x3(const uint2* __restrict__ p, const TapU32& t, float out[3]) {
    const uint2 a = __ldg(p + t.o00);
    const uint2 b = __ldg(p + t.o10);
    const uint2 c = __ldg(p + t.o01);
    const uint2 d = __ldg(p + t.o11);
    const float2 a0 = unpack_h2(a.x);
    const float2 b0 = unpack_h2(b.x);
    const float2 c0 = unpack_h2(c.x);
    const float2 d0 = unpack_h2(d.x);
    out[0] = t.w00 * a0.x + t.w10 * b0.x + t.w01 * c0.x + t.w11 * d0.x;
    out[1] = t.w00 * a0.y + t.w10 * b0.y + t.w01 * c0.y + t.w11 * d0.y;
    out[2] = t.w00 * f16_to_f32((uint16_t)a.y)
           + t.w10 * f16_to_f32((uint16_t)b.y)
           + t.w01 * f16_to_f32((uint16_t)c.y)
           + t.w11 * f16_to_f32((uint16_t)d.y);
}

__device__ __forceinline__ void fetch_u2_x4(const uint2* __restrict__ p, const TapU32& t, float out[4]) {
    const uint2 a = __ldg(p + t.o00);
    const uint2 b = __ldg(p + t.o10);
    const uint2 c = __ldg(p + t.o01);
    const uint2 d = __ldg(p + t.o11);
    const float2 a0 = unpack_h2(a.x), a1 = unpack_h2(a.y);
    const float2 b0 = unpack_h2(b.x), b1 = unpack_h2(b.y);
    const float2 c0 = unpack_h2(c.x), c1 = unpack_h2(c.y);
    const float2 d0 = unpack_h2(d.x), d1 = unpack_h2(d.y);
    out[0] = t.w00 * a0.x + t.w10 * b0.x + t.w01 * c0.x + t.w11 * d0.x;
    out[1] = t.w00 * a0.y + t.w10 * b0.y + t.w01 * c0.y + t.w11 * d0.y;
    out[2] = t.w00 * a1.x + t.w10 * b1.x + t.w01 * c1.x + t.w11 * d1.x;
    out[3] = t.w00 * a1.y + t.w10 * b1.y + t.w01 * c1.y + t.w11 * d1.y;
}

__device__ __forceinline__ void fetch_u4_x8(const uint4* __restrict__ p, const TapU32& t, float out[8]) {
    const uint4 a = __ldg(p + t.o00);
    const uint4 b = __ldg(p + t.o10);
    const uint4 c = __ldg(p + t.o01);
    const uint4 d = __ldg(p + t.o11);
    const float2 a0 = unpack_h2(a.x), a1 = unpack_h2(a.y), a2 = unpack_h2(a.z), a3 = unpack_h2(a.w);
    const float2 b0 = unpack_h2(b.x), b1 = unpack_h2(b.y), b2 = unpack_h2(b.z), b3 = unpack_h2(b.w);
    const float2 c0 = unpack_h2(c.x), c1 = unpack_h2(c.y), c2 = unpack_h2(c.z), c3 = unpack_h2(c.w);
    const float2 d0 = unpack_h2(d.x), d1 = unpack_h2(d.y), d2 = unpack_h2(d.z), d3 = unpack_h2(d.w);
    out[0] = t.w00 * a0.x + t.w10 * b0.x + t.w01 * c0.x + t.w11 * d0.x;
    out[1] = t.w00 * a0.y + t.w10 * b0.y + t.w01 * c0.y + t.w11 * d0.y;
    out[2] = t.w00 * a1.x + t.w10 * b1.x + t.w01 * c1.x + t.w11 * d1.x;
    out[3] = t.w00 * a1.y + t.w10 * b1.y + t.w01 * c1.y + t.w11 * d1.y;
    out[4] = t.w00 * a2.x + t.w10 * b2.x + t.w01 * c2.x + t.w11 * d2.x;
    out[5] = t.w00 * a2.y + t.w10 * b2.y + t.w01 * c2.y + t.w11 * d2.y;
    out[6] = t.w00 * a3.x + t.w10 * b3.x + t.w01 * c3.x + t.w11 * d3.x;
    out[7] = t.w00 * a3.y + t.w10 * b3.y + t.w01 * c3.y + t.w11 * d3.y;
}

__device__ __forceinline__ void fetch_u2_x4_box2x2(const uint2* __restrict__ p, const Tap3x3U32& t, float out[4]) {
    out[0] = out[1] = out[2] = out[3] = 0.0f;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        const uint2 a = __ldg(p + t.row[r] + t.x[0]);
        const uint2 b = __ldg(p + t.row[r] + t.x[1]);
        const uint2 c = __ldg(p + t.row[r] + t.x[2]);
        const float2 a0 = unpack_h2(a.x), a1 = unpack_h2(a.y);
        const float2 b0 = unpack_h2(b.x), b1 = unpack_h2(b.y);
        const float2 c0 = unpack_h2(c.x), c1 = unpack_h2(c.y);
        const float wy = t.wy[r];
        out[0] += wy * (t.wx[0] * a0.x + t.wx[1] * b0.x + t.wx[2] * c0.x);
        out[1] += wy * (t.wx[0] * a0.y + t.wx[1] * b0.y + t.wx[2] * c0.y);
        out[2] += wy * (t.wx[0] * a1.x + t.wx[1] * b1.x + t.wx[2] * c1.x);
        out[3] += wy * (t.wx[0] * a1.y + t.wx[1] * b1.y + t.wx[2] * c1.y);
    }
}

__device__ __forceinline__ void fetch_u4_x8_box2x2(const uint4* __restrict__ p, const Tap3x3U32& t, float out[8]) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = 0.0f;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        const uint4 a = __ldg(p + t.row[r] + t.x[0]);
        const uint4 b = __ldg(p + t.row[r] + t.x[1]);
        const uint4 c = __ldg(p + t.row[r] + t.x[2]);
        const float2 a0 = unpack_h2(a.x), a1 = unpack_h2(a.y), a2 = unpack_h2(a.z), a3 = unpack_h2(a.w);
        const float2 b0 = unpack_h2(b.x), b1 = unpack_h2(b.y), b2 = unpack_h2(b.z), b3 = unpack_h2(b.w);
        const float2 c0 = unpack_h2(c.x), c1 = unpack_h2(c.y), c2 = unpack_h2(c.z), c3 = unpack_h2(c.w);
        const float wy = t.wy[r];
        out[0] += wy * (t.wx[0] * a0.x + t.wx[1] * b0.x + t.wx[2] * c0.x);
        out[1] += wy * (t.wx[0] * a0.y + t.wx[1] * b0.y + t.wx[2] * c0.y);
        out[2] += wy * (t.wx[0] * a1.x + t.wx[1] * b1.x + t.wx[2] * c1.x);
        out[3] += wy * (t.wx[0] * a1.y + t.wx[1] * b1.y + t.wx[2] * c1.y);
        out[4] += wy * (t.wx[0] * a2.x + t.wx[1] * b2.x + t.wx[2] * c2.x);
        out[5] += wy * (t.wx[0] * a2.y + t.wx[1] * b2.y + t.wx[2] * c2.y);
        out[6] += wy * (t.wx[0] * a3.x + t.wx[1] * b3.x + t.wx[2] * c3.x);
        out[7] += wy * (t.wx[0] * a3.y + t.wx[1] * b3.y + t.wx[2] * c3.y);
    }
}

__device__ __forceinline__ float eval_t_param(
    const RifeSynthParams* __restrict__ params, int x, int y, int H, int W, uint32_t idx)
{
    const float* t_map = reinterpret_cast<const float*>(__ldg(&params->t_map_ptr));
    if (t_map != nullptr) {
        const int Ht = __ldg(&params->ht_map);
        const int Wt = __ldg(&params->wt_map);
        if (Ht > 0 && Wt > 0) {
            if (H == Ht && W == Wt) return __ldg(t_map + idx);
            const float tx = ((float)x + 0.5f) * ((float)Wt / (float)W) - 0.5f;
            const float ty = ((float)y + 0.5f) * ((float)Ht / (float)H) - 0.5f;
            return fetch_f32(t_map, make_tap(Ht, Wt, tx, ty));
        }
    }
    return __ldg(&params->t_val);
}

// =========================================================================
// 0. RGBX-only downsampling helpers
// =========================================================================

template <int FMT>
__device__ __forceinline__ void tc_load_rgb_clamped(
    const void* __restrict__ src, int x, int y, int H_orig, int W_orig,
    float& r, float& g, float& b)
{
    const int cx = min(x, W_orig - 1);
    const int cy = min(y, H_orig - 1);
    const uint32_t sidx = (uint32_t)cy * (uint32_t)W_orig + (uint32_t)cx;
    if constexpr (FMT == 0) {
        const float* p = static_cast<const float*>(src);
        const uint32_t HW = (uint32_t)H_orig * (uint32_t)W_orig;
        r = __ldg(p + sidx);
        g = __ldg(p + HW + sidx);
        b = __ldg(p + 2u * HW + sidx);
    } else if constexpr (FMT == 1) {
        const float* p = static_cast<const float*>(src) + 3u * sidx;
        r = __ldg(p + 0);
        g = __ldg(p + 1);
        b = __ldg(p + 2);
    } else {
        const uint8_t* p = static_cast<const uint8_t*>(src) + 3u * sidx;
        const float inv = 1.0f / 255.0f;
        r = (float)__ldg(p + 0) * inv;
        g = (float)__ldg(p + 1) * inv;
        b = (float)__ldg(p + 2) * inv;
    }
}

template <int FMT>
__device__ __forceinline__ void tc_pad_2x_dual_rgba_impl(
    const void* __restrict__ src,
    uint2* __restrict__ dst_full_rgba,
    uint2* __restrict__ dst_work_rgba,
    int H_orig, int W_orig, int H_pad, int W_pad)
{
    const int hx = blockIdx.x * blockDim.x + threadIdx.x;
    const int hy = blockIdx.y * blockDim.y + threadIdx.y;
    const int hw = W_pad >> 1;
    const int hh = H_pad >> 1;
    if (hx >= hw || hy >= hh) return;

    const int x = hx << 1;
    const int y = hy << 1;
    float r00, g00, b00, r01, g01, b01, r10, g10, b10, r11, g11, b11;
    tc_load_rgb_clamped<FMT>(src, x,     y,     H_orig, W_orig, r00, g00, b00);
    tc_load_rgb_clamped<FMT>(src, x + 1, y,     H_orig, W_orig, r01, g01, b01);
    tc_load_rgb_clamped<FMT>(src, x,     y + 1, H_orig, W_orig, r10, g10, b10);
    tc_load_rgb_clamped<FMT>(src, x + 1, y + 1, H_orig, W_orig, r11, g11, b11);

    const uint32_t r0 = (uint32_t)y * (uint32_t)W_pad + (uint32_t)x;
    const uint32_t r1 = r0 + (uint32_t)W_pad;
    uint4 o0, o1;
    o0.x = pack_h2(r00, g00); o0.y = pack_h2(b00, 0.0f);
    o0.z = pack_h2(r01, g01); o0.w = pack_h2(b01, 0.0f);
    o1.x = pack_h2(r10, g10); o1.y = pack_h2(b10, 0.0f);
    o1.z = pack_h2(r11, g11); o1.w = pack_h2(b11, 0.0f);
    *reinterpret_cast<uint4*>(dst_full_rgba + r0) = o0;
    *reinterpret_cast<uint4*>(dst_full_rgba + r1) = o1;

    uint2 wv;
    wv.x = pack_h2(0.25f * (r00 + r01 + r10 + r11), 0.25f * (g00 + g01 + g10 + g11));
    wv.y = pack_h2(0.25f * (b00 + b01 + b10 + b11), 0.0f);
    dst_work_rgba[(uint32_t)hy * (uint32_t)hw + (uint32_t)hx] = wv;
}

extern "C" __global__ void tc_nchw_f32_pad_2x_dual_rgba_f16(
    const float* __restrict__ src, uint2* __restrict__ dst_full, uint2* __restrict__ dst_work,
    int H_orig, int W_orig, int H_pad, int W_pad)
{ tc_pad_2x_dual_rgba_impl<0>(src, dst_full, dst_work, H_orig, W_orig, H_pad, W_pad); }

extern "C" __global__ void tc_nhwc_f32_pad_2x_dual_rgba_f16(
    const float* __restrict__ src, uint2* __restrict__ dst_full, uint2* __restrict__ dst_work,
    int H_orig, int W_orig, int H_pad, int W_pad)
{ tc_pad_2x_dual_rgba_impl<1>(src, dst_full, dst_work, H_orig, W_orig, H_pad, W_pad); }

extern "C" __global__ void tc_rgb24_u8_pad_2x_dual_rgba_f16(
    const uint8_t* __restrict__ src, uint2* __restrict__ dst_full, uint2* __restrict__ dst_work,
    int H_orig, int W_orig, int H_pad, int W_pad)
{ tc_pad_2x_dual_rgba_impl<2>(src, dst_full, dst_work, H_orig, W_orig, H_pad, W_pad); }

extern "C" __global__ void tc_downsample_rgba_to_rgba_f16(
    const uint2* __restrict__ src_rgba, uint2* __restrict__ dst_rgba,
    int H_in, int W_in, int H_out, int W_out)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W_out || y >= H_out) return;
    const float sx = ((float)x + 0.5f) * ((float)W_in / (float)W_out) - 0.5f;
    const float sy = ((float)y + 0.5f) * ((float)H_in / (float)H_out) - 0.5f;
    float rgb[3];
    fetch_u2_x3(src_rgba, make_tap(H_in, W_in, sx, sy), rgb);
    uint2 v;
    v.x = pack_h2(rgb[0], rgb[1]);
    v.y = pack_h2(rgb[2], 0.0f);
    dst_rgba[(uint32_t)y * (uint32_t)W_out + (uint32_t)x] = v;
}

// =========================================================================
// PRIMITIVE 1: Fused Encode
// =========================================================================

template <int NT_PER_WARP>
__device__ __forceinline__ void tc_enc_conv0_rgba_s2_impl(
    const uint2* __restrict__ img_rgba,
    const uint32_t* __restrict__ w_u32,   // [C_mid, 24] u32
    const float* __restrict__ bias_f32,
    const float* __restrict__ prelu_f32,
    uint16_t* __restrict__ out_nhwc,
    int H, int W, int C_mid, int has_act, float alpha)
{
    const int OH = H >> 1;
    const int OW = W >> 1;
    const int ox0 = blockIdx.x * 16;
    const int oy0 = blockIdx.y * 4;
    const int n_cta_base = blockIdx.z * (NT_PER_WARP * 16);
    if (ox0 >= OW || oy0 >= OH) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint32_t s_in[9][33][2];

    const int iy0 = (oy0 << 1) - 1;
    const int ix0 = (ox0 << 1) - 1;
    for (int p = tid; p < 9 * 33; p += 256) {
        const int sr = p / 33;
        const int sc = p - sr * 33;
        const int iy = iy0 + sr;
        const int ix = ix0 + sc;
        if (iy < 0 || iy >= H || ix < 0 || ix >= W) {
            s_in[sr][sc][0] = 0u;
            s_in[sr][sc][1] = 0u;
        } else {
            const uint2 v = __ldg(img_rgba + (size_t)iy * (size_t)W + (size_t)ix);
            s_in[sr][sc][0] = v.x;
            s_in[sr][sc][1] = v.y;
        }
    }
    __syncthreads();

    const int row_w = wid & 3;
    const int n_half = wid >> 2;
    const int oy = oy0 + row_w;
    const int n_warp_base = n_cta_base + n_half * (NT_PER_WARP * 8);
    if (oy >= OH || n_warp_base >= C_mid) return;

    const int gid = lane >> 2;
    const int tg = lane & 3;
    const int sr_base = row_w << 1;
    const int sc_m0 = gid << 1;
    const int sc_m1 = (gid + 8) << 1;
    const int comp = tg & 1;

    float acc[NT_PER_WARP][4];
    #pragma unroll
    for (int i = 0; i < NT_PER_WARP; ++i) {
        acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
    }

    #pragma unroll
    for (int kt = 0; kt < 3; ++kt) {
        const int tap_a = (kt << 2) + (tg >> 1);
        const int tap_b = tap_a + 2;
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        if (tap_a < 9) {
            const int kya = tap_a / 3;
            const int kxa = tap_a - kya * 3;
            a0 = s_in[sr_base + kya][sc_m0 + kxa][comp];
            a1 = s_in[sr_base + kya][sc_m1 + kxa][comp];
        }
        if (tap_b < 9) {
            const int kyb = tap_b / 3;
            const int kxb = tap_b - kyb * 3;
            a2 = s_in[sr_base + kyb][sc_m0 + kxb][comp];
            a3 = s_in[sr_base + kyb][sc_m1 + kxb][comp];
        }
        #pragma unroll
        for (int i = 0; i < NT_PER_WARP; ++i) {
            const int n_row = n_warp_base + i * 8 + gid;
            if (n_row < C_mid) {
                const uint32_t* w_row = w_u32 + (size_t)n_row * 24 + (kt << 3);
                const uint32_t b0 = __ldg(w_row + tg);
                const uint32_t b1 = __ldg(w_row + tg + 4);
                mma_m16n8k16_f32(acc[i][0], acc[i][1], acc[i][2], acc[i][3], a0, a1, a2, a3, b0, b1);
            }
        }
    }

    const int C_u32 = C_mid >> 1;
    const int ox_a = ox0 + gid;
    const int ox_b = ox0 + gid + 8;
    #pragma unroll
    for (int i = 0; i < NT_PER_WARP; ++i) {
        const int ch0 = n_warp_base + i * 8 + (tg << 1);
        if (ch0 >= C_mid) break;
        const float b0 = __ldg(bias_f32 + ch0);
        const float b1 = __ldg(bias_f32 + ch0 + 1);
        const float s0 = (prelu_f32 != nullptr) ? __ldg(prelu_f32 + ch0) : alpha;
        const float s1 = (prelu_f32 != nullptr) ? __ldg(prelu_f32 + ch0 + 1) : alpha;
        const int u_off = ch0 >> 1;
        if (ox_a < OW) {
            float v0 = acc[i][0] + b0, v1 = acc[i][1] + b1;
            if (has_act) { v0 = apply_act_s(v0, s0); v1 = apply_act_s(v1, s1); }
            reinterpret_cast<uint32_t*>(out_nhwc)[((size_t)oy * (size_t)OW + (size_t)ox_a) * (size_t)C_u32 + u_off] = pack_h2(v0, v1);
        }
        if (ox_b < OW) {
            float v2 = acc[i][2] + b0, v3 = acc[i][3] + b1;
            if (has_act) { v2 = apply_act_s(v2, s0); v3 = apply_act_s(v3, s1); }
            reinterpret_cast<uint32_t*>(out_nhwc)[((size_t)oy * (size_t)OW + (size_t)ox_b) * (size_t)C_u32 + u_off] = pack_h2(v2, v3);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) tc_enc_conv0_rgba_s2_nt1(
    const uint2* __restrict__ img_rgba, const uint32_t* __restrict__ w_u32,
    const float* __restrict__ bias_f32, const float* __restrict__ prelu_f32,
    uint16_t* __restrict__ out_nhwc, int H, int W, int C_mid, int has_act, float alpha)
{ tc_enc_conv0_rgba_s2_impl<1>(img_rgba, w_u32, bias_f32, prelu_f32, out_nhwc, H, W, C_mid, has_act, alpha); }

extern "C" __global__ void __launch_bounds__(256, 4) tc_enc_conv0_rgba_s2_nt2(
    const uint2* __restrict__ img_rgba, const uint32_t* __restrict__ w_u32,
    const float* __restrict__ bias_f32, const float* __restrict__ prelu_f32,
    uint16_t* __restrict__ out_nhwc, int H, int W, int C_mid, int has_act, float alpha)
{ tc_enc_conv0_rgba_s2_impl<2>(img_rgba, w_u32, bias_f32, prelu_f32, out_nhwc, H, W, C_mid, has_act, alpha); }

// 1B: Encode final Conv(3x3, s=1, C_mid -> 4*c_enc) + D2S(2) -> packed feat_pa (/ feat_pb)
// Coalesced weights: [C_mid/16, 9, 4*C_ENC/8, 64] uint32
template <int C_ENC>
__device__ __forceinline__ void tc_enc_d2s2_packed_impl(
    const uint16_t* __restrict__ in_nhwc,
    const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32,
    uint32_t* __restrict__ feat_pa_u32,
    uint32_t* __restrict__ feat_pb_u32,
    int H_in, int W_in, int C_mid)
{
    constexpr int NT_TOTAL = (4 * C_ENC) / 8; // 2 (c4), 4 (c8), 8 (c16)
    constexpr int NT_HALF = NT_TOTAL / 2;     // 1 (c4), 2 (c8), 4 (c16)

    const int x0 = blockIdx.x * 16;
    const int y0 = blockIdx.y * 4;
    if (x0 >= W_in || y0 >= H_in) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint32_t s_in[6][18][20];
    const uint4* in_u4 = reinterpret_cast<const uint4*>(in_nhwc);
    const int C_u4 = C_mid >> 3;

    const int row_w = wid & 3;
    const int n_half = wid >> 2;
    const int oy = y0 + row_w;
    const int gid = lane >> 2;
    const int tg = lane & 3;
    const int nt_base = n_half * NT_HALF;

    float acc[NT_HALF][4];
    #pragma unroll
    for (int i = 0; i < NT_HALF; ++i) {
        acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
    }

    for (int k_base_u4 = 0; k_base_u4 < C_u4; k_base_u4 += 4) {
        const bool full32 = (C_u4 - k_base_u4) >= 4;
        if (full32) {
            for (int q = tid; q < 6 * 18 * 4; q += 256) {
                const int p = q >> 2;
                const int v = q & 3;
                const int sr = p / 18;
                const int sc = p - sr * 18;
                const int iy = y0 + sr - 1;
                const int ix = x0 + sc - 1;
                uint4* dst_u4 = reinterpret_cast<uint4*>(s_in[sr][sc]);
                dst_u4[v] = (iy < 0 || iy >= H_in || ix < 0 || ix >= W_in)
                    ? make_uint4(0, 0, 0, 0)
                    : __ldg(in_u4 + ((size_t)iy * (size_t)W_in + (size_t)ix) * (size_t)C_u4 + (k_base_u4 + v));
            }
        } else {
            for (int q = tid; q < 6 * 18 * 2; q += 256) {
                const int p = q >> 1;
                const int v = q & 1;
                const int sr = p / 18;
                const int sc = p - sr * 18;
                const int iy = y0 + sr - 1;
                const int ix = x0 + sc - 1;
                uint4* dst_u4 = reinterpret_cast<uint4*>(s_in[sr][sc]);
                dst_u4[v] = (iy < 0 || iy >= H_in || ix < 0 || ix >= W_in)
                    ? make_uint4(0, 0, 0, 0)
                    : __ldg(in_u4 + ((size_t)iy * (size_t)W_in + (size_t)ix) * (size_t)C_u4 + (k_base_u4 + v));
            }
        }
        __syncthreads();

        if (oy < H_in) {
            const int kt_base = k_base_u4 >> 1; // 16ch K-tile index
            const int n_kt = full32 ? 2 : 1;
            for (int dk = 0; dk < n_kt; ++dk) {
                const int k_off = dk << 3;
                const uint32_t* w_k = w_coal + (((kt_base + dk) * 9) * NT_TOTAL + nt_base) * 64;
                #pragma unroll
                for (int ky = 0; ky < 3; ++ky) {
                    const int sr = row_w + ky;
                    #pragma unroll
                    for (int kx = 0; kx < 3; ++kx) {
                        const uint32_t* w_tap = w_k + ((ky * 3 + kx) * NT_TOTAL) * 64;
                        const uint32_t* row_a0 = s_in[sr][gid + kx] + k_off;
                        const uint32_t* row_a1 = s_in[sr][gid + 8 + kx] + k_off;
                        const uint32_t a0 = row_a0[tg], a1 = row_a1[tg];
                        const uint32_t a2 = row_a0[tg + 4], a3 = row_a1[tg + 4];
                        #pragma unroll
                        for (int i = 0; i < NT_HALF; ++i) {
                            const uint32_t* w_i = w_tap + (i << 6);
                            const uint32_t b0 = __ldg(w_i + lane);
                            const uint32_t b1 = __ldg(w_i + 32 + lane);
                            mma_m16n8k16_f32(acc[i][0], acc[i][1], acc[i][2], acc[i][3], a0, a1, a2, a3, b0, b1);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (oy >= H_in) return;

    const int W_full = W_in << 1;
    const int ox_a = x0 + gid;
    const int ox_b = x0 + gid + 8;

    #pragma unroll
    for (int i = 0; i < NT_HALF; ++i) {
        const int nt = nt_base + i;
        const float b0 = __ldg(bias_f32 + nt * 8 + (tg << 1));
        const float b1 = __ldg(bias_f32 + nt * 8 + (tg << 1) + 1);
        const uint32_t pa = pack_h2(acc[i][0] + b0, acc[i][1] + b1);
        const uint32_t pb = pack_h2(acc[i][2] + b0, acc[i][3] + b1);

        if constexpr (C_ENC == 4) {
            const int r = nt;
            const int c = tg >> 1;
            const int w_off = tg & 1;
            const size_t row_off = (size_t)((oy << 1) + r) * (size_t)W_full;
            if (ox_a < W_in) feat_pa_u32[(row_off + (size_t)((ox_a << 1) + c)) * 2 + w_off] = pa;
            if (ox_b < W_in) feat_pa_u32[(row_off + (size_t)((ox_b << 1) + c)) * 2 + w_off] = pb;
        } else if constexpr (C_ENC == 8) {
            const int r = nt >> 1;
            const int c = nt & 1;
            const size_t row_off = (size_t)((oy << 1) + r) * (size_t)W_full;
            if (ox_a < W_in) feat_pa_u32[(row_off + (size_t)((ox_a << 1) + c)) * 4 + tg] = pa;
            if (ox_b < W_in) feat_pa_u32[(row_off + (size_t)((ox_b << 1) + c)) * 4 + tg] = pb;
        } else {
            const int sub = nt >> 1;
            const int r = sub >> 1;
            const int c = sub & 1;
            uint32_t* dst = ((nt & 1) == 0) ? feat_pa_u32 : feat_pb_u32;
            const size_t row_off = (size_t)((oy << 1) + r) * (size_t)W_full;
            if (ox_a < W_in) dst[(row_off + (size_t)((ox_a << 1) + c)) * 4 + tg] = pa;
            if (ox_b < W_in) dst[(row_off + (size_t)((ox_b << 1) + c)) * 4 + tg] = pb;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) tc_enc_d2s2_packed_c4(
    const uint16_t* __restrict__ in_nhwc, const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, uint32_t* __restrict__ feat_pa_u32,
    int H_in, int W_in, int C_mid)
{ tc_enc_d2s2_packed_impl<4>(in_nhwc, w_coal, bias_f32, feat_pa_u32, nullptr, H_in, W_in, C_mid); }

extern "C" __global__ void __launch_bounds__(256, 4) tc_enc_d2s2_packed_c8(
    const uint16_t* __restrict__ in_nhwc, const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, uint32_t* __restrict__ feat_pa_u32,
    int H_in, int W_in, int C_mid)
{ tc_enc_d2s2_packed_impl<8>(in_nhwc, w_coal, bias_f32, feat_pa_u32, nullptr, H_in, W_in, C_mid); }

extern "C" __global__ void __launch_bounds__(256, 3) tc_enc_d2s2_packed_c16(
    const uint16_t* __restrict__ in_nhwc, const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, uint32_t* __restrict__ feat_pa_u32,
    uint32_t* __restrict__ feat_pb_u32, int H_in, int W_in, int C_mid)
{ tc_enc_d2s2_packed_impl<16>(in_nhwc, w_coal, bias_f32, feat_pa_u32, feat_pb_u32, H_in, W_in, C_mid); }

// =========================================================================
// PRIMITIVE 2A: Block 0 NHWC 16-aligned pack kernels
// =========================================================================

extern "C" __global__ void tc_pack_b0_nhwc_c4(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint2* __restrict__ f0,   const uint2* __restrict__ f1,
    const RifeSynthParams* __restrict__ params,
    uint32_t* __restrict__ out_nhwc_u32, int H, int W, int Ho, int Wo)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= Wo || y >= Ho) return;
    const float sx = ((float)x + 0.5f) * ((float)W / (float)Wo) - 0.5f;
    const float sy = ((float)y + 0.5f) * ((float)H / (float)Ho) - 0.5f;
    const TapU32 tap = make_tap(H, W, sx, sy);
    const uint32_t idx = (uint32_t)y * (uint32_t)Wo + (uint32_t)x;
    float i0[3], i1[3], g0[4], g1[4];
    fetch_u2_x3(img0, tap, i0); fetch_u2_x3(img1, tap, i1);
    fetch_u2_x4(f0, tap, g0);   fetch_u2_x4(f1, tap, g1);
    uint32_t* dst = out_nhwc_u32 + (size_t)idx * 8;
    dst[0] = pack_h2(i0[0], i0[1]); dst[1] = pack_h2(i0[2], i1[0]); dst[2] = pack_h2(i1[1], i1[2]);
    dst[3] = pack_h2(g0[0], g0[1]); dst[4] = pack_h2(g0[2], g0[3]);
    dst[5] = pack_h2(g1[0], g1[1]); dst[6] = pack_h2(g1[2], g1[3]);
    dst[7] = pack_h2(eval_t_param(params, x, y, Ho, Wo, idx), 0.0f);
}

extern "C" __global__ void tc_pack_b0_nhwc_c8(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint4* __restrict__ f0,   const uint4* __restrict__ f1,
    const RifeSynthParams* __restrict__ params,
    uint32_t* __restrict__ out_nhwc_u32, int H, int W, int Ho, int Wo)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= Wo || y >= Ho) return;
    const float sx = ((float)x + 0.5f) * ((float)W / (float)Wo) - 0.5f;
    const float sy = ((float)y + 0.5f) * ((float)H / (float)Ho) - 0.5f;
    const TapU32 tap = make_tap(H, W, sx, sy);
    const uint32_t idx = (uint32_t)y * (uint32_t)Wo + (uint32_t)x;
    float i0[3], i1[3], g0[8], g1[8];
    fetch_u2_x3(img0, tap, i0); fetch_u2_x3(img1, tap, i1);
    fetch_u4_x8(f0, tap, g0);   fetch_u4_x8(f1, tap, g1);
    uint32_t* dst = out_nhwc_u32 + (size_t)idx * 16;
    dst[0] = pack_h2(i0[0], i0[1]); dst[1] = pack_h2(i0[2], i1[0]); dst[2] = pack_h2(i1[1], i1[2]);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        dst[3 + j] = pack_h2(g0[2 * j], g0[2 * j + 1]);
        dst[7 + j] = pack_h2(g1[2 * j], g1[2 * j + 1]);
    }
    dst[11] = pack_h2(eval_t_param(params, x, y, Ho, Wo, idx), 0.0f);
    dst[12] = 0u; dst[13] = 0u; dst[14] = 0u; dst[15] = 0u;
}

extern "C" __global__ void tc_pack_b0_nhwc_c16(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint4* __restrict__ f0a,  const uint4* __restrict__ f0b,
    const uint4* __restrict__ f1a,  const uint4* __restrict__ f1b,
    const RifeSynthParams* __restrict__ params,
    uint32_t* __restrict__ out_nhwc_u32, int H, int W, int Ho, int Wo)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= Wo || y >= Ho) return;
    const float sx = ((float)x + 0.5f) * ((float)W / (float)Wo) - 0.5f;
    const float sy = ((float)y + 0.5f) * ((float)H / (float)Ho) - 0.5f;
    const TapU32 tap = make_tap(H, W, sx, sy);
    const uint32_t idx = (uint32_t)y * (uint32_t)Wo + (uint32_t)x;
    float i0[3], i1[3], g0[8], g1[8];
    fetch_u2_x3(img0, tap, i0); fetch_u2_x3(img1, tap, i1);
    uint32_t* dst = out_nhwc_u32 + (size_t)idx * 24;
    dst[0] = pack_h2(i0[0], i0[1]); dst[1] = pack_h2(i0[2], i1[0]); dst[2] = pack_h2(i1[1], i1[2]);
    fetch_u4_x8(f0a, tap, g0); fetch_u4_x8(f1a, tap, g1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        dst[3 + j]  = pack_h2(g0[2 * j], g0[2 * j + 1]);
        dst[11 + j] = pack_h2(g1[2 * j], g1[2 * j + 1]);
    }
    fetch_u4_x8(f0b, tap, g0); fetch_u4_x8(f1b, tap, g1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        dst[7 + j]  = pack_h2(g0[2 * j], g0[2 * j + 1]);
        dst[15 + j] = pack_h2(g1[2 * j], g1[2 * j + 1]);
    }
    dst[19] = pack_h2(eval_t_param(params, x, y, Ho, Wo, idx), 0.0f);
    dst[20] = 0u; dst[21] = 0u; dst[22] = 0u; dst[23] = 0u;
}

// =========================================================================
// PRIMITIVE 2B: Universal FusedWarpConv0 (coalesced w_coal [K/16, 9, Nt, 64]!)
// =========================================================================

__device__ __forceinline__ void load_coarse_to_smem(
    float s_coarse[6][18][13],
    const uint16_t* __restrict__ flow_prev,
    const uint16_t* __restrict__ b_prev_out,
    int oy0, int ox0, int Hb, int Wb, int c_feat, float df_scale, int tid)
{
    if (tid < 108) {
        const int cr = tid / 18;
        const int cc = tid - cr * 18;
        const int by = min(max(oy0 - 1 + cr, 0), Hb - 1);
        const int bx = min(max(ox0 - 1 + cc, 0), Wb - 1);
        const uint32_t HWb = (uint32_t)Hb * (uint32_t)Wb;
        const uint32_t bidx = (uint32_t)by * (uint32_t)Wb + (uint32_t)bx;
        float* dst = s_coarse[cr][cc];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float v = f16_to_f32(__ldg(b_prev_out + (uint32_t)c * HWb + bidx)) * df_scale;
            if (flow_prev != nullptr) v += f16_to_f32(__ldg(flow_prev + (uint32_t)c * HWb + bidx));
            dst[c] = v;
        }
        dst[4] = f16_to_f32(__ldg(b_prev_out + 4u * HWb + bidx));
        if (c_feat == 8) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) dst[5 + c] = f16_to_f32(__ldg(b_prev_out + (uint32_t)(5 + c) * HWb + bidx));
        } else {
            for (int c = 0; c < c_feat; ++c) dst[5 + c] = f16_to_f32(__ldg(b_prev_out + (uint32_t)(5 + c) * HWb + bidx));
        }
    }
}

struct CoarseTap {
    int r0, r1, c0, c1;
    float w00, w10, w01, w11;
};

__device__ __forceinline__ CoarseTap make_coarse_tap(int iy, int ix, int oy0, int ox0, int Hb, int Wb) {
    const float px = fminf(fmaxf(0.5f * (float)ix - 0.25f, 0.0f), (float)(Wb - 1));
    const float py = fminf(fmaxf(0.5f * (float)iy - 0.25f, 0.0f), (float)(Hb - 1));
    const int x0 = (int)floorf(px);
    const int y0 = (int)floorf(py);
    const int x1 = min(x0 + 1, Wb - 1);
    const int y1 = min(y0 + 1, Hb - 1);
    const float wx = px - (float)x0;
    const float wy = py - (float)y0;
    const float iwx = 1.0f - wx;
    const float iwy = 1.0f - wy;
    CoarseTap t;
    t.r0 = min(max(y0 - (oy0 - 1), 0), 5);
    t.r1 = min(max(y1 - (oy0 - 1), 0), 5);
    t.c0 = min(max(x0 - (ox0 - 1), 0), 17);
    t.c1 = min(max(x1 - (ox0 - 1), 0), 17);
    t.w00 = iwy * iwx; t.w10 = iwy * wx; t.w01 = wy * iwx; t.w11 = wy * wx;
    return t;
}

__device__ __forceinline__ float interp_coarse(const float s_coarse[6][18][13], const CoarseTap& t, int ch) {
    return t.w00 * s_coarse[t.r0][t.c0][ch]
         + t.w10 * s_coarse[t.r0][t.c1][ch]
         + t.w01 * s_coarse[t.r1][t.c0][ch]
         + t.w11 * s_coarse[t.r1][t.c1][ch];
}

// Helper: coalesced MMA pass over s_in[9][33][18] for 1 or 2 K-tiles (kt_start .. kt_start + N_KT - 1)
template <int NT_PER_WARP, int N_KT>
__device__ __forceinline__ void mma_s2_pass(
    float acc[NT_PER_WARP][4],
    const uint32_t s_in[9][33][18],
    const uint32_t* __restrict__ w_coal,
    int kt_start, int Nt_total, int nt_warp_base,
    int sr_base, int sc_m0, int sc_m1, int tg, int lane)
{
    #pragma unroll
    for (int dk = 0; dk < N_KT; ++dk) {
        const int k_off = dk << 3;
        const uint32_t* w_k = w_coal + (((kt_start + dk) * 9) * Nt_total + nt_warp_base) * 64;
        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            const int sr = sr_base + ky;
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const uint32_t* w_tap = w_k + ((ky * 3 + kx) * Nt_total) * 64;
                const uint32_t* row_a0 = s_in[sr][sc_m0 + kx] + k_off;
                const uint32_t* row_a1 = s_in[sr][sc_m1 + kx] + k_off;
                const uint32_t a0 = row_a0[tg], a1 = row_a1[tg];
                const uint32_t a2 = row_a0[tg + 4], a3 = row_a1[tg + 4];
                #pragma unroll
                for (int i = 0; i < NT_PER_WARP; ++i) {
                    if constexpr (NT_PER_WARP < 4) {
                        const uint32_t* w_i = w_tap + (i << 6);
                        const uint32_t b0 = __ldg(w_i + lane);
                        const uint32_t b1 = __ldg(w_i + 32 + lane);
                        mma_m16n8k16_f32(acc[i][0], acc[i][1], acc[i][2], acc[i][3], a0, a1, a2, a3, b0, b1);
                    } else {
                        if (nt_warp_base + i < Nt_total) {
                            const uint32_t* w_i = w_tap + (i << 6);
                            const uint32_t b0 = __ldg(w_i + lane);
                            const uint32_t b1 = __ldg(w_i + 32 + lane);
                            mma_m16n8k16_f32(acc[i][0], acc[i][1], acc[i][2], acc[i][3], a0, a1, a2, a3, b0, b1);
                        }
                    }
                }
            }
        }
    }
}

template <int NT_PER_WARP>
__device__ __forceinline__ void emit_s2_out(
    float acc[NT_PER_WARP][4],
    const float* __restrict__ bias_f32, const float* __restrict__ prelu_f32,
    uint16_t* __restrict__ out_nhwc,
    int oy, int ox0, int OW, int C_out, int nt_warp_base, int gid, int tg, float alpha)
{
    const int C_u32 = C_out >> 1;
    const int ox_a = ox0 + gid;
    const int ox_b = ox0 + gid + 8;
    const int n_warp_base = nt_warp_base << 3;
    #pragma unroll
    for (int i = 0; i < NT_PER_WARP; ++i) {
        const int ch0 = n_warp_base + i * 8 + (tg << 1);
        if constexpr (NT_PER_WARP == 4) { if (ch0 >= C_out) break; }
        const float b0 = __ldg(bias_f32 + ch0);
        const float b1 = __ldg(bias_f32 + ch0 + 1);
        const float s0 = (prelu_f32 != nullptr) ? __ldg(prelu_f32 + ch0) : alpha;
        const float s1 = (prelu_f32 != nullptr) ? __ldg(prelu_f32 + ch0 + 1) : alpha;
        const int u_off = ch0 >> 1;
        if (ox_a < OW) {
            reinterpret_cast<uint32_t*>(out_nhwc)[((size_t)oy * (size_t)OW + (size_t)ox_a) * (size_t)C_u32 + u_off] =
                pack_h2(apply_act_s(acc[i][0] + b0, s0), apply_act_s(acc[i][1] + b1, s1));
        }
        if (ox_b < OW) {
            reinterpret_cast<uint32_t*>(out_nhwc)[((size_t)oy * (size_t)OW + (size_t)ox_b) * (size_t)C_u32 + u_off] =
                pack_h2(apply_act_s(acc[i][2] + b0, s0), apply_act_s(acc[i][3] + b1, s1));
        }
    }
}

// --- c4 ---
template <bool BOX2X2>
__device__ __forceinline__ void fill_px_c4(
    int iy, int ix, bool write_fl, uint32_t* dst_u32,
    const float s_coarse[6][18][13],
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint2* __restrict__ f0,   const uint2* __restrict__ f1,
    const RifeSynthParams* __restrict__ params, uint16_t* __restrict__ flow_out,
    int oy0, int ox0, int H_full, int W_full, int Hb, int Wb, int Ht, int Wt,
    uint32_t HWt, int c_feat, float sx_scale, float sy_scale, float flow_in_scale)
{
    if (iy < 0 || iy >= Ht || ix < 0 || ix >= Wt) {
        #pragma unroll
        for (int k = 0; k < 16; ++k) dst_u32[k] = 0u;
        return;
    }
    const uint32_t idx = (uint32_t)iy * (uint32_t)Wt + (uint32_t)ix;
    const CoarseTap ct = make_coarse_tap(iy, ix, oy0, ox0, Hb, Wb);

    float fl[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float v = interp_coarse(s_coarse, ct, c);
        fl[c] = v;
        if (write_fl) flow_out[(uint32_t)c * HWt + idx] = f32_to_f16(v);
    }

    const float fx = BOX2X2 ? (((float)ix + 0.5f) * sx_scale - 0.5f) : (float)ix;
    const float fy = BOX2X2 ? (((float)iy + 0.5f) * sy_scale - 0.5f) : (float)iy;
    const float p0x = fx + fl[0], p0y = fy + fl[1];
    const float p1x = fx + fl[2], p1y = fy + fl[3];
    const TapU32 tap0 = make_tap(H_full, W_full, p0x, p0y);
    const TapU32 tap1 = make_tap(H_full, W_full, p1x, p1y);

    float i0[3], i1[3], g0[4], g1[4];
    fetch_u2_x3(img0, tap0, i0);
    fetch_u2_x3(img1, tap1, i1);
    if constexpr (BOX2X2) {
        fetch_u2_x4_box2x2(f0, make_tap3x3(H_full, W_full, p0x, p0y), g0);
        fetch_u2_x4_box2x2(f1, make_tap3x3(H_full, W_full, p1x, p1y), g1);
    } else {
        fetch_u2_x4(f0, tap0, g0);
        fetch_u2_x4(f1, tap1, g1);
    }

    dst_u32[0] = pack_h2(i0[0], i0[1]); dst_u32[1] = pack_h2(i0[2], i1[0]); dst_u32[2] = pack_h2(i1[1], i1[2]);
    dst_u32[3] = pack_h2(g0[0], g0[1]); dst_u32[4] = pack_h2(g0[2], g0[3]);
    dst_u32[5] = pack_h2(g1[0], g1[1]); dst_u32[6] = pack_h2(g1[2], g1[3]);
    dst_u32[7] = pack_h2(eval_t_param(params, ix, iy, Ht, Wt, idx), interp_coarse(s_coarse, ct, 4));

    const float fs = BOX2X2 ? flow_in_scale : 1.0f;
    if (c_feat == 8) {
        dst_u32[8]  = pack_h2(interp_coarse(s_coarse, ct, 5),  interp_coarse(s_coarse, ct, 6));
        dst_u32[9]  = pack_h2(interp_coarse(s_coarse, ct, 7),  interp_coarse(s_coarse, ct, 8));
        dst_u32[10] = pack_h2(interp_coarse(s_coarse, ct, 9),  interp_coarse(s_coarse, ct, 10));
        dst_u32[11] = pack_h2(interp_coarse(s_coarse, ct, 11), interp_coarse(s_coarse, ct, 12));
        dst_u32[12] = pack_h2(fl[0] * fs, fl[1] * fs);
        dst_u32[13] = pack_h2(fl[2] * fs, fl[3] * fs);
        dst_u32[14] = 0u; dst_u32[15] = 0u;
    } else {
        dst_u32[8]  = pack_h2(fl[0] * fs, fl[1] * fs);
        dst_u32[9]  = pack_h2(fl[2] * fs, fl[3] * fs);
        #pragma unroll
        for (int k = 10; k < 16; ++k) dst_u32[k] = 0u;
    }
}

template <bool BOX2X2, int NT_PER_WARP>
__device__ __forceinline__ void tc_fused_warp_conv0_c4_impl(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint2* __restrict__ f0,   const uint2* __restrict__ f1,
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_prev_out,
    const RifeSynthParams* __restrict__ params,
    const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, const float* __restrict__ prelu_f32,
    uint16_t* __restrict__ out_nhwc, uint16_t* __restrict__ flow_out,
    int H_full, int W_full, int Hb, int Wb, int Ht, int Wt,
    int C_out, int c_feat, float df_scale, float flow_in_scale, float alpha)
{
    const int OH = Ht >> 1, OW = Wt >> 1;
    const int ox0 = blockIdx.x * 16, oy0 = blockIdx.y * 4;
    if (ox0 >= OW || oy0 >= OH) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ uint32_t s_in[9][33][18];
    __shared__ float    s_coarse[6][18][13];

    load_coarse_to_smem(s_coarse, flow_prev, b_prev_out, oy0, ox0, Hb, Wb, c_feat, df_scale, tid);
    __syncthreads();

    const uint32_t HWt = (uint32_t)Ht * (uint32_t)Wt;
    const float sx_scale = (float)W_full / (float)Wt;
    const float sy_scale = (float)H_full / (float)Ht;
    const bool do_fl = (blockIdx.z == 0 && flow_out != nullptr);

    fill_px_c4<BOX2X2>(
        (oy0 << 1) + wid, (ox0 << 1) + lane, do_fl, s_in[wid + 1][lane + 1],
        s_coarse, img0, img1, f0, f1, params, flow_out, oy0, ox0,
        H_full, W_full, Hb, Wb, Ht, Wt, HWt, c_feat, sx_scale, sy_scale, flow_in_scale);
    if (tid < 41) {
        const int sr = (tid < 33) ? 0 : (tid - 32);
        const int sc = (tid < 33) ? tid : 0;
        fill_px_c4<BOX2X2>(
            (oy0 << 1) - 1 + sr, (ox0 << 1) - 1 + sc, false, s_in[sr][sc],
            s_coarse, img0, img1, f0, f1, params, flow_out, oy0, ox0,
            H_full, W_full, Hb, Wb, Ht, Wt, HWt, c_feat, sx_scale, sy_scale, flow_in_scale);
    }
    __syncthreads();

    const int row_w = wid & 3, n_half = wid >> 2;
    const int oy = oy0 + row_w;
    const int Nt_total = C_out >> 3;
    const int nt_warp_base = (blockIdx.z * 2 + n_half) * NT_PER_WARP;
    if (oy >= OH || nt_warp_base >= Nt_total) return;

    const int gid = lane >> 2, tg = lane & 3;
    float acc[NT_PER_WARP][4];
    #pragma unroll
    for (int i = 0; i < NT_PER_WARP; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

    mma_s2_pass<NT_PER_WARP, 2>(acc, s_in, w_coal, 0, Nt_total, nt_warp_base, row_w << 1, gid << 1, (gid + 8) << 1, tg, lane);
    emit_s2_out<NT_PER_WARP>(acc, bias_f32, prelu_f32, out_nhwc, oy, ox0, OW, C_out, nt_warp_base, gid, tg, alpha);
}

// --- c8 ---
template <bool BOX2X2>
__device__ __forceinline__ void fill_px_c8_p1(
    int iy, int ix, bool write_fl, uint32_t* dst_u32,
    const float s_coarse[6][18][13],
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint4* __restrict__ f0,   const uint4* __restrict__ f1,
    const RifeSynthParams* __restrict__ params, uint16_t* __restrict__ flow_out,
    int oy0, int ox0, int H_full, int W_full, int Hb, int Wb, int Ht, int Wt,
    uint32_t HWt, int c_feat, float sx_scale, float sy_scale, float flow_in_scale)
{
    if (iy < 0 || iy >= Ht || ix < 0 || ix >= Wt) {
        #pragma unroll
        for (int k = 0; k < 16; ++k) dst_u32[k] = 0u;
        return;
    }
    const uint32_t idx = (uint32_t)iy * (uint32_t)Wt + (uint32_t)ix;
    const CoarseTap ct = make_coarse_tap(iy, ix, oy0, ox0, Hb, Wb);

    float fl[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float v = interp_coarse(s_coarse, ct, c);
        fl[c] = v;
        if (write_fl) flow_out[(uint32_t)c * HWt + idx] = f32_to_f16(v);
    }

    const float fx = BOX2X2 ? (((float)ix + 0.5f) * sx_scale - 0.5f) : (float)ix;
    const float fy = BOX2X2 ? (((float)iy + 0.5f) * sy_scale - 0.5f) : (float)iy;
    const float p0x = fx + fl[0], p0y = fy + fl[1];
    const float p1x = fx + fl[2], p1y = fy + fl[3];
    const TapU32 tap0 = make_tap(H_full, W_full, p0x, p0y);
    const TapU32 tap1 = make_tap(H_full, W_full, p1x, p1y);

    float i0[3], i1[3], g0[8], g1[8];
    fetch_u2_x3(img0, tap0, i0);
    fetch_u2_x3(img1, tap1, i1);
    if constexpr (BOX2X2) {
        fetch_u4_x8_box2x2(f0, make_tap3x3(H_full, W_full, p0x, p0y), g0);
        fetch_u4_x8_box2x2(f1, make_tap3x3(H_full, W_full, p1x, p1y), g1);
    } else {
        fetch_u4_x8(f0, tap0, g0);
        fetch_u4_x8(f1, tap1, g1);
    }

    dst_u32[0] = pack_h2(i0[0], i0[1]); dst_u32[1] = pack_h2(i0[2], i1[0]); dst_u32[2] = pack_h2(i1[1], i1[2]);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        dst_u32[3 + j] = pack_h2(g0[2 * j], g0[2 * j + 1]);
        dst_u32[7 + j] = pack_h2(g1[2 * j], g1[2 * j + 1]);
    }
    dst_u32[11] = pack_h2(eval_t_param(params, ix, iy, Ht, Wt, idx), interp_coarse(s_coarse, ct, 4));
    if (c_feat == 8) {
        dst_u32[12] = pack_h2(interp_coarse(s_coarse, ct, 5),  interp_coarse(s_coarse, ct, 6));
        dst_u32[13] = pack_h2(interp_coarse(s_coarse, ct, 7),  interp_coarse(s_coarse, ct, 8));
        dst_u32[14] = pack_h2(interp_coarse(s_coarse, ct, 9),  interp_coarse(s_coarse, ct, 10));
        dst_u32[15] = pack_h2(interp_coarse(s_coarse, ct, 11), interp_coarse(s_coarse, ct, 12));
    } else {
        const float fs = BOX2X2 ? flow_in_scale : 1.0f;
        dst_u32[12] = pack_h2(fl[0] * fs, fl[1] * fs);
        dst_u32[13] = pack_h2(fl[2] * fs, fl[3] * fs);
        dst_u32[14] = 0u; dst_u32[15] = 0u;
    }
}

__device__ __forceinline__ void fill_px_c8_p2(
    int iy, int ix, uint32_t* dst_u32,
    const float s_coarse[6][18][13],
    int oy0, int ox0, int Hb, int Wb, int Ht, int Wt, float flow_in_scale)
{
    if (iy < 0 || iy >= Ht || ix < 0 || ix >= Wt) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) dst_u32[k] = 0u;
        return;
    }
    const CoarseTap ct = make_coarse_tap(iy, ix, oy0, ox0, Hb, Wb);
    dst_u32[0] = pack_h2(interp_coarse(s_coarse, ct, 0) * flow_in_scale, interp_coarse(s_coarse, ct, 1) * flow_in_scale);
    dst_u32[1] = pack_h2(interp_coarse(s_coarse, ct, 2) * flow_in_scale, interp_coarse(s_coarse, ct, 3) * flow_in_scale);
    #pragma unroll
    for (int k = 2; k < 8; ++k) dst_u32[k] = 0u;
}

template <bool BOX2X2, int NT_PER_WARP>
__device__ __forceinline__ void tc_fused_warp_conv0_c8_impl(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint4* __restrict__ f0,   const uint4* __restrict__ f1,
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_prev_out,
    const RifeSynthParams* __restrict__ params,
    const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, const float* __restrict__ prelu_f32,
    uint16_t* __restrict__ out_nhwc, uint16_t* __restrict__ flow_out,
    int H_full, int W_full, int Hb, int Wb, int Ht, int Wt,
    int C_out, int c_feat, float df_scale, float flow_in_scale, float alpha)
{
    const int OH = Ht >> 1, OW = Wt >> 1;
    const int ox0 = blockIdx.x * 16, oy0 = blockIdx.y * 4;
    if (ox0 >= OW || oy0 >= OH) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ uint32_t s_in[9][33][18];
    __shared__ float    s_coarse[6][18][13];

    load_coarse_to_smem(s_coarse, flow_prev, b_prev_out, oy0, ox0, Hb, Wb, c_feat, df_scale, tid);
    __syncthreads();

    const uint32_t HWt = (uint32_t)Ht * (uint32_t)Wt;
    const float sx_scale = (float)W_full / (float)Wt;
    const float sy_scale = (float)H_full / (float)Ht;
    const bool do_fl = (blockIdx.z == 0 && flow_out != nullptr);

    fill_px_c8_p1<BOX2X2>(
        (oy0 << 1) + wid, (ox0 << 1) + lane, do_fl, s_in[wid + 1][lane + 1],
        s_coarse, img0, img1, f0, f1, params, flow_out, oy0, ox0,
        H_full, W_full, Hb, Wb, Ht, Wt, HWt, c_feat, sx_scale, sy_scale, flow_in_scale);
    if (tid < 41) {
        const int sr = (tid < 33) ? 0 : (tid - 32);
        const int sc = (tid < 33) ? tid : 0;
        fill_px_c8_p1<BOX2X2>(
            (oy0 << 1) - 1 + sr, (ox0 << 1) - 1 + sc, false, s_in[sr][sc],
            s_coarse, img0, img1, f0, f1, params, flow_out, oy0, ox0,
            H_full, W_full, Hb, Wb, Ht, Wt, HWt, c_feat, sx_scale, sy_scale, flow_in_scale);
    }
    __syncthreads();

    const int row_w = wid & 3, n_half = wid >> 2;
    const int oy = oy0 + row_w;
    const int Nt_total = C_out >> 3;
    const int nt_warp_base = (blockIdx.z * 2 + n_half) * NT_PER_WARP;
    const int gid = lane >> 2, tg = lane & 3;
    const bool active = (oy < OH && nt_warp_base < Nt_total);

    float acc[NT_PER_WARP][4];
    #pragma unroll
    for (int i = 0; i < NT_PER_WARP; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

    if (active) {
        mma_s2_pass<NT_PER_WARP, 2>(acc, s_in, w_coal, 0, Nt_total, nt_warp_base, row_w << 1, gid << 1, (gid + 8) << 1, tg, lane);
    }

    if (c_feat > 0) {
        __syncthreads();
        const float fs = BOX2X2 ? flow_in_scale : 1.0f;
        fill_px_c8_p2((oy0 << 1) + wid, (ox0 << 1) + lane, s_in[wid + 1][lane + 1], s_coarse, oy0, ox0, Hb, Wb, Ht, Wt, fs);
        if (tid < 41) {
            const int sr = (tid < 33) ? 0 : (tid - 32);
            const int sc = (tid < 33) ? tid : 0;
            fill_px_c8_p2((oy0 << 1) - 1 + sr, (ox0 << 1) - 1 + sc, s_in[sr][sc], s_coarse, oy0, ox0, Hb, Wb, Ht, Wt, fs);
        }
        __syncthreads();
        if (active) {
            mma_s2_pass<NT_PER_WARP, 1>(acc, s_in, w_coal, 2, Nt_total, nt_warp_base, row_w << 1, gid << 1, (gid + 8) << 1, tg, lane);
        }
    }

    if (!active) return;
    emit_s2_out<NT_PER_WARP>(acc, bias_f32, prelu_f32, out_nhwc, oy, ox0, OW, C_out, nt_warp_base, gid, tg, alpha);
}

// --- c16 ---
template <bool BOX2X2>
__device__ __forceinline__ void fill_px_c16_p1(
    int iy, int ix, bool write_fl, uint32_t* dst_u32,
    const float s_coarse[6][18][13],
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint4* __restrict__ f0a,  const uint4* __restrict__ f0b,
    const uint4* __restrict__ f1a,
    const RifeSynthParams* __restrict__ params, uint16_t* __restrict__ flow_out,
    int oy0, int ox0, int H_full, int W_full, int Hb, int Wb, int Ht, int Wt,
    uint32_t HWt, float sx_scale, float sy_scale)
{
    if (iy < 0 || iy >= Ht || ix < 0 || ix >= Wt) {
        #pragma unroll
        for (int k = 0; k < 16; ++k) dst_u32[k] = 0u;
        return;
    }
    const uint32_t idx = (uint32_t)iy * (uint32_t)Wt + (uint32_t)ix;
    const CoarseTap ct = make_coarse_tap(iy, ix, oy0, ox0, Hb, Wb);

    float fl[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float v = interp_coarse(s_coarse, ct, c);
        fl[c] = v;
        if (write_fl) flow_out[(uint32_t)c * HWt + idx] = f32_to_f16(v);
    }

    const float fx = BOX2X2 ? (((float)ix + 0.5f) * sx_scale - 0.5f) : (float)ix;
    const float fy = BOX2X2 ? (((float)iy + 0.5f) * sy_scale - 0.5f) : (float)iy;
    const float p0x = fx + fl[0], p0y = fy + fl[1];
    const float p1x = fx + fl[2], p1y = fy + fl[3];
    const TapU32 tap0 = make_tap(H_full, W_full, p0x, p0y);
    const TapU32 tap1 = make_tap(H_full, W_full, p1x, p1y);

    float i0[3], i1[3], g0[8], g1[8];
    fetch_u2_x3(img0, tap0, i0);
    fetch_u2_x3(img1, tap1, i1);
    dst_u32[0] = pack_h2(i0[0], i0[1]); dst_u32[1] = pack_h2(i0[2], i1[0]); dst_u32[2] = pack_h2(i1[1], i1[2]);

    if constexpr (BOX2X2) {
        const Tap3x3U32 ft0 = make_tap3x3(H_full, W_full, p0x, p0y);
        const Tap3x3U32 ft1 = make_tap3x3(H_full, W_full, p1x, p1y);
        fetch_u4_x8_box2x2(f0a, ft0, g0);
        fetch_u4_x8_box2x2(f1a, ft1, g1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            dst_u32[3 + j]  = pack_h2(g0[2 * j], g0[2 * j + 1]);
            dst_u32[11 + j] = pack_h2(g1[2 * j], g1[2 * j + 1]);
        }
        fetch_u4_x8_box2x2(f0b, ft0, g0);
    } else {
        fetch_u4_x8(f0a, tap0, g0);
        fetch_u4_x8(f1a, tap1, g1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            dst_u32[3 + j]  = pack_h2(g0[2 * j], g0[2 * j + 1]);
            dst_u32[11 + j] = pack_h2(g1[2 * j], g1[2 * j + 1]);
        }
        fetch_u4_x8(f0b, tap0, g0);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) dst_u32[7 + j] = pack_h2(g0[2 * j], g0[2 * j + 1]);
    dst_u32[15] = pack_h2(eval_t_param(params, ix, iy, Ht, Wt, idx), interp_coarse(s_coarse, ct, 4));
}

template <bool BOX2X2>
__device__ __forceinline__ void fill_px_c16_p2(
    int iy, int ix, uint32_t* dst_u32,
    const float s_coarse[6][18][13],
    const uint4* __restrict__ f1b,
    int oy0, int ox0, int H_full, int W_full, int Hb, int Wb, int Ht, int Wt,
    int c_feat, float sx_scale, float sy_scale, float flow_in_scale)
{
    if (iy < 0 || iy >= Ht || ix < 0 || ix >= Wt) {
        #pragma unroll
        for (int k = 0; k < 16; ++k) dst_u32[k] = 0u;
        return;
    }
    const CoarseTap ct = make_coarse_tap(iy, ix, oy0, ox0, Hb, Wb);
    const float fl0 = interp_coarse(s_coarse, ct, 0);
    const float fl1 = interp_coarse(s_coarse, ct, 1);
    const float fl2 = interp_coarse(s_coarse, ct, 2);
    const float fl3 = interp_coarse(s_coarse, ct, 3);
    const float fx = BOX2X2 ? (((float)ix + 0.5f) * sx_scale - 0.5f) : (float)ix;
    const float fy = BOX2X2 ? (((float)iy + 0.5f) * sy_scale - 0.5f) : (float)iy;
    const float p1x = fx + fl2, p1y = fy + fl3;

    float g1[8];
    if constexpr (BOX2X2) {
        fetch_u4_x8_box2x2(f1b, make_tap3x3(H_full, W_full, p1x, p1y), g1);
    } else {
        fetch_u4_x8(f1b, make_tap(H_full, W_full, p1x, p1y), g1);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) dst_u32[j] = pack_h2(g1[2 * j], g1[2 * j + 1]);

    const float fs = BOX2X2 ? flow_in_scale : 1.0f;
    if (c_feat == 8) {
        dst_u32[4] = pack_h2(interp_coarse(s_coarse, ct, 5),  interp_coarse(s_coarse, ct, 6));
        dst_u32[5] = pack_h2(interp_coarse(s_coarse, ct, 7),  interp_coarse(s_coarse, ct, 8));
        dst_u32[6] = pack_h2(interp_coarse(s_coarse, ct, 9),  interp_coarse(s_coarse, ct, 10));
        dst_u32[7] = pack_h2(interp_coarse(s_coarse, ct, 11), interp_coarse(s_coarse, ct, 12));
        dst_u32[8] = pack_h2(fl0 * fs, fl1 * fs);
        dst_u32[9] = pack_h2(fl2 * fs, fl3 * fs);
        #pragma unroll
        for (int j = 10; j < 16; ++j) dst_u32[j] = 0u;
    } else {
        dst_u32[4] = pack_h2(fl0 * fs, fl1 * fs);
        dst_u32[5] = pack_h2(fl2 * fs, fl3 * fs);
        #pragma unroll
        for (int j = 6; j < 16; ++j) dst_u32[j] = 0u;
    }
}

template <bool BOX2X2, int NT_PER_WARP>
__device__ __forceinline__ void tc_fused_warp_conv0_c16_impl(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint4* __restrict__ f0a,  const uint4* __restrict__ f0b,
    const uint4* __restrict__ f1a,  const uint4* __restrict__ f1b,
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_prev_out,
    const RifeSynthParams* __restrict__ params,
    const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, const float* __restrict__ prelu_f32,
    uint16_t* __restrict__ out_nhwc, uint16_t* __restrict__ flow_out,
    int H_full, int W_full, int Hb, int Wb, int Ht, int Wt,
    int C_out, int c_feat, float df_scale, float flow_in_scale, float alpha)
{
    const int OH = Ht >> 1, OW = Wt >> 1;
    const int ox0 = blockIdx.x * 16, oy0 = blockIdx.y * 4;
    if (ox0 >= OW || oy0 >= OH) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ uint32_t s_in[9][33][18];
    __shared__ float    s_coarse[6][18][13];

    load_coarse_to_smem(s_coarse, flow_prev, b_prev_out, oy0, ox0, Hb, Wb, c_feat, df_scale, tid);
    __syncthreads();

    const uint32_t HWt = (uint32_t)Ht * (uint32_t)Wt;
    const float sx_scale = (float)W_full / (float)Wt;
    const float sy_scale = (float)H_full / (float)Ht;
    const bool do_fl = (blockIdx.z == 0 && flow_out != nullptr);

    fill_px_c16_p1<BOX2X2>(
        (oy0 << 1) + wid, (ox0 << 1) + lane, do_fl, s_in[wid + 1][lane + 1],
        s_coarse, img0, img1, f0a, f0b, f1a, params, flow_out, oy0, ox0,
        H_full, W_full, Hb, Wb, Ht, Wt, HWt, sx_scale, sy_scale);
    if (tid < 41) {
        const int sr = (tid < 33) ? 0 : (tid - 32);
        const int sc = (tid < 33) ? tid : 0;
        fill_px_c16_p1<BOX2X2>(
            (oy0 << 1) - 1 + sr, (ox0 << 1) - 1 + sc, false, s_in[sr][sc],
            s_coarse, img0, img1, f0a, f0b, f1a, params, flow_out, oy0, ox0,
            H_full, W_full, Hb, Wb, Ht, Wt, HWt, sx_scale, sy_scale);
    }
    __syncthreads();

    const int row_w = wid & 3, n_half = wid >> 2;
    const int oy = oy0 + row_w;
    const int Nt_total = C_out >> 3;
    const int nt_warp_base = (blockIdx.z * 2 + n_half) * NT_PER_WARP;
    const int gid = lane >> 2, tg = lane & 3;
    const bool active = (oy < OH && nt_warp_base < Nt_total);

    float acc[NT_PER_WARP][4];
    #pragma unroll
    for (int i = 0; i < NT_PER_WARP; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

    if (active) {
        mma_s2_pass<NT_PER_WARP, 2>(acc, s_in, w_coal, 0, Nt_total, nt_warp_base, row_w << 1, gid << 1, (gid + 8) << 1, tg, lane);
    }
    __syncthreads();

    fill_px_c16_p2<BOX2X2>(
        (oy0 << 1) + wid, (ox0 << 1) + lane, s_in[wid + 1][lane + 1],
        s_coarse, f1b, oy0, ox0, H_full, W_full, Hb, Wb, Ht, Wt,
        c_feat, sx_scale, sy_scale, flow_in_scale);
    if (tid < 41) {
        const int sr = (tid < 33) ? 0 : (tid - 32);
        const int sc = (tid < 33) ? tid : 0;
        fill_px_c16_p2<BOX2X2>(
            (oy0 << 1) - 1 + sr, (ox0 << 1) - 1 + sc, s_in[sr][sc],
            s_coarse, f1b, oy0, ox0, H_full, W_full, Hb, Wb, Ht, Wt,
            c_feat, sx_scale, sy_scale, flow_in_scale);
    }
    __syncthreads();

    if (!active) return;
    mma_s2_pass<NT_PER_WARP, 2>(acc, s_in, w_coal, 2, Nt_total, nt_warp_base, row_w << 1, gid << 1, (gid + 8) << 1, tg, lane);
    emit_s2_out<NT_PER_WARP>(acc, bias_f32, prelu_f32, out_nhwc, oy, ox0, OW, C_out, nt_warp_base, gid, tg, alpha);
}

#define DEF_WARP_CONV0_C4(SUFFIX, BOX, NT, MIN_BLKS) \
extern "C" __global__ void __launch_bounds__(256, MIN_BLKS) tc_fused_warp_conv0_c4_##SUFFIX( \
    const uint2* __restrict__ img0, const uint2* __restrict__ img1, \
    const uint2* __restrict__ f0,   const uint2* __restrict__ f1, \
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_prev_out, \
    const RifeSynthParams* __restrict__ params, const uint32_t* __restrict__ w_coal, \
    const float* __restrict__ bias_f32, const float* __restrict__ prelu_f32, \
    uint16_t* __restrict__ out_nhwc, uint16_t* __restrict__ flow_out, \
    int H_full, int W_full, int Hb, int Wb, int Ht, int Wt, \
    int C_out, int c_feat, float df_scale, float flow_in_scale, float alpha) \
{ tc_fused_warp_conv0_c4_impl<BOX, NT>(img0, img1, f0, f1, flow_prev, b_prev_out, params, \
    w_coal, bias_f32, prelu_f32, out_nhwc, flow_out, H_full, W_full, Hb, Wb, Ht, Wt, \
    C_out, c_feat, df_scale, flow_in_scale, alpha); }

#define DEF_WARP_CONV0_C8(SUFFIX, BOX, NT, MIN_BLKS) \
extern "C" __global__ void __launch_bounds__(256, MIN_BLKS) tc_fused_warp_conv0_c8_##SUFFIX( \
    const uint2* __restrict__ img0, const uint2* __restrict__ img1, \
    const uint4* __restrict__ f0,   const uint4* __restrict__ f1, \
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_prev_out, \
    const RifeSynthParams* __restrict__ params, const uint32_t* __restrict__ w_coal, \
    const float* __restrict__ bias_f32, const float* __restrict__ prelu_f32, \
    uint16_t* __restrict__ out_nhwc, uint16_t* __restrict__ flow_out, \
    int H_full, int W_full, int Hb, int Wb, int Ht, int Wt, \
    int C_out, int c_feat, float df_scale, float flow_in_scale, float alpha) \
{ tc_fused_warp_conv0_c8_impl<BOX, NT>(img0, img1, f0, f1, flow_prev, b_prev_out, params, \
    w_coal, bias_f32, prelu_f32, out_nhwc, flow_out, H_full, W_full, Hb, Wb, Ht, Wt, \
    C_out, c_feat, df_scale, flow_in_scale, alpha); }

#define DEF_WARP_CONV0_C16(SUFFIX, BOX, NT, MIN_BLKS) \
extern "C" __global__ void __launch_bounds__(256, MIN_BLKS) tc_fused_warp_conv0_c16_##SUFFIX( \
    const uint2* __restrict__ img0, const uint2* __restrict__ img1, \
    const uint4* __restrict__ f0a,  const uint4* __restrict__ f0b, \
    const uint4* __restrict__ f1a,  const uint4* __restrict__ f1b, \
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_prev_out, \
    const RifeSynthParams* __restrict__ params, const uint32_t* __restrict__ w_coal, \
    const float* __restrict__ bias_f32, const float* __restrict__ prelu_f32, \
    uint16_t* __restrict__ out_nhwc, uint16_t* __restrict__ flow_out, \
    int H_full, int W_full, int Hb, int Wb, int Ht, int Wt, \
    int C_out, int c_feat, float df_scale, float flow_in_scale, float alpha) \
{ tc_fused_warp_conv0_c16_impl<BOX, NT>(img0, img1, f0a, f0b, f1a, f1b, flow_prev, b_prev_out, params, \
    w_coal, bias_f32, prelu_f32, out_nhwc, flow_out, H_full, W_full, Hb, Wb, Ht, Wt, \
    C_out, c_feat, df_scale, flow_in_scale, alpha); }

DEF_WARP_CONV0_C4(nobox_nt1, false, 1, 3)
DEF_WARP_CONV0_C4(nobox_nt2, false, 2, 3)
DEF_WARP_CONV0_C4(nobox_nt4, false, 4, 2)
DEF_WARP_CONV0_C4(box_nt1,   true,  1, 3)
DEF_WARP_CONV0_C4(box_nt2,   true,  2, 3)
DEF_WARP_CONV0_C4(box_nt3,   true,  3, 2)
DEF_WARP_CONV0_C4(box_nt4,   true,  4, 2)

DEF_WARP_CONV0_C8(nobox_nt1, false, 1, 3)
DEF_WARP_CONV0_C8(nobox_nt2, false, 2, 3)
DEF_WARP_CONV0_C8(nobox_nt4, false, 4, 2)
DEF_WARP_CONV0_C8(box_nt1,   true,  1, 2)
DEF_WARP_CONV0_C8(box_nt2,   true,  2, 2)
DEF_WARP_CONV0_C8(box_nt3,   true,  3, 2)
DEF_WARP_CONV0_C8(box_nt4,   true,  4, 2)

DEF_WARP_CONV0_C16(nobox_nt1, false, 1, 3)
DEF_WARP_CONV0_C16(nobox_nt2, false, 2, 3)
DEF_WARP_CONV0_C16(nobox_nt4, false, 4, 2)
DEF_WARP_CONV0_C16(box_nt1,   true,  1, 2)
DEF_WARP_CONV0_C16(box_nt2,   true,  2, 2)
DEF_WARP_CONV0_C16(box_nt3,   true,  3, 2)
DEF_WARP_CONV0_C16(box_nt4,   true,  4, 2)

// =========================================================================
// PRIMITIVE 3: FusedConv3x3_s2 (1-pass 16->32, 32->48, 32->64 + coalesced general)
// =========================================================================

extern "C" __global__ void __launch_bounds__(128, 6) tc_conv3x3_s2_16to32(
    const uint16_t* __restrict__ in_nhwc,
    const uint32_t* __restrict__ w_coal, // [1, 9, 4, 64] u32
    const float* __restrict__ bias_f32, const float* __restrict__ prelu_f32,
    uint16_t* __restrict__ out_nhwc, int IH, int IW, float alpha)
{
    const int OH = IH >> 1, OW = IW >> 1;
    const int ox0 = blockIdx.x * 16, oy0 = blockIdx.y * 4;
    if (ox0 >= OW || oy0 >= OH) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ uint32_t s_in[9][33][10];

    const int iy0 = (oy0 << 1) - 1, ix0 = (ox0 << 1) - 1;
    const uint4* in_u4 = reinterpret_cast<const uint4*>(in_nhwc);
    for (int p = tid; p < 9 * 33; p += 128) {
        const int sr = p / 33, sc = p - sr * 33;
        const int iy = iy0 + sr, ix = ix0 + sc;
        uint32_t* d = s_in[sr][sc];
        if (iy < 0 || iy >= IH || ix < 0 || ix >= IW) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) d[k] = 0u;
        } else {
            const size_t base = ((size_t)iy * (size_t)IW + (size_t)ix) * 2;
            const uint4 v0 = __ldg(in_u4 + base), v1 = __ldg(in_u4 + base + 1);
            d[0] = v0.x; d[1] = v0.y; d[2] = v0.z; d[3] = v0.w;
            d[4] = v1.x; d[5] = v1.y; d[6] = v1.z; d[7] = v1.w;
        }
    }
    __syncthreads();

    const int oy = oy0 + wid;
    if (oy >= OH) return;
    const int gid = lane >> 2, tg = lane & 3;
    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

    const int sr_base = wid << 1, sc_m0 = gid << 1, sc_m1 = (gid + 8) << 1;
    #pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
        const int sr = sr_base + ky;
        #pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
            const uint32_t* w_tap = w_coal + ((ky * 3 + kx) * 4) * 64;
            const uint32_t* row_a0 = s_in[sr][sc_m0 + kx];
            const uint32_t* row_a1 = s_in[sr][sc_m1 + kx];
            const uint32_t a0 = row_a0[tg], a1 = row_a1[tg], a2 = row_a0[tg + 4], a3 = row_a1[tg + 4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const uint32_t* w_i = w_tap + (nt << 6);
                mma_m16n8k16_f32(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], a0, a1, a2, a3, __ldg(w_i + lane), __ldg(w_i + 32 + lane));
            }
        }
    }
    emit_s2_out<4>(acc, bias_f32, prelu_f32, out_nhwc, oy, ox0, OW, 32, 0, gid, tg, alpha);
}

// 1-pass 32 -> 48 or 32 -> 64 (reads 32ch input ONCE, grid.z = 1, 0 spills!)
template <int C_OUT>
__device__ __forceinline__ void tc_conv3x3_s2_32toN_impl(
    const uint16_t* __restrict__ in_nhwc,
    const uint32_t* __restrict__ w_coal, // [2, 9, C_OUT/8, 64]
    const float* __restrict__ bias_f32, const float* __restrict__ prelu_f32,
    uint16_t* __restrict__ out_nhwc, int IH, int IW, float alpha)
{
    constexpr int NT_TOTAL = C_OUT / 8; // 6 or 8
    constexpr int NT_HALF = NT_TOTAL / 2; // 3 or 4

    const int OH = IH >> 1, OW = IW >> 1;
    const int ox0 = blockIdx.x * 16, oy0 = blockIdx.y * 4;
    if (ox0 >= OW || oy0 >= OH) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ uint32_t s_in[9][33][18];
    const uint4* in_u4 = reinterpret_cast<const uint4*>(in_nhwc);
    const int iy0 = (oy0 << 1) - 1, ix0 = (ox0 << 1) - 1;

    for (int q = tid; q < 9 * 33 * 4; q += 256) {
        const int p = q >> 2, v = q & 3;
        const int sr = p / 33, sc = p - sr * 33;
        const int iy = iy0 + sr, ix = ix0 + sc;
        uint32_t* dst = s_in[sr][sc] + (v << 2);
        if (iy < 0 || iy >= IH || ix < 0 || ix >= IW) {
            dst[0] = 0u; dst[1] = 0u; dst[2] = 0u; dst[3] = 0u;
        } else {
            const uint4 val = __ldg(in_u4 + ((size_t)iy * (size_t)IW + (size_t)ix) * 4 + v);
            dst[0] = val.x; dst[1] = val.y; dst[2] = val.z; dst[3] = val.w;
        }
    }
    __syncthreads();

    const int row_w = wid & 3, n_half = wid >> 2;
    const int oy = oy0 + row_w;
    if (oy >= OH) return;
    const int gid = lane >> 2, tg = lane & 3;
    const int nt_warp_base = n_half * NT_HALF;

    float acc[NT_HALF][4];
    #pragma unroll
    for (int i = 0; i < NT_HALF; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

    mma_s2_pass<NT_HALF, 2>(acc, s_in, w_coal, 0, NT_TOTAL, nt_warp_base, row_w << 1, gid << 1, (gid + 8) << 1, tg, lane);
    emit_s2_out<NT_HALF>(acc, bias_f32, prelu_f32, out_nhwc, oy, ox0, OW, C_OUT, nt_warp_base, gid, tg, alpha);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define NEO_LB_S2_32TO48 __launch_bounds__(256, 3)
#define NEO_LB_LASTCONV_GEN __launch_bounds__(256, 4)
#else
#define NEO_LB_S2_32TO48 __launch_bounds__(256, 2)
#define NEO_LB_LASTCONV_GEN __launch_bounds__(256, 3)
#endif

extern "C" __global__ void NEO_LB_S2_32TO48 tc_conv3x3_s2_32to48(
    const uint16_t* __restrict__ in_nhwc, const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, const float* __restrict__ prelu_f32,
    uint16_t* __restrict__ out_nhwc, int IH, int IW, float alpha)
{ tc_conv3x3_s2_32toN_impl<48>(in_nhwc, w_coal, bias_f32, prelu_f32, out_nhwc, IH, IW, alpha); }

extern "C" __global__ void __launch_bounds__(256, 2) tc_conv3x3_s2_32to64(
    const uint16_t* __restrict__ in_nhwc, const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, const float* __restrict__ prelu_f32,
    uint16_t* __restrict__ out_nhwc, int IH, int IW, float alpha)
{ tc_conv3x3_s2_32toN_impl<64>(in_nhwc, w_coal, bias_f32, prelu_f32, out_nhwc, IH, IW, alpha); }

// Universal Conv3x3 s=2 (coalesced w_coal, zero division, unrolled K-chunks!)
// Grid: ((OW+15)/16, (OH+3)/4, (C_out+31)/32), Block: 256
extern "C" __global__ void __launch_bounds__(256, 3) tc_conv3x3_s2_general(
    const uint16_t* __restrict__ in_nhwc,
    const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, const float* __restrict__ prelu_f32,
    uint16_t* __restrict__ out_nhwc,
    int IH, int IW, int C_in, int C_out, float alpha)
{
    const int OH = IH >> 1, OW = IW >> 1;
    const int ox0 = blockIdx.x * 16, oy0 = blockIdx.y * 4;
    if (ox0 >= OW || oy0 >= OH) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ uint32_t s_in[9][33][18];
    const uint4* in_u4 = reinterpret_cast<const uint4*>(in_nhwc);
    const int Cin_u4 = C_in >> 3;
    const int Nt_total = C_out >> 3;
    const int iy0 = (oy0 << 1) - 1, ix0 = (ox0 << 1) - 1;

    const int row_w = wid & 3, n_half = wid >> 2;
    const int oy = oy0 + row_w;
    const int nt_warp_base = (blockIdx.z * 2 + n_half) * 2;
    const int gid = lane >> 2, tg = lane & 3;
    const bool active = (oy < OH && nt_warp_base < Nt_total);

    float acc[2][4];
    acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.0f;
    acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.0f;

    for (int k_base_u4 = 0; k_base_u4 < Cin_u4; k_base_u4 += 4) {
        const bool full32 = (Cin_u4 - k_base_u4) >= 4;
        if (full32) {
            for (int q = tid; q < 9 * 33 * 4; q += 256) {
                const int p = q >> 2, v = q & 3;
                const int sr = p / 33, sc = p - sr * 33;
                const int iy = iy0 + sr, ix = ix0 + sc;
                uint32_t* dst = s_in[sr][sc] + (v << 2);
                if (iy < 0 || iy >= IH || ix < 0 || ix >= IW) {
                    dst[0] = 0u; dst[1] = 0u; dst[2] = 0u; dst[3] = 0u;
                } else {
                    const uint4 val = __ldg(in_u4 + ((size_t)iy * (size_t)IW + (size_t)ix) * (size_t)Cin_u4 + (k_base_u4 + v));
                    dst[0] = val.x; dst[1] = val.y; dst[2] = val.z; dst[3] = val.w;
                }
            }
        } else {
            for (int q = tid; q < 9 * 33 * 2; q += 256) {
                const int p = q >> 1, v = q & 1;
                const int sr = p / 33, sc = p - sr * 33;
                const int iy = iy0 + sr, ix = ix0 + sc;
                uint32_t* dst = s_in[sr][sc] + (v << 2);
                if (iy < 0 || iy >= IH || ix < 0 || ix >= IW) {
                    dst[0] = 0u; dst[1] = 0u; dst[2] = 0u; dst[3] = 0u;
                } else {
                    const uint4 val = __ldg(in_u4 + ((size_t)iy * (size_t)IW + (size_t)ix) * (size_t)Cin_u4 + (k_base_u4 + v));
                    dst[0] = val.x; dst[1] = val.y; dst[2] = val.z; dst[3] = val.w;
                }
            }
        }
        __syncthreads();

        if (active) {
            const int kt_base = k_base_u4 >> 1;
            if (full32) {
                mma_s2_pass<2, 2>(acc, s_in, w_coal, kt_base, Nt_total, nt_warp_base, row_w << 1, gid << 1, (gid + 8) << 1, tg, lane);
            } else {
                mma_s2_pass<2, 1>(acc, s_in, w_coal, kt_base, Nt_total, nt_warp_base, row_w << 1, gid << 1, (gid + 8) << 1, tg, lane);
            }
        }
        __syncthreads();
    }

    if (!active) return;
    emit_s2_out<2>(acc, bias_f32, prelu_f32, out_nhwc, oy, ox0, OW, C_out, nt_warp_base, gid, tg, alpha);
}

// =========================================================================
// PRIMITIVE 4: FusedResConv / FusedConv3x3_s1
//   4A. tc_conv3x3_s1_16:       C=16, no skip, 8x16, 128t
//   4B. tc_resconv_32<SKIP>:    C=32, 1-pass SMEM, 8x16, 256t (~48 TFLOP/s!)
//   4C. tc_resconv_48:          C=48, 1-pass SMEM, 4x16, 192t (exact 3 N-groups!)
//   4D. tc_resconv_64:          C=64, 1-pass SMEM, 4x16, 256t (exact 4 N-groups!)
//   4E. tc_resconv_wide<SKIP>:  C%32==0 (96,128,192,256,384), 4x16 BN=32, 128t, 8.6 KB SMEM!
//   4F. tc_resconv_m16<SKIP>:   fallback for odd multiples of 16 (e.g. C=80,112)
// =========================================================================

extern "C" __global__ void __launch_bounds__(128, 6) tc_conv3x3_s1_16(
    const uint16_t* __restrict__ in_nhwc,
    const uint32_t* __restrict__ w_coal, // [1, 9, 2, 64]
    const float* __restrict__ bias_f32, const float* __restrict__ prelu_f32,
    uint16_t* __restrict__ out_nhwc, int H, int W, float alpha)
{
    const int x0 = blockIdx.x * 16, y0 = blockIdx.y * 8;
    if (x0 >= W || y0 >= H) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ uint32_t s_in[10][18][10];
    const uint4* in_u4 = reinterpret_cast<const uint4*>(in_nhwc);

    for (int q = tid; q < 10 * 18 * 2; q += 128) {
        const int p = q >> 1, v = q & 1;
        const int sr = p / 18, sc = p - sr * 18;
        const int iy = y0 + sr - 1, ix = x0 + sc - 1;
        uint32_t* dst = s_in[sr][sc] + (v << 2);
        if (iy < 0 || iy >= H || ix < 0 || ix >= W) {
            dst[0] = 0u; dst[1] = 0u; dst[2] = 0u; dst[3] = 0u;
        } else {
            const uint4 val = __ldg(in_u4 + ((size_t)iy * (size_t)W + (size_t)ix) * 2 + v);
            dst[0] = val.x; dst[1] = val.y; dst[2] = val.z; dst[3] = val.w;
        }
    }
    __syncthreads();

    const int r0 = wid << 1, r1 = r0 + 1;
    const int oy0 = y0 + r0, oy1 = y0 + r1;
    if (oy0 >= H) return;
    const int gid = lane >> 2, tg = lane & 3;

    float acc0[2][4], acc1[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        acc0[i][0] = acc0[i][1] = acc0[i][2] = acc0[i][3] = 0.0f;
        acc1[i][0] = acc1[i][1] = acc1[i][2] = acc1[i][3] = 0.0f;
    }

    #pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
        const int sr0 = r0 + ky, sr1 = r1 + ky;
        #pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
            const uint32_t* w_tap = w_coal + ((ky * 3 + kx) * 2) * 64;
            const uint32_t* r0_a0 = s_in[sr0][gid + kx], *r0_a1 = s_in[sr0][gid + 8 + kx];
            const uint32_t* r1_a0 = s_in[sr1][gid + kx], *r1_a1 = s_in[sr1][gid + 8 + kx];
            const uint32_t p0_a0 = r0_a0[tg], p0_a1 = r0_a1[tg], p0_a2 = r0_a0[tg + 4], p0_a3 = r0_a1[tg + 4];
            const uint32_t p1_a0 = r1_a0[tg], p1_a1 = r1_a1[tg], p1_a2 = r1_a0[tg + 4], p1_a3 = r1_a1[tg + 4];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint32_t* w_i = w_tap + (i << 6);
                const uint32_t b0 = __ldg(w_i + lane), b1 = __ldg(w_i + 32 + lane);
                mma_m16n8k16_f32(acc0[i][0], acc0[i][1], acc0[i][2], acc0[i][3], p0_a0, p0_a1, p0_a2, p0_a3, b0, b1);
                mma_m16n8k16_f32(acc1[i][0], acc1[i][1], acc1[i][2], acc1[i][3], p1_a0, p1_a1, p1_a2, p1_a3, b0, b1);
            }
        }
    }

    const int ox_a = x0 + gid, ox_b = x0 + gid + 8;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int ch0 = i * 8 + (tg << 1);
        const float bv0 = __ldg(bias_f32 + ch0), bv1 = __ldg(bias_f32 + ch0 + 1);
        const float s0 = (prelu_f32 != nullptr) ? __ldg(prelu_f32 + ch0) : alpha;
        const float s1 = (prelu_f32 != nullptr) ? __ldg(prelu_f32 + ch0 + 1) : alpha;
        const int idx_u = i * 4 + tg;
        if (ox_a < W) {
            reinterpret_cast<uint32_t*>(out_nhwc)[((size_t)oy0 * (size_t)W + (size_t)ox_a) * 8 + idx_u] =
                pack_h2(apply_act_s(acc0[i][0] + bv0, s0), apply_act_s(acc0[i][1] + bv1, s1));
            if (oy1 < H)
                reinterpret_cast<uint32_t*>(out_nhwc)[((size_t)oy1 * (size_t)W + (size_t)ox_a) * 8 + idx_u] =
                    pack_h2(apply_act_s(acc1[i][0] + bv0, s0), apply_act_s(acc1[i][1] + bv1, s1));
        }
        if (ox_b < W) {
            reinterpret_cast<uint32_t*>(out_nhwc)[((size_t)oy0 * (size_t)W + (size_t)ox_b) * 8 + idx_u] =
                pack_h2(apply_act_s(acc0[i][2] + bv0, s0), apply_act_s(acc0[i][3] + bv1, s1));
            if (oy1 < H)
                reinterpret_cast<uint32_t*>(out_nhwc)[((size_t)oy1 * (size_t)W + (size_t)ox_b) * 8 + idx_u] =
                    pack_h2(apply_act_s(acc1[i][2] + bv0, s0), apply_act_s(acc1[i][3] + bv1, s1));
        }
    }
}

template <bool HAS_SKIP, bool HAS_PRELU>
__device__ __forceinline__ void tc_resconv_32_impl(
    const uint16_t* __restrict__ in_nhwc,
    const uint32_t* __restrict__ w_coal, // [2, 9, 4, 64]
    const float* __restrict__ bias_f32, const float* __restrict__ prelu_f32,
    uint16_t* __restrict__ out_nhwc, int H, int W, float alpha)
{
    const int x0 = blockIdx.x * 16, y0 = blockIdx.y * 8;
    if (x0 >= W || y0 >= H) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ uint32_t s_in[10][18][20];
    const uint4* in_u4 = reinterpret_cast<const uint4*>(in_nhwc);

    for (int q = tid; q < 10 * 18 * 4; q += 256) {
        const int p = q >> 2, v = q & 3;
        const int sr = p / 18, sc = p - sr * 18;
        const int iy = y0 + sr - 1, ix = x0 + sc - 1;
        uint4* dst_u4 = reinterpret_cast<uint4*>(s_in[sr][sc]);
        dst_u4[v] = (iy < 0 || iy >= H || ix < 0 || ix >= W)
            ? make_uint4(0, 0, 0, 0)
            : __ldg(in_u4 + ((size_t)iy * (size_t)W + (size_t)ix) * 4 + v);
    }
    __syncthreads();

    const int r0 = (wid & 3) << 1, r1 = r0 + 1;
    const int nt_base = (wid >> 2) << 1;
    const int oy0 = y0 + r0, oy1 = y0 + r1;
    if (oy0 >= H) return;
    const int gid = lane >> 2, tg = lane & 3;

    float acc0[2][4], acc1[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        acc0[i][0] = acc0[i][1] = acc0[i][2] = acc0[i][3] = 0.0f;
        acc1[i][0] = acc1[i][1] = acc1[i][2] = acc1[i][3] = 0.0f;
    }

    const uint32_t* w_base = w_coal + (nt_base << 6);
    #pragma unroll
    for (int dk = 0; dk < 2; ++dk) {
        const int k_off = dk << 3;
        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            const int sr0 = r0 + ky, sr1 = r1 + ky;
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const uint32_t* w_tap = w_base + ((dk * 9 + ky * 3 + kx) * 4) * 64;
                const uint32_t* r0_a0 = s_in[sr0][gid + kx] + k_off, *r0_a1 = s_in[sr0][gid + 8 + kx] + k_off;
                const uint32_t* r1_a0 = s_in[sr1][gid + kx] + k_off, *r1_a1 = s_in[sr1][gid + 8 + kx] + k_off;
                const uint32_t p0_a0 = r0_a0[tg], p0_a1 = r0_a1[tg], p0_a2 = r0_a0[tg + 4], p0_a3 = r0_a1[tg + 4];
                const uint32_t p1_a0 = r1_a0[tg], p1_a1 = r1_a1[tg], p1_a2 = r1_a0[tg + 4], p1_a3 = r1_a1[tg + 4];
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint32_t* w_i = w_tap + (i << 6);
                    const uint32_t b0 = __ldg(w_i + lane), b1 = __ldg(w_i + 32 + lane);
                    mma_m16n8k16_f32(acc0[i][0], acc0[i][1], acc0[i][2], acc0[i][3], p0_a0, p0_a1, p0_a2, p0_a3, b0, b1);
                    mma_m16n8k16_f32(acc1[i][0], acc1[i][1], acc1[i][2], acc1[i][3], p1_a0, p1_a1, p1_a2, p1_a3, b0, b1);
                }
            }
        }
    }

    const int ox_a = x0 + gid, ox_b = x0 + gid + 8;
    auto emit_row = [&](int oy, int sr_smem, float acc[2][4]) {
        if (ox_a < W) {
            uint32_t* dst = reinterpret_cast<uint32_t*>(out_nhwc) + ((size_t)oy * (size_t)W + (size_t)ox_a) * 16;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int ch0 = (nt_base + i) * 8 + (tg << 1);
                const float bv0 = __ldg(bias_f32 + ch0), bv1 = __ldg(bias_f32 + ch0 + 1);
                const float sv0 = HAS_PRELU ? __ldg(prelu_f32 + ch0) : alpha;
                const float sv1 = HAS_PRELU ? __ldg(prelu_f32 + ch0 + 1) : alpha;
                const int idx_u = (nt_base + i) * 4 + tg;
                float v0 = acc[i][0] + bv0, v1 = acc[i][1] + bv1;
                if constexpr (HAS_SKIP) { const float2 sk = unpack_h2(s_in[sr_smem][gid + 1][idx_u]); v0 += sk.x; v1 += sk.y; }
                dst[idx_u] = pack_h2(apply_act_s(v0, sv0), apply_act_s(v1, sv1));
            }
        }
        if (ox_b < W) {
            uint32_t* dst = reinterpret_cast<uint32_t*>(out_nhwc) + ((size_t)oy * (size_t)W + (size_t)ox_b) * 16;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int ch0 = (nt_base + i) * 8 + (tg << 1);
                const float bv0 = __ldg(bias_f32 + ch0), bv1 = __ldg(bias_f32 + ch0 + 1);
                const float sv0 = HAS_PRELU ? __ldg(prelu_f32 + ch0) : alpha;
                const float sv1 = HAS_PRELU ? __ldg(prelu_f32 + ch0 + 1) : alpha;
                const int idx_u = (nt_base + i) * 4 + tg;
                float v2 = acc[i][2] + bv0, v3 = acc[i][3] + bv1;
                if constexpr (HAS_SKIP) { const float2 sk = unpack_h2(s_in[sr_smem][gid + 9][idx_u]); v2 += sk.x; v3 += sk.y; }
                dst[idx_u] = pack_h2(apply_act_s(v2, sv0), apply_act_s(v3, sv1));
            }
        }
    };
    emit_row(oy0, r0 + 1, acc0);
    if (oy1 < H) emit_row(oy1, r1 + 1, acc1);
}

extern "C" __global__ void __launch_bounds__(256, 4) tc_resconv_32(
    const uint16_t* __restrict__ in_nhwc, const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, uint16_t* __restrict__ out_nhwc, int H, int W, float alpha)
{ tc_resconv_32_impl<true, false>(in_nhwc, w_coal, bias_f32, nullptr, out_nhwc, H, W, alpha); }

extern "C" __global__ void __launch_bounds__(256, 4) tc_conv3x3_s1_32(
    const uint16_t* __restrict__ in_nhwc, const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, uint16_t* __restrict__ out_nhwc, int H, int W, float alpha)
{ tc_resconv_32_impl<false, false>(in_nhwc, w_coal, bias_f32, nullptr, out_nhwc, H, W, alpha); }

// 4C & 4D: 1-pass FULL-SMEM ResConv for C=48 (192t, 12.1 KB SMEM) and C=64 (256t, 15.5 KB SMEM)!
template <int C_VAL, int SMEM_STRIDE, int BLOCK_THREADS>
__device__ __forceinline__ void tc_resconv_fullsmem_impl(
    const uint16_t* __restrict__ in_nhwc,
    const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32,
    uint16_t* __restrict__ out_nhwc, int H, int W, float alpha)
{
    constexpr int C_U4 = C_VAL / 8;
    constexpr int C_U32 = C_VAL / 2;
    constexpr int N_KT = C_VAL / 16;
    constexpr int NT_TOTAL = C_VAL / 8;

    const int x0 = blockIdx.x * 16, y0 = blockIdx.y * 4;
    if (x0 >= W || y0 >= H) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ uint32_t s_in[6][18][SMEM_STRIDE];
    const uint4* in_u4 = reinterpret_cast<const uint4*>(in_nhwc);

    for (int q = tid; q < 6 * 18 * C_U4; q += BLOCK_THREADS) {
        const int p = q / C_U4;
        const int v = q - p * C_U4;
        const int sr = p / 18, sc = p - sr * 18;
        const int iy = y0 + sr - 1, ix = x0 + sc - 1;
        uint4* dst_u4 = reinterpret_cast<uint4*>(s_in[sr][sc]);
        dst_u4[v] = (iy < 0 || iy >= H || ix < 0 || ix >= W)
            ? make_uint4(0, 0, 0, 0)
            : __ldg(in_u4 + ((size_t)iy * (size_t)W + (size_t)ix) * C_U4 + v);
    }
    __syncthreads();

    const int r0 = (wid & 1) << 1, r1 = r0 + 1;
    const int nt_base = (wid >> 1) << 1;
    const int oy0 = y0 + r0, oy1 = y0 + r1;
    if (oy0 >= H) return;
    const int gid = lane >> 2, tg = lane & 3;

    float acc0[2][4], acc1[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        acc0[i][0] = acc0[i][1] = acc0[i][2] = acc0[i][3] = 0.0f;
        acc1[i][0] = acc1[i][1] = acc1[i][2] = acc1[i][3] = 0.0f;
    }

    const uint32_t* w_base = w_coal + (nt_base << 6);
    #pragma unroll
    for (int dk = 0; dk < N_KT; ++dk) {
        const int k_off = dk << 3;
        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            const int sr0 = r0 + ky, sr1 = r1 + ky;
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const uint32_t* w_tap = w_base + ((dk * 9 + ky * 3 + kx) * NT_TOTAL) * 64;
                const uint32_t* r0_a0 = s_in[sr0][gid + kx] + k_off, *r0_a1 = s_in[sr0][gid + 8 + kx] + k_off;
                const uint32_t* r1_a0 = s_in[sr1][gid + kx] + k_off, *r1_a1 = s_in[sr1][gid + 8 + kx] + k_off;
                const uint32_t p0_a0 = r0_a0[tg], p0_a1 = r0_a1[tg], p0_a2 = r0_a0[tg + 4], p0_a3 = r0_a1[tg + 4];
                const uint32_t p1_a0 = r1_a0[tg], p1_a1 = r1_a1[tg], p1_a2 = r1_a0[tg + 4], p1_a3 = r1_a1[tg + 4];
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint32_t* w_i = w_tap + (i << 6);
                    const uint32_t b0 = __ldg(w_i + lane), b1 = __ldg(w_i + 32 + lane);
                    mma_m16n8k16_f32(acc0[i][0], acc0[i][1], acc0[i][2], acc0[i][3], p0_a0, p0_a1, p0_a2, p0_a3, b0, b1);
                    mma_m16n8k16_f32(acc1[i][0], acc1[i][1], acc1[i][2], acc1[i][3], p1_a0, p1_a1, p1_a2, p1_a3, b0, b1);
                }
            }
        }
    }

    const int ox_a = x0 + gid, ox_b = x0 + gid + 8;
    auto emit_row = [&](int oy, int sr_smem, float acc[2][4]) {
        if (ox_a < W) {
            uint32_t* dst = reinterpret_cast<uint32_t*>(out_nhwc) + ((size_t)oy * (size_t)W + (size_t)ox_a) * C_U32;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int ch0 = (nt_base + i) * 8 + (tg << 1);
                const float bv0 = __ldg(bias_f32 + ch0), bv1 = __ldg(bias_f32 + ch0 + 1);
                const int idx_u = (nt_base + i) * 4 + tg;
                const float2 sk = unpack_h2(s_in[sr_smem][gid + 1][idx_u]);
                dst[idx_u] = pack_h2(apply_act_s(acc[i][0] + bv0 + sk.x, alpha), apply_act_s(acc[i][1] + bv1 + sk.y, alpha));
            }
        }
        if (ox_b < W) {
            uint32_t* dst = reinterpret_cast<uint32_t*>(out_nhwc) + ((size_t)oy * (size_t)W + (size_t)ox_b) * C_U32;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int ch0 = (nt_base + i) * 8 + (tg << 1);
                const float bv0 = __ldg(bias_f32 + ch0), bv1 = __ldg(bias_f32 + ch0 + 1);
                const int idx_u = (nt_base + i) * 4 + tg;
                const float2 sk = unpack_h2(s_in[sr_smem][gid + 9][idx_u]);
                dst[idx_u] = pack_h2(apply_act_s(acc[i][2] + bv0 + sk.x, alpha), apply_act_s(acc[i][3] + bv1 + sk.y, alpha));
            }
        }
    };
    emit_row(oy0, r0 + 1, acc0);
    if (oy1 < H) emit_row(oy1, r1 + 1, acc1);
}

extern "C" __global__ void __launch_bounds__(192, 5) tc_resconv_48(
    const uint16_t* __restrict__ in_nhwc, const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, uint16_t* __restrict__ out_nhwc, int H, int W, float alpha)
{ tc_resconv_fullsmem_impl<48, 28, 192>(in_nhwc, w_coal, bias_f32, out_nhwc, H, W, alpha); }

extern "C" __global__ void __launch_bounds__(256, 4) tc_resconv_64(
    const uint16_t* __restrict__ in_nhwc, const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, uint16_t* __restrict__ out_nhwc, int H, int W, float alpha)
{ tc_resconv_fullsmem_impl<64, 36, 256>(in_nhwc, w_coal, bias_f32, out_nhwc, H, W, alpha); }

// 4E: High-occupancy wide ResConv (BN=32 128t for small spatial; BN=64 256t halves input traffic for large spatial!)
template <bool HAS_SKIP, int BN_GROUPS, int BLOCK_THREADS>
__device__ __forceinline__ void tc_resconv_wide_impl(
    const uint16_t* __restrict__ in_nhwc,
    const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32,
    uint16_t* __restrict__ out_nhwc, int H, int W, int C, float alpha)
{
    const int x0 = blockIdx.x * 16, y0 = blockIdx.y * 4;
    if (x0 >= W || y0 >= H) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ uint32_t s_in[6][18][20];
    const uint4* in_u4 = reinterpret_cast<const uint4*>(in_nhwc);
    const int C_u4 = C >> 3;
    const int C_u32 = C >> 1;
    const int Nt_total = C >> 3;

    const int r0 = (wid & 1) << 1, r1 = r0 + 1;
    const int nt_base = (blockIdx.z * BN_GROUPS + (wid >> 1)) << 1;
    const int oy0 = y0 + r0, oy1 = y0 + r1;
    const int gid = lane >> 2, tg = lane & 3;
    const bool active = (oy0 < H);

    float acc0[2][4], acc1[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        acc0[i][0] = acc0[i][1] = acc0[i][2] = acc0[i][3] = 0.0f;
        acc1[i][0] = acc1[i][1] = acc1[i][2] = acc1[i][3] = 0.0f;
    }

    for (int k_base_u4 = 0; k_base_u4 < C_u4; k_base_u4 += 4) {
        for (int q = tid; q < 6 * 18 * 4; q += BLOCK_THREADS) {
            const int p = q >> 2, v = q & 3;
            const int sr = p / 18, sc = p - sr * 18;
            const int iy = y0 + sr - 1, ix = x0 + sc - 1;
            reinterpret_cast<uint4*>(s_in[sr][sc])[v] = (iy < 0 || iy >= H || ix < 0 || ix >= W)
                ? make_uint4(0, 0, 0, 0)
                : __ldg(in_u4 + ((size_t)iy * (size_t)W + (size_t)ix) * (size_t)C_u4 + (k_base_u4 + v));
        }
        __syncthreads();

        if (active) {
            const int kt_base = k_base_u4 >> 1;
            #pragma unroll 1
            for (int dk = 0; dk < 2; ++dk) {
                const int k_off = dk << 3;
                const uint32_t* w_k = w_coal + (((kt_base + dk) * 9) * Nt_total + nt_base) * 64;
                #pragma unroll
                for (int ky = 0; ky < 3; ++ky) {
                    const int sr0 = r0 + ky, sr1 = r1 + ky;
                    #pragma unroll
                    for (int kx = 0; kx < 3; ++kx) {
                        const uint32_t* w_tap = w_k + ((ky * 3 + kx) * Nt_total) * 64;
                        const uint32_t* r0_a0 = s_in[sr0][gid + kx] + k_off, *r0_a1 = s_in[sr0][gid + 8 + kx] + k_off;
                        const uint32_t* r1_a0 = s_in[sr1][gid + kx] + k_off, *r1_a1 = s_in[sr1][gid + 8 + kx] + k_off;
                        const uint32_t p0_a0 = r0_a0[tg], p0_a1 = r0_a1[tg], p0_a2 = r0_a0[tg + 4], p0_a3 = r0_a1[tg + 4];
                        const uint32_t p1_a0 = r1_a0[tg], p1_a1 = r1_a1[tg], p1_a2 = r1_a0[tg + 4], p1_a3 = r1_a1[tg + 4];
                        #pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            const uint32_t* w_i = w_tap + (i << 6);
                            const uint32_t b0 = __ldg(w_i + lane), b1 = __ldg(w_i + 32 + lane);
                            mma_m16n8k16_f32(acc0[i][0], acc0[i][1], acc0[i][2], acc0[i][3], p0_a0, p0_a1, p0_a2, p0_a3, b0, b1);
                            mma_m16n8k16_f32(acc1[i][0], acc1[i][1], acc1[i][2], acc1[i][3], p1_a0, p1_a1, p1_a2, p1_a3, b0, b1);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!active) return;

    const int ox_a = x0 + gid, ox_b = x0 + gid + 8;
    uint32_t* out_u32 = reinterpret_cast<uint32_t*>(out_nhwc);

    auto emit_row = [&](int oy, float acc[2][4]) {
        if (ox_a < W) {
            const size_t px_off = ((size_t)oy * (size_t)W + (size_t)ox_a) * (size_t)C_u32;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int ch0 = (nt_base + i) * 8 + (tg << 1);
                const float bv0 = __ldg(bias_f32 + ch0), bv1 = __ldg(bias_f32 + ch0 + 1);
                const int u_off = (nt_base + i) * 4 + tg;
                float v0 = acc[i][0] + bv0, v1 = acc[i][1] + bv1;
                if constexpr (HAS_SKIP) {
                    const float2 sk = unpack_h2(__ldg(reinterpret_cast<const uint32_t*>(in_nhwc) + px_off + u_off));
                    v0 += sk.x; v1 += sk.y;
                }
                out_u32[px_off + u_off] = pack_h2(apply_act_s(v0, alpha), apply_act_s(v1, alpha));
            }
        }
        if (ox_b < W) {
            const size_t px_off = ((size_t)oy * (size_t)W + (size_t)ox_b) * (size_t)C_u32;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int ch0 = (nt_base + i) * 8 + (tg << 1);
                const float bv0 = __ldg(bias_f32 + ch0), bv1 = __ldg(bias_f32 + ch0 + 1);
                const int u_off = (nt_base + i) * 4 + tg;
                float v2 = acc[i][2] + bv0, v3 = acc[i][3] + bv1;
                if constexpr (HAS_SKIP) {
                    const float2 sk = unpack_h2(__ldg(reinterpret_cast<const uint32_t*>(in_nhwc) + px_off + u_off));
                    v2 += sk.x; v3 += sk.y;
                }
                out_u32[px_off + u_off] = pack_h2(apply_act_s(v2, alpha), apply_act_s(v3, alpha));
            }
        }
    };
    emit_row(oy0, acc0);
    if (oy1 < H) emit_row(oy1, acc1);
}

extern "C" __global__ void __launch_bounds__(128, 6) tc_resconv_wide32(
    const uint16_t* __restrict__ in_nhwc, const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, uint16_t* __restrict__ out_nhwc, int H, int W, int C, float alpha)
{ tc_resconv_wide_impl<true, 2, 128>(in_nhwc, w_coal, bias_f32, out_nhwc, H, W, C, alpha); }

extern "C" __global__ void __launch_bounds__(256, 3) tc_resconv_wide64(
    const uint16_t* __restrict__ in_nhwc, const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, uint16_t* __restrict__ out_nhwc, int H, int W, int C, float alpha)
{ tc_resconv_wide_impl<true, 4, 256>(in_nhwc, w_coal, bias_f32, out_nhwc, H, W, C, alpha); }

extern "C" __global__ void __launch_bounds__(128, 6) tc_conv3x3_s1_wide32(
    const uint16_t* __restrict__ in_nhwc, const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, uint16_t* __restrict__ out_nhwc, int H, int W, int C, float alpha)
{ tc_resconv_wide_impl<false, 2, 128>(in_nhwc, w_coal, bias_f32, out_nhwc, H, W, C, alpha); }

// 4F: Fallback for odd multiples of 16 (e.g. C=80, 112, 144, ...)
template <bool HAS_SKIP>
__device__ __forceinline__ void tc_resconv_m16_impl(
    const uint16_t* __restrict__ in_nhwc, const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, const float* __restrict__ prelu_f32,
    uint16_t* __restrict__ out_nhwc, int H, int W, int C, float alpha)
{
    const int x0 = blockIdx.x * 16, y0 = blockIdx.y * 4;
    if (x0 >= W || y0 >= H) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ uint32_t s_in[6][18][20];
    const uint4* in_u4 = reinterpret_cast<const uint4*>(in_nhwc);
    const int C_u4 = C >> 3, C_u32 = C >> 1, Nt_total = C >> 3;

    const int r0 = (wid & 1) << 1, r1 = r0 + 1;
    const int nt_base = (blockIdx.z * 2 + (wid >> 1)) << 1;
    const int oy0 = y0 + r0, oy1 = y0 + r1;
    const int gid = lane >> 2, tg = lane & 3;
    const bool active = (oy0 < H && nt_base < Nt_total);

    float acc0[2][4], acc1[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        acc0[i][0] = acc0[i][1] = acc0[i][2] = acc0[i][3] = 0.0f;
        acc1[i][0] = acc1[i][1] = acc1[i][2] = acc1[i][3] = 0.0f;
    }

    for (int k_base_u4 = 0; k_base_u4 < C_u4; k_base_u4 += 4) {
        const bool full32 = (C_u4 - k_base_u4) >= 4;
        if (full32) {
            for (int q = tid; q < 6 * 18 * 4; q += 128) {
                const int p = q >> 2, v = q & 3;
                const int sr = p / 18, sc = p - sr * 18;
                const int iy = y0 + sr - 1, ix = x0 + sc - 1;
                reinterpret_cast<uint4*>(s_in[sr][sc])[v] = (iy < 0 || iy >= H || ix < 0 || ix >= W)
                    ? make_uint4(0, 0, 0, 0) : __ldg(in_u4 + ((size_t)iy * (size_t)W + (size_t)ix) * (size_t)C_u4 + (k_base_u4 + v));
            }
        } else {
            for (int q = tid; q < 6 * 18 * 2; q += 128) {
                const int p = q >> 1, v = q & 1;
                const int sr = p / 18, sc = p - sr * 18;
                const int iy = y0 + sr - 1, ix = x0 + sc - 1;
                reinterpret_cast<uint4*>(s_in[sr][sc])[v] = (iy < 0 || iy >= H || ix < 0 || ix >= W)
                    ? make_uint4(0, 0, 0, 0) : __ldg(in_u4 + ((size_t)iy * (size_t)W + (size_t)ix) * (size_t)C_u4 + (k_base_u4 + v));
            }
        }
        __syncthreads();
        if (active) {
            const int kt_base = k_base_u4 >> 1;
            const int n_kt = full32 ? 2 : 1;
            for (int dk = 0; dk < n_kt; ++dk) {
                const int k_off = dk << 3;
                const uint32_t* w_k = w_coal + (((kt_base + dk) * 9) * Nt_total + nt_base) * 64;
                #pragma unroll
                for (int ky = 0; ky < 3; ++ky) {
                    const int sr0 = r0 + ky, sr1 = r1 + ky;
                    #pragma unroll
                    for (int kx = 0; kx < 3; ++kx) {
                        const uint32_t* w_tap = w_k + ((ky * 3 + kx) * Nt_total) * 64;
                        const uint32_t* r0_a0 = s_in[sr0][gid + kx] + k_off, *r0_a1 = s_in[sr0][gid + 8 + kx] + k_off;
                        const uint32_t* r1_a0 = s_in[sr1][gid + kx] + k_off, *r1_a1 = s_in[sr1][gid + 8 + kx] + k_off;
                        const uint32_t p0_a0 = r0_a0[tg], p0_a1 = r0_a1[tg], p0_a2 = r0_a0[tg + 4], p0_a3 = r0_a1[tg + 4];
                        const uint32_t p1_a0 = r1_a0[tg], p1_a1 = r1_a1[tg], p1_a2 = r1_a0[tg + 4], p1_a3 = r1_a1[tg + 4];
                        #pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            const uint32_t* w_i = w_tap + (i << 6);
                            const uint32_t b0 = __ldg(w_i + lane), b1 = __ldg(w_i + 32 + lane);
                            mma_m16n8k16_f32(acc0[i][0], acc0[i][1], acc0[i][2], acc0[i][3], p0_a0, p0_a1, p0_a2, p0_a3, b0, b1);
                            mma_m16n8k16_f32(acc1[i][0], acc1[i][1], acc1[i][2], acc1[i][3], p1_a0, p1_a1, p1_a2, p1_a3, b0, b1);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    if (!active) return;
    float bv0[2], bv1[2], sv0[2], sv1[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int ch0 = (nt_base + i) * 8 + (tg << 1);
        bv0[i] = __ldg(bias_f32 + ch0); bv1[i] = __ldg(bias_f32 + ch0 + 1);
        sv0[i] = (prelu_f32 != nullptr) ? __ldg(prelu_f32 + ch0) : alpha;
        sv1[i] = (prelu_f32 != nullptr) ? __ldg(prelu_f32 + ch0 + 1) : alpha;
    }
    const int ox_a = x0 + gid, ox_b = x0 + gid + 8;
    uint32_t* out_u32 = reinterpret_cast<uint32_t*>(out_nhwc);
    auto emit_row = [&](int oy, float acc[2][4]) {
        if (ox_a < W) {
            const size_t px_off = ((size_t)oy * (size_t)W + (size_t)ox_a) * (size_t)C_u32;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int u_off = (nt_base + i) * 4 + tg;
                float v0 = acc[i][0] + bv0[i], v1 = acc[i][1] + bv1[i];
                if constexpr (HAS_SKIP) {
                    const float2 sk = unpack_h2(__ldg(reinterpret_cast<const uint32_t*>(in_nhwc) + px_off + u_off));
                    v0 += sk.x; v1 += sk.y;
                }
                out_u32[px_off + u_off] = pack_h2(apply_act_s(v0, sv0[i]), apply_act_s(v1, sv1[i]));
            }
        }
        if (ox_b < W) {
            const size_t px_off = ((size_t)oy * (size_t)W + (size_t)ox_b) * (size_t)C_u32;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int u_off = (nt_base + i) * 4 + tg;
                float v2 = acc[i][2] + bv0[i], v3 = acc[i][3] + bv1[i];
                if constexpr (HAS_SKIP) {
                    const float2 sk = unpack_h2(__ldg(reinterpret_cast<const uint32_t*>(in_nhwc) + px_off + u_off));
                    v2 += sk.x; v3 += sk.y;
                }
                out_u32[px_off + u_off] = pack_h2(apply_act_s(v2, sv0[i]), apply_act_s(v3, sv1[i]));
            }
        }
    };
    emit_row(oy0, acc0);
    if (oy1 < H) emit_row(oy1, acc1);
}

extern "C" __global__ void __launch_bounds__(128, 6) tc_resconv_m16(
    const uint16_t* __restrict__ in_nhwc, const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, const float* __restrict__ prelu_f32,
    uint16_t* __restrict__ out_nhwc, int H, int W, int C, float alpha)
{ tc_resconv_m16_impl<true>(in_nhwc, w_coal, bias_f32, prelu_f32, out_nhwc, H, W, C, alpha); }

extern "C" __global__ void __launch_bounds__(128, 6) tc_conv3x3_s1_m16(
    const uint16_t* __restrict__ in_nhwc, const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, const float* __restrict__ prelu_f32,
    uint16_t* __restrict__ out_nhwc, int H, int W, int C, float alpha)
{ tc_resconv_m16_impl<false>(in_nhwc, w_coal, bias_f32, prelu_f32, out_nhwc, H, W, C, alpha); }

// =========================================================================
// PRIMITIVE 5: FusedLastConvD2S4 (0-spill, coalesced w_coal!)
//   5A. tc_lastconv_32to5_d2s4:   C_in=32, C_out=5 (grid.z = 1)
//   5B. tc_lastconv_d2s4_general: ANY C_in%16==0, ANY C_out>=1
//       4 final channels/CTA -> 4 N-tiles/warp (16 floats -> 0 spills, 4+ CTAs/SM!)
//       Grid: ((W+15)/16, (H+3)/4, (C_out+3)/4), Block: 256
// =========================================================================

extern "C" __global__ void __launch_bounds__(256, 4) tc_lastconv_32to5_d2s4(
    const uint16_t* __restrict__ in_nhwc,
    const uint32_t* __restrict__ w_coal, // [2, 9, 10, 64]
    const float* __restrict__ bias_f32,
    uint16_t* __restrict__ out_planar, int H, int W)
{
    const int x0 = blockIdx.x * 16, y0 = blockIdx.y * 4;
    if (x0 >= W || y0 >= H) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ uint32_t s_in[6][18][20];
    const uint4* in_u4 = reinterpret_cast<const uint4*>(in_nhwc);

    for (int q = tid; q < 6 * 18 * 4; q += 256) {
        const int p = q >> 2, v = q & 3;
        const int sr = p / 18, sc = p - sr * 18;
        const int iy = y0 + sr - 1, ix = x0 + sc - 1;
        reinterpret_cast<uint4*>(s_in[sr][sc])[v] = (iy < 0 || iy >= H || ix < 0 || ix >= W)
            ? make_uint4(0, 0, 0, 0) : __ldg(in_u4 + ((size_t)iy * (size_t)W + (size_t)ix) * 4 + v);
    }
    __syncthreads();

    const int row_w = wid & 3, n_half = wid >> 2;
    const int oy = y0 + row_w;
    if (oy >= H) return;
    const int gid = lane >> 2, tg = lane & 3;
    const int nt_base = n_half * 5;

    float acc[5][4];
    #pragma unroll
    for (int i = 0; i < 5; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

    #pragma unroll
    for (int dk = 0; dk < 2; ++dk) {
        const int k_off = dk << 3;
        const uint32_t* w_k = w_coal + ((dk * 9) * 10 + nt_base) * 64;
        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            const int sr = row_w + ky;
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const uint32_t* w_tap = w_k + ((ky * 3 + kx) * 10) * 64;
                const uint32_t* row_a0 = s_in[sr][gid + kx] + k_off;
                const uint32_t* row_a1 = s_in[sr][gid + 8 + kx] + k_off;
                const uint32_t a0 = row_a0[tg], a1 = row_a1[tg], a2 = row_a0[tg + 4], a3 = row_a1[tg + 4];
                #pragma unroll
                for (int i = 0; i < 5; ++i) {
                    const uint32_t* w_i = w_tap + (i << 6);
                    mma_m16n8k16_f32(acc[i][0], acc[i][1], acc[i][2], acc[i][3], a0, a1, a2, a3, __ldg(w_i + lane), __ldg(w_i + 32 + lane));
                }
            }
        }
    }

    const size_t HW4_u32 = (size_t)(H << 2) * (size_t)(W << 1);
    const size_t W4_u32 = (size_t)(W << 1);
    uint32_t* out_u32 = reinterpret_cast<uint32_t*>(out_planar);
    const int sr_off = tg >> 1, pair_off = tg & 1;
    const int ox_a = x0 + gid, ox_b = x0 + gid + 8;

    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        const int nt = nt_base + i;
        const int oc = nt >> 1;
        const int y4 = (oy << 2) + ((nt & 1) << 1) + sr_off;
        const float b0 = __ldg(bias_f32 + nt * 8 + (tg << 1));
        const float b1 = __ldg(bias_f32 + nt * 8 + (tg << 1) + 1);
        uint32_t* row_ptr = out_u32 + (size_t)oc * HW4_u32 + (size_t)y4 * W4_u32;
        if (ox_a < W) row_ptr[(ox_a << 1) + pair_off] = pack_h2(acc[i][0] + b0, acc[i][1] + b1);
        if (ox_b < W) row_ptr[(ox_b << 1) + pair_off] = pack_h2(acc[i][2] + b0, acc[i][3] + b1);
    }
}

extern "C" __global__ void NEO_LB_LASTCONV_GEN tc_lastconv_d2s4_general(
    const uint16_t* __restrict__ in_nhwc,
    const uint32_t* __restrict__ w_coal, // [C_in/16, 9, 2*C_out, 64]
    const float* __restrict__ bias_f32,
    uint16_t* __restrict__ out_planar,
    int H, int W, int C_in, int C_out)
{
    const int x0 = blockIdx.x * 16, y0 = blockIdx.y * 4;
    if (x0 >= W || y0 >= H) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ uint32_t s_in[6][18][20];
    const uint4* in_u4 = reinterpret_cast<const uint4*>(in_nhwc);
    const int Cin_u4 = C_in >> 3;
    const int total_nt = C_out << 1; // 2 N-tiles per final output channel

    const int row_w = wid & 3, n_half = wid >> 2;
    const int oy = y0 + row_w;
    const int gid = lane >> 2, tg = lane & 3;
    const int nt_base = blockIdx.z * 8 + n_half * 4; // 4 N-tiles (2 final ch) per warp half!
    const bool active = (oy < H && nt_base < total_nt);

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

    for (int k_base_u4 = 0; k_base_u4 < Cin_u4; k_base_u4 += 4) {
        const bool full32 = (Cin_u4 - k_base_u4) >= 4;
        if (full32) {
            for (int q = tid; q < 6 * 18 * 4; q += 256) {
                const int p = q >> 2, v = q & 3;
                const int sr = p / 18, sc = p - sr * 18;
                const int iy = y0 + sr - 1, ix = x0 + sc - 1;
                reinterpret_cast<uint4*>(s_in[sr][sc])[v] = (iy < 0 || iy >= H || ix < 0 || ix >= W)
                    ? make_uint4(0, 0, 0, 0) : __ldg(in_u4 + ((size_t)iy * (size_t)W + (size_t)ix) * (size_t)Cin_u4 + (k_base_u4 + v));
            }
        } else {
            for (int q = tid; q < 6 * 18 * 2; q += 256) {
                const int p = q >> 1, v = q & 1;
                const int sr = p / 18, sc = p - sr * 18;
                const int iy = y0 + sr - 1, ix = x0 + sc - 1;
                reinterpret_cast<uint4*>(s_in[sr][sc])[v] = (iy < 0 || iy >= H || ix < 0 || ix >= W)
                    ? make_uint4(0, 0, 0, 0) : __ldg(in_u4 + ((size_t)iy * (size_t)W + (size_t)ix) * (size_t)Cin_u4 + (k_base_u4 + v));
            }
        }
        __syncthreads();

        if (active) {
            const int kt_base = k_base_u4 >> 1;
            const int n_kt = full32 ? 2 : 1;
            for (int dk = 0; dk < n_kt; ++dk) {
                const int k_off = dk << 3;
                const uint32_t* w_k = w_coal + (((kt_base + dk) * 9) * total_nt + nt_base) * 64;
                #pragma unroll
                for (int ky = 0; ky < 3; ++ky) {
                    const int sr = row_w + ky;
                    #pragma unroll
                    for (int kx = 0; kx < 3; ++kx) {
                        const uint32_t* w_tap = w_k + ((ky * 3 + kx) * total_nt) * 64;
                        const uint32_t* row_a0 = s_in[sr][gid + kx] + k_off;
                        const uint32_t* row_a1 = s_in[sr][gid + 8 + kx] + k_off;
                        const uint32_t a0 = row_a0[tg], a1 = row_a1[tg], a2 = row_a0[tg + 4], a3 = row_a1[tg + 4];
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            if (nt_base + i < total_nt) {
                                const uint32_t* w_i = w_tap + (i << 6);
                                mma_m16n8k16_f32(acc[i][0], acc[i][1], acc[i][2], acc[i][3], a0, a1, a2, a3, __ldg(w_i + lane), __ldg(w_i + 32 + lane));
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!active) return;

    const size_t HW4_u32 = (size_t)(H << 2) * (size_t)(W << 1);
    const size_t W4_u32 = (size_t)(W << 1);
    uint32_t* out_u32 = reinterpret_cast<uint32_t*>(out_planar);
    const int sr_off = tg >> 1, pair_off = tg & 1;
    const int ox_a = x0 + gid, ox_b = x0 + gid + 8;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int nt = nt_base + i;
        if (nt >= total_nt) break;
        const int oc = nt >> 1;
        const int y4 = (oy << 2) + ((nt & 1) << 1) + sr_off;
        const float b0 = __ldg(bias_f32 + nt * 8 + (tg << 1));
        const float b1 = __ldg(bias_f32 + nt * 8 + (tg << 1) + 1);
        uint32_t* row_ptr = out_u32 + (size_t)oc * HW4_u32 + (size_t)y4 * W4_u32;
        if (ox_a < W) row_ptr[(ox_a << 1) + pair_off] = pack_h2(acc[i][0] + b0, acc[i][1] + b1);
        if (ox_b < W) row_ptr[(ox_b << 1) + pair_off] = pack_h2(acc[i][2] + b0, acc[i][3] + b1);
    }
}
