// =========================================================================
// NeoRIFE Self-Contained Multi-Architecture CUDA Kernels
// Portable across sm_75 (Turing) .. sm_120 (Blackwell) + PTX.
//
// Design invariants:
//   * FP32 warp coordinates, FP16 intermediate storage, FP32 bilinear &
//     blend accumulation (eliminates slow-pan shimmering/flicker).
//   * Zero-allocation edge-clamped input padding (H_orig x W_orig -> H_pad x W_pad)
//     and cropped output writing (H_pad x W_pad -> H_orig x W_orig) fused
//     directly into IO / final-blend kernels for NCHW f32, NHWC f32, and RGB24 u8.
//   * Vectorized feature packing for c_enc = 4 (uint2), 8 (uint4), 16 (2x uint4),
//     plus generic planar fallback for arbitrary c_enc.
//   * Optional L2 streaming stores (st.global.cs.u16) for >36 MB block inputs.
//   * 1-thread parameter writer for race-free CUDA Graph execution.
//   * MIT License — NeoRIFE Contributors.
// =========================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

// -------------------------------------------------------------------------
// Low-level FP16 / FP32 / PTX helpers
// -------------------------------------------------------------------------

__device__ __forceinline__ uint16_t f32_to_f16_ptx(float v) {
    uint16_t h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
    return h;
}

__device__ __forceinline__ float f16_to_f32_ptx(uint16_t h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ uint32_t _rife_pack_h2(float a, float b) {
    __half2 h2 = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ float2 _rife_unpack_h2(uint32_t u) {
    __half2 h2 = *reinterpret_cast<const __half2*>(&u);
    return __half22float2(h2);
}

__device__ __forceinline__ void _rife_stcs_u16(uint16_t* p, uint16_t v) {
    asm volatile("st.global.cs.u16 [%0], %1;" :: "l"(p), "h"(v));
}

__device__ __forceinline__ void _rife_stcs_u4(uint4* p, const uint4& v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

template <bool STREAM_ST>
__device__ __forceinline__ void _rife_flush_warp_u4(
    const uint4* __restrict__ s_warp,
    uint4* __restrict__ out_u4,
    int y, int x_base, int Wt, int K_u4, int lane)
{
    __syncwarp();
    const int valid_px = min(32, Wt - x_base);
    const int total_u4 = valid_px * K_u4;
    uint4* dst_row = out_u4 + ((size_t)((uint32_t)y * (uint32_t)Wt + (uint32_t)x_base)) * (size_t)K_u4;
    for (int i = lane; i < total_u4; i += 32) {
        const uint4 v = s_warp[i];
        if constexpr (STREAM_ST) _rife_stcs_u4(dst_row + i, v);
        else dst_row[i] = v;
    }
}

__device__ __forceinline__ uint8_t _rife_f32_to_u8(float v) {
    // Round-to-nearest-even prevents -0.5 LSB luminance bias on interpolated frames.
    return (uint8_t)__float2int_rn(fminf(255.0f, fmaxf(0.0f, v * 255.0f)));
}

// -------------------------------------------------------------------------
// Dynamic parameter block for race-free CUDA Graph execution
// -------------------------------------------------------------------------

struct RifeSynthParams {
    uint64_t t_map_ptr;
    float t_val;
    int32_t ht_map;
    int32_t wt_map;
    int32_t _pad;
};

extern "C" __global__ void rife_set_synth_params(
    RifeSynthParams* __restrict__ dst,
    uint64_t t_map_ptr,
    float t_val,
    int ht_map,
    int wt_map)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        dst->t_map_ptr = t_map_ptr;
        dst->t_val = t_val;
        dst->ht_map = ht_map;
        dst->wt_map = wt_map;
        dst->_pad = 0;
    }
}

// -------------------------------------------------------------------------
// Bilinear tap & vectorized fetch helpers (FP32 coords & accumulation)
// -------------------------------------------------------------------------

struct _RifeTapU32 {
    uint32_t o00, o10, o01, o11;
    float w00, w10, w01, w11;
};

__device__ __forceinline__ _RifeTapU32 _rife_make_tap_u32_strided(
    int H_valid, int W_valid, int W_stride, float px, float py)
{
    px = fminf(fmaxf(px, 0.0f), (float)(W_valid - 1));
    py = fminf(fmaxf(py, 0.0f), (float)(H_valid - 1));
    const int x0 = (int)floorf(px);
    const int y0 = (int)floorf(py);
    const int x1 = min(x0 + 1, W_valid - 1);
    const int y1 = min(y0 + 1, H_valid - 1);
    const float wx = px - (float)x0;
    const float wy = py - (float)y0;
    _RifeTapU32 t;
    const uint32_t r0 = (uint32_t)y0 * (uint32_t)W_stride;
    const uint32_t r1 = (uint32_t)y1 * (uint32_t)W_stride;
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

__device__ __forceinline__ _RifeTapU32 _rife_make_tap_u32(int H, int W, float px, float py) {
    return _rife_make_tap_u32_strided(H, W, W, px, py);
}

__device__ __forceinline__ float _rife_fetch_f16_ldg(
    const uint16_t* __restrict__ p, const _RifeTapU32& t)
{
    return t.w00 * f16_to_f32_ptx(__ldg(p + t.o00))
         + t.w10 * f16_to_f32_ptx(__ldg(p + t.o10))
         + t.w01 * f16_to_f32_ptx(__ldg(p + t.o01))
         + t.w11 * f16_to_f32_ptx(__ldg(p + t.o11));
}

__device__ __forceinline__ float _rife_fetch_f32_ldg(
    const float* __restrict__ p, const _RifeTapU32& t)
{
    return t.w00 * __ldg(p + t.o00)
         + t.w10 * __ldg(p + t.o10)
         + t.w01 * __ldg(p + t.o01)
         + t.w11 * __ldg(p + t.o11);
}

__device__ __forceinline__ void _rife_fetch_u2_f16x3(
    const uint2* __restrict__ p, const _RifeTapU32& t, float out[3])
{
    const uint2 a = __ldg(p + t.o00);
    const uint2 b = __ldg(p + t.o10);
    const uint2 c = __ldg(p + t.o01);
    const uint2 d = __ldg(p + t.o11);
    const float2 a0 = _rife_unpack_h2(a.x);
    const float2 b0 = _rife_unpack_h2(b.x);
    const float2 c0 = _rife_unpack_h2(c.x);
    const float2 d0 = _rife_unpack_h2(d.x);
    out[0] = t.w00 * a0.x + t.w10 * b0.x + t.w01 * c0.x + t.w11 * d0.x;
    out[1] = t.w00 * a0.y + t.w10 * b0.y + t.w01 * c0.y + t.w11 * d0.y;
    out[2] = t.w00 * f16_to_f32_ptx((uint16_t)a.y)
           + t.w10 * f16_to_f32_ptx((uint16_t)b.y)
           + t.w01 * f16_to_f32_ptx((uint16_t)c.y)
           + t.w11 * f16_to_f32_ptx((uint16_t)d.y);
}

__device__ __forceinline__ void _rife_fetch_u2_f16x4(
    const uint2* __restrict__ p, const _RifeTapU32& t, float out[4])
{
    const uint2 a = __ldg(p + t.o00);
    const uint2 b = __ldg(p + t.o10);
    const uint2 c = __ldg(p + t.o01);
    const uint2 d = __ldg(p + t.o11);
    const float2 a0 = _rife_unpack_h2(a.x), a1 = _rife_unpack_h2(a.y);
    const float2 b0 = _rife_unpack_h2(b.x), b1 = _rife_unpack_h2(b.y);
    const float2 c0 = _rife_unpack_h2(c.x), c1 = _rife_unpack_h2(c.y);
    const float2 d0 = _rife_unpack_h2(d.x), d1 = _rife_unpack_h2(d.y);
    out[0] = t.w00 * a0.x + t.w10 * b0.x + t.w01 * c0.x + t.w11 * d0.x;
    out[1] = t.w00 * a0.y + t.w10 * b0.y + t.w01 * c0.y + t.w11 * d0.y;
    out[2] = t.w00 * a1.x + t.w10 * b1.x + t.w01 * c1.x + t.w11 * d1.x;
    out[3] = t.w00 * a1.y + t.w10 * b1.y + t.w01 * c1.y + t.w11 * d1.y;
}

__device__ __forceinline__ void _rife_fetch_u4_f16x8(
    const uint4* __restrict__ p, const _RifeTapU32& t, float out[8])
{
    const uint4 a = __ldg(p + t.o00);
    const uint4 b = __ldg(p + t.o10);
    const uint4 c = __ldg(p + t.o01);
    const uint4 d = __ldg(p + t.o11);
    const float2 a0 = _rife_unpack_h2(a.x), a1 = _rife_unpack_h2(a.y), a2 = _rife_unpack_h2(a.z), a3 = _rife_unpack_h2(a.w);
    const float2 b0 = _rife_unpack_h2(b.x), b1 = _rife_unpack_h2(b.y), b2 = _rife_unpack_h2(b.z), b3 = _rife_unpack_h2(b.w);
    const float2 c0 = _rife_unpack_h2(c.x), c1 = _rife_unpack_h2(c.y), c2 = _rife_unpack_h2(c.z), c3 = _rife_unpack_h2(c.w);
    const float2 d0 = _rife_unpack_h2(d.x), d1 = _rife_unpack_h2(d.y), d2 = _rife_unpack_h2(d.z), d3 = _rife_unpack_h2(d.w);
    out[0] = t.w00 * a0.x + t.w10 * b0.x + t.w01 * c0.x + t.w11 * d0.x;
    out[1] = t.w00 * a0.y + t.w10 * b0.y + t.w01 * c0.y + t.w11 * d0.y;
    out[2] = t.w00 * a1.x + t.w10 * b1.x + t.w01 * c1.x + t.w11 * d1.x;
    out[3] = t.w00 * a1.y + t.w10 * b1.y + t.w01 * c1.y + t.w11 * d1.y;
    out[4] = t.w00 * a2.x + t.w10 * b2.x + t.w01 * c2.x + t.w11 * d2.x;
    out[5] = t.w00 * a2.y + t.w10 * b2.y + t.w01 * c2.y + t.w11 * d2.y;
    out[6] = t.w00 * a3.x + t.w10 * b3.x + t.w01 * c3.x + t.w11 * d3.x;
    out[7] = t.w00 * a3.y + t.w10 * b3.y + t.w01 * c3.y + t.w11 * d3.y;
}

// Separable 3x3 tap computing the exact average of 4 bilinear samples at
// (px +/- 0.5, py +/- 0.5). Cancels encode.cnn3's stride-2 2x2 checkerboard
// phase when warping directly at coarse scales (Wt < W || Ht < H), matching
// full-res warp + align_corners=False bilinear downsampling.
struct _RifeTap3x3U32 {
    uint32_t x[3];
    uint32_t row[3];
    float wx[3];
    float wy[3];
};

__device__ __forceinline__ _RifeTap3x3U32 _rife_make_tap3x3_u32(int H, int W, float px, float py) {
    px = fminf(fmaxf(px, -0.5f), (float)W - 0.5f);
    py = fminf(fmaxf(py, -0.5f), (float)H - 0.5f);
    const float ux = px - 0.5f;
    const float uy = py - 0.5f;
    const int ix = (int)floorf(ux);
    const int iy = (int)floorf(uy);
    const float fx = ux - (float)ix;
    const float fy = uy - (float)iy;
    _RifeTap3x3U32 t;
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

__device__ __forceinline__ float _rife_fetch_f16_ldg_box2x2(
    const uint16_t* __restrict__ p, const _RifeTap3x3U32& t)
{
    float acc = 0.0f;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        const float row_v = t.wx[0] * f16_to_f32_ptx(__ldg(p + t.row[r] + t.x[0]))
                          + t.wx[1] * f16_to_f32_ptx(__ldg(p + t.row[r] + t.x[1]))
                          + t.wx[2] * f16_to_f32_ptx(__ldg(p + t.row[r] + t.x[2]));
        acc += t.wy[r] * row_v;
    }
    return acc;
}

__device__ __forceinline__ void _rife_fetch_u2_f16x4_box2x2(
    const uint2* __restrict__ p, const _RifeTap3x3U32& t, float out[4])
{
    out[0] = out[1] = out[2] = out[3] = 0.0f;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        const uint2 a = __ldg(p + t.row[r] + t.x[0]);
        const uint2 b = __ldg(p + t.row[r] + t.x[1]);
        const uint2 c = __ldg(p + t.row[r] + t.x[2]);
        const float2 a0 = _rife_unpack_h2(a.x), a1 = _rife_unpack_h2(a.y);
        const float2 b0 = _rife_unpack_h2(b.x), b1 = _rife_unpack_h2(b.y);
        const float2 c0 = _rife_unpack_h2(c.x), c1 = _rife_unpack_h2(c.y);
        const float wy = t.wy[r];
        out[0] += wy * (t.wx[0] * a0.x + t.wx[1] * b0.x + t.wx[2] * c0.x);
        out[1] += wy * (t.wx[0] * a0.y + t.wx[1] * b0.y + t.wx[2] * c0.y);
        out[2] += wy * (t.wx[0] * a1.x + t.wx[1] * b1.x + t.wx[2] * c1.x);
        out[3] += wy * (t.wx[0] * a1.y + t.wx[1] * b1.y + t.wx[2] * c1.y);
    }
}

__device__ __forceinline__ void _rife_fetch_u4_f16x8_box2x2(
    const uint4* __restrict__ p, const _RifeTap3x3U32& t, float out[8])
{
    #pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = 0.0f;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        const uint4 a = __ldg(p + t.row[r] + t.x[0]);
        const uint4 b = __ldg(p + t.row[r] + t.x[1]);
        const uint4 c = __ldg(p + t.row[r] + t.x[2]);
        const float2 a0 = _rife_unpack_h2(a.x), a1 = _rife_unpack_h2(a.y), a2 = _rife_unpack_h2(a.z), a3 = _rife_unpack_h2(a.w);
        const float2 b0 = _rife_unpack_h2(b.x), b1 = _rife_unpack_h2(b.y), b2 = _rife_unpack_h2(b.z), b3 = _rife_unpack_h2(b.w);
        const float2 c0 = _rife_unpack_h2(c.x), c1 = _rife_unpack_h2(c.y), c2 = _rife_unpack_h2(c.z), c3 = _rife_unpack_h2(c.w);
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

// -------------------------------------------------------------------------
// Format-generic pixel loaders with built-in edge-clamped padding
// FMT: 0 = NCHW float32 [3, H_orig, W_orig]
//      1 = NHWC float32 [H_orig, W_orig, 3]
//      2 = RGB24 uint8  [H_orig, W_orig, 3]
// -------------------------------------------------------------------------

template <int FMT>
__device__ __forceinline__ void _rife_load_rgb_clamped(
    const void* __restrict__ src,
    int x, int y, int H_orig, int W_orig,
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

template <int FMT, bool WRITE_PLANAR>
__device__ __forceinline__ void _rife_pad_to_f16_impl(
    const void* __restrict__ src,
    uint16_t* __restrict__ dst_planar,
    uint2* __restrict__ dst_rgba,
    int H_orig, int W_orig,
    int H_pad, int W_pad)
{
    const int x0 = (blockIdx.x * blockDim.x + threadIdx.x) << 1;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x0 >= W_pad || y >= H_pad) return;

    const uint32_t idx = (uint32_t)y * (uint32_t)W_pad + (uint32_t)x0;

    float r0, g0, b0;
    _rife_load_rgb_clamped<FMT>(src, x0, y, H_orig, W_orig, r0, g0, b0);

    if (x0 + 1 < W_pad) {
        float r1, g1, b1;
        _rife_load_rgb_clamped<FMT>(src, x0 + 1, y, H_orig, W_orig, r1, g1, b1);
        if constexpr (WRITE_PLANAR) {
            const uint32_t HWp = (uint32_t)H_pad * (uint32_t)W_pad;
            *reinterpret_cast<uint32_t*>(dst_planar + idx)            = _rife_pack_h2(r0, r1);
            *reinterpret_cast<uint32_t*>(dst_planar + HWp + idx)      = _rife_pack_h2(g0, g1);
            *reinterpret_cast<uint32_t*>(dst_planar + 2u * HWp + idx) = _rife_pack_h2(b0, b1);
        }
        uint4 o;
        o.x = _rife_pack_h2(r0, g0);
        o.y = _rife_pack_h2(b0, 0.0f);
        o.z = _rife_pack_h2(r1, g1);
        o.w = _rife_pack_h2(b1, 0.0f);
        *reinterpret_cast<uint4*>(dst_rgba + idx) = o;
    } else {
        const uint16_t hr = f32_to_f16_ptx(r0);
        const uint16_t hg = f32_to_f16_ptx(g0);
        const uint16_t hb = f32_to_f16_ptx(b0);
        if constexpr (WRITE_PLANAR) {
            const uint32_t HWp = (uint32_t)H_pad * (uint32_t)W_pad;
            dst_planar[idx] = hr;
            dst_planar[HWp + idx] = hg;
            dst_planar[2u * HWp + idx] = hb;
        }
        uint2 v;
        v.x = (uint32_t)hr | ((uint32_t)hg << 16);
        v.y = (uint32_t)hb;
        dst_rgba[idx] = v;
    }
}

template <int FMT>
__device__ __forceinline__ void _rife_pad_2x_triple_impl(
    const void* __restrict__ src,
    uint2* __restrict__ dst_full_rgba,
    uint16_t* __restrict__ dst_work,
    uint2* __restrict__ dst_work_rgba,
    int H_orig, int W_orig,
    int H_pad, int W_pad)
{
    const int hx = blockIdx.x * blockDim.x + threadIdx.x;
    const int hy = blockIdx.y * blockDim.y + threadIdx.y;
    const int hw = W_pad >> 1;
    const int hh = H_pad >> 1;
    if (hx >= hw || hy >= hh) return;

    const int x = hx << 1;
    const int y = hy << 1;
    float r00, g00, b00, r01, g01, b01, r10, g10, b10, r11, g11, b11;
    _rife_load_rgb_clamped<FMT>(src, x,     y,     H_orig, W_orig, r00, g00, b00);
    _rife_load_rgb_clamped<FMT>(src, x + 1, y,     H_orig, W_orig, r01, g01, b01);
    _rife_load_rgb_clamped<FMT>(src, x,     y + 1, H_orig, W_orig, r10, g10, b10);
    _rife_load_rgb_clamped<FMT>(src, x + 1, y + 1, H_orig, W_orig, r11, g11, b11);

    const uint32_t r0 = (uint32_t)y * (uint32_t)W_pad + (uint32_t)x;
    const uint32_t r1 = r0 + (uint32_t)W_pad;
    uint4 o0, o1;
    o0.x = _rife_pack_h2(r00, g00); o0.y = _rife_pack_h2(b00, 0.0f);
    o0.z = _rife_pack_h2(r01, g01); o0.w = _rife_pack_h2(b01, 0.0f);
    o1.x = _rife_pack_h2(r10, g10); o1.y = _rife_pack_h2(b10, 0.0f);
    o1.z = _rife_pack_h2(r11, g11); o1.w = _rife_pack_h2(b11, 0.0f);
    *reinterpret_cast<uint4*>(dst_full_rgba + r0) = o0;
    *reinterpret_cast<uint4*>(dst_full_rgba + r1) = o1;

    const uint32_t HWh = (uint32_t)hh * (uint32_t)hw;
    const uint32_t hidx = (uint32_t)hy * (uint32_t)hw + (uint32_t)hx;
    const uint16_t hr = f32_to_f16_ptx(0.25f * (r00 + r01 + r10 + r11));
    const uint16_t hg = f32_to_f16_ptx(0.25f * (g00 + g01 + g10 + g11));
    const uint16_t hb = f32_to_f16_ptx(0.25f * (b00 + b01 + b10 + b11));
    dst_work[hidx] = hr;
    dst_work[HWh + hidx] = hg;
    dst_work[2u * HWh + hidx] = hb;
    uint2 wv;
    wv.x = (uint32_t)hr | ((uint32_t)hg << 16);
    wv.y = (uint32_t)hb;
    dst_work_rgba[hidx] = wv;
}

// Fast-path dual output (planar FP16 + RGBX FP16) with edge-clamped padding
extern "C" __global__ void rife_nchw_f32_pad_to_dual_f16(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst_planar,
    uint2* __restrict__ dst_rgba,
    int H_orig, int W_orig, int H_pad, int W_pad)
{
    _rife_pad_to_f16_impl<0, true>(src, dst_planar, dst_rgba, H_orig, W_orig, H_pad, W_pad);
}

extern "C" __global__ void rife_nhwc_f32_pad_to_dual_f16(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst_planar,
    uint2* __restrict__ dst_rgba,
    int H_orig, int W_orig, int H_pad, int W_pad)
{
    _rife_pad_to_f16_impl<1, true>(src, dst_planar, dst_rgba, H_orig, W_orig, H_pad, W_pad);
}

extern "C" __global__ void rife_rgb24_u8_pad_to_dual_f16(
    const uint8_t* __restrict__ src,
    uint16_t* __restrict__ dst_planar,
    uint2* __restrict__ dst_rgba,
    int H_orig, int W_orig, int H_pad, int W_pad)
{
    _rife_pad_to_f16_impl<2, true>(src, dst_planar, dst_rgba, H_orig, W_orig, H_pad, W_pad);
}

// Scaled-path full RGBX output (followed by downsample_rgba_to_dual_f16)
extern "C" __global__ void rife_nchw_f32_pad_to_rgba_f16(
    const float* __restrict__ src,
    uint2* __restrict__ dst_rgba,
    int H_orig, int W_orig, int H_pad, int W_pad)
{
    _rife_pad_to_f16_impl<0, false>(src, nullptr, dst_rgba, H_orig, W_orig, H_pad, W_pad);
}

extern "C" __global__ void rife_nhwc_f32_pad_to_rgba_f16(
    const float* __restrict__ src,
    uint2* __restrict__ dst_rgba,
    int H_orig, int W_orig, int H_pad, int W_pad)
{
    _rife_pad_to_f16_impl<1, false>(src, nullptr, dst_rgba, H_orig, W_orig, H_pad, W_pad);
}

extern "C" __global__ void rife_rgb24_u8_pad_to_rgba_f16(
    const uint8_t* __restrict__ src,
    uint2* __restrict__ dst_rgba,
    int H_orig, int W_orig, int H_pad, int W_pad)
{
    _rife_pad_to_f16_impl<2, false>(src, nullptr, dst_rgba, H_orig, W_orig, H_pad, W_pad);
}

// Exact 2x triple fused kernels (4K s=0.5 single-pass read!)
extern "C" __global__ void rife_nchw_f32_pad_2x_triple_f16(
    const float* __restrict__ src,
    uint2* __restrict__ dst_full_rgba,
    uint16_t* __restrict__ dst_work,
    uint2* __restrict__ dst_work_rgba,
    int H_orig, int W_orig, int H_pad, int W_pad)
{
    _rife_pad_2x_triple_impl<0>(src, dst_full_rgba, dst_work, dst_work_rgba, H_orig, W_orig, H_pad, W_pad);
}

extern "C" __global__ void rife_nhwc_f32_pad_2x_triple_f16(
    const float* __restrict__ src,
    uint2* __restrict__ dst_full_rgba,
    uint16_t* __restrict__ dst_work,
    uint2* __restrict__ dst_work_rgba,
    int H_orig, int W_orig, int H_pad, int W_pad)
{
    _rife_pad_2x_triple_impl<1>(src, dst_full_rgba, dst_work, dst_work_rgba, H_orig, W_orig, H_pad, W_pad);
}

extern "C" __global__ void rife_rgb24_u8_pad_2x_triple_f16(
    const uint8_t* __restrict__ src,
    uint2* __restrict__ dst_full_rgba,
    uint16_t* __restrict__ dst_work,
    uint2* __restrict__ dst_work_rgba,
    int H_orig, int W_orig, int H_pad, int W_pad)
{
    _rife_pad_2x_triple_impl<2>(src, dst_full_rgba, dst_work, dst_work_rgba, H_orig, W_orig, H_pad, W_pad);
}

// General continuous-scale downsample from full RGBX FP16 -> work planar + work RGBX FP16
extern "C" __global__ void rife_downsample_rgba_to_dual_f16(
    const uint2* __restrict__ src_rgba,
    uint16_t* __restrict__ dst_planar,
    uint2* __restrict__ dst_rgba,
    int H_in, int W_in,
    int H_out, int W_out)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W_out || y >= H_out) return;
    const float sx = ((float)x + 0.5f) * ((float)W_in / (float)W_out) - 0.5f;
    const float sy = ((float)y + 0.5f) * ((float)H_in / (float)H_out) - 0.5f;
    const _RifeTapU32 tap = _rife_make_tap_u32(H_in, W_in, sx, sy);
    float rgb[3];
    _rife_fetch_u2_f16x3(src_rgba, tap, rgb);
    const uint32_t HWo = (uint32_t)H_out * (uint32_t)W_out;
    const uint32_t idx = (uint32_t)y * (uint32_t)W_out + (uint32_t)x;
    const uint16_t hr = f32_to_f16_ptx(rgb[0]);
    const uint16_t hg = f32_to_f16_ptx(rgb[1]);
    const uint16_t hb = f32_to_f16_ptx(rgb[2]);
    dst_planar[idx] = hr;
    dst_planar[HWo + idx] = hg;
    dst_planar[2u * HWo + idx] = hb;
    uint2 v;
    v.x = (uint32_t)hr | ((uint32_t)hg << 16);
    v.y = (uint32_t)hb;
    dst_rgba[idx] = v;
}

// -------------------------------------------------------------------------
// Pack planar TRT encode features into coalesced slabs (c_enc = 4, 8, 16)
// -------------------------------------------------------------------------

extern "C" __global__ void rife_pack_feat4_f16(
    const uint16_t* __restrict__ feat,
    uint2* __restrict__ out,
    int H, int W)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const uint32_t HW = (uint32_t)H * (uint32_t)W;
    const uint32_t idx = (uint32_t)y * (uint32_t)W + (uint32_t)x;
    uint2 v;
    v.x = (uint32_t)__ldg(feat + idx) | ((uint32_t)__ldg(feat + HW + idx) << 16);
    v.y = (uint32_t)__ldg(feat + 2u * HW + idx) | ((uint32_t)__ldg(feat + 3u * HW + idx) << 16);
    out[idx] = v;
}

extern "C" __global__ void rife_pack_feat8_f16(
    const uint16_t* __restrict__ feat,
    uint4* __restrict__ out,
    int H, int W)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const uint32_t HW = (uint32_t)H * (uint32_t)W;
    const uint32_t idx = (uint32_t)y * (uint32_t)W + (uint32_t)x;
    uint4 a;
    a.x = (uint32_t)__ldg(feat + 0u * HW + idx) | ((uint32_t)__ldg(feat + 1u * HW + idx) << 16);
    a.y = (uint32_t)__ldg(feat + 2u * HW + idx) | ((uint32_t)__ldg(feat + 3u * HW + idx) << 16);
    a.z = (uint32_t)__ldg(feat + 4u * HW + idx) | ((uint32_t)__ldg(feat + 5u * HW + idx) << 16);
    a.w = (uint32_t)__ldg(feat + 6u * HW + idx) | ((uint32_t)__ldg(feat + 7u * HW + idx) << 16);
    out[idx] = a;
}

extern "C" __global__ void rife_pack_feat16_f16(
    const uint16_t* __restrict__ feat,
    uint4* __restrict__ out_a,
    uint4* __restrict__ out_b,
    int H, int W)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const uint32_t HW = (uint32_t)H * (uint32_t)W;
    const uint32_t idx = (uint32_t)y * (uint32_t)W + (uint32_t)x;
    uint4 a, b;
    a.x = (uint32_t)__ldg(feat + 0u * HW + idx)  | ((uint32_t)__ldg(feat + 1u * HW + idx) << 16);
    a.y = (uint32_t)__ldg(feat + 2u * HW + idx)  | ((uint32_t)__ldg(feat + 3u * HW + idx) << 16);
    a.z = (uint32_t)__ldg(feat + 4u * HW + idx)  | ((uint32_t)__ldg(feat + 5u * HW + idx) << 16);
    a.w = (uint32_t)__ldg(feat + 6u * HW + idx)  | ((uint32_t)__ldg(feat + 7u * HW + idx) << 16);
    b.x = (uint32_t)__ldg(feat + 8u * HW + idx)  | ((uint32_t)__ldg(feat + 9u * HW + idx) << 16);
    b.y = (uint32_t)__ldg(feat + 10u * HW + idx) | ((uint32_t)__ldg(feat + 11u * HW + idx) << 16);
    b.z = (uint32_t)__ldg(feat + 12u * HW + idx) | ((uint32_t)__ldg(feat + 13u * HW + idx) << 16);
    b.w = (uint32_t)__ldg(feat + 14u * HW + idx) | ((uint32_t)__ldg(feat + 15u * HW + idx) << 16);
    out_a[idx] = a;
    out_b[idx] = b;
}

// -------------------------------------------------------------------------
// Timestep evaluator (scalar or optional per-pixel DRBA t_map)
// -------------------------------------------------------------------------

__device__ __forceinline__ float _rife_eval_t_param(
    const RifeSynthParams* __restrict__ params,
    int x, int y, int Ho, int Wo, uint32_t idx)
{
    const float* t_map = reinterpret_cast<const float*>(__ldg(&params->t_map_ptr));
    if (t_map != nullptr) {
        const int Ht_map = __ldg(&params->ht_map);
        const int Wt_map = __ldg(&params->wt_map);
        if (Ht_map > 0 && Wt_map > 0) {
            if (Ho == Ht_map && Wo == Wt_map) {
                return __ldg(t_map + idx);
            }
            const float tx = ((float)x + 0.5f) * ((float)Wt_map / (float)Wo) - 0.5f;
            const float ty = ((float)y + 0.5f) * ((float)Ht_map / (float)Ho) - 0.5f;
            return _rife_fetch_f32_ldg(t_map, _rife_make_tap_u32(Ht_map, Wt_map, tx, ty));
        }
    }
    return __ldg(&params->t_val);
}

// -------------------------------------------------------------------------
// Block 0 pack kernels (c_enc = 4, 8, 16, generic planar)
// -------------------------------------------------------------------------

extern "C" __global__ void rife_pack_b0_c4_vec_f16(
    const uint2* __restrict__ img0,
    const uint2* __restrict__ img1,
    const uint2* __restrict__ f0,
    const uint2* __restrict__ f1,
    const RifeSynthParams* __restrict__ params,
    uint16_t* __restrict__ out_buf,
    int H, int W, int Ho, int Wo)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= Wo || y >= Ho) return;

    const float sx = ((float)x + 0.5f) * ((float)W / (float)Wo) - 0.5f;
    const float sy = ((float)y + 0.5f) * ((float)H / (float)Ho) - 0.5f;
    const _RifeTapU32 tap = _rife_make_tap_u32(H, W, sx, sy);
    const uint32_t HWo = (uint32_t)Ho * (uint32_t)Wo;
    const uint32_t idx = (uint32_t)y * (uint32_t)Wo + (uint32_t)x;

    float i0[3], i1[3], g0[4], g1[4];
    _rife_fetch_u2_f16x3(img0, tap, i0);
    _rife_fetch_u2_f16x3(img1, tap, i1);
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        out_buf[(uint32_t)c * HWo + idx]       = f32_to_f16_ptx(i0[c]);
        out_buf[(uint32_t)(3 + c) * HWo + idx] = f32_to_f16_ptx(i1[c]);
    }
    _rife_fetch_u2_f16x4(f0, tap, g0);
    _rife_fetch_u2_f16x4(f1, tap, g1);
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        out_buf[(uint32_t)(6 + c) * HWo + idx]  = f32_to_f16_ptx(g0[c]);
        out_buf[(uint32_t)(10 + c) * HWo + idx] = f32_to_f16_ptx(g1[c]);
    }
    out_buf[14u * HWo + idx] = f32_to_f16_ptx(_rife_eval_t_param(params, x, y, Ho, Wo, idx));
}

extern "C" __global__ void rife_pack_b0_c8_vec_f16(
    const uint2* __restrict__ img0,
    const uint2* __restrict__ img1,
    const uint4* __restrict__ f0,
    const uint4* __restrict__ f1,
    const RifeSynthParams* __restrict__ params,
    uint16_t* __restrict__ out_buf,
    int H, int W, int Ho, int Wo)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= Wo || y >= Ho) return;

    const float sx = ((float)x + 0.5f) * ((float)W / (float)Wo) - 0.5f;
    const float sy = ((float)y + 0.5f) * ((float)H / (float)Ho) - 0.5f;
    const _RifeTapU32 tap = _rife_make_tap_u32(H, W, sx, sy);
    const uint32_t HWo = (uint32_t)Ho * (uint32_t)Wo;
    const uint32_t idx = (uint32_t)y * (uint32_t)Wo + (uint32_t)x;

    float i0[3], i1[3], g0[8], g1[8];
    _rife_fetch_u2_f16x3(img0, tap, i0);
    _rife_fetch_u2_f16x3(img1, tap, i1);
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        out_buf[(uint32_t)c * HWo + idx]       = f32_to_f16_ptx(i0[c]);
        out_buf[(uint32_t)(3 + c) * HWo + idx] = f32_to_f16_ptx(i1[c]);
    }
    _rife_fetch_u4_f16x8(f0, tap, g0);
    _rife_fetch_u4_f16x8(f1, tap, g1);
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        out_buf[(uint32_t)(6 + c) * HWo + idx]  = f32_to_f16_ptx(g0[c]);
        out_buf[(uint32_t)(14 + c) * HWo + idx] = f32_to_f16_ptx(g1[c]);
    }
    out_buf[22u * HWo + idx] = f32_to_f16_ptx(_rife_eval_t_param(params, x, y, Ho, Wo, idx));
}

extern "C" __global__ void rife_pack_b0_c16_vec_f16(
    const uint2* __restrict__ img0,
    const uint2* __restrict__ img1,
    const uint4* __restrict__ f0a,
    const uint4* __restrict__ f0b,
    const uint4* __restrict__ f1a,
    const uint4* __restrict__ f1b,
    const RifeSynthParams* __restrict__ params,
    uint16_t* __restrict__ out_buf,
    int H, int W, int Ho, int Wo)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= Wo || y >= Ho) return;

    const float sx = ((float)x + 0.5f) * ((float)W / (float)Wo) - 0.5f;
    const float sy = ((float)y + 0.5f) * ((float)H / (float)Ho) - 0.5f;
    const _RifeTapU32 tap = _rife_make_tap_u32(H, W, sx, sy);
    const uint32_t HWo = (uint32_t)Ho * (uint32_t)Wo;
    const uint32_t idx = (uint32_t)y * (uint32_t)Wo + (uint32_t)x;

    float i0[3], i1[3], g0[8], g1[8];
    _rife_fetch_u2_f16x3(img0, tap, i0);
    _rife_fetch_u2_f16x3(img1, tap, i1);
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        out_buf[(uint32_t)c * HWo + idx]       = f32_to_f16_ptx(i0[c]);
        out_buf[(uint32_t)(3 + c) * HWo + idx] = f32_to_f16_ptx(i1[c]);
    }
    _rife_fetch_u4_f16x8(f0a, tap, g0);
    _rife_fetch_u4_f16x8(f1a, tap, g1);
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        out_buf[(uint32_t)(6 + c) * HWo + idx]  = f32_to_f16_ptx(g0[c]);
        out_buf[(uint32_t)(22 + c) * HWo + idx] = f32_to_f16_ptx(g1[c]);
    }
    _rife_fetch_u4_f16x8(f0b, tap, g0);
    _rife_fetch_u4_f16x8(f1b, tap, g1);
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        out_buf[(uint32_t)(14 + c) * HWo + idx] = f32_to_f16_ptx(g0[c]);
        out_buf[(uint32_t)(30 + c) * HWo + idx] = f32_to_f16_ptx(g1[c]);
    }
    out_buf[38u * HWo + idx] = f32_to_f16_ptx(_rife_eval_t_param(params, x, y, Ho, Wo, idx));
}

extern "C" __global__ void rife_pack_b0_generic_f16(
    const uint2* __restrict__ img0,
    const uint2* __restrict__ img1,
    const uint16_t* __restrict__ f0,
    const uint16_t* __restrict__ f1,
    const RifeSynthParams* __restrict__ params,
    uint16_t* __restrict__ out_buf,
    int H, int W, int Ho, int Wo, int c_enc)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= Wo || y >= Ho) return;

    const float sx = ((float)x + 0.5f) * ((float)W / (float)Wo) - 0.5f;
    const float sy = ((float)y + 0.5f) * ((float)H / (float)Ho) - 0.5f;
    const _RifeTapU32 tap = _rife_make_tap_u32(H, W, sx, sy);
    const uint32_t HW = (uint32_t)H * (uint32_t)W;
    const uint32_t HWo = (uint32_t)Ho * (uint32_t)Wo;
    const uint32_t idx = (uint32_t)y * (uint32_t)Wo + (uint32_t)x;

    float i0[3], i1[3];
    _rife_fetch_u2_f16x3(img0, tap, i0);
    _rife_fetch_u2_f16x3(img1, tap, i1);
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        out_buf[(uint32_t)c * HWo + idx]       = f32_to_f16_ptx(i0[c]);
        out_buf[(uint32_t)(3 + c) * HWo + idx] = f32_to_f16_ptx(i1[c]);
    }
    for (int c = 0; c < c_enc; ++c) {
        out_buf[(uint32_t)(6 + c) * HWo + idx]         = f32_to_f16_ptx(_rife_fetch_f16_ldg(f0 + (uint32_t)c * HW, tap));
        out_buf[(uint32_t)(6 + c_enc + c) * HWo + idx] = f32_to_f16_ptx(_rife_fetch_f16_ldg(f1 + (uint32_t)c * HW, tap));
    }
    out_buf[(uint32_t)(6 + 2 * c_enc) * HWo + idx] = f32_to_f16_ptx(_rife_eval_t_param(params, x, y, Ho, Wo, idx));
}

// -------------------------------------------------------------------------
// Warp + pack kernels (c_enc = 4, 8, 16 with optional stcs, plus generic)
// -------------------------------------------------------------------------

template <bool STREAM_ST>
__device__ __forceinline__ void _rife_warp_pack_c4_vec_impl(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint2* __restrict__ f0,   const uint2* __restrict__ f1,
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_out,
    const RifeSynthParams* __restrict__ params,
    uint16_t* __restrict__ out_buf, uint16_t* __restrict__ flow_out,
    int H, int W, int Hb, int Wb, int Ht, int Wt,
    int c_feat, float df_scale, float flow_in_scale)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= Wt || y >= Ht) return;

    const uint32_t HWb = (uint32_t)Hb * (uint32_t)Wb;
    const uint32_t HWt = (uint32_t)Ht * (uint32_t)Wt;
    const uint32_t idx = (uint32_t)y * (uint32_t)Wt + (uint32_t)x;

    const float bx = ((float)x + 0.5f) * ((float)Wb / (float)Wt) - 0.5f;
    const float by = ((float)y + 0.5f) * ((float)Hb / (float)Ht) - 0.5f;
    const _RifeTapU32 btap = _rife_make_tap_u32(Hb, Wb, bx, by);

    float fl[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        float v = _rife_fetch_f16_ldg(b_out + (uint32_t)c * HWb, btap) * df_scale;
        if (flow_prev != nullptr) {
            v += _rife_fetch_f16_ldg(flow_prev + (uint32_t)c * HWb, btap);
        }
        fl[c] = v;
        if (flow_out != nullptr) {
            flow_out[(uint32_t)c * HWt + idx] = f32_to_f16_ptx(v);
        }
    }

    const float fx = (Wt == W) ? (float)x : (((float)x + 0.5f) * ((float)W / (float)Wt) - 0.5f);
    const float fy = (Ht == H) ? (float)y : (((float)y + 0.5f) * ((float)H / (float)Ht) - 0.5f);
    const _RifeTapU32 tap0 = _rife_make_tap_u32(H, W, fx + fl[0], fy + fl[1]);
    const _RifeTapU32 tap1 = _rife_make_tap_u32(H, W, fx + fl[2], fy + fl[3]);

    auto st = [&](uint32_t ch, float v) {
        const uint16_t h = f32_to_f16_ptx(v);
        uint16_t* p = out_buf + ch * HWt + idx;
        if constexpr (STREAM_ST) _rife_stcs_u16(p, h);
        else *p = h;
    };

    float i0[3], i1[3], g0[4], g1[4];
    _rife_fetch_u2_f16x3(img0, tap0, i0);
    _rife_fetch_u2_f16x3(img1, tap1, i1);
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        st((uint32_t)c, i0[c]);
        st((uint32_t)(3 + c), i1[c]);
    }
    if (Wt < W || Ht < H) {
        const _RifeTap3x3U32 ftap0 = _rife_make_tap3x3_u32(H, W, fx + fl[0], fy + fl[1]);
        const _RifeTap3x3U32 ftap1 = _rife_make_tap3x3_u32(H, W, fx + fl[2], fy + fl[3]);
        _rife_fetch_u2_f16x4_box2x2(f0, ftap0, g0);
        _rife_fetch_u2_f16x4_box2x2(f1, ftap1, g1);
    } else {
        _rife_fetch_u2_f16x4(f0, tap0, g0);
        _rife_fetch_u2_f16x4(f1, tap1, g1);
    }
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        st((uint32_t)(6 + c), g0[c]);
        st((uint32_t)(10 + c), g1[c]);
    }

    st(14u, _rife_eval_t_param(params, x, y, Ht, Wt, idx));
    const int n_mf = 1 + c_feat;
    for (int c = 0; c < n_mf; ++c) {
        st((uint32_t)(15 + c), _rife_fetch_f16_ldg(b_out + (uint32_t)(4 + c) * HWb, btap));
    }
    const uint32_t ch_fl = (uint32_t)(15 + n_mf);
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        st(ch_fl + (uint32_t)c, fl[c] * flow_in_scale);
    }
}

extern "C" __global__ void rife_warp_pack_c4_vec_f16(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint2* __restrict__ f0,   const uint2* __restrict__ f1,
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_out,
    const RifeSynthParams* __restrict__ params,
    uint16_t* __restrict__ out_buf, uint16_t* __restrict__ flow_out,
    int H, int W, int Hb, int Wb, int Ht, int Wt,
    int c_feat, float df_scale, float flow_in_scale)
{
    _rife_warp_pack_c4_vec_impl<false>(
        img0, img1, f0, f1, flow_prev, b_out, params, out_buf, flow_out,
        H, W, Hb, Wb, Ht, Wt, c_feat, df_scale, flow_in_scale);
}

extern "C" __global__ void rife_warp_pack_c4_vec_stcs_f16(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint2* __restrict__ f0,   const uint2* __restrict__ f1,
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_out,
    const RifeSynthParams* __restrict__ params,
    uint16_t* __restrict__ out_buf, uint16_t* __restrict__ flow_out,
    int H, int W, int Hb, int Wb, int Ht, int Wt,
    int c_feat, float df_scale, float flow_in_scale)
{
    _rife_warp_pack_c4_vec_impl<true>(
        img0, img1, f0, f1, flow_prev, b_out, params, out_buf, flow_out,
        H, W, Hb, Wb, Ht, Wt, c_feat, df_scale, flow_in_scale);
}

template <bool STREAM_ST>
__device__ __forceinline__ void _rife_warp_pack_c8_vec_impl(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint4* __restrict__ f0,   const uint4* __restrict__ f1,
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_out,
    const RifeSynthParams* __restrict__ params,
    uint16_t* __restrict__ out_buf, uint16_t* __restrict__ flow_out,
    int H, int W, int Hb, int Wb, int Ht, int Wt,
    int c_feat, float df_scale, float flow_in_scale)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= Wt || y >= Ht) return;

    const uint32_t HWb = (uint32_t)Hb * (uint32_t)Wb;
    const uint32_t HWt = (uint32_t)Ht * (uint32_t)Wt;
    const uint32_t idx = (uint32_t)y * (uint32_t)Wt + (uint32_t)x;

    const float bx = ((float)x + 0.5f) * ((float)Wb / (float)Wt) - 0.5f;
    const float by = ((float)y + 0.5f) * ((float)Hb / (float)Ht) - 0.5f;
    const _RifeTapU32 btap = _rife_make_tap_u32(Hb, Wb, bx, by);

    float fl[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        float v = _rife_fetch_f16_ldg(b_out + (uint32_t)c * HWb, btap) * df_scale;
        if (flow_prev != nullptr) {
            v += _rife_fetch_f16_ldg(flow_prev + (uint32_t)c * HWb, btap);
        }
        fl[c] = v;
        if (flow_out != nullptr) {
            flow_out[(uint32_t)c * HWt + idx] = f32_to_f16_ptx(v);
        }
    }

    const float fx = (Wt == W) ? (float)x : (((float)x + 0.5f) * ((float)W / (float)Wt) - 0.5f);
    const float fy = (Ht == H) ? (float)y : (((float)y + 0.5f) * ((float)H / (float)Ht) - 0.5f);
    const _RifeTapU32 tap0 = _rife_make_tap_u32(H, W, fx + fl[0], fy + fl[1]);
    const _RifeTapU32 tap1 = _rife_make_tap_u32(H, W, fx + fl[2], fy + fl[3]);

    auto st = [&](uint32_t ch, float v) {
        const uint16_t h = f32_to_f16_ptx(v);
        uint16_t* p = out_buf + ch * HWt + idx;
        if constexpr (STREAM_ST) _rife_stcs_u16(p, h);
        else *p = h;
    };

    float i0[3], i1[3], g0[8], g1[8];
    _rife_fetch_u2_f16x3(img0, tap0, i0);
    _rife_fetch_u2_f16x3(img1, tap1, i1);
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        st((uint32_t)c, i0[c]);
        st((uint32_t)(3 + c), i1[c]);
    }
    if (Wt < W || Ht < H) {
        const _RifeTap3x3U32 ftap0 = _rife_make_tap3x3_u32(H, W, fx + fl[0], fy + fl[1]);
        const _RifeTap3x3U32 ftap1 = _rife_make_tap3x3_u32(H, W, fx + fl[2], fy + fl[3]);
        _rife_fetch_u4_f16x8_box2x2(f0, ftap0, g0);
        _rife_fetch_u4_f16x8_box2x2(f1, ftap1, g1);
    } else {
        _rife_fetch_u4_f16x8(f0, tap0, g0);
        _rife_fetch_u4_f16x8(f1, tap1, g1);
    }
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        st((uint32_t)(6 + c), g0[c]);
        st((uint32_t)(14 + c), g1[c]);
    }

    st(22u, _rife_eval_t_param(params, x, y, Ht, Wt, idx));
    const int n_mf = 1 + c_feat;
    for (int c = 0; c < n_mf; ++c) {
        st((uint32_t)(23 + c), _rife_fetch_f16_ldg(b_out + (uint32_t)(4 + c) * HWb, btap));
    }
    const uint32_t ch_fl = (uint32_t)(23 + n_mf);
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        st(ch_fl + (uint32_t)c, fl[c] * flow_in_scale);
    }
}

extern "C" __global__ void rife_warp_pack_c8_vec_f16(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint4* __restrict__ f0,   const uint4* __restrict__ f1,
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_out,
    const RifeSynthParams* __restrict__ params,
    uint16_t* __restrict__ out_buf, uint16_t* __restrict__ flow_out,
    int H, int W, int Hb, int Wb, int Ht, int Wt,
    int c_feat, float df_scale, float flow_in_scale)
{
    _rife_warp_pack_c8_vec_impl<false>(
        img0, img1, f0, f1, flow_prev, b_out, params, out_buf, flow_out,
        H, W, Hb, Wb, Ht, Wt, c_feat, df_scale, flow_in_scale);
}

extern "C" __global__ void rife_warp_pack_c8_vec_stcs_f16(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint4* __restrict__ f0,   const uint4* __restrict__ f1,
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_out,
    const RifeSynthParams* __restrict__ params,
    uint16_t* __restrict__ out_buf, uint16_t* __restrict__ flow_out,
    int H, int W, int Hb, int Wb, int Ht, int Wt,
    int c_feat, float df_scale, float flow_in_scale)
{
    _rife_warp_pack_c8_vec_impl<true>(
        img0, img1, f0, f1, flow_prev, b_out, params, out_buf, flow_out,
        H, W, Hb, Wb, Ht, Wt, c_feat, df_scale, flow_in_scale);
}

template <bool STREAM_ST>
__device__ __forceinline__ void _rife_warp_pack_c16_vec_impl(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint4* __restrict__ f0a,  const uint4* __restrict__ f0b,
    const uint4* __restrict__ f1a,  const uint4* __restrict__ f1b,
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_out,
    const RifeSynthParams* __restrict__ params,
    uint16_t* __restrict__ out_buf, uint16_t* __restrict__ flow_out,
    int H, int W, int Hb, int Wb, int Ht, int Wt,
    int c_feat, float df_scale, float flow_in_scale)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= Wt || y >= Ht) return;

    const uint32_t HWb = (uint32_t)Hb * (uint32_t)Wb;
    const uint32_t HWt = (uint32_t)Ht * (uint32_t)Wt;
    const uint32_t idx = (uint32_t)y * (uint32_t)Wt + (uint32_t)x;

    const float bx = ((float)x + 0.5f) * ((float)Wb / (float)Wt) - 0.5f;
    const float by = ((float)y + 0.5f) * ((float)Hb / (float)Ht) - 0.5f;
    const _RifeTapU32 btap = _rife_make_tap_u32(Hb, Wb, bx, by);

    float fl[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        float v = _rife_fetch_f16_ldg(b_out + (uint32_t)c * HWb, btap) * df_scale;
        if (flow_prev != nullptr) {
            v += _rife_fetch_f16_ldg(flow_prev + (uint32_t)c * HWb, btap);
        }
        fl[c] = v;
        if (flow_out != nullptr) {
            flow_out[(uint32_t)c * HWt + idx] = f32_to_f16_ptx(v);
        }
    }

    const float fx = (Wt == W) ? (float)x : (((float)x + 0.5f) * ((float)W / (float)Wt) - 0.5f);
    const float fy = (Ht == H) ? (float)y : (((float)y + 0.5f) * ((float)H / (float)Ht) - 0.5f);
    const _RifeTapU32 tap0 = _rife_make_tap_u32(H, W, fx + fl[0], fy + fl[1]);
    const _RifeTapU32 tap1 = _rife_make_tap_u32(H, W, fx + fl[2], fy + fl[3]);

    auto st = [&](uint32_t ch, float v) {
        const uint16_t h = f32_to_f16_ptx(v);
        uint16_t* p = out_buf + ch * HWt + idx;
        if constexpr (STREAM_ST) _rife_stcs_u16(p, h);
        else *p = h;
    };

    float i0[3], i1[3], g0[8], g1[8];
    _rife_fetch_u2_f16x3(img0, tap0, i0);
    _rife_fetch_u2_f16x3(img1, tap1, i1);
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        st((uint32_t)c, i0[c]);
        st((uint32_t)(3 + c), i1[c]);
    }
    if (Wt < W || Ht < H) {
        const _RifeTap3x3U32 ftap0 = _rife_make_tap3x3_u32(H, W, fx + fl[0], fy + fl[1]);
        const _RifeTap3x3U32 ftap1 = _rife_make_tap3x3_u32(H, W, fx + fl[2], fy + fl[3]);
        _rife_fetch_u4_f16x8_box2x2(f0a, ftap0, g0);
        _rife_fetch_u4_f16x8_box2x2(f1a, ftap1, g1);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            st((uint32_t)(6 + c), g0[c]);
            st((uint32_t)(22 + c), g1[c]);
        }
        _rife_fetch_u4_f16x8_box2x2(f0b, ftap0, g0);
        _rife_fetch_u4_f16x8_box2x2(f1b, ftap1, g1);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            st((uint32_t)(14 + c), g0[c]);
            st((uint32_t)(30 + c), g1[c]);
        }
    } else {
        _rife_fetch_u4_f16x8(f0a, tap0, g0);
        _rife_fetch_u4_f16x8(f1a, tap1, g1);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            st((uint32_t)(6 + c), g0[c]);
            st((uint32_t)(22 + c), g1[c]);
        }
        _rife_fetch_u4_f16x8(f0b, tap0, g0);
        _rife_fetch_u4_f16x8(f1b, tap1, g1);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            st((uint32_t)(14 + c), g0[c]);
            st((uint32_t)(30 + c), g1[c]);
        }
    }

    st(38u, _rife_eval_t_param(params, x, y, Ht, Wt, idx));
    const int n_mf = 1 + c_feat;
    for (int c = 0; c < n_mf; ++c) {
        st((uint32_t)(39 + c), _rife_fetch_f16_ldg(b_out + (uint32_t)(4 + c) * HWb, btap));
    }
    const uint32_t ch_fl = (uint32_t)(39 + n_mf);
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        st(ch_fl + (uint32_t)c, fl[c] * flow_in_scale);
    }
}

extern "C" __global__ void rife_warp_pack_c16_vec_f16(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint4* __restrict__ f0a,  const uint4* __restrict__ f0b,
    const uint4* __restrict__ f1a,  const uint4* __restrict__ f1b,
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_out,
    const RifeSynthParams* __restrict__ params,
    uint16_t* __restrict__ out_buf, uint16_t* __restrict__ flow_out,
    int H, int W, int Hb, int Wb, int Ht, int Wt,
    int c_feat, float df_scale, float flow_in_scale)
{
    _rife_warp_pack_c16_vec_impl<false>(
        img0, img1, f0a, f0b, f1a, f1b, flow_prev, b_out, params, out_buf, flow_out,
        H, W, Hb, Wb, Ht, Wt, c_feat, df_scale, flow_in_scale);
}

extern "C" __global__ void rife_warp_pack_c16_vec_stcs_f16(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint4* __restrict__ f0a,  const uint4* __restrict__ f0b,
    const uint4* __restrict__ f1a,  const uint4* __restrict__ f1b,
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_out,
    const RifeSynthParams* __restrict__ params,
    uint16_t* __restrict__ out_buf, uint16_t* __restrict__ flow_out,
    int H, int W, int Hb, int Wb, int Ht, int Wt,
    int c_feat, float df_scale, float flow_in_scale)
{
    _rife_warp_pack_c16_vec_impl<true>(
        img0, img1, f0a, f0b, f1a, f1b, flow_prev, b_out, params, out_buf, flow_out,
        H, W, Hb, Wb, Ht, Wt, c_feat, df_scale, flow_in_scale);
}

extern "C" __global__ void rife_warp_pack_generic_f16(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint16_t* __restrict__ f0, const uint16_t* __restrict__ f1,
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_out,
    const RifeSynthParams* __restrict__ params,
    uint16_t* __restrict__ out_buf, uint16_t* __restrict__ flow_out,
    int H, int W, int Hb, int Wb, int Ht, int Wt,
    int c_enc, int c_feat, float df_scale, float flow_in_scale)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= Wt || y >= Ht) return;

    const uint32_t HW = (uint32_t)H * (uint32_t)W;
    const uint32_t HWb = (uint32_t)Hb * (uint32_t)Wb;
    const uint32_t HWt = (uint32_t)Ht * (uint32_t)Wt;
    const uint32_t idx = (uint32_t)y * (uint32_t)Wt + (uint32_t)x;

    const float bx = ((float)x + 0.5f) * ((float)Wb / (float)Wt) - 0.5f;
    const float by = ((float)y + 0.5f) * ((float)Hb / (float)Ht) - 0.5f;
    const _RifeTapU32 btap = _rife_make_tap_u32(Hb, Wb, bx, by);

    float fl[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        float v = _rife_fetch_f16_ldg(b_out + (uint32_t)c * HWb, btap) * df_scale;
        if (flow_prev != nullptr) {
            v += _rife_fetch_f16_ldg(flow_prev + (uint32_t)c * HWb, btap);
        }
        fl[c] = v;
        if (flow_out != nullptr) {
            flow_out[(uint32_t)c * HWt + idx] = f32_to_f16_ptx(v);
        }
    }

    const float fx = (Wt == W) ? (float)x : (((float)x + 0.5f) * ((float)W / (float)Wt) - 0.5f);
    const float fy = (Ht == H) ? (float)y : (((float)y + 0.5f) * ((float)H / (float)Ht) - 0.5f);
    const _RifeTapU32 tap0 = _rife_make_tap_u32(H, W, fx + fl[0], fy + fl[1]);
    const _RifeTapU32 tap1 = _rife_make_tap_u32(H, W, fx + fl[2], fy + fl[3]);

    float i0[3], i1[3];
    _rife_fetch_u2_f16x3(img0, tap0, i0);
    _rife_fetch_u2_f16x3(img1, tap1, i1);
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        out_buf[(uint32_t)c * HWt + idx]       = f32_to_f16_ptx(i0[c]);
        out_buf[(uint32_t)(3 + c) * HWt + idx] = f32_to_f16_ptx(i1[c]);
    }
    if (Wt < W || Ht < H) {
        const _RifeTap3x3U32 ftap0 = _rife_make_tap3x3_u32(H, W, fx + fl[0], fy + fl[1]);
        const _RifeTap3x3U32 ftap1 = _rife_make_tap3x3_u32(H, W, fx + fl[2], fy + fl[3]);
        for (int c = 0; c < c_enc; ++c) {
            out_buf[(uint32_t)(6 + c) * HWt + idx]         = f32_to_f16_ptx(_rife_fetch_f16_ldg_box2x2(f0 + (uint32_t)c * HW, ftap0));
            out_buf[(uint32_t)(6 + c_enc + c) * HWt + idx] = f32_to_f16_ptx(_rife_fetch_f16_ldg_box2x2(f1 + (uint32_t)c * HW, ftap1));
        }
    } else {
        for (int c = 0; c < c_enc; ++c) {
            out_buf[(uint32_t)(6 + c) * HWt + idx]         = f32_to_f16_ptx(_rife_fetch_f16_ldg(f0 + (uint32_t)c * HW, tap0));
            out_buf[(uint32_t)(6 + c_enc + c) * HWt + idx] = f32_to_f16_ptx(_rife_fetch_f16_ldg(f1 + (uint32_t)c * HW, tap1));
        }
    }
    const uint32_t ch_t = (uint32_t)(6 + 2 * c_enc);
    out_buf[ch_t * HWt + idx] = f32_to_f16_ptx(_rife_eval_t_param(params, x, y, Ht, Wt, idx));
    const int n_mf = 1 + c_feat;
    for (int c = 0; c < n_mf; ++c) {
        out_buf[(ch_t + 1u + (uint32_t)c) * HWt + idx] = f32_to_f16_ptx(_rife_fetch_f16_ldg(b_out + (uint32_t)(4 + c) * HWb, btap));
    }
    const uint32_t ch_fl = ch_t + 1u + (uint32_t)n_mf;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        out_buf[(ch_fl + (uint32_t)c) * HWt + idx] = f32_to_f16_ptx(fl[c] * flow_in_scale);
    }
}

// -------------------------------------------------------------------------
// NHWC (channel-last, padded to multiple of 8) warp-coalesced pack kernels
// Block dims: (32, 4) = 4 warps/block; each warp stages 32 pixels in SMEM
// and flushes 100% contiguous 16-byte uint4 (or streaming cs.v4) stores.
// -------------------------------------------------------------------------

extern "C" __global__ void rife_pack_b0_c4_nhwc_f16(
    const uint2* __restrict__ img0,
    const uint2* __restrict__ img1,
    const uint2* __restrict__ f0,
    const uint2* __restrict__ f1,
    const RifeSynthParams* __restrict__ params,
    uint16_t* __restrict__ out_buf,
    int H, int W, int Ho, int Wo)
{
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const int x_base = blockIdx.x * 32;
    const int y = blockIdx.y * 4 + wid;
    if (y >= Ho || x_base >= Wo) return;

    __shared__ uint4 smem[4][32 * 2];
    const int x = x_base + lane;
    if (x < Wo) {
        const float sx = ((float)x + 0.5f) * ((float)W / (float)Wo) - 0.5f;
        const float sy = ((float)y + 0.5f) * ((float)H / (float)Ho) - 0.5f;
        const _RifeTapU32 tap = _rife_make_tap_u32(H, W, sx, sy);
        const uint32_t idx = (uint32_t)y * (uint32_t)Wo + (uint32_t)x;

        float i0[3], i1[3], g0[4], g1[4];
        _rife_fetch_u2_f16x3(img0, tap, i0);
        _rife_fetch_u2_f16x3(img1, tap, i1);
        _rife_fetch_u2_f16x4(f0, tap, g0);
        _rife_fetch_u2_f16x4(f1, tap, g1);

        uint16_t* lp = reinterpret_cast<uint16_t*>(&smem[wid][lane * 2]);
        lp[0] = f32_to_f16_ptx(i0[0]); lp[1] = f32_to_f16_ptx(i0[1]); lp[2] = f32_to_f16_ptx(i0[2]);
        lp[3] = f32_to_f16_ptx(i1[0]); lp[4] = f32_to_f16_ptx(i1[1]); lp[5] = f32_to_f16_ptx(i1[2]);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            lp[6 + c]  = f32_to_f16_ptx(g0[c]);
            lp[10 + c] = f32_to_f16_ptx(g1[c]);
        }
        lp[14] = f32_to_f16_ptx(_rife_eval_t_param(params, x, y, Ho, Wo, idx));
        lp[15] = 0;
    }
    _rife_flush_warp_u4<false>(smem[wid], reinterpret_cast<uint4*>(out_buf), y, x_base, Wo, 2, lane);
}

extern "C" __global__ void rife_pack_b0_c8_nhwc_f16(
    const uint2* __restrict__ img0,
    const uint2* __restrict__ img1,
    const uint4* __restrict__ f0,
    const uint4* __restrict__ f1,
    const RifeSynthParams* __restrict__ params,
    uint16_t* __restrict__ out_buf,
    int H, int W, int Ho, int Wo)
{
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const int x_base = blockIdx.x * 32;
    const int y = blockIdx.y * 4 + wid;
    if (y >= Ho || x_base >= Wo) return;

    __shared__ uint4 smem[4][32 * 3];
    const int x = x_base + lane;
    if (x < Wo) {
        const float sx = ((float)x + 0.5f) * ((float)W / (float)Wo) - 0.5f;
        const float sy = ((float)y + 0.5f) * ((float)H / (float)Ho) - 0.5f;
        const _RifeTapU32 tap = _rife_make_tap_u32(H, W, sx, sy);
        const uint32_t idx = (uint32_t)y * (uint32_t)Wo + (uint32_t)x;

        float i0[3], i1[3], g0[8], g1[8];
        _rife_fetch_u2_f16x3(img0, tap, i0);
        _rife_fetch_u2_f16x3(img1, tap, i1);
        _rife_fetch_u4_f16x8(f0, tap, g0);
        _rife_fetch_u4_f16x8(f1, tap, g1);

        uint16_t* lp = reinterpret_cast<uint16_t*>(&smem[wid][lane * 3]);
        lp[0] = f32_to_f16_ptx(i0[0]); lp[1] = f32_to_f16_ptx(i0[1]); lp[2] = f32_to_f16_ptx(i0[2]);
        lp[3] = f32_to_f16_ptx(i1[0]); lp[4] = f32_to_f16_ptx(i1[1]); lp[5] = f32_to_f16_ptx(i1[2]);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            lp[6 + c]  = f32_to_f16_ptx(g0[c]);
            lp[14 + c] = f32_to_f16_ptx(g1[c]);
        }
        lp[22] = f32_to_f16_ptx(_rife_eval_t_param(params, x, y, Ho, Wo, idx));
        lp[23] = 0;
    }
    _rife_flush_warp_u4<false>(smem[wid], reinterpret_cast<uint4*>(out_buf), y, x_base, Wo, 3, lane);
}

extern "C" __global__ void rife_pack_b0_c16_nhwc_f16(
    const uint2* __restrict__ img0,
    const uint2* __restrict__ img1,
    const uint4* __restrict__ f0a,
    const uint4* __restrict__ f0b,
    const uint4* __restrict__ f1a,
    const uint4* __restrict__ f1b,
    const RifeSynthParams* __restrict__ params,
    uint16_t* __restrict__ out_buf,
    int H, int W, int Ho, int Wo)
{
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const int x_base = blockIdx.x * 32;
    const int y = blockIdx.y * 4 + wid;
    if (y >= Ho || x_base >= Wo) return;

    __shared__ uint4 smem[4][32 * 5];
    const int x = x_base + lane;
    if (x < Wo) {
        const float sx = ((float)x + 0.5f) * ((float)W / (float)Wo) - 0.5f;
        const float sy = ((float)y + 0.5f) * ((float)H / (float)Ho) - 0.5f;
        const _RifeTapU32 tap = _rife_make_tap_u32(H, W, sx, sy);
        const uint32_t idx = (uint32_t)y * (uint32_t)Wo + (uint32_t)x;

        float i0[3], i1[3], g0[8], g1[8];
        _rife_fetch_u2_f16x3(img0, tap, i0);
        _rife_fetch_u2_f16x3(img1, tap, i1);

        uint16_t* lp = reinterpret_cast<uint16_t*>(&smem[wid][lane * 5]);
        lp[0] = f32_to_f16_ptx(i0[0]); lp[1] = f32_to_f16_ptx(i0[1]); lp[2] = f32_to_f16_ptx(i0[2]);
        lp[3] = f32_to_f16_ptx(i1[0]); lp[4] = f32_to_f16_ptx(i1[1]); lp[5] = f32_to_f16_ptx(i1[2]);

        _rife_fetch_u4_f16x8(f0a, tap, g0);
        _rife_fetch_u4_f16x8(f1a, tap, g1);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            lp[6 + c]  = f32_to_f16_ptx(g0[c]);
            lp[22 + c] = f32_to_f16_ptx(g1[c]);
        }
        _rife_fetch_u4_f16x8(f0b, tap, g0);
        _rife_fetch_u4_f16x8(f1b, tap, g1);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            lp[14 + c] = f32_to_f16_ptx(g0[c]);
            lp[30 + c] = f32_to_f16_ptx(g1[c]);
        }
        lp[38] = f32_to_f16_ptx(_rife_eval_t_param(params, x, y, Ho, Wo, idx));
        lp[39] = 0;
    }
    _rife_flush_warp_u4<false>(smem[wid], reinterpret_cast<uint4*>(out_buf), y, x_base, Wo, 5, lane);
}

extern "C" __global__ void rife_pack_b0_generic_nhwc_f16(
    const uint2* __restrict__ img0,
    const uint2* __restrict__ img1,
    const uint16_t* __restrict__ f0,
    const uint16_t* __restrict__ f1,
    const RifeSynthParams* __restrict__ params,
    uint16_t* __restrict__ out_buf,
    int H, int W, int Ho, int Wo, int c_enc)
{
    const int x = blockIdx.x * 32 + threadIdx.x;
    const int y = blockIdx.y * 4 + threadIdx.y;
    if (x >= Wo || y >= Ho) return;

    const float sx = ((float)x + 0.5f) * ((float)W / (float)Wo) - 0.5f;
    const float sy = ((float)y + 0.5f) * ((float)H / (float)Ho) - 0.5f;
    const _RifeTapU32 tap = _rife_make_tap_u32(H, W, sx, sy);
    const uint32_t HW = (uint32_t)H * (uint32_t)W;
    const uint32_t idx = (uint32_t)y * (uint32_t)Wo + (uint32_t)x;
    const int c_in = 7 + 2 * c_enc;
    const int c_pad = ((c_in + 7) >> 3) << 3;
    uint16_t* dst = out_buf + (size_t)idx * (size_t)c_pad;

    float i0[3], i1[3];
    _rife_fetch_u2_f16x3(img0, tap, i0);
    _rife_fetch_u2_f16x3(img1, tap, i1);
    dst[0] = f32_to_f16_ptx(i0[0]); dst[1] = f32_to_f16_ptx(i0[1]); dst[2] = f32_to_f16_ptx(i0[2]);
    dst[3] = f32_to_f16_ptx(i1[0]); dst[4] = f32_to_f16_ptx(i1[1]); dst[5] = f32_to_f16_ptx(i1[2]);
    for (int c = 0; c < c_enc; ++c) {
        dst[6 + c]         = f32_to_f16_ptx(_rife_fetch_f16_ldg(f0 + (uint32_t)c * HW, tap));
        dst[6 + c_enc + c] = f32_to_f16_ptx(_rife_fetch_f16_ldg(f1 + (uint32_t)c * HW, tap));
    }
    dst[6 + 2 * c_enc] = f32_to_f16_ptx(_rife_eval_t_param(params, x, y, Ho, Wo, idx));
    for (int c = c_in; c < c_pad; ++c) {
        dst[c] = 0;
    }
}

template <bool STREAM_ST>
__device__ __forceinline__ void _rife_warp_pack_c4_nhwc_impl(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint2* __restrict__ f0,   const uint2* __restrict__ f1,
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_out,
    const RifeSynthParams* __restrict__ params,
    uint16_t* __restrict__ out_buf, uint16_t* __restrict__ flow_out,
    int H, int W, int Hb, int Wb, int Ht, int Wt,
    int c_feat, float df_scale, float flow_in_scale)
{
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const int x_base = blockIdx.x * 32;
    const int y = blockIdx.y * 4 + wid;
    if (y >= Ht || x_base >= Wt) return;

    __shared__ uint4 smem[4][32 * 4];
    const int c_in = 20 + c_feat;
    const int K_u4 = (c_in + 7) >> 3;
    const int c_pad = K_u4 << 3;
    const int x = x_base + lane;

    if (x < Wt) {
        const uint32_t HWb = (uint32_t)Hb * (uint32_t)Wb;
        const uint32_t HWt = (uint32_t)Ht * (uint32_t)Wt;
        const uint32_t idx = (uint32_t)y * (uint32_t)Wt + (uint32_t)x;

        const float bx = ((float)x + 0.5f) * ((float)Wb / (float)Wt) - 0.5f;
        const float by = ((float)y + 0.5f) * ((float)Hb / (float)Ht) - 0.5f;
        const _RifeTapU32 btap = _rife_make_tap_u32(Hb, Wb, bx, by);

        float fl[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float v = _rife_fetch_f16_ldg(b_out + (uint32_t)c * HWb, btap) * df_scale;
            if (flow_prev != nullptr) {
                v += _rife_fetch_f16_ldg(flow_prev + (uint32_t)c * HWb, btap);
            }
            fl[c] = v;
            if (flow_out != nullptr) {
                flow_out[(uint32_t)c * HWt + idx] = f32_to_f16_ptx(v);
            }
        }

        const float fx = (Wt == W) ? (float)x : (((float)x + 0.5f) * ((float)W / (float)Wt) - 0.5f);
        const float fy = (Ht == H) ? (float)y : (((float)y + 0.5f) * ((float)H / (float)Ht) - 0.5f);
        const _RifeTapU32 tap0 = _rife_make_tap_u32(H, W, fx + fl[0], fy + fl[1]);
        const _RifeTapU32 tap1 = _rife_make_tap_u32(H, W, fx + fl[2], fy + fl[3]);

        float i0[3], i1[3], g0[4], g1[4];
        _rife_fetch_u2_f16x3(img0, tap0, i0);
        _rife_fetch_u2_f16x3(img1, tap1, i1);
        if (Wt < W || Ht < H) {
            const _RifeTap3x3U32 ftap0 = _rife_make_tap3x3_u32(H, W, fx + fl[0], fy + fl[1]);
            const _RifeTap3x3U32 ftap1 = _rife_make_tap3x3_u32(H, W, fx + fl[2], fy + fl[3]);
            _rife_fetch_u2_f16x4_box2x2(f0, ftap0, g0);
            _rife_fetch_u2_f16x4_box2x2(f1, ftap1, g1);
        } else {
            _rife_fetch_u2_f16x4(f0, tap0, g0);
            _rife_fetch_u2_f16x4(f1, tap1, g1);
        }

        uint16_t* lp = reinterpret_cast<uint16_t*>(&smem[wid][lane * K_u4]);
        lp[0] = f32_to_f16_ptx(i0[0]); lp[1] = f32_to_f16_ptx(i0[1]); lp[2] = f32_to_f16_ptx(i0[2]);
        lp[3] = f32_to_f16_ptx(i1[0]); lp[4] = f32_to_f16_ptx(i1[1]); lp[5] = f32_to_f16_ptx(i1[2]);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            lp[6 + c]  = f32_to_f16_ptx(g0[c]);
            lp[10 + c] = f32_to_f16_ptx(g1[c]);
        }
        lp[14] = f32_to_f16_ptx(_rife_eval_t_param(params, x, y, Ht, Wt, idx));
        const int n_mf = 1 + c_feat;
        for (int c = 0; c < n_mf; ++c) {
            lp[15 + c] = f32_to_f16_ptx(_rife_fetch_f16_ldg(b_out + (uint32_t)(4 + c) * HWb, btap));
        }
        const int ch_fl = 15 + n_mf;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            lp[ch_fl + c] = f32_to_f16_ptx(fl[c] * flow_in_scale);
        }
        for (int c = c_in; c < c_pad; ++c) {
            lp[c] = 0;
        }
    }
    _rife_flush_warp_u4<STREAM_ST>(smem[wid], reinterpret_cast<uint4*>(out_buf), y, x_base, Wt, K_u4, lane);
}

extern "C" __global__ void rife_warp_pack_c4_nhwc_f16(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint2* __restrict__ f0,   const uint2* __restrict__ f1,
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_out,
    const RifeSynthParams* __restrict__ params,
    uint16_t* __restrict__ out_buf, uint16_t* __restrict__ flow_out,
    int H, int W, int Hb, int Wb, int Ht, int Wt,
    int c_feat, float df_scale, float flow_in_scale)
{
    _rife_warp_pack_c4_nhwc_impl<false>(
        img0, img1, f0, f1, flow_prev, b_out, params, out_buf, flow_out,
        H, W, Hb, Wb, Ht, Wt, c_feat, df_scale, flow_in_scale);
}

extern "C" __global__ void rife_warp_pack_c4_nhwc_stcs_f16(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint2* __restrict__ f0,   const uint2* __restrict__ f1,
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_out,
    const RifeSynthParams* __restrict__ params,
    uint16_t* __restrict__ out_buf, uint16_t* __restrict__ flow_out,
    int H, int W, int Hb, int Wb, int Ht, int Wt,
    int c_feat, float df_scale, float flow_in_scale)
{
    _rife_warp_pack_c4_nhwc_impl<true>(
        img0, img1, f0, f1, flow_prev, b_out, params, out_buf, flow_out,
        H, W, Hb, Wb, Ht, Wt, c_feat, df_scale, flow_in_scale);
}

template <bool STREAM_ST>
__device__ __forceinline__ void _rife_warp_pack_c8_nhwc_impl(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint4* __restrict__ f0,   const uint4* __restrict__ f1,
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_out,
    const RifeSynthParams* __restrict__ params,
    uint16_t* __restrict__ out_buf, uint16_t* __restrict__ flow_out,
    int H, int W, int Hb, int Wb, int Ht, int Wt,
    int c_feat, float df_scale, float flow_in_scale)
{
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const int x_base = blockIdx.x * 32;
    const int y = blockIdx.y * 4 + wid;
    if (y >= Ht || x_base >= Wt) return;

    __shared__ uint4 smem[4][32 * 5];
    const int c_in = 28 + c_feat;
    const int K_u4 = (c_in + 7) >> 3;
    const int c_pad = K_u4 << 3;
    const int x = x_base + lane;

    if (x < Wt) {
        const uint32_t HWb = (uint32_t)Hb * (uint32_t)Wb;
        const uint32_t HWt = (uint32_t)Ht * (uint32_t)Wt;
        const uint32_t idx = (uint32_t)y * (uint32_t)Wt + (uint32_t)x;

        const float bx = ((float)x + 0.5f) * ((float)Wb / (float)Wt) - 0.5f;
        const float by = ((float)y + 0.5f) * ((float)Hb / (float)Ht) - 0.5f;
        const _RifeTapU32 btap = _rife_make_tap_u32(Hb, Wb, bx, by);

        float fl[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float v = _rife_fetch_f16_ldg(b_out + (uint32_t)c * HWb, btap) * df_scale;
            if (flow_prev != nullptr) {
                v += _rife_fetch_f16_ldg(flow_prev + (uint32_t)c * HWb, btap);
            }
            fl[c] = v;
            if (flow_out != nullptr) {
                flow_out[(uint32_t)c * HWt + idx] = f32_to_f16_ptx(v);
            }
        }

        const float fx = (Wt == W) ? (float)x : (((float)x + 0.5f) * ((float)W / (float)Wt) - 0.5f);
        const float fy = (Ht == H) ? (float)y : (((float)y + 0.5f) * ((float)H / (float)Ht) - 0.5f);
        const _RifeTapU32 tap0 = _rife_make_tap_u32(H, W, fx + fl[0], fy + fl[1]);
        const _RifeTapU32 tap1 = _rife_make_tap_u32(H, W, fx + fl[2], fy + fl[3]);

        float i0[3], i1[3], g0[8], g1[8];
        _rife_fetch_u2_f16x3(img0, tap0, i0);
        _rife_fetch_u2_f16x3(img1, tap1, i1);
        if (Wt < W || Ht < H) {
            const _RifeTap3x3U32 ftap0 = _rife_make_tap3x3_u32(H, W, fx + fl[0], fy + fl[1]);
            const _RifeTap3x3U32 ftap1 = _rife_make_tap3x3_u32(H, W, fx + fl[2], fy + fl[3]);
            _rife_fetch_u4_f16x8_box2x2(f0, ftap0, g0);
            _rife_fetch_u4_f16x8_box2x2(f1, ftap1, g1);
        } else {
            _rife_fetch_u4_f16x8(f0, tap0, g0);
            _rife_fetch_u4_f16x8(f1, tap1, g1);
        }

        uint16_t* lp = reinterpret_cast<uint16_t*>(&smem[wid][lane * K_u4]);
        lp[0] = f32_to_f16_ptx(i0[0]); lp[1] = f32_to_f16_ptx(i0[1]); lp[2] = f32_to_f16_ptx(i0[2]);
        lp[3] = f32_to_f16_ptx(i1[0]); lp[4] = f32_to_f16_ptx(i1[1]); lp[5] = f32_to_f16_ptx(i1[2]);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            lp[6 + c]  = f32_to_f16_ptx(g0[c]);
            lp[14 + c] = f32_to_f16_ptx(g1[c]);
        }
        lp[22] = f32_to_f16_ptx(_rife_eval_t_param(params, x, y, Ht, Wt, idx));
        const int n_mf = 1 + c_feat;
        for (int c = 0; c < n_mf; ++c) {
            lp[23 + c] = f32_to_f16_ptx(_rife_fetch_f16_ldg(b_out + (uint32_t)(4 + c) * HWb, btap));
        }
        const int ch_fl = 23 + n_mf;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            lp[ch_fl + c] = f32_to_f16_ptx(fl[c] * flow_in_scale);
        }
        for (int c = c_in; c < c_pad; ++c) {
            lp[c] = 0;
        }
    }
    _rife_flush_warp_u4<STREAM_ST>(smem[wid], reinterpret_cast<uint4*>(out_buf), y, x_base, Wt, K_u4, lane);
}

extern "C" __global__ void rife_warp_pack_c8_nhwc_f16(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint4* __restrict__ f0,   const uint4* __restrict__ f1,
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_out,
    const RifeSynthParams* __restrict__ params,
    uint16_t* __restrict__ out_buf, uint16_t* __restrict__ flow_out,
    int H, int W, int Hb, int Wb, int Ht, int Wt,
    int c_feat, float df_scale, float flow_in_scale)
{
    _rife_warp_pack_c8_nhwc_impl<false>(
        img0, img1, f0, f1, flow_prev, b_out, params, out_buf, flow_out,
        H, W, Hb, Wb, Ht, Wt, c_feat, df_scale, flow_in_scale);
}

extern "C" __global__ void rife_warp_pack_c8_nhwc_stcs_f16(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint4* __restrict__ f0,   const uint4* __restrict__ f1,
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_out,
    const RifeSynthParams* __restrict__ params,
    uint16_t* __restrict__ out_buf, uint16_t* __restrict__ flow_out,
    int H, int W, int Hb, int Wb, int Ht, int Wt,
    int c_feat, float df_scale, float flow_in_scale)
{
    _rife_warp_pack_c8_nhwc_impl<true>(
        img0, img1, f0, f1, flow_prev, b_out, params, out_buf, flow_out,
        H, W, Hb, Wb, Ht, Wt, c_feat, df_scale, flow_in_scale);
}

template <bool STREAM_ST>
__device__ __forceinline__ void _rife_warp_pack_c16_nhwc_impl(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint4* __restrict__ f0a,  const uint4* __restrict__ f0b,
    const uint4* __restrict__ f1a,  const uint4* __restrict__ f1b,
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_out,
    const RifeSynthParams* __restrict__ params,
    uint16_t* __restrict__ out_buf, uint16_t* __restrict__ flow_out,
    int H, int W, int Hb, int Wb, int Ht, int Wt,
    int c_feat, float df_scale, float flow_in_scale)
{
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const int x_base = blockIdx.x * 32;
    const int y = blockIdx.y * 4 + wid;
    if (y >= Ht || x_base >= Wt) return;

    __shared__ uint4 smem[4][32 * 7];
    const int c_in = 44 + c_feat;
    const int K_u4 = (c_in + 7) >> 3;
    const int c_pad = K_u4 << 3;
    const int x = x_base + lane;

    if (x < Wt) {
        const uint32_t HWb = (uint32_t)Hb * (uint32_t)Wb;
        const uint32_t HWt = (uint32_t)Ht * (uint32_t)Wt;
        const uint32_t idx = (uint32_t)y * (uint32_t)Wt + (uint32_t)x;

        const float bx = ((float)x + 0.5f) * ((float)Wb / (float)Wt) - 0.5f;
        const float by = ((float)y + 0.5f) * ((float)Hb / (float)Ht) - 0.5f;
        const _RifeTapU32 btap = _rife_make_tap_u32(Hb, Wb, bx, by);

        float fl[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float v = _rife_fetch_f16_ldg(b_out + (uint32_t)c * HWb, btap) * df_scale;
            if (flow_prev != nullptr) {
                v += _rife_fetch_f16_ldg(flow_prev + (uint32_t)c * HWb, btap);
            }
            fl[c] = v;
            if (flow_out != nullptr) {
                flow_out[(uint32_t)c * HWt + idx] = f32_to_f16_ptx(v);
            }
        }

        const float fx = (Wt == W) ? (float)x : (((float)x + 0.5f) * ((float)W / (float)Wt) - 0.5f);
        const float fy = (Ht == H) ? (float)y : (((float)y + 0.5f) * ((float)H / (float)Ht) - 0.5f);
        const _RifeTapU32 tap0 = _rife_make_tap_u32(H, W, fx + fl[0], fy + fl[1]);
        const _RifeTapU32 tap1 = _rife_make_tap_u32(H, W, fx + fl[2], fy + fl[3]);

        uint16_t* lp = reinterpret_cast<uint16_t*>(&smem[wid][lane * K_u4]);

        float i0[3], i1[3], g0[8], g1[8];
        _rife_fetch_u2_f16x3(img0, tap0, i0);
        _rife_fetch_u2_f16x3(img1, tap1, i1);
        lp[0] = f32_to_f16_ptx(i0[0]); lp[1] = f32_to_f16_ptx(i0[1]); lp[2] = f32_to_f16_ptx(i0[2]);
        lp[3] = f32_to_f16_ptx(i1[0]); lp[4] = f32_to_f16_ptx(i1[1]); lp[5] = f32_to_f16_ptx(i1[2]);

        if (Wt < W || Ht < H) {
            const _RifeTap3x3U32 ftap0 = _rife_make_tap3x3_u32(H, W, fx + fl[0], fy + fl[1]);
            const _RifeTap3x3U32 ftap1 = _rife_make_tap3x3_u32(H, W, fx + fl[2], fy + fl[3]);
            _rife_fetch_u4_f16x8_box2x2(f0a, ftap0, g0);
            _rife_fetch_u4_f16x8_box2x2(f1a, ftap1, g1);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                lp[6 + c]  = f32_to_f16_ptx(g0[c]);
                lp[22 + c] = f32_to_f16_ptx(g1[c]);
            }
            _rife_fetch_u4_f16x8_box2x2(f0b, ftap0, g0);
            _rife_fetch_u4_f16x8_box2x2(f1b, ftap1, g1);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                lp[14 + c] = f32_to_f16_ptx(g0[c]);
                lp[30 + c] = f32_to_f16_ptx(g1[c]);
            }
        } else {
            _rife_fetch_u4_f16x8(f0a, tap0, g0);
            _rife_fetch_u4_f16x8(f1a, tap1, g1);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                lp[6 + c]  = f32_to_f16_ptx(g0[c]);
                lp[22 + c] = f32_to_f16_ptx(g1[c]);
            }
            _rife_fetch_u4_f16x8(f0b, tap0, g0);
            _rife_fetch_u4_f16x8(f1b, tap1, g1);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                lp[14 + c] = f32_to_f16_ptx(g0[c]);
                lp[30 + c] = f32_to_f16_ptx(g1[c]);
            }
        }

        lp[38] = f32_to_f16_ptx(_rife_eval_t_param(params, x, y, Ht, Wt, idx));
        const int n_mf = 1 + c_feat;
        for (int c = 0; c < n_mf; ++c) {
            lp[39 + c] = f32_to_f16_ptx(_rife_fetch_f16_ldg(b_out + (uint32_t)(4 + c) * HWb, btap));
        }
        const int ch_fl = 39 + n_mf;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            lp[ch_fl + c] = f32_to_f16_ptx(fl[c] * flow_in_scale);
        }
        for (int c = c_in; c < c_pad; ++c) {
            lp[c] = 0;
        }
    }
    _rife_flush_warp_u4<STREAM_ST>(smem[wid], reinterpret_cast<uint4*>(out_buf), y, x_base, Wt, K_u4, lane);
}

extern "C" __global__ void rife_warp_pack_c16_nhwc_f16(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint4* __restrict__ f0a,  const uint4* __restrict__ f0b,
    const uint4* __restrict__ f1a,  const uint4* __restrict__ f1b,
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_out,
    const RifeSynthParams* __restrict__ params,
    uint16_t* __restrict__ out_buf, uint16_t* __restrict__ flow_out,
    int H, int W, int Hb, int Wb, int Ht, int Wt,
    int c_feat, float df_scale, float flow_in_scale)
{
    _rife_warp_pack_c16_nhwc_impl<false>(
        img0, img1, f0a, f0b, f1a, f1b, flow_prev, b_out, params, out_buf, flow_out,
        H, W, Hb, Wb, Ht, Wt, c_feat, df_scale, flow_in_scale);
}

extern "C" __global__ void rife_warp_pack_c16_nhwc_stcs_f16(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint4* __restrict__ f0a,  const uint4* __restrict__ f0b,
    const uint4* __restrict__ f1a,  const uint4* __restrict__ f1b,
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_out,
    const RifeSynthParams* __restrict__ params,
    uint16_t* __restrict__ out_buf, uint16_t* __restrict__ flow_out,
    int H, int W, int Hb, int Wb, int Ht, int Wt,
    int c_feat, float df_scale, float flow_in_scale)
{
    _rife_warp_pack_c16_nhwc_impl<true>(
        img0, img1, f0a, f0b, f1a, f1b, flow_prev, b_out, params, out_buf, flow_out,
        H, W, Hb, Wb, Ht, Wt, c_feat, df_scale, flow_in_scale);
}

extern "C" __global__ void rife_warp_pack_generic_nhwc_f16(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint16_t* __restrict__ f0, const uint16_t* __restrict__ f1,
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_out,
    const RifeSynthParams* __restrict__ params,
    uint16_t* __restrict__ out_buf, uint16_t* __restrict__ flow_out,
    int H, int W, int Hb, int Wb, int Ht, int Wt,
    int c_enc, int c_feat, float df_scale, float flow_in_scale)
{
    const int x = blockIdx.x * 32 + threadIdx.x;
    const int y = blockIdx.y * 4 + threadIdx.y;
    if (x >= Wt || y >= Ht) return;

    const uint32_t HW = (uint32_t)H * (uint32_t)W;
    const uint32_t HWb = (uint32_t)Hb * (uint32_t)Wb;
    const uint32_t HWt = (uint32_t)Ht * (uint32_t)Wt;
    const uint32_t idx = (uint32_t)y * (uint32_t)Wt + (uint32_t)x;
    const int c_in = 12 + 2 * c_enc + c_feat;
    const int c_pad = ((c_in + 7) >> 3) << 3;
    uint16_t* dst = out_buf + (size_t)idx * (size_t)c_pad;

    const float bx = ((float)x + 0.5f) * ((float)Wb / (float)Wt) - 0.5f;
    const float by = ((float)y + 0.5f) * ((float)Hb / (float)Ht) - 0.5f;
    const _RifeTapU32 btap = _rife_make_tap_u32(Hb, Wb, bx, by);

    float fl[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        float v = _rife_fetch_f16_ldg(b_out + (uint32_t)c * HWb, btap) * df_scale;
        if (flow_prev != nullptr) {
            v += _rife_fetch_f16_ldg(flow_prev + (uint32_t)c * HWb, btap);
        }
        fl[c] = v;
        if (flow_out != nullptr) {
            flow_out[(uint32_t)c * HWt + idx] = f32_to_f16_ptx(v);
        }
    }

    const float fx = (Wt == W) ? (float)x : (((float)x + 0.5f) * ((float)W / (float)Wt) - 0.5f);
    const float fy = (Ht == H) ? (float)y : (((float)y + 0.5f) * ((float)H / (float)Ht) - 0.5f);
    const _RifeTapU32 tap0 = _rife_make_tap_u32(H, W, fx + fl[0], fy + fl[1]);
    const _RifeTapU32 tap1 = _rife_make_tap_u32(H, W, fx + fl[2], fy + fl[3]);

    float i0[3], i1[3];
    _rife_fetch_u2_f16x3(img0, tap0, i0);
    _rife_fetch_u2_f16x3(img1, tap1, i1);
    dst[0] = f32_to_f16_ptx(i0[0]); dst[1] = f32_to_f16_ptx(i0[1]); dst[2] = f32_to_f16_ptx(i0[2]);
    dst[3] = f32_to_f16_ptx(i1[0]); dst[4] = f32_to_f16_ptx(i1[1]); dst[5] = f32_to_f16_ptx(i1[2]);
    if (Wt < W || Ht < H) {
        const _RifeTap3x3U32 ftap0 = _rife_make_tap3x3_u32(H, W, fx + fl[0], fy + fl[1]);
        const _RifeTap3x3U32 ftap1 = _rife_make_tap3x3_u32(H, W, fx + fl[2], fy + fl[3]);
        for (int c = 0; c < c_enc; ++c) {
            dst[6 + c]         = f32_to_f16_ptx(_rife_fetch_f16_ldg_box2x2(f0 + (uint32_t)c * HW, ftap0));
            dst[6 + c_enc + c] = f32_to_f16_ptx(_rife_fetch_f16_ldg_box2x2(f1 + (uint32_t)c * HW, ftap1));
        }
    } else {
        for (int c = 0; c < c_enc; ++c) {
            dst[6 + c]         = f32_to_f16_ptx(_rife_fetch_f16_ldg(f0 + (uint32_t)c * HW, tap0));
            dst[6 + c_enc + c] = f32_to_f16_ptx(_rife_fetch_f16_ldg(f1 + (uint32_t)c * HW, tap1));
        }
    }
    const int ch_t = 6 + 2 * c_enc;
    dst[ch_t] = f32_to_f16_ptx(_rife_eval_t_param(params, x, y, Ht, Wt, idx));
    const int n_mf = 1 + c_feat;
    for (int c = 0; c < n_mf; ++c) {
        dst[ch_t + 1 + c] = f32_to_f16_ptx(_rife_fetch_f16_ldg(b_out + (uint32_t)(4 + c) * HWb, btap));
    }
    const int ch_fl = ch_t + 1 + n_mf;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        dst[ch_fl + c] = f32_to_f16_ptx(fl[c] * flow_in_scale);
    }
    for (int c = c_in; c < c_pad; ++c) {
        dst[c] = 0;
    }
}

// -------------------------------------------------------------------------
// Final warp + sigmoid blend with built-in cropping (H_pad x W_pad -> H_orig x W_orig)
// FMT: 0 = NCHW float32, 1 = NHWC float32, 2 = RGB24 uint8
// -------------------------------------------------------------------------

template <int FMT>
__device__ __forceinline__ void _rife_store_pixel(
    void* __restrict__ out_ptr,
    int x, int y, int H_orig, int W_orig,
    float r, float g, float b)
{
    const uint32_t oidx = (uint32_t)y * (uint32_t)W_orig + (uint32_t)x;
    if constexpr (FMT == 0) {
        float* p = static_cast<float*>(out_ptr);
        const uint32_t HWo = (uint32_t)H_orig * (uint32_t)W_orig;
        p[oidx]           = r;
        p[HWo + oidx]     = g;
        p[2u * HWo + oidx] = b;
    } else if constexpr (FMT == 1) {
        float* p = static_cast<float*>(out_ptr) + 3u * oidx;
        p[0] = r;
        p[1] = g;
        p[2] = b;
    } else {
        uint8_t* p = static_cast<uint8_t*>(out_ptr) + 3u * oidx;
        p[0] = _rife_f32_to_u8(r);
        p[1] = _rife_f32_to_u8(g);
        p[2] = _rife_f32_to_u8(b);
    }
}

template <int FMT>
__device__ __forceinline__ void _rife_final_warp_blend_impl(
    const uint2* __restrict__ img0,
    const uint2* __restrict__ img1,
    const uint16_t* __restrict__ flow_prev,
    const uint16_t* __restrict__ b_last_out,
    void* __restrict__ out_ptr,
    int H_orig, int W_orig,
    int H_pad, int W_pad,
    int Hf, int Wf,
    float flow_mul_x, float flow_mul_y)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W_orig || y >= H_orig) return;

    const uint32_t HWp = (uint32_t)H_pad * (uint32_t)W_pad;
    const uint32_t HWf = (uint32_t)Hf * (uint32_t)Wf;

    float f0x, f0y, f1x, f1y, logit;
    if (Hf == H_pad && Wf == W_pad) {
        const uint32_t pidx = (uint32_t)y * (uint32_t)W_pad + (uint32_t)x;
        f0x = (f16_to_f32_ptx(__ldg(flow_prev + 0u * HWp + pidx)) + f16_to_f32_ptx(__ldg(b_last_out + 0u * HWp + pidx))) * flow_mul_x;
        f0y = (f16_to_f32_ptx(__ldg(flow_prev + 1u * HWp + pidx)) + f16_to_f32_ptx(__ldg(b_last_out + 1u * HWp + pidx))) * flow_mul_y;
        f1x = (f16_to_f32_ptx(__ldg(flow_prev + 2u * HWp + pidx)) + f16_to_f32_ptx(__ldg(b_last_out + 2u * HWp + pidx))) * flow_mul_x;
        f1y = (f16_to_f32_ptx(__ldg(flow_prev + 3u * HWp + pidx)) + f16_to_f32_ptx(__ldg(b_last_out + 3u * HWp + pidx))) * flow_mul_y;
        logit = f16_to_f32_ptx(__ldg(b_last_out + 4u * HWp + pidx));
    } else {
        const float scx = (float)Wf / (float)W_pad;
        const float scy = (float)Hf / (float)H_pad;
        const _RifeTapU32 ftap = _rife_make_tap_u32(
            Hf, Wf, ((float)x + 0.5f) * scx - 0.5f, ((float)y + 0.5f) * scy - 0.5f);
        f0x = (_rife_fetch_f16_ldg(flow_prev + 0u * HWf, ftap) + _rife_fetch_f16_ldg(b_last_out + 0u * HWf, ftap)) * flow_mul_x;
        f0y = (_rife_fetch_f16_ldg(flow_prev + 1u * HWf, ftap) + _rife_fetch_f16_ldg(b_last_out + 1u * HWf, ftap)) * flow_mul_y;
        f1x = (_rife_fetch_f16_ldg(flow_prev + 2u * HWf, ftap) + _rife_fetch_f16_ldg(b_last_out + 2u * HWf, ftap)) * flow_mul_x;
        f1y = (_rife_fetch_f16_ldg(flow_prev + 3u * HWf, ftap) + _rife_fetch_f16_ldg(b_last_out + 3u * HWf, ftap)) * flow_mul_y;
        logit = _rife_fetch_f16_ldg(b_last_out + 4u * HWf, ftap);
    }

    const float m = 1.0f / (1.0f + __expf(-logit));
    const float inv_m = 1.0f - m;
    float v0[3], v1[3];
    _rife_fetch_u2_f16x3(img0, _rife_make_tap_u32_strided(H_orig, W_orig, W_pad, (float)x + f0x, (float)y + f0y), v0);
    _rife_fetch_u2_f16x3(img1, _rife_make_tap_u32_strided(H_orig, W_orig, W_pad, (float)x + f1x, (float)y + f1y), v1);
    _rife_store_pixel<FMT>(
        out_ptr, x, y, H_orig, W_orig,
        m * v0[0] + inv_m * v1[0],
        m * v0[1] + inv_m * v1[1],
        m * v0[2] + inv_m * v1[2]);
}

template <int FMT>
__device__ __forceinline__ void _rife_final_warp_blend_2x2_impl(
    const uint2* __restrict__ img0,
    const uint2* __restrict__ img1,
    const uint16_t* __restrict__ flow_prev,
    const uint16_t* __restrict__ b_last_out,
    void* __restrict__ out_ptr,
    int H_orig, int W_orig,
    int H_pad, int W_pad,
    int Hf, int Wf,
    float flow_mul_x, float flow_mul_y)
{
    const int hx = blockIdx.x * blockDim.x + threadIdx.x;
    const int hy = blockIdx.y * blockDim.y + threadIdx.y;
    if (hx >= Wf || hy >= Hf) return;

    const int x0 = hx << 1;
    const int y0 = hy << 1;
    if (x0 >= W_orig || y0 >= H_orig) return;

    const uint32_t HWf = (uint32_t)Hf * (uint32_t)Wf;
    const int xm = max(hx - 1, 0);
    const int xp = min(hx + 1, Wf - 1);
    const int ym = max(hy - 1, 0);
    const int yp = min(hy + 1, Hf - 1);
    const uint32_t ry0 = (uint32_t)ym * (uint32_t)Wf;
    const uint32_t ry1 = (uint32_t)hy * (uint32_t)Wf;
    const uint32_t ry2 = (uint32_t)yp * (uint32_t)Wf;

    auto fetch_3x3 = [&](const uint16_t* __restrict__ a, const uint16_t* __restrict__ b, float scale, float out[4]) {
        const float v00 = f16_to_f32_ptx(__ldg(a + ry0 + xm)) + (b ? f16_to_f32_ptx(__ldg(b + ry0 + xm)) : 0.0f);
        const float v01 = f16_to_f32_ptx(__ldg(a + ry0 + hx)) + (b ? f16_to_f32_ptx(__ldg(b + ry0 + hx)) : 0.0f);
        const float v02 = f16_to_f32_ptx(__ldg(a + ry0 + xp)) + (b ? f16_to_f32_ptx(__ldg(b + ry0 + xp)) : 0.0f);
        const float v10 = f16_to_f32_ptx(__ldg(a + ry1 + xm)) + (b ? f16_to_f32_ptx(__ldg(b + ry1 + xm)) : 0.0f);
        const float v11 = f16_to_f32_ptx(__ldg(a + ry1 + hx)) + (b ? f16_to_f32_ptx(__ldg(b + ry1 + hx)) : 0.0f);
        const float v12 = f16_to_f32_ptx(__ldg(a + ry1 + xp)) + (b ? f16_to_f32_ptx(__ldg(b + ry1 + xp)) : 0.0f);
        const float v20 = f16_to_f32_ptx(__ldg(a + ry2 + xm)) + (b ? f16_to_f32_ptx(__ldg(b + ry2 + xm)) : 0.0f);
        const float v21 = f16_to_f32_ptx(__ldg(a + ry2 + hx)) + (b ? f16_to_f32_ptx(__ldg(b + ry2 + hx)) : 0.0f);
        const float v22 = f16_to_f32_ptx(__ldg(a + ry2 + xp)) + (b ? f16_to_f32_ptx(__ldg(b + ry2 + xp)) : 0.0f);
        const float t0 = 0.25f * v00 + 0.75f * v10;
        const float t1 = 0.25f * v01 + 0.75f * v11;
        const float t2 = 0.25f * v02 + 0.75f * v12;
        const float b0 = 0.75f * v10 + 0.25f * v20;
        const float b1 = 0.75f * v11 + 0.25f * v21;
        const float b2 = 0.75f * v12 + 0.25f * v22;
        out[0] = (0.25f * t0 + 0.75f * t1) * scale;
        out[1] = (0.75f * t1 + 0.25f * t2) * scale;
        out[2] = (0.25f * b0 + 0.75f * b1) * scale;
        out[3] = (0.75f * b1 + 0.25f * b2) * scale;
    };

    float f0x[4], f0y[4], f1x[4], f1y[4], logit[4];
    fetch_3x3(flow_prev + 0u * HWf, b_last_out + 0u * HWf, flow_mul_x, f0x);
    fetch_3x3(flow_prev + 1u * HWf, b_last_out + 1u * HWf, flow_mul_y, f0y);
    fetch_3x3(flow_prev + 2u * HWf, b_last_out + 2u * HWf, flow_mul_x, f1x);
    fetch_3x3(flow_prev + 3u * HWf, b_last_out + 3u * HWf, flow_mul_y, f1y);
    fetch_3x3(b_last_out + 4u * HWf, nullptr, 1.0f, logit);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int x = x0 + (i & 1);
        const int y = y0 + (i >> 1);
        if (x >= W_orig || y >= H_orig) continue;
        const float m = 1.0f / (1.0f + __expf(-logit[i]));
        const float inv_m = 1.0f - m;
        float v0[3], v1[3];
        _rife_fetch_u2_f16x3(img0, _rife_make_tap_u32_strided(H_orig, W_orig, W_pad, (float)x + f0x[i], (float)y + f0y[i]), v0);
        _rife_fetch_u2_f16x3(img1, _rife_make_tap_u32_strided(H_orig, W_orig, W_pad, (float)x + f1x[i], (float)y + f1y[i]), v1);
        _rife_store_pixel<FMT>(
            out_ptr, x, y, H_orig, W_orig,
            m * v0[0] + inv_m * v1[0],
            m * v0[1] + inv_m * v1[1],
            m * v0[2] + inv_m * v1[2]);
    }
}

extern "C" __global__ void rife_final_warp_blend_nchw_f32(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_last_out,
    float* __restrict__ out_rgb,
    int H_orig, int W_orig, int H_pad, int W_pad, int Hf, int Wf,
    float flow_mul_x, float flow_mul_y)
{
    _rife_final_warp_blend_impl<0>(
        img0, img1, flow_prev, b_last_out, out_rgb,
        H_orig, W_orig, H_pad, W_pad, Hf, Wf, flow_mul_x, flow_mul_y);
}

extern "C" __global__ void rife_final_warp_blend_nhwc_f32(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_last_out,
    float* __restrict__ out_rgb,
    int H_orig, int W_orig, int H_pad, int W_pad, int Hf, int Wf,
    float flow_mul_x, float flow_mul_y)
{
    _rife_final_warp_blend_impl<1>(
        img0, img1, flow_prev, b_last_out, out_rgb,
        H_orig, W_orig, H_pad, W_pad, Hf, Wf, flow_mul_x, flow_mul_y);
}

extern "C" __global__ void rife_final_warp_blend_rgb24_u8(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_last_out,
    uint8_t* __restrict__ out_rgb,
    int H_orig, int W_orig, int H_pad, int W_pad, int Hf, int Wf,
    float flow_mul_x, float flow_mul_y)
{
    _rife_final_warp_blend_impl<2>(
        img0, img1, flow_prev, b_last_out, out_rgb,
        H_orig, W_orig, H_pad, W_pad, Hf, Wf, flow_mul_x, flow_mul_y);
}

extern "C" __global__ void rife_final_warp_blend_nchw_f32_2x2(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_last_out,
    float* __restrict__ out_rgb,
    int H_orig, int W_orig, int H_pad, int W_pad, int Hf, int Wf,
    float flow_mul_x, float flow_mul_y)
{
    _rife_final_warp_blend_2x2_impl<0>(
        img0, img1, flow_prev, b_last_out, out_rgb,
        H_orig, W_orig, H_pad, W_pad, Hf, Wf, flow_mul_x, flow_mul_y);
}

extern "C" __global__ void rife_final_warp_blend_nhwc_f32_2x2(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_last_out,
    float* __restrict__ out_rgb,
    int H_orig, int W_orig, int H_pad, int W_pad, int Hf, int Wf,
    float flow_mul_x, float flow_mul_y)
{
    _rife_final_warp_blend_2x2_impl<1>(
        img0, img1, flow_prev, b_last_out, out_rgb,
        H_orig, W_orig, H_pad, W_pad, Hf, Wf, flow_mul_x, flow_mul_y);
}

extern "C" __global__ void rife_final_warp_blend_rgb24_u8_2x2(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_last_out,
    uint8_t* __restrict__ out_rgb,
    int H_orig, int W_orig, int H_pad, int W_pad, int Hf, int Wf,
    float flow_mul_x, float flow_mul_y)
{
    _rife_final_warp_blend_2x2_impl<2>(
        img0, img1, flow_prev, b_last_out, out_rgb,
        H_orig, W_orig, H_pad, W_pad, Hf, Wf, flow_mul_x, flow_mul_y);
}

// -------------------------------------------------------------------------
// Zero-copy GPU L1 scene-cut diff helper over internal RGBX FP16 slabs
// out_acc[0]: sum of (|dR|+|dG|+|dB|)/3 * 1000.0 over sampled pixels
// out_acc[1]: number of sampled pixels
// -------------------------------------------------------------------------

extern "C" __global__ void rife_scene_l1_diff_rgba_f16(
    const uint2* __restrict__ a,
    const uint2* __restrict__ b,
    int H_orig, int W_orig, int W_pad,
    int step,
    unsigned long long* __restrict__ out_acc)
{
    const int sw = max(1, (W_orig + step - 1) / step);
    const int sh = max(1, (H_orig + step - 1) / step);
    const int total = sw * sh;
    const int tid = threadIdx.x;

    float local_sum = 0.0f;
    unsigned int local_cnt = 0;
    for (int i = blockIdx.x * blockDim.x + tid; i < total; i += gridDim.x * blockDim.x) {
        const int x = (i % sw) * step;
        const int y = (i / sw) * step;
        const uint32_t idx = (uint32_t)y * (uint32_t)W_pad + (uint32_t)x;
        const uint2 va = __ldg(a + idx);
        const uint2 vb = __ldg(b + idx);
        const float2 a0 = _rife_unpack_h2(va.x);
        const float2 b0 = _rife_unpack_h2(vb.x);
        const float ab = f16_to_f32_ptx((uint16_t)va.y);
        const float bb = f16_to_f32_ptx((uint16_t)vb.y);
        local_sum += (fabsf(a0.x - b0.x) + fabsf(a0.y - b0.y) + fabsf(ab - bb)) * (1.0f / 3.0f);
        local_cnt += 1u;
    }

    __shared__ float s_sum[256];
    __shared__ unsigned int s_cnt[256];
    s_sum[tid] = local_sum;
    s_cnt[tid] = local_cnt;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
            s_cnt[tid] += s_cnt[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0 && s_cnt[0] > 0) {
        atomicAdd(&out_acc[0], (unsigned long long)__float2ull_rn(s_sum[0] * 1000.0f));
        atomicAdd(&out_acc[1], (unsigned long long)s_cnt[0]);
    }
}

template <int FMT>
__device__ __forceinline__ void _rife_scene_l1_diff_raw_impl(
    const void* __restrict__ a,
    const void* __restrict__ b,
    int H_orig, int W_orig,
    int step,
    unsigned long long* __restrict__ out_acc)
{
    const int sw = max(1, (W_orig + step - 1) / step);
    const int sh = max(1, (H_orig + step - 1) / step);
    const int total = sw * sh;
    const int tid = threadIdx.x;

    float local_sum = 0.0f;
    unsigned int local_cnt = 0;
    for (int i = blockIdx.x * blockDim.x + tid; i < total; i += gridDim.x * blockDim.x) {
        const int x = (i % sw) * step;
        const int y = (i / sw) * step;
        float ra, ga, ba, rb, gb, bb;
        _rife_load_rgb_clamped<FMT>(a, x, y, H_orig, W_orig, ra, ga, ba);
        _rife_load_rgb_clamped<FMT>(b, x, y, H_orig, W_orig, rb, gb, bb);
        local_sum += (fabsf(ra - rb) + fabsf(ga - gb) + fabsf(ba - bb)) * (1.0f / 3.0f);
        local_cnt += 1u;
    }

    __shared__ float s_sum[256];
    __shared__ unsigned int s_cnt[256];
    s_sum[tid] = local_sum;
    s_cnt[tid] = local_cnt;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
            s_cnt[tid] += s_cnt[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0 && s_cnt[0] > 0) {
        atomicAdd(&out_acc[0], (unsigned long long)__float2ull_rn(s_sum[0] * 1000.0f));
        atomicAdd(&out_acc[1], (unsigned long long)s_cnt[0]);
    }
}

extern "C" __global__ void rife_scene_l1_diff_nchw_f32(
    const float* __restrict__ a, const float* __restrict__ b,
    int H_orig, int W_orig, int step, unsigned long long* __restrict__ out_acc)
{
    _rife_scene_l1_diff_raw_impl<0>(a, b, H_orig, W_orig, step, out_acc);
}

extern "C" __global__ void rife_scene_l1_diff_nhwc_f32(
    const float* __restrict__ a, const float* __restrict__ b,
    int H_orig, int W_orig, int step, unsigned long long* __restrict__ out_acc)
{
    _rife_scene_l1_diff_raw_impl<1>(a, b, H_orig, W_orig, step, out_acc);
}

extern "C" __global__ void rife_scene_l1_diff_rgb24_u8(
    const uint8_t* __restrict__ a, const uint8_t* __restrict__ b,
    int H_orig, int W_orig, int step, unsigned long long* __restrict__ out_acc)
{
    _rife_scene_l1_diff_raw_impl<2>(a, b, H_orig, W_orig, step, out_acc);
}
