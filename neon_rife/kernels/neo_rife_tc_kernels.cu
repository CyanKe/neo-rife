// =========================================================================
// NeoRIFE Universal Tensor Core Fused Kernels v5 (sm_75 .. sm_120 + compute_80 PTX)
//
// Hardware requirement:
//   * NVIDIA Turing Tensor-Core GPUs (sm_75: RTX 20 series, Quadro RTX,
//     Tesla T4 / T4G) via compile-time 2x mma.m16n8k8 + sync uint4 1-stage
//     compatibility shims, AND Ampere / Ada / Hopper / Blackwell GPUs
//     (sm_80 .. sm_120+: RTX 30/40/50, L4/L40S, A100, H100, RTX PRO 6000 G4,
//     B200 and newer) via native mma.m16n8k16 + 2-stage cp.async.ca pipelines.
//   * Non-Tensor-Core sm_75 GPUs (GTX 16 series, MX450/550, T400/T600/T1000/T2000)
//     and pre-Turing GPUs (< sm_75) automatically fall back to CudaTrtBackend.
//
// Universal Roofline v5 Architecture:
//   * L1+L2 cached cp.async.ca + 2-stage double-buffered software pipelining
//     (cp.async.wait_group<1>) on sm_80+ (auto-downgraded to 1-stage sync uint4
//     on Turing sm_75 to fit 64 KB/SM SMEM) + 2D spatial L2 CTA swizzling +
//     host-configured SMEM carveout.
//   * Pareto candidate families (wide32 4x16, wide64 4x16, wide48/64 8x16,
//     Split-K wide32, Conv3x3_s2 32ch/64ch, low-register FusedWarpConv0 box)
//     selected automatically by the zero-compile ~50 ms Micro-Autotuner.
//   * Default mixed-precision mode ("fp16", sm_75 TC & sm_80+):
//       - 2x Tensor Core throughput on GeForce RTX 20/30/40/50 & T4/L4/L40S
//         (and 0.5x accumulator registers across all supported GPUs) via
//         mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 (2x m16n8k8 on
//         sm_75) + ldmatrix.x4.
//       - 100% FP32 warp coordinates, bilinear weights, optical-flow accumulation,
//         epilogues (bias + skip + LeakyReLU/PReLU), Split-K reductions, and
//         final warp + blend (verified 692.5B MMAs, 0 NaN/Inf, >=164x headroom).
//   * Optional strict FP32-accumulate mode ("fp32" / NEO_RIFE_ACC_MODE=fp32):
//       - Uses mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 (2x m16n8k8 on
//         sm_75) for all convolutions.
//
// Dynamically adapts to ANY RIFE v4.x architecture (4.7 .. 4.26_heavy & future
// same-family weights) and ANY (H, W) resolution with zero runtime compilation.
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    // Turing sm_75 shim: decompose m16n8k16 into 2x native m16n8k8 (identical register layout).
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a2), "r"(a3), "r"(b1));
#else
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1));
#endif
}

// Turing sm_75 (2x m16n8k8) & Ampere+ sm_80+ (native m16n8k16):
// FP16-accumulate MMA delivers 2x Tensor Core throughput on GeForce RTX 20/30/40/50
// and Tesla T4 / Ada L4/L40S, and halves accumulator register usage across all GPUs.
__device__ __forceinline__ void mma_m16n8k16_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3}, {%4}, {%0, %1};"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3}, {%4}, {%0, %1};"
        : "+r"(d0), "+r"(d1)
        : "r"(a2), "r"(a3), "r"(b1));
#else
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, "
        "{%2, %3, %4, %5}, "
        "{%6, %7}, "
        "{%0, %1};"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    const void* smem_ptr)
{
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
        : "r"(addr));
}

__device__ __forceinline__ void cp_async_16_zfill(
    void* smem_ptr, const void* gmem_ptr, bool valid)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    *reinterpret_cast<uint4*>(smem_ptr) = valid
        ? __ldg(reinterpret_cast<const uint4*>(gmem_ptr))
        : make_uint4(0u, 0u, 0u, 0u);
#else
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_bytes = valid ? 16 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;"
        :: "r"(addr), "l"(gmem_ptr), "r"(src_bytes));
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void cp_async_wait_all() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\ncp.async.wait_all;\n" ::: "memory");
#endif
}

// Bijective 4-row 2D spatial L2 swizzle: keeps concurrent CTAs on neighboring
// rows so halo rows and layer weights stay hot inside L2 cache.
__device__ __forceinline__ void swizzle_xy_4(int& bx, int& by) {
    const int gx = (int)gridDim.x;
    const int gy = (int)gridDim.y;
    const int g4 = gy & ~3;
    if ((int)blockIdx.y < g4) {
        const int group_y = (int)blockIdx.y >> 2;
        const int lin = ((int)blockIdx.y & 3) * gx + (int)blockIdx.x;
        bx = lin >> 2;
        by = (group_y << 2) + (lin & 3);
    } else {
        bx = (int)blockIdx.x;
        by = (int)blockIdx.y;
    }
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
    uint32_t* __restrict__ feat_half_pa_u32,
    uint32_t* __restrict__ feat_half_pb_u32,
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

    const bool active = (oy < H_in);
    const int W_full = W_in << 1;
    const int ox_a = x0 + gid;
    const int ox_b = x0 + gid + 8;
    float* s_avg = reinterpret_cast<float*>(s_in);

    if (active) {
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

        if (feat_half_pa_u32 != nullptr && n_half == 0) {
            if constexpr (C_ENC == 4) {
                const float b0 = __ldg(bias_f32 + (tg << 1));
                const float b1 = __ldg(bias_f32 + (tg << 1) + 1);
                const float fa0 = acc[0][0] + b0, fa1 = acc[0][1] + b1;
                const float fb0 = acc[0][2] + b0, fb1 = acc[0][3] + b1;
                const float ha0 = 0.5f * (fa0 + __shfl_xor_sync(0xffffffffu, fa0, 2));
                const float ha1 = 0.5f * (fa1 + __shfl_xor_sync(0xffffffffu, fa1, 2));
                const float hb0 = 0.5f * (fb0 + __shfl_xor_sync(0xffffffffu, fb0, 2));
                const float hb1 = 0.5f * (fb1 + __shfl_xor_sync(0xffffffffu, fb1, 2));
                if (tg < 2) {
                    const int base_a = (row_w * 16 + gid) * 4 + (tg << 1);
                    const int base_b = (row_w * 16 + gid + 8) * 4 + (tg << 1);
                    s_avg[base_a] = ha0; s_avg[base_a + 1] = ha1;
                    s_avg[base_b] = hb0; s_avg[base_b + 1] = hb1;
                }
            } else if constexpr (C_ENC == 8) {
                const float b00 = __ldg(bias_f32 + (tg << 1)), b01 = __ldg(bias_f32 + (tg << 1) + 1);
                const float b10 = __ldg(bias_f32 + 8 + (tg << 1)), b11 = __ldg(bias_f32 + 8 + (tg << 1) + 1);
                const int base_a = (row_w * 16 + gid) * 8 + (tg << 1);
                const int base_b = (row_w * 16 + gid + 8) * 8 + (tg << 1);
                s_avg[base_a]     = 0.5f * ((acc[0][0] + b00) + (acc[1][0] + b10));
                s_avg[base_a + 1] = 0.5f * ((acc[0][1] + b01) + (acc[1][1] + b11));
                s_avg[base_b]     = 0.5f * ((acc[0][2] + b00) + (acc[1][2] + b10));
                s_avg[base_b + 1] = 0.5f * ((acc[0][3] + b01) + (acc[1][3] + b11));
            } else {
                #pragma unroll
                for (int part = 0; part < 2; ++part) {
                    const int i0 = part, i1 = 2 + part;
                    const float b00 = __ldg(bias_f32 + i0 * 8 + (tg << 1)), b01 = __ldg(bias_f32 + i0 * 8 + (tg << 1) + 1);
                    const float b10 = __ldg(bias_f32 + i1 * 8 + (tg << 1)), b11 = __ldg(bias_f32 + i1 * 8 + (tg << 1) + 1);
                    const int base_a = (row_w * 16 + gid) * 16 + part * 8 + (tg << 1);
                    const int base_b = (row_w * 16 + gid + 8) * 16 + part * 8 + (tg << 1);
                    s_avg[base_a]     = 0.5f * ((acc[i0][0] + b00) + (acc[i1][0] + b10));
                    s_avg[base_a + 1] = 0.5f * ((acc[i0][1] + b01) + (acc[i1][1] + b11));
                    s_avg[base_b]     = 0.5f * ((acc[i0][2] + b00) + (acc[i1][2] + b10));
                    s_avg[base_b + 1] = 0.5f * ((acc[i0][3] + b01) + (acc[i1][3] + b11));
                }
            }
        }
    }

    if (feat_half_pa_u32 != nullptr) {
        __syncthreads();
        if (active && n_half == 1) {
            const size_t hrow = (size_t)oy * (size_t)W_in;
            if constexpr (C_ENC == 4) {
                const float b0 = __ldg(bias_f32 + 8 + (tg << 1));
                const float b1 = __ldg(bias_f32 + 8 + (tg << 1) + 1);
                const float fa0 = acc[0][0] + b0, fa1 = acc[0][1] + b1;
                const float fb0 = acc[0][2] + b0, fb1 = acc[0][3] + b1;
                const float ha0 = 0.5f * (fa0 + __shfl_xor_sync(0xffffffffu, fa0, 2));
                const float ha1 = 0.5f * (fa1 + __shfl_xor_sync(0xffffffffu, fa1, 2));
                const float hb0 = 0.5f * (fb0 + __shfl_xor_sync(0xffffffffu, fb0, 2));
                const float hb1 = 0.5f * (fb1 + __shfl_xor_sync(0xffffffffu, fb1, 2));
                if (tg < 2) {
                    const int base_a = (row_w * 16 + gid) * 4 + (tg << 1);
                    const int base_b = (row_w * 16 + gid + 8) * 4 + (tg << 1);
                    if (ox_a < W_in) feat_half_pa_u32[(hrow + (size_t)ox_a) * 2 + tg] = pack_h2(0.5f * (s_avg[base_a] + ha0), 0.5f * (s_avg[base_a + 1] + ha1));
                    if (ox_b < W_in) feat_half_pa_u32[(hrow + (size_t)ox_b) * 2 + tg] = pack_h2(0.5f * (s_avg[base_b] + hb0), 0.5f * (s_avg[base_b + 1] + hb1));
                }
            } else if constexpr (C_ENC == 8) {
                const float b00 = __ldg(bias_f32 + 16 + (tg << 1)), b01 = __ldg(bias_f32 + 16 + (tg << 1) + 1);
                const float b10 = __ldg(bias_f32 + 24 + (tg << 1)), b11 = __ldg(bias_f32 + 24 + (tg << 1) + 1);
                const int base_a = (row_w * 16 + gid) * 8 + (tg << 1);
                const int base_b = (row_w * 16 + gid + 8) * 8 + (tg << 1);
                const float ha0 = 0.5f * ((acc[0][0] + b00) + (acc[1][0] + b10));
                const float ha1 = 0.5f * ((acc[0][1] + b01) + (acc[1][1] + b11));
                const float hb0 = 0.5f * ((acc[0][2] + b00) + (acc[1][2] + b10));
                const float hb1 = 0.5f * ((acc[0][3] + b01) + (acc[1][3] + b11));
                if (ox_a < W_in) feat_half_pa_u32[(hrow + (size_t)ox_a) * 4 + tg] = pack_h2(0.5f * (s_avg[base_a] + ha0), 0.5f * (s_avg[base_a + 1] + ha1));
                if (ox_b < W_in) feat_half_pa_u32[(hrow + (size_t)ox_b) * 4 + tg] = pack_h2(0.5f * (s_avg[base_b] + hb0), 0.5f * (s_avg[base_b + 1] + hb1));
            } else {
                #pragma unroll
                for (int part = 0; part < 2; ++part) {
                    const int i0 = part, i1 = 2 + part;
                    const int nt0 = nt_base + i0, nt1 = nt_base + i1;
                    const float b00 = __ldg(bias_f32 + nt0 * 8 + (tg << 1)), b01 = __ldg(bias_f32 + nt0 * 8 + (tg << 1) + 1);
                    const float b10 = __ldg(bias_f32 + nt1 * 8 + (tg << 1)), b11 = __ldg(bias_f32 + nt1 * 8 + (tg << 1) + 1);
                    const int base_a = (row_w * 16 + gid) * 16 + part * 8 + (tg << 1);
                    const int base_b = (row_w * 16 + gid + 8) * 16 + part * 8 + (tg << 1);
                    const float ha0 = 0.5f * ((acc[i0][0] + b00) + (acc[i1][0] + b10));
                    const float ha1 = 0.5f * ((acc[i0][1] + b01) + (acc[i1][1] + b11));
                    const float hb0 = 0.5f * ((acc[i0][2] + b00) + (acc[i1][2] + b10));
                    const float hb1 = 0.5f * ((acc[i0][3] + b01) + (acc[i1][3] + b11));
                    uint32_t* dst = (part == 0) ? feat_half_pa_u32 : feat_half_pb_u32;
                    if (ox_a < W_in) dst[(hrow + (size_t)ox_a) * 4 + tg] = pack_h2(0.5f * (s_avg[base_a] + ha0), 0.5f * (s_avg[base_a + 1] + ha1));
                    if (ox_b < W_in) dst[(hrow + (size_t)ox_b) * 4 + tg] = pack_h2(0.5f * (s_avg[base_b] + hb0), 0.5f * (s_avg[base_b + 1] + hb1));
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) tc_enc_d2s2_packed_c4(
    const uint16_t* __restrict__ in_nhwc, const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, uint32_t* __restrict__ feat_pa_u32,
    uint32_t* __restrict__ feat_half_pa_u32,
    int H_in, int W_in, int C_mid)
{ tc_enc_d2s2_packed_impl<4>(in_nhwc, w_coal, bias_f32, feat_pa_u32, nullptr, feat_half_pa_u32, nullptr, H_in, W_in, C_mid); }

extern "C" __global__ void __launch_bounds__(256, 4) tc_enc_d2s2_packed_c8(
    const uint16_t* __restrict__ in_nhwc, const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, uint32_t* __restrict__ feat_pa_u32,
    uint32_t* __restrict__ feat_half_pa_u32,
    int H_in, int W_in, int C_mid)
{ tc_enc_d2s2_packed_impl<8>(in_nhwc, w_coal, bias_f32, feat_pa_u32, nullptr, feat_half_pa_u32, nullptr, H_in, W_in, C_mid); }

extern "C" __global__ void __launch_bounds__(256, 3) tc_enc_d2s2_packed_c16(
    const uint16_t* __restrict__ in_nhwc, const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, uint32_t* __restrict__ feat_pa_u32,
    uint32_t* __restrict__ feat_pb_u32,
    uint32_t* __restrict__ feat_half_pa_u32, uint32_t* __restrict__ feat_half_pb_u32,
    int H_in, int W_in, int C_mid)
{ tc_enc_d2s2_packed_impl<16>(in_nhwc, w_coal, bias_f32, feat_pa_u32, feat_pb_u32, feat_half_pa_u32, feat_half_pb_u32, H_in, W_in, C_mid); }

// 1B-F16 (sm_80+): Encode final Conv3x3_s1 + D2S(2) with cp.async + ldmatrix.x4 + f16 MMA (8x16 tile!)
template <int C_ENC>
__device__ __forceinline__ void tc_enc_d2s2_packed_f16_impl(
    const uint16_t* __restrict__ in_nhwc,
    const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32,
    uint32_t* __restrict__ feat_pa_u32,
    uint32_t* __restrict__ feat_pb_u32,
    uint32_t* __restrict__ feat_half_pa_u32,
    uint32_t* __restrict__ feat_half_pb_u32,
    int H_in, int W_in, int C_mid)
{
    constexpr int NT_TOTAL = (4 * C_ENC) / 8; // 2 (c4), 4 (c8), 8 (c16)
    constexpr int NT_HALF = NT_TOTAL / 2;     // 1 (c4), 2 (c8), 4 (c16)

    const int x0 = blockIdx.x * 16, y0 = blockIdx.y * 8;
    if (x0 >= W_in || y0 >= H_in) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ __align__(16) uint32_t s_in[10][18][20];
    const uint4* in_u4 = reinterpret_cast<const uint4*>(in_nhwc);
    const int C_u4 = C_mid >> 3;

    const int r0 = (wid & 3) << 1, r1 = r0 + 1;
    const int n_half = wid >> 2;
    const int oy0 = y0 + r0, oy1 = y0 + r1;
    const int px = lane & 15, kh_u32 = (lane >> 4) << 2;
    const int gid = lane >> 2, tg = lane & 3;
    const int nt_base = n_half * NT_HALF;
    const bool active = (oy0 < H_in);

    uint32_t acc0[NT_HALF][2], acc1[NT_HALF][2];
    #pragma unroll
    for (int i = 0; i < NT_HALF; ++i) {
        acc0[i][0] = acc0[i][1] = 0u;
        acc1[i][0] = acc1[i][1] = 0u;
    }

    for (int k_base_u4 = 0; k_base_u4 < C_u4; k_base_u4 += 4) {
        const bool full32 = (C_u4 - k_base_u4) >= 4;
        if (full32) {
            for (int q = tid; q < 10 * 18 * 4; q += 256) {
                const int p = q >> 2, v = q & 3;
                const int sr = p / 18, sc = p - sr * 18;
                const int iy = y0 + sr - 1, ix = x0 + sc - 1;
                const bool ok = (iy >= 0 && iy < H_in && ix >= 0 && ix < W_in);
                cp_async_16_zfill(&s_in[sr][sc][v << 2],
                    ok ? (in_u4 + ((size_t)iy * (size_t)W_in + (size_t)ix) * (size_t)C_u4 + (k_base_u4 + v)) : in_u4, ok);
            }
        } else {
            for (int q = tid; q < 10 * 18 * 2; q += 256) {
                const int p = q >> 1, v = q & 1;
                const int sr = p / 18, sc = p - sr * 18;
                const int iy = y0 + sr - 1, ix = x0 + sc - 1;
                const bool ok = (iy >= 0 && iy < H_in && ix >= 0 && ix < W_in);
                cp_async_16_zfill(&s_in[sr][sc][v << 2],
                    ok ? (in_u4 + ((size_t)iy * (size_t)W_in + (size_t)ix) * (size_t)C_u4 + (k_base_u4 + v)) : in_u4, ok);
            }
        }
        cp_async_wait_all();
        __syncthreads();

        if (active) {
            const int kt_base = k_base_u4 >> 1;
            const int n_kt = full32 ? 2 : 1;
            #pragma unroll 1
            for (int dk = 0; dk < n_kt; ++dk) {
                const int k_off = dk << 3;
                const uint32_t* w_k = w_coal + (((kt_base + dk) * 9) * NT_TOTAL + nt_base) * 64;
                auto run_ky = [&](int ky) {
                    const int sr0 = r0 + ky, sr1 = r1 + ky;
                    #pragma unroll
                    for (int kx = 0; kx < 3; ++kx) {
                        const uint32_t* w_tap = w_k + ((ky * 3 + kx) * NT_TOTAL) * 64;
                        uint32_t p0_a0, p0_a1, p0_a2, p0_a3;
                        uint32_t p1_a0, p1_a1, p1_a2, p1_a3;
                        ldmatrix_x4(p0_a0, p0_a1, p0_a2, p0_a3, &s_in[sr0][px + kx][k_off + kh_u32]);
                        ldmatrix_x4(p1_a0, p1_a1, p1_a2, p1_a3, &s_in[sr1][px + kx][k_off + kh_u32]);
                        #pragma unroll
                        for (int i = 0; i < NT_HALF; ++i) {
                            const uint32_t* w_i = w_tap + (i << 6);
                            const uint32_t b0 = __ldg(w_i + lane), b1 = __ldg(w_i + 32 + lane);
                            mma_m16n8k16_f16(acc0[i][0], acc0[i][1], p0_a0, p0_a1, p0_a2, p0_a3, b0, b1);
                            mma_m16n8k16_f16(acc1[i][0], acc1[i][1], p1_a0, p1_a1, p1_a2, p1_a3, b0, b1);
                        }
                    }
                };
                if constexpr (C_ENC == 16) {
                    #pragma unroll 1
                    for (int ky = 0; ky < 3; ++ky) run_ky(ky);
                } else {
                    #pragma unroll
                    for (int ky = 0; ky < 3; ++ky) run_ky(ky);
                }
            }
        }
        __syncthreads();
    }

    const int W_full = W_in << 1;
    const int ox_a = x0 + gid, ox_b = x0 + gid + 8;
    float* s_avg = reinterpret_cast<float*>(s_in);

    auto emit_row = [&](int oy, int r_loc, uint32_t acc[NT_HALF][2]) {
        #pragma unroll
        for (int i = 0; i < NT_HALF; ++i) {
            const int nt = nt_base + i;
            const float b0 = __ldg(bias_f32 + nt * 8 + (tg << 1));
            const float b1 = __ldg(bias_f32 + nt * 8 + (tg << 1) + 1);
            const float2 va = unpack_h2(acc[i][0]), vb = unpack_h2(acc[i][1]);
            const uint32_t pa = pack_h2(va.x + b0, va.y + b1);
            const uint32_t pb = pack_h2(vb.x + b0, vb.y + b1);
            if constexpr (C_ENC == 4) {
                const int r = nt, c = tg >> 1, w_off = tg & 1;
                const size_t row_off = (size_t)((oy << 1) + r) * (size_t)W_full;
                if (ox_a < W_in) feat_pa_u32[(row_off + (size_t)((ox_a << 1) + c)) * 2 + w_off] = pa;
                if (ox_b < W_in) feat_pa_u32[(row_off + (size_t)((ox_b << 1) + c)) * 2 + w_off] = pb;
            } else if constexpr (C_ENC == 8) {
                const int r = nt >> 1, c = nt & 1;
                const size_t row_off = (size_t)((oy << 1) + r) * (size_t)W_full;
                if (ox_a < W_in) feat_pa_u32[(row_off + (size_t)((ox_a << 1) + c)) * 4 + tg] = pa;
                if (ox_b < W_in) feat_pa_u32[(row_off + (size_t)((ox_b << 1) + c)) * 4 + tg] = pb;
            } else {
                const int sub = nt >> 1, r = sub >> 1, c = sub & 1;
                uint32_t* dst = ((nt & 1) == 0) ? feat_pa_u32 : feat_pb_u32;
                const size_t row_off = (size_t)((oy << 1) + r) * (size_t)W_full;
                if (ox_a < W_in) dst[(row_off + (size_t)((ox_a << 1) + c)) * 4 + tg] = pa;
                if (ox_b < W_in) dst[(row_off + (size_t)((ox_b << 1) + c)) * 4 + tg] = pb;
            }
        }
        if (feat_half_pa_u32 != nullptr && n_half == 0) {
            if constexpr (C_ENC == 4) {
                const float b0 = __ldg(bias_f32 + (tg << 1));
                const float b1 = __ldg(bias_f32 + (tg << 1) + 1);
                const float2 va = unpack_h2(acc[0][0]), vb = unpack_h2(acc[0][1]);
                const float fa0 = va.x + b0, fa1 = va.y + b1;
                const float fb0 = vb.x + b0, fb1 = vb.y + b1;
                const float ha0 = 0.5f * (fa0 + __shfl_xor_sync(0xffffffffu, fa0, 2));
                const float ha1 = 0.5f * (fa1 + __shfl_xor_sync(0xffffffffu, fa1, 2));
                const float hb0 = 0.5f * (fb0 + __shfl_xor_sync(0xffffffffu, fb0, 2));
                const float hb1 = 0.5f * (fb1 + __shfl_xor_sync(0xffffffffu, fb1, 2));
                if (tg < 2) {
                    const int base_a = (r_loc * 16 + gid) * 4 + (tg << 1);
                    const int base_b = (r_loc * 16 + gid + 8) * 4 + (tg << 1);
                    s_avg[base_a] = ha0; s_avg[base_a + 1] = ha1;
                    s_avg[base_b] = hb0; s_avg[base_b + 1] = hb1;
                }
            } else if constexpr (C_ENC == 8) {
                const float b00 = __ldg(bias_f32 + (tg << 1)), b01 = __ldg(bias_f32 + (tg << 1) + 1);
                const float b10 = __ldg(bias_f32 + 8 + (tg << 1)), b11 = __ldg(bias_f32 + 8 + (tg << 1) + 1);
                const float2 va0 = unpack_h2(acc[0][0]), vb0 = unpack_h2(acc[0][1]);
                const float2 va1 = unpack_h2(acc[1][0]), vb1 = unpack_h2(acc[1][1]);
                const int base_a = (r_loc * 16 + gid) * 8 + (tg << 1);
                const int base_b = (r_loc * 16 + gid + 8) * 8 + (tg << 1);
                s_avg[base_a]     = 0.5f * ((va0.x + b00) + (va1.x + b10));
                s_avg[base_a + 1] = 0.5f * ((va0.y + b01) + (va1.y + b11));
                s_avg[base_b]     = 0.5f * ((vb0.x + b00) + (vb1.x + b10));
                s_avg[base_b + 1] = 0.5f * ((vb0.y + b01) + (vb1.y + b11));
            } else {
                #pragma unroll 1
                for (int part = 0; part < 2; ++part) {
                    const int i0 = part, i1 = 2 + part;
                    const float b00 = __ldg(bias_f32 + i0 * 8 + (tg << 1)), b01 = __ldg(bias_f32 + i0 * 8 + (tg << 1) + 1);
                    const float b10 = __ldg(bias_f32 + i1 * 8 + (tg << 1)), b11 = __ldg(bias_f32 + i1 * 8 + (tg << 1) + 1);
                    const float2 va0 = unpack_h2(acc[i0][0]), vb0 = unpack_h2(acc[i0][1]);
                    const float2 va1 = unpack_h2(acc[i1][0]), vb1 = unpack_h2(acc[i1][1]);
                    const int base_a = (r_loc * 16 + gid) * 16 + part * 8 + (tg << 1);
                    const int base_b = (r_loc * 16 + gid + 8) * 16 + part * 8 + (tg << 1);
                    s_avg[base_a]     = 0.5f * ((va0.x + b00) + (va1.x + b10));
                    s_avg[base_a + 1] = 0.5f * ((va0.y + b01) + (va1.y + b11));
                    s_avg[base_b]     = 0.5f * ((vb0.x + b00) + (vb1.x + b10));
                    s_avg[base_b + 1] = 0.5f * ((vb0.y + b01) + (vb1.y + b11));
                }
            }
        }
    };

    if (active) {
        emit_row(oy0, r0, acc0);
        if (oy1 < H_in) emit_row(oy1, r1, acc1);
    }

    if (feat_half_pa_u32 != nullptr) {
        __syncthreads();
        if (active && n_half == 1) {
            auto emit_half_row = [&](int oy, int r_loc, uint32_t acc[NT_HALF][2]) {
                const size_t hrow = (size_t)oy * (size_t)W_in;
                if constexpr (C_ENC == 4) {
                    const float b0 = __ldg(bias_f32 + 8 + (tg << 1));
                    const float b1 = __ldg(bias_f32 + 8 + (tg << 1) + 1);
                    const float2 va = unpack_h2(acc[0][0]), vb = unpack_h2(acc[0][1]);
                    const float fa0 = va.x + b0, fa1 = va.y + b1;
                    const float fb0 = vb.x + b0, fb1 = vb.y + b1;
                    const float ha0 = 0.5f * (fa0 + __shfl_xor_sync(0xffffffffu, fa0, 2));
                    const float ha1 = 0.5f * (fa1 + __shfl_xor_sync(0xffffffffu, fa1, 2));
                    const float hb0 = 0.5f * (fb0 + __shfl_xor_sync(0xffffffffu, fb0, 2));
                    const float hb1 = 0.5f * (fb1 + __shfl_xor_sync(0xffffffffu, fb1, 2));
                    if (tg < 2) {
                        const int base_a = (r_loc * 16 + gid) * 4 + (tg << 1);
                        const int base_b = (r_loc * 16 + gid + 8) * 4 + (tg << 1);
                        if (ox_a < W_in) feat_half_pa_u32[(hrow + (size_t)ox_a) * 2 + tg] = pack_h2(0.5f * (s_avg[base_a] + ha0), 0.5f * (s_avg[base_a + 1] + ha1));
                        if (ox_b < W_in) feat_half_pa_u32[(hrow + (size_t)ox_b) * 2 + tg] = pack_h2(0.5f * (s_avg[base_b] + hb0), 0.5f * (s_avg[base_b + 1] + hb1));
                    }
                } else if constexpr (C_ENC == 8) {
                    const float b00 = __ldg(bias_f32 + 16 + (tg << 1)), b01 = __ldg(bias_f32 + 16 + (tg << 1) + 1);
                    const float b10 = __ldg(bias_f32 + 24 + (tg << 1)), b11 = __ldg(bias_f32 + 24 + (tg << 1) + 1);
                    const float2 va0 = unpack_h2(acc[0][0]), vb0 = unpack_h2(acc[0][1]);
                    const float2 va1 = unpack_h2(acc[1][0]), vb1 = unpack_h2(acc[1][1]);
                    const int base_a = (r_loc * 16 + gid) * 8 + (tg << 1);
                    const int base_b = (r_loc * 16 + gid + 8) * 8 + (tg << 1);
                    const float ha0 = 0.5f * ((va0.x + b00) + (va1.x + b10));
                    const float ha1 = 0.5f * ((va0.y + b01) + (va1.y + b11));
                    const float hb0 = 0.5f * ((vb0.x + b00) + (vb1.x + b10));
                    const float hb1 = 0.5f * ((vb0.y + b01) + (vb1.y + b11));
                    if (ox_a < W_in) feat_half_pa_u32[(hrow + (size_t)ox_a) * 4 + tg] = pack_h2(0.5f * (s_avg[base_a] + ha0), 0.5f * (s_avg[base_a + 1] + ha1));
                    if (ox_b < W_in) feat_half_pa_u32[(hrow + (size_t)ox_b) * 4 + tg] = pack_h2(0.5f * (s_avg[base_b] + hb0), 0.5f * (s_avg[base_b + 1] + hb1));
                } else {
                    #pragma unroll 1
                    for (int part = 0; part < 2; ++part) {
                        const int i0 = part, i1 = 2 + part;
                        const int nt0 = nt_base + i0, nt1 = nt_base + i1;
                        const float b00 = __ldg(bias_f32 + nt0 * 8 + (tg << 1)), b01 = __ldg(bias_f32 + nt0 * 8 + (tg << 1) + 1);
                        const float b10 = __ldg(bias_f32 + nt1 * 8 + (tg << 1)), b11 = __ldg(bias_f32 + nt1 * 8 + (tg << 1) + 1);
                        const float2 va0 = unpack_h2(acc[i0][0]), vb0 = unpack_h2(acc[i0][1]);
                        const float2 va1 = unpack_h2(acc[i1][0]), vb1 = unpack_h2(acc[i1][1]);
                        const int base_a = (r_loc * 16 + gid) * 16 + part * 8 + (tg << 1);
                        const int base_b = (r_loc * 16 + gid + 8) * 16 + part * 8 + (tg << 1);
                        const float ha0 = 0.5f * ((va0.x + b00) + (va1.x + b10));
                        const float ha1 = 0.5f * ((va0.y + b01) + (va1.y + b11));
                        const float hb0 = 0.5f * ((vb0.x + b00) + (vb1.x + b10));
                        const float hb1 = 0.5f * ((vb0.y + b01) + (vb1.y + b11));
                        uint32_t* dst = (part == 0) ? feat_half_pa_u32 : feat_half_pb_u32;
                        if (ox_a < W_in) dst[(hrow + (size_t)ox_a) * 4 + tg] = pack_h2(0.5f * (s_avg[base_a] + ha0), 0.5f * (s_avg[base_a + 1] + ha1));
                        if (ox_b < W_in) dst[(hrow + (size_t)ox_b) * 4 + tg] = pack_h2(0.5f * (s_avg[base_b] + hb0), 0.5f * (s_avg[base_b + 1] + hb1));
                    }
                }
            };
            emit_half_row(oy0, r0, acc0);
            if (oy1 < H_in) emit_half_row(oy1, r1, acc1);
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define NEO_LB_ENC_C4_F16      __launch_bounds__(256, 4)
#define NEO_LB_ENC_C8_F16      __launch_bounds__(256, 4)
#define NEO_LB_ENC_C16_F16     __launch_bounds__(256, 3)
#define NEO_LB_WARP_256_BASE   3
#define NEO_LB_WARP_320_BASE   3
#define NEO_LB_WARP_320_HI     3
#define NEO_LB_WARP_320_MD     2
#define NEO_LB_WARP_320_C16_6  2
#define NEO_LB_WARP_320_C4_8   2
#define NEO_LB_S2_16TO32_F16   __launch_bounds__(128, 6)
#define NEO_LB_S2_32TON_F16    __launch_bounds__(256, 3)
#define NEO_LB_S2_GEN_F32      __launch_bounds__(256, 3)
#define NEO_LB_S2_GEN_F16      __launch_bounds__(256, 3)
#define NEO_LB_S2_GEN32_F16    __launch_bounds__(256, 3)
#define NEO_LB_S1_16_F16       __launch_bounds__(128, 8)
#define NEO_LB_RC48_8X16_F16   __launch_bounds__(192, 4)
#define NEO_LB_RC64_8X16_F16   __launch_bounds__(256, 3)
#define NEO_LB_WIDE32_F16      __launch_bounds__(128, 5)
#define NEO_LB_WIDE48_8X16     __launch_bounds__(192, 3)
#define NEO_LB_WIDE64_4X16     __launch_bounds__(128, 5)
#define NEO_LB_WIDE64_8X16     __launch_bounds__(256, 3)
#define NEO_LB_LC_32TO5_F16    __launch_bounds__(256, 3)
#define NEO_LB_LC_C5_F16       __launch_bounds__(256, 2)
#define NEO_LB_LC_GEN_F16      __launch_bounds__(128, 5)
#define NEO_LB_S1_32_F16       __launch_bounds__(128, 5)
#define NEO_LB_RC48_4X16       __launch_bounds__(192, 5)
#define NEO_LB_RC64_4X16       __launch_bounds__(128, 5)
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define NEO_LB_ENC_C4_F16      __launch_bounds__(256, 2)
#define NEO_LB_ENC_C8_F16      __launch_bounds__(256, 2)
#define NEO_LB_ENC_C16_F16     __launch_bounds__(256, 2)
#define NEO_LB_WARP_256_BASE   3
#define NEO_LB_WARP_320_BASE   3
#define NEO_LB_WARP_320_HI     2
#define NEO_LB_WARP_320_MD     2
#define NEO_LB_WARP_320_C16_6  1
#define NEO_LB_WARP_320_C4_8   1
#define NEO_LB_S2_16TO32_F16   __launch_bounds__(128, 6)
#define NEO_LB_S2_32TON_F16    __launch_bounds__(256, 3)
#define NEO_LB_S2_GEN_F32      __launch_bounds__(256, 3)
#define NEO_LB_S2_GEN_F16      __launch_bounds__(256, 2)
#define NEO_LB_S2_GEN32_F16    __launch_bounds__(256, 2)
#define NEO_LB_S1_16_F16       __launch_bounds__(128, 8)
#define NEO_LB_RC48_8X16_F16   __launch_bounds__(192, 4)
#define NEO_LB_RC64_8X16_F16   __launch_bounds__(256, 3)
#define NEO_LB_WIDE32_F16      __launch_bounds__(128, 5)
#define NEO_LB_WIDE48_8X16     __launch_bounds__(192, 3)
#define NEO_LB_WIDE64_4X16     __launch_bounds__(128, 4)
#define NEO_LB_WIDE64_8X16     __launch_bounds__(256, 2)
#define NEO_LB_LC_32TO5_F16    __launch_bounds__(256, 2)
#define NEO_LB_LC_C5_F16       __launch_bounds__(256, 2)
#define NEO_LB_LC_GEN_F16      __launch_bounds__(128, 3)
#define NEO_LB_S1_32_F16       __launch_bounds__(128, 5)
#define NEO_LB_RC48_4X16       __launch_bounds__(192, 4)
#define NEO_LB_RC64_4X16       __launch_bounds__(128, 4)
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define NEO_LB_ENC_C4_F16      __launch_bounds__(256, 3)
#define NEO_LB_ENC_C8_F16      __launch_bounds__(256, 2)
#define NEO_LB_ENC_C16_F16     __launch_bounds__(256, 2)
#define NEO_LB_WARP_256_BASE   3
#define NEO_LB_WARP_320_BASE   3
#define NEO_LB_WARP_320_HI     2
#define NEO_LB_WARP_320_MD     2
#define NEO_LB_WARP_320_C16_6  1
#define NEO_LB_WARP_320_C4_8   2
#define NEO_LB_S2_16TO32_F16   __launch_bounds__(128, 6)
#define NEO_LB_S2_32TON_F16    __launch_bounds__(256, 3)
#define NEO_LB_S2_GEN_F32      __launch_bounds__(256, 3)
#define NEO_LB_S2_GEN_F16      __launch_bounds__(256, 2)
#define NEO_LB_S2_GEN32_F16    __launch_bounds__(256, 2)
#define NEO_LB_S1_16_F16       __launch_bounds__(128, 8)
#define NEO_LB_RC48_8X16_F16   __launch_bounds__(192, 4)
#define NEO_LB_RC64_8X16_F16   __launch_bounds__(256, 3)
#define NEO_LB_WIDE32_F16      __launch_bounds__(128, 5)
#define NEO_LB_WIDE48_8X16     __launch_bounds__(192, 3)
#define NEO_LB_WIDE64_4X16     __launch_bounds__(128, 4)
#define NEO_LB_WIDE64_8X16     __launch_bounds__(256, 3)
#define NEO_LB_LC_32TO5_F16    __launch_bounds__(256, 2)
#define NEO_LB_LC_C5_F16       __launch_bounds__(256, 2)
#define NEO_LB_LC_GEN_F16      __launch_bounds__(128, 3)
#define NEO_LB_S1_32_F16       __launch_bounds__(128, 5)
#define NEO_LB_RC48_4X16       __launch_bounds__(192, 4)
#define NEO_LB_RC64_4X16       __launch_bounds__(128, 4)
#else
// Turing sm_75: 1024 threads/SM and 64 KB SMEM/SM ceiling.
#define NEO_LB_ENC_C4_F16      __launch_bounds__(256, 2)
#define NEO_LB_ENC_C8_F16      __launch_bounds__(256, 2)
#define NEO_LB_ENC_C16_F16     __launch_bounds__(256, 2)
#define NEO_LB_WARP_256_BASE   2
#define NEO_LB_WARP_320_BASE   2
#define NEO_LB_WARP_320_HI     2
#define NEO_LB_WARP_320_MD     2
#define NEO_LB_WARP_320_C16_6  1
#define NEO_LB_WARP_320_C4_8   2
#define NEO_LB_S2_16TO32_F16   __launch_bounds__(128, 4)
#define NEO_LB_S2_32TON_F16    __launch_bounds__(256, 2)
#define NEO_LB_S2_GEN_F32      __launch_bounds__(256, 2)
#define NEO_LB_S2_GEN_F16      __launch_bounds__(256, 2)
#define NEO_LB_S2_GEN32_F16    __launch_bounds__(256, 2)
#define NEO_LB_S1_16_F16       __launch_bounds__(128, 6)
#define NEO_LB_RC48_8X16_F16   __launch_bounds__(192, 3)
#define NEO_LB_RC64_8X16_F16   __launch_bounds__(256, 2)
#define NEO_LB_WIDE32_F16      __launch_bounds__(128, 3)
#define NEO_LB_WIDE48_8X16     __launch_bounds__(192, 2)
#define NEO_LB_WIDE64_4X16     __launch_bounds__(128, 3)
#define NEO_LB_WIDE64_8X16     __launch_bounds__(256, 2)
#define NEO_LB_LC_32TO5_F16    __launch_bounds__(256, 2)
#define NEO_LB_LC_C5_F16       __launch_bounds__(256, 2)
#define NEO_LB_LC_GEN_F16      __launch_bounds__(128, 3)
#define NEO_LB_S1_32_F16       __launch_bounds__(128, 4)
#define NEO_LB_RC48_4X16       __launch_bounds__(192, 4)
#define NEO_LB_RC64_4X16       __launch_bounds__(128, 4)
#endif

extern "C" __global__ void NEO_LB_ENC_C4_F16 tc_enc_d2s2_packed_c4_f16(
    const uint16_t* __restrict__ in_nhwc, const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, uint32_t* __restrict__ feat_pa_u32,
    uint32_t* __restrict__ feat_half_pa_u32,
    int H_in, int W_in, int C_mid)
{ tc_enc_d2s2_packed_f16_impl<4>(in_nhwc, w_coal, bias_f32, feat_pa_u32, nullptr, feat_half_pa_u32, nullptr, H_in, W_in, C_mid); }

extern "C" __global__ void NEO_LB_ENC_C8_F16 tc_enc_d2s2_packed_c8_f16(
    const uint16_t* __restrict__ in_nhwc, const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, uint32_t* __restrict__ feat_pa_u32,
    uint32_t* __restrict__ feat_half_pa_u32,
    int H_in, int W_in, int C_mid)
{ tc_enc_d2s2_packed_f16_impl<8>(in_nhwc, w_coal, bias_f32, feat_pa_u32, nullptr, feat_half_pa_u32, nullptr, H_in, W_in, C_mid); }

extern "C" __global__ void NEO_LB_ENC_C16_F16 tc_enc_d2s2_packed_c16_f16(
    const uint16_t* __restrict__ in_nhwc, const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, uint32_t* __restrict__ feat_pa_u32,
    uint32_t* __restrict__ feat_pb_u32,
    uint32_t* __restrict__ feat_half_pa_u32, uint32_t* __restrict__ feat_half_pb_u32,
    int H_in, int W_in, int C_mid)
{ tc_enc_d2s2_packed_f16_impl<16>(in_nhwc, w_coal, bias_f32, feat_pa_u32, feat_pb_u32, feat_half_pa_u32, feat_half_pb_u32, H_in, W_in, C_mid); }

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

// --- c4 (WARP_MODE: 0=nobox full-res, 1=box2x2 full-res, 2=mip2 half-res 4-tap) ---
template <int WARP_MODE>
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

    const float fx = (WARP_MODE != 0) ? (((float)ix + 0.5f) * sx_scale - 0.5f) : (float)ix;
    const float fy = (WARP_MODE != 0) ? (((float)iy + 0.5f) * sy_scale - 0.5f) : (float)iy;
    const float fl_sc = (WARP_MODE == 2) ? 0.5f : 1.0f;
    const float p0x = fx + fl[0] * fl_sc, p0y = fy + fl[1] * fl_sc;
    const float p1x = fx + fl[2] * fl_sc, p1y = fy + fl[3] * fl_sc;
    const TapU32 tap0 = make_tap(H_full, W_full, p0x, p0y);
    const TapU32 tap1 = make_tap(H_full, W_full, p1x, p1y);

    float i0[3], i1[3], g0[4], g1[4];
    fetch_u2_x3(img0, tap0, i0);
    fetch_u2_x3(img1, tap1, i1);
    if constexpr (WARP_MODE == 1) {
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

    const float fs = (WARP_MODE != 0) ? flow_in_scale : 1.0f;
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

template <int WARP_MODE, int NT_PER_WARP>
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

    fill_px_c4<WARP_MODE>(
        (oy0 << 1) + wid, (ox0 << 1) + lane, do_fl, s_in[wid + 1][lane + 1],
        s_coarse, img0, img1, f0, f1, params, flow_out, oy0, ox0,
        H_full, W_full, Hb, Wb, Ht, Wt, HWt, c_feat, sx_scale, sy_scale, flow_in_scale);
    if (tid < 41) {
        const int sr = (tid < 33) ? 0 : (tid - 32);
        const int sc = (tid < 33) ? tid : 0;
        fill_px_c4<WARP_MODE>(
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
template <int WARP_MODE>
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

    const float fx = (WARP_MODE != 0) ? (((float)ix + 0.5f) * sx_scale - 0.5f) : (float)ix;
    const float fy = (WARP_MODE != 0) ? (((float)iy + 0.5f) * sy_scale - 0.5f) : (float)iy;
    const float fl_sc = (WARP_MODE == 2) ? 0.5f : 1.0f;
    const float p0x = fx + fl[0] * fl_sc, p0y = fy + fl[1] * fl_sc;
    const float p1x = fx + fl[2] * fl_sc, p1y = fy + fl[3] * fl_sc;
    const TapU32 tap0 = make_tap(H_full, W_full, p0x, p0y);
    const TapU32 tap1 = make_tap(H_full, W_full, p1x, p1y);

    float i0[3], i1[3], g0[8], g1[8];
    fetch_u2_x3(img0, tap0, i0);
    fetch_u2_x3(img1, tap1, i1);
    if constexpr (WARP_MODE == 1) {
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
        const float fs = (WARP_MODE != 0) ? flow_in_scale : 1.0f;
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

template <int WARP_MODE, int NT_PER_WARP>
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

    fill_px_c8_p1<WARP_MODE>(
        (oy0 << 1) + wid, (ox0 << 1) + lane, do_fl, s_in[wid + 1][lane + 1],
        s_coarse, img0, img1, f0, f1, params, flow_out, oy0, ox0,
        H_full, W_full, Hb, Wb, Ht, Wt, HWt, c_feat, sx_scale, sy_scale, flow_in_scale);
    if (tid < 41) {
        const int sr = (tid < 33) ? 0 : (tid - 32);
        const int sc = (tid < 33) ? tid : 0;
        fill_px_c8_p1<WARP_MODE>(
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
        const float fs = (WARP_MODE != 0) ? flow_in_scale : 1.0f;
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
template <int WARP_MODE>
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

    const float fx = (WARP_MODE != 0) ? (((float)ix + 0.5f) * sx_scale - 0.5f) : (float)ix;
    const float fy = (WARP_MODE != 0) ? (((float)iy + 0.5f) * sy_scale - 0.5f) : (float)iy;
    const float fl_sc = (WARP_MODE == 2) ? 0.5f : 1.0f;
    const float p0x = fx + fl[0] * fl_sc, p0y = fy + fl[1] * fl_sc;
    const float p1x = fx + fl[2] * fl_sc, p1y = fy + fl[3] * fl_sc;
    const TapU32 tap0 = make_tap(H_full, W_full, p0x, p0y);
    const TapU32 tap1 = make_tap(H_full, W_full, p1x, p1y);

    float i0[3], i1[3], g0[8], g1[8];
    fetch_u2_x3(img0, tap0, i0);
    fetch_u2_x3(img1, tap1, i1);
    dst_u32[0] = pack_h2(i0[0], i0[1]); dst_u32[1] = pack_h2(i0[2], i1[0]); dst_u32[2] = pack_h2(i1[1], i1[2]);

    if constexpr (WARP_MODE == 1) {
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

template <int WARP_MODE>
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
    const float fx = (WARP_MODE != 0) ? (((float)ix + 0.5f) * sx_scale - 0.5f) : (float)ix;
    const float fy = (WARP_MODE != 0) ? (((float)iy + 0.5f) * sy_scale - 0.5f) : (float)iy;
    const float fl_sc = (WARP_MODE == 2) ? 0.5f : 1.0f;
    const float p1x = fx + fl2 * fl_sc, p1y = fy + fl3 * fl_sc;

    float g1[8];
    if constexpr (WARP_MODE == 1) {
        fetch_u4_x8_box2x2(f1b, make_tap3x3(H_full, W_full, p1x, p1y), g1);
    } else {
        fetch_u4_x8(f1b, make_tap(H_full, W_full, p1x, p1y), g1);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) dst_u32[j] = pack_h2(g1[2 * j], g1[2 * j + 1]);

    const float fs = (WARP_MODE != 0) ? flow_in_scale : 1.0f;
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

template <int WARP_MODE, int NT_PER_WARP>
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

    fill_px_c16_p1<WARP_MODE>(
        (oy0 << 1) + wid, (ox0 << 1) + lane, do_fl, s_in[wid + 1][lane + 1],
        s_coarse, img0, img1, f0a, f0b, f1a, params, flow_out, oy0, ox0,
        H_full, W_full, Hb, Wb, Ht, Wt, HWt, sx_scale, sy_scale);
    if (tid < 41) {
        const int sr = (tid < 33) ? 0 : (tid - 32);
        const int sc = (tid < 33) ? tid : 0;
        fill_px_c16_p1<WARP_MODE>(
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

    fill_px_c16_p2<WARP_MODE>(
        (oy0 << 1) + wid, (ox0 << 1) + lane, s_in[wid + 1][lane + 1],
        s_coarse, f1b, oy0, ox0, H_full, W_full, Hb, Wb, Ht, Wt,
        c_feat, sx_scale, sy_scale, flow_in_scale);
    if (tid < 41) {
        const int sr = (tid < 33) ? 0 : (tid - 32);
        const int sc = (tid < 33) ? tid : 0;
        fill_px_c16_p2<WARP_MODE>(
            (oy0 << 1) - 1 + sr, (ox0 << 1) - 1 + sc, s_in[sr][sc],
            s_coarse, f1b, oy0, ox0, H_full, W_full, Hb, Wb, Ht, Wt,
            c_feat, sx_scale, sy_scale, flow_in_scale);
    }
    __syncthreads();

    if (!active) return;
    mma_s2_pass<NT_PER_WARP, 2>(acc, s_in, w_coal, 2, Nt_total, nt_warp_base, row_w << 1, gid << 1, (gid + 8) << 1, tg, lane);
    emit_s2_out<NT_PER_WARP>(acc, bias_f32, prelu_f32, out_nhwc, oy, ox0, OW, C_out, nt_warp_base, gid, tg, alpha);
}

#define DEF_WARP_CONV0_C4(SUFFIX, WMODE, NT, MIN_BLKS) \
extern "C" __global__ void __launch_bounds__(256, MIN_BLKS) tc_fused_warp_conv0_c4_##SUFFIX( \
    const uint2* __restrict__ img0, const uint2* __restrict__ img1, \
    const uint2* __restrict__ f0,   const uint2* __restrict__ f1, \
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_prev_out, \
    const RifeSynthParams* __restrict__ params, const uint32_t* __restrict__ w_coal, \
    const float* __restrict__ bias_f32, const float* __restrict__ prelu_f32, \
    uint16_t* __restrict__ out_nhwc, uint16_t* __restrict__ flow_out, \
    int H_full, int W_full, int Hb, int Wb, int Ht, int Wt, \
    int C_out, int c_feat, float df_scale, float flow_in_scale, float alpha) \
{ tc_fused_warp_conv0_c4_impl<WMODE, NT>(img0, img1, f0, f1, flow_prev, b_prev_out, params, \
    w_coal, bias_f32, prelu_f32, out_nhwc, flow_out, H_full, W_full, Hb, Wb, Ht, Wt, \
    C_out, c_feat, df_scale, flow_in_scale, alpha); }

#define DEF_WARP_CONV0_C8(SUFFIX, WMODE, NT, MIN_BLKS) \
extern "C" __global__ void __launch_bounds__(256, MIN_BLKS) tc_fused_warp_conv0_c8_##SUFFIX( \
    const uint2* __restrict__ img0, const uint2* __restrict__ img1, \
    const uint4* __restrict__ f0,   const uint4* __restrict__ f1, \
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_prev_out, \
    const RifeSynthParams* __restrict__ params, const uint32_t* __restrict__ w_coal, \
    const float* __restrict__ bias_f32, const float* __restrict__ prelu_f32, \
    uint16_t* __restrict__ out_nhwc, uint16_t* __restrict__ flow_out, \
    int H_full, int W_full, int Hb, int Wb, int Ht, int Wt, \
    int C_out, int c_feat, float df_scale, float flow_in_scale, float alpha) \
{ tc_fused_warp_conv0_c8_impl<WMODE, NT>(img0, img1, f0, f1, flow_prev, b_prev_out, params, \
    w_coal, bias_f32, prelu_f32, out_nhwc, flow_out, H_full, W_full, Hb, Wb, Ht, Wt, \
    C_out, c_feat, df_scale, flow_in_scale, alpha); }

#define DEF_WARP_CONV0_C16(SUFFIX, WMODE, NT, MIN_BLKS) \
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
{ tc_fused_warp_conv0_c16_impl<WMODE, NT>(img0, img1, f0a, f0b, f1a, f1b, flow_prev, b_prev_out, params, \
    w_coal, bias_f32, prelu_f32, out_nhwc, flow_out, H_full, W_full, Hb, Wb, Ht, Wt, \
    C_out, c_feat, df_scale, flow_in_scale, alpha); }

DEF_WARP_CONV0_C4(nobox_nt1, 0, 1, NEO_LB_WARP_256_BASE)
DEF_WARP_CONV0_C4(nobox_nt2, 0, 2, NEO_LB_WARP_256_BASE)
DEF_WARP_CONV0_C4(nobox_nt4, 0, 4, 2)
DEF_WARP_CONV0_C4(box_nt1,   1, 1, NEO_LB_WARP_256_BASE)
DEF_WARP_CONV0_C4(box_nt2,   1, 2, NEO_LB_WARP_256_BASE)
DEF_WARP_CONV0_C4(box_nt3,   1, 3, 2)
DEF_WARP_CONV0_C4(box_nt4,   1, 4, 2)
DEF_WARP_CONV0_C4(mip2_nt1,  2, 1, NEO_LB_WARP_256_BASE)
DEF_WARP_CONV0_C4(mip2_nt2,  2, 2, NEO_LB_WARP_256_BASE)
DEF_WARP_CONV0_C4(mip2_nt3,  2, 3, 2)
DEF_WARP_CONV0_C4(mip2_nt4,  2, 4, 2)

DEF_WARP_CONV0_C8(nobox_nt1, 0, 1, NEO_LB_WARP_256_BASE)
DEF_WARP_CONV0_C8(nobox_nt2, 0, 2, NEO_LB_WARP_256_BASE)
DEF_WARP_CONV0_C8(nobox_nt4, 0, 4, 2)
DEF_WARP_CONV0_C8(box_nt1,   1, 1, 2)
DEF_WARP_CONV0_C8(box_nt2,   1, 2, 2)
DEF_WARP_CONV0_C8(box_nt3,   1, 3, 2)
DEF_WARP_CONV0_C8(box_nt4,   1, 4, 2)
DEF_WARP_CONV0_C8(mip2_nt1,  2, 1, NEO_LB_WARP_256_BASE)
DEF_WARP_CONV0_C8(mip2_nt2,  2, 2, NEO_LB_WARP_256_BASE)
DEF_WARP_CONV0_C8(mip2_nt3,  2, 3, 2)
DEF_WARP_CONV0_C8(mip2_nt4,  2, 4, 2)

DEF_WARP_CONV0_C16(nobox_nt1, 0, 1, NEO_LB_WARP_256_BASE)
DEF_WARP_CONV0_C16(nobox_nt2, 0, 2, NEO_LB_WARP_256_BASE)
DEF_WARP_CONV0_C16(nobox_nt4, 0, 4, 2)
DEF_WARP_CONV0_C16(box_nt1,   1, 1, 2)
DEF_WARP_CONV0_C16(box_nt2,   1, 2, 2)
DEF_WARP_CONV0_C16(box_nt3,   1, 3, 2)
DEF_WARP_CONV0_C16(box_nt4,   1, 4, 2)
DEF_WARP_CONV0_C16(mip2_nt1,  2, 1, NEO_LB_WARP_256_BASE)
DEF_WARP_CONV0_C16(mip2_nt2,  2, 2, NEO_LB_WARP_256_BASE)
DEF_WARP_CONV0_C16(mip2_nt3,  2, 3, 2)
DEF_WARP_CONV0_C16(mip2_nt4,  2, 4, 2)

// =========================================================================
// PRIMITIVE 2B-F16 (sm_80+ RTX 30/40/50 & L4/A100/H100 ONLY):
//   Single-wave 320-thread FusedWarpConv0:
//     * 297 threads warp all 9x33 input+halo pixels in ONE parallel wave
//       (eliminates the 41-thread serial tail wave!).
//     * Coalesced stride-1 global reads/flow writes + de-interleaved even/odd
//       SMEM layout [9][33][20] for 0-bank-conflict stride-2 ldmatrix.x4!
//     * 100% FP32 warp coordinates, bilinear weights, flow accumulation &
//       epilogue (bias + LeakyReLU/PReLU); half2 FMA for FP16 feature values.
//     * FP16-accumulate MMA (2x GeForce/Ada Tensor Core rate, 0.5x acc regs),
//       allowing gz=1 up to C_out=128 (zero duplicate warping on wide blocks!).
// =========================================================================

__device__ __forceinline__ uint32_t blend4_h2(
    uint32_t ua, uint32_t ub, uint32_t uc, uint32_t ud,
    __half2 w00, __half2 w10, __half2 w01, __half2 w11)
{
    __half2 r = __hmul2(w00, *reinterpret_cast<const __half2*>(&ua));
    r = __hfma2(w10, *reinterpret_cast<const __half2*>(&ub), r);
    r = __hfma2(w01, *reinterpret_cast<const __half2*>(&uc), r);
    r = __hfma2(w11, *reinterpret_cast<const __half2*>(&ud), r);
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ void fetch_u2_x3_h2(
    const uint2* __restrict__ p, const TapU32& t, __half2& rg_out, __half& b_out)
{
    const uint2 a = __ldg(p + t.o00);
    const uint2 b = __ldg(p + t.o10);
    const uint2 c = __ldg(p + t.o01);
    const uint2 d = __ldg(p + t.o11);
    const __half2 w00 = __float2half2_rn(t.w00);
    const __half2 w10 = __float2half2_rn(t.w10);
    const __half2 w01 = __float2half2_rn(t.w01);
    const __half2 w11 = __float2half2_rn(t.w11);
    const uint32_t rg_u = blend4_h2(a.x, b.x, c.x, d.x, w00, w10, w01, w11);
    const uint32_t b0_u = blend4_h2(a.y, b.y, c.y, d.y, w00, w10, w01, w11);
    rg_out = *reinterpret_cast<const __half2*>(&rg_u);
    b_out = __low2half(*reinterpret_cast<const __half2*>(&b0_u));
}

__device__ __forceinline__ void fetch_u2_x4_h2(
    const uint2* __restrict__ p, const TapU32& t, uint32_t out_u32[2])
{
    const uint2 a = __ldg(p + t.o00);
    const uint2 b = __ldg(p + t.o10);
    const uint2 c = __ldg(p + t.o01);
    const uint2 d = __ldg(p + t.o11);
    const __half2 w00 = __float2half2_rn(t.w00);
    const __half2 w10 = __float2half2_rn(t.w10);
    const __half2 w01 = __float2half2_rn(t.w01);
    const __half2 w11 = __float2half2_rn(t.w11);
    out_u32[0] = blend4_h2(a.x, b.x, c.x, d.x, w00, w10, w01, w11);
    out_u32[1] = blend4_h2(a.y, b.y, c.y, d.y, w00, w10, w01, w11);
}

__device__ __forceinline__ void fetch_u4_x8_h2(
    const uint4* __restrict__ p, const TapU32& t, uint32_t out_u32[4])
{
    const uint4 a = __ldg(p + t.o00);
    const uint4 b = __ldg(p + t.o10);
    const uint4 c = __ldg(p + t.o01);
    const uint4 d = __ldg(p + t.o11);
    const __half2 w00 = __float2half2_rn(t.w00);
    const __half2 w10 = __float2half2_rn(t.w10);
    const __half2 w01 = __float2half2_rn(t.w01);
    const __half2 w11 = __float2half2_rn(t.w11);
    out_u32[0] = blend4_h2(a.x, b.x, c.x, d.x, w00, w10, w01, w11);
    out_u32[1] = blend4_h2(a.y, b.y, c.y, d.y, w00, w10, w01, w11);
    out_u32[2] = blend4_h2(a.z, b.z, c.z, d.z, w00, w10, w01, w11);
    out_u32[3] = blend4_h2(a.w, b.w, c.w, d.w, w00, w10, w01, w11);
}

__device__ __forceinline__ void fetch_u2_x4_box2x2_h2(
    const uint2* __restrict__ p, const Tap3x3U32& t, uint32_t out_u32[2])
{
    __half2 r0 = __float2half2_rn(0.0f), r1 = __float2half2_rn(0.0f);
    #pragma unroll 1
    for (int r = 0; r < 3; ++r) {
        const uint32_t base = t.row[r];
        const float wy = t.wy[r];
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const uint2 v = __ldg(p + base + t.x[c]);
            const __half2 k = __float2half2_rn(wy * t.wx[c]);
            r0 = __hfma2(k, *reinterpret_cast<const __half2*>(&v.x), r0);
            r1 = __hfma2(k, *reinterpret_cast<const __half2*>(&v.y), r1);
        }
    }
    out_u32[0] = *reinterpret_cast<const uint32_t*>(&r0);
    out_u32[1] = *reinterpret_cast<const uint32_t*>(&r1);
}

__device__ __forceinline__ void fetch_u4_x8_box2x2_h2(
    const uint4* __restrict__ p, const Tap3x3U32& t, uint32_t out_u32[4])
{
    __half2 r0 = __float2half2_rn(0.0f), r1 = __float2half2_rn(0.0f);
    __half2 r2 = __float2half2_rn(0.0f), r3 = __float2half2_rn(0.0f);
    #pragma unroll 1
    for (int r = 0; r < 3; ++r) {
        const uint32_t base = t.row[r];
        const float wy = t.wy[r];
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const uint4 v = __ldg(p + base + t.x[c]);
            const __half2 k = __float2half2_rn(wy * t.wx[c]);
            r0 = __hfma2(k, *reinterpret_cast<const __half2*>(&v.x), r0);
            r1 = __hfma2(k, *reinterpret_cast<const __half2*>(&v.y), r1);
            r2 = __hfma2(k, *reinterpret_cast<const __half2*>(&v.z), r2);
            r3 = __hfma2(k, *reinterpret_cast<const __half2*>(&v.w), r3);
        }
    }
    out_u32[0] = *reinterpret_cast<const uint32_t*>(&r0);
    out_u32[1] = *reinterpret_cast<const uint32_t*>(&r1);
    out_u32[2] = *reinterpret_cast<const uint32_t*>(&r2);
    out_u32[3] = *reinterpret_cast<const uint32_t*>(&r3);
}

// Compact coarse tile: flow[4] in exact FP32, mask+feat[8] packed in half2[5]
__device__ __forceinline__ void load_coarse_compact_smem(
    float s_cfl[6][18][4],
    uint32_t s_cmf[6][18][5],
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
        float* fl_dst = s_cfl[cr][cc];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float v = f16_to_f32(__ldg(b_prev_out + (uint32_t)c * HWb + bidx)) * df_scale;
            if (flow_prev != nullptr) v += f16_to_f32(__ldg(flow_prev + (uint32_t)c * HWb + bidx));
            fl_dst[c] = v;
        }
        uint32_t* mf_dst = s_cmf[cr][cc];
        const uint16_t m_h = __ldg(b_prev_out + 4u * HWb + bidx);
        mf_dst[0] = (uint32_t)m_h;
        if (c_feat == 8) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint16_t h0 = __ldg(b_prev_out + (uint32_t)(5 + 2 * j) * HWb + bidx);
                const uint16_t h1 = __ldg(b_prev_out + (uint32_t)(6 + 2 * j) * HWb + bidx);
                mf_dst[1 + j] = (uint32_t)h0 | ((uint32_t)h1 << 16);
            }
        }
    }
}

__device__ __forceinline__ float interp_cfl(const float s_cfl[6][18][4], const CoarseTap& t, int ch) {
    return t.w00 * s_cfl[t.r0][t.c0][ch]
         + t.w10 * s_cfl[t.r0][t.c1][ch]
         + t.w01 * s_cfl[t.r1][t.c0][ch]
         + t.w11 * s_cfl[t.r1][t.c1][ch];
}

__device__ __forceinline__ uint32_t interp_cmf_h2(const uint32_t s_cmf[6][18][5], const CoarseTap& t, int idx) {
    return blend4_h2(
        s_cmf[t.r0][t.c0][idx], s_cmf[t.r0][t.c1][idx],
        s_cmf[t.r1][t.c0][idx], s_cmf[t.r1][t.c1][idx],
        __float2half2_rn(t.w00), __float2half2_rn(t.w10),
        __float2half2_rn(t.w01), __float2half2_rn(t.w11));
}

template <int NT_PER_WARP, int N_KT>
__device__ __forceinline__ void mma_s2_pass_f16(
    uint32_t acc[NT_PER_WARP][2],
    const uint32_t s_in[9][33][20],
    const uint32_t* __restrict__ w_coal,
    int kt_start, int Nt_total, int nt_warp_base,
    int sr_base, int px, int kh_u32, int lane)
{
    #pragma unroll 1
    for (int dk = 0; dk < N_KT; ++dk) {
        const int k_off = dk << 3;
        const uint32_t* w_k = w_coal + (((kt_start + dk) * 9) * Nt_total + nt_warp_base) * 64;
        auto run_ky = [&](int ky) {
            const int sr = sr_base + ky;
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const int sc = (kx == 1) ? (17 + px) : (px + (kx >> 1));
                const uint32_t* w_tap = w_k + ((ky * 3 + kx) * Nt_total) * 64;
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, &s_in[sr][sc][k_off + kh_u32]);
                #pragma unroll
                for (int i = 0; i < NT_PER_WARP; ++i) {
                    if constexpr (NT_PER_WARP < 4) {
                        const uint32_t* w_i = w_tap + (i << 6);
                        mma_m16n8k16_f16(acc[i][0], acc[i][1], a0, a1, a2, a3,
                            __ldg(w_i + lane), __ldg(w_i + 32 + lane));
                    } else {
                        if (nt_warp_base + i < Nt_total) {
                            const uint32_t* w_i = w_tap + (i << 6);
                            mma_m16n8k16_f16(acc[i][0], acc[i][1], a0, a1, a2, a3,
                                __ldg(w_i + lane), __ldg(w_i + 32 + lane));
                        }
                    }
                }
            }
        };
        if constexpr (NT_PER_WARP >= 8) {
            #pragma unroll 1
            for (int ky = 0; ky < 3; ++ky) run_ky(ky);
        } else {
            #pragma unroll
            for (int ky = 0; ky < 3; ++ky) run_ky(ky);
        }
    }
}

template <int NT_PER_WARP>
__device__ __forceinline__ void emit_s2_out_f16(
    uint32_t acc[NT_PER_WARP][2],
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
        if constexpr (NT_PER_WARP >= 4) { if (ch0 >= C_out) break; }
        const float b0 = __ldg(bias_f32 + ch0);
        const float b1 = __ldg(bias_f32 + ch0 + 1);
        const float s0 = (prelu_f32 != nullptr) ? __ldg(prelu_f32 + ch0) : alpha;
        const float s1 = (prelu_f32 != nullptr) ? __ldg(prelu_f32 + ch0 + 1) : alpha;
        const int u_off = ch0 >> 1;
        if (ox_a < OW) {
            const float2 va = unpack_h2(acc[i][0]);
            reinterpret_cast<uint32_t*>(out_nhwc)[((size_t)oy * (size_t)OW + (size_t)ox_a) * (size_t)C_u32 + u_off] =
                pack_h2(apply_act_s(va.x + b0, s0), apply_act_s(va.y + b1, s1));
        }
        if (ox_b < OW) {
            const float2 vb = unpack_h2(acc[i][1]);
            reinterpret_cast<uint32_t*>(out_nhwc)[((size_t)oy * (size_t)OW + (size_t)ox_b) * (size_t)C_u32 + u_off] =
                pack_h2(apply_act_s(vb.x + b0, s0), apply_act_s(vb.y + b1, s1));
        }
    }
}

__device__ __forceinline__ void zero_s_in_16(uint32_t* dst_u32) {
    uint4* d4 = reinterpret_cast<uint4*>(dst_u32);
    d4[0] = make_uint4(0u, 0u, 0u, 0u);
    d4[1] = make_uint4(0u, 0u, 0u, 0u);
    d4[2] = make_uint4(0u, 0u, 0u, 0u);
    d4[3] = make_uint4(0u, 0u, 0u, 0u);
}

// --- c4 f16 single-wave (WARP_MODE: 0=nobox, 1=box, 2=mip2 half-res 4-tap) ---
template <int WARP_MODE, int NT_PER_WARP>
__device__ __forceinline__ void tc_fused_warp_conv0_c4_f16_impl(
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
    __shared__ __align__(16) uint32_t s_in[9][33][20];
    __shared__ float    s_cfl[6][18][4];
    __shared__ uint32_t s_cmf[6][18][5];

    load_coarse_compact_smem(s_cfl, s_cmf, flow_prev, b_prev_out, oy0, ox0, Hb, Wb, c_feat, df_scale, tid);
    __syncthreads();

    if (tid < 297) {
        const int sr = tid / 33;
        const int gc = tid - sr * 33;
        const int sc = (gc & 1) ? (17 + (gc >> 1)) : (gc >> 1);
        const int iy = (oy0 << 1) - 1 + sr;
        const int ix = (ox0 << 1) - 1 + gc;
        uint32_t* dst = s_in[sr][sc];
        if (iy < 0 || iy >= Ht || ix < 0 || ix >= Wt) {
            zero_s_in_16(dst);
        } else {
            const uint32_t HWt = (uint32_t)Ht * (uint32_t)Wt;
            const uint32_t idx = (uint32_t)iy * (uint32_t)Wt + (uint32_t)ix;
            const CoarseTap ct = make_coarse_tap(iy, ix, oy0, ox0, Hb, Wb);
            const bool write_fl = (blockIdx.z == 0 && flow_out != nullptr && sr >= 1 && gc >= 1);
            float fl[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float v = interp_cfl(s_cfl, ct, c);
                fl[c] = v;
                if (write_fl) flow_out[(uint32_t)c * HWt + idx] = f32_to_f16(v);
            }
            const float fx = (WARP_MODE != 0) ? (((float)ix + 0.5f) * ((float)W_full / (float)Wt) - 0.5f) : (float)ix;
            const float fy = (WARP_MODE != 0) ? (((float)iy + 0.5f) * ((float)H_full / (float)Ht) - 0.5f) : (float)iy;
            const float fl_sc = (WARP_MODE == 2) ? 0.5f : 1.0f;
            __half2 i0_rg, i1_rg; __half i0_b, i1_b;
            uint32_t g0[2], g1[2];
            {
                const float p0x = fx + fl[0] * fl_sc, p0y = fy + fl[1] * fl_sc;
                const TapU32 tap0 = make_tap(H_full, W_full, p0x, p0y);
                fetch_u2_x3_h2(img0, tap0, i0_rg, i0_b);
                if constexpr (WARP_MODE == 1) {
                    fetch_u2_x4_box2x2_h2(f0, make_tap3x3(H_full, W_full, p0x, p0y), g0);
                } else {
                    fetch_u2_x4_h2(f0, tap0, g0);
                }
            }
            dst[0] = *reinterpret_cast<const uint32_t*>(&i0_rg);
            dst[3] = g0[0];
            dst[4] = g0[1];
            {
                const float p1x = fx + fl[2] * fl_sc, p1y = fy + fl[3] * fl_sc;
                const TapU32 tap1 = make_tap(H_full, W_full, p1x, p1y);
                fetch_u2_x3_h2(img1, tap1, i1_rg, i1_b);
                if constexpr (WARP_MODE == 1) {
                    fetch_u2_x4_box2x2_h2(f1, make_tap3x3(H_full, W_full, p1x, p1y), g1);
                } else {
                    fetch_u2_x4_h2(f1, tap1, g1);
                }
            }
            const __half2 b0_r1 = __halves2half2(i0_b, __low2half(i1_rg));
            const __half2 g1_b1 = __halves2half2(__high2half(i1_rg), i1_b);
            const uint32_t m_u = interp_cmf_h2(s_cmf, ct, 0);
            const __half2 tm_h2 = __halves2half2(__float2half_rn(eval_t_param(params, ix, iy, Ht, Wt, idx)),
                                                 __low2half(*reinterpret_cast<const __half2*>(&m_u)));
            dst[1] = *reinterpret_cast<const uint32_t*>(&b0_r1);
            dst[2] = *reinterpret_cast<const uint32_t*>(&g1_b1);
            dst[5] = g1[0];
            dst[6] = g1[1];
            dst[7] = *reinterpret_cast<const uint32_t*>(&tm_h2);
            uint4* d4 = reinterpret_cast<uint4*>(dst);
            const float fs = (WARP_MODE != 0) ? flow_in_scale : 1.0f;
            if (c_feat == 8) {
                d4[2] = make_uint4(interp_cmf_h2(s_cmf, ct, 1), interp_cmf_h2(s_cmf, ct, 2),
                                   interp_cmf_h2(s_cmf, ct, 3), interp_cmf_h2(s_cmf, ct, 4));
                d4[3] = make_uint4(pack_h2(fl[0] * fs, fl[1] * fs), pack_h2(fl[2] * fs, fl[3] * fs), 0u, 0u);
            } else {
                d4[2] = make_uint4(pack_h2(fl[0] * fs, fl[1] * fs), pack_h2(fl[2] * fs, fl[3] * fs), 0u, 0u);
                d4[3] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    __syncthreads();

    if (wid >= 8) return;
    const int row_w = wid & 3, n_half = wid >> 2;
    const int oy = oy0 + row_w;
    const int Nt_total = C_out >> 3;
    const int nt_warp_base = (blockIdx.z * 2 + n_half) * NT_PER_WARP;
    if (oy >= OH || nt_warp_base >= Nt_total) return;

    const int px = lane & 15, kh_u32 = (lane >> 4) << 2;
    const int gid = lane >> 2, tg = lane & 3;
    uint32_t acc[NT_PER_WARP][2];
    #pragma unroll
    for (int i = 0; i < NT_PER_WARP; ++i) acc[i][0] = acc[i][1] = 0u;

    mma_s2_pass_f16<NT_PER_WARP, 2>(acc, s_in, w_coal, 0, Nt_total, nt_warp_base, row_w << 1, px, kh_u32, lane);
    emit_s2_out_f16<NT_PER_WARP>(acc, bias_f32, prelu_f32, out_nhwc, oy, ox0, OW, C_out, nt_warp_base, gid, tg, alpha);
}

// --- c8 f16 single-wave ---
template <int WARP_MODE, int NT_PER_WARP>
__device__ __forceinline__ void tc_fused_warp_conv0_c8_f16_impl(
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
    __shared__ __align__(16) uint32_t s_in[9][33][20];
    __shared__ float    s_cfl[6][18][4];
    __shared__ uint32_t s_cmf[6][18][5];

    load_coarse_compact_smem(s_cfl, s_cmf, flow_prev, b_prev_out, oy0, ox0, Hb, Wb, c_feat, df_scale, tid);
    __syncthreads();

    if (tid < 297) {
        const int sr = tid / 33;
        const int gc = tid - sr * 33;
        const int sc = (gc & 1) ? (17 + (gc >> 1)) : (gc >> 1);
        const int iy = (oy0 << 1) - 1 + sr;
        const int ix = (ox0 << 1) - 1 + gc;
        uint32_t* dst = s_in[sr][sc];
        if (iy < 0 || iy >= Ht || ix < 0 || ix >= Wt) {
            zero_s_in_16(dst);
        } else {
            const uint32_t HWt = (uint32_t)Ht * (uint32_t)Wt;
            const uint32_t idx = (uint32_t)iy * (uint32_t)Wt + (uint32_t)ix;
            const CoarseTap ct = make_coarse_tap(iy, ix, oy0, ox0, Hb, Wb);
            const bool write_fl = (blockIdx.z == 0 && flow_out != nullptr && sr >= 1 && gc >= 1);
            float fl[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float v = interp_cfl(s_cfl, ct, c);
                fl[c] = v;
                if (write_fl) flow_out[(uint32_t)c * HWt + idx] = f32_to_f16(v);
            }
            const float fx = (WARP_MODE != 0) ? (((float)ix + 0.5f) * ((float)W_full / (float)Wt) - 0.5f) : (float)ix;
            const float fy = (WARP_MODE != 0) ? (((float)iy + 0.5f) * ((float)H_full / (float)Ht) - 0.5f) : (float)iy;
            const float fl_sc = (WARP_MODE == 2) ? 0.5f : 1.0f;
            __half i0_b;
            {
                const float p0x = fx + fl[0] * fl_sc, p0y = fy + fl[1] * fl_sc;
                const TapU32 tap0 = make_tap(H_full, W_full, p0x, p0y);
                __half2 i0_rg;
                fetch_u2_x3_h2(img0, tap0, i0_rg, i0_b);
                uint32_t g0[4];
                if constexpr (WARP_MODE == 1) {
                    fetch_u4_x8_box2x2_h2(f0, make_tap3x3(H_full, W_full, p0x, p0y), g0);
                } else {
                    fetch_u4_x8_h2(f0, tap0, g0);
                }
                dst[0] = *reinterpret_cast<const uint32_t*>(&i0_rg);
                dst[3] = g0[0]; dst[4] = g0[1]; dst[5] = g0[2]; dst[6] = g0[3];
            }
            {
                const float p1x = fx + fl[2] * fl_sc, p1y = fy + fl[3] * fl_sc;
                const TapU32 tap1 = make_tap(H_full, W_full, p1x, p1y);
                __half2 i1_rg; __half i1_b;
                fetch_u2_x3_h2(img1, tap1, i1_rg, i1_b);
                uint32_t g1[4];
                if constexpr (WARP_MODE == 1) {
                    fetch_u4_x8_box2x2_h2(f1, make_tap3x3(H_full, W_full, p1x, p1y), g1);
                } else {
                    fetch_u4_x8_h2(f1, tap1, g1);
                }
                const __half2 b0_r1 = __halves2half2(i0_b, __low2half(i1_rg));
                const __half2 g1_b1 = __halves2half2(__high2half(i1_rg), i1_b);
                dst[1] = *reinterpret_cast<const uint32_t*>(&b0_r1);
                dst[2] = *reinterpret_cast<const uint32_t*>(&g1_b1);
                dst[7] = g1[0]; dst[8] = g1[1]; dst[9] = g1[2]; dst[10] = g1[3];
            }
            const uint32_t m_u = interp_cmf_h2(s_cmf, ct, 0);
            const __half2 tm_h2 = __halves2half2(__float2half_rn(eval_t_param(params, ix, iy, Ht, Wt, idx)),
                                                 __low2half(*reinterpret_cast<const __half2*>(&m_u)));
            dst[11] = *reinterpret_cast<const uint32_t*>(&tm_h2);
            uint4* d4 = reinterpret_cast<uint4*>(dst);
            if (c_feat == 8) {
                d4[3] = make_uint4(interp_cmf_h2(s_cmf, ct, 1), interp_cmf_h2(s_cmf, ct, 2),
                                   interp_cmf_h2(s_cmf, ct, 3), interp_cmf_h2(s_cmf, ct, 4));
            } else {
                const float fs = (WARP_MODE != 0) ? flow_in_scale : 1.0f;
                d4[3] = make_uint4(pack_h2(fl[0] * fs, fl[1] * fs), pack_h2(fl[2] * fs, fl[3] * fs), 0u, 0u);
            }
        }
    }
    __syncthreads();

    const int row_w = wid & 3, n_half = wid >> 2;
    const int oy = oy0 + row_w;
    const int Nt_total = C_out >> 3;
    const int nt_warp_base = (blockIdx.z * 2 + n_half) * NT_PER_WARP;
    const int px = lane & 15, kh_u32 = (lane >> 4) << 2;
    const int gid = lane >> 2, tg = lane & 3;
    const bool active = (wid < 8 && oy < OH && nt_warp_base < Nt_total);

    uint32_t acc[NT_PER_WARP][2];
    #pragma unroll
    for (int i = 0; i < NT_PER_WARP; ++i) acc[i][0] = acc[i][1] = 0u;

    if (active) {
        mma_s2_pass_f16<NT_PER_WARP, 2>(acc, s_in, w_coal, 0, Nt_total, nt_warp_base, row_w << 1, px, kh_u32, lane);
    }

    if (c_feat > 0) {
        __syncthreads();
        if (tid < 297) {
            const int sr = tid / 33;
            const int gc = tid - sr * 33;
            const int sc = (gc & 1) ? (17 + (gc >> 1)) : (gc >> 1);
            const int iy = (oy0 << 1) - 1 + sr;
            const int ix = (ox0 << 1) - 1 + gc;
            uint4* d4 = reinterpret_cast<uint4*>(s_in[sr][sc]);
            if (iy < 0 || iy >= Ht || ix < 0 || ix >= Wt) {
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            } else {
                const CoarseTap ct = make_coarse_tap(iy, ix, oy0, ox0, Hb, Wb);
                const float fs = (WARP_MODE != 0) ? flow_in_scale : 1.0f;
                d4[0] = make_uint4(
                    pack_h2(interp_cfl(s_cfl, ct, 0) * fs, interp_cfl(s_cfl, ct, 1) * fs),
                    pack_h2(interp_cfl(s_cfl, ct, 2) * fs, interp_cfl(s_cfl, ct, 3) * fs),
                    0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();
        if (active) {
            mma_s2_pass_f16<NT_PER_WARP, 1>(acc, s_in, w_coal, 2, Nt_total, nt_warp_base, row_w << 1, px, kh_u32, lane);
        }
    }

    if (!active) return;
    emit_s2_out_f16<NT_PER_WARP>(acc, bias_f32, prelu_f32, out_nhwc, oy, ox0, OW, C_out, nt_warp_base, gid, tg, alpha);
}

// --- c16 f16 single-wave ---
template <int WARP_MODE, int NT_PER_WARP>
__device__ __forceinline__ void tc_fused_warp_conv0_c16_f16_impl(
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
    __shared__ __align__(16) uint32_t s_in[9][33][20];
    __shared__ float    s_cfl[6][18][4];
    __shared__ uint32_t s_cmf[6][18][5];

    load_coarse_compact_smem(s_cfl, s_cmf, flow_prev, b_prev_out, oy0, ox0, Hb, Wb, c_feat, df_scale, tid);
    __syncthreads();

    if (tid < 297) {
        const int sr = tid / 33;
        const int gc = tid - sr * 33;
        const int sc = (gc & 1) ? (17 + (gc >> 1)) : (gc >> 1);
        const int iy = (oy0 << 1) - 1 + sr;
        const int ix = (ox0 << 1) - 1 + gc;
        uint32_t* dst = s_in[sr][sc];
        if (iy < 0 || iy >= Ht || ix < 0 || ix >= Wt) {
            zero_s_in_16(dst);
        } else {
            const uint32_t HWt = (uint32_t)Ht * (uint32_t)Wt;
            const uint32_t idx = (uint32_t)iy * (uint32_t)Wt + (uint32_t)ix;
            const CoarseTap ct = make_coarse_tap(iy, ix, oy0, ox0, Hb, Wb);
            const bool write_fl = (blockIdx.z == 0 && flow_out != nullptr && sr >= 1 && gc >= 1);
            float fl[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float v = interp_cfl(s_cfl, ct, c);
                fl[c] = v;
                if (write_fl) flow_out[(uint32_t)c * HWt + idx] = f32_to_f16(v);
            }
            const float fx = (WARP_MODE != 0) ? (((float)ix + 0.5f) * ((float)W_full / (float)Wt) - 0.5f) : (float)ix;
            const float fy = (WARP_MODE != 0) ? (((float)iy + 0.5f) * ((float)H_full / (float)Ht) - 0.5f) : (float)iy;
            const float fl_sc = (WARP_MODE == 2) ? 0.5f : 1.0f;
            __half2 i0_rg, i1_rg; __half i0_b, i1_b;
            if constexpr (WARP_MODE == 1) {
                const float p0x = fx + fl[0], p0y = fy + fl[1];
                const TapU32 tap0 = make_tap(H_full, W_full, p0x, p0y);
                fetch_u2_x3_h2(img0, tap0, i0_rg, i0_b);
                dst[0] = *reinterpret_cast<const uint32_t*>(&i0_rg);
                uint32_t g0[4];
                const Tap3x3U32 ft0 = make_tap3x3(H_full, W_full, p0x, p0y);
                fetch_u4_x8_box2x2_h2(f0a, ft0, g0);
                dst[3] = g0[0]; dst[4] = g0[1]; dst[5] = g0[2]; dst[6] = g0[3];
                fetch_u4_x8_box2x2_h2(f0b, ft0, g0);
                dst[7] = g0[0]; dst[8] = g0[1]; dst[9] = g0[2]; dst[10] = g0[3];
                const float p1x = fx + fl[2], p1y = fy + fl[3];
                const TapU32 tap1 = make_tap(H_full, W_full, p1x, p1y);
                fetch_u2_x3_h2(img1, tap1, i1_rg, i1_b);
                const __half2 b0_r1 = __halves2half2(i0_b, __low2half(i1_rg));
                const __half2 g1_b1 = __halves2half2(__high2half(i1_rg), i1_b);
                dst[1] = *reinterpret_cast<const uint32_t*>(&b0_r1);
                dst[2] = *reinterpret_cast<const uint32_t*>(&g1_b1);
                uint32_t g1a[4];
                fetch_u4_x8_box2x2_h2(f1a, make_tap3x3(H_full, W_full, p1x, p1y), g1a);
                dst[11] = g1a[0]; dst[12] = g1a[1]; dst[13] = g1a[2]; dst[14] = g1a[3];
                const uint32_t m_u = interp_cmf_h2(s_cmf, ct, 0);
                const __half2 tm_h2 = __halves2half2(__float2half_rn(eval_t_param(params, ix, iy, Ht, Wt, idx)),
                                                     __low2half(*reinterpret_cast<const __half2*>(&m_u)));
                dst[15] = *reinterpret_cast<const uint32_t*>(&tm_h2);
            } else {
                const float p0x = fx + fl[0] * fl_sc, p0y = fy + fl[1] * fl_sc;
                const float p1x = fx + fl[2] * fl_sc, p1y = fy + fl[3] * fl_sc;
                const TapU32 tap0 = make_tap(H_full, W_full, p0x, p0y);
                const TapU32 tap1 = make_tap(H_full, W_full, p1x, p1y);
                fetch_u2_x3_h2(img0, tap0, i0_rg, i0_b);
                fetch_u2_x3_h2(img1, tap1, i1_rg, i1_b);
                uint32_t g0a[4], g0b[4], g1a[4];
                fetch_u4_x8_h2(f0a, tap0, g0a);
                fetch_u4_x8_h2(f0b, tap0, g0b);
                fetch_u4_x8_h2(f1a, tap1, g1a);
                const __half2 b0_r1 = __halves2half2(i0_b, __low2half(i1_rg));
                const __half2 g1_b1 = __halves2half2(__high2half(i1_rg), i1_b);
                const uint32_t m_u = interp_cmf_h2(s_cmf, ct, 0);
                const __half2 tm_h2 = __halves2half2(__float2half_rn(eval_t_param(params, ix, iy, Ht, Wt, idx)),
                                                     __low2half(*reinterpret_cast<const __half2*>(&m_u)));
                uint4* d4 = reinterpret_cast<uint4*>(dst);
                d4[0] = make_uint4(*reinterpret_cast<const uint32_t*>(&i0_rg),
                                   *reinterpret_cast<const uint32_t*>(&b0_r1),
                                   *reinterpret_cast<const uint32_t*>(&g1_b1), g0a[0]);
                d4[1] = make_uint4(g0a[1], g0a[2], g0a[3], g0b[0]);
                d4[2] = make_uint4(g0b[1], g0b[2], g0b[3], g1a[0]);
                d4[3] = make_uint4(g1a[1], g1a[2], g1a[3], *reinterpret_cast<const uint32_t*>(&tm_h2));
            }
        }
    }
    __syncthreads();

    const int row_w = wid & 3, n_half = wid >> 2;
    const int oy = oy0 + row_w;
    const int Nt_total = C_out >> 3;
    const int nt_warp_base = (blockIdx.z * 2 + n_half) * NT_PER_WARP;
    const int px = lane & 15, kh_u32 = (lane >> 4) << 2;
    const int gid = lane >> 2, tg = lane & 3;
    const bool active = (wid < 8 && oy < OH && nt_warp_base < Nt_total);

    uint32_t acc[NT_PER_WARP][2];
    #pragma unroll
    for (int i = 0; i < NT_PER_WARP; ++i) acc[i][0] = acc[i][1] = 0u;

    if (active) {
        mma_s2_pass_f16<NT_PER_WARP, 2>(acc, s_in, w_coal, 0, Nt_total, nt_warp_base, row_w << 1, px, kh_u32, lane);
    }
    __syncthreads();

    if (tid < 297) {
        const int sr = tid / 33;
        const int gc = tid - sr * 33;
        const int sc = (gc & 1) ? (17 + (gc >> 1)) : (gc >> 1);
        const int iy = (oy0 << 1) - 1 + sr;
        const int ix = (ox0 << 1) - 1 + gc;
        uint32_t* dst = s_in[sr][sc];
        if (iy < 0 || iy >= Ht || ix < 0 || ix >= Wt) {
            zero_s_in_16(dst);
        } else {
            const CoarseTap ct = make_coarse_tap(iy, ix, oy0, ox0, Hb, Wb);
            const float fl0 = interp_cfl(s_cfl, ct, 0);
            const float fl1 = interp_cfl(s_cfl, ct, 1);
            const float fl2 = interp_cfl(s_cfl, ct, 2);
            const float fl3 = interp_cfl(s_cfl, ct, 3);
            const float fx = (WARP_MODE != 0) ? (((float)ix + 0.5f) * ((float)W_full / (float)Wt) - 0.5f) : (float)ix;
            const float fy = (WARP_MODE != 0) ? (((float)iy + 0.5f) * ((float)H_full / (float)Ht) - 0.5f) : (float)iy;
            const float fl_sc = (WARP_MODE == 2) ? 0.5f : 1.0f;
            const float p1x = fx + fl2 * fl_sc, p1y = fy + fl3 * fl_sc;
            uint32_t g1b[4];
            if constexpr (WARP_MODE == 1) {
                fetch_u4_x8_box2x2_h2(f1b, make_tap3x3(H_full, W_full, p1x, p1y), g1b);
            } else {
                fetch_u4_x8_h2(f1b, make_tap(H_full, W_full, p1x, p1y), g1b);
            }
            const float fs = (WARP_MODE != 0) ? flow_in_scale : 1.0f;
            uint4* d4 = reinterpret_cast<uint4*>(dst);
            d4[0] = make_uint4(g1b[0], g1b[1], g1b[2], g1b[3]);
            if (c_feat == 8) {
                d4[1] = make_uint4(interp_cmf_h2(s_cmf, ct, 1), interp_cmf_h2(s_cmf, ct, 2),
                                   interp_cmf_h2(s_cmf, ct, 3), interp_cmf_h2(s_cmf, ct, 4));
                d4[2] = make_uint4(pack_h2(fl0 * fs, fl1 * fs), pack_h2(fl2 * fs, fl3 * fs), 0u, 0u);
                d4[3] = make_uint4(0u, 0u, 0u, 0u);
            } else {
                d4[1] = make_uint4(pack_h2(fl0 * fs, fl1 * fs), pack_h2(fl2 * fs, fl3 * fs), 0u, 0u);
                d4[2] = make_uint4(0u, 0u, 0u, 0u);
                d4[3] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    __syncthreads();

    if (!active) return;
    mma_s2_pass_f16<NT_PER_WARP, 2>(acc, s_in, w_coal, 2, Nt_total, nt_warp_base, row_w << 1, px, kh_u32, lane);
    emit_s2_out_f16<NT_PER_WARP>(acc, bias_f32, prelu_f32, out_nhwc, oy, ox0, OW, C_out, nt_warp_base, gid, tg, alpha);
}

#define DEF_WARP_CONV0_C4_F16(SUFFIX, WMODE, NT, MIN_BLKS) \
extern "C" __global__ void __launch_bounds__(320, MIN_BLKS) tc_fused_warp_conv0_c4_f16_##SUFFIX( \
    const uint2* __restrict__ img0, const uint2* __restrict__ img1, \
    const uint2* __restrict__ f0,   const uint2* __restrict__ f1, \
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_prev_out, \
    const RifeSynthParams* __restrict__ params, const uint32_t* __restrict__ w_coal, \
    const float* __restrict__ bias_f32, const float* __restrict__ prelu_f32, \
    uint16_t* __restrict__ out_nhwc, uint16_t* __restrict__ flow_out, \
    int H_full, int W_full, int Hb, int Wb, int Ht, int Wt, \
    int C_out, int c_feat, float df_scale, float flow_in_scale, float alpha) \
{ tc_fused_warp_conv0_c4_f16_impl<WMODE, NT>(img0, img1, f0, f1, flow_prev, b_prev_out, params, \
    w_coal, bias_f32, prelu_f32, out_nhwc, flow_out, H_full, W_full, Hb, Wb, Ht, Wt, \
    C_out, c_feat, df_scale, flow_in_scale, alpha); }

#define DEF_WARP_CONV0_C8_F16(SUFFIX, WMODE, NT, MIN_BLKS) \
extern "C" __global__ void __launch_bounds__(320, MIN_BLKS) tc_fused_warp_conv0_c8_f16_##SUFFIX( \
    const uint2* __restrict__ img0, const uint2* __restrict__ img1, \
    const uint4* __restrict__ f0,   const uint4* __restrict__ f1, \
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_prev_out, \
    const RifeSynthParams* __restrict__ params, const uint32_t* __restrict__ w_coal, \
    const float* __restrict__ bias_f32, const float* __restrict__ prelu_f32, \
    uint16_t* __restrict__ out_nhwc, uint16_t* __restrict__ flow_out, \
    int H_full, int W_full, int Hb, int Wb, int Ht, int Wt, \
    int C_out, int c_feat, float df_scale, float flow_in_scale, float alpha) \
{ tc_fused_warp_conv0_c8_f16_impl<WMODE, NT>(img0, img1, f0, f1, flow_prev, b_prev_out, params, \
    w_coal, bias_f32, prelu_f32, out_nhwc, flow_out, H_full, W_full, Hb, Wb, Ht, Wt, \
    C_out, c_feat, df_scale, flow_in_scale, alpha); }

#define DEF_WARP_CONV0_C16_F16(SUFFIX, WMODE, NT, MIN_BLKS) \
extern "C" __global__ void __launch_bounds__(320, MIN_BLKS) tc_fused_warp_conv0_c16_f16_##SUFFIX( \
    const uint2* __restrict__ img0, const uint2* __restrict__ img1, \
    const uint4* __restrict__ f0a,  const uint4* __restrict__ f0b, \
    const uint4* __restrict__ f1a,  const uint4* __restrict__ f1b, \
    const uint16_t* __restrict__ flow_prev, const uint16_t* __restrict__ b_prev_out, \
    const RifeSynthParams* __restrict__ params, const uint32_t* __restrict__ w_coal, \
    const float* __restrict__ bias_f32, const float* __restrict__ prelu_f32, \
    uint16_t* __restrict__ out_nhwc, uint16_t* __restrict__ flow_out, \
    int H_full, int W_full, int Hb, int Wb, int Ht, int Wt, \
    int C_out, int c_feat, float df_scale, float flow_in_scale, float alpha) \
{ tc_fused_warp_conv0_c16_f16_impl<WMODE, NT>(img0, img1, f0a, f0b, f1a, f1b, flow_prev, b_prev_out, params, \
    w_coal, bias_f32, prelu_f32, out_nhwc, flow_out, H_full, W_full, Hb, Wb, Ht, Wt, \
    C_out, c_feat, df_scale, flow_in_scale, alpha); }

DEF_WARP_CONV0_C4_F16(nobox_nt1, 0, 1, NEO_LB_WARP_320_BASE)
DEF_WARP_CONV0_C4_F16(nobox_nt2, 0, 2, NEO_LB_WARP_320_BASE)
DEF_WARP_CONV0_C4_F16(nobox_nt4, 0, 4, 2)
DEF_WARP_CONV0_C4_F16(box_nt1,   1, 1, NEO_LB_WARP_320_BASE)
DEF_WARP_CONV0_C4_F16(box_nt2,   1, 2, NEO_LB_WARP_320_HI)
DEF_WARP_CONV0_C4_F16(box_nt3,   1, 3, NEO_LB_WARP_320_HI)
DEF_WARP_CONV0_C4_F16(box_nt4,   1, 4, 2)
DEF_WARP_CONV0_C4_F16(box_nt6,   1, 6, 2)
DEF_WARP_CONV0_C4_F16(box_nt8,   1, 8, NEO_LB_WARP_320_C4_8)
DEF_WARP_CONV0_C4_F16(mip2_nt1,  2, 1, NEO_LB_WARP_320_BASE)
DEF_WARP_CONV0_C4_F16(mip2_nt2,  2, 2, NEO_LB_WARP_320_BASE)
DEF_WARP_CONV0_C4_F16(mip2_nt3,  2, 3, NEO_LB_WARP_320_MD)
DEF_WARP_CONV0_C4_F16(mip2_nt4,  2, 4, 2)
DEF_WARP_CONV0_C4_F16(mip2_nt6,  2, 6, 2)
DEF_WARP_CONV0_C4_F16(mip2_nt8,  2, 8, NEO_LB_WARP_320_C4_8)

DEF_WARP_CONV0_C8_F16(nobox_nt1, 0, 1, NEO_LB_WARP_320_BASE)
DEF_WARP_CONV0_C8_F16(nobox_nt2, 0, 2, NEO_LB_WARP_320_BASE)
DEF_WARP_CONV0_C8_F16(nobox_nt4, 0, 4, 2)
DEF_WARP_CONV0_C8_F16(box_nt1,   1, 1, NEO_LB_WARP_320_BASE)
DEF_WARP_CONV0_C8_F16(box_nt2,   1, 2, 2)
DEF_WARP_CONV0_C8_F16(box_nt3,   1, 3, 2)
DEF_WARP_CONV0_C8_F16(box_nt4,   1, 4, NEO_LB_WARP_320_MD)
DEF_WARP_CONV0_C8_F16(box_nt6,   1, 6, NEO_LB_WARP_320_C16_6)
DEF_WARP_CONV0_C8_F16(box_nt8,   1, 8, NEO_LB_WARP_320_C16_6)
DEF_WARP_CONV0_C8_F16(mip2_nt1,  2, 1, NEO_LB_WARP_320_BASE)
DEF_WARP_CONV0_C8_F16(mip2_nt2,  2, 2, NEO_LB_WARP_320_BASE)
DEF_WARP_CONV0_C8_F16(mip2_nt3,  2, 3, NEO_LB_WARP_320_HI)
DEF_WARP_CONV0_C8_F16(mip2_nt4,  2, 4, 2)
DEF_WARP_CONV0_C8_F16(mip2_nt6,  2, 6, NEO_LB_WARP_320_MD)
DEF_WARP_CONV0_C8_F16(mip2_nt8,  2, 8, NEO_LB_WARP_320_C16_6)

DEF_WARP_CONV0_C16_F16(nobox_nt1, 0, 1, NEO_LB_WARP_320_HI)
DEF_WARP_CONV0_C16_F16(nobox_nt2, 0, 2, NEO_LB_WARP_320_HI)
DEF_WARP_CONV0_C16_F16(nobox_nt4, 0, 4, 2)
DEF_WARP_CONV0_C16_F16(box_nt1,   1, 1, NEO_LB_WARP_320_MD)
DEF_WARP_CONV0_C16_F16(box_nt2,   1, 2, NEO_LB_WARP_320_MD)
DEF_WARP_CONV0_C16_F16(box_nt3,   1, 3, NEO_LB_WARP_320_MD)
DEF_WARP_CONV0_C16_F16(box_nt4,   1, 4, NEO_LB_WARP_320_MD)
DEF_WARP_CONV0_C16_F16(box_nt6,   1, 6, NEO_LB_WARP_320_C16_6)
DEF_WARP_CONV0_C16_F16(box_nt8,   1, 8, 1)
DEF_WARP_CONV0_C16_F16(mip2_nt1,  2, 1, NEO_LB_WARP_320_HI)
DEF_WARP_CONV0_C16_F16(mip2_nt2,  2, 2, NEO_LB_WARP_320_HI)
DEF_WARP_CONV0_C16_F16(mip2_nt3,  2, 3, NEO_LB_WARP_320_MD)
DEF_WARP_CONV0_C16_F16(mip2_nt4,  2, 4, NEO_LB_WARP_320_MD)
DEF_WARP_CONV0_C16_F16(mip2_nt6,  2, 6, NEO_LB_WARP_320_C16_6)
DEF_WARP_CONV0_C16_F16(mip2_nt8,  2, 8, 1)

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
extern "C" __global__ void NEO_LB_S2_GEN_F32 tc_conv3x3_s2_general(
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
// PRIMITIVE 3-F16 (sm_80+): FusedConv3x3_s2 with de-interleaved SMEM + cp.async + ldmatrix.x4 + f16 MMA
// =========================================================================

extern "C" __global__ void NEO_LB_S2_16TO32_F16 tc_conv3x3_s2_16to32_f16(
    const uint16_t* __restrict__ in_nhwc,
    const uint32_t* __restrict__ w_coal, // [1, 9, 4, 64]
    const float* __restrict__ bias_f32, const float* __restrict__ prelu_f32,
    uint16_t* __restrict__ out_nhwc, int IH, int IW, float alpha)
{
    const int OH = IH >> 1, OW = IW >> 1;
    const int ox0 = blockIdx.x * 16, oy0 = blockIdx.y * 4;
    if (ox0 >= OW || oy0 >= OH) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ __align__(16) uint32_t s_in[9][33][12]; // 14,256 B, 0-bank-conflict ldmatrix.x4
    const int iy0 = (oy0 << 1) - 1, ix0 = (ox0 << 1) - 1;
    const uint4* in_u4 = reinterpret_cast<const uint4*>(in_nhwc);

    for (int q = tid; q < 9 * 33 * 2; q += 128) {
        const int p = q >> 1, v = q & 1;
        const int sr = p / 33, gc = p - sr * 33;
        const int sc = (gc & 1) ? (17 + (gc >> 1)) : (gc >> 1);
        const int iy = iy0 + sr, ix = ix0 + gc;
        const bool ok = (iy >= 0 && iy < IH && ix >= 0 && ix < IW);
        cp_async_16_zfill(&s_in[sr][sc][v << 2],
            ok ? (in_u4 + ((size_t)iy * (size_t)IW + (size_t)ix) * 2 + v) : in_u4, ok);
    }
    cp_async_wait_all();
    __syncthreads();

    const int oy = oy0 + wid;
    if (oy >= OH) return;
    const int px = lane & 15, kh_u32 = (lane >> 4) << 2;
    const int gid = lane >> 2, tg = lane & 3;
    uint32_t acc[4][2] = {{0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}};

    const int sr_base = wid << 1;
    #pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
        const int sr = sr_base + ky;
        #pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
            const int sc = (kx == 1) ? (17 + px) : (px + (kx >> 1));
            const uint32_t* w_tap = w_coal + ((ky * 3 + kx) * 4) * 64;
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &s_in[sr][sc][kh_u32]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const uint32_t* w_i = w_tap + (nt << 6);
                mma_m16n8k16_f16(acc[nt][0], acc[nt][1], a0, a1, a2, a3, __ldg(w_i + lane), __ldg(w_i + 32 + lane));
            }
        }
    }
    emit_s2_out_f16<4>(acc, bias_f32, prelu_f32, out_nhwc, oy, ox0, OW, 32, 0, gid, tg, alpha);
}

template <int C_OUT>
__device__ __forceinline__ void tc_conv3x3_s2_32toN_f16_impl(
    const uint16_t* __restrict__ in_nhwc,
    const uint32_t* __restrict__ w_coal, // [2, 9, C_OUT/8, 64]
    const float* __restrict__ bias_f32, const float* __restrict__ prelu_f32,
    uint16_t* __restrict__ out_nhwc, int IH, int IW, float alpha)
{
    constexpr int NT_TOTAL = C_OUT / 8;
    constexpr int NT_HALF = NT_TOTAL / 2;

    const int OH = IH >> 1, OW = IW >> 1;
    const int ox0 = blockIdx.x * 16, oy0 = blockIdx.y * 4;
    if (ox0 >= OW || oy0 >= OH) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ __align__(16) uint32_t s_in[9][33][20];
    const uint4* in_u4 = reinterpret_cast<const uint4*>(in_nhwc);
    const int iy0 = (oy0 << 1) - 1, ix0 = (ox0 << 1) - 1;

    for (int q = tid; q < 9 * 33 * 4; q += 256) {
        const int p = q >> 2, v = q & 3;
        const int sr = p / 33, gc = p - sr * 33;
        const int sc = (gc & 1) ? (17 + (gc >> 1)) : (gc >> 1);
        const int iy = iy0 + sr, ix = ix0 + gc;
        const bool ok = (iy >= 0 && iy < IH && ix >= 0 && ix < IW);
        cp_async_16_zfill(&s_in[sr][sc][v << 2],
            ok ? (in_u4 + ((size_t)iy * (size_t)IW + (size_t)ix) * 4 + v) : in_u4, ok);
    }
    cp_async_wait_all();
    __syncthreads();

    const int row_w = wid & 3, n_half = wid >> 2;
    const int oy = oy0 + row_w;
    if (oy >= OH) return;
    const int px = lane & 15, kh_u32 = (lane >> 4) << 2;
    const int gid = lane >> 2, tg = lane & 3;
    const int nt_warp_base = n_half * NT_HALF;

    uint32_t acc[NT_HALF][2];
    #pragma unroll
    for (int i = 0; i < NT_HALF; ++i) acc[i][0] = acc[i][1] = 0u;

    mma_s2_pass_f16<NT_HALF, 2>(acc, s_in, w_coal, 0, NT_TOTAL, nt_warp_base, row_w << 1, px, kh_u32, lane);
    emit_s2_out_f16<NT_HALF>(acc, bias_f32, prelu_f32, out_nhwc, oy, ox0, OW, C_OUT, nt_warp_base, gid, tg, alpha);
}

extern "C" __global__ void NEO_LB_S2_32TON_F16 tc_conv3x3_s2_32to48_f16(
    const uint16_t* __restrict__ in_nhwc, const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, const float* __restrict__ prelu_f32,
    uint16_t* __restrict__ out_nhwc, int IH, int IW, float alpha)
{ tc_conv3x3_s2_32toN_f16_impl<48>(in_nhwc, w_coal, bias_f32, prelu_f32, out_nhwc, IH, IW, alpha); }

extern "C" __global__ void NEO_LB_S2_32TON_F16 tc_conv3x3_s2_32to64_f16(
    const uint16_t* __restrict__ in_nhwc, const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, const float* __restrict__ prelu_f32,
    uint16_t* __restrict__ out_nhwc, int IH, int IW, float alpha)
{ tc_conv3x3_s2_32toN_f16_impl<64>(in_nhwc, w_coal, bias_f32, prelu_f32, out_nhwc, IH, IW, alpha); }

// Universal Conv3x3 s=2 f16 (32ch/CTA: 2 N-tiles/warp -> high CTA count & <=64 regs for coarse blocks!)
// Grid: ((OW+15)/16, (OH+3)/4, (C_out+31)/32), Block: 256
extern "C" __global__ void NEO_LB_S2_GEN32_F16 tc_conv3x3_s2_general_32_f16(
    const uint16_t* __restrict__ in_nhwc,
    const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, const float* __restrict__ prelu_f32,
    uint16_t* __restrict__ out_nhwc,
    int IH, int IW, int C_in, int C_out, float alpha)
{
    const int OH = IH >> 1, OW = IW >> 1;
    int bx, by;
    swizzle_xy_4(bx, by);
    const int ox0 = bx * 16, oy0 = by * 4;
    if (ox0 >= OW || oy0 >= OH) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ __align__(16) uint32_t s_in[9][33][20];
    const uint4* in_u4 = reinterpret_cast<const uint4*>(in_nhwc);
    const int Cin_u4 = C_in >> 3;
    const int Nt_total = C_out >> 3;
    const int iy0 = (oy0 << 1) - 1, ix0 = (ox0 << 1) - 1;

    const int row_w = wid & 3, n_half = wid >> 2;
    const int oy = oy0 + row_w;
    const int nt_warp_base = (blockIdx.z * 2 + n_half) * 2;
    const int px = lane & 15, kh_u32 = (lane >> 4) << 2;
    const int gid = lane >> 2, tg = lane & 3;
    const bool active = (oy < OH && nt_warp_base < Nt_total);

    uint32_t acc[2][2] = {{0u, 0u}, {0u, 0u}};

    for (int k_base_u4 = 0; k_base_u4 < Cin_u4; k_base_u4 += 4) {
        const bool full32 = (Cin_u4 - k_base_u4) >= 4;
        if (full32) {
            for (int q = tid; q < 9 * 33 * 4; q += 256) {
                const int p = q >> 2, v = q & 3;
                const int sr = p / 33, gc = p - sr * 33;
                const int sc = (gc & 1) ? (17 + (gc >> 1)) : (gc >> 1);
                const int iy = iy0 + sr, ix = ix0 + gc;
                const bool ok = (iy >= 0 && iy < IH && ix >= 0 && ix < IW);
                cp_async_16_zfill(&s_in[sr][sc][v << 2],
                    ok ? (in_u4 + ((size_t)iy * (size_t)IW + (size_t)ix) * (size_t)Cin_u4 + (k_base_u4 + v)) : in_u4, ok);
            }
        } else {
            for (int q = tid; q < 9 * 33 * 2; q += 256) {
                const int p = q >> 1, v = q & 1;
                const int sr = p / 33, gc = p - sr * 33;
                const int sc = (gc & 1) ? (17 + (gc >> 1)) : (gc >> 1);
                const int iy = iy0 + sr, ix = ix0 + gc;
                const bool ok = (iy >= 0 && iy < IH && ix >= 0 && ix < IW);
                cp_async_16_zfill(&s_in[sr][sc][v << 2],
                    ok ? (in_u4 + ((size_t)iy * (size_t)IW + (size_t)ix) * (size_t)Cin_u4 + (k_base_u4 + v)) : in_u4, ok);
            }
        }
        cp_async_wait_all();
        __syncthreads();

        if (active) {
            const int kt_base = k_base_u4 >> 1;
            if (full32) {
                mma_s2_pass_f16<2, 2>(acc, s_in, w_coal, kt_base, Nt_total, nt_warp_base, row_w << 1, px, kh_u32, lane);
            } else {
                mma_s2_pass_f16<2, 1>(acc, s_in, w_coal, kt_base, Nt_total, nt_warp_base, row_w << 1, px, kh_u32, lane);
            }
        }
        __syncthreads();
    }

    if (!active) return;
    emit_s2_out_f16<2>(acc, bias_f32, prelu_f32, out_nhwc, oy, ox0, OW, C_out, nt_warp_base, gid, tg, alpha);
}

// Universal Conv3x3 s=2 f16: 64 output channels/CTA (4 N-tiles/warp -> 2x less input traffic on large spatial!)
// Grid: ((OW+15)/16, (OH+3)/4, (C_out+63)/64), Block: 256
extern "C" __global__ void NEO_LB_S2_GEN_F16 tc_conv3x3_s2_general_f16(
    const uint16_t* __restrict__ in_nhwc,
    const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, const float* __restrict__ prelu_f32,
    uint16_t* __restrict__ out_nhwc,
    int IH, int IW, int C_in, int C_out, float alpha)
{
    const int OH = IH >> 1, OW = IW >> 1;
    int bx, by;
    swizzle_xy_4(bx, by);
    const int ox0 = bx * 16, oy0 = by * 4;
    if (ox0 >= OW || oy0 >= OH) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ __align__(16) uint32_t s_in[9][33][20];
    const uint4* in_u4 = reinterpret_cast<const uint4*>(in_nhwc);
    const int Cin_u4 = C_in >> 3;
    const int Nt_total = C_out >> 3;
    const int iy0 = (oy0 << 1) - 1, ix0 = (ox0 << 1) - 1;

    const int row_w = wid & 3, n_half = wid >> 2;
    const int oy = oy0 + row_w;
    const int nt_warp_base = (blockIdx.z * 2 + n_half) * 4;
    const int px = lane & 15, kh_u32 = (lane >> 4) << 2;
    const int gid = lane >> 2, tg = lane & 3;
    const bool active = (oy < OH && nt_warp_base < Nt_total);

    uint32_t acc[4][2] = {{0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}};

    #pragma unroll 1
    for (int k_base_u4 = 0; k_base_u4 < Cin_u4; k_base_u4 += 4) {
        const bool full32 = (Cin_u4 - k_base_u4) >= 4;
        if (full32) {
            for (int q = tid; q < 9 * 33 * 4; q += 256) {
                const int p = q >> 2, v = q & 3;
                const int sr = p / 33, gc = p - sr * 33;
                const int sc = (gc & 1) ? (17 + (gc >> 1)) : (gc >> 1);
                const int iy = iy0 + sr, ix = ix0 + gc;
                const bool ok = (iy >= 0 && iy < IH && ix >= 0 && ix < IW);
                cp_async_16_zfill(&s_in[sr][sc][v << 2],
                    ok ? (in_u4 + ((size_t)iy * (size_t)IW + (size_t)ix) * (size_t)Cin_u4 + (k_base_u4 + v)) : in_u4, ok);
            }
        } else {
            for (int q = tid; q < 9 * 33 * 2; q += 256) {
                const int p = q >> 1, v = q & 1;
                const int sr = p / 33, gc = p - sr * 33;
                const int sc = (gc & 1) ? (17 + (gc >> 1)) : (gc >> 1);
                const int iy = iy0 + sr, ix = ix0 + gc;
                const bool ok = (iy >= 0 && iy < IH && ix >= 0 && ix < IW);
                cp_async_16_zfill(&s_in[sr][sc][v << 2],
                    ok ? (in_u4 + ((size_t)iy * (size_t)IW + (size_t)ix) * (size_t)Cin_u4 + (k_base_u4 + v)) : in_u4, ok);
            }
        }
        cp_async_wait_all();
        __syncthreads();

        if (active) {
            const int kt_base = k_base_u4 >> 1;
            const int n_kt = full32 ? 2 : 1;
            #pragma unroll 1
            for (int dk = 0; dk < n_kt; ++dk) {
                const int k_off = dk << 3;
                const uint32_t* w_k = w_coal + (((kt_base + dk) * 9) * Nt_total + nt_warp_base) * 64;
                #pragma unroll 1
                for (int ky = 0; ky < 3; ++ky) {
                    const int sr = (row_w << 1) + ky;
                    #pragma unroll
                    for (int kx = 0; kx < 3; ++kx) {
                        const int sc = (kx == 1) ? (17 + px) : (px + (kx >> 1));
                        const uint32_t* w_tap = w_k + ((ky * 3 + kx) * Nt_total) * 64;
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3, &s_in[sr][sc][k_off + kh_u32]);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            if (nt_warp_base + i < Nt_total) {
                                const uint32_t* w_i = w_tap + (i << 6);
                                mma_m16n8k16_f16(acc[i][0], acc[i][1], a0, a1, a2, a3,
                                    __ldg(w_i + lane), __ldg(w_i + 32 + lane));
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!active) return;
    emit_s2_out_f16<4>(acc, bias_f32, prelu_f32, out_nhwc, oy, ox0, OW, C_out, nt_warp_base, gid, tg, alpha);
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
// PRIMITIVE 4-F16 (sm_80+ RTX 30/40/50 & L4/A100/H100 ONLY):
//   FP16-accumulate MMA (2x GeForce/Ada Tensor Core rate, 0.5x acc regs)
//   + ldmatrix.sync.aligned.m8n8.x4 + cp.async.cg.shared.global
//   + FP32 epilogue (bias + skip + LeakyReLU).
//   Warp coordinates, FusedWarpConv0, LastConv and FinalBlend remain FP32.
// =========================================================================

// 4-F16-A: C=16, no skip, 8x16, 128t (cp.async + ldmatrix.x4 + f16 MMA)
extern "C" __global__ void NEO_LB_S1_16_F16 tc_conv3x3_s1_16_f16(
    const uint16_t* __restrict__ in_nhwc,
    const uint32_t* __restrict__ w_coal, // [1, 9, 2, 64]
    const float* __restrict__ bias_f32,
    uint16_t* __restrict__ out_nhwc, int H, int W, float alpha)
{
    const int x0 = blockIdx.x * 16, y0 = blockIdx.y * 8;
    if (x0 >= W || y0 >= H) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ __align__(16) uint32_t s_in[10][18][12]; // 48B/pixel (16B-aligned, zero bank conflict)
    const uint4* in_u4 = reinterpret_cast<const uint4*>(in_nhwc);

    for (int q = tid; q < 10 * 18 * 2; q += 128) {
        const int p = q >> 1, v = q & 1;
        const int sr = p / 18, sc = p - sr * 18;
        const int iy = y0 + sr - 1, ix = x0 + sc - 1;
        const bool ok = (iy >= 0 && iy < H && ix >= 0 && ix < W);
        cp_async_16_zfill(&s_in[sr][sc][v << 2], ok ? (in_u4 + ((size_t)iy * (size_t)W + (size_t)ix) * 2 + v) : in_u4, ok);
    }
    cp_async_wait_all();
    __syncthreads();

    const int r0 = wid << 1, r1 = r0 + 1;
    const int oy0 = y0 + r0, oy1 = y0 + r1;
    if (oy0 >= H) return;
    const int px = lane & 15, kh_u32 = (lane >> 4) << 2;
    const int gid = lane >> 2, tg = lane & 3;

    uint32_t acc0[2][2] = {{0u, 0u}, {0u, 0u}};
    uint32_t acc1[2][2] = {{0u, 0u}, {0u, 0u}};

    #pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
        const int sr0 = r0 + ky, sr1 = r1 + ky;
        #pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
            const uint32_t* w_tap = w_coal + ((ky * 3 + kx) * 2) * 64;
            uint32_t p0_a0, p0_a1, p0_a2, p0_a3;
            uint32_t p1_a0, p1_a1, p1_a2, p1_a3;
            ldmatrix_x4(p0_a0, p0_a1, p0_a2, p0_a3, &s_in[sr0][px + kx][kh_u32]);
            ldmatrix_x4(p1_a0, p1_a1, p1_a2, p1_a3, &s_in[sr1][px + kx][kh_u32]);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint32_t* w_i = w_tap + (i << 6);
                const uint32_t b0 = __ldg(w_i + lane), b1 = __ldg(w_i + 32 + lane);
                mma_m16n8k16_f16(acc0[i][0], acc0[i][1], p0_a0, p0_a1, p0_a2, p0_a3, b0, b1);
                mma_m16n8k16_f16(acc1[i][0], acc1[i][1], p1_a0, p1_a1, p1_a2, p1_a3, b0, b1);
            }
        }
    }

    const int ox_a = x0 + gid, ox_b = x0 + gid + 8;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int ch0 = i * 8 + (tg << 1);
        const float bv0 = __ldg(bias_f32 + ch0), bv1 = __ldg(bias_f32 + ch0 + 1);
        const int idx_u = i * 4 + tg;
        const float2 r0a = unpack_h2(acc0[i][0]), r0b = unpack_h2(acc0[i][1]);
        const float2 r1a = unpack_h2(acc1[i][0]), r1b = unpack_h2(acc1[i][1]);
        if (ox_a < W) {
            reinterpret_cast<uint32_t*>(out_nhwc)[((size_t)oy0 * (size_t)W + (size_t)ox_a) * 8 + idx_u] =
                pack_h2(apply_act_s(r0a.x + bv0, alpha), apply_act_s(r0a.y + bv1, alpha));
            if (oy1 < H)
                reinterpret_cast<uint32_t*>(out_nhwc)[((size_t)oy1 * (size_t)W + (size_t)ox_a) * 8 + idx_u] =
                    pack_h2(apply_act_s(r1a.x + bv0, alpha), apply_act_s(r1a.y + bv1, alpha));
        }
        if (ox_b < W) {
            reinterpret_cast<uint32_t*>(out_nhwc)[((size_t)oy0 * (size_t)W + (size_t)ox_b) * 8 + idx_u] =
                pack_h2(apply_act_s(r0b.x + bv0, alpha), apply_act_s(r0b.y + bv1, alpha));
            if (oy1 < H)
                reinterpret_cast<uint32_t*>(out_nhwc)[((size_t)oy1 * (size_t)W + (size_t)ox_b) * 8 + idx_u] =
                    pack_h2(apply_act_s(r1b.x + bv0, alpha), apply_act_s(r1b.y + bv1, alpha));
        }
    }
}

// 4-F16-B: C=32, 8x16, 128t:
//   * sm_75 (Turing):  4 warps x 2 rows x ALL 4 N-tiles (4x A-reuse -> +4.5% over 4x2 on Turing)
//   * sm_80+ (Ampere+): 2 row-halves x 2 N-halves (4 rows x 2 N-tiles -> 4x B-reuse, +5.6% on sm_120)
template <bool HAS_SKIP>
__device__ __forceinline__ void tc_resconv_32_f16_impl(
    const uint16_t* __restrict__ in_nhwc,
    const uint32_t* __restrict__ w_coal, // [2, 9, 4, 64]
    const float* __restrict__ bias_f32,
    uint16_t* __restrict__ out_nhwc, int H, int W, float alpha)
{
    int bx, by;
    swizzle_xy_4(bx, by);
    const int x0 = bx * 16, y0 = by * 8;
    if (x0 >= W || y0 >= H) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ __align__(16) uint32_t s_in[10][18][20]; // 14,400 B (16B-aligned, zero bank conflicts)
    const uint4* in_u4 = reinterpret_cast<const uint4*>(in_nhwc);

    for (int q = tid; q < 10 * 18 * 4; q += 128) {
        const int p = q >> 2, v = q & 3;
        const int sr = p / 18, sc = p - sr * 18;
        const int iy = y0 + sr - 1, ix = x0 + sc - 1;
        const bool ok = (iy >= 0 && iy < H && ix >= 0 && ix < W);
        cp_async_16_zfill(&s_in[sr][sc][v << 2],
            ok ? (in_u4 + ((size_t)iy * (size_t)W + (size_t)ix) * 4 + v) : in_u4, ok);
    }
    cp_async_wait_all();
    __syncthreads();

    const int px = lane & 15, kh_u32 = (lane >> 4) << 2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    const int r0 = wid << 1, r1 = r0 + 1;
    const int oy0 = y0 + r0, oy1 = y0 + r1;
    if (oy0 >= H) return;
    const int gid = lane >> 2, tg = lane & 3;

    uint32_t acc0[4][2] = {{0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}};
    uint32_t acc1[4][2] = {{0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}};

    #pragma unroll
    for (int dk = 0; dk < 2; ++dk) {
        const int k_off = dk << 3;
        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            const int sr0 = r0 + ky, sr1 = r1 + ky;
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const uint32_t* w_tap = w_coal + ((dk * 9 + ky * 3 + kx) * 4) * 64;
                uint32_t p0_a0, p0_a1, p0_a2, p0_a3;
                uint32_t p1_a0, p1_a1, p1_a2, p1_a3;
                ldmatrix_x4(p0_a0, p0_a1, p0_a2, p0_a3, &s_in[sr0][px + kx][k_off + kh_u32]);
                ldmatrix_x4(p1_a0, p1_a1, p1_a2, p1_a3, &s_in[sr1][px + kx][k_off + kh_u32]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t* w_i = w_tap + (i << 6);
                    const uint32_t b0 = __ldg(w_i + lane), b1 = __ldg(w_i + 32 + lane);
                    mma_m16n8k16_f16(acc0[i][0], acc0[i][1], p0_a0, p0_a1, p0_a2, p0_a3, b0, b1);
                    mma_m16n8k16_f16(acc1[i][0], acc1[i][1], p1_a0, p1_a1, p1_a2, p1_a3, b0, b1);
                }
            }
        }
    }

    const int ox_a = x0 + gid, ox_b = x0 + gid + 8;
    auto emit_row = [&](int oy, int sr_smem, uint32_t acc[4][2]) {
        if (ox_a < W) {
            uint32_t* dst = reinterpret_cast<uint32_t*>(out_nhwc) + ((size_t)oy * (size_t)W + (size_t)ox_a) * 16;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int ch0 = i * 8 + (tg << 1);
                const float bv0 = __ldg(bias_f32 + ch0), bv1 = __ldg(bias_f32 + ch0 + 1);
                const int idx_u = i * 4 + tg;
                float2 v = unpack_h2(acc[i][0]);
                v.x += bv0; v.y += bv1;
                if constexpr (HAS_SKIP) { const float2 sk = unpack_h2(s_in[sr_smem][gid + 1][idx_u]); v.x += sk.x; v.y += sk.y; }
                dst[idx_u] = pack_h2(apply_act_s(v.x, alpha), apply_act_s(v.y, alpha));
            }
        }
        if (ox_b < W) {
            uint32_t* dst = reinterpret_cast<uint32_t*>(out_nhwc) + ((size_t)oy * (size_t)W + (size_t)ox_b) * 16;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int ch0 = i * 8 + (tg << 1);
                const float bv0 = __ldg(bias_f32 + ch0), bv1 = __ldg(bias_f32 + ch0 + 1);
                const int idx_u = i * 4 + tg;
                float2 v = unpack_h2(acc[i][1]);
                v.x += bv0; v.y += bv1;
                if constexpr (HAS_SKIP) { const float2 sk = unpack_h2(s_in[sr_smem][gid + 9][idx_u]); v.x += sk.x; v.y += sk.y; }
                dst[idx_u] = pack_h2(apply_act_s(v.x, alpha), apply_act_s(v.y, alpha));
            }
        }
    };
    emit_row(oy0, r0 + 1, acc0);
    if (oy1 < H) emit_row(oy1, r1 + 1, acc1);
#else
    const int r_base = (wid & 1) << 2;  // 0 or 4 (4 rows per warp -> 4x weight __ldg reuse!)
    const int nt_base = (wid >> 1) << 1; // 0 or 2 (2 N-tiles per warp)
    if (y0 + r_base >= H) return;

    uint32_t acc[4][2][2];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        acc[r][0][0] = acc[r][0][1] = 0u;
        acc[r][1][0] = acc[r][1][1] = 0u;
    }

    const uint32_t* w_base = w_coal + (nt_base << 6);
    #pragma unroll
    for (int dk = 0; dk < 2; ++dk) {
        const int k_off = dk << 3;
        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const uint32_t* w_tap = w_base + ((dk * 9 + ky * 3 + kx) * 4) * 64;
                const uint32_t b0_0 = __ldg(w_tap + lane), b1_0 = __ldg(w_tap + 32 + lane);
                const uint32_t b0_1 = __ldg(w_tap + 64 + lane), b1_1 = __ldg(w_tap + 96 + lane);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, &s_in[r_base + r + ky][px + kx][k_off + kh_u32]);
                    mma_m16n8k16_f16(acc[r][0][0], acc[r][0][1], a0, a1, a2, a3, b0_0, b1_0);
                    mma_m16n8k16_f16(acc[r][1][0], acc[r][1][1], a0, a1, a2, a3, b0_1, b1_1);
                }
            }
        }
    }

    const int gid = lane >> 2, tg = lane & 3;
    const int ox_a = x0 + gid, ox_b = x0 + gid + 8;
    const int ch0_0 = nt_base * 8 + (tg << 1), ch0_1 = (nt_base + 1) * 8 + (tg << 1);
    const float bv0_0 = __ldg(bias_f32 + ch0_0), bv1_0 = __ldg(bias_f32 + ch0_0 + 1);
    const float bv0_1 = __ldg(bias_f32 + ch0_1), bv1_1 = __ldg(bias_f32 + ch0_1 + 1);
    const int idx0 = nt_base * 4 + tg, idx1 = (nt_base + 1) * 4 + tg;
    uint32_t* out_u32 = reinterpret_cast<uint32_t*>(out_nhwc);

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int oy = y0 + r_base + r;
        if (oy >= H) break;
        if (ox_a < W) {
            uint32_t* dst = out_u32 + ((size_t)oy * (size_t)W + (size_t)ox_a) * 16;
            float2 v0 = unpack_h2(acc[r][0][0]), v1 = unpack_h2(acc[r][1][0]);
            v0.x += bv0_0; v0.y += bv1_0; v1.x += bv0_1; v1.y += bv1_1;
            if constexpr (HAS_SKIP) {
                const int sr_smem = r_base + r + 1;
                const float2 sk0 = unpack_h2(s_in[sr_smem][gid + 1][idx0]);
                const float2 sk1 = unpack_h2(s_in[sr_smem][gid + 1][idx1]);
                v0.x += sk0.x; v0.y += sk0.y; v1.x += sk1.x; v1.y += sk1.y;
            }
            dst[idx0] = pack_h2(apply_act_s(v0.x, alpha), apply_act_s(v0.y, alpha));
            dst[idx1] = pack_h2(apply_act_s(v1.x, alpha), apply_act_s(v1.y, alpha));
        }
        if (ox_b < W) {
            uint32_t* dst = out_u32 + ((size_t)oy * (size_t)W + (size_t)ox_b) * 16;
            float2 v0 = unpack_h2(acc[r][0][1]), v1 = unpack_h2(acc[r][1][1]);
            v0.x += bv0_0; v0.y += bv1_0; v1.x += bv0_1; v1.y += bv1_1;
            if constexpr (HAS_SKIP) {
                const int sr_smem = r_base + r + 1;
                const float2 sk0 = unpack_h2(s_in[sr_smem][gid + 9][idx0]);
                const float2 sk1 = unpack_h2(s_in[sr_smem][gid + 9][idx1]);
                v0.x += sk0.x; v0.y += sk0.y; v1.x += sk1.x; v1.y += sk1.y;
            }
            dst[idx0] = pack_h2(apply_act_s(v0.x, alpha), apply_act_s(v0.y, alpha));
            dst[idx1] = pack_h2(apply_act_s(v1.x, alpha), apply_act_s(v1.y, alpha));
        }
    }
#endif
}

extern "C" __global__ void NEO_LB_S1_32_F16 tc_resconv_32_f16(
    const uint16_t* __restrict__ in_nhwc, const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, uint16_t* __restrict__ out_nhwc, int H, int W, float alpha)
{ tc_resconv_32_f16_impl<true>(in_nhwc, w_coal, bias_f32, out_nhwc, H, W, alpha); }

extern "C" __global__ void NEO_LB_S1_32_F16 tc_conv3x3_s1_32_f16(
    const uint16_t* __restrict__ in_nhwc, const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, uint16_t* __restrict__ out_nhwc, int H, int W, float alpha)
{ tc_resconv_32_f16_impl<false>(in_nhwc, w_coal, bias_f32, out_nhwc, H, W, alpha); }

// 4-F16-C & D: 1-pass FULL-SMEM 8x16 ResConv for C=48 (192t) and C=64 (256t)!
// Each warp computes 4 rows x 2 N-tiles (16 uint32 acc regs -> 4x weight reuse, 1.41x halo!)
template <int C_VAL, int SMEM_STRIDE, int BLOCK_THREADS>
__device__ __forceinline__ void tc_resconv_fullsmem_8x16_f16_impl(
    const uint16_t* __restrict__ in_nhwc,
    const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32,
    uint16_t* __restrict__ out_nhwc, int H, int W, float alpha)
{
    constexpr int C_U4 = C_VAL / 8;
    constexpr int C_U32 = C_VAL / 2;
    constexpr int N_KT = C_VAL / 16;
    constexpr int NT_TOTAL = C_VAL / 8;

    int bx, by;
    swizzle_xy_4(bx, by);
    const int x0 = bx * 16, y0 = by * 8;
    if (x0 >= W || y0 >= H) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ __align__(16) uint32_t s_in[10][18][SMEM_STRIDE];
    const uint4* in_u4 = reinterpret_cast<const uint4*>(in_nhwc);

    for (int q = tid; q < 10 * 18 * C_U4; q += BLOCK_THREADS) {
        const int p = q / C_U4;
        const int v = q - p * C_U4;
        const int sr = p / 18, sc = p - sr * 18;
        const int iy = y0 + sr - 1, ix = x0 + sc - 1;
        const bool ok = (iy >= 0 && iy < H && ix >= 0 && ix < W);
        cp_async_16_zfill(&s_in[sr][sc][v << 2],
            ok ? (in_u4 + ((size_t)iy * (size_t)W + (size_t)ix) * C_U4 + v) : in_u4, ok);
    }
    cp_async_wait_all();
    __syncthreads();

    const int r_base = (wid & 1) << 2; // 0 or 4 (4 rows per warp!)
    const int nt_base = (wid >> 1) << 1; // 2 N-tiles per warp
    if (y0 + r_base >= H) return;
    const int px = lane & 15, kh_u32 = (lane >> 4) << 2;
    const int gid = lane >> 2, tg = lane & 3;

    uint32_t acc[4][2][2];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        acc[r][0][0] = acc[r][0][1] = 0u;
        acc[r][1][0] = acc[r][1][1] = 0u;
    }

    const uint32_t* w_base = w_coal + (nt_base << 6);
    #pragma unroll 1
    for (int dk = 0; dk < N_KT; ++dk) {
        const int k_off = dk << 3;
        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const uint32_t* w_tap = w_base + ((dk * 9 + ky * 3 + kx) * NT_TOTAL) * 64;
                const uint32_t b0_0 = __ldg(w_tap + lane), b1_0 = __ldg(w_tap + 32 + lane);
                const uint32_t b0_1 = __ldg(w_tap + 64 + lane), b1_1 = __ldg(w_tap + 96 + lane);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, &s_in[r_base + r + ky][px + kx][k_off + kh_u32]);
                    mma_m16n8k16_f16(acc[r][0][0], acc[r][0][1], a0, a1, a2, a3, b0_0, b1_0);
                    mma_m16n8k16_f16(acc[r][1][0], acc[r][1][1], a0, a1, a2, a3, b0_1, b1_1);
                }
            }
        }
    }

    const int ox_a = x0 + gid, ox_b = x0 + gid + 8;
    const int ch0_0 = nt_base * 8 + (tg << 1), ch0_1 = (nt_base + 1) * 8 + (tg << 1);
    const float bv0_0 = __ldg(bias_f32 + ch0_0), bv1_0 = __ldg(bias_f32 + ch0_0 + 1);
    const float bv0_1 = __ldg(bias_f32 + ch0_1), bv1_1 = __ldg(bias_f32 + ch0_1 + 1);
    const int idx0 = nt_base * 4 + tg, idx1 = (nt_base + 1) * 4 + tg;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int oy = y0 + r_base + r;
        if (oy >= H) break;
        const int sr_smem = r_base + r + 1;
        if (ox_a < W) {
            uint32_t* dst = reinterpret_cast<uint32_t*>(out_nhwc) + ((size_t)oy * (size_t)W + (size_t)ox_a) * C_U32;
            const float2 v0 = unpack_h2(acc[r][0][0]), sk0 = unpack_h2(s_in[sr_smem][gid + 1][idx0]);
            const float2 v1 = unpack_h2(acc[r][1][0]), sk1 = unpack_h2(s_in[sr_smem][gid + 1][idx1]);
            dst[idx0] = pack_h2(apply_act_s(v0.x + bv0_0 + sk0.x, alpha), apply_act_s(v0.y + bv1_0 + sk0.y, alpha));
            dst[idx1] = pack_h2(apply_act_s(v1.x + bv0_1 + sk1.x, alpha), apply_act_s(v1.y + bv1_1 + sk1.y, alpha));
        }
        if (ox_b < W) {
            uint32_t* dst = reinterpret_cast<uint32_t*>(out_nhwc) + ((size_t)oy * (size_t)W + (size_t)ox_b) * C_U32;
            const float2 v0 = unpack_h2(acc[r][0][1]), sk0 = unpack_h2(s_in[sr_smem][gid + 9][idx0]);
            const float2 v1 = unpack_h2(acc[r][1][1]), sk1 = unpack_h2(s_in[sr_smem][gid + 9][idx1]);
            dst[idx0] = pack_h2(apply_act_s(v0.x + bv0_0 + sk0.x, alpha), apply_act_s(v0.y + bv1_0 + sk0.y, alpha));
            dst[idx1] = pack_h2(apply_act_s(v1.x + bv0_1 + sk1.x, alpha), apply_act_s(v1.y + bv1_1 + sk1.y, alpha));
        }
    }
}

extern "C" __global__ void NEO_LB_RC48_8X16_F16 tc_resconv_48_f16(
    const uint16_t* __restrict__ in_nhwc, const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, uint16_t* __restrict__ out_nhwc, int H, int W, float alpha)
{ tc_resconv_fullsmem_8x16_f16_impl<48, 28, 192>(in_nhwc, w_coal, bias_f32, out_nhwc, H, W, alpha); }

extern "C" __global__ void NEO_LB_RC64_8X16_F16 tc_resconv_64_f16(
    const uint16_t* __restrict__ in_nhwc, const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, uint16_t* __restrict__ out_nhwc, int H, int W, float alpha)
{ tc_resconv_fullsmem_8x16_f16_impl<64, 36, 256>(in_nhwc, w_coal, bias_f32, out_nhwc, H, W, alpha); }

// 4-F16-C2 & D2: 1-pass FULL-SMEM 4x16 ResConv for C=48 (192t, 12.1 KB) & C=64 (128t, 15.5 KB)!
// Doubles CTA grid count over 8x16 to eliminate tail-wave quantization on 108..188 SM GPUs
// (A100, H100, RTX PRO 6000 G4) while keeping skip directly in SMEM + 2D L2 swizzle.
extern "C" __global__ void NEO_LB_RC48_4X16 tc_resconv_48_4x16_f16(
    const uint16_t* __restrict__ in_nhwc,
    const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32,
    uint16_t* __restrict__ out_nhwc, int H, int W, float alpha)
{
    int bx, by;
    swizzle_xy_4(bx, by);
    const int x0 = bx * 16, y0 = by * 4;
    if (x0 >= W || y0 >= H) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ __align__(16) uint32_t s_in[6][18][28];
    const uint4* in_u4 = reinterpret_cast<const uint4*>(in_nhwc);

    for (int q = tid; q < 6 * 18 * 6; q += 192) {
        const int p = q / 6;
        const int v = q - p * 6;
        const int sr = p / 18, sc = p - sr * 18;
        const int iy = y0 + sr - 1, ix = x0 + sc - 1;
        const bool ok = (iy >= 0 && iy < H && ix >= 0 && ix < W);
        cp_async_16_zfill(&s_in[sr][sc][v << 2], ok ? (in_u4 + ((size_t)iy * (size_t)W + (size_t)ix) * 6 + v) : in_u4, ok);
    }
    cp_async_wait_all();
    __syncthreads();

    const int r0 = (wid & 1) << 1, r1 = r0 + 1;
    const int nt_base = (wid >> 1) << 1; // 0, 2, 4 -> 2 N-tiles (16 ch) per warp
    const int oy0 = y0 + r0, oy1 = y0 + r1;
    if (oy0 >= H) return;
    const int px = lane & 15, kh_u32 = (lane >> 4) << 2;
    const int gid = lane >> 2, tg = lane & 3;

    uint32_t acc0[2][2] = {{0u, 0u}, {0u, 0u}};
    uint32_t acc1[2][2] = {{0u, 0u}, {0u, 0u}};

    const uint32_t* w_base = w_coal + (nt_base << 6);
    #pragma unroll 1
    for (int dk = 0; dk < 3; ++dk) {
        const int k_off = dk << 3;
        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            const int sr0 = r0 + ky, sr1 = r1 + ky;
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const uint32_t* w_tap = w_base + ((dk * 9 + ky * 3 + kx) * 6) * 64;
                uint32_t p0_a0, p0_a1, p0_a2, p0_a3;
                uint32_t p1_a0, p1_a1, p1_a2, p1_a3;
                ldmatrix_x4(p0_a0, p0_a1, p0_a2, p0_a3, &s_in[sr0][px + kx][k_off + kh_u32]);
                ldmatrix_x4(p1_a0, p1_a1, p1_a2, p1_a3, &s_in[sr1][px + kx][k_off + kh_u32]);
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint32_t* w_i = w_tap + (i << 6);
                    const uint32_t b0 = __ldg(w_i + lane), b1 = __ldg(w_i + 32 + lane);
                    mma_m16n8k16_f16(acc0[i][0], acc0[i][1], p0_a0, p0_a1, p0_a2, p0_a3, b0, b1);
                    mma_m16n8k16_f16(acc1[i][0], acc1[i][1], p1_a0, p1_a1, p1_a2, p1_a3, b0, b1);
                }
            }
        }
    }

    const int ox_a = x0 + gid, ox_b = x0 + gid + 8;
    const int ch0_0 = nt_base * 8 + (tg << 1), ch0_1 = (nt_base + 1) * 8 + (tg << 1);
    const float bv0_0 = __ldg(bias_f32 + ch0_0), bv1_0 = __ldg(bias_f32 + ch0_0 + 1);
    const float bv0_1 = __ldg(bias_f32 + ch0_1), bv1_1 = __ldg(bias_f32 + ch0_1 + 1);
    const int idx0 = nt_base * 4 + tg, idx1 = (nt_base + 1) * 4 + tg;
    auto emit_row = [&](int oy, int sr_smem, uint32_t acc[2][2]) {
        if (ox_a < W) {
            uint32_t* dst = reinterpret_cast<uint32_t*>(out_nhwc) + ((size_t)oy * (size_t)W + (size_t)ox_a) * 24;
            const float2 v0 = unpack_h2(acc[0][0]), sk0 = unpack_h2(s_in[sr_smem][gid + 1][idx0]);
            const float2 v1 = unpack_h2(acc[1][0]), sk1 = unpack_h2(s_in[sr_smem][gid + 1][idx1]);
            dst[idx0] = pack_h2(apply_act_s(v0.x + bv0_0 + sk0.x, alpha), apply_act_s(v0.y + bv1_0 + sk0.y, alpha));
            dst[idx1] = pack_h2(apply_act_s(v1.x + bv0_1 + sk1.x, alpha), apply_act_s(v1.y + bv1_1 + sk1.y, alpha));
        }
        if (ox_b < W) {
            uint32_t* dst = reinterpret_cast<uint32_t*>(out_nhwc) + ((size_t)oy * (size_t)W + (size_t)ox_b) * 24;
            const float2 v0 = unpack_h2(acc[0][1]), sk0 = unpack_h2(s_in[sr_smem][gid + 9][idx0]);
            const float2 v1 = unpack_h2(acc[1][1]), sk1 = unpack_h2(s_in[sr_smem][gid + 9][idx1]);
            dst[idx0] = pack_h2(apply_act_s(v0.x + bv0_0 + sk0.x, alpha), apply_act_s(v0.y + bv1_0 + sk0.y, alpha));
            dst[idx1] = pack_h2(apply_act_s(v1.x + bv0_1 + sk1.x, alpha), apply_act_s(v1.y + bv1_1 + sk1.y, alpha));
        }
    };
    emit_row(oy0, r0 + 1, acc0);
    if (oy1 < H) emit_row(oy1, r1 + 1, acc1);
}

extern "C" __global__ void NEO_LB_RC64_4X16 tc_resconv_64_4x16_f16(
    const uint16_t* __restrict__ in_nhwc,
    const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32,
    uint16_t* __restrict__ out_nhwc, int H, int W, float alpha)
{
    int bx, by;
    swizzle_xy_4(bx, by);
    const int x0 = bx * 16, y0 = by * 4;
    if (x0 >= W || y0 >= H) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ __align__(16) uint32_t s_in[6][18][36];
    const uint4* in_u4 = reinterpret_cast<const uint4*>(in_nhwc);

    const int r0 = (wid & 1) << 1, r1 = r0 + 1;
    const int nt_base = (wid >> 1) << 2; // 0 or 4 -> 4 N-tiles (32 ch) per warp
    const bool active = (y0 + r0 < H);
    const int px = lane & 15, kh_u32 = (lane >> 4) << 2;

    uint32_t acc0[4][2] = {{0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}};
    uint32_t acc1[4][2] = {{0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}};

    const uint32_t* w_base = w_coal + (nt_base << 6);
    auto compute_dk = [&](int dk) {
        const int k_off = dk << 3;
        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            const int sr0 = r0 + ky, sr1 = r1 + ky;
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const uint32_t* w_tap = w_base + ((dk * 9 + ky * 3 + kx) * 8) * 64;
                uint32_t p0_a0, p0_a1, p0_a2, p0_a3;
                uint32_t p1_a0, p1_a1, p1_a2, p1_a3;
                ldmatrix_x4(p0_a0, p0_a1, p0_a2, p0_a3, &s_in[sr0][px + kx][k_off + kh_u32]);
                ldmatrix_x4(p1_a0, p1_a1, p1_a2, p1_a3, &s_in[sr1][px + kx][k_off + kh_u32]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t* w_i = w_tap + (i << 6);
                    const uint32_t b0 = __ldg(w_i + lane), b1 = __ldg(w_i + 32 + lane);
                    mma_m16n8k16_f16(acc0[i][0], acc0[i][1], p0_a0, p0_a1, p0_a2, p0_a3, b0, b1);
                    mma_m16n8k16_f16(acc1[i][0], acc1[i][1], p1_a0, p1_a1, p1_a2, p1_a3, b0, b1);
                }
            }
        }
    };

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    auto load_half = [&](int q, int v_off) -> uint4 {
        const int p = q >> 2, v = (q & 3) + v_off;
        const int sr = p / 18, sc = p - sr * 18;
        const int iy = y0 + sr - 1, ix = x0 + sc - 1;
        const bool ok = (iy >= 0 && iy < H && ix >= 0 && ix < W);
        return ok ? __ldg(in_u4 + ((size_t)iy * (size_t)W + (size_t)ix) * 8 + v)
                  : make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_half = [&](int q, int v_off, uint4 val) {
        const int p = q >> 2, v = (q & 3) + v_off;
        const int sr = p / 18, sc = p - sr * 18;
        *reinterpret_cast<uint4*>(&s_in[sr][sc][v << 2]) = val;
    };
    {
        uint4 p0 = load_half(tid, 0);
        uint4 p1 = load_half(tid + 128, 0);
        uint4 p2 = load_half(tid + 256, 0);
        uint4 p3 = (tid < 48) ? load_half(tid + 384, 0) : make_uint4(0u, 0u, 0u, 0u);
        store_half(tid, 0, p0);
        store_half(tid + 128, 0, p1);
        store_half(tid + 256, 0, p2);
        if (tid < 48) store_half(tid + 384, 0, p3);
        __syncthreads();
    }
    {
        uint4 p0 = load_half(tid, 4);
        uint4 p1 = load_half(tid + 128, 4);
        if (active) compute_dk(0);
        store_half(tid, 4, p0);
        store_half(tid + 128, 4, p1);
        p0 = load_half(tid + 256, 4);
        if (tid < 48) p1 = load_half(tid + 384, 4);
        if (active) compute_dk(1);
        store_half(tid + 256, 4, p0);
        if (tid < 48) store_half(tid + 384, 4, p1);
        __syncthreads();
    }
    if (!active) return;
    compute_dk(2);
    compute_dk(3);
#else
    auto load_half_async = [&](int v_off) {
        for (int q = tid; q < 6 * 18 * 4; q += 128) {
            const int p = q >> 2, v = (q & 3) + v_off;
            const int sr = p / 18, sc = p - sr * 18;
            const int iy = y0 + sr - 1, ix = x0 + sc - 1;
            const bool ok = (iy >= 0 && iy < H && ix >= 0 && ix < W);
            cp_async_16_zfill(&s_in[sr][sc][v << 2],
                ok ? (in_u4 + ((size_t)iy * (size_t)W + (size_t)ix) * 8 + v) : in_u4, ok);
        }
        cp_async_commit();
    };
    load_half_async(0);
    load_half_async(4);
    cp_async_wait_group<1>();
    __syncthreads();
    if (active) {
        compute_dk(0);
        compute_dk(1);
    }
    cp_async_wait_group<0>();
    __syncthreads();
    if (!active) return;
    compute_dk(2);
    compute_dk(3);
#endif

    const int oy0 = y0 + r0, oy1 = y0 + r1;
    const int gid = lane >> 2, tg = lane & 3;
    const int ox_a = x0 + gid, ox_b = x0 + gid + 8;
    auto emit_row = [&](int oy, int sr_smem, uint32_t acc[4][2]) {
        if (ox_a < W) {
            uint32_t* dst = reinterpret_cast<uint32_t*>(out_nhwc) + ((size_t)oy * (size_t)W + (size_t)ox_a) * 32;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int ch0 = (nt_base + i) * 8 + (tg << 1);
                const float bv0 = __ldg(bias_f32 + ch0), bv1 = __ldg(bias_f32 + ch0 + 1);
                const int idx_u = (nt_base + i) * 4 + tg;
                const float2 v = unpack_h2(acc[i][0]), sk = unpack_h2(s_in[sr_smem][gid + 1][idx_u]);
                dst[idx_u] = pack_h2(apply_act_s(v.x + bv0 + sk.x, alpha), apply_act_s(v.y + bv1 + sk.y, alpha));
            }
        }
        if (ox_b < W) {
            uint32_t* dst = reinterpret_cast<uint32_t*>(out_nhwc) + ((size_t)oy * (size_t)W + (size_t)ox_b) * 32;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int ch0 = (nt_base + i) * 8 + (tg << 1);
                const float bv0 = __ldg(bias_f32 + ch0), bv1 = __ldg(bias_f32 + ch0 + 1);
                const int idx_u = (nt_base + i) * 4 + tg;
                const float2 v = unpack_h2(acc[i][1]), sk = unpack_h2(s_in[sr_smem][gid + 9][idx_u]);
                dst[idx_u] = pack_h2(apply_act_s(v.x + bv0 + sk.x, alpha), apply_act_s(v.y + bv1 + sk.y, alpha));
            }
        }
    };
    emit_row(oy0, r0 + 1, acc0);
    if (oy1 < H) emit_row(oy1, r1 + 1, acc1);
}

// 4-F16-E: 2-stage pipelined wide ResConv (4x16, BN=32, 128t, 17.3 KB SMEM)
// + 2D L2 CTA swizzle + K-loop rotation SMEM skip reuse + coalesced uint4 epilogue!
//   * sm_80+: cp.async.ca 2-stage double-buffered software pipeline.
//   * sm_75:  half-interleaved 2x uint4 register prefetch across dk=0/1 into s_in[2] (1 sync/k32!).
template <bool HAS_SKIP>
__device__ __forceinline__ void tc_resconv_wide32_f16_impl(
    const uint16_t* __restrict__ in_nhwc,
    const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32,
    uint16_t* __restrict__ out_nhwc, int H, int W, int C, float alpha)
{
    int bx, by;
    swizzle_xy_4(bx, by);
    const int x0 = bx * 16, y0 = by * 4;
    if (x0 >= W || y0 >= H) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ __align__(16) uint32_t s_in[2][6][18][20];
    const uint4* in_u4 = reinterpret_cast<const uint4*>(in_nhwc);
    const int C_u4 = C >> 3;
    const int Nt_total = C >> 3;
    const int n_k32 = C >> 5;

    const int r0 = (wid & 1) << 1, r1 = r0 + 1;
    const int nt_base = (blockIdx.z * 2 + (wid >> 1)) << 1;
    const int oy0 = y0 + r0, oy1 = y0 + r1;
    const int px = lane & 15, kh_u32 = (lane >> 4) << 2;
    const int gid = lane >> 2, tg = lane & 3;
    const bool active = (oy0 < H);

    uint32_t acc0[2][2] = {{0u, 0u}, {0u, 0u}};
    uint32_t acc1[2][2] = {{0u, 0u}, {0u, 0u}};

    const int k_start = HAS_SKIP ? ((blockIdx.z + 1) % n_k32) : 0;

    auto compute_dk = [&](int stage, int k32, int dk) {
        const int kt_base = k32 << 1;
        const int k_off = dk << 3;
        const uint32_t* w_k = w_coal + (((kt_base + dk) * 9) * Nt_total + nt_base) * 64;
        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            const int sr0 = r0 + ky, sr1 = r1 + ky;
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const uint32_t* w_tap = w_k + ((ky * 3 + kx) * Nt_total) * 64;
                uint32_t p0_a0, p0_a1, p0_a2, p0_a3;
                uint32_t p1_a0, p1_a1, p1_a2, p1_a3;
                ldmatrix_x4(p0_a0, p0_a1, p0_a2, p0_a3, &s_in[stage][sr0][px + kx][k_off + kh_u32]);
                ldmatrix_x4(p1_a0, p1_a1, p1_a2, p1_a3, &s_in[stage][sr1][px + kx][k_off + kh_u32]);
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint32_t* w_i = w_tap + (i << 6);
                    const uint32_t b0 = __ldg(w_i + lane), b1 = __ldg(w_i + 32 + lane);
                    mma_m16n8k16_f16(acc0[i][0], acc0[i][1], p0_a0, p0_a1, p0_a2, p0_a3, b0, b1);
                    mma_m16n8k16_f16(acc1[i][0], acc1[i][1], p1_a0, p1_a1, p1_a2, p1_a3, b0, b1);
                }
            }
        }
    };

    int cur = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    auto load_q = [&](int q, int k_base_u4) -> uint4 {
        const int p = q >> 2, v = q & 3;
        const int sr = p / 18, sc = p - sr * 18;
        const int iy = y0 + sr - 1, ix = x0 + sc - 1;
        const bool ok = (iy >= 0 && iy < H && ix >= 0 && ix < W);
        return ok ? __ldg(in_u4 + ((size_t)iy * (size_t)W + (size_t)ix) * (size_t)C_u4 + (k_base_u4 + v))
                  : make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_q = [&](int stage, int q, uint4 val) {
        const int p = q >> 2, v = q & 3;
        const int sr = p / 18, sc = p - sr * 18;
        *reinterpret_cast<uint4*>(&s_in[stage][sr][sc][v << 2]) = val;
    };
    {
        const int kb0 = k_start << 2;
        uint4 p0 = load_q(tid, kb0);
        uint4 p1 = load_q(tid + 128, kb0);
        uint4 p2 = load_q(tid + 256, kb0);
        uint4 p3 = (tid < 48) ? load_q(tid + 384, kb0) : make_uint4(0u, 0u, 0u, 0u);
        store_q(0, tid, p0);
        store_q(0, tid + 128, p1);
        store_q(0, tid + 256, p2);
        if (tid < 48) store_q(0, tid + 384, p3);
        __syncthreads();
    }
    for (int step = 0; step < n_k32; ++step) {
        int k32 = k_start + step;
        if (k32 >= n_k32) k32 -= n_k32;
        const bool has_nxt = (step + 1 < n_k32);
        const int nxt = cur ^ 1;
        int k32_nxt = k32 + 1;
        if (k32_nxt >= n_k32) k32_nxt = 0;
        const int kb_nxt = k32_nxt << 2;

        uint4 p0, p1;
        if (has_nxt) {
            p0 = load_q(tid, kb_nxt);
            p1 = load_q(tid + 128, kb_nxt);
        }
        if (active) compute_dk(cur, k32, 0);
        if (has_nxt) {
            store_q(nxt, tid, p0);
            store_q(nxt, tid + 128, p1);
            p0 = load_q(tid + 256, kb_nxt);
            if (tid < 48) p1 = load_q(tid + 384, kb_nxt);
        }
        if (active) compute_dk(cur, k32, 1);
        if (has_nxt) {
            store_q(nxt, tid + 256, p0);
            if (tid < 48) store_q(nxt, tid + 384, p1);
            __syncthreads();
            cur = nxt;
        }
    }
#else
    auto load_stage = [&](int stage, int k32) {
        const int k_base_u4 = k32 << 2;
        for (int q = tid; q < 6 * 18 * 4; q += 128) {
            const int p = q >> 2, v = q & 3;
            const int sr = p / 18, sc = p - sr * 18;
            const int iy = y0 + sr - 1, ix = x0 + sc - 1;
            const bool ok = (iy >= 0 && iy < H && ix >= 0 && ix < W);
            cp_async_16_zfill(&s_in[stage][sr][sc][v << 2],
                ok ? (in_u4 + ((size_t)iy * (size_t)W + (size_t)ix) * (size_t)C_u4 + (k_base_u4 + v)) : in_u4, ok);
        }
        cp_async_commit();
    };
    load_stage(0, k_start);
    for (int step = 0; step < n_k32; ++step) {
        int k32 = k_start + step;
        if (k32 >= n_k32) k32 -= n_k32;
        const bool has_nxt = (step + 1 < n_k32);
        const int nxt = cur ^ 1;
        if (has_nxt) {
            int k32_nxt = k32 + 1;
            if (k32_nxt >= n_k32) k32_nxt = 0;
            load_stage(nxt, k32_nxt);
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();
        if (active) {
            #pragma unroll 1
            for (int dk = 0; dk < 2; ++dk) compute_dk(cur, k32, dk);
        }
        if (has_nxt) {
            __syncthreads();
            cur = nxt;
        }
    }
#endif

    // When HAS_SKIP, s_in[cur] still holds k32 == blockIdx.z (exact 32 skip channels, zero GMEM skip read!)
    if (!active) return;

    const int C_u32 = C >> 1;
    const int ox_a = x0 + gid, ox_b = x0 + gid + 8;
    uint32_t* out_u32 = reinterpret_cast<uint32_t*>(out_nhwc);
    auto emit_row = [&](int oy, int sr_smem, uint32_t acc[2][2]) {
        if (ox_a < W) {
            const size_t px_off = ((size_t)oy * (size_t)W + (size_t)ox_a) * (size_t)C_u32;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int ch0 = (nt_base + i) * 8 + (tg << 1);
                const float bv0 = __ldg(bias_f32 + ch0), bv1 = __ldg(bias_f32 + ch0 + 1);
                const int u_off = (nt_base + i) * 4 + tg;
                float2 v = unpack_h2(acc[i][0]);
                v.x += bv0; v.y += bv1;
                if constexpr (HAS_SKIP) {
                    const int local_u = (((wid >> 1) << 1) + i) * 4 + tg;
                    const float2 sk = unpack_h2(s_in[cur][sr_smem][gid + 1][local_u]);
                    v.x += sk.x; v.y += sk.y;
                }
                out_u32[px_off + u_off] = pack_h2(apply_act_s(v.x, alpha), apply_act_s(v.y, alpha));
            }
        }
        if (ox_b < W) {
            const size_t px_off = ((size_t)oy * (size_t)W + (size_t)ox_b) * (size_t)C_u32;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int ch0 = (nt_base + i) * 8 + (tg << 1);
                const float bv0 = __ldg(bias_f32 + ch0), bv1 = __ldg(bias_f32 + ch0 + 1);
                const int u_off = (nt_base + i) * 4 + tg;
                float2 v = unpack_h2(acc[i][1]);
                v.x += bv0; v.y += bv1;
                if constexpr (HAS_SKIP) {
                    const int local_u = (((wid >> 1) << 1) + i) * 4 + tg;
                    const float2 sk = unpack_h2(s_in[cur][sr_smem][gid + 9][local_u]);
                    v.x += sk.x; v.y += sk.y;
                }
                out_u32[px_off + u_off] = pack_h2(apply_act_s(v.x, alpha), apply_act_s(v.y, alpha));
            }
        }
    };
    emit_row(oy0, r0 + 1, acc0);
    if (oy1 < H) emit_row(oy1, r1 + 1, acc1);
}

extern "C" __global__ void NEO_LB_WIDE32_F16 tc_resconv_wide32_f16(
    const uint16_t* __restrict__ in_nhwc, const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, uint16_t* __restrict__ out_nhwc, int H, int W, int C, float alpha)
{ tc_resconv_wide32_f16_impl<true>(in_nhwc, w_coal, bias_f32, out_nhwc, H, W, C, alpha); }

extern "C" __global__ void NEO_LB_WIDE32_F16 tc_conv3x3_s1_wide32_f16(
    const uint16_t* __restrict__ in_nhwc, const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, uint16_t* __restrict__ out_nhwc, int H, int W, int C, float alpha)
{ tc_resconv_wide32_f16_impl<false>(in_nhwc, w_coal, bias_f32, out_nhwc, H, W, C, alpha); }

// 4-F16-E2: 2-stage pipelined wide64 4x16 ResConv (C % 64 == 0, 128t, 17.3 KB SMEM)
// + K-loop rotation SMEM skip reuse (both 32ch halves stay resident in s_in[0]/s_in[1]!) + uint4 epilogue!
// Grid: ((W+15)/16, (H+3)/4, C/64), Block: 128
extern "C" __global__ void NEO_LB_WIDE64_4X16 tc_resconv_wide64_4x16_f16(
    const uint16_t* __restrict__ in_nhwc,
    const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32,
    uint16_t* __restrict__ out_nhwc, int H, int W, int C, float alpha)
{
    int bx, by;
    swizzle_xy_4(bx, by);
    const int x0 = bx * 16, y0 = by * 4;
    if (x0 >= W || y0 >= H) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ __align__(16) uint32_t s_in[2][6][18][20];
    const uint4* in_u4 = reinterpret_cast<const uint4*>(in_nhwc);
    const int C_u4 = C >> 3;
    const int Nt_total = C >> 3;
    const int n_k32 = C >> 5;

    const int r0 = (wid & 1) << 1, r1 = r0 + 1;
    const int w_grp = wid >> 1; // 0 -> k_lo (ch 0..31), 1 -> k_hi (ch 32..63)
    const int nt_base = (blockIdx.z * 2 + w_grp) << 2; // 4 N-tiles (32 ch) per warp -> 64 ch/CTA
    const int oy0 = y0 + r0, oy1 = y0 + r1;
    const int px = lane & 15, kh_u32 = (lane >> 4) << 2;
    const int gid = lane >> 2, tg = lane & 3;
    const bool active = (oy0 < H);

    uint32_t acc0[4][2] = {{0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}};
    uint32_t acc1[4][2] = {{0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}};

    // Rotate K-loop so final 2 chunks are k_lo (in cur^1) and k_hi (in cur).
    const int k_lo = blockIdx.z << 1;
    const int k_start = (k_lo + 2) % n_k32;

    auto compute_dk = [&](int stage, int k32, int dk) {
        const int kt_base = k32 << 1;
        const int k_off = dk << 3;
        const uint32_t* w_k = w_coal + (((kt_base + dk) * 9) * Nt_total + nt_base) * 64;
        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            const int sr0 = r0 + ky, sr1 = r1 + ky;
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const uint32_t* w_tap = w_k + ((ky * 3 + kx) * Nt_total) * 64;
                uint32_t p0_a0, p0_a1, p0_a2, p0_a3;
                uint32_t p1_a0, p1_a1, p1_a2, p1_a3;
                ldmatrix_x4(p0_a0, p0_a1, p0_a2, p0_a3, &s_in[stage][sr0][px + kx][k_off + kh_u32]);
                ldmatrix_x4(p1_a0, p1_a1, p1_a2, p1_a3, &s_in[stage][sr1][px + kx][k_off + kh_u32]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t* w_i = w_tap + (i << 6);
                    const uint32_t b0 = __ldg(w_i + lane), b1 = __ldg(w_i + 32 + lane);
                    mma_m16n8k16_f16(acc0[i][0], acc0[i][1], p0_a0, p0_a1, p0_a2, p0_a3, b0, b1);
                    mma_m16n8k16_f16(acc1[i][0], acc1[i][1], p1_a0, p1_a1, p1_a2, p1_a3, b0, b1);
                }
            }
        }
    };

    int cur = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    auto load_q = [&](int q, int k_base_u4) -> uint4 {
        const int p = q >> 2, v = q & 3;
        const int sr = p / 18, sc = p - sr * 18;
        const int iy = y0 + sr - 1, ix = x0 + sc - 1;
        const bool ok = (iy >= 0 && iy < H && ix >= 0 && ix < W);
        return ok ? __ldg(in_u4 + ((size_t)iy * (size_t)W + (size_t)ix) * (size_t)C_u4 + (k_base_u4 + v))
                  : make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_q = [&](int stage, int q, uint4 val) {
        const int p = q >> 2, v = q & 3;
        const int sr = p / 18, sc = p - sr * 18;
        *reinterpret_cast<uint4*>(&s_in[stage][sr][sc][v << 2]) = val;
    };
    {
        const int kb0 = k_start << 2;
        uint4 p0 = load_q(tid, kb0);
        uint4 p1 = load_q(tid + 128, kb0);
        uint4 p2 = load_q(tid + 256, kb0);
        uint4 p3 = (tid < 48) ? load_q(tid + 384, kb0) : make_uint4(0u, 0u, 0u, 0u);
        store_q(0, tid, p0);
        store_q(0, tid + 128, p1);
        store_q(0, tid + 256, p2);
        if (tid < 48) store_q(0, tid + 384, p3);
        __syncthreads();
    }
    for (int step = 0; step < n_k32; ++step) {
        int k32 = k_start + step;
        if (k32 >= n_k32) k32 -= n_k32;
        const bool has_nxt = (step + 1 < n_k32);
        const int nxt = cur ^ 1;
        int k32_nxt = k32 + 1;
        if (k32_nxt >= n_k32) k32_nxt = 0;
        const int kb_nxt = k32_nxt << 2;

        uint4 p0, p1;
        if (has_nxt) {
            p0 = load_q(tid, kb_nxt);
            p1 = load_q(tid + 128, kb_nxt);
        }
        if (active) compute_dk(cur, k32, 0);
        if (has_nxt) {
            store_q(nxt, tid, p0);
            store_q(nxt, tid + 128, p1);
            p0 = load_q(tid + 256, kb_nxt);
            if (tid < 48) p1 = load_q(tid + 384, kb_nxt);
        }
        if (active) compute_dk(cur, k32, 1);
        if (has_nxt) {
            store_q(nxt, tid + 256, p0);
            if (tid < 48) store_q(nxt, tid + 384, p1);
            __syncthreads();
            cur = nxt;
        }
    }
#else
    auto load_stage = [&](int stage, int k32) {
        const int k_base_u4 = k32 << 2;
        for (int q = tid; q < 6 * 18 * 4; q += 128) {
            const int p = q >> 2, v = q & 3;
            const int sr = p / 18, sc = p - sr * 18;
            const int iy = y0 + sr - 1, ix = x0 + sc - 1;
            const bool ok = (iy >= 0 && iy < H && ix >= 0 && ix < W);
            cp_async_16_zfill(&s_in[stage][sr][sc][v << 2],
                ok ? (in_u4 + ((size_t)iy * (size_t)W + (size_t)ix) * (size_t)C_u4 + (k_base_u4 + v)) : in_u4, ok);
        }
        cp_async_commit();
    };
    load_stage(0, k_start);
    for (int step = 0; step < n_k32; ++step) {
        int k32 = k_start + step;
        if (k32 >= n_k32) k32 -= n_k32;
        const bool has_nxt = (step + 1 < n_k32);
        const int nxt = cur ^ 1;
        if (has_nxt) {
            int k32_nxt = k32 + 1;
            if (k32_nxt >= n_k32) k32_nxt = 0;
            load_stage(nxt, k32_nxt);
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();
        if (active) {
            #pragma unroll 1
            for (int dk = 0; dk < 2; ++dk) compute_dk(cur, k32, dk);
        }
        if (has_nxt) {
            __syncthreads();
            cur = nxt;
        }
    }
#endif

    // Both skip halves are already resident in SMEM: k_lo in (cur^1), k_hi in cur!
    if (!active) return;

    const int C_u32 = C >> 1;
    const int sk_stage = w_grp ? cur : (cur ^ 1);
    const int ox_a = x0 + gid, ox_b = x0 + gid + 8;
    uint32_t* out_u32 = reinterpret_cast<uint32_t*>(out_nhwc);
    auto emit_row = [&](int oy, int sr_smem, uint32_t acc[4][2]) {
        if (ox_a < W) {
            const size_t px_off = ((size_t)oy * (size_t)W + (size_t)ox_a) * (size_t)C_u32;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int ch0 = (nt_base + i) * 8 + (tg << 1);
                const float bv0 = __ldg(bias_f32 + ch0), bv1 = __ldg(bias_f32 + ch0 + 1);
                const int u_off = (nt_base + i) * 4 + tg;
                const int local_u = i * 4 + tg;
                const float2 v = unpack_h2(acc[i][0]), sk = unpack_h2(s_in[sk_stage][sr_smem][gid + 1][local_u]);
                out_u32[px_off + u_off] = pack_h2(apply_act_s(v.x + bv0 + sk.x, alpha), apply_act_s(v.y + bv1 + sk.y, alpha));
            }
        }
        if (ox_b < W) {
            const size_t px_off = ((size_t)oy * (size_t)W + (size_t)ox_b) * (size_t)C_u32;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int ch0 = (nt_base + i) * 8 + (tg << 1);
                const float bv0 = __ldg(bias_f32 + ch0), bv1 = __ldg(bias_f32 + ch0 + 1);
                const int u_off = (nt_base + i) * 4 + tg;
                const int local_u = i * 4 + tg;
                const float2 v = unpack_h2(acc[i][1]), sk = unpack_h2(s_in[sk_stage][sr_smem][gid + 9][local_u]);
                out_u32[px_off + u_off] = pack_h2(apply_act_s(v.x + bv0 + sk.x, alpha), apply_act_s(v.y + bv1 + sk.y, alpha));
            }
        }
    };
    emit_row(oy0, r0 + 1, acc0);
    if (oy1 < H) emit_row(oy1, r1 + 1, acc1);
}

// 4-F16-E3: 2-stage pipelined 8x16 wide ResConv (BN=48 192t for C=96/192/384; BN=64 256t for C=128/192/256/384)
// + K-loop rotation SMEM skip reuse + coalesced uint4 epilogue!
// 28.8 KB SMEM -> 2 CTAs/SM on sm_75, 3 CTAs/SM on sm_80+ with 100 KB SMEM carveout!
template <int BN_GROUPS, int BLOCK_THREADS>
__device__ __forceinline__ void tc_resconv_wide_8x16_f16_impl(
    const uint16_t* __restrict__ in_nhwc,
    const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32,
    uint16_t* __restrict__ out_nhwc, int H, int W, int C, float alpha)
{
    int bx, by;
    swizzle_xy_4(bx, by);
    const int x0 = bx * 16, y0 = by * 8;
    if (x0 >= W || y0 >= H) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ __align__(16) uint32_t s_in[2][10][18][20];
    const uint4* in_u4 = reinterpret_cast<const uint4*>(in_nhwc);
    const int C_u4 = C >> 3;
    const int Nt_total = C >> 3;
    const int n_k32 = C >> 5;

    const int r_base = (wid & 1) << 2; // 0 or 4 (4 rows/warp!)
    const int nt_base = (blockIdx.z * BN_GROUPS + (wid >> 1)) << 1;
    const int px = lane & 15, kh_u32 = (lane >> 4) << 2;
    const bool active = (y0 + r_base < H);

    uint32_t acc[4][2][2];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        acc[r][0][0] = acc[r][0][1] = 0u;
        acc[r][1][0] = acc[r][1][1] = 0u;
    }

    // Rotate K-loop so the 2 k32 chunks covering this CTA's 48 or 64 output channels finish last.
    int k32 = (((BN_GROUPS == 4) ? (blockIdx.z << 1) : ((blockIdx.z * 3) >> 1)) + 2) % n_k32;

    auto compute_dk = [&](int stage, int cur_k32, int dk) {
        const int kt_base = cur_k32 << 1;
        const int k_off = dk << 3;
        const uint32_t* w_k = w_coal + (((kt_base + dk) * 9) * Nt_total + nt_base) * 64;
        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const uint32_t* w_tap = w_k + ((ky * 3 + kx) * Nt_total) * 64;
                const uint32_t b0_0 = __ldg(w_tap + lane), b1_0 = __ldg(w_tap + 32 + lane);
                const uint32_t b0_1 = __ldg(w_tap + 64 + lane), b1_1 = __ldg(w_tap + 96 + lane);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, &s_in[stage][r_base + r + ky][px + kx][k_off + kh_u32]);
                    mma_m16n8k16_f16(acc[r][0][0], acc[r][0][1], a0, a1, a2, a3, b0_0, b1_0);
                    mma_m16n8k16_f16(acc[r][1][0], acc[r][1][1], a0, a1, a2, a3, b0_1, b1_1);
                }
            }
        }
    };

    int cur = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    auto load_q = [&](int q, int k_base_u4) -> uint4 {
        const int p = q >> 2, v = q & 3;
        const int sr = p / 18, sc = p - sr * 18;
        const int iy = y0 + sr - 1, ix = x0 + sc - 1;
        const bool ok = (iy >= 0 && iy < H && ix >= 0 && ix < W);
        return ok ? __ldg(in_u4 + ((size_t)iy * (size_t)W + (size_t)ix) * (size_t)C_u4 + (k_base_u4 + v))
                  : make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_q = [&](int stage, int q, uint4 val) {
        const int p = q >> 2, v = q & 3;
        const int sr = p / 18, sc = p - sr * 18;
        *reinterpret_cast<uint4*>(&s_in[stage][sr][sc][v << 2]) = val;
    };
    constexpr int Q_TOTAL = 10 * 18 * 4; // 720
    {
        const int kb0 = k32 << 2;
        uint4 p0 = load_q(tid, kb0);
        uint4 p1 = load_q(tid + BLOCK_THREADS, kb0);
        uint4 p2 = (tid + 2 * BLOCK_THREADS < Q_TOTAL) ? load_q(tid + 2 * BLOCK_THREADS, kb0) : make_uint4(0u, 0u, 0u, 0u);
        uint4 p3 = (tid + 3 * BLOCK_THREADS < Q_TOTAL) ? load_q(tid + 3 * BLOCK_THREADS, kb0) : make_uint4(0u, 0u, 0u, 0u);
        store_q(0, tid, p0);
        store_q(0, tid + BLOCK_THREADS, p1);
        if (tid + 2 * BLOCK_THREADS < Q_TOTAL) store_q(0, tid + 2 * BLOCK_THREADS, p2);
        if (tid + 3 * BLOCK_THREADS < Q_TOTAL) store_q(0, tid + 3 * BLOCK_THREADS, p3);
        __syncthreads();
    }
    for (int rem = n_k32; rem > 0; --rem) {
        const bool has_nxt = (rem > 1);
        const int nxt = cur ^ 1;
        int k32_nxt = k32 + 1;
        if (k32_nxt >= n_k32) k32_nxt = 0;
        const int kb_nxt = k32_nxt << 2;

        uint4 p0, p1;
        if (has_nxt) {
            p0 = load_q(tid, kb_nxt);
            p1 = load_q(tid + BLOCK_THREADS, kb_nxt);
        }
        if (active) compute_dk(cur, k32, 0);
        if (has_nxt) {
            store_q(nxt, tid, p0);
            store_q(nxt, tid + BLOCK_THREADS, p1);
            if (tid + 2 * BLOCK_THREADS < Q_TOTAL) p0 = load_q(tid + 2 * BLOCK_THREADS, kb_nxt);
            if (tid + 3 * BLOCK_THREADS < Q_TOTAL) p1 = load_q(tid + 3 * BLOCK_THREADS, kb_nxt);
        }
        if (active) compute_dk(cur, k32, 1);
        if (has_nxt) {
            if (tid + 2 * BLOCK_THREADS < Q_TOTAL) store_q(nxt, tid + 2 * BLOCK_THREADS, p0);
            if (tid + 3 * BLOCK_THREADS < Q_TOTAL) store_q(nxt, tid + 3 * BLOCK_THREADS, p1);
            __syncthreads();
            cur = nxt;
            k32 = k32_nxt;
        }
    }
#else
    auto load_stage = [&](int stage, int load_k32) {
        const int k_base_u4 = load_k32 << 2;
        for (int q = tid; q < 10 * 18 * 4; q += BLOCK_THREADS) {
            const int p = q >> 2, v = q & 3;
            const int sr = p / 18, sc = p - sr * 18;
            const int iy = y0 + sr - 1, ix = x0 + sc - 1;
            const bool ok = (iy >= 0 && iy < H && ix >= 0 && ix < W);
            cp_async_16_zfill(&s_in[stage][sr][sc][v << 2],
                ok ? (in_u4 + ((size_t)iy * (size_t)W + (size_t)ix) * (size_t)C_u4 + (k_base_u4 + v)) : in_u4, ok);
        }
        cp_async_commit();
    };
    load_stage(0, k32);
    for (int rem = n_k32; rem > 0; --rem) {
        const bool has_nxt = (rem > 1);
        const int nxt = cur ^ 1;
        int k32_nxt = k32 + 1;
        if (k32_nxt >= n_k32) k32_nxt = 0;
        if (has_nxt) {
            load_stage(nxt, k32_nxt);
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();
        if (active) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
            if constexpr (BN_GROUPS == 4) {
                #pragma unroll 1
                for (int dk = 0; dk < 2; ++dk) compute_dk(cur, k32, dk);
            } else {
                compute_dk(cur, k32, 0);
                compute_dk(cur, k32, 1);
            }
#else
            compute_dk(cur, k32, 0);
            compute_dk(cur, k32, 1);
#endif
        }
        if (has_nxt) {
            __syncthreads();
            cur = nxt;
            k32 = k32_nxt;
        }
    }
#endif

    // Both skip k32 chunks (k_lo in cur^1, k_lo+1 in cur) are resident in SMEM!
    if (!active) return;

    const int gid = lane >> 2, tg = lane & 3;
    const int C_u32 = C >> 1;
    const int stage_lo = cur ^ 1, stage_hi = cur;
    int sk_st0, sk_u0, sk_st1, sk_u1;
    if constexpr (BN_GROUPS == 4) {
        const int w_grp = wid >> 1;
        sk_st0 = sk_st1 = (w_grp < 2) ? stage_lo : stage_hi;
        sk_u0 = ((w_grp & 1) << 3) + tg;
        sk_u1 = sk_u0 + 4;
    } else {
        const int k_lo = (blockIdx.z * 3) >> 1;
        const int rel_nt0 = nt_base - (k_lo << 2);
        const int rel_nt1 = rel_nt0 + 1;
        sk_st0 = (rel_nt0 < 4) ? stage_lo : stage_hi;
        sk_u0  = ((rel_nt0 & 3) << 2) + tg;
        sk_st1 = (rel_nt1 < 4) ? stage_lo : stage_hi;
        sk_u1  = ((rel_nt1 & 3) << 2) + tg;
    }

    const int ox_a = x0 + gid, ox_b = x0 + gid + 8;
    const int ch0_0 = nt_base * 8 + (tg << 1), ch0_1 = (nt_base + 1) * 8 + (tg << 1);
    const float bv0_0 = __ldg(bias_f32 + ch0_0), bv1_0 = __ldg(bias_f32 + ch0_0 + 1);
    const float bv0_1 = __ldg(bias_f32 + ch0_1), bv1_1 = __ldg(bias_f32 + ch0_1 + 1);
    const int u0 = nt_base * 4 + tg, u1 = (nt_base + 1) * 4 + tg;
    uint32_t* out_u32 = reinterpret_cast<uint32_t*>(out_nhwc);

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int oy = y0 + r_base + r;
        if (oy >= H) break;
        const int sr_smem = r_base + r + 1;
        if (ox_a < W) {
            const size_t px_off = ((size_t)oy * (size_t)W + (size_t)ox_a) * (size_t)C_u32;
            const float2 v0 = unpack_h2(acc[r][0][0]), sk0 = unpack_h2(s_in[sk_st0][sr_smem][gid + 1][sk_u0]);
            const float2 v1 = unpack_h2(acc[r][1][0]), sk1 = unpack_h2(s_in[sk_st1][sr_smem][gid + 1][sk_u1]);
            out_u32[px_off + u0] = pack_h2(apply_act_s(v0.x + bv0_0 + sk0.x, alpha), apply_act_s(v0.y + bv1_0 + sk0.y, alpha));
            out_u32[px_off + u1] = pack_h2(apply_act_s(v1.x + bv0_1 + sk1.x, alpha), apply_act_s(v1.y + bv1_1 + sk1.y, alpha));
        }
        if (ox_b < W) {
            const size_t px_off = ((size_t)oy * (size_t)W + (size_t)ox_b) * (size_t)C_u32;
            const float2 v0 = unpack_h2(acc[r][0][1]), sk0 = unpack_h2(s_in[sk_st0][sr_smem][gid + 9][sk_u0]);
            const float2 v1 = unpack_h2(acc[r][1][1]), sk1 = unpack_h2(s_in[sk_st1][sr_smem][gid + 9][sk_u1]);
            out_u32[px_off + u0] = pack_h2(apply_act_s(v0.x + bv0_0 + sk0.x, alpha), apply_act_s(v0.y + bv1_0 + sk0.y, alpha));
            out_u32[px_off + u1] = pack_h2(apply_act_s(v1.x + bv0_1 + sk1.x, alpha), apply_act_s(v1.y + bv1_1 + sk1.y, alpha));
        }
    }
}

extern "C" __global__ void NEO_LB_WIDE48_8X16 tc_resconv_wide48_8x16_f16(
    const uint16_t* __restrict__ in_nhwc, const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, uint16_t* __restrict__ out_nhwc, int H, int W, int C, float alpha)
{ tc_resconv_wide_8x16_f16_impl<3, 192>(in_nhwc, w_coal, bias_f32, out_nhwc, H, W, C, alpha); }

extern "C" __global__ void NEO_LB_WIDE64_8X16 tc_resconv_wide64_8x16_f16(
    const uint16_t* __restrict__ in_nhwc, const uint32_t* __restrict__ w_coal,
    const float* __restrict__ bias_f32, uint16_t* __restrict__ out_nhwc, int H, int W, int C, float alpha)
{ tc_resconv_wide_8x16_f16_impl<4, 256>(in_nhwc, w_coal, bias_f32, out_nhwc, H, W, C, alpha); }

// 4-F16-F: 2-stage pipelined Split-K wide32 ResConv (sm_75 register-prefetch + sm_80+ cp.async.ca)
//   Splits C/32 K-chunks across ksplit CTAs (zero redundant SMEM/GMEM loads across splits!).
//   Grid: ((W+15)/16, (H+3)/4, (C/32)*ksplit), Block: 128
extern "C" __global__ void NEO_LB_WIDE32_F16 tc_resconv_wide32_f16_splitk(
    const uint16_t* __restrict__ in_nhwc,
    const uint32_t* __restrict__ w_coal,
    uint16_t* __restrict__ ws_nhwc,
    int H, int W, int C, int ksplit)
{
    int bx, by;
    swizzle_xy_4(bx, by);
    const int x0 = bx * 16, y0 = by * 4;
    if (x0 >= W || y0 >= H) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ __align__(16) uint32_t s_in[2][6][18][20];
    const uint4* in_u4 = reinterpret_cast<const uint4*>(in_nhwc);
    const int C_u4 = C >> 3;
    const int C_u32 = C >> 1;
    const int Nt_total = C >> 3;
    const int n_k32 = C >> 5;

    const int oc_blk = blockIdx.z / ksplit;
    const int kz = blockIdx.z - oc_blk * ksplit;
    const int k32_start = (kz * n_k32) / ksplit;
    const int k32_end = ((kz + 1) * n_k32) / ksplit;

    const int r0 = (wid & 1) << 1, r1 = r0 + 1;
    const int nt_base = (oc_blk * 2 + (wid >> 1)) << 1;
    const int oy0 = y0 + r0, oy1 = y0 + r1;
    const int px = lane & 15, kh_u32 = (lane >> 4) << 2;
    const int gid = lane >> 2, tg = lane & 3;
    const bool active = (oy0 < H);

    uint32_t acc0[2][2] = {{0u, 0u}, {0u, 0u}};
    uint32_t acc1[2][2] = {{0u, 0u}, {0u, 0u}};

    auto compute_dk = [&](int stage, int k32, int dk) {
        const int kt_base = k32 << 1;
        const int k_off = dk << 3;
        const uint32_t* w_k = w_coal + (((kt_base + dk) * 9) * Nt_total + nt_base) * 64;
        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            const int sr0 = r0 + ky, sr1 = r1 + ky;
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const uint32_t* w_tap = w_k + ((ky * 3 + kx) * Nt_total) * 64;
                uint32_t p0_a0, p0_a1, p0_a2, p0_a3;
                uint32_t p1_a0, p1_a1, p1_a2, p1_a3;
                ldmatrix_x4(p0_a0, p0_a1, p0_a2, p0_a3, &s_in[stage][sr0][px + kx][k_off + kh_u32]);
                ldmatrix_x4(p1_a0, p1_a1, p1_a2, p1_a3, &s_in[stage][sr1][px + kx][k_off + kh_u32]);
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint32_t* w_i = w_tap + (i << 6);
                    const uint32_t b0 = __ldg(w_i + lane), b1 = __ldg(w_i + 32 + lane);
                    mma_m16n8k16_f16(acc0[i][0], acc0[i][1], p0_a0, p0_a1, p0_a2, p0_a3, b0, b1);
                    mma_m16n8k16_f16(acc1[i][0], acc1[i][1], p1_a0, p1_a1, p1_a2, p1_a3, b0, b1);
                }
            }
        }
    };

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    auto load_q = [&](int q, int k_base_u4) -> uint4 {
        const int p = q >> 2, v = q & 3;
        const int sr = p / 18, sc = p - sr * 18;
        const int iy = y0 + sr - 1, ix = x0 + sc - 1;
        const bool ok = (iy >= 0 && iy < H && ix >= 0 && ix < W);
        return ok ? __ldg(in_u4 + ((size_t)iy * (size_t)W + (size_t)ix) * (size_t)C_u4 + (k_base_u4 + v))
                  : make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_q = [&](int stage, int q, uint4 val) {
        const int p = q >> 2, v = q & 3;
        const int sr = p / 18, sc = p - sr * 18;
        *reinterpret_cast<uint4*>(&s_in[stage][sr][sc][v << 2]) = val;
    };
    if (k32_start < k32_end) {
        const int kb0 = k32_start << 2;
        uint4 p0 = load_q(tid, kb0);
        uint4 p1 = load_q(tid + 128, kb0);
        uint4 p2 = load_q(tid + 256, kb0);
        uint4 p3 = (tid < 48) ? load_q(tid + 384, kb0) : make_uint4(0u, 0u, 0u, 0u);
        store_q(0, tid, p0);
        store_q(0, tid + 128, p1);
        store_q(0, tid + 256, p2);
        if (tid < 48) store_q(0, tid + 384, p3);
        __syncthreads();
    }
    int cur = 0;
    for (int k32 = k32_start; k32 < k32_end; ++k32) {
        const bool has_nxt = (k32 + 1 < k32_end);
        const int nxt = cur ^ 1;
        const int kb_nxt = (k32 + 1) << 2;
        uint4 p0, p1;
        if (has_nxt) {
            p0 = load_q(tid, kb_nxt);
            p1 = load_q(tid + 128, kb_nxt);
        }
        if (active) compute_dk(cur, k32, 0);
        if (has_nxt) {
            store_q(nxt, tid, p0);
            store_q(nxt, tid + 128, p1);
            p0 = load_q(tid + 256, kb_nxt);
            if (tid < 48) p1 = load_q(tid + 384, kb_nxt);
        }
        if (active) compute_dk(cur, k32, 1);
        if (has_nxt) {
            store_q(nxt, tid + 256, p0);
            if (tid < 48) store_q(nxt, tid + 384, p1);
            __syncthreads();
            cur = nxt;
        }
    }
#else
    auto load_stage = [&](int stage, int k32) {
        const int k_base_u4 = k32 << 2;
        for (int q = tid; q < 6 * 18 * 4; q += 128) {
            const int p = q >> 2, v = q & 3;
            const int sr = p / 18, sc = p - sr * 18;
            const int iy = y0 + sr - 1, ix = x0 + sc - 1;
            const bool ok = (iy >= 0 && iy < H && ix >= 0 && ix < W);
            cp_async_16_zfill(&s_in[stage][sr][sc][v << 2],
                ok ? (in_u4 + ((size_t)iy * (size_t)W + (size_t)ix) * (size_t)C_u4 + (k_base_u4 + v)) : in_u4, ok);
        }
        cp_async_commit();
    };
    if (k32_start < k32_end) {
        load_stage(0, k32_start);
    }
    int cur = 0;
    for (int k32 = k32_start; k32 < k32_end; ++k32) {
        const bool has_nxt = (k32 + 1 < k32_end);
        const int nxt = cur ^ 1;
        if (has_nxt) {
            load_stage(nxt, k32 + 1);
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();
        if (active) {
            #pragma unroll 1
            for (int dk = 0; dk < 2; ++dk) compute_dk(cur, k32, dk);
        }
        if (has_nxt) {
            __syncthreads();
            cur = nxt;
        }
    }
#endif

    if (!active) return;

    const int ox_a = x0 + gid, ox_b = x0 + gid + 8;
    uint32_t* ws_u32 = reinterpret_cast<uint32_t*>(ws_nhwc) + (size_t)kz * (size_t)H * (size_t)W * (size_t)C_u32;
    const int u0 = nt_base * 4 + tg;
    const int u1 = (nt_base + 1) * 4 + tg;
    if (ox_a < W) {
        const size_t o0 = ((size_t)oy0 * (size_t)W + (size_t)ox_a) * (size_t)C_u32;
        ws_u32[o0 + u0] = acc0[0][0];
        ws_u32[o0 + u1] = acc0[1][0];
        if (oy1 < H) {
            const size_t o1 = ((size_t)oy1 * (size_t)W + (size_t)ox_a) * (size_t)C_u32;
            ws_u32[o1 + u0] = acc1[0][0];
            ws_u32[o1 + u1] = acc1[1][0];
        }
    }
    if (ox_b < W) {
        const size_t o0 = ((size_t)oy0 * (size_t)W + (size_t)ox_b) * (size_t)C_u32;
        ws_u32[o0 + u0] = acc0[0][1];
        ws_u32[o0 + u1] = acc0[1][1];
        if (oy1 < H) {
            const size_t o1 = ((size_t)oy1 * (size_t)W + (size_t)ox_b) * (size_t)C_u32;
            ws_u32[o1 + u0] = acc1[0][1];
            ws_u32[o1 + u1] = acc1[1][1];
        }
    }
}

// Vectorized 128-bit Split-K epilogue: sums ksplit FP16 partials + bias + skip in FP32 + LeakyReLU
extern "C" __global__ void __launch_bounds__(256) tc_splitk_reduce_res(
    const uint16_t* __restrict__ ws_nhwc,
    const uint16_t* __restrict__ in_nhwc,
    const float* __restrict__ bias_f32,
    uint16_t* __restrict__ out_nhwc,
    int HW, int C, int ksplit, float alpha)
{
    const int C_u4 = C >> 3;
    const size_t total_u4 = (size_t)HW * (size_t)C_u4;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_u4) return;

    const int cu4 = (int)(idx % (size_t)C_u4);
    const float4 b0 = __ldg(reinterpret_cast<const float4*>(bias_f32) + (cu4 << 1));
    const float4 b1 = __ldg(reinterpret_cast<const float4*>(bias_f32) + (cu4 << 1) + 1);
    const uint4 sk = __ldg(reinterpret_cast<const uint4*>(in_nhwc) + idx);
    const float2 s0 = unpack_h2(sk.x), s1 = unpack_h2(sk.y), s2 = unpack_h2(sk.z), s3 = unpack_h2(sk.w);

    float v0 = b0.x + s0.x, v1 = b0.y + s0.y, v2 = b0.z + s1.x, v3 = b0.w + s1.y;
    float v4 = b1.x + s2.x, v5 = b1.y + s2.y, v6 = b1.z + s3.x, v7 = b1.w + s3.y;

    const uint4* ws_u4 = reinterpret_cast<const uint4*>(ws_nhwc);
    for (int kz = 0; kz < ksplit; ++kz) {
        const uint4 p = __ldg(ws_u4 + (size_t)kz * total_u4 + idx);
        const float2 p0 = unpack_h2(p.x), p1 = unpack_h2(p.y), p2 = unpack_h2(p.z), p3 = unpack_h2(p.w);
        v0 += p0.x; v1 += p0.y; v2 += p1.x; v3 += p1.y;
        v4 += p2.x; v5 += p2.y; v6 += p3.x; v7 += p3.y;
    }

    uint4 o;
    o.x = pack_h2(apply_act_s(v0, alpha), apply_act_s(v1, alpha));
    o.y = pack_h2(apply_act_s(v2, alpha), apply_act_s(v3, alpha));
    o.z = pack_h2(apply_act_s(v4, alpha), apply_act_s(v5, alpha));
    o.w = pack_h2(apply_act_s(v6, alpha), apply_act_s(v7, alpha));
    reinterpret_cast<uint4*>(out_nhwc)[idx] = o;
}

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

// =========================================================================
// PRIMITIVE 5-F16 (sm_80+): FusedLastConvD2S4 with cp.async + ldmatrix.x4 + f16 MMA
//   5A-F16. tc_lastconv_32to5_d2s4_f16:   8x16 tile, 2 rows x 5 N-tiles/warp (2x weight reuse, 1.41x halo!)
//   5B-F16. tc_lastconv_d2s4_general_f16: 4x16 tile, 8 final ch/CTA (8 N-tiles/warp -> 2x fewer reloads!)
// =========================================================================

extern "C" __global__ void NEO_LB_LC_32TO5_F16 tc_lastconv_32to5_d2s4_f16(
    const uint16_t* __restrict__ in_nhwc,
    const uint32_t* __restrict__ w_coal, // [2, 9, 10, 64]
    const float* __restrict__ bias_f32,
    uint16_t* __restrict__ out_planar, int H, int W)
{
    const int x0 = blockIdx.x * 16, y0 = blockIdx.y * 8;
    if (x0 >= W || y0 >= H) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ __align__(16) uint32_t s_in[10][18][20];
    const uint4* in_u4 = reinterpret_cast<const uint4*>(in_nhwc);

    for (int q = tid; q < 10 * 18 * 4; q += 256) {
        const int p = q >> 2, v = q & 3;
        const int sr = p / 18, sc = p - sr * 18;
        const int iy = y0 + sr - 1, ix = x0 + sc - 1;
        const bool ok = (iy >= 0 && iy < H && ix >= 0 && ix < W);
        cp_async_16_zfill(&s_in[sr][sc][v << 2],
            ok ? (in_u4 + ((size_t)iy * (size_t)W + (size_t)ix) * 4 + v) : in_u4, ok);
    }
    cp_async_wait_all();
    __syncthreads();

    const int r0 = (wid & 3) << 1, r1 = r0 + 1;
    const int n_half = wid >> 2;
    const int oy0 = y0 + r0, oy1 = y0 + r1;
    if (oy0 >= H) return;
    const int px = lane & 15, kh_u32 = (lane >> 4) << 2;
    const int gid = lane >> 2, tg = lane & 3;
    const int nt_base = n_half * 5;

    uint32_t acc0[5][2], acc1[5][2];
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        acc0[i][0] = acc0[i][1] = 0u;
        acc1[i][0] = acc1[i][1] = 0u;
    }

    #pragma unroll 1
    for (int dk = 0; dk < 2; ++dk) {
        const int k_off = dk << 3;
        const uint32_t* w_k = w_coal + ((dk * 9) * 10 + nt_base) * 64;
        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            const int sr0 = r0 + ky, sr1 = r1 + ky;
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const uint32_t* w_tap = w_k + ((ky * 3 + kx) * 10) * 64;
                uint32_t p0_a0, p0_a1, p0_a2, p0_a3;
                uint32_t p1_a0, p1_a1, p1_a2, p1_a3;
                ldmatrix_x4(p0_a0, p0_a1, p0_a2, p0_a3, &s_in[sr0][px + kx][k_off + kh_u32]);
                ldmatrix_x4(p1_a0, p1_a1, p1_a2, p1_a3, &s_in[sr1][px + kx][k_off + kh_u32]);
                #pragma unroll
                for (int i = 0; i < 5; ++i) {
                    const uint32_t* w_i = w_tap + (i << 6);
                    const uint32_t b0 = __ldg(w_i + lane), b1 = __ldg(w_i + 32 + lane);
                    mma_m16n8k16_f16(acc0[i][0], acc0[i][1], p0_a0, p0_a1, p0_a2, p0_a3, b0, b1);
                    mma_m16n8k16_f16(acc1[i][0], acc1[i][1], p1_a0, p1_a1, p1_a2, p1_a3, b0, b1);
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
        const float b0 = __ldg(bias_f32 + nt * 8 + (tg << 1));
        const float b1 = __ldg(bias_f32 + nt * 8 + (tg << 1) + 1);
        const int y4_0 = (oy0 << 2) + ((nt & 1) << 1) + sr_off;
        uint32_t* row0 = out_u32 + (size_t)oc * HW4_u32 + (size_t)y4_0 * W4_u32;
        const float2 v0a = unpack_h2(acc0[i][0]), v0b = unpack_h2(acc0[i][1]);
        if (ox_a < W) row0[(ox_a << 1) + pair_off] = pack_h2(v0a.x + b0, v0a.y + b1);
        if (ox_b < W) row0[(ox_b << 1) + pair_off] = pack_h2(v0b.x + b0, v0b.y + b1);
        if (oy1 < H) {
            const int y4_1 = (oy1 << 2) + ((nt & 1) << 1) + sr_off;
            uint32_t* row1 = out_u32 + (size_t)oc * HW4_u32 + (size_t)y4_1 * W4_u32;
            const float2 v1a = unpack_h2(acc1[i][0]), v1b = unpack_h2(acc1[i][1]);
            if (ox_a < W) row1[(ox_a << 1) + pair_off] = pack_h2(v1a.x + b0, v1a.y + b1);
            if (ox_b < W) row1[(ox_b << 1) + pair_off] = pack_h2(v1b.x + b0, v1b.y + b1);
        }
    }
}

// 5B-F16. Specialized C_out=5 (any C_in % 16 == 0): 8x16 tile, 256t, 2 rows x 5 N-tiles/warp, gz=1!
extern "C" __global__ void NEO_LB_LC_C5_F16 tc_lastconv_c5_d2s4_f16(
    const uint16_t* __restrict__ in_nhwc,
    const uint32_t* __restrict__ w_coal, // [C_in/16, 9, 10, 64]
    const float* __restrict__ bias_f32,
    uint16_t* __restrict__ out_planar, int H, int W, int C_in)
{
    const int x0 = blockIdx.x * 16, y0 = blockIdx.y * 8;
    if (x0 >= W || y0 >= H) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ __align__(16) uint32_t s_in[10][18][20];
    const uint4* in_u4 = reinterpret_cast<const uint4*>(in_nhwc);
    const int Cin_u4 = C_in >> 3;

    const int r0 = (wid & 3) << 1, r1 = r0 + 1;
    const int n_half = wid >> 2;
    const int oy0 = y0 + r0, oy1 = y0 + r1;
    const int px = lane & 15, kh_u32 = (lane >> 4) << 2;
    const int gid = lane >> 2, tg = lane & 3;
    const int nt_base = n_half * 5;
    const bool active = (oy0 < H);

    uint32_t acc0[5][2], acc1[5][2];
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        acc0[i][0] = acc0[i][1] = 0u;
        acc1[i][0] = acc1[i][1] = 0u;
    }

    for (int k_base_u4 = 0; k_base_u4 < Cin_u4; k_base_u4 += 4) {
        const bool full32 = (Cin_u4 - k_base_u4) >= 4;
        const int n_u4 = full32 ? 4 : 2;
        const int sh = full32 ? 2 : 1;
        const int mask = n_u4 - 1;
        for (int q = tid; q < 10 * 18 * n_u4; q += 256) {
            const int p = q >> sh, v = q & mask;
            const int sr = p / 18, sc = p - sr * 18;
            const int iy = y0 + sr - 1, ix = x0 + sc - 1;
            const bool ok = (iy >= 0 && iy < H && ix >= 0 && ix < W);
            cp_async_16_zfill(&s_in[sr][sc][v << 2],
                ok ? (in_u4 + ((size_t)iy * (size_t)W + (size_t)ix) * (size_t)Cin_u4 + (k_base_u4 + v)) : in_u4, ok);
        }
        cp_async_wait_all();
        __syncthreads();

        if (active) {
            const int kt_base = k_base_u4 >> 1;
            const int n_kt = full32 ? 2 : 1;
            #pragma unroll 1
            for (int dk = 0; dk < n_kt; ++dk) {
                const int k_off = dk << 3;
                const uint32_t* w_k = w_coal + (((kt_base + dk) * 9) * 10 + nt_base) * 64;
                #pragma unroll
                for (int ky = 0; ky < 3; ++ky) {
                    const int sr0 = r0 + ky, sr1 = r1 + ky;
                    #pragma unroll
                    for (int kx = 0; kx < 3; ++kx) {
                        const uint32_t* w_tap = w_k + ((ky * 3 + kx) * 10) * 64;
                        uint32_t p0_a0, p0_a1, p0_a2, p0_a3;
                        uint32_t p1_a0, p1_a1, p1_a2, p1_a3;
                        ldmatrix_x4(p0_a0, p0_a1, p0_a2, p0_a3, &s_in[sr0][px + kx][k_off + kh_u32]);
                        ldmatrix_x4(p1_a0, p1_a1, p1_a2, p1_a3, &s_in[sr1][px + kx][k_off + kh_u32]);
                        #pragma unroll
                        for (int i = 0; i < 5; ++i) {
                            const uint32_t* w_i = w_tap + (i << 6);
                            const uint32_t b0 = __ldg(w_i + lane), b1 = __ldg(w_i + 32 + lane);
                            mma_m16n8k16_f16(acc0[i][0], acc0[i][1], p0_a0, p0_a1, p0_a2, p0_a3, b0, b1);
                            mma_m16n8k16_f16(acc1[i][0], acc1[i][1], p1_a0, p1_a1, p1_a2, p1_a3, b0, b1);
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
    for (int i = 0; i < 5; ++i) {
        const int nt = nt_base + i;
        const int oc = nt >> 1;
        const float b0 = __ldg(bias_f32 + nt * 8 + (tg << 1));
        const float b1 = __ldg(bias_f32 + nt * 8 + (tg << 1) + 1);
        const int y4_0 = (oy0 << 2) + ((nt & 1) << 1) + sr_off;
        uint32_t* row0 = out_u32 + (size_t)oc * HW4_u32 + (size_t)y4_0 * W4_u32;
        const float2 v0a = unpack_h2(acc0[i][0]), v0b = unpack_h2(acc0[i][1]);
        if (ox_a < W) row0[(ox_a << 1) + pair_off] = pack_h2(v0a.x + b0, v0a.y + b1);
        if (ox_b < W) row0[(ox_b << 1) + pair_off] = pack_h2(v0b.x + b0, v0b.y + b1);
        if (oy1 < H) {
            const int y4_1 = (oy1 << 2) + ((nt & 1) << 1) + sr_off;
            uint32_t* row1 = out_u32 + (size_t)oc * HW4_u32 + (size_t)y4_1 * W4_u32;
            const float2 v1a = unpack_h2(acc1[i][0]), v1b = unpack_h2(acc1[i][1]);
            if (ox_a < W) row1[(ox_a << 1) + pair_off] = pack_h2(v1a.x + b0, v1a.y + b1);
            if (ox_b < W) row1[(ox_b << 1) + pair_off] = pack_h2(v1b.x + b0, v1b.y + b1);
        }
    }
}

// 5C-F16. Universal LastConvD2S4 f16: 128t, 4x16 tile, 2-stage cp.async.ca pipelined + 2D L2 swizzle!
// Grid: ((W+15)/16, (H+3)/4, (C_out+3)/4), Block: 128
extern "C" __global__ void NEO_LB_LC_GEN_F16 tc_lastconv_d2s4_general_f16(
    const uint16_t* __restrict__ in_nhwc,
    const uint32_t* __restrict__ w_coal, // [C_in/16, 9, 2*C_out, 64]
    const float* __restrict__ bias_f32,
    uint16_t* __restrict__ out_planar,
    int H, int W, int C_in, int C_out)
{
    int bx, by;
    swizzle_xy_4(bx, by);
    const int x0 = bx * 16, y0 = by * 4;
    if (x0 >= W || y0 >= H) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    constexpr int N_STAGES = 1;
#else
    constexpr int N_STAGES = 2;
#endif
    __shared__ __align__(16) uint32_t s_in[N_STAGES][6][18][20];
    const uint4* in_u4 = reinterpret_cast<const uint4*>(in_nhwc);
    const int Cin_u4 = C_in >> 3;
    const int total_nt = C_out << 1;

    const int r0 = (wid & 1) << 1, r1 = r0 + 1;
    const int n_half = wid >> 1;
    const int oy0 = y0 + r0, oy1 = y0 + r1;
    const int px = lane & 15, kh_u32 = (lane >> 4) << 2;
    const int gid = lane >> 2, tg = lane & 3;
    const int nt_base = blockIdx.z * 8 + n_half * 4; // 4 N-tiles (2 final ch) per warp
    const bool active = (oy0 < H && nt_base < total_nt);

    uint32_t acc0[4][2] = {{0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}};
    uint32_t acc1[4][2] = {{0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}};

    auto load_chunk = [&](int stage, int k_base_u4) {
        const bool full32 = (Cin_u4 - k_base_u4) >= 4;
        const int n_u4 = full32 ? 4 : 2;
        const int sh = full32 ? 2 : 1;
        const int mask = n_u4 - 1;
        for (int q = tid; q < 6 * 18 * n_u4; q += 128) {
            const int p = q >> sh, v = q & mask;
            const int sr = p / 18, sc = p - sr * 18;
            const int iy = y0 + sr - 1, ix = x0 + sc - 1;
            const bool ok = (iy >= 0 && iy < H && ix >= 0 && ix < W);
            cp_async_16_zfill(&s_in[stage][sr][sc][v << 2],
                ok ? (in_u4 + ((size_t)iy * (size_t)W + (size_t)ix) * (size_t)Cin_u4 + (k_base_u4 + v)) : in_u4, ok);
        }
        cp_async_commit();
    };

    auto compute_chunk = [&](int stage, int k_base_u4, bool full32) {
        const int kt_base = k_base_u4 >> 1;
        const int n_kt = full32 ? 2 : 1;
        #pragma unroll 1
        for (int dk = 0; dk < n_kt; ++dk) {
            const int k_off = dk << 3;
            const uint32_t* w_k = w_coal + (((kt_base + dk) * 9) * total_nt + nt_base) * 64;
            #pragma unroll
            for (int ky = 0; ky < 3; ++ky) {
                const int sr0 = r0 + ky, sr1 = r1 + ky;
                #pragma unroll
                for (int kx = 0; kx < 3; ++kx) {
                    const uint32_t* w_tap = w_k + ((ky * 3 + kx) * total_nt) * 64;
                    uint32_t p0_a0, p0_a1, p0_a2, p0_a3;
                    uint32_t p1_a0, p1_a1, p1_a2, p1_a3;
                    ldmatrix_x4(p0_a0, p0_a1, p0_a2, p0_a3, &s_in[stage][sr0][px + kx][k_off + kh_u32]);
                    ldmatrix_x4(p1_a0, p1_a1, p1_a2, p1_a3, &s_in[stage][sr1][px + kx][k_off + kh_u32]);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (nt_base + i < total_nt) {
                            const uint32_t* w_i = w_tap + (i << 6);
                            const uint32_t b0 = __ldg(w_i + lane), b1 = __ldg(w_i + 32 + lane);
                            mma_m16n8k16_f16(acc0[i][0], acc0[i][1], p0_a0, p0_a1, p0_a2, p0_a3, b0, b1);
                            mma_m16n8k16_f16(acc1[i][0], acc1[i][1], p1_a0, p1_a1, p1_a2, p1_a3, b0, b1);
                        }
                    }
                }
            }
        }
    };

    if constexpr (N_STAGES == 1) {
        for (int k_base_u4 = 0; k_base_u4 < Cin_u4; k_base_u4 += 4) {
            const bool full32 = (Cin_u4 - k_base_u4) >= 4;
            load_chunk(0, k_base_u4);
            __syncthreads();
            if (active) compute_chunk(0, k_base_u4, full32);
            __syncthreads();
        }
    } else {
        load_chunk(0, 0);
        int cur = 0;
        for (int k_base_u4 = 0; k_base_u4 < Cin_u4; k_base_u4 += 4) {
            const bool full32 = (Cin_u4 - k_base_u4) >= 4;
            const int nxt = cur ^ 1;
            if (k_base_u4 + 4 < Cin_u4) {
                load_chunk(nxt, k_base_u4 + 4);
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_group<0>();
            }
            __syncthreads();
            if (active) compute_chunk(cur, k_base_u4, full32);
            __syncthreads();
            cur = nxt;
        }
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
        const float b0 = __ldg(bias_f32 + nt * 8 + (tg << 1));
        const float b1 = __ldg(bias_f32 + nt * 8 + (tg << 1) + 1);
        const int y4_0 = (oy0 << 2) + ((nt & 1) << 1) + sr_off;
        uint32_t* row0 = out_u32 + (size_t)oc * HW4_u32 + (size_t)y4_0 * W4_u32;
        const float2 v0a = unpack_h2(acc0[i][0]), v0b = unpack_h2(acc0[i][1]);
        if (ox_a < W) row0[(ox_a << 1) + pair_off] = pack_h2(v0a.x + b0, v0a.y + b1);
        if (ox_b < W) row0[(ox_b << 1) + pair_off] = pack_h2(v0b.x + b0, v0b.y + b1);
        if (oy1 < H) {
            const int y4_1 = (oy1 << 2) + ((nt & 1) << 1) + sr_off;
            uint32_t* row1 = out_u32 + (size_t)oc * HW4_u32 + (size_t)y4_1 * W4_u32;
            const float2 v1a = unpack_h2(acc1[i][0]), v1b = unpack_h2(acc1[i][1]);
            if (ox_a < W) row1[(ox_a << 1) + pair_off] = pack_h2(v1a.x + b0, v1a.y + b1);
            if (ox_b < W) row1[(ox_b << 1) + pair_off] = pack_h2(v1b.x + b0, v1b.y + b1);
        }
    }
}

// =========================================================================
// PRIMITIVE 6: Zero-Copy FinalWarpBlend (Eliminates Full-Res fl_buf[-1]!)
//
// Reads the previous coarse block's (flow_prev_coarse + b_prev_out * df_scale)
// at (Hb, Wb) = (Hf/2, Wf/2) directly and upsamples in FP32 on the fly instead
// of materializing a full-resolution [4, Hf, Wf] FP16 flow buffer (~16.7 MB
// VRAM + ~33.4 MB DRAM read/write saved per 1080p frame, zero precision loss).
// FMT: 0 = NCHW float32, 1 = NHWC float32, 2 = RGB24 uint8
// =========================================================================

__device__ __forceinline__ uint8_t tc_f32_to_u8(float v) {
    return (uint8_t)__float2int_rn(fminf(255.0f, fmaxf(0.0f, v * 255.0f)));
}

__device__ __forceinline__ TapU32 make_tap_strided(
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
    TapU32 t;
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

__device__ __forceinline__ float fetch_f16_tap(const uint16_t* __restrict__ p, const TapU32& t) {
    return t.w00 * f16_to_f32(__ldg(p + t.o00))
         + t.w10 * f16_to_f32(__ldg(p + t.o10))
         + t.w01 * f16_to_f32(__ldg(p + t.o01))
         + t.w11 * f16_to_f32(__ldg(p + t.o11));
}

template <int FMT>
__device__ __forceinline__ void tc_store_pixel(
    void* __restrict__ out_ptr, int x, int y, int H_orig, int W_orig,
    float r, float g, float b)
{
    const uint32_t oidx = (uint32_t)y * (uint32_t)W_orig + (uint32_t)x;
    if constexpr (FMT == 0) {
        float* p = static_cast<float*>(out_ptr);
        const uint32_t HWo = (uint32_t)H_orig * (uint32_t)W_orig;
        p[oidx]            = r;
        p[HWo + oidx]      = g;
        p[2u * HWo + oidx] = b;
    } else if constexpr (FMT == 1) {
        float* p = static_cast<float*>(out_ptr) + 3u * oidx;
        p[0] = r; p[1] = g; p[2] = b;
    } else {
        uint8_t* p = static_cast<uint8_t*>(out_ptr) + 3u * oidx;
        p[0] = tc_f32_to_u8(r);
        p[1] = tc_f32_to_u8(g);
        p[2] = tc_f32_to_u8(b);
    }
}

template <int FMT>
__device__ __forceinline__ void tc_final_warp_blend_coarse_impl(
    const uint2* __restrict__ img0,
    const uint2* __restrict__ img1,
    const uint16_t* __restrict__ flow_prev_coarse,
    const uint16_t* __restrict__ b_prev_out,
    const uint16_t* __restrict__ b_last_out,
    void* __restrict__ out_ptr,
    int H_orig, int W_orig,
    int H_pad, int W_pad,
    int Hf, int Wf,
    int Hb, int Wb,
    float df_scale,
    float flow_mul_x, float flow_mul_y)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W_orig || y >= H_orig) return;

    const uint32_t HWb = (uint32_t)Hb * (uint32_t)Wb;
    const uint32_t HWf = (uint32_t)Hf * (uint32_t)Wf;

    const TapU32 ctap = make_tap(
        Hb, Wb,
        ((float)x + 0.5f) * ((float)Wb / (float)W_pad) - 0.5f,
        ((float)y + 0.5f) * ((float)Hb / (float)H_pad) - 0.5f);

    auto fetch_cfl = [&](uint32_t c) -> float {
        const uint16_t* bp = b_prev_out + c * HWb;
        float v00 = f16_to_f32(__ldg(bp + ctap.o00)) * df_scale;
        float v10 = f16_to_f32(__ldg(bp + ctap.o10)) * df_scale;
        float v01 = f16_to_f32(__ldg(bp + ctap.o01)) * df_scale;
        float v11 = f16_to_f32(__ldg(bp + ctap.o11)) * df_scale;
        if (flow_prev_coarse != nullptr) {
            const uint16_t* fp = flow_prev_coarse + c * HWb;
            v00 += f16_to_f32(__ldg(fp + ctap.o00));
            v10 += f16_to_f32(__ldg(fp + ctap.o10));
            v01 += f16_to_f32(__ldg(fp + ctap.o01));
            v11 += f16_to_f32(__ldg(fp + ctap.o11));
        }
        return ctap.w00 * v00 + ctap.w10 * v10 + ctap.w01 * v01 + ctap.w11 * v11;
    };

    float f0x, f0y, f1x, f1y, logit;
    if (Hf == H_pad && Wf == W_pad) {
        const uint32_t pidx = (uint32_t)y * (uint32_t)W_pad + (uint32_t)x;
        f0x = (fetch_cfl(0u) + f16_to_f32(__ldg(b_last_out + 0u * HWf + pidx))) * flow_mul_x;
        f0y = (fetch_cfl(1u) + f16_to_f32(__ldg(b_last_out + 1u * HWf + pidx))) * flow_mul_y;
        f1x = (fetch_cfl(2u) + f16_to_f32(__ldg(b_last_out + 2u * HWf + pidx))) * flow_mul_x;
        f1y = (fetch_cfl(3u) + f16_to_f32(__ldg(b_last_out + 3u * HWf + pidx))) * flow_mul_y;
        logit = f16_to_f32(__ldg(b_last_out + 4u * HWf + pidx));
    } else {
        const TapU32 ftap = make_tap(
            Hf, Wf,
            ((float)x + 0.5f) * ((float)Wf / (float)W_pad) - 0.5f,
            ((float)y + 0.5f) * ((float)Hf / (float)H_pad) - 0.5f);
        f0x = (fetch_cfl(0u) + fetch_f16_tap(b_last_out + 0u * HWf, ftap)) * flow_mul_x;
        f0y = (fetch_cfl(1u) + fetch_f16_tap(b_last_out + 1u * HWf, ftap)) * flow_mul_y;
        f1x = (fetch_cfl(2u) + fetch_f16_tap(b_last_out + 2u * HWf, ftap)) * flow_mul_x;
        f1y = (fetch_cfl(3u) + fetch_f16_tap(b_last_out + 3u * HWf, ftap)) * flow_mul_y;
        logit = fetch_f16_tap(b_last_out + 4u * HWf, ftap);
    }

    const float m = 1.0f / (1.0f + __expf(-logit));
    const float inv_m = 1.0f - m;
    float v0[3], v1[3];
    fetch_u2_x3(img0, make_tap_strided(H_orig, W_orig, W_pad, (float)x + f0x, (float)y + f0y), v0);
    fetch_u2_x3(img1, make_tap_strided(H_orig, W_orig, W_pad, (float)x + f1x, (float)y + f1y), v1);
    tc_store_pixel<FMT>(
        out_ptr, x, y, H_orig, W_orig,
        m * v0[0] + inv_m * v1[0],
        m * v0[1] + inv_m * v1[1],
        m * v0[2] + inv_m * v1[2]);
}

template <int FMT>
__device__ __forceinline__ void tc_final_warp_blend_coarse_2x2_impl(
    const uint2* __restrict__ img0,
    const uint2* __restrict__ img1,
    const uint16_t* __restrict__ flow_prev_coarse,
    const uint16_t* __restrict__ b_prev_out,
    const uint16_t* __restrict__ b_last_out,
    void* __restrict__ out_ptr,
    int H_orig, int W_orig,
    int H_pad, int W_pad,
    int Hf, int Wf,
    int Hb, int Wb,
    float df_scale,
    float flow_mul_x, float flow_mul_y)
{
    const int hx = blockIdx.x * blockDim.x + threadIdx.x;
    const int hy = blockIdx.y * blockDim.y + threadIdx.y;
    if (hx >= Wf || hy >= Hf) return;

    const int x0 = hx << 1;
    const int y0 = hy << 1;
    if (x0 >= W_orig || y0 >= H_orig) return;

    const uint32_t HWf = (uint32_t)Hf * (uint32_t)Wf;
    const uint32_t HWb = (uint32_t)Hb * (uint32_t)Wb;

    // 3x3 fine neighborhood on b_last_out [Hf, Wf]
    const int xm = max(hx - 1, 0), xp = min(hx + 1, Wf - 1);
    const int ym = max(hy - 1, 0), yp = min(hy + 1, Hf - 1);
    const uint32_t ry0 = (uint32_t)ym * (uint32_t)Wf;
    const uint32_t ry1 = (uint32_t)hy * (uint32_t)Wf;
    const uint32_t ry2 = (uint32_t)yp * (uint32_t)Wf;

    // 2x2 coarse cell covering all 4 sub-pixels (2*hx+{0,1}, 2*hy+{0,1}) at exact 4x bilinear
    const int cx = hx >> 1, cy = hy >> 1;
    const int cx0 = (hx & 1) ? cx : max(cx - 1, 0);
    const int cx1 = (hx & 1) ? min(cx + 1, Wb - 1) : cx;
    const int cy0 = (hy & 1) ? cy : max(cy - 1, 0);
    const int cy1 = (hy & 1) ? min(cy + 1, Hb - 1) : cy;
    const float wx_a = (hx & 1) ? 0.125f : 0.625f;
    const float wx_b = (hx & 1) ? 0.375f : 0.875f;
    const float wy_a = (hy & 1) ? 0.125f : 0.625f;
    const float wy_b = (hy & 1) ? 0.375f : 0.875f;
    const float iwx_a = 1.0f - wx_a, iwx_b = 1.0f - wx_b;
    const float iwy_a = 1.0f - wy_a, iwy_b = 1.0f - wy_b;
    const uint32_t co00 = (uint32_t)cy0 * (uint32_t)Wb + (uint32_t)cx0;
    const uint32_t co10 = (uint32_t)cy0 * (uint32_t)Wb + (uint32_t)cx1;
    const uint32_t co01 = (uint32_t)cy1 * (uint32_t)Wb + (uint32_t)cx0;
    const uint32_t co11 = (uint32_t)cy1 * (uint32_t)Wb + (uint32_t)cx1;

    auto fetch_flow_ch = [&](uint32_t ch, float scale, float out[4]) {
        const uint16_t* bp = b_prev_out + ch * HWb;
        float c00 = f16_to_f32(__ldg(bp + co00)) * df_scale;
        float c10 = f16_to_f32(__ldg(bp + co10)) * df_scale;
        float c01 = f16_to_f32(__ldg(bp + co01)) * df_scale;
        float c11 = f16_to_f32(__ldg(bp + co11)) * df_scale;
        if (flow_prev_coarse != nullptr) {
            const uint16_t* fp = flow_prev_coarse + ch * HWb;
            c00 += f16_to_f32(__ldg(fp + co00));
            c10 += f16_to_f32(__ldg(fp + co10));
            c01 += f16_to_f32(__ldg(fp + co01));
            c11 += f16_to_f32(__ldg(fp + co11));
        }
        const float cta = iwx_a * c00 + wx_a * c10, ctb = iwx_b * c00 + wx_b * c10;
        const float cba = iwx_a * c01 + wx_a * c11, cbb = iwx_b * c01 + wx_b * c11;
        const float cf0 = iwy_a * cta + wy_a * cba;
        const float cf1 = iwy_a * ctb + wy_a * cbb;
        const float cf2 = iwy_b * cta + wy_b * cba;
        const float cf3 = iwy_b * ctb + wy_b * cbb;

        const uint16_t* lp = b_last_out + ch * HWf;
        const float v00 = f16_to_f32(__ldg(lp + ry0 + xm));
        const float v01 = f16_to_f32(__ldg(lp + ry0 + hx));
        const float v02 = f16_to_f32(__ldg(lp + ry0 + xp));
        const float v10 = f16_to_f32(__ldg(lp + ry1 + xm));
        const float v11 = f16_to_f32(__ldg(lp + ry1 + hx));
        const float v12 = f16_to_f32(__ldg(lp + ry1 + xp));
        const float v20 = f16_to_f32(__ldg(lp + ry2 + xm));
        const float v21 = f16_to_f32(__ldg(lp + ry2 + hx));
        const float v22 = f16_to_f32(__ldg(lp + ry2 + xp));
        const float t0 = 0.25f * v00 + 0.75f * v10;
        const float t1 = 0.25f * v01 + 0.75f * v11;
        const float t2 = 0.25f * v02 + 0.75f * v12;
        const float b0 = 0.75f * v10 + 0.25f * v20;
        const float b1 = 0.75f * v11 + 0.25f * v21;
        const float b2 = 0.75f * v12 + 0.25f * v22;
        out[0] = (cf0 + (0.25f * t0 + 0.75f * t1)) * scale;
        out[1] = (cf1 + (0.75f * t1 + 0.25f * t2)) * scale;
        out[2] = (cf2 + (0.25f * b0 + 0.75f * b1)) * scale;
        out[3] = (cf3 + (0.75f * b1 + 0.25f * b2)) * scale;
    };

    float f0x[4], f0y[4], f1x[4], f1y[4], logit[4];
    fetch_flow_ch(0u, flow_mul_x, f0x);
    fetch_flow_ch(1u, flow_mul_y, f0y);
    fetch_flow_ch(2u, flow_mul_x, f1x);
    fetch_flow_ch(3u, flow_mul_y, f1y);
    {
        const uint16_t* lp = b_last_out + 4u * HWf;
        const float v00 = f16_to_f32(__ldg(lp + ry0 + xm));
        const float v01 = f16_to_f32(__ldg(lp + ry0 + hx));
        const float v02 = f16_to_f32(__ldg(lp + ry0 + xp));
        const float v10 = f16_to_f32(__ldg(lp + ry1 + xm));
        const float v11 = f16_to_f32(__ldg(lp + ry1 + hx));
        const float v12 = f16_to_f32(__ldg(lp + ry1 + xp));
        const float v20 = f16_to_f32(__ldg(lp + ry2 + xm));
        const float v21 = f16_to_f32(__ldg(lp + ry2 + hx));
        const float v22 = f16_to_f32(__ldg(lp + ry2 + xp));
        const float t0 = 0.25f * v00 + 0.75f * v10;
        const float t1 = 0.25f * v01 + 0.75f * v11;
        const float t2 = 0.25f * v02 + 0.75f * v12;
        const float b0 = 0.75f * v10 + 0.25f * v20;
        const float b1 = 0.75f * v11 + 0.25f * v21;
        const float b2 = 0.75f * v12 + 0.25f * v22;
        logit[0] = 0.25f * t0 + 0.75f * t1;
        logit[1] = 0.75f * t1 + 0.25f * t2;
        logit[2] = 0.25f * b0 + 0.75f * b1;
        logit[3] = 0.75f * b1 + 0.25f * b2;
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int x = x0 + (i & 1);
        const int y = y0 + (i >> 1);
        if (x >= W_orig || y >= H_orig) continue;
        const float m = 1.0f / (1.0f + __expf(-logit[i]));
        const float inv_m = 1.0f - m;
        float v0[3], v1[3];
        fetch_u2_x3(img0, make_tap_strided(H_orig, W_orig, W_pad, (float)x + f0x[i], (float)y + f0y[i]), v0);
        fetch_u2_x3(img1, make_tap_strided(H_orig, W_orig, W_pad, (float)x + f1x[i], (float)y + f1y[i]), v1);
        tc_store_pixel<FMT>(
            out_ptr, x, y, H_orig, W_orig,
            m * v0[0] + inv_m * v1[0],
            m * v0[1] + inv_m * v1[1],
            m * v0[2] + inv_m * v1[2]);
    }
}

extern "C" __global__ void tc_final_warp_blend_coarse_nchw_f32(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint16_t* __restrict__ flow_prev_coarse, const uint16_t* __restrict__ b_prev_out,
    const uint16_t* __restrict__ b_last_out, float* __restrict__ out_rgb,
    int H_orig, int W_orig, int H_pad, int W_pad, int Hf, int Wf, int Hb, int Wb,
    float df_scale, float flow_mul_x, float flow_mul_y)
{
    tc_final_warp_blend_coarse_impl<0>(
        img0, img1, flow_prev_coarse, b_prev_out, b_last_out, out_rgb,
        H_orig, W_orig, H_pad, W_pad, Hf, Wf, Hb, Wb, df_scale, flow_mul_x, flow_mul_y);
}

extern "C" __global__ void tc_final_warp_blend_coarse_nhwc_f32(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint16_t* __restrict__ flow_prev_coarse, const uint16_t* __restrict__ b_prev_out,
    const uint16_t* __restrict__ b_last_out, float* __restrict__ out_rgb,
    int H_orig, int W_orig, int H_pad, int W_pad, int Hf, int Wf, int Hb, int Wb,
    float df_scale, float flow_mul_x, float flow_mul_y)
{
    tc_final_warp_blend_coarse_impl<1>(
        img0, img1, flow_prev_coarse, b_prev_out, b_last_out, out_rgb,
        H_orig, W_orig, H_pad, W_pad, Hf, Wf, Hb, Wb, df_scale, flow_mul_x, flow_mul_y);
}

extern "C" __global__ void tc_final_warp_blend_coarse_rgb24_u8(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint16_t* __restrict__ flow_prev_coarse, const uint16_t* __restrict__ b_prev_out,
    const uint16_t* __restrict__ b_last_out, uint8_t* __restrict__ out_rgb,
    int H_orig, int W_orig, int H_pad, int W_pad, int Hf, int Wf, int Hb, int Wb,
    float df_scale, float flow_mul_x, float flow_mul_y)
{
    tc_final_warp_blend_coarse_impl<2>(
        img0, img1, flow_prev_coarse, b_prev_out, b_last_out, out_rgb,
        H_orig, W_orig, H_pad, W_pad, Hf, Wf, Hb, Wb, df_scale, flow_mul_x, flow_mul_y);
}

extern "C" __global__ void tc_final_warp_blend_coarse_nchw_f32_2x2(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint16_t* __restrict__ flow_prev_coarse, const uint16_t* __restrict__ b_prev_out,
    const uint16_t* __restrict__ b_last_out, float* __restrict__ out_rgb,
    int H_orig, int W_orig, int H_pad, int W_pad, int Hf, int Wf, int Hb, int Wb,
    float df_scale, float flow_mul_x, float flow_mul_y)
{
    tc_final_warp_blend_coarse_2x2_impl<0>(
        img0, img1, flow_prev_coarse, b_prev_out, b_last_out, out_rgb,
        H_orig, W_orig, H_pad, W_pad, Hf, Wf, Hb, Wb, df_scale, flow_mul_x, flow_mul_y);
}

extern "C" __global__ void tc_final_warp_blend_coarse_nhwc_f32_2x2(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint16_t* __restrict__ flow_prev_coarse, const uint16_t* __restrict__ b_prev_out,
    const uint16_t* __restrict__ b_last_out, float* __restrict__ out_rgb,
    int H_orig, int W_orig, int H_pad, int W_pad, int Hf, int Wf, int Hb, int Wb,
    float df_scale, float flow_mul_x, float flow_mul_y)
{
    tc_final_warp_blend_coarse_2x2_impl<1>(
        img0, img1, flow_prev_coarse, b_prev_out, b_last_out, out_rgb,
        H_orig, W_orig, H_pad, W_pad, Hf, Wf, Hb, Wb, df_scale, flow_mul_x, flow_mul_y);
}

extern "C" __global__ void tc_final_warp_blend_coarse_rgb24_u8_2x2(
    const uint2* __restrict__ img0, const uint2* __restrict__ img1,
    const uint16_t* __restrict__ flow_prev_coarse, const uint16_t* __restrict__ b_prev_out,
    const uint16_t* __restrict__ b_last_out, uint8_t* __restrict__ out_rgb,
    int H_orig, int W_orig, int H_pad, int W_pad, int Hf, int Wf, int Hb, int Wb,
    float df_scale, float flow_mul_x, float flow_mul_y)
{
    tc_final_warp_blend_coarse_2x2_impl<2>(
        img0, img1, flow_prev_coarse, b_prev_out, b_last_out, out_rgb,
        H_orig, W_orig, H_pad, W_pad, Hf, Wf, Hb, Wb, df_scale, flow_mul_x, flow_mul_y);
}

// =========================================================================
// PRIMITIVE 7: Lightweight 1-warp Tensor Core hardware self-test probe
//
// Verifies ldmatrix.x4 + mma_m16n8k16_{f16,f32} (which expand to 2x m16n8k8
// on Turing sm_75) on distinct upper/lower M and K halves before accepting
// sm_75 devices in CudaFusedBackend.
// Expected output (out_f32[0..3]): {56.0f, 80.0f, 56.0f, 80.0f}.
//   M=0..7:  8*(1*1) + 8*(3*2) = 56.0f
//   M=8..15: 8*(2*1) + 8*(4*2) = 80.0f
// =========================================================================

extern "C" __global__ void __launch_bounds__(32) tc_probe_mma_sm75(float* __restrict__ out_f32)
{
    const int lane = threadIdx.x & 31;
    __shared__ __align__(16) uint32_t s_a[16][8];
    const int m = lane & 15;
    const int half_k = lane >> 4;
    const float a_val = (half_k == 0) ? ((m < 8) ? 1.0f : 2.0f) : ((m < 8) ? 3.0f : 4.0f);
    const uint32_t a_pack = pack_h2(a_val, a_val);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        s_a[m][(half_k << 2) + j] = a_pack;
    }
    __syncwarp();

    uint32_t a0, a1, a2, a3;
    ldmatrix_x4(a0, a1, a2, a3, &s_a[m][half_k << 2]);
    const uint32_t b0 = pack_h2(1.0f, 1.0f);
    const uint32_t b1 = pack_h2(2.0f, 2.0f);

    uint32_t h0 = 0u, h1 = 0u;
    mma_m16n8k16_f16(h0, h1, a0, a1, a2, a3, b0, b1);

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    mma_m16n8k16_f32(f0, f1, f2, f3, a0, a1, a2, a3, b0, b1);

    if (lane == 0) {
        const float2 v0 = unpack_h2(h0);
        const float2 v1 = unpack_h2(h1);
        out_f32[0] = v0.x;
        out_f32[1] = v1.x;
        out_f32[2] = f0;
        out_f32[3] = f2;
    }
}
