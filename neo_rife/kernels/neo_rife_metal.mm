// =========================================================================
// NeoRIFE Native Apple Silicon Backend (MPSGraph + Fused Metal Kernels)
//
// Zero PyTorch · Zero MLX · Zero Xcode required (uses built-in macOS
// MetalPerformanceShadersGraph + runtime MTLDevice newLibraryWithSource).
//
// Build (macOS arm64):
//   clang++ -O3 -std=c++17 -shared -fobjc-arc -arch arm64 \
//       -mmacosx-version-min=13.0 \
//       -o libneo_rife_metal.dylib neo_rife_metal.mm \
//       -framework Metal -framework MetalPerformanceShaders \
//       -framework MetalPerformanceShadersGraph -framework Foundation
//
// MIT License — NeoRIFE Contributors.
// =========================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static NSString* const kNeoRifeMetalSource = @R"(
#include <metal_stdlib>
using namespace metal;

struct Tap {
    uint o00, o10, o01, o11;
    float w00, w10, w01, w11;
};

inline Tap make_tap(int H, int W, float px, float py) {
    px = clamp(px, 0.0f, float(W - 1));
    py = clamp(py, 0.0f, float(H - 1));
    int x0 = int(floor(px));
    int y0 = int(floor(py));
    int x1 = min(x0 + 1, W - 1);
    int y1 = min(y0 + 1, H - 1);
    float wx = px - float(x0);
    float wy = py - float(y0);
    Tap t;
    uint r0 = uint(y0) * uint(W);
    uint r1 = uint(y1) * uint(W);
    t.o00 = r0 + uint(x0);
    t.o10 = r0 + uint(x1);
    t.o01 = r1 + uint(x0);
    t.o11 = r1 + uint(x1);
    float iwx = 1.0f - wx;
    float iwy = 1.0f - wy;
    t.w00 = iwy * iwx;
    t.w10 = iwy * wx;
    t.w01 = wy * iwx;
    t.w11 = wy * wx;
    return t;
}

inline float fetch_nhwc(const device half* p, const Tap t, uint C, uint c) {
    return t.w00 * float(p[t.o00 * C + c])
         + t.w10 * float(p[t.o10 * C + c])
         + t.w01 * float(p[t.o01 * C + c])
         + t.w11 * float(p[t.o11 * C + c]);
}

struct Tap3x3 {
    uint x[3];
    uint row[3];
    float wx[3];
    float wy[3];
};

inline Tap3x3 make_tap3x3(int H, int W, float px, float py) {
    px = clamp(px, -0.5f, float(W) - 0.5f);
    py = clamp(py, -0.5f, float(H) - 0.5f);
    float ux = px - 0.5f;
    float uy = py - 0.5f;
    int ix = int(floor(ux));
    int iy = int(floor(uy));
    float fx = ux - float(ix);
    float fy = uy - float(iy);
    Tap3x3 t;
    t.x[0] = uint(clamp(ix,     0, W - 1));
    t.x[1] = uint(clamp(ix + 1, 0, W - 1));
    t.x[2] = uint(clamp(ix + 2, 0, W - 1));
    t.row[0] = uint(clamp(iy,     0, H - 1)) * uint(W);
    t.row[1] = uint(clamp(iy + 1, 0, H - 1)) * uint(W);
    t.row[2] = uint(clamp(iy + 2, 0, H - 1)) * uint(W);
    t.wx[0] = 0.5f * (1.0f - fx);
    t.wx[1] = 0.5f;
    t.wx[2] = 0.5f * fx;
    t.wy[0] = 0.5f * (1.0f - fy);
    t.wy[1] = 0.5f;
    t.wy[2] = 0.5f * fy;
    return t;
}

inline float fetch_nhwc_box2x2(const device half* p, const Tap3x3 t, uint C, uint c) {
    float acc = 0.0f;
    for (int r = 0; r < 3; ++r) {
        float rv = t.wx[0] * float(p[(t.row[r] + t.x[0]) * C + c])
                 + t.wx[1] * float(p[(t.row[r] + t.x[1]) * C + c])
                 + t.wx[2] * float(p[(t.row[r] + t.x[2]) * C + c]);
        acc += t.wy[r] * rv;
    }
    return acc;
}

inline float fetch_f32_2d(const device float* p, const Tap t) {
    return t.w00 * p[t.o00] + t.w10 * p[t.o10] + t.w01 * p[t.o01] + t.w11 * p[t.o11];
}

inline float eval_t(
    const device float* t_map, int ht_map, int wt_map,
    float t_val, int x, int y, int Ho, int Wo, uint idx)
{
    if (ht_map > 0 && wt_map > 0) {
        if (Ho == ht_map && Wo == wt_map) {
            return t_map[idx];
        }
        float tx = (float(x) + 0.5f) * (float(wt_map) / float(Wo)) - 0.5f;
        float ty = (float(y) + 0.5f) * (float(ht_map) / float(Ho)) - 0.5f;
        return fetch_f32_2d(t_map, make_tap(ht_map, wt_map, tx, ty));
    }
    return t_val;
}

// -------------------------------------------------------------------------
// Edge-clamped input pad -> FP16 NHWC (FMT: 0=NCHW f32, 1=NHWC f32, 2=RGB24 u8)
// -------------------------------------------------------------------------
struct PadParams {
    int H_orig, W_orig, H_pad, W_pad, fmt;
};

kernel void neo_rife_pad_input(
    const device uchar* src_raw [[buffer(0)]],
    device half* dst_nhwc [[buffer(1)]],
    constant PadParams& p [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    uint HW_pad = uint(p.H_pad) * uint(p.W_pad);
    if (idx >= HW_pad) return;
    int y = int(idx / uint(p.W_pad));
    int x = int(idx - uint(y) * uint(p.W_pad));
    int cx = min(x, p.W_orig - 1);
    int cy = min(y, p.H_orig - 1);
    uint sidx = uint(cy) * uint(p.W_orig) + uint(cx);

    float r, g, b;
    if (p.fmt == 0) {
        const device float* pf = reinterpret_cast<const device float*>(src_raw);
        uint HW_orig = uint(p.H_orig) * uint(p.W_orig);
        r = pf[sidx];
        g = pf[HW_orig + sidx];
        b = pf[2u * HW_orig + sidx];
    } else if (p.fmt == 1) {
        const device float* pf = reinterpret_cast<const device float*>(src_raw) + 3u * sidx;
        r = pf[0];
        g = pf[1];
        b = pf[2];
    } else {
        const device uchar* pu = src_raw + 3u * sidx;
        constexpr float inv = 1.0f / 255.0f;
        r = float(pu[0]) * inv;
        g = float(pu[1]) * inv;
        b = float(pu[2]) * inv;
    }

    uint base = idx * 3u;
    dst_nhwc[base + 0] = half(r);
    dst_nhwc[base + 1] = half(g);
    dst_nhwc[base + 2] = half(b);
}

struct DownsampleParams {
    int H_in, W_in, H_out, W_out;
};

kernel void neo_rife_downsample_nhwc(
    const device half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant DownsampleParams& p [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    uint HW_out = uint(p.H_out) * uint(p.W_out);
    if (idx >= HW_out) return;
    int y = int(idx / uint(p.W_out));
    int x = int(idx - uint(y) * uint(p.W_out));
    float sx = (float(x) + 0.5f) * (float(p.W_in) / float(p.W_out)) - 0.5f;
    float sy = (float(y) + 0.5f) * (float(p.H_in) / float(p.H_out)) - 0.5f;
    Tap tap = make_tap(p.H_in, p.W_in, sx, sy);
    uint base = idx * 3u;
    for (uint c = 0; c < 3; ++c) {
        dst[base + c] = half(fetch_nhwc(src, tap, 3, c));
    }
}

// -------------------------------------------------------------------------
// Block 0 pack: bilinear resize + concat [img0, img1, f0, f1, t]
// -------------------------------------------------------------------------
struct PackB0Params {
    int H, W, Ho, Wo, c_enc, ht_map, wt_map;
    float t_val;
};

kernel void neo_rife_pack_b0(
    const device half* img0 [[buffer(0)]],
    const device half* img1 [[buffer(1)]],
    const device half* f0 [[buffer(2)]],
    const device half* f1 [[buffer(3)]],
    const device float* t_map [[buffer(4)]],
    device half* out [[buffer(5)]],
    constant PackB0Params& p [[buffer(6)]],
    uint idx [[thread_position_in_grid]])
{
    uint HWo = uint(p.Ho) * uint(p.Wo);
    if (idx >= HWo) return;
    int y = int(idx / uint(p.Wo));
    int x = int(idx - uint(y) * uint(p.Wo));
    float sx = (float(x) + 0.5f) * (float(p.W) / float(p.Wo)) - 0.5f;
    float sy = (float(y) + 0.5f) * (float(p.H) / float(p.Ho)) - 0.5f;
    Tap tap = make_tap(p.H, p.W, sx, sy);

    uint ce = uint(p.c_enc);
    uint out_c = 6u + 2u * ce + 1u;
    uint base = idx * out_c;
    for (uint c = 0; c < 3; ++c) {
        out[base + c] = half(fetch_nhwc(img0, tap, 3, c));
        out[base + 3 + c] = half(fetch_nhwc(img1, tap, 3, c));
    }
    for (uint c = 0; c < ce; ++c) {
        out[base + 6 + c] = half(fetch_nhwc(f0, tap, ce, c));
        out[base + 6 + ce + c] = half(fetch_nhwc(f1, tap, ce, c));
    }
    out[base + 6 + 2 * ce] = half(eval_t(t_map, p.ht_map, p.wt_map, p.t_val, x, y, p.Ho, p.Wo, idx));
}

// -------------------------------------------------------------------------
// Warp + pack for block k+1 (FP32 coords & bilinear accumulation)
// -------------------------------------------------------------------------
struct WarpPackParams {
    int H, W, Hb, Wb, Ht, Wt;
    int c_enc, c_feat, has_prev, b_out_c;
    int ht_map, wt_map;
    float df_scale, fl_in_scale, t_val;
};

kernel void neo_rife_warp_pack(
    const device half* img0 [[buffer(0)]],
    const device half* img1 [[buffer(1)]],
    const device half* f0 [[buffer(2)]],
    const device half* f1 [[buffer(3)]],
    const device half* flow_prev [[buffer(4)]],
    const device half* b_out [[buffer(5)]],
    const device float* t_map [[buffer(6)]],
    device half* out [[buffer(7)]],
    device half* flow_out [[buffer(8)]],
    constant WarpPackParams& p [[buffer(9)]],
    uint idx [[thread_position_in_grid]])
{
    uint HWt = uint(p.Ht) * uint(p.Wt);
    if (idx >= HWt) return;
    int y = int(idx / uint(p.Wt));
    int x = int(idx - uint(y) * uint(p.Wt));
    float bx = (float(x) + 0.5f) * (float(p.Wb) / float(p.Wt)) - 0.5f;
    float by = (float(y) + 0.5f) * (float(p.Hb) / float(p.Ht)) - 0.5f;
    Tap btap = make_tap(p.Hb, p.Wb, bx, by);

    float fl[4];
    uint boc = uint(p.b_out_c);
    for (uint c = 0; c < 4; ++c) {
        float v = fetch_nhwc(b_out, btap, boc, c) * p.df_scale;
        if (p.has_prev != 0) {
            v += fetch_nhwc(flow_prev, btap, 4, c);
        }
        fl[c] = v;
        flow_out[idx * 4 + c] = half(v);
    }

    float fx = (p.Wt == p.W) ? float(x) : ((float(x) + 0.5f) * (float(p.W) / float(p.Wt)) - 0.5f);
    float fy = (p.Ht == p.H) ? float(y) : ((float(y) + 0.5f) * (float(p.H) / float(p.Ht)) - 0.5f);
    Tap tap0 = make_tap(p.H, p.W, fx + fl[0], fy + fl[1]);
    Tap tap1 = make_tap(p.H, p.W, fx + fl[2], fy + fl[3]);

    uint ce = uint(p.c_enc);
    uint cf = uint(p.c_feat);
    uint out_c = 12u + 2u * ce + cf;
    uint base = idx * out_c;

    for (uint c = 0; c < 3; ++c) {
        out[base + c] = half(fetch_nhwc(img0, tap0, 3, c));
        out[base + 3 + c] = half(fetch_nhwc(img1, tap1, 3, c));
    }
    if (p.Wt < p.W || p.Ht < p.H) {
        Tap3x3 ftap0 = make_tap3x3(p.H, p.W, fx + fl[0], fy + fl[1]);
        Tap3x3 ftap1 = make_tap3x3(p.H, p.W, fx + fl[2], fy + fl[3]);
        for (uint c = 0; c < ce; ++c) {
            out[base + 6 + c] = half(fetch_nhwc_box2x2(f0, ftap0, ce, c));
            out[base + 6 + ce + c] = half(fetch_nhwc_box2x2(f1, ftap1, ce, c));
        }
    } else {
        for (uint c = 0; c < ce; ++c) {
            out[base + 6 + c] = half(fetch_nhwc(f0, tap0, ce, c));
            out[base + 6 + ce + c] = half(fetch_nhwc(f1, tap1, ce, c));
        }
    }
    uint ch = 6u + 2u * ce;
    out[base + ch] = half(eval_t(t_map, p.ht_map, p.wt_map, p.t_val, x, y, p.Ht, p.Wt, idx));
    ch += 1u;
    uint n_mf = 1u + cf;
    for (uint c = 0; c < n_mf; ++c) {
        out[base + ch + c] = half(fetch_nhwc(b_out, btap, boc, 4 + c));
    }
    ch += n_mf;
    for (uint c = 0; c < 4; ++c) {
        out[base + ch + c] = half(fl[c] * p.fl_in_scale);
    }
}

// -------------------------------------------------------------------------
// Final warp + sigmoid blend + crop to H_orig x W_orig
// FMT: 0=NCHW f32, 1=NHWC f32, 2=RGB24 u8
// -------------------------------------------------------------------------
struct FinalBlendParams {
    int H_orig, W_orig, H_pad, W_pad, H_f, W_f, fmt;
    float fmx, fmy;
};

kernel void neo_rife_final_blend(
    const device half* img0 [[buffer(0)]],
    const device half* img1 [[buffer(1)]],
    const device half* flow_prev [[buffer(2)]],
    const device half* b_out [[buffer(3)]],
    device uchar* dst_raw [[buffer(4)]],
    constant FinalBlendParams& p [[buffer(5)]],
    uint idx [[thread_position_in_grid]])
{
    uint HW_orig = uint(p.H_orig) * uint(p.W_orig);
    if (idx >= HW_orig) return;
    int y = int(idx / uint(p.W_orig));
    int x = int(idx - uint(y) * uint(p.W_orig));

    float fl0, fl1, fl2, fl3, mask_logit;
    if (p.H_f == p.H_pad && p.W_f == p.W_pad) {
        uint fidx = uint(y) * uint(p.W_f) + uint(x);
        fl0 = float(flow_prev[fidx * 4 + 0]) + float(b_out[fidx * 5 + 0]);
        fl1 = float(flow_prev[fidx * 4 + 1]) + float(b_out[fidx * 5 + 1]);
        fl2 = float(flow_prev[fidx * 4 + 2]) + float(b_out[fidx * 5 + 2]);
        fl3 = float(flow_prev[fidx * 4 + 3]) + float(b_out[fidx * 5 + 3]);
        mask_logit = float(b_out[fidx * 5 + 4]);
    } else {
        float fx = (float(x) + 0.5f) * (float(p.W_f) / float(p.W_pad)) - 0.5f;
        float fy = (float(y) + 0.5f) * (float(p.H_f) / float(p.H_pad)) - 0.5f;
        Tap ftap = make_tap(p.H_f, p.W_f, fx, fy);
        fl0 = (fetch_nhwc(flow_prev, ftap, 4, 0) + fetch_nhwc(b_out, ftap, 5, 0)) * p.fmx;
        fl1 = (fetch_nhwc(flow_prev, ftap, 4, 1) + fetch_nhwc(b_out, ftap, 5, 1)) * p.fmy;
        fl2 = (fetch_nhwc(flow_prev, ftap, 4, 2) + fetch_nhwc(b_out, ftap, 5, 2)) * p.fmx;
        fl3 = (fetch_nhwc(flow_prev, ftap, 4, 3) + fetch_nhwc(b_out, ftap, 5, 3)) * p.fmy;
        mask_logit = fetch_nhwc(b_out, ftap, 5, 4);
    }

    float m = 1.0f / (1.0f + exp(-mask_logit));
    float im = 1.0f - m;
    Tap t0 = make_tap(p.H_pad, p.W_pad, float(x) + fl0, float(y) + fl1);
    Tap t1 = make_tap(p.H_pad, p.W_pad, float(x) + fl2, float(y) + fl3);

    float rgb[3];
    for (uint c = 0; c < 3; ++c) {
        float c0 = fetch_nhwc(img0, t0, 3, c);
        float c1 = fetch_nhwc(img1, t1, 3, c);
        rgb[c] = clamp(c0 * m + c1 * im, 0.0f, 1.0f);
    }

    if (p.fmt == 0) {
        device float* pf = reinterpret_cast<device float*>(dst_raw);
        pf[idx] = rgb[0];
        pf[HW_orig + idx] = rgb[1];
        pf[2u * HW_orig + idx] = rgb[2];
    } else if (p.fmt == 1) {
        device float* pf = reinterpret_cast<device float*>(dst_raw) + 3u * idx;
        pf[0] = rgb[0];
        pf[1] = rgb[1];
        pf[2] = rgb[2];
    } else {
        device uchar* pu = dst_raw + 3u * idx;
        pu[0] = uchar(rint(rgb[0] * 255.0f));
        pu[1] = uchar(rint(rgb[1] * 255.0f));
        pu[2] = uchar(rint(rgb[2] * 255.0f));
    }
}
)";

struct ConvLayerDesc {
    const void* w_f16;      // [kH, kW, C_in, C_out] (HWIO, float16)
    const void* b_f16;      // [C_out] (float16)
    const void* prelu_f16;  // optional [C_out] float16 slope, or nullptr for LeakyReLU
    int kh, kw, cin, cout, stride, pad;
    float leaky_alpha;
};

struct CompiledSubgraph {
    MPSGraph* graph = nil;
    MPSGraphExecutable* exec = nil;
    NSArray<NSNumber*>* in_shape = nil;
    NSArray<NSNumber*>* out_shape = nil;
};

static MPSGraphTensor* add_conv2d(MPSGraph* g, MPSGraphTensor* x, const ConvLayerDesc& d) {
    NSData* wdata = [NSData dataWithBytes:d.w_f16 length:(size_t)d.kh * d.kw * d.cin * d.cout * 2];
    NSData* bdata = [NSData dataWithBytes:d.b_f16 length:(size_t)d.cout * 2];
    MPSGraphTensor* w = [g constantWithData:wdata
                                      shape:@[@(d.kh), @(d.kw), @(d.cin), @(d.cout)]
                                   dataType:MPSDataTypeFloat16];
    MPSGraphTensor* b = [g constantWithData:bdata
                                      shape:@[@1, @1, @1, @(d.cout)]
                                   dataType:MPSDataTypeFloat16];
    MPSGraphConvolution2DOpDescriptor* desc =
        [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:d.stride
                                                          strideInY:d.stride
                                                    dilationRateInX:1
                                                    dilationRateInY:1
                                                             groups:1
                                                        paddingLeft:d.pad
                                                       paddingRight:d.pad
                                                         paddingTop:d.pad
                                                      paddingBottom:d.pad
                                                       paddingStyle:MPSGraphPaddingStyleExplicit
                                                         dataLayout:MPSGraphTensorNamedDataLayoutNHWC
                                                      weightsLayout:MPSGraphTensorNamedDataLayoutHWIO];
    MPSGraphTensor* y = [g convolution2DWithSourceTensor:x weightsTensor:w descriptor:desc name:nil];
    return [g additionWithPrimaryTensor:y secondaryTensor:b name:nil];
}

static MPSGraphTensor* add_activation(MPSGraph* g, MPSGraphTensor* x, const ConvLayerDesc& d) {
    MPSGraphTensor* slope = nil;
    if (d.prelu_f16 != nullptr) {
        NSData* sdata = [NSData dataWithBytes:d.prelu_f16 length:(size_t)d.cout * 2];
        slope = [g constantWithData:sdata
                              shape:@[@1, @1, @1, @(d.cout)]
                           dataType:MPSDataTypeFloat16];
    } else {
        slope = [g constantWithScalar:(double)d.leaky_alpha dataType:MPSDataTypeFloat16];
    }
    MPSGraphTensor* scaled = [g multiplicationWithPrimaryTensor:x secondaryTensor:slope name:nil];
    return [g maximumWithPrimaryTensor:x secondaryTensor:scaled name:nil];
}

static MPSGraphTensor* add_d2s_crd(MPSGraph* g, MPSGraphTensor* x, int H, int W, int C_in, int bs) {
    int oc = C_in / (bs * bs);
    MPSGraphTensor* r = [g reshapeTensor:x withShape:@[@1, @(H), @(W), @(oc), @(bs), @(bs)] name:nil];
    MPSGraphTensor* t = [g transposeTensor:r permutation:@[@0, @1, @4, @2, @5, @3] name:nil];
    return [g reshapeTensor:t withShape:@[@1, @(H * bs), @(W * bs), @(oc)] name:nil];
}

static CompiledSubgraph compile_graph(
    MPSGraph* g, MPSGraphTensor* inp, MPSGraphTensor* out,
    NSArray<NSNumber*>* in_shape, NSArray<NSNumber*>* out_shape,
    MPSGraphDevice* gdev)
{
    MPSGraphShapedType* st = [[MPSGraphShapedType alloc] initWithShape:in_shape dataType:MPSDataTypeFloat16];
    MPSGraphCompilationDescriptor* cd = [MPSGraphCompilationDescriptor new];
    cd.optimizationLevel = MPSGraphOptimizationLevel1;
    MPSGraphExecutable* exec = [g compileWithDevice:gdev
                                              feeds:@{inp: st}
                                      targetTensors:@[out]
                                   targetOperations:nil
                              compilationDescriptor:cd];
    CompiledSubgraph sg;
    sg.graph = g;
    sg.exec = exec;
    sg.in_shape = in_shape;
    sg.out_shape = out_shape;
    return sg;
}

static void encode_subgraph(
    MPSCommandBuffer* mcb, const CompiledSubgraph& sg,
    id<MTLBuffer> in_buf, id<MTLBuffer> out_buf)
{
    MPSGraphTensorData* td_in = [[MPSGraphTensorData alloc] initWithMTLBuffer:in_buf
                                                                        shape:sg.in_shape
                                                                     dataType:MPSDataTypeFloat16];
    MPSGraphTensorData* td_out = [[MPSGraphTensorData alloc] initWithMTLBuffer:out_buf
                                                                         shape:sg.out_shape
                                                                      dataType:MPSDataTypeFloat16];
    [sg.exec encodeToCommandBuffer:mcb
                       inputsArray:@[td_in]
                      resultsArray:@[td_out]
               executionDescriptor:nil];
}

struct NeoRifeMetalCtx {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    MPSGraphDevice* gdev = nil;

    id<MTLComputePipelineState> pso_pad = nil;
    id<MTLComputePipelineState> pso_ds = nil;
    id<MTLComputePipelineState> pso_pack_b0 = nil;
    id<MTLComputePipelineState> pso_warp_pack = nil;
    id<MTLComputePipelineState> pso_final_blend = nil;

    int c_enc = 4, c_feat = 8, n_blocks = 4;
    std::vector<int> scales;
    std::vector<int> b_in_ch;
    std::vector<int> b_out_ch;

    int h_orig = 0, w_orig = 0, h_pad = 0, w_pad = 0, h_f = 0, w_f = 0;

    CompiledSubgraph sg_enc;
    std::vector<CompiledSubgraph> sg_blocks;

    id<MTLBuffer> buf_stage_in = nil;
    id<MTLBuffer> buf_stage_out = nil;
    id<MTLBuffer> buf_tmap = nil;
    id<MTLBuffer> buf_img_full[2] = {nil, nil};
    id<MTLBuffer> buf_img_w[2] = {nil, nil};
    id<MTLBuffer> buf_f[2] = {nil, nil};
    std::vector<id<MTLBuffer>> buf_bin;
    std::vector<id<MTLBuffer>> buf_bout;
    std::vector<id<MTLBuffer>> buf_fl;
};

static id<MTLBuffer> ensure_shared_buf(id<MTLDevice> dev, id<MTLBuffer> __strong& buf, size_t nbytes) {
    size_t req = std::max<size_t>(16, nbytes);
    if (buf == nil || [buf length] < req) {
        buf = [dev newBufferWithLength:req options:MTLResourceStorageModeShared];
    }
    return buf;
}

extern "C" {

int neo_rife_metal_is_available(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        return dev != nil ? 1 : 0;
    }
}

void* neo_rife_metal_create(
    int c_enc, int c_feat, int n_blocks, const int* scales,
    const int* b_in_ch, const int* b_out_ch,
    int h_orig, int w_orig, int h_pad, int w_pad, int h_f, int w_f,
    const ConvLayerDesc* enc_layers, int enc_bs,
    const ConvLayerDesc* all_c0,
    const ConvLayerDesc* all_cb, const int* cb_counts,
    const ConvLayerDesc* all_last, const int* last_bs)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return nullptr;

        auto* e = new NeoRifeMetalCtx();
        e->dev = dev;
        e->queue = [dev newCommandQueue];
        e->gdev = [MPSGraphDevice deviceWithMTLDevice:dev];
        e->c_enc = c_enc;
        e->c_feat = c_feat;
        e->n_blocks = n_blocks;
        e->scales.assign(scales, scales + n_blocks);
        e->b_in_ch.assign(b_in_ch, b_in_ch + n_blocks);
        e->b_out_ch.assign(b_out_ch, b_out_ch + n_blocks);
        e->h_orig = h_orig; e->w_orig = w_orig;
        e->h_pad = h_pad;   e->w_pad = w_pad;
        e->h_f = h_f;       e->w_f = w_f;

        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:kNeoRifeMetalSource options:nil error:&err];
        if (!lib) {
            fprintf(stderr, "[neo_rife_metal] Metal compile failed: %s\n", [[err localizedDescription] UTF8String]);
            delete e;
            return nullptr;
        }
        e->pso_pad = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"neo_rife_pad_input"] error:&err];
        e->pso_ds = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"neo_rife_downsample_nhwc"] error:&err];
        e->pso_pack_b0 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"neo_rife_pack_b0"] error:&err];
        e->pso_warp_pack = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"neo_rife_warp_pack"] error:&err];
        e->pso_final_blend = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"neo_rife_final_blend"] error:&err];
        if (!e->pso_pad || !e->pso_ds || !e->pso_pack_b0 || !e->pso_warp_pack || !e->pso_final_blend) {
            fprintf(stderr, "[neo_rife_metal] Pipeline creation failed.\n");
            delete e;
            return nullptr;
        }

        // 1. Compile encoder MPSGraph
        {
            MPSGraph* g = [MPSGraph new];
            NSArray<NSNumber*>* in_sh = @[@1, @(h_f), @(w_f), @3];
            NSArray<NSNumber*>* out_sh = @[@1, @(h_f), @(w_f), @(c_enc)];
            MPSGraphTensor* inp = [g placeholderWithShape:in_sh dataType:MPSDataTypeFloat16 name:@"in"];
            MPSGraphTensor* cur = inp;
            for (int i = 0; i < 3; ++i) {
                cur = add_conv2d(g, cur, enc_layers[i]);
                cur = add_activation(g, cur, enc_layers[i]);
            }
            cur = add_conv2d(g, cur, enc_layers[3]);
            cur = add_d2s_crd(g, cur, h_f / 2, w_f / 2, enc_layers[3].cout, enc_bs);
            e->sg_enc = compile_graph(g, inp, cur, in_sh, out_sh, e->gdev);
        }

        // 2. Compile block0..block{N-1} MPSGraphs
        int cb_off = 0;
        e->sg_blocks.resize(n_blocks);
        for (int k = 0; k < n_blocks; ++k) {
            int hk = h_f / scales[k];
            int wk = w_f / scales[k];
            MPSGraph* g = [MPSGraph new];
            NSArray<NSNumber*>* in_sh = @[@1, @(hk), @(wk), @(b_in_ch[k])];
            NSArray<NSNumber*>* out_sh = @[@1, @(hk), @(wk), @(b_out_ch[k])];
            MPSGraphTensor* inp = [g placeholderWithShape:in_sh dataType:MPSDataTypeFloat16 name:@"in"];
            MPSGraphTensor* cur = inp;
            for (int j = 0; j < 2; ++j) {
                cur = add_conv2d(g, cur, all_c0[k * 2 + j]);
                cur = add_activation(g, cur, all_c0[k * 2 + j]);
            }
            for (int j = 0; j < cb_counts[k]; ++j) {
                MPSGraphTensor* r = add_conv2d(g, cur, all_cb[cb_off + j]);
                cur = [g additionWithPrimaryTensor:cur secondaryTensor:r name:nil];
                cur = add_activation(g, cur, all_cb[cb_off + j]);
            }
            cb_off += cb_counts[k];
            cur = add_conv2d(g, cur, all_last[k]);
            cur = add_d2s_crd(g, cur, hk / 4, wk / 4, all_last[k].cout, last_bs[k]);
            e->sg_blocks[k] = compile_graph(g, inp, cur, in_sh, out_sh, e->gdev);
        }

        // 3. Allocate shared unified-memory MTLBuffers
        MTLResourceOptions opts = MTLResourceStorageModeShared;
        size_t full_bytes = (size_t)h_pad * w_pad * 3 * 2;
        size_t work_bytes = (size_t)h_f * w_f * 3 * 2;
        size_t feat_bytes = (size_t)h_f * w_f * c_enc * 2;
        for (int s = 0; s < 2; ++s) {
            e->buf_img_full[s] = [dev newBufferWithLength:full_bytes options:opts];
            e->buf_img_w[s] = (h_f == h_pad && w_f == w_pad)
                ? e->buf_img_full[s]
                : [dev newBufferWithLength:work_bytes options:opts];
            e->buf_f[s] = [dev newBufferWithLength:feat_bytes options:opts];
        }
        e->buf_tmap = [dev newBufferWithLength:16 options:opts];

        e->buf_bin.resize(n_blocks);
        e->buf_bout.resize(n_blocks);
        e->buf_fl.resize(n_blocks);
        for (int k = 0; k < n_blocks; ++k) {
            int hk = h_f / scales[k];
            int wk = w_f / scales[k];
            e->buf_bin[k] = [dev newBufferWithLength:(size_t)hk * wk * b_in_ch[k] * 2 options:opts];
            e->buf_bout[k] = [dev newBufferWithLength:(size_t)hk * wk * b_out_ch[k] * 2 options:opts];
            e->buf_fl[k] = [dev newBufferWithLength:std::max<size_t>(16, (size_t)hk * wk * 4 * 2) options:opts];
        }
        return e;
    }
}

void neo_rife_metal_swap_slots(void* handle) {
    auto* e = static_cast<NeoRifeMetalCtx*>(handle);
    std::swap(e->buf_img_full[0], e->buf_img_full[1]);
    std::swap(e->buf_img_w[0], e->buf_img_w[1]);
    std::swap(e->buf_f[0], e->buf_f[1]);
}

void neo_rife_metal_copy_slot0_to_slot1(void* handle) {
    auto* e = static_cast<NeoRifeMetalCtx*>(handle);
    memcpy([e->buf_img_full[1] contents], [e->buf_img_full[0] contents], [e->buf_img_full[0] length]);
    if (e->buf_img_w[0] != e->buf_img_full[0]) {
        memcpy([e->buf_img_w[1] contents], [e->buf_img_w[0] contents], [e->buf_img_w[0] length]);
    }
    memcpy([e->buf_f[1] contents], [e->buf_f[0] contents], [e->buf_f[0] length]);
}

void neo_rife_metal_encode_slot(void* handle, int slot, const void* src_host, int fmt, size_t nbytes) {
    @autoreleasepool {
        auto* e = static_cast<NeoRifeMetalCtx*>(handle);
        id<MTLBuffer> stage = ensure_shared_buf(e->dev, e->buf_stage_in, nbytes);
        memcpy([stage contents], src_host, nbytes);

        MPSCommandBuffer* mcb = [MPSCommandBuffer commandBufferFromCommandQueue:e->queue];
        {
            id<MTLComputeCommandEncoder> ce = [mcb computeCommandEncoder];
            [ce setComputePipelineState:e->pso_pad];
            [ce setBuffer:stage offset:0 atIndex:0];
            [ce setBuffer:e->buf_img_full[slot] offset:0 atIndex:1];
            struct { int H_orig, W_orig, H_pad, W_pad, fmt; } p = {e->h_orig, e->w_orig, e->h_pad, e->w_pad, fmt};
            [ce setBytes:&p length:sizeof(p) atIndex:2];
            [ce dispatchThreads:MTLSizeMake((NSUInteger)e->h_pad * e->w_pad, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [ce endEncoding];
        }
        if (e->buf_img_w[slot] != e->buf_img_full[slot]) {
            id<MTLComputeCommandEncoder> ce = [mcb computeCommandEncoder];
            [ce setComputePipelineState:e->pso_ds];
            [ce setBuffer:e->buf_img_full[slot] offset:0 atIndex:0];
            [ce setBuffer:e->buf_img_w[slot] offset:0 atIndex:1];
            struct { int H_in, W_in, H_out, W_out; } p = {e->h_pad, e->w_pad, e->h_f, e->w_f};
            [ce setBytes:&p length:sizeof(p) atIndex:2];
            [ce dispatchThreads:MTLSizeMake((NSUInteger)e->h_f * e->w_f, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [ce endEncoding];
        }
        encode_subgraph(mcb, e->sg_enc, e->buf_img_w[slot], e->buf_f[slot]);
        [mcb commit];
        [mcb waitUntilCompleted];
    }
}

void neo_rife_metal_synthesize(
    void* handle, float alpha,
    const void* t_map_host, int ht_map, int wt_map,
    void* dst_host, int fmt, size_t dst_nbytes)
{
    @autoreleasepool {
        auto* e = static_cast<NeoRifeMetalCtx*>(handle);
        id<MTLBuffer> tmap_buf = e->buf_tmap;
        if (t_map_host != nullptr && ht_map > 0 && wt_map > 0) {
            size_t tbytes = (size_t)ht_map * wt_map * sizeof(float);
            tmap_buf = ensure_shared_buf(e->dev, e->buf_tmap, tbytes);
            memcpy([tmap_buf contents], t_map_host, tbytes);
        } else {
            ht_map = 0;
            wt_map = 0;
        }
        id<MTLBuffer> out_buf = ensure_shared_buf(e->dev, e->buf_stage_out, dst_nbytes);

        MPSCommandBuffer* mcb = [MPSCommandBuffer commandBufferFromCommandQueue:e->queue];

        // Block 0 pack + conv
        {
            int h0 = e->h_f / e->scales[0], w0 = e->w_f / e->scales[0];
            id<MTLComputeCommandEncoder> ce = [mcb computeCommandEncoder];
            [ce setComputePipelineState:e->pso_pack_b0];
            [ce setBuffer:e->buf_img_w[0] offset:0 atIndex:0];
            [ce setBuffer:e->buf_img_w[1] offset:0 atIndex:1];
            [ce setBuffer:e->buf_f[0] offset:0 atIndex:2];
            [ce setBuffer:e->buf_f[1] offset:0 atIndex:3];
            [ce setBuffer:tmap_buf offset:0 atIndex:4];
            [ce setBuffer:e->buf_bin[0] offset:0 atIndex:5];
            struct { int H, W, Ho, Wo, c_enc, ht_map, wt_map; float t_val; } p = {
                e->h_f, e->w_f, h0, w0, e->c_enc, ht_map, wt_map, alpha
            };
            [ce setBytes:&p length:sizeof(p) atIndex:6];
            [ce dispatchThreads:MTLSizeMake((NSUInteger)h0 * w0, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [ce endEncoding];
        }
        encode_subgraph(mcb, e->sg_blocks[0], e->buf_bin[0], e->buf_bout[0]);

        for (int k = 0; k < e->n_blocks - 1; ++k) {
            int hb = e->h_f / e->scales[k], wb = e->w_f / e->scales[k];
            int ht = e->h_f / e->scales[k + 1], wt = e->w_f / e->scales[k + 1];
            id<MTLComputeCommandEncoder> ce = [mcb computeCommandEncoder];
            [ce setComputePipelineState:e->pso_warp_pack];
            [ce setBuffer:e->buf_img_w[0] offset:0 atIndex:0];
            [ce setBuffer:e->buf_img_w[1] offset:0 atIndex:1];
            [ce setBuffer:e->buf_f[0] offset:0 atIndex:2];
            [ce setBuffer:e->buf_f[1] offset:0 atIndex:3];
            [ce setBuffer:e->buf_fl[k] offset:0 atIndex:4];
            [ce setBuffer:e->buf_bout[k] offset:0 atIndex:5];
            [ce setBuffer:tmap_buf offset:0 atIndex:6];
            [ce setBuffer:e->buf_bin[k + 1] offset:0 atIndex:7];
            [ce setBuffer:e->buf_fl[k + 1] offset:0 atIndex:8];
            struct {
                int H, W, Hb, Wb, Ht, Wt, c_enc, c_feat, has_prev, b_out_c, ht_map, wt_map;
                float df_scale, fl_in_scale, t_val;
            } p = {
                e->h_f, e->w_f, hb, wb, ht, wt,
                e->c_enc, e->c_feat, k == 0 ? 0 : 1, e->b_out_ch[k],
                ht_map, wt_map,
                (float)e->scales[k], 1.0f / (float)e->scales[k + 1], alpha
            };
            [ce setBytes:&p length:sizeof(p) atIndex:9];
            [ce dispatchThreads:MTLSizeMake((NSUInteger)ht * wt, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [ce endEncoding];
            encode_subgraph(mcb, e->sg_blocks[k + 1], e->buf_bin[k + 1], e->buf_bout[k + 1]);
        }

        // Final warp + blend + crop
        {
            id<MTLComputeCommandEncoder> ce = [mcb computeCommandEncoder];
            [ce setComputePipelineState:e->pso_final_blend];
            [ce setBuffer:e->buf_img_full[0] offset:0 atIndex:0];
            [ce setBuffer:e->buf_img_full[1] offset:0 atIndex:1];
            [ce setBuffer:e->buf_fl[e->n_blocks - 1] offset:0 atIndex:2];
            [ce setBuffer:e->buf_bout[e->n_blocks - 1] offset:0 atIndex:3];
            [ce setBuffer:out_buf offset:0 atIndex:4];
            struct {
                int H_orig, W_orig, H_pad, W_pad, H_f, W_f, fmt;
                float fmx, fmy;
            } p = {
                e->h_orig, e->w_orig, e->h_pad, e->w_pad, e->h_f, e->w_f, fmt,
                (float)e->w_pad / (float)e->w_f, (float)e->h_pad / (float)e->h_f
            };
            [ce setBytes:&p length:sizeof(p) atIndex:5];
            [ce dispatchThreads:MTLSizeMake((NSUInteger)e->h_orig * e->w_orig, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [ce endEncoding];
        }

        [mcb commit];
        [mcb waitUntilCompleted];
        if (dst_host != nullptr) {
            memcpy(dst_host, [out_buf contents], dst_nbytes);
        }
    }
}

void neo_rife_metal_destroy(void* handle) {
    delete static_cast<NeoRifeMetalCtx*>(handle);
}

} // extern "C"
