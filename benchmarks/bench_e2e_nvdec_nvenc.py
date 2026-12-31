"""Standalone zero-copy NVDEC -> NeonRIFE -> 2x NVENC end-to-end benchmark.

Note: The built-in ``neon-rife`` CLI uses an FFmpeg CPU pipe for maximum portability.
This standalone script demonstrates and benchmarks a fully GPU-resident zero-copy
video pipeline using ``PyNvVideoCodec`` + ``CuPy`` + ``NeonRife`` (NVDEC NV12 ->
GPU NV12-to-RGB -> NeonRife -> GPU RGB-to-NV12 -> 2x NVENC HEVC/H.264/AV1, null-sink
raw bitstream without disk muxing overhead).

Optional dependencies:
    pip install neon-rife[cuda] cupy-cuda12x PyNvVideoCodec

Example:
    python benchmarks/bench_e2e_nvdec_nvenc.py \\
        --weights weights/rife426.pth \\
        --video-1080p clip_1080p.mp4 \\
        --video-4k clip_4k.mp4 \\
        --out-json benchmarks/results/e2e_my_gpu_nvdec_nvenc.json
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time

import cupy as cp
from cuda.bindings import runtime as rt
import numpy as np
import PyNvVideoCodec as nvc
from neon_rife import NeonRife


_NV12_COLOR_KERNELS = r"""
extern "C" {

__device__ __forceinline__ float clamp01(float v) {
    return fminf(1.0f, fmaxf(0.0f, v));
}

__device__ __forceinline__ unsigned char clamp_u8(float v) {
    return (unsigned char)__float2int_rn(fminf(255.0f, fmaxf(0.0f, v)));
}

__global__ void nv12_to_rgb_float(
    float* dst,
    const unsigned char* y_plane,
    const unsigned char* uv_plane,
    int width, int height,
    int y_pitch, int uv_pitch,
    float kr, float kb, int full_range
) {
    const int plane = width * height;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= plane) return;
    const int x = idx % width;
    const int y = idx / width;
    float Y = (float)y_plane[y * y_pitch + x];
    const int uv_idx = (y >> 1) * uv_pitch + (x & ~1);
    float U = (float)uv_plane[uv_idx];
    float V = (float)uv_plane[uv_idx + 1];
    if (full_range) {
        Y *= 1.0f / 255.0f;
        U = (U - 128.0f) / 255.0f;
        V = (V - 128.0f) / 255.0f;
    } else {
        Y = (Y - 16.0f) / 219.0f;
        U = (U - 128.0f) / 224.0f;
        V = (V - 128.0f) / 224.0f;
    }
    const float r = clamp01(Y + 2.0f * (1.0f - kr) * V);
    const float b = clamp01(Y + 2.0f * (1.0f - kb) * U);
    const float g = clamp01((Y - kr * r - kb * b) / (1.0f - kr - kb));
    dst[0 * plane + idx] = r;
    dst[1 * plane + idx] = g;
    dst[2 * plane + idx] = b;
}

__global__ void rgbf_to_nv12(
    unsigned char* nv12,
    const float* image,
    int width, int height,
    float kr, float kb, int full_range
) {
    const int cx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cy = blockIdx.y * blockDim.y + threadIdx.y;
    if (cx >= (width >> 1) || cy >= (height >> 1)) return;
    const int plane = width * height;
    const int x = cx << 1;
    const int y = cy << 1;
    const float kg = 1.0f - kr - kb;
    const float y_off = full_range ? 0.0f : 16.0f;
    const float y_scl = full_range ? 255.0f : 219.0f;
    const float c_scl = full_range ? 255.0f : 224.0f;
    float rsum = 0.0f, gsum = 0.0f, bsum = 0.0f;
    for (int row = 0; row < 2; ++row) {
        for (int col = 0; col < 2; ++col) {
            const int src = (y + row) * width + x + col;
            const float r = clamp01(image[0 * plane + src]);
            const float g = clamp01(image[1 * plane + src]);
            const float b = clamp01(image[2 * plane + src]);
            const float yy = y_off + y_scl * (kr * r + kg * g + kb * b);
            nv12[(y + row) * width + (x + col)] = clamp_u8(yy);
            rsum += r; gsum += g; bsum += b;
        }
    }
    const float r = rsum * 0.25f, g = gsum * 0.25f, b = bsum * 0.25f;
    const float yy = kr * r + kg * g + kb * b;
    const float u = 128.0f + c_scl * ((b - yy) / (2.0f * (1.0f - kb)));
    const float v = 128.0f + c_scl * ((r - yy) / (2.0f * (1.0f - kr)));
    const int uv_out = plane + cy * width + (cx << 1);
    nv12[uv_out] = clamp_u8(u);
    nv12[uv_out + 1] = clamp_u8(v);
}

}
"""


def check_rt(res, label: str):
    if isinstance(res, tuple):
        err = int(res[0])
        if err != 0:
            raise RuntimeError(f"{label} failed with CUDA error {err}")
        return res[1] if len(res) > 1 else None
    if int(res) != 0:
        raise RuntimeError(f"{label} failed with CUDA error {int(res)}")
    return None


class CAIPlane:
    def __init__(self, shape, strides, ptr: int, typestr: str = "|u1"):
        self.__cuda_array_interface__ = {
            "shape": tuple(shape),
            "strides": tuple(strides),
            "typestr": typestr,
            "data": (int(ptr), False),
            "version": 3,
        }


class NativeNV12Frame:
    """Zero-copy wrapper around an NVDEC NV12 surface for NVENC."""

    def __init__(self, views, width: int, height: int):
        y = views[0].__cuda_array_interface__
        uv = views[1].__cuda_array_interface__
        self.planes = [
            CAIPlane((height, width, 1), (int(y["strides"][0]), 1, 1), int(y["data"][0])),
            CAIPlane((height // 2, width // 2, 2), (int(uv["strides"][0]), 2, 1), int(uv["data"][0])),
        ]

    def cuda(self):
        return self.planes


class EncoderNV12Frame:
    """Zero-copy wrapper around a contiguous GPU NV12 buffer for NVENC."""

    def __init__(self, buf: cp.ndarray, width: int, height: int):
        self.buffer = buf
        ptr = int(buf.data.ptr)
        self.planes = [
            CAIPlane((height, width, 1), (width, 1, 1), ptr),
            CAIPlane((height // 2, width // 2, 2), (width, 2, 1), ptr + width * height),
        ]

    def cuda(self):
        return self.planes


def packets_size(packets) -> int:
    if not packets:
        return 0
    if isinstance(packets, dict):
        return len(packets["data"])
    return sum(len(p["data"]) for p in packets)


def make_encoder(width: int, height: int, stream_ptr: int, codec: str, preset: str, tuning: str):
    return nvc.CreateEncoder(
        width=width,
        height=height,
        fmt="NV12",
        usecpuinputbuffer=False,
        cudastream=int(stream_ptr),
        codec=codec,
        preset=preset,
        tuning_info=tuning,
        rc="vbr",
        cq=18,
        bitrate="80M",
        maxbitrate="120M",
        fps=120,
        gop=240,
        bf=0,
    )


def open_decoder(video_path: Path, stream_ptr: int, buffer_size: int = 8):
    return nvc.ThreadedDecoder(
        str(video_path),
        buffer_size=buffer_size,
        gpu_id=0,
        cuda_context=0,
        cuda_stream=int(stream_ptr),
        use_device_memory=True,
        output_color_type=nvc.OutputColorType.NATIVE,
        start_frame=0,
        need_scanned_stream_metadata=False,
    )


def run_codec_only(
    video_path: Path,
    width: int,
    height: int,
    n_pairs: int,
    warmup_pairs: int,
    codec: str,
    preset: str,
    tuning: str,
    stream_ptr: int,
):
    """Measure pure NVDEC (1x) + NVENC (2x) hardware ceiling with zero AI compute."""
    dec = open_decoder(video_path, stream_ptr)
    enc = make_encoder(width, height, stream_ptr, codec, preset, tuning)
    total_src = warmup_pairs + n_pairs + 1
    out_bytes = 0
    t_start = None
    pairs_done = 0

    for i in range(total_src):
        frames = dec.get_batch_frames(1)
        if not frames:
            break
        nf = NativeNV12Frame(frames[0].cuda(), width, height)
        if i == 0:
            out_bytes += packets_size(enc.Encode(nf))
            continue
        if i == warmup_pairs + 1:
            check_rt(rt.cudaStreamSynchronize(stream_ptr), "sync warmup codec")
            t_start = time.perf_counter()
        out_bytes += packets_size(enc.Encode(nf))
        out_bytes += packets_size(enc.Encode(nf))
        if t_start is not None:
            pairs_done += 1

    out_bytes += packets_size(enc.EndEncode())
    check_rt(rt.cudaStreamSynchronize(stream_ptr), "sync end codec")
    elapsed = time.perf_counter() - t_start
    del enc, dec
    gc.collect()
    return {
        "pairs": pairs_done,
        "out_frames": pairs_done * 2,
        "elapsed_s": elapsed,
        "ms_per_pair": (elapsed / pairs_done) * 1000.0,
        "in_fps": pairs_done / elapsed,
        "out_fps": (pairs_done * 2) / elapsed,
        "bitstream_mb": out_bytes / (1024 * 1024),
    }


def run_e2e_pipeline(
    engine: NeonRife,
    to_rgb,
    to_nv12,
    video_path: Path,
    width: int,
    height: int,
    n_pairs: int,
    warmup_pairs: int,
    codec: str,
    preset: str,
    tuning: str,
    stream_ptr: int,
    ext_stream: cp.cuda.ExternalStream,
    profile_stages: bool = False,
):
    """Run NVDEC -> nv12_to_rgb_float -> NeonRIFE -> rgbf_to_nv12 -> 2x NVENC."""
    plane = width * height
    kr, kb, full_range = np.float32(0.2126), np.float32(0.0722), np.int32(0)
    grid_1d = ((plane + 255) // 256,)
    block_1d = (256,)
    grid_2d = ((width // 2 + 15) // 16, (height // 2 + 15) // 16)
    block_2d = (16, 16)

    rgb_slots = [
        cp.zeros((3, height, width), dtype=cp.float32),
        cp.zeros((3, height, width), dtype=cp.float32),
    ]
    rgb_out = cp.empty((3, height, width), dtype=cp.float32)
    mid_nv12_buf = cp.empty(width * height * 3 // 2, dtype=cp.uint8)
    mid_frame = EncoderNV12Frame(mid_nv12_buf, width, height)

    # Pre-warm NeonRIFE (autotuner + CUDA Graph capture for both slot orders)
    # BEFORE spawning ThreadedDecoder's background CUDA thread on stream_ptr.
    for k_warm in range(3):
        engine.interpolate_pair(
            rgb_slots[0], rgb_slots[1], 0.5,
            out=rgb_out, stream=stream_ptr, cache_keys=(-10 - k_warm * 2, -11 - k_warm * 2),
        )
        engine.interpolate_pair(
            rgb_slots[1], rgb_slots[0], 0.5,
            out=rgb_out, stream=stream_ptr, cache_keys=(-11 - k_warm * 2, -12 - k_warm * 2),
        )
    check_rt(rt.cudaStreamSynchronize(stream_ptr), "pre-warm neon_rife")

    dec = open_decoder(video_path, stream_ptr)
    enc = make_encoder(width, height, stream_ptr, codec, preset, tuning)

    def sync():
        check_rt(rt.cudaStreamSynchronize(stream_ptr), "sync")

    def yuv_to_rgb(views, dst_arr):
        y = views[0].__cuda_array_interface__
        uv = views[1].__cuda_array_interface__
        with ext_stream:
            to_rgb(
                grid_1d, block_1d,
                (
                    dst_arr, int(y["data"][0]), int(uv["data"][0]),
                    np.int32(width), np.int32(height),
                    np.int32(int(y["strides"][0])), np.int32(int(uv["strides"][0])),
                    kr, kb, full_range,
                ),
            )

    def rgb_to_yuv():
        with ext_stream:
            to_nv12(
                grid_2d, block_2d,
                (mid_nv12_buf, rgb_out, np.int32(width), np.int32(height), kr, kb, full_range),
            )

    total_src = warmup_pairs + n_pairs + 1
    stages = {k: 0.0 for k in ("nvdec_ms", "yuv2rgb_ms", "neon_rife_ms", "rgb2yuv_ms", "nvenc_mid_ms", "nvenc_orig_ms")}
    out_bytes = 0
    t_start = None
    pairs_done = 0
    sanity = {}
    prev_slot = 0

    for i in range(total_src):
        measuring = i >= warmup_pairs + 1
        if i == warmup_pairs + 1:
            sync()
            t_start = time.perf_counter()

        t0 = time.perf_counter()
        frames = dec.get_batch_frames(1)
        if not frames:
            break
        views = frames[0].cuda()
        nf = NativeNV12Frame(views, width, height)
        if profile_stages and measuring:
            sync()
            stages["nvdec_ms"] += (time.perf_counter() - t0) * 1000.0

        cur_slot = 1 - prev_slot if i > 0 else 0
        t1 = time.perf_counter()
        yuv_to_rgb(views, rgb_slots[cur_slot])
        if profile_stages and measuring:
            sync()
            stages["yuv2rgb_ms"] += (time.perf_counter() - t1) * 1000.0

        if i == 0:
            sync()
            out_bytes += packets_size(enc.Encode(nf))
            prev_slot = cur_slot
            continue

        t2 = time.perf_counter()
        engine.interpolate_pair(
            rgb_slots[prev_slot], rgb_slots[cur_slot], 0.5,
            out=rgb_out, stream=stream_ptr, cache_keys=(i - 1, i),
        )
        if profile_stages and measuring:
            sync()
            stages["neon_rife_ms"] += (time.perf_counter() - t2) * 1000.0

        if i == warmup_pairs + 2 and not profile_stages:
            sync()
            t_san_0 = time.perf_counter()
            h_out = rgb_out.get()
            h_a0 = rgb_slots[prev_slot].get()
            h_a1 = rgb_slots[cur_slot].get()
            sanity = {
                "out_min": round(float(h_out.min()), 4),
                "out_max": round(float(h_out.max()), 4),
                "out_mean": round(float(h_out.mean()), 4),
                "mad_mid_vs_f0": round(float(np.mean(np.abs(h_out - h_a0))), 5),
                "mad_mid_vs_f1": round(float(np.mean(np.abs(h_out - h_a1))), 5),
                "mad_f1_vs_f0": round(float(np.mean(np.abs(h_a1 - h_a0))), 5),
            }
            t_start += (time.perf_counter() - t_san_0)

        t3 = time.perf_counter()
        rgb_to_yuv()
        if profile_stages and measuring:
            sync()
            stages["rgb2yuv_ms"] += (time.perf_counter() - t3) * 1000.0

        t4 = time.perf_counter()
        out_bytes += packets_size(enc.Encode(mid_frame))
        if profile_stages and measuring:
            sync()
            stages["nvenc_mid_ms"] += (time.perf_counter() - t4) * 1000.0

        t5 = time.perf_counter()
        out_bytes += packets_size(enc.Encode(nf))
        if profile_stages and measuring:
            sync()
            stages["nvenc_orig_ms"] += (time.perf_counter() - t5) * 1000.0

        prev_slot = cur_slot
        if measuring:
            pairs_done += 1

    out_bytes += packets_size(enc.EndEncode())
    sync()
    elapsed = time.perf_counter() - t_start
    del enc, dec
    gc.collect()

    res = {
        "pairs": pairs_done,
        "out_frames": pairs_done * 2,
        "elapsed_s": elapsed,
        "ms_per_pair": (elapsed / pairs_done) * 1000.0,
        "in_fps": pairs_done / elapsed,
        "out_fps": (pairs_done * 2) / elapsed,
        "bitstream_mb": out_bytes / (1024 * 1024),
        "encode_hits": engine.encode_hits,
        "encode_runs": engine.encode_runs,
        "sanity": sanity,
    }
    if profile_stages:
        avg_stages = {k: v / pairs_done for k, v in stages.items()}
        total_sum = sum(avg_stages.values())
        res["stages_ms_per_pair"] = {k: round(v, 4) for k, v in avg_stages.items()}
        res["stages_pct"] = {k: round(v / total_sum * 100.0, 1) for k, v in avg_stages.items()}
        res["stages_sum_ms"] = round(total_sum, 4)
    return res


def main():
    ap = argparse.ArgumentParser(description="Zero-copy NVDEC -> NeonRIFE -> 2x NVENC benchmark")
    ap.add_argument("--weights", type=Path, default=Path("weights/rife426.pth"))
    ap.add_argument("--video-1080p", type=Path, default=None, help="1920x1080 H.264/HEVC 8-bit video (>=450 frames)")
    ap.add_argument("--video-4k", type=Path, default=None, help="3840x2160 H.264/HEVC 8-bit video (>=300 frames)")
    ap.add_argument("--codec", default="hevc", choices=["hevc", "h264", "av1"])
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    cases = []
    if args.video_1080p:
        for preset, tuning, tag in (("P4", "high_quality", "P4_hq"), ("P1", "low_latency", "P1_ll")):
            cases.append({
                "name": f"1080p_s10_{args.codec}_{tag}",
                "video": args.video_1080p,
                "width": 1920, "height": 1080, "scale": 1.0,
                "n_pairs": 400, "warmup": 30,
                "codec": args.codec, "preset": preset, "tuning": tuning,
            })
    if args.video_4k:
        for preset, tuning, tag in (("P4", "high_quality", "P4_hq"), ("P1", "low_latency", "P1_ll")):
            cases.append({
                "name": f"4k_s05_{args.codec}_{tag}",
                "video": args.video_4k,
                "width": 3840, "height": 2160, "scale": 0.5,
                "n_pairs": 250, "warmup": 20,
                "codec": args.codec, "preset": preset, "tuning": tuning,
            })
    if not cases:
        ap.error("Provide at least one of --video-1080p or --video-4k")

    err, stream_ptr = rt.cudaStreamCreateWithFlags(rt.cudaStreamNonBlocking)
    check_rt(err, "cudaStreamCreateWithFlags")
    stream_ptr = int(stream_ptr)
    ext_stream = cp.cuda.ExternalStream(stream_ptr)
    mod = cp.RawModule(code=_NV12_COLOR_KERNELS)
    to_rgb = mod.get_function("nv12_to_rgb_float")
    to_nv12 = mod.get_function("rgbf_to_nv12")

    report = {
        "weights": args.weights.name,
        "gpu": cp.cuda.runtime.getDeviceProperties(0)["name"].decode("utf-8", errors="replace"),
        "note": "Standalone PyNvVideoCodec zero-copy NVDEC -> NeonRIFE -> 2x NVENC benchmark (null-sink raw bitstream; built-in neon-rife CLI uses FFmpeg CPU pipe).",
        "results": {},
    }

    engines: dict[float, NeonRife] = {}
    for c in cases:
        sc = c["scale"]
        if sc not in engines:
            engines[sc] = NeonRife(args.weights, scale=sc, backend="cuda_fused", use_cuda_graph=True)
        eng = engines[sc]
        print(f"\n=== Case: {c['name']} ===", flush=True)
        codec_res = run_codec_only(
            c["video"], c["width"], c["height"], c["n_pairs"], c["warmup"],
            c["codec"], c["preset"], c["tuning"], stream_ptr,
        )
        e2e_res = run_e2e_pipeline(
            eng, to_rgb, to_nv12, c["video"], c["width"], c["height"],
            c["n_pairs"], c["warmup"], c["codec"], c["preset"], c["tuning"],
            stream_ptr, ext_stream, profile_stages=False,
        )
        prof_res = run_e2e_pipeline(
            eng, to_rgb, to_nv12, c["video"], c["width"], c["height"],
            min(120, c["n_pairs"]), c["warmup"], c["codec"], c["preset"], c["tuning"],
            stream_ptr, ext_stream, profile_stages=True,
        )
        print(
            f"  Codec-only: {codec_res['ms_per_pair']:.3f} ms/pair ({codec_res['out_fps']:.1f} out FPS) | "
            f"E2E: {e2e_res['ms_per_pair']:.3f} ms/pair ({e2e_res['out_fps']:.1f} out FPS, "
            f"{codec_res['ms_per_pair'] / e2e_res['ms_per_pair'] * 100:.1f}% of codec ceiling)",
            flush=True,
        )
        report["results"][c["name"]] = {
            "config": {k: (v.name if isinstance(v, Path) else v) for k, v in c.items()},
            "codec_only": codec_res,
            "e2e_pipelined": e2e_res,
            "e2e_breakdown": prof_res,
        }

    for eng in engines.values():
        eng.close()
    check_rt(rt.cudaStreamDestroy(stream_ptr), "cudaStreamDestroy")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
