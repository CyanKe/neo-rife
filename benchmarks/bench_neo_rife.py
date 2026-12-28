"""Standalone micro-latency & slow-pan quality benchmark for NeoRIFE."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from gpu_monitor import GpuMonitor
from slowpan_gen import evaluate_slowpan_sequence, render_slowpan_frame
from neo_rife import NeoRife


def _default_weight() -> Path | None:
    wdir = REPO_ROOT / "weights"
    for name in ("rife422_lite.pth", "rife426.pth", "rife426_heavy.pth"):
        cand = wdir / name
        if cand.is_file():
            return cand
    found = sorted(wdir.glob("*.pth")) if wdir.is_dir() else []
    return found[0] if found else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark NeoRIFE GPU throughput and slow-pan temporal stability.")
    parser.add_argument("-m", "--model", default=None, help="Path to RIFE weights (defaults to weights/*.pth)")
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--scale", default="auto")
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--slowpan-pairs", type=int, default=12)
    parser.add_argument("--cache-dir", default=str(REPO_ROOT / ".neo_rife_cache"))
    args = parser.parse_args(argv)

    model_path = Path(args.model) if args.model else _default_weight()
    if model_path is None or not model_path.is_file():
        raise FileNotFoundError(
            "No RIFE weights found. Place a .pth/.safetensors/.onnx file in ./weights/ or pass --model."
        )

    from cuda.bindings import runtime as rt

    def _rc(err) -> int:
        return int(err[0] if isinstance(err, tuple) else err)

    h, w = args.height, args.width
    a_u8 = (np.clip(render_slowpan_frame(0, h, w).transpose(1, 2, 0) * 255.0, 0, 255)).astype(np.uint8)
    b_u8 = (np.clip(render_slowpan_frame(2, h, w).transpose(1, 2, 0) * 255.0, 0, 255)).astype(np.uint8)

    class _CudaView:
        def __init__(self, ptr: int, shape: tuple[int, ...], typestr: str):
            self.__cuda_array_interface__ = {
                "shape": shape,
                "typestr": typestr,
                "data": (ptr, False),
                "version": 3,
            }

    with NeoRife(model_path, scale=args.scale, cache_dir=args.cache_dir) as rife:
        err, p0 = rt.cudaMalloc(a_u8.nbytes)
        assert _rc(err) == 0
        err, p1 = rt.cudaMalloc(b_u8.nbytes)
        assert _rc(err) == 0
        err, po = rt.cudaMalloc(a_u8.nbytes)
        assert _rc(err) == 0
        p0, p1, po = int(p0), int(p1), int(po)
        h2d = rt.cudaMemcpyKind.cudaMemcpyHostToDevice
        rt.cudaMemcpy(p0, a_u8.ctypes.data, a_u8.nbytes, h2d)
        rt.cudaMemcpy(p1, b_u8.ctypes.data, b_u8.nbytes, h2d)

        try:
            g0 = _CudaView(p0, (h, w, 3), "|u1")
            g1 = _CudaView(p1, (h, w, 3), "|u1")
            go = _CudaView(po, (h, w, 3), "|u1")

            for _ in range(10):
                rife.interpolate_pair(g0, g1, 0.5, out=go, cache_keys=(0, 1))
            rt.cudaDeviceSynchronize()

            with GpuMonitor() as mon:
                t0 = time.perf_counter()
                for i in range(args.iters):
                    if (i & 1) == 0:
                        rife.interpolate_pair(g0, g1, 0.5, out=go, cache_keys=(i, i + 1))
                    else:
                        rife.interpolate_pair(g1, g0, 0.5, out=go, cache_keys=(i, i + 1))
                rt.cudaDeviceSynchronize()
                ms_seq = (time.perf_counter() - t0) * 1000.0 / args.iters
            gpu_stats = mon.summary()

            rife.interpolate_pair(g0, g1, 0.5, out=go, cache_keys=(9999, 10000))
            rt.cudaDeviceSynchronize()
            t1 = time.perf_counter()
            for _ in range(args.iters):
                rife.interpolate_pair(g0, g1, 0.5, out=go, cache_keys=(9999, 10000))
            rt.cudaDeviceSynchronize()
            ms_synth = (time.perf_counter() - t1) * 1000.0 / args.iters
        finally:
            rt.cudaFree(p0)
            rt.cudaFree(p1)
            rt.cudaFree(po)

        # Slow-pan temporal stability check
        even = [render_slowpan_frame(2 * k, h, w) for k in range(args.slowpan_pairs + 1)]
        gt_odd = [render_slowpan_frame(2 * k + 1, h, w) for k in range(args.slowpan_pairs)]
        rife.invalidate_cache()
        pred_odd = [
            rife.interpolate_pair(even[k], even[k + 1], 0.5, cache_keys=(k, k + 1))
            for k in range(args.slowpan_pairs)
        ]
        slowpan = evaluate_slowpan_sequence(even, pred_odd, gt_odd)

    report = {
        "model": model_path.name,
        "resolution": f"{w}x{h}",
        "scale": args.scale,
        "seq_ms": round(ms_seq, 3),
        "seq_interp_fps": round(1000.0 / ms_seq, 2),
        "synth_ms": round(ms_synth, 3),
        "synth_interp_fps": round(1000.0 / ms_synth, 2),
        "gpu": gpu_stats,
        "slowpan": slowpan,
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
