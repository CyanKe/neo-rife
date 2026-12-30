"""GPU integration tests for NeonRIFE (zero-TRT fused CUDA / TensorRT + CUDA Graph + CLI + ComfyUI node)."""

from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neon_rife import NeonRife
from neon_rife.comfy_nodes import NeonRifeVFI

_DEFAULT_CACHE_ROOT = REPO_ROOT / ".neo_rife_cache"


def _resolve_dir(env_key: str, repo_rel: Path, fallback: Path) -> Path:
    env = os.environ.get(f"NEON_RIFE_{env_key}") or os.environ.get(f"NEO_RIFE_{env_key}")
    if env:
        return Path(env)
    if repo_rel.exists():
        return repo_rel
    return fallback


WEIGHTS_DIR = _resolve_dir(
    "TEST_WEIGHTS_DIR",
    REPO_ROOT / "weights",
    Path.home() / ".cache" / "neon_rife" / "test_weights",
)
ONNX_DIR = _resolve_dir(
    "TEST_ONNX_DIR",
    REPO_ROOT / "weights",
    Path.home() / ".cache" / "neon_rife" / "test_onnx",
)
TEST_CLIP = _resolve_dir(
    "TEST_CLIP",
    REPO_ROOT / "test_data" / "clips" / "vivian_1080p30_120f.mp4",
    Path.home() / ".cache" / "neon_rife" / "test_clips" / "sample_1080p.mp4",
)
CACHE_DIR = Path(
    os.environ.get("NEON_RIFE_TEST_CACHE_DIR")
    or os.environ.get("NEO_RIFE_TEST_CACHE_DIR")
    or str(_DEFAULT_CACHE_ROOT / "test_engines")
)


def _psnr(a: np.ndarray, b: np.ndarray, data_range: float = 1.0) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 120.0
    return 10.0 * math.log10((data_range * data_range) / mse)


def _make_moving_pair_nhwc(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    def render(sx: float, sy: float) -> np.ndarray:
        cx, cy = w * 0.5 + sx, h * 0.5 + sy
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        ball = np.clip(1.0 - (dist - 80.0) / 10.0, 0.0, 1.0)
        bg_r = 0.25 + 0.35 * np.sin((xx - sx * 0.5) / 47.0)
        bg_g = 0.30 + 0.30 * np.cos((yy - sy * 0.5) / 53.0)
        bg_b = 0.40 + 0.25 * np.sin((xx + yy - sx) / 89.0)
        img = np.stack([bg_r, bg_g, bg_b], axis=-1)
        img[..., 0] = img[..., 0] * (1.0 - ball) + 0.95 * ball
        img[..., 1] = img[..., 1] * (1.0 - ball) + 0.25 * ball
        img[..., 2] = img[..., 2] * (1.0 - ball) + 0.15 * ball
        return np.ascontiguousarray(np.clip(img, 0.0, 1.0), dtype=np.float32)
    return render(-6.0, -3.0), render(6.0, 3.0)


def _decode_video_frames(path: Path) -> np.ndarray:
    import json, shutil
    ffprobe = shutil.which("ffprobe")
    ffmpeg = shutil.which("ffmpeg")
    assert ffprobe and ffmpeg
    probe = subprocess.run(
        [ffprobe, "-v", "error", "-print_format", "json", "-show_streams", str(path)],
        capture_output=True, text=True, check=True,
    )
    vs = next(s for s in json.loads(probe.stdout)["streams"] if s["codec_type"] == "video")
    w, h = int(vs["width"]), int(vs["height"])
    raw = subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
        capture_output=True, check=True,
    ).stdout
    n = len(raw) // (w * h * 3)
    return np.frombuffer(raw, dtype=np.uint8).reshape(n, h, w, 3)


class TestGpuIntegration(unittest.TestCase):
    def test_01_pth_vs_onnx_parity_unpadded_1080p_and_zero_torch_cupy(self):
        pth_path = WEIGHTS_DIR / "rife422_lite.pth"
        onnx_path = ONNX_DIR / "rife_v4.22_lite.onnx"
        if not pth_path.is_file() or not onnx_path.is_file():
            self.skipTest("rife422_lite.pth or rife_v4.22_lite.onnx not found")

        f0_nhwc, f1_nhwc = _make_moving_pair_nhwc(1080, 1920)
        f0_nchw = np.ascontiguousarray(f0_nhwc.transpose(2, 0, 1))
        f1_nchw = np.ascontiguousarray(f1_nhwc.transpose(2, 0, 1))

        with NeonRife(pth_path, scale="1.0", cache_dir=CACHE_DIR) as r_pth, \
             NeonRife(onnx_path, scale="1.0", cache_dir=CACHE_DIR) as r_onnx:
            # Unpadded 1080p NHWC
            out_pth_nhwc = r_pth.interpolate_pair(f0_nhwc, f1_nhwc, 0.5)
            out_onnx_nhwc = r_onnx.interpolate_pair(f0_nhwc, f1_nhwc, 0.5)
            self.assertEqual(out_pth_nhwc.shape, (1080, 1920, 3))
            psnr_nhwc = _psnr(out_pth_nhwc, out_onnx_nhwc, data_range=1.0)
            self.assertGreater(psnr_nhwc, 75.0, f"1080p NHWC .pth vs .onnx PSNR too low: {psnr_nhwc:.2f} dB")

            # Unpadded 1080p NCHW
            out_pth_nchw = r_pth.interpolate_pair(f0_nchw, f1_nchw, 0.5)
            out_onnx_nchw = r_onnx.interpolate_pair(f0_nchw, f1_nchw, 0.5)
            self.assertEqual(out_pth_nchw.shape, (3, 1080, 1920))
            psnr_nchw = _psnr(out_pth_nchw, out_onnx_nchw, data_range=1.0)
            self.assertGreater(psnr_nchw, 75.0, f"1080p NCHW .pth vs .onnx PSNR too low: {psnr_nchw:.2f} dB")

            # NHWC and NCHW layouts must produce matching frames
            psnr_layout = _psnr(out_pth_nhwc, out_pth_nchw.transpose(1, 2, 0), data_range=1.0)
            self.assertGreater(psnr_layout, 70.0, f"NHWC vs NCHW layout PSNR too low: {psnr_layout:.2f} dB")

            print(
                f"\n[PARITY] rife422_lite .pth vs .onnx @ 1920x1080 (unpadded): "
                f"NHWC={psnr_nhwc:.2f} dB, NCHW={psnr_nchw:.2f} dB, layout={psnr_layout:.2f} dB",
                flush=True,
            )

        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("cupy", sys.modules)
        print("[ISOLATION] Verified 'torch' not in sys.modules and 'cupy' not in sys.modules", flush=True)

    def test_02_rife426_pth_speed_and_odd_resolution_and_cuda_iface(self):
        pth426 = WEIGHTS_DIR / "rife426.pth"
        if not pth426.is_file():
            self.skipTest("rife426.pth not found")

        with NeonRife(pth426, scale="1.0", cache_dir=CACHE_DIR) as rife:
            self.assertEqual(rife.spec.n_blocks, 5)
            self.assertEqual(rife.spec.modulo, 64)

            # Arbitrary odd non-multiple-of-64 resolution test (e.g. 747x513)
            a_odd, b_odd = _make_moving_pair_nhwc(513, 747)
            mid_odd = rife.interpolate_pair(a_odd, b_odd, 0.5)
            self.assertEqual(mid_odd.shape, (513, 747, 3))
            self.assertTrue(np.all(np.isfinite(mid_odd)))

            # Zero-copy GPU-resident timing via __cuda_array_interface__ using cuda-python buffers
            from cuda.bindings import runtime as rt
            h, w = 1080, 1920
            a_u8 = (np.clip(_make_moving_pair_nhwc(h, w)[0] * 255.0, 0, 255)).astype(np.uint8)
            b_u8 = (np.clip(_make_moving_pair_nhwc(h, w)[1] * 255.0, 0, 255)).astype(np.uint8)
            nbytes = a_u8.nbytes

            def _rc(err) -> int:
                return int(err[0] if isinstance(err, tuple) else err)

            def alloc_upload(arr: np.ndarray) -> int:
                err, ptr = rt.cudaMalloc(arr.nbytes)
                assert _rc(err) == 0
                h2d = rt.cudaMemcpyKind.cudaMemcpyHostToDevice
                err = rt.cudaMemcpy(int(ptr), arr.ctypes.data, arr.nbytes, h2d)
                assert _rc(err) == 0
                return int(ptr)

            p0 = alloc_upload(a_u8)
            p1 = alloc_upload(b_u8)
            err, p_out = rt.cudaMalloc(nbytes)
            assert _rc(err) == 0
            p_out = int(p_out)

            class _FakeCudaArray:
                def __init__(self, ptr: int, shape: tuple[int, ...], typestr: str):
                    self.__cuda_array_interface__ = {
                        "shape": shape,
                        "typestr": typestr,
                        "data": (ptr, False),
                        "version": 3,
                    }

            class _MockTorchCudaTensor:
                def __init__(self, ptr: int, shape: tuple[int, ...]):
                    self._ptr = ptr
                    self.shape = shape
                    self.dtype = "torch.uint8"
                    self.is_cuda = True
                def data_ptr(self) -> int:
                    return self._ptr
                def is_contiguous(self) -> bool:
                    return True

            try:
                g0 = _FakeCudaArray(p0, (h, w, 3), "|u1")
                g1 = _FakeCudaArray(p1, (h, w, 3), "|u1")
                go = _FakeCudaArray(p_out, (h, w, 3), "|u1")

                # Verify duck-typed PyTorch CUDA tensor zero-copy path (without importing torch!)
                t0_mock = _MockTorchCudaTensor(p0, (h, w, 3))
                t1_mock = _MockTorchCudaTensor(p1, (h, w, 3))
                to_mock = _MockTorchCudaTensor(p_out, (h, w, 3))
                rife.interpolate_pair(t0_mock, t1_mock, 0.5, out=to_mock, cache_keys=(0, 1))
                self.assertNotIn("torch", sys.modules)

                # Warmup (triggers CUDA Graph capture on 2nd call for same (f0, f1, out) key)
                for _ in range(10):
                    rife.interpolate_pair(g0, g1, 0.5, out=go, cache_keys=(0, 1))
                rt.cudaDeviceSynchronize()

                iters = 100
                t0 = time.perf_counter()
                for i in range(iters):
                    # Alternate cache_keys like sequential video frames: 1 encode + 1 graph synth per frame
                    if (i & 1) == 0:
                        rife.interpolate_pair(g0, g1, 0.5, out=go, cache_keys=(i, i + 1))
                    else:
                        rife.interpolate_pair(g1, g0, 0.5, out=go, cache_keys=(i, i + 1))
                rt.cudaDeviceSynchronize()
                ms_seq = (time.perf_counter() - t0) * 1000.0 / iters

                # Pure synthesis (same cached pair, CUDA Graph launch)
                rife.interpolate_pair(g0, g1, 0.5, out=go, cache_keys=(999, 1000))
                rt.cudaDeviceSynchronize()
                t1 = time.perf_counter()
                for _ in range(iters):
                    rife.interpolate_pair(g0, g1, 0.5, out=go, cache_keys=(999, 1000))
                rt.cudaDeviceSynchronize()
                ms_synth = (time.perf_counter() - t1) * 1000.0 / iters

                # Verify non-empty valid output downloaded from GPU
                out_host = np.empty((h, w, 3), dtype=np.uint8)
                d2h = rt.cudaMemcpyKind.cudaMemcpyDeviceToHost
                err = rt.cudaMemcpy(out_host.ctypes.data, p_out, nbytes, d2h)
                assert _rc(err) == 0
                self.assertGreater(float(out_host.std()), 10.0)

                print(
                    f"\n[SPEED] rife426.pth @ 1920x1080 (unpadded, RTX 5070 Ti): "
                    f"seq(1 enc+1 synth)={ms_seq:.3f} ms/frame ({1000.0/ms_seq:.1f} fps), "
                    f"graph_synth={ms_synth:.3f} ms/frame ({1000.0/ms_synth:.1f} fps), "
                    f"graph_cache={len(rife._backend._graph_cache)}",
                    flush=True,
                )
            finally:
                rt.cudaFree(p0)
                rt.cudaFree(p1)
                rt.cudaFree(p_out)

    def test_03_comfy_node_streaming_and_scene_cut(self):
        import os
        pth_path = WEIGHTS_DIR / "rife422_lite.pth"
        if not pth_path.is_file():
            self.skipTest("rife422_lite.pth not found")

        f0, f1 = _make_moving_pair_nhwc(480, 832)
        hard_cut = np.full_like(f0, 0.95)
        batch = np.stack([f0, f1, hard_cut], axis=0)
        node = NeonRifeVFI()
        old_env = os.environ.get("NEON_RIFE_CACHE_DIR")
        os.environ["NEON_RIFE_CACHE_DIR"] = str(CACHE_DIR)
        try:
            (out,) = node.interpolate(
                batch,
                weights_path=str(pth_path),
                multiplier=2,
                scale="auto",
                scene_cut_threshold=0.25,
                keep_model_cached=False,
            )
        finally:
            if old_env is None:
                os.environ.pop("NEON_RIFE_CACHE_DIR", None)
            else:
                os.environ["NEON_RIFE_CACHE_DIR"] = old_env
        self.assertEqual(out.shape, (5, 480, 832, 3))
        # Exact original frames preserved
        np.testing.assert_array_equal(out[0], f0)
        np.testing.assert_array_equal(out[2], f1)
        np.testing.assert_array_equal(out[4], hard_cut)
        # Hard scene cut between f1 and hard_cut must freeze f1 instead of morphing
        np.testing.assert_array_equal(out[3], f1)

        # Also verify NeonRife.interpolate_sequence and spatially varying t_map parity
        with NeonRife(pth_path, scale="1.0", cache_dir=CACHE_DIR) as rife:
            seq_out = list(
                rife.interpolate_sequence(
                    [f0, f1, hard_cut],
                    multiplier=2,
                    scene_cut_threshold=0.25,
                )
            )
            self.assertEqual(len(seq_out), 5)
            np.testing.assert_array_equal(seq_out[0], f0)
            np.testing.assert_array_equal(seq_out[3], f1)
            np.testing.assert_array_equal(seq_out[4], hard_cut)

            # Uniform 0.5 t_map must match scalar timestep=0.5 closely
            mid_scalar = rife.interpolate_pair(f0, f1, 0.5)
            t_map_half = np.full((480, 832), 0.5, dtype=np.float32)
            mid_tmap = rife.interpolate_pair(f0, f1, 0.5, t_map=t_map_half)
            psnr_tmap = _psnr(mid_scalar, mid_tmap, data_range=1.0)
            self.assertGreater(psnr_tmap, 90.0, f"Uniform t_map vs scalar t PSNR too low: {psnr_tmap:.2f} dB")

    def test_04_cli_video_e2e(self):
        pth_path = WEIGHTS_DIR / "rife422_lite.pth"
        if not pth_path.is_file() or not TEST_CLIP.is_file():
            self.skipTest("Test clip or rife422_lite.pth not found")

        with tempfile.TemporaryDirectory() as tmp:
            out_mp4 = Path(tmp) / "out_60fps.mp4"
            cmd = [
                sys.executable,
                "-m",
                "neon_rife.cli",
                "-i", str(TEST_CLIP),
                "-o", str(out_mp4),
                "-m", str(pth_path),
                "-x", "2",
                "--cache-dir", str(CACHE_DIR),
            ]
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            wall = time.perf_counter() - t0
            print(f"\n[CLI] {proc.stdout.strip()} (subprocess wall={wall:.2f}s)", flush=True)
            self.assertTrue(out_mp4.is_file() and out_mp4.stat().st_size > 10000)

            in_frames = _decode_video_frames(TEST_CLIP)
            out_frames = _decode_video_frames(out_mp4)
            self.assertEqual(len(in_frames), 120)
            self.assertEqual(len(out_frames), 240)
            # Even frames are the original frames (lossy H.264 re-encode, check high PSNR)
            orig_psnr = _psnr(in_frames[10], out_frames[20], data_range=255.0)
            interp_vs_lin = _psnr(
                out_frames[21],
                ((in_frames[10].astype(np.float32) + in_frames[11].astype(np.float32)) * 0.5),
                data_range=255.0,
            )
            print(
                f"[CLI VERIFY] frames={len(in_frames)}->{len(out_frames)}, "
                f"even_orig_psnr={orig_psnr:.2f} dB, interp_vs_linear_psnr={interp_vs_lin:.2f} dB",
                flush=True,
            )
            self.assertGreater(orig_psnr, 35.0)

    def test_05_tensor_core_mma_probe(self):
        from neon_rife.backends._cuda_common import _KernelModule, _check_rt, _import_cuda
        from neon_rife.backends.cuda_fused import _probe_tensor_core_mma
        from neon_rife.kernels import load_tc_fatbin_bytes

        drv, rt = _import_cuda()
        _check_rt(rt, rt.cudaFree(0), "init primary context")
        tcmod = _KernelModule(drv, load_tc_fatbin_bytes())
        try:
            vals = _probe_tensor_core_mma(rt, tcmod)
        finally:
            tcmod.close()
        self.assertEqual(vals, (56.0, 80.0, 56.0, 80.0))


if __name__ == "__main__":
    unittest.main()
