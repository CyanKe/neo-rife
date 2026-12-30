"""Apple Silicon Metal + MPSGraph integration tests for NeonRIFE."""

from __future__ import annotations

import math
import os
from pathlib import Path
import platform
import sys
import time
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neon_rife import NeonRife
from neon_rife.comfy_nodes import NeonRifeVFI


def _resolve_weights_dir() -> Path:
    env = os.environ.get("NEON_RIFE_TEST_WEIGHTS_DIR") or os.environ.get("NEO_RIFE_TEST_WEIGHTS_DIR")
    if env:
        return Path(env)
    local = REPO_ROOT / "weights"
    if local.is_dir():
        return local
    return Path.home() / ".cache" / "neon_rife" / "test_weights"


WEIGHTS_DIR = _resolve_weights_dir()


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
        bg = np.stack(
            [
                0.25 + 0.35 * np.sin((xx - sx * 0.5) / 47.0),
                0.30 + 0.30 * np.cos((yy - sy * 0.5) / 53.0),
                0.40 + 0.25 * np.sin((xx + yy - sx) / 89.0),
            ],
            axis=-1,
        )
        bg[..., 0] = bg[..., 0] * (1.0 - ball) + 0.95 * ball
        bg[..., 1] = bg[..., 1] * (1.0 - ball) + 0.25 * ball
        bg[..., 2] = bg[..., 2] * (1.0 - ball) + 0.15 * ball
        return np.ascontiguousarray(np.clip(bg, 0.0, 1.0), dtype=np.float32)

    return render(-6.0, -3.0), render(6.0, 3.0)


@unittest.skipUnless(
    sys.platform == "darwin" and platform.machine() == "arm64",
    "Apple Silicon Metal tests only run on macOS arm64",
)
class TestMetalIntegration(unittest.TestCase):
    def test_01_layouts_tmap_sequence_and_zero_deps(self):
        pth = WEIGHTS_DIR / "rife422_lite.pth"
        if not pth.is_file():
            self.skipTest("rife422_lite.pth not found")

        f0_nhwc, f1_nhwc = _make_moving_pair_nhwc(1080, 1920)
        f0_nchw = np.ascontiguousarray(f0_nhwc.transpose(2, 0, 1))
        f1_nchw = np.ascontiguousarray(f1_nhwc.transpose(2, 0, 1))
        f0_u8 = np.ascontiguousarray(np.rint(f0_nhwc * 255.0).astype(np.uint8))
        f1_u8 = np.ascontiguousarray(np.rint(f1_nhwc * 255.0).astype(np.uint8))

        with NeonRife(pth, scale="0.5") as rife:
            out_nhwc = rife.interpolate_pair(f0_nhwc, f1_nhwc, 0.5)
            out_nchw = rife.interpolate_pair(f0_nchw, f1_nchw, 0.5)
            out_u8 = rife.interpolate_pair(f0_u8, f1_u8, 0.5)

            self.assertEqual(out_nhwc.shape, (1080, 1920, 3))
            self.assertEqual(out_nchw.shape, (3, 1080, 1920))
            self.assertEqual(out_u8.shape, (1080, 1920, 3))
            self.assertEqual(out_u8.dtype, np.uint8)

            psnr_layout = _psnr(out_nhwc, out_nchw.transpose(1, 2, 0), 1.0)
            psnr_u8 = _psnr(out_nhwc, out_u8.astype(np.float32) / 255.0, 1.0)
            self.assertGreater(psnr_layout, 80.0)
            self.assertGreater(psnr_u8, 45.0)

            # Uniform 0.5 t_map must match scalar timestep=0.5
            tmap = np.full((540, 960), 0.5, dtype=np.float32)
            out_tmap = rife.interpolate_pair(f0_nhwc, f1_nhwc, 0.5, t_map=tmap)
            self.assertGreater(_psnr(out_nhwc, out_tmap, 1.0), 90.0)

            # Streaming sequence + scene-cut freeze
            hard_cut = np.full_like(f0_nhwc, 0.95)
            seq = list(rife.interpolate_sequence([f0_nhwc, f1_nhwc, hard_cut], multiplier=2, scene_cut_threshold=0.25))
            self.assertEqual(len(seq), 5)
            np.testing.assert_array_equal(seq[0], f0_nhwc)
            np.testing.assert_array_equal(seq[3], f1_nhwc)
            np.testing.assert_array_equal(seq[4], hard_cut)

        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("mlx", sys.modules)
        self.assertNotIn("cupy", sys.modules)
        print(
            f"\n[METAL PARITY] layout={psnr_layout:.2f} dB, rgb24={psnr_u8:.2f} dB, zero torch/mlx/cupy verified",
            flush=True,
        )

    def test_02_rife426_odd_resolution_and_comfy_node(self):
        pth = WEIGHTS_DIR / "rife426.pth"
        if not pth.is_file():
            self.skipTest("rife426.pth not found")

        with NeonRife(pth, scale="1.0") as rife:
            self.assertEqual(rife.spec.n_blocks, 5)
            a_odd, b_odd = _make_moving_pair_nhwc(513, 747)
            mid = rife.interpolate_pair(a_odd, b_odd, 0.5)
            self.assertEqual(mid.shape, (513, 747, 3))
            self.assertTrue(np.all(np.isfinite(mid)))

        # ComfyUI node on Apple Silicon
        f0, f1 = _make_moving_pair_nhwc(480, 832)
        hard_cut = np.full_like(f0, 0.95)
        node = NeonRifeVFI()
        (out,) = node.interpolate(
            np.stack([f0, f1, hard_cut], axis=0),
            weights_path=str(pth),
            multiplier=2,
            scale="auto",
            scene_cut_threshold=0.25,
            keep_model_cached=False,
        )
        self.assertEqual(out.shape, (5, 480, 832, 3))
        np.testing.assert_array_equal(out[3], f1)


if __name__ == "__main__":
    unittest.main()
