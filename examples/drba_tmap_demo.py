"""Minimal DRBA-style 2D t_map example: per-pixel timestep for NeoRIFE."""
from pathlib import Path
import numpy as np
from neo_rife import NeoRife

weights = Path(__file__).resolve().parents[1] / "weights" / "rife422_lite.pth"
h, w = 480, 720  # any H x W; DRBA would build t_map from its own frame schedule
rng = np.random.default_rng(0)
frame0, frame1 = (rng.integers(0, 256, (h, w, 3), dtype=np.uint8) for _ in range(2))

# Example DRBA-like map: foreground/background get different temporal positions.
t_map = np.tile(np.linspace(0.15, 0.85, w, dtype=np.float32), (h, 1))[:, ::-1].copy()

with NeoRife(weights, scale=1.0) as rife:
    varied = rife.interpolate_pair(frame0, frame1, 0.5, t_map=t_map)
    constant = rife.interpolate_pair(frame0, frame1, 0.5)  # scalar t=0.5 baseline

assert varied.shape == frame0.shape and varied.dtype == frame0.dtype == np.uint8
diff = np.abs(varied.astype(np.int16) - constant.astype(np.int16))
print("shape:", varied.shape, "dtype:", varied.dtype)
print("pixels changed by t_map:", int((diff > 0).any(-1).sum()), "/", h * w,
      "mean |diff|:", round(float(diff.mean()), 3))
assert diff.any(), "t_map did not change the output"
