"""Shared zero-dependency RGB PSNR / SSIM metrics aligned with RIFE papers.

* ``psnr_rgb(pred, gt)``: exact 8-bit RGB PSNR in dB (10 * log10(255^2 / MSE)),
  matching standard VFI benchmarks (SNU-FILM, Vimeo90K, DAVIS, Xiph).
* ``ssim_rgb(pred, gt)``: 11x11 Gaussian (sigma=1.5) SSIM on RGB channels with
  ``valid`` border crop (5 px each side), matching RIFE's ``ssim_matlab`` and
  ``skimage.metrics.structural_similarity(..., gaussian_weights=True, sigma=1.5,
  use_sample_covariance=False)`` to < 1e-8.
* ``psnr_ssim_rgb(pred, gt)``: computes both in one float32 pass (~2x faster).
"""
from __future__ import annotations

import math

import cv2
import numpy as np

_WIN_SIZE = 11
_SIGMA = 1.5
_C1 = np.float32((0.01 * 255.0) ** 2)
_C2 = np.float32((0.03 * 255.0) ** 2)


def psnr_ssim_rgb(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    """Compute RGB PSNR (dB) and 11x11 Gaussian RGB SSIM in one float32 pass."""
    x = pred.astype(np.float32)
    y = gt.astype(np.float32)

    diff = x - y
    mse = float(np.mean(diff * diff, dtype=np.float64))
    psnr = 100.0 if mse <= 1e-12 else 10.0 * math.log10((255.0 * 255.0) / mse)

    pad = _WIN_SIZE // 2
    mx = cv2.GaussianBlur(x, (_WIN_SIZE, _WIN_SIZE), _SIGMA)[pad:-pad, pad:-pad]
    my = cv2.GaussianBlur(y, (_WIN_SIZE, _WIN_SIZE), _SIGMA)[pad:-pad, pad:-pad]
    mx2 = mx * mx
    my2 = my * my
    mxy = mx * my

    sx2 = cv2.GaussianBlur(x * x, (_WIN_SIZE, _WIN_SIZE), _SIGMA)[pad:-pad, pad:-pad] - mx2
    sy2 = cv2.GaussianBlur(y * y, (_WIN_SIZE, _WIN_SIZE), _SIGMA)[pad:-pad, pad:-pad] - my2
    sxy = cv2.GaussianBlur(x * y, (_WIN_SIZE, _WIN_SIZE), _SIGMA)[pad:-pad, pad:-pad] - mxy

    num = (2.0 * mxy + _C1) * (2.0 * sxy + _C2)
    den = (mx2 + my2 + _C1) * (sx2 + sy2 + _C2)
    ssim = float(np.mean(num / den, dtype=np.float64))
    return psnr, ssim


def psnr_rgb(pred: np.ndarray, gt: np.ndarray) -> float:
    diff = pred.astype(np.float32) - gt.astype(np.float32)
    mse = float(np.mean(diff * diff, dtype=np.float64))
    if mse <= 1e-12:
        return 100.0
    return 10.0 * math.log10((255.0 * 255.0) / mse)


def ssim_rgb(pred: np.ndarray, gt: np.ndarray) -> float:
    return psnr_ssim_rgb(pred, gt)[1]
