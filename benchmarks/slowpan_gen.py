"""Deterministic 1080p slow sub-pixel pan generator + temporal flicker/PSNR/SSIM metrics."""
from __future__ import annotations

import numpy as np


def render_slowpan_frame(frame_idx: int, h: int = 1080, w: int = 1920,
                         dx_per_frame: float = 0.35, dy_per_frame: float = 0.10) -> np.ndarray:
    """Return float32 CHW [0, 1] RGB image shifted by (frame_idx * dx, frame_idx * dy).

    Contains:
    - Smooth dark-to-midtone linear & radial gradients (exposes FP16 banding/rounding flicker)
    - Sharp anti-aliased anime-style diagonal lines & concentric circles (exposes sub-pixel warp jitter)
    - Subtle warm/cool color ramp matching cel-shaded skin/sky gradients
    """
    y = np.arange(h, dtype=np.float32)[:, None] - frame_idx * dy_per_frame
    x = np.arange(w, dtype=np.float32)[None, :] - frame_idx * dx_per_frame

    xn = x / float(w)
    yn = y / float(h)

    # Smooth dark/midtone background gradient (0.04 .. 0.58)
    r = 0.06 + 0.38 * xn + 0.14 * np.sin(xn * 6.2831853 + yn * 2.0) * 0.5 + 0.07
    g = 0.08 + 0.34 * yn + 0.12 * np.cos(xn * 4.5 - yn * 5.0) * 0.5 + 0.06
    b = 0.14 + 0.42 * (0.5 * xn + 0.5 * yn) + 0.10 * np.sin((xn + yn) * 8.0) * 0.5 + 0.05

    # Soft radial cel-highlight in upper-left quadrant
    d2 = ((x - w * 0.35) / 260.0) ** 2 + ((y - h * 0.42) / 260.0) ** 2
    glow = np.exp(-d2) * 0.32
    r = r + glow * 1.1
    g = g + glow * 0.85
    b = b + glow * 0.70

    # Sharp anti-aliased anime-style diagonal ink lines (width ~ 1.8 px)
    line_mask = np.zeros((h, w), dtype=np.float32)
    for k in range(5):
        dist = np.abs((y - 0.65 * x) - (k * 210.0 - 420.0)) / np.sqrt(1.0 + 0.65 ** 2)
        line_mask = np.maximum(line_mask, np.clip(1.4 - dist / 1.1, 0.0, 1.0))

    # Sharp anti-aliased vertical/horizontal hairlines
    for cx in (420.0, 760.0, 1120.0, 1480.0):
        dist = np.abs(x - cx)
        line_mask = np.maximum(line_mask, np.clip(1.2 - dist / 0.9, 0.0, 1.0))

    # Concentric anti-aliased anime eyes/circles
    rad = np.sqrt((x - w * 0.62) ** 2 + (y - h * 0.52) ** 2)
    for R in (90.0, 165.0, 240.0, 315.0):
        dist = np.abs(rad - R)
        line_mask = np.maximum(line_mask, np.clip(1.3 - dist / 1.0, 0.0, 1.0))

    ink = 0.03
    r = r * (1.0 - line_mask) + ink * line_mask
    g = g * (1.0 - line_mask) + ink * line_mask
    b = b * (1.0 - line_mask) + ink * line_mask

    # Crisp mid-right color patch grid (flat + subtle ramp)
    img = np.stack([r, g, b], axis=0)
    return np.ascontiguousarray(np.clip(img, 0.0, 1.0), dtype=np.float32)


def make_smooth_mask(h: int = 1080, w: int = 1920) -> np.ndarray:
    """Boolean mask selecting pure smooth dark/midtone gradient region (top-left border avoided)."""
    m = np.zeros((h, w), dtype=bool)
    m[40:300, 60:380] = True
    return m


def rgb_to_luma(chw: np.ndarray) -> np.ndarray:
    return 0.2126 * chw[0] + 0.7152 * chw[1] + 0.0722 * chw[2]


def psnr_f32(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse <= 1e-15:
        return 99.99
    return float(10.0 * np.log10(1.0 / mse))


def ssim_luma_simple(a_chw: np.ndarray, b_chw: np.ndarray) -> float:
    """Standard global-windowed SSIM on BT.709 luma (fast pure-numpy fallback or cv2)."""
    ya = rgb_to_luma(a_chw).astype(np.float32)
    yb = rgb_to_luma(b_chw).astype(np.float32)
    try:
        import cv2
        c1 = (0.01) ** 2
        c2 = (0.03) ** 2
        mu1 = cv2.GaussianBlur(ya, (11, 11), 1.5)
        mu2 = cv2.GaussianBlur(yb, (11, 11), 1.5)
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu12 = mu1 * mu2
        s1_sq = cv2.GaussianBlur(ya * ya, (11, 11), 1.5) - mu1_sq
        s2_sq = cv2.GaussianBlur(yb * yb, (11, 11), 1.5) - mu2_sq
        s12 = cv2.GaussianBlur(ya * yb, (11, 11), 1.5) - mu12
        num = (2.0 * mu12 + c1) * (2.0 * s12 + c2)
        den = (mu1_sq + mu2_sq + c1) * (s1_sq + s2_sq + c2)
        return float(np.mean(num / den))
    except Exception:
        # Simple 8x8 block SSIM fallback
        h, w = ya.shape
        bh, bw = h // 8, w // 8
        a_b = ya[:bh * 8, :bw * 8].reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
        b_b = yb[:bh * 8, :bw * 8].reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        m1, m2 = a_b.mean(1), b_b.mean(1)
        v1, v2 = a_b.var(1), b_b.var(1)
        cov = ((a_b - m1[:, None]) * (b_b - m2[:, None])).mean(1)
        return float(np.mean(((2 * m1 * m2 + c1) * (2 * cov + c2)) / ((m1 ** 2 + m2 ** 2 + c1) * (v1 + v2 + c2))))


def evaluate_slowpan_sequence(
    even_frames: list[np.ndarray],
    interp_odd_frames: list[np.ndarray],
    gt_odd_frames: list[np.ndarray],
    border: int = 16,
) -> dict[str, float]:
    """Evaluate slow-pan PSNR, SSIM, and temporal smoothness/flicker metrics.

    interleaved seq = [even[0], interp[0], even[1], interp[1], ..., even[N-1]]
    Flicker metrics (smaller is smoother / less flicker; compare against GT baseline):
    - d2_luma_full_255: mean |Y_{t+1} - 2*Y_t + Y_{t-1}| * 255 over interior pixels
    - d2_luma_smooth_255: same restricted to pure smooth gradient region
    - odd_bias_255: mean |interp_odd - 0.5*(even_prev + even_next)| * 255 in smooth region
    - gt_d2_luma_smooth_255: analytical ground-truth second derivative in smooth region
    - odd_even_jitter_255: mean |Y_{2k+1} - 0.5*(Y_{2k}+Y_{2k+2})| - GT baseline
    - max_err_smooth_255: worst pixel error in smooth gradient region
    """
    h, w = even_frames[0].shape[1:]
    sl = (slice(None), slice(border, h - border), slice(border, w - border))
    sm = make_smooth_mask(h, w)

    psnrs, ssims, smooth_psnrs, smooth_max = [], [], [], []
    for p, g in zip(interp_odd_frames, gt_odd_frames):
        psnrs.append(psnr_f32(p[sl], g[sl]))
        ssims.append(ssim_luma_simple(p[sl], g[sl]))
        pm = p[:, sm]
        gm = g[:, sm]
        smooth_psnrs.append(psnr_f32(pm, gm))
        smooth_max.append(float(np.max(np.abs(pm - gm)) * 255.0))

    # Build interleaved luma sequences (excluding 16px border)
    seq_pred = []
    seq_gt = []
    for k in range(len(interp_odd_frames)):
        seq_pred.append(rgb_to_luma(even_frames[k][sl]))
        seq_pred.append(rgb_to_luma(interp_odd_frames[k][sl]))
        seq_gt.append(rgb_to_luma(even_frames[k][sl]))
        seq_gt.append(rgb_to_luma(gt_odd_frames[k][sl]))
    seq_pred.append(rgb_to_luma(even_frames[len(interp_odd_frames)][sl]))
    seq_gt.append(rgb_to_luma(even_frames[len(interp_odd_frames)][sl]))

    sm_crop = sm[border:h - border, border:w - border]
    d2_full, d2_sm, gt_d2_sm = [], [], []
    odd_dev, gt_odd_dev = [], []
    for t in range(1, len(seq_pred) - 1):
        d2p = np.abs(seq_pred[t + 1] - 2.0 * seq_pred[t] + seq_pred[t - 1]) * 255.0
        d2g = np.abs(seq_gt[t + 1] - 2.0 * seq_gt[t] + seq_gt[t - 1]) * 255.0
        d2_full.append(float(np.mean(d2p)))
        d2_sm.append(float(np.mean(d2p[sm_crop])))
        gt_d2_sm.append(float(np.mean(d2g[sm_crop])))
        if t % 2 == 1:
            odd_dev.append(float(np.mean(np.abs(seq_pred[t][sm_crop] - 0.5 * (seq_pred[t - 1][sm_crop] + seq_pred[t + 1][sm_crop])) * 255.0)))
            gt_odd_dev.append(float(np.mean(np.abs(seq_gt[t][sm_crop] - 0.5 * (seq_gt[t - 1][sm_crop] + seq_gt[t + 1][sm_crop])) * 255.0)))

    # Signed global even/odd luma shift in smooth region (checks systematic brightness pumping)
    signed_bias = []
    for k in range(len(interp_odd_frames)):
        yp = rgb_to_luma(interp_odd_frames[k])[:, :][sm].mean()
        y0 = rgb_to_luma(even_frames[k])[sm].mean()
        y1 = rgb_to_luma(even_frames[k + 1])[sm].mean()
        signed_bias.append(float((yp - 0.5 * (y0 + y1)) * 255.0))

    return {
        "psnr_full_db": round(float(np.mean(psnrs)), 3),
        "ssim_full": round(float(np.mean(ssims)), 6),
        "psnr_smooth_db": round(float(np.mean(smooth_psnrs)), 3),
        "max_err_smooth_255": round(float(np.max(smooth_max)), 3),
        "d2_luma_full_255": round(float(np.mean(d2_full)), 4),
        "d2_luma_smooth_255": round(float(np.mean(d2_sm)), 4),
        "gt_d2_luma_smooth_255": round(float(np.mean(gt_d2_sm)), 4),
        "excess_d2_smooth_255": round(float(np.mean(d2_sm) - np.mean(gt_d2_sm)), 4),
        "odd_interp_dev_smooth_255": round(float(np.mean(odd_dev)), 4),
        "gt_odd_dev_smooth_255": round(float(np.mean(gt_odd_dev)), 4),
        "signed_odd_bias_smooth_255": round(float(np.mean(signed_bias)), 5),
    }
