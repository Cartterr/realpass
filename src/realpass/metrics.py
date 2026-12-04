"""Structure fidelity and perceptual shift metrics (pure NumPy + SciPy)."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def _luma(rgb: np.ndarray) -> np.ndarray:
    return (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float32)


def ssim_2d(a: np.ndarray, b: np.ndarray, sigma: float = 1.5) -> float:
    """Compute Wang et al. SSIM on two float32 2D images in [0, 1]."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mu_a = ndimage.gaussian_filter(a, sigma=sigma)
    mu_b = ndimage.gaussian_filter(b, sigma=sigma)
    sig_a = np.maximum(ndimage.gaussian_filter(a * a, sigma=sigma) - mu_a * mu_a, 0.0)
    sig_b = np.maximum(ndimage.gaussian_filter(b * b, sigma=sigma) - mu_b * mu_b, 0.0)
    sig_ab = ndimage.gaussian_filter(a * b, sigma=sigma) - mu_a * mu_b
    num = (2.0 * mu_a * mu_b + c1) * (2.0 * sig_ab + c2)
    den = (mu_a * mu_a + mu_b * mu_b + c1) * (sig_a + sig_b + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def edge_map(rgb: np.ndarray) -> np.ndarray:
    lum = _luma(rgb)
    gx = ndimage.sobel(lum, axis=1)
    gy = ndimage.sobel(lum, axis=0)
    mag = np.hypot(gx, gy)
    p99 = float(np.percentile(mag, 99.5)) or 1.0
    return np.clip(mag / p99, 0.0, 1.0).astype(np.float32)


def compute_metrics(
    before_rgb: np.ndarray,
    after_rgb: np.ndarray,
    depth_norm: np.ndarray | None = None,
) -> dict[str, float]:
    """Compare enhanced image against Octane display baseline."""
    b = np.clip(before_rgb.astype(np.float32), 0.0, 1.0)
    a = np.clip(after_rgb.astype(np.float32), 0.0, 1.0)
    lum_b, lum_a = _luma(b), _luma(a)

    luma_ssim = ssim_2d(lum_b, lum_a)
    eb, ea = edge_map(b), edge_map(a)
    edge_ssim = ssim_2d(eb, ea)

    mse = float(np.mean((b - a) ** 2))
    psnr = 99.0 if mse < 1e-10 else float(-10.0 * np.log10(mse))
    mean_luma_delta = float(np.mean(lum_a) - np.mean(lum_b))

    out = {
        "ssim": round(luma_ssim, 4),
        "edge_ssim": round(edge_ssim, 4),
        "psnr_db": round(psnr, 2),
        "luma_delta": round(mean_luma_delta, 4),
    }

    if depth_norm is not None:
        dgx = ndimage.sobel(depth_norm.astype(np.float32), axis=1)
        dgy = ndimage.sobel(depth_norm.astype(np.float32), axis=0)
        dmag = np.hypot(dgx, dgy)
        thresh = float(np.percentile(dmag, 92.0))
        if thresh > 1e-6:
            mask = dmag >= thresh
            corr = float(np.corrcoef(eb[mask].ravel(), ea[mask].ravel())[0, 1])
            if np.isfinite(corr):
                out["depth_edge_corr"] = round(corr, 4)

    return out
