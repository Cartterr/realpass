"""AOV normalization, tone mapping, edge extraction, and diagnostic visualizations."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from realpass.frame import AovFrame


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-8), 1.0 / 2.4) - 0.055).astype(
        np.float32
    )


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4)).astype(np.float32)


def aces_filmic(x: np.ndarray) -> np.ndarray:
    """Narkowicz ACES filmic tone curve for linear HDR beauty."""
    x = np.maximum(x, 0.0)
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0).astype(np.float32)


def shoulder_tonemap(x: np.ndarray, shoulder: float = 0.46) -> np.ndarray:
    """Hue-preserving highlight rolloff matching Rainstreet's Octane display pipeline."""
    linear = np.maximum(x, 0.0)
    peak = linear.max(axis=-1, keepdims=True)
    headroom = 1.0 - shoulder
    excess = np.maximum(peak - shoulder, 0.0)
    mapped = np.minimum(peak, shoulder) + headroom * excess / (headroom + excess)
    scaled = linear * (mapped / np.maximum(peak, 1e-8))
    return linear_to_srgb(np.clip(scaled, 0.0, 1.0))


def beauty_to_display(
    frame: AovFrame,
    tonemap: str = "aces",
    exposure: float = 0.0,
) -> np.ndarray:
    """Convert frame.beauty into display sRGB float32 [0, 1]."""
    if not frame.is_linear:
        if exposure == 0.0:
            return np.clip(frame.beauty, 0.0, 1.0).astype(np.float32)
        lin = srgb_to_linear(frame.beauty) * (2.0 ** exposure)
        return linear_to_srgb(np.clip(lin, 0.0, 1.0))

    lin = np.maximum(frame.beauty, 0.0) * (2.0 ** exposure)
    if tonemap == "aces":
        return linear_to_srgb(aces_filmic(lin))
    if tonemap == "shoulder":
        return shoulder_tonemap(lin)
    if tonemap == "reinhard":
        return linear_to_srgb(lin / (1.0 + lin))
    if tonemap == "clamp":
        return linear_to_srgb(np.clip(lin, 0.0, 1.0))
    raise ValueError(f"Unknown tonemap: {tonemap!r}")


def normalize_depth(
    depth: np.ndarray,
    invert: bool = True,
    p_low: float = 1.0,
    p_high: float = 99.0,
    mode: str = "disparity",
) -> np.ndarray:
    """Normalize Z-depth to [0, 1] float32.

    mode='disparity' uses inverse depth (1 / z), matching MiDaS/Depth-Anything/ControlNet Depth conventions
    where foreground and midground subjects retain high tonal separation. invert=True puts near objects bright.
    """
    d = np.nan_to_num(depth.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    valid = d > 1e-6
    if not np.any(valid):
        return np.zeros_like(d, dtype=np.float32)

    if mode == "disparity":
        disp = np.zeros_like(d, dtype=np.float32)
        disp[valid] = 1.0 / np.maximum(d[valid], 1e-3)
        lo = float(np.percentile(disp[valid], p_low))
        hi = float(np.percentile(disp[valid], p_high))
        if hi - lo < 1e-6:
            return np.zeros_like(d, dtype=np.float32)
        norm = np.clip((disp - lo) / (hi - lo), 0.0, 1.0)
        norm = np.where(valid, norm, 0.0)
        return norm.astype(np.float32) if invert else (1.0 - norm).astype(np.float32)

    log_d = np.zeros_like(d, dtype=np.float32)
    log_d[valid] = np.log1p(d[valid])
    lo = float(np.percentile(log_d[valid], p_low))
    hi = float(np.percentile(log_d[valid], p_high))
    if hi - lo < 1e-6:
        return np.zeros_like(d, dtype=np.float32)
    norm = np.clip((log_d - lo) / (hi - lo), 0.0, 1.0)
    norm = np.where(valid, norm, 1.0)
    if invert:
        norm = 1.0 - norm
    return norm.astype(np.float32)


def normalize_normal(normal: np.ndarray, camera_world_matrix: list[list[float]] | None = None) -> np.ndarray:
    """Normalize shading normals to [0, 1] RGB (OpenGL/ControlNet camera-space convention: +Z faces viewer)."""
    del camera_world_matrix  # Octane Normal (shading) already outputs right-handed +Y up, +Z toward viewer
    n = np.nan_to_num(normal.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if float(n.min()) < -0.05:
        mag = np.linalg.norm(n, axis=-1, keepdims=True)
        unit = np.where(mag > 1e-6, n / np.maximum(mag, 1e-6), np.array([0.0, 0.0, 1.0], dtype=np.float32))
        return np.clip(unit * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)
    return np.clip(n, 0.0, 1.0).astype(np.float32)


def normalize_albedo(albedo: np.ndarray, is_linear: bool = True) -> np.ndarray:
    a = np.clip(np.nan_to_num(albedo.astype(np.float32), nan=0.0), 0.0, 1.0)
    return linear_to_srgb(a) if is_linear else a


def extract_edges(display_rgb: np.ndarray, depth_norm: np.ndarray | None = None, low: float = 0.08, high: float = 0.25) -> np.ndarray:
    """Build a crisp [0, 1] structure edge map combining luminance and depth discontinuities."""
    luma = 0.2126 * display_rgb[..., 0] + 0.7152 * display_rgb[..., 1] + 0.0722 * display_rgb[..., 2]
    gx = ndimage.sobel(luma, axis=1)
    gy = ndimage.sobel(luma, axis=0)
    grad = np.hypot(gx, gy)
    if depth_norm is not None:
        dgx = ndimage.sobel(depth_norm, axis=1)
        dgy = ndimage.sobel(depth_norm, axis=0)
        dgrad = np.hypot(dgx, dgy)
        grad = np.maximum(grad, dgrad * 1.6)
    p99 = float(np.percentile(grad, 99.5)) or 1.0
    norm = np.clip(grad / p99, 0.0, 1.0)
    # Soft double-threshold ramp
    edges = np.clip((norm - low) / max(high - low, 1e-4), 0.0, 1.0)
    return edges.astype(np.float32)


def visualize_motion(motion: np.ndarray) -> np.ndarray:
    """Visualize 2D optical flow / motion vectors in standard HSV-to-RGB color wheel encoding."""
    u = motion[..., 0].astype(np.float32)
    v = motion[..., 1].astype(np.float32)
    mag = np.hypot(u, v)
    scale = float(np.percentile(mag, 99.0))
    if scale < 1e-6:
        return np.zeros((*u.shape, 3), dtype=np.float32)
    val = np.clip(mag / scale, 0.0, 1.0)
    hue = (np.arctan2(v, u) + np.pi) / (2.0 * np.pi)
    h6 = hue * 6.0
    sector = np.floor(h6).astype(np.int32) % 6
    f = h6 - np.floor(h6)
    p = np.zeros_like(val)
    q = val * (1.0 - f)
    t = val * f
    r = np.select([sector == 0, sector == 1, sector == 2, sector == 3, sector == 4, sector == 5], [val, q, p, p, t, val])
    g = np.select([sector == 0, sector == 1, sector == 2, sector == 3, sector == 4, sector == 5], [t, val, val, q, p, p])
    b = np.select([sector == 0, sector == 1, sector == 2, sector == 3, sector == 4, sector == 5], [p, p, t, val, val, q])
    return np.stack([r, g, b], axis=-1).astype(np.float32)


def visualize_material_id(mat_id: np.ndarray) -> np.ndarray:
    """Normalize Material ID or Cryptomatte RGB pass into [0, 1] display colors."""
    m = np.nan_to_num(mat_id.astype(np.float32), nan=0.0)
    mx = float(m.max())
    if mx > 1.0:
        m = m / mx
    return np.clip(m, 0.0, 1.0).astype(np.float32)


def to_uint8(rgb: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
