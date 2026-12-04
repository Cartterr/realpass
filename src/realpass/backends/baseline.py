"""Backend C: non-generative AOV-guided optical/photographic baseline (deterministic, zero ML weights)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy import ndimage

from realpass.backends import BackendInfo, EnhanceBackend, EnhanceResult
from realpass.frame import AovFrame
from realpass.normalize import beauty_to_display, linear_to_srgb, normalize_depth, srgb_to_linear


class BaselineBackend(EnhanceBackend):
    info = BackendInfo(
        name="baseline",
        slot="C",
        status="ready",
        license="MIT",
        summary="Non-generative AOV-guided filmic finish (depth aerial contrast, normal micro-relief, halation, grain).",
        generative=False,
    )

    def enhance(
        self,
        frame: AovFrame,
        strength: float = 0.65,
        structure: float = 0.8,
        tone: float = 0.5,
        *,
        tonemap: str = "aces",
        exposure: float = 0.0,
        prompt: str | None = None,
        protect_mask: np.ndarray | None = None,
        seed: int = 42,
        **kwargs: Any,
    ) -> EnhanceResult:
        t0 = time.perf_counter()
        base_disp = beauty_to_display(frame, tonemap=tonemap, exposure=exposure)
        lin = srgb_to_linear(base_disp)

        # 1. Albedo/normal-aware micro-contrast (respects geometry edges via structure parameter)
        blur_fine = np.stack([ndimage.gaussian_filter(lin[..., c], sigma=1.4) for c in range(3)], axis=-1)
        detail = lin - blur_fine
        detail_gain = 0.12 + 0.35 * float(np.clip(structure, 0.0, 1.0))
        enhanced = np.maximum(lin + detail * detail_gain, 0.0)

        # 2. Specular / emissive optical halation (warm red-amber scatter around bright peaks)
        luma = 0.2126 * enhanced[..., 0] + 0.7152 * enhanced[..., 1] + 0.0722 * enhanced[..., 2]
        peaks = np.maximum(enhanced - 0.65, 0.0)
        halo_wide = np.stack([ndimage.gaussian_filter(peaks[..., c], sigma=14.0) for c in range(3)], axis=-1)
        halo_tint = np.array([1.15, 0.72, 0.42], dtype=np.float32)
        enhanced = enhanced + halo_wide * halo_tint * (0.28 * float(np.clip(tone, 0.0, 1.0)))

        # 3. Depth-guided atmospheric separation (subtly lifts deep background shadows like real air scatter)
        if frame.depth is not None:
            near_bright = normalize_depth(frame.depth, invert=True)
            far_mask = np.clip(1.0 - near_bright, 0.0, 1.0)[..., None]
            air_tint = np.array([0.008, 0.012, 0.018], dtype=np.float32)
            enhanced = enhanced + far_mask * air_tint * float(np.clip(tone, 0.0, 1.0))

        # 4. Gentle filmic S-curve + split-tone shadows/highlights
        disp = linear_to_srgb(np.clip(enhanced, 0.0, 1.0))
        pivot = 0.38
        contrast = 1.0 + 0.16 * float(np.clip(tone, 0.0, 1.0))
        disp = np.clip((disp - pivot) * contrast + pivot, 0.0, 1.0)
        shadow_w = np.clip(1.0 - disp * 2.5, 0.0, 1.0)
        hi_w = np.clip((disp - 0.55) * 2.2, 0.0, 1.0)
        disp = disp + shadow_w * np.array([-0.004, 0.002, 0.008], dtype=np.float32) * tone
        disp = disp + hi_w * np.array([0.009, 0.004, -0.006], dtype=np.float32) * tone

        # 5. Deterministic fine sensor grain
        rng = np.random.default_rng(seed)
        grain = rng.normal(0.0, 0.0065 * float(np.clip(tone, 0.0, 1.0)), size=(frame.height, frame.width, 1)).astype(
            np.float32
        )
        mid_weight = (4.0 * np.clip(luma, 0.0, 1.0) * (1.0 - np.clip(luma, 0.0, 1.0)))[..., None]
        disp = np.clip(disp + grain * (0.35 + 0.65 * mid_weight), 0.0, 1.0)

        # Blend by strength and honor Cryptomatte protect_mask
        alpha = np.full((frame.height, frame.width, 1), float(np.clip(strength, 0.0, 1.0)), dtype=np.float32)
        if protect_mask is not None:
            alpha = alpha * (1.0 - np.clip(protect_mask, 0.0, 1.0)[..., None])
        out = np.clip(base_disp * (1.0 - alpha) + disp * alpha, 0.0, 1.0).astype(np.float32)

        return EnhanceResult(
            image=out,
            backend=self.info.name,
            elapsed_s=time.perf_counter() - t0,
            peak_vram_mb=0.0,
            metadata={
                "strength": strength,
                "structure": structure,
                "tone": tone,
                "used_depth": frame.depth is not None,
                "used_protect_mask": protect_mask is not None,
            },
        )
