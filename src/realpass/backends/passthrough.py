"""Identity passthrough backend: converts linear EXR beauty to display sRGB without alteration."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from realpass.backends import BackendInfo, EnhanceBackend, EnhanceResult
from realpass.frame import AovFrame
from realpass.normalize import beauty_to_display


class PassthroughBackend(EnhanceBackend):
    info = BackendInfo(
        name="passthrough",
        slot="ref",
        status="ready",
        license="MIT",
        summary="Tone-mapped beauty reference with no neural or optical modification.",
        generative=False,
    )

    def enhance(
        self,
        frame: AovFrame,
        strength: float = 0.0,
        structure: float = 1.0,
        tone: float = 0.0,
        *,
        tonemap: str = "aces",
        exposure: float = 0.0,
        prompt: str | None = None,
        protect_mask: np.ndarray | None = None,
        seed: int = 42,
        **kwargs: Any,
    ) -> EnhanceResult:
        t0 = time.perf_counter()
        rgb = beauty_to_display(frame, tonemap=tonemap, exposure=exposure)
        return EnhanceResult(
            image=rgb,
            backend=self.info.name,
            elapsed_s=time.perf_counter() - t0,
            peak_vram_mb=0.0,
            metadata={"tonemap": tonemap, "exposure": exposure},
        )
