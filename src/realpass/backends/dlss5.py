"""Backend A: official NVIDIA DLSS 5 (3D-guided neural rendering) slot.

NVIDIA announced DLSS 5 in September 2026, taking frame color + motion vectors (inferring albedo and normals)
with Structure Intensity, Tone Intensity, semantic automask, and developer masks. As of December 2026 the
official DLSS 5 SDK is partner-only and not publicly released in NVIDIA-RTX/Streamline.

This backend reserves the exact interface contract. Unofficial leaked DLLs or community OptiScaler builds
are deliberately never loaded or supported.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from realpass.backends import BackendInfo, BackendUnavailableError, EnhanceBackend, EnhanceResult
from realpass.frame import AovFrame


class DLSS5Backend(EnhanceBackend):
    info = BackendInfo(
        name="dlss5",
        slot="A",
        status="sdk-gated",
        license="NVIDIA SDK (not yet public)",
        summary="Official NVIDIA DLSS 5 slot (structure, tone, motion vectors, masks). Awaits public Streamline SDK.",
        generative=True,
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
        has_motion = frame.motion is not None
        raise BackendUnavailableError(
            "Official NVIDIA DLSS 5 SDK is not publicly available yet (partner-only as of Dec 2026).\n"
            f"Prepared AOV inputs ready for DLSS 5 slot: beauty={frame.width}x{frame.height}, "
            f"motion_vectors={has_motion}, structure={structure:.2f}, tone={tone:.2f}, "
            f"developer_mask={protect_mask is not None}.\n"
            "Request official access at https://developer.nvidia.com/rtx/dlss/notify-me.\n"
            "Leaked DLLs and unofficial OptiScaler builds are intentionally unsupported. "
            "Use --backend controlnet, --backend cosmos, or --backend baseline today."
        )
