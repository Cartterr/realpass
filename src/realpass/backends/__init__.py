"""Swappable backend interface and registry for realpass."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from realpass.frame import AovFrame


class BackendUnavailableError(RuntimeError):
    """Raised when a backend cannot run on the current machine (missing SDK, weights, OS, or VRAM)."""


@dataclass(frozen=True)
class BackendInfo:
    name: str
    slot: str
    status: str
    license: str
    summary: str
    generative: bool


@dataclass
class EnhanceResult:
    image: np.ndarray  # (H, W, 3) float32 sRGB [0, 1]
    backend: str
    elapsed_s: float
    peak_vram_mb: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class EnhanceBackend(ABC):
    """Common DLSS 5-shaped contract shared by every realpass backend."""

    info: BackendInfo

    @abstractmethod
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
        """Transform an AovFrame into a display sRGB float32 [0, 1] image."""


def _registry() -> dict[str, type[EnhanceBackend]]:
    from realpass.backends.baseline import BaselineBackend
    from realpass.backends.controlnet import ControlNetBackend
    from realpass.backends.cosmos import CosmosBackend
    from realpass.backends.dlss5 import DLSS5Backend
    from realpass.backends.passthrough import PassthroughBackend

    return {
        "passthrough": PassthroughBackend,
        "baseline": BaselineBackend,
        "denoise": BaselineBackend,
        "dlss5": DLSS5Backend,
        "cosmos": CosmosBackend,
        "controlnet": ControlNetBackend,
    }


def get_backend(name: str) -> EnhanceBackend:
    reg = _registry()
    key = name.strip().lower()
    if key not in reg:
        raise KeyError(f"Unknown backend {name!r}. Available: {', '.join(sorted(set(reg)))}")
    return reg[key]()


def list_backends() -> list[BackendInfo]:
    seen: set[str] = set()
    infos: list[BackendInfo] = []
    for cls in _registry().values():
        if cls.info.name not in seen:
            seen.add(cls.info.name)
            infos.append(cls.info)
    return infos
