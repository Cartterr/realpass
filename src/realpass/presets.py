"""Curated artist presets mapping scene intent to DLSS 5-shaped realpass controls."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Preset:
    name: str
    strength: float
    structure: float
    tone: float
    steps: int
    prompt: str
    negative_prompt: str
    summary: str


DEFAULT_NEGATIVE = (
    "cgi, 3d render, plastic, smooth clay, cartoon, anime, oversaturated, distorted geometry, "
    "warped text, blurry, low resolution, watermark, artifacts"
)

PRESETS: dict[str, Preset] = {
    "auto": Preset(
        name="auto",
        strength=0.45,
        structure=0.86,
        tone=0.56,
        steps=28,
        prompt=(
            "raw 35mm cinema still photograph, natural physical lighting, realistic micro surface texture, "
            "authentic material imperfections, subtle lens optics and fine film grain, high dynamic range"
        ),
        negative_prompt=DEFAULT_NEGATIVE,
        summary="Balanced 35mm photographic finish suitable for most Octane scenes.",
    ),
    "subtle": Preset(
        name="subtle",
        strength=0.30,
        structure=0.92,
        tone=0.45,
        steps=24,
        prompt=(
            "photographic cinema still, subtle natural surface micro-grain, faithful lighting and color, "
            "clean realistic speculars, natural 35mm lens micro-contrast"
        ),
        negative_prompt=DEFAULT_NEGATIVE,
        summary="Ultra-faithful polish for near-final hero renders (highest geometry lock).",
    ),
    "noir": Preset(
        name="noir",
        strength=0.44,
        structure=0.84,
        tone=0.56,
        steps=30,
        prompt=(
            "raw 35mm cinema still frame of a rainy urban street at night, wet worn asphalt with realistic "
            "puddle reflections, weathered painted metal with grime and wear, natural headlight scatter in mist, "
            "Kodak Vision3 500T film grain, shot on ARRI Alexa 35 anamorphic lens"
        ),
        negative_prompt=DEFAULT_NEGATIVE,
        summary="Wet night streets, neon, mist scatter, and cinema tungsten look.",
    ),
    "archviz": Preset(
        name="archviz",
        strength=0.50,
        structure=0.86,
        tone=0.58,
        steps=30,
        prompt=(
            "editorial architectural photograph, hand-troweled limewash plaster and board-formed concrete "
            "micro-texture, natural oiled wood grain, porous stone, woven fabrics, authentic daylight scatter "
            "and soft shadow falloff, shot on medium format camera"
        ),
        negative_prompt=DEFAULT_NEGATIVE,
        summary="Interiors and architecture: concrete, plaster, timber, stone, and daylight bounce.",
    ),
    "product": Preset(
        name="product",
        strength=0.42,
        structure=0.90,
        tone=0.54,
        steps=30,
        prompt=(
            "commercial macro studio photograph, precision CNC-machined bead-blasted anodized aluminum, "
            "brushed solid metal micro-grooves, anti-reflective glass, crisp studio softbox speculars, "
            "subtle natural micro dust, shot on Hasselblad 120mm macro lens"
        ),
        negative_prompt=DEFAULT_NEGATIVE,
        summary="Hard-surface industrial design and macro studio renders with tight geometry lock.",
    ),
    "nature": Preset(
        name="nature",
        strength=0.56,
        structure=0.80,
        tone=0.62,
        steps=30,
        prompt=(
            "natural light outdoor photograph, organic foliage with waxy skin and fine leaf texture, "
            "coarse granular soil, natural weathered stone and handmade terracotta, dappled sunlight shadows, "
            "shot on 35mm film"
        ),
        negative_prompt=DEFAULT_NEGATIVE,
        summary="Botanical, foliage, stone, soil, and natural sunlight exteriors.",
    ),
}


def get_preset(name: str) -> Preset:
    key = name.strip().lower()
    if key not in PRESETS:
        raise KeyError(f"Unknown preset {name!r}. Available: {', '.join(sorted(PRESETS))}")
    return PRESETS[key]
