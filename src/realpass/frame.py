"""Multilayer EXR AOV loader, camera metadata reader, and Cryptomatte mask decoder."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import struct
from typing import Any

import numpy as np
from PIL import Image


@dataclass
class AovFrame:
    """Normalized container for one rendered frame and its geometric/semantic AOVs."""

    beauty: np.ndarray  # (H, W, 3) float32; linear if is_linear else sRGB [0, 1]
    is_linear: bool = True
    depth: np.ndarray | None = None          # (H, W) float32 raw Z-depth
    normal: np.ndarray | None = None         # (H, W, 3) float32 shading normal
    albedo: np.ndarray | None = None         # (H, W, 3) float32 albedo / diffuse filter
    motion: np.ndarray | None = None         # (H, W, 2+) float32 motion vectors
    material_id: np.ndarray | None = None    # (H, W, 3) float32 false-color or ID pass
    crypto_ranks: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)
    crypto_manifest: dict[str, str] = field(default_factory=dict)  # name -> hex hash
    extras: dict[str, np.ndarray] = field(default_factory=dict)
    camera: dict[str, Any] = field(default_factory=dict)
    source_path: Path | None = None
    channel_map: dict[str, str] = field(default_factory=dict)

    @property
    def height(self) -> int:
        return int(self.beauty.shape[0])

    @property
    def width(self) -> int:
        return int(self.beauty.shape[1])

    def available_passes(self) -> list[str]:
        names = ["beauty"]
        for attr in ("depth", "normal", "albedo", "motion", "material_id"):
            if getattr(self, attr) is not None:
                names.append(attr)
        if self.crypto_ranks:
            names.append("cryptomatte")
        return names

    def cryptomatte_mask(self, patterns: list[str]) -> np.ndarray:
        """Build an anti-aliased [0, 1] coverage mask matching any manifest name substring."""
        mask = np.zeros((self.height, self.width), dtype=np.float32)
        if not self.crypto_ranks or not self.crypto_manifest or not patterns:
            return mask
        lower_pats = [p.strip().lower() for p in patterns if p.strip()]
        target_ids: set[np.uint32] = set()
        for name, hex_hash in self.crypto_manifest.items():
            lname = name.lower()
            if any(pat in lname for pat in lower_pats):
                try:
                    target_ids.add(np.uint32(int(hex_hash, 16)))
                except ValueError:
                    continue
        if not target_ids:
            return mask
        for id_plane, cov_plane in self.crypto_ranks:
            id_bits = np.ascontiguousarray(id_plane, dtype=np.float32).view(np.uint32)
            for tid in target_ids:
                mask += np.where(id_bits == tid, cov_plane, 0.0)
        return np.clip(mask, 0.0, 1.0)


def _match_channel(channels: dict[str, np.ndarray], candidates: tuple[str, ...]) -> tuple[str, np.ndarray] | None:
    lower_lookup = {k.lower(): k for k in channels}
    for cand in candidates:
        key = lower_lookup.get(cand.lower())
        if key is not None:
            return key, channels[key]
    for cand in candidates:
        cl = cand.lower()
        for k in channels:
            if cl in k.lower():
                return k, channels[k]
    return None


def _as_rgb(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        return np.repeat(arr[..., None], 3, axis=-1)
    if arr.shape[-1] >= 3:
        return arr[..., :3].copy()
    if arr.shape[-1] == 2:
        z = np.zeros_like(arr[..., :1])
        return np.concatenate([arr, z], axis=-1)
    return np.repeat(arr[..., :1], 3, axis=-1)


def _as_scalar(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 3:
        return arr[..., 0].copy()
    return arr.copy()


def _extract_cryptomatte(
    raw_channels: dict[str, np.ndarray], header: dict[str, Any]
) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict[str, str]]:
    manifest: dict[str, str] = {}
    crypto_prefix: str | None = None
    for key, val in header.items():
        if key.startswith("cryptomatte/") and key.endswith("/manifest"):
            raw_text = val.decode("utf-8", "ignore") if isinstance(val, bytes) else str(val)
            try:
                parsed = json.loads(raw_text)
                if isinstance(parsed, dict):
                    manifest.update({str(k): str(v) for k, v in parsed.items()})
            except json.JSONDecodeError:
                pass
        elif key.startswith("cryptomatte/") and key.endswith("/name"):
            raw_name = val.decode("utf-8", "ignore") if isinstance(val, bytes) else str(val)
            if crypto_prefix is None:
                crypto_prefix = raw_name

    # Collect numbered rank groups (00, 01, 02) either packed as RGBA or separate .r/.g/.b/.a
    ranks: list[tuple[np.ndarray, np.ndarray]] = []
    prefixes = [crypto_prefix] if crypto_prefix else []
    for k in raw_channels:
        kl = k.lower()
        if "crypto" in kl and "00" in kl:
            base = k.split("00", 1)[0]
            if base not in prefixes:
                prefixes.append(base)

    for pref in prefixes:
        if not pref:
            continue
        found_any = False
        for idx in range(6):
            tag = f"{pref}{idx:02d}"
            if tag in raw_channels and raw_channels[tag].ndim == 3 and raw_channels[tag].shape[-1] >= 4:
                arr = raw_channels[tag].astype(np.float32)
                ranks.append((arr[..., 0], arr[..., 1]))
                ranks.append((arr[..., 2], arr[..., 3]))
                found_any = True
                continue
            r_k = _ci_get(raw_channels, f"{tag}.r")
            g_k = _ci_get(raw_channels, f"{tag}.g")
            b_k = _ci_get(raw_channels, f"{tag}.b")
            a_k = _ci_get(raw_channels, f"{tag}.a")
            if r_k is not None and g_k is not None:
                ranks.append((_as_scalar(raw_channels[r_k]), _as_scalar(raw_channels[g_k])))
                found_any = True
            if b_k is not None and a_k is not None:
                ranks.append((_as_scalar(raw_channels[b_k]), _as_scalar(raw_channels[a_k])))
                found_any = True
        if found_any:
            break

    return ranks, manifest


def _ci_get(mapping: dict[str, Any], name: str) -> str | None:
    target = name.lower()
    for k in mapping:
        if k.lower() == target:
            return k
    return None


def _load_camera_sidecar(path: Path, explicit: Path | None = None) -> dict[str, Any]:
    candidates = []
    if explicit is not None:
        candidates.append(explicit)
    candidates.extend([
        path.with_suffix(".camera.json"),
        path.parent / "camera.json",
    ])
    for cand in candidates:
        if cand.is_file():
            try:
                return json.loads(cand.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
    return {}


def load_exr(path: Path, camera_json: Path | None = None) -> AovFrame:
    """Load an Octane multilayer EXR into an AovFrame using OpenEXR."""
    import OpenEXR

    raw_channels: dict[str, np.ndarray] = {}
    header: dict[str, Any] = {}
    with OpenEXR.File(str(path)) as exr:
        for part in exr.parts:
            header.update(part.header)
            for ch_name, ch_obj in part.channels.items():
                raw_channels[ch_name] = np.asarray(ch_obj.pixels, dtype=np.float32)

    # Group separate .R/.G/.B scalar channels if OpenEXR returned them ungrouped
    grouped: dict[str, np.ndarray] = {}
    consumed: set[str] = set()
    rgb_triplets: dict[str, dict[str, str]] = {}
    for ch in raw_channels:
        if "." in ch:
            prefix, suffix = ch.rsplit(".", 1)
            if suffix in ("R", "G", "B", "X", "Y", "Z") and "crypto" not in prefix.lower():
                rgb_triplets.setdefault(prefix, {})[suffix] = ch
    for prefix, comp in rgb_triplets.items():
        if {"R", "G", "B"}.issubset(comp):
            grouped[prefix] = np.stack(
                [raw_channels[comp["R"]], raw_channels[comp["G"]], raw_channels[comp["B"]]], axis=-1
            )
            consumed.update((comp["R"], comp["G"], comp["B"]))
        elif {"X", "Y", "Z"}.issubset(comp):
            grouped[prefix] = np.stack(
                [raw_channels[comp["X"]], raw_channels[comp["Y"]], raw_channels[comp["Z"]]], axis=-1
            )
            consumed.update((comp["X"], comp["Y"], comp["Z"]))

    for ch, arr in raw_channels.items():
        if ch not in consumed:
            grouped[ch] = arr

    channel_map: dict[str, str] = {}

    beauty_match = _match_channel(
        grouped,
        ("Denoised beauty", "RGB", "RGBA", "Beauty", "Main", "RenderLayer"),
    )
    if beauty_match is None:
        raise ValueError(f"Could not find a beauty RGB channel in {path} (channels: {sorted(grouped)})")
    channel_map["beauty"] = beauty_match[0]
    beauty = np.nan_to_num(_as_rgb(beauty_match[1]), nan=0.0, posinf=0.0, neginf=0.0)

    depth_match = _match_channel(grouped, ("Z-depth.Y", "Z-depth", "ZDepth", "Depth"))
    depth = None
    if depth_match is not None:
        channel_map["depth"] = depth_match[0]
        depth = np.nan_to_num(_as_scalar(depth_match[1]), nan=0.0, posinf=0.0, neginf=0.0)

    normal_match = _match_channel(
        grouped,
        ("Normal (shading)", "Shading normal", "Denoise normal", "Normal (geometric)", "Normal"),
    )
    normal = None
    if normal_match is not None:
        channel_map["normal"] = normal_match[0]
        normal = np.nan_to_num(_as_rgb(normal_match[1]), nan=0.0, posinf=0.0, neginf=0.0)

    albedo_match = _match_channel(
        grouped,
        ("Denoise albedo", "Diffuse filter (info)", "Diffuse filter", "Albedo"),
    )
    albedo = None
    if albedo_match is not None:
        channel_map["albedo"] = albedo_match[0]
        albedo = np.nan_to_num(_as_rgb(albedo_match[1]), nan=0.0, posinf=0.0, neginf=0.0)

    motion_match = _match_channel(grouped, ("Motion vector", "MotionVector", "Velocity"))
    motion = None
    if motion_match is not None:
        channel_map["motion"] = motion_match[0]
        arr = np.nan_to_num(motion_match[1], nan=0.0, posinf=0.0, neginf=0.0)
        motion = arr[..., :2].copy() if arr.ndim == 3 and arr.shape[-1] >= 2 else _as_rgb(arr)[..., :2]

    mat_match = _match_channel(grouped, ("Material ID", "MaterialID", "Object ID"))
    material_id = None
    if mat_match is not None:
        channel_map["material_id"] = mat_match[0]
        material_id = np.nan_to_num(_as_rgb(mat_match[1]), nan=0.0, posinf=0.0, neginf=0.0)

    crypto_ranks, crypto_manifest = _extract_cryptomatte(raw_channels, header)
    if crypto_ranks:
        channel_map["cryptomatte"] = f"{len(crypto_ranks)} ranks ({len(crypto_manifest)} objects)"

    used_keys = set(channel_map.values())
    extras = {
        k: np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
        for k, v in grouped.items()
        if k not in used_keys and "crypto" not in k.lower()
    }

    camera = _load_camera_sidecar(path, camera_json)
    return AovFrame(
        beauty=beauty,
        is_linear=True,
        depth=depth,
        normal=normal,
        albedo=albedo,
        motion=motion,
        material_id=material_id,
        crypto_ranks=crypto_ranks,
        crypto_manifest=crypto_manifest,
        extras=extras,
        camera=camera,
        source_path=path,
        channel_map=channel_map,
    )


def load_image(path: Path, camera_json: Path | None = None) -> AovFrame:
    """Load an 8-bit or 16-bit display sRGB image (PNG/JPG/TIFF) as an AovFrame."""
    img = Image.open(path)
    arr = np.asarray(img)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    elif arr.shape[-1] > 3:
        arr = arr[..., :3]
    if np.issubdtype(arr.dtype, np.integer):
        scale = float(np.iinfo(arr.dtype).max)
        rgb = arr.astype(np.float32) / scale
    else:
        rgb = np.clip(arr.astype(np.float32), 0.0, 1.0)
    return AovFrame(
        beauty=rgb,
        is_linear=False,
        camera=_load_camera_sidecar(path, camera_json),
        source_path=path,
        channel_map={"beauty": path.name},
    )


def load_frame(
    path: str | Path,
    camera_json: str | Path | None = None,
    beauty_png: str | Path | None = None,
) -> AovFrame:
    """Load a multilayer EXR or standard image file into an AovFrame.

    When beauty_png is provided alongside an EXR, the display-rendered PNG replaces beauty (is_linear=False)
    while all geometric and semantic AOVs (depth, normals, albedo, motion, cryptomatte) come from the EXR.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    cam_p = Path(camera_json) if camera_json else None
    if p.suffix.lower() == ".exr":
        frame = load_exr(p, camera_json=cam_p)
        if beauty_png is not None:
            bp = Path(beauty_png)
            bframe = load_image(bp)
            if (bframe.height, bframe.width) != (frame.height, frame.width):
                pil = Image.fromarray(np.rint(np.clip(bframe.beauty, 0.0, 1.0) * 255.0).astype(np.uint8))
                pil = pil.resize((frame.width, frame.height), Image.Resampling.LANCZOS)
                frame.beauty = np.asarray(pil, dtype=np.float32) / 255.0
            else:
                frame.beauty = bframe.beauty
            frame.is_linear = False
            frame.channel_map["beauty"] = bp.name
        return frame
    return load_image(p, camera_json=cam_p)
