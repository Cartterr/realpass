"""Backend B: NVIDIA Cosmos Transfer2.5-2B adapter (single-frame image2image sim2real).

Official repository: https://github.com/nvidia-cosmos/cosmos-transfer2.5
Model weights:       https://huggingface.co/nvidia/Cosmos-Transfer2.5-2B (gated, NVIDIA Open Model License)
System requirements: Linux x86-64 (glibc>=2.35), CUDA 12.8+, 65.4 GB VRAM single-GPU (official spec).

This backend exports realpass AOVs (beauty, Z-depth, structure edges, segmentation/material ID, protect mask)
into the official Cosmos Transfer2.5 single-frame JSON spec (`max_frames: 1`, `num_video_frames_per_chunk: 1`)
and invokes the Cosmos inference entrypoint when configured via `REALPASS_COSMOS_DIR` / `--cosmos-dir`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import time
from typing import Any

import numpy as np
from PIL import Image

from realpass.backends import BackendInfo, BackendUnavailableError, EnhanceBackend, EnhanceResult
from realpass.frame import AovFrame
from realpass.normalize import (
    beauty_to_display,
    extract_edges,
    normalize_depth,
    to_uint8,
    visualize_material_id,
)


class CosmosBackend(EnhanceBackend):
    info = BackendInfo(
        name="cosmos",
        slot="B",
        status="linux-65gb",
        license="NVIDIA Open Model License (gated)",
        summary="NVIDIA Cosmos-Transfer2.5-2B sim2real backend (depth + edge + seg controls; Linux x86-64, 65.4 GB VRAM).",
        generative=True,
    )

    @staticmethod
    def build_spec(
        frame: AovFrame,
        work_dir: Path,
        *,
        strength: float,
        structure: float,
        tone: float,
        tonemap: str,
        exposure: float,
        prompt: str,
        seed: int,
    ) -> Path:
        """Write beauty + AOV control PNGs and an official Cosmos Transfer2.5 image2image JSON spec."""
        work_dir.mkdir(parents=True, exist_ok=True)
        beauty = beauty_to_display(frame, tonemap=tonemap, exposure=exposure)
        beauty_p = work_dir / "input_beauty.png"
        Image.fromarray(to_uint8(beauty)).save(beauty_p)

        spec: dict[str, Any] = {
            "name": "realpass_cosmos",
            "prompt": prompt,
            "video_path": str(beauty_p),
            "max_frames": 1,
            "num_video_frames_per_chunk": 1,
            "guidance": round(1.5 + 4.5 * float(np.clip(tone, 0.0, 1.0)), 2),
            "seed": int(seed),
        }

        depth_norm = normalize_depth(frame.depth) if frame.depth is not None else None
        if depth_norm is not None:
            depth_p = work_dir / "control_depth.png"
            Image.fromarray(to_uint8(np.repeat(depth_norm[..., None], 3, axis=-1))).save(depth_p)
            spec["depth"] = {
                "control_path": str(depth_p),
                "control_weight": round(float(np.clip(structure, 0.0, 1.0)), 3),
            }

        edge_map = extract_edges(beauty, depth_norm)
        edge_p = work_dir / "control_edge.png"
        Image.fromarray(to_uint8(np.repeat(edge_map[..., None], 3, axis=-1))).save(edge_p)
        spec["edge"] = {
            "control_path": str(edge_p),
            "control_weight": round(float(np.clip(structure * 0.85, 0.0, 1.0)), 3),
        }

        if frame.material_id is not None:
            seg_p = work_dir / "control_seg.png"
            Image.fromarray(to_uint8(visualize_material_id(frame.material_id))).save(seg_p)
            spec["seg"] = {
                "control_path": str(seg_p),
                "control_weight": round(float(np.clip(structure * 0.6, 0.0, 1.0)), 3),
            }

        # Vis (blur/color anchor) inversely follows strength so lower strength stays closer to raw color
        spec["vis"] = {
            "control_weight": round(float(np.clip(1.0 - 0.65 * strength, 0.15, 0.95)), 3),
        }

        spec_path = work_dir / "cosmos_spec.json"
        spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
        return spec_path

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
        cosmos_dir = kwargs.get("cosmos_dir") or os.environ.get("REALPASS_COSMOS_DIR")
        export_spec_dir = kwargs.get("export_spec_dir")
        text_prompt = prompt or (
            "Photorealistic cinema still captured on 35mm anamorphic lens, natural surface micro-detail, "
            "physically grounded reflections, authentic atmospheric depth, filmic dynamic range."
        )

        if export_spec_dir:
            spec_p = self.build_spec(
                frame,
                Path(export_spec_dir),
                strength=strength,
                structure=structure,
                tone=tone,
                tonemap=tonemap,
                exposure=exposure,
                prompt=text_prompt,
                seed=seed,
            )
            raise BackendUnavailableError(
                f"Exported Cosmos Transfer2.5 single-frame spec to {spec_p}. "
                "Run it on a Linux CUDA host with >=65.4 GB VRAM via: "
                f"python examples/inference.py -i {spec_p} -o outputs/realpass"
            )

        if platform.system() != "Linux":
            raise BackendUnavailableError(
                "NVIDIA Cosmos-Transfer2.5-2B officially requires Linux x86-64 (glibc>=2.35, transformer-engine, "
                "megatron-core, flash-attn) and 65.4 GB VRAM for single-GPU inference.\n"
                "This host is Windows. Use --backend controlnet for local 16 GB RTX 5080 neural enhancement, "
                "or pass --export-spec <dir> to generate a ready-to-run Cosmos Transfer2.5 JSON spec for a Linux GPU box."
            )

        if not cosmos_dir or not (Path(cosmos_dir) / "examples" / "inference.py").is_file():
            raise BackendUnavailableError(
                "Set REALPASS_COSMOS_DIR to a configured checkout of nvidia-cosmos/cosmos-transfer2.5 "
                "with accepted NVIDIA Open Model License weights (nvidia/Cosmos-Transfer2.5-2B)."
            )

        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="realpass_cosmos_") as tmp:
            tmp_p = Path(tmp)
            spec_p = self.build_spec(
                frame,
                tmp_p / "inputs",
                strength=strength,
                structure=structure,
                tone=tone,
                tonemap=tonemap,
                exposure=exposure,
                prompt=text_prompt,
                seed=seed,
            )
            out_dir = tmp_p / "outputs"
            py = os.environ.get("REALPASS_COSMOS_PYTHON", "python")
            subprocess.run(
                [py, str(Path(cosmos_dir) / "examples" / "inference.py"), "-i", str(spec_p), "-o", str(out_dir)],
                check=True,
            )
            candidates = sorted(out_dir.rglob("*.png")) + sorted(out_dir.rglob("*.jpg"))
            if not candidates:
                raise RuntimeError(f"Cosmos inference produced no image output in {out_dir}")
            out_img = Image.open(candidates[0]).convert("RGB").resize((frame.width, frame.height), Image.Resampling.LANCZOS)
            out_arr = np.asarray(out_img, dtype=np.float32) / 255.0

        base_disp = beauty_to_display(frame, tonemap=tonemap, exposure=exposure)
        if protect_mask is not None:
            m = np.clip(protect_mask, 0.0, 1.0)[..., None]
            out_arr = out_arr * (1.0 - m) + base_disp * m

        return EnhanceResult(
            image=np.clip(out_arr, 0.0, 1.0).astype(np.float32),
            backend=self.info.name,
            elapsed_s=time.perf_counter() - t0,
            peak_vram_mb=None,
            metadata={"cosmos_dir": str(cosmos_dir), "structure": structure, "tone": tone, "seed": seed},
        )
