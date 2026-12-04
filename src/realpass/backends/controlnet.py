"""Backend B-16GB: Local 16 GB consumer-GPU neural finish via SDXL + ControlNet Union ProMax.

Driven directly by Octane's exact geometric AOVs:
  - Beauty img2img latent anchor (controlled by `strength`)
  - Z-depth control (ControlNet Union mode 1)
  - Shading Normal control (ControlNet Union mode 4)
  - Structure Edge control (ControlNet Union mode 3)
  - Cryptomatte protection masks (feathered blend preserving signage/text verbatim)

Default open weights (downloaded only with user consent):
  - Base model:  SG161222/RealVisXL_V5.0 (CreativeML Open RAIL++-M, fp16 ~6.94 GB, ungated)
                 or stabilityai/stable-diffusion-xl-base-1.0 (CreativeML Open RAIL++-M, fp16 ~6.94 GB, ungated)
  - ControlNet:  xinsir/controlnet-union-sdxl-1.0 ProMax (Apache-2.0, ~2.51 GB, ungated)
"""

from __future__ import annotations

import os
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

from realpass.backends import BackendInfo, BackendUnavailableError, EnhanceBackend, EnhanceResult
from realpass.frame import AovFrame
from realpass.normalize import (
    beauty_to_display,
    extract_edges,
    normalize_depth,
    normalize_normal,
    to_uint8,
)

DEFAULT_BASE_MODEL = "SG161222/RealVisXL_V5.0"
DEFAULT_CONTROLNET = "xinsir/controlnet-union-sdxl-1.0"
DEFAULT_PROMPT = (
    "raw 35mm cinema still photograph, natural physical lighting, micro surface texture, "
    "weathered realistic materials, authentic reflections, fine film grain, natural optics, high dynamic range"
)
DEFAULT_NEGATIVE = (
    "cgi, 3d render, plastic, smooth clay, cartoon, anime, oversaturated, distorted geometry, "
    "warped text, blurry, low resolution, watermark, artifacts"
)

_PIPE_CACHE: dict[tuple[str, str], Any] = {}


def _package_weights_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "weights"


def _resolve_model_source(explicit: str | None, env_var: str, local_subdir: str, default_repo: str) -> str:
    if explicit:
        return explicit
    env_val = os.environ.get(env_var)
    if env_val:
        return env_val
    local_dir = _package_weights_dir() / local_subdir
    if local_dir.is_dir() and any(local_dir.iterdir()):
        return str(local_dir)
    return default_repo


def _round_multiple(value: int, mult: int = 8) -> int:
    return max(mult, (int(value) // mult) * mult)


def _fit_resolution(width: int, height: int, max_side: int) -> tuple[int, int]:
    if max(width, height) <= max_side:
        return _round_multiple(width, 8), _round_multiple(height, 8)
    scale = max_side / float(max(width, height))
    return _round_multiple(int(round(width * scale)), 8), _round_multiple(int(round(height * scale)), 8)


def _load_pipeline(
    base_model: str,
    cn_model: str,
    cache_dir: str | None,
    local_only: bool,
    force_offload: bool = False,
) -> Any:
    cache_key = (base_model, cn_model, bool(force_offload))
    if cache_key in _PIPE_CACHE:
        return _PIPE_CACHE[cache_key]

    import torch
    from diffusers import (
        ControlNetUnionModel,
        DPMSolverMultistepScheduler,
        StableDiffusionXLControlNetUnionImg2ImgPipeline,
    )

    load_kw: dict[str, Any] = {"dtype": torch.float16, "local_files_only": local_only}
    if cache_dir:
        load_kw["cache_dir"] = str(Path(cache_dir))

    controlnet = ControlNetUnionModel.from_pretrained(
        cn_model,
        use_safetensors=True,
        **load_kw,
    )
    pipe = StableDiffusionXLControlNetUnionImg2ImgPipeline.from_pretrained(
        base_model,
        controlnet=controlnet,
        variant="fp16",
        use_safetensors=True,
        **load_kw,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
    if hasattr(pipe, "vae") and pipe.vae is not None:
        pipe.vae.to(dtype=torch.float32)
        if hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()
        if hasattr(pipe.vae, "enable_slicing"):
            pipe.vae.enable_slicing()
    free_bytes, _ = torch.cuda.mem_get_info()
    if not force_offload and free_bytes >= 11 * (1024 ** 3):
        pipe.to("cuda")
        pipe.vae.to(dtype=torch.float32)
    else:
        pipe.enable_model_cpu_offload()
    _PIPE_CACHE[cache_key] = pipe
    return pipe


def release_cached_pipelines() -> None:
    """Release cached GPU pipelines explicitly when done with a batch."""
    if not _PIPE_CACHE:
        return
    _PIPE_CACHE.clear()
    try:
        import gc
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


class ControlNetBackend(EnhanceBackend):
    info = BackendInfo(
        name="controlnet",
        slot="B-16GB",
        status="ready",
        license="Apache-2.0 (ControlNet) + Open RAIL++-M (RealVisXL/SDXL)",
        summary="Local 16 GB RTX neural finish: RealVisXL img2img + ControlNet Union ProMax on Octane depth, normals, and edges.",
        generative=True,
    )

    def enhance(
        self,
        frame: AovFrame,
        strength: float = 0.42,
        structure: float = 0.85,
        tone: float = 0.55,
        *,
        tonemap: str = "aces",
        exposure: float = 0.0,
        prompt: str | None = None,
        protect_mask: np.ndarray | None = None,
        seed: int = 42,
        **kwargs: Any,
    ) -> EnhanceResult:
        try:
            import torch
        except ImportError as exc:
            raise BackendUnavailableError(
                "ControlNet backend requires torch and diffusers. Install with: pip install realpass[controlnet]"
            ) from exc

        if not torch.cuda.is_available():
            raise BackendUnavailableError("CUDA GPU not available. ControlNet backend requires an NVIDIA CUDA GPU.")

        base_model = _resolve_model_source(kwargs.get("model"), "REALPASS_BASE_MODEL", "realvisxl_v50", DEFAULT_BASE_MODEL)
        cn_model = _resolve_model_source(
            kwargs.get("controlnet"), "REALPASS_CONTROLNET", "controlnet_union_sdxl_promax", DEFAULT_CONTROLNET
        )
        cache_dir = kwargs.get("weights_dir") or os.environ.get("REALPASS_WEIGHTS_DIR")
        steps = int(kwargs.get("steps", 28))
        max_side = int(kwargs.get("max_side", 1536))
        local_only = bool(kwargs.get("local_only", False))
        force_offload = bool(kwargs.get("offload", False))

        base_disp = beauty_to_display(frame, tonemap=tonemap, exposure=exposure)
        target_w, target_h = _fit_resolution(frame.width, frame.height, max_side)

        init_pil = Image.fromarray(to_uint8(base_disp)).resize((target_w, target_h), Image.Resampling.LANCZOS)

        # Build ControlNet Union conditioning list strictly from available Octane AOVs
        control_images: list[Image.Image] = []
        control_modes: list[int] = []
        used_aovs: list[str] = []

        depth_norm = normalize_depth(frame.depth) if frame.depth is not None else None
        if depth_norm is not None:
            depth_pil = Image.fromarray(to_uint8(np.repeat(depth_norm[..., None], 3, axis=-1))).resize(
                (target_w, target_h), Image.Resampling.LANCZOS
            )
            control_images.append(depth_pil)
            control_modes.append(1)  # Depth mode in xinsir ControlNet Union
            used_aovs.append("depth")

        if frame.normal is not None:
            normal_pil = Image.fromarray(to_uint8(normalize_normal(frame.normal))).resize(
                (target_w, target_h), Image.Resampling.LANCZOS
            )
            control_images.append(normal_pil)
            control_modes.append(4)  # Normal mode in xinsir ControlNet Union
            used_aovs.append("normal")

        edge_arr = extract_edges(base_disp, depth_norm)
        edge_pil = Image.fromarray(to_uint8(np.repeat(edge_arr[..., None], 3, axis=-1))).resize(
            (target_w, target_h), Image.Resampling.LANCZOS
        )
        control_images.append(edge_pil)
        control_modes.append(3)  # Canny/Edge mode in xinsir ControlNet Union
        used_aovs.append("edges")

        torch.cuda.reset_peak_memory_stats()
        t_load = time.perf_counter()
        pipe = _load_pipeline(
            base_model, cn_model, cache_dir=cache_dir, local_only=local_only, force_offload=force_offload
        )

        t_infer = time.perf_counter()
        generator = torch.Generator(device="cuda").manual_seed(int(seed))
        guidance_scale = 3.5 + 4.5 * float(np.clip(tone, 0.0, 1.0))
        cn_scale = float(np.clip(structure, 0.1, 1.15))

        with torch.inference_mode():
            out_pil = pipe(
                prompt=prompt or DEFAULT_PROMPT,
                negative_prompt=kwargs.get("negative_prompt") or DEFAULT_NEGATIVE,
                image=init_pil,
                control_image=control_images,
                control_mode=control_modes,
                strength=float(np.clip(strength, 0.08, 0.85)),
                guidance_scale=guidance_scale,
                controlnet_conditioning_scale=cn_scale,
                num_inference_steps=steps,
                generator=generator,
            ).images[0]

        elapsed_infer = time.perf_counter() - t_infer
        elapsed_total = time.perf_counter() - t_load
        peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024 * 1024))

        if out_pil.size != (frame.width, frame.height):
            out_pil = out_pil.resize((frame.width, frame.height), Image.Resampling.LANCZOS)
        out_arr = np.asarray(out_pil, dtype=np.float32) / 255.0

        # Preserve protected semantic masks (e.g., signage/text from Cryptomatte) with soft 2px feather
        if protect_mask is not None and float(protect_mask.max()) > 1e-4:
            feathered = ndimage.gaussian_filter(np.clip(protect_mask.astype(np.float32), 0.0, 1.0), sigma=1.5)
            m = np.clip(feathered, 0.0, 1.0)[..., None]
            out_arr = out_arr * (1.0 - m) + base_disp * m

        return EnhanceResult(
            image=np.clip(out_arr, 0.0, 1.0).astype(np.float32),
            backend=self.info.name,
            elapsed_s=elapsed_infer,
            peak_vram_mb=round(peak_vram_mb, 1),
            metadata={
                "model": Path(base_model).name if Path(base_model).exists() else base_model,
                "controlnet": Path(cn_model).name if Path(cn_model).exists() else cn_model,
                "inference_res": f"{target_w}x{target_h}",
                "output_res": f"{frame.width}x{frame.height}",
                "steps": steps,
                "strength": strength,
                "structure": structure,
                "tone": tone,
                "guidance_scale": round(guidance_scale, 2),
                "used_aovs": used_aovs,
                "used_protect_mask": bool(protect_mask is not None and float(protect_mask.max()) > 1e-4),
                "total_with_load_s": round(elapsed_total, 2),
                "seed": seed,
            },
        )
