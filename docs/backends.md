# Backends

`realpass` separates AOV extraction and comparison from the enhancement backend behind one interface:

```python
enhance(frame: AovFrame, strength: float, structure: float, tone: float, *, prompt=None, protect_mask=None, seed=42) -> EnhanceResult
```

The control names (`structure`, `tone`, semantic/developer masks) mirror NVIDIA DLSS 5 so the official SDK plugs into Slot A without changing calling pipelines.

## Summary

| Slot | Backend | Status | OS / Hardware | License | Notes |
|---|---|---|---|---|---|
| A | `dlss5` | SDK not yet public | RTX 50-series (planned) | NVIDIA SDK (partner-only) | Official stub only. Never loads leaked DLLs or OptiScaler builds. |
| B | `cosmos` | Linux 65.4 GB VRAM | Linux x86-64, CUDA 12.8+, 65.4 GB VRAM | NVIDIA Open Model License (gated) | Exports Cosmos Transfer2.5 single-frame JSON specs (`max_frames=1`) and runs official CLI on Linux hosts. |
| B-16GB | `controlnet` | Ready today on Windows & Linux | 16 GB CUDA GPU (e.g. RTX 5080 Laptop) | Apache-2.0 (ControlNet) + Open RAIL++-M (SDXL/RealVisXL) | Multi-control SDXL/RealVisXL img2img driven by Octane Z-depth, shading normals, edges, and Cryptomatte masks. |
| C | `baseline` / `denoise` | Ready today (CPU) | Any CPU | MIT | Deterministic non-generative AOV optical finish: depth aerial lift, edge-aware micro-relief, halation, grain. |
| Ref | `passthrough` | Ready today (CPU) | Any CPU | MIT | Tone-mapped Octane beauty identity reference. |

## AOV Contract (Octane / Cinema 4D)

| Input | Octane Render AOV ID | Multilayer EXR Channel | Purpose |
|---|---|---|---|
| Color | `3291` Save Beauty + `1036` Denoised Beauty | `RGB` / `Denoised beauty` | Scene-linear HDR beauty anchor |
| Depth | `255` Z-depth AOV | `Z-depth.Y` | Log-normalized depth structure control & atmospheric lift |
| Normals | `236` Normal (shading) AOV | `Normal (shading)` | Surface orientation & lighting normal conditioning |
| Albedo | `440` Denoise albedo / `192` Diffuse filter (info) | `Denoise albedo` / `Diffuse filter (info)` | Preserves true material base colors |
| Motion | `211` Motion vector AOV | `Motion vector` | Ready for DLSS 5 and temporal video consistency |
| Segmentation | `185` Cryptomatte (`1821=4`) + `210` Material ID | `Crypto object node name00..02` + `Material ID` | Per-object `--protect` masks (e.g. signage, faces) |
| Camera | Cinema 4D Python sidecar | `camera.json` | Focal length, FOV, near/far clip, world/prev/next matrices |

## Why DLSS 5 is a stub today

NVIDIA introduced DLSS 5 in September 2026 as deterministic 3D-guided neural rendering taking color and motion vectors with Structure Intensity, Tone Intensity, and masks. On 9 November 2026 NVIDIA confirmed on the Developer Forums that the DLSS 5 SDK is partner-only with no public preview, and `NVIDIA-RTX/Streamline` does not ship DLSS 5 headers or binaries. Request official SDK access at https://developer.nvidia.com/rtx/dlss/notify-me.

Community wrappers repackaging leaked DLLs or OptiScaler builds are intentionally excluded for licensing and security reasons.

## NVIDIA Cosmos Transfer2.5-2B verification (4 Dec 2026)

Checked directly against `nvidia-cosmos/cosmos-transfer2.5` and `huggingface.co/nvidia/Cosmos-Transfer2.5-2B`:

- **License:** NVIDIA Open Model License Agreement (Sep 23, 2025). Commercially usable. Outputs are not Derivative Models and NVIDIA claims no ownership of outputs; distributing the model or a product derived from it requires the `"Built on NVIDIA Cosmos"` notice.
- **Access:** Gated (`gated: auto`). Each user must accept the license on Hugging Face for `nvidia/Cosmos-Transfer2.5-2B` and `nvidia/Cosmos-Guardrail1` and authenticate with an HF token.
- **Weight size:** 55.24 GB across all 13 files in the repo; one control branch checkpoint is 4.72–5.53 GB, plus shared VAE, text encoder, and guardrail (~20–30 GB minimum).
- **Hardware & OS:** Official single-GPU requirement is **65.4 GB VRAM** on **Linux x86-64** (`glibc>=2.35`), depending on Linux-only wheels (`transformer-engine==2.2.0`, `megatron-core`, `flash-attn==2.7.3`, `nvidia-cufile-cu12`).

For 16 GB consumer GPUs on Windows 11 (such as an RTX 5080 Laptop GPU), `realpass` provides the `controlnet` backend (`B-16GB`) using ungated open weights (`xinsir/controlnet-union-sdxl-1.0` ProMax + `SG161222/RealVisXL_V5.0` or `stabilityai/stable-diffusion-xl-base-1.0`, ~9.45 GB total in fp16) that run natively in ~8–11 GB VRAM while keeping `cosmos` ready for Linux workstation/server hosts.
