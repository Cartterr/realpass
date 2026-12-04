<p align="center">
  <img src="assets/logo.svg" width="240" alt="realpass">
</p>

<h1 align="center">realpass</h1>

<p align="center">
  <em>Makes your path-traced renders look shot, not rendered. One pass, your AOVs, no relighting.</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Cinema%204D%20%2B%20Octane-Plug--and--Play-76B900?style=flat-square" alt="Cinema 4D + Octane Plug-and-Play">
  <img src="https://img.shields.io/badge/python-3.10%2B-111111?style=flat-square" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/input-32--bit%20EXR%20AOVs-111111?style=flat-square" alt="32-bit EXR AOVs">
  <img src="https://img.shields.io/badge/VRAM-11.9%20GB%20RTX%205080-111111?style=flat-square" alt="11.9 GB VRAM">
  <img src="https://img.shields.io/badge/backends-5%20swappable-111111?style=flat-square" alt="5 swappable backends">
  <img src="https://img.shields.io/badge/license-MIT-111111?style=flat-square" alt="MIT license">
</p>

<p align="center">
  <img src="assets/showcase/hero_rainstreet.jpg" width="980" alt="Octane raw vs realpass on Rainstreet frame 78">
</p>

<p align="center">
  <strong>Drop one plugin into Cinema 4D. Hit Shift+R. Get photographic frames in 13 seconds.</strong><br>
  <strong>12.1 to 24.3 s per frame &middot; 11.6 to 11.9 GB VRAM &middot; 0.889 to 0.968 SSIM on studio and architectural scenes &middot; 1:1 Cryptomatte sign lock.</strong><br>
  <sub>Measured on one RTX 5080 Laptop GPU (16 GB), Cinema 4D 2027.1 + Octane 2027.1 multilayer EXR exports, 5 original scenes. <a href="#numbers">Numbers</a> &middot; <a href="#60-second-octane--cinema-4d-integration">60-second setup</a> &middot; <a href="docs/index.html">Interactive sliders</a>.</sub>
</p>

---

## 60-second Octane + Cinema 4D integration

Built for 3D render artists who want neural realism inside their existing Cinema 4D + OctaneRender pipeline without touching lights, remaking shaders, or managing Python scripts per shot.

**1. Install `realpass` and pull open weights once (9.45 GB total, ungated):**

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[controlnet]"
realpass download controlnet
```

**2. Drop the Cinema 4D plugin into your `plugins/` folder:**

Copy [`integrations/cinema4d/realpass_c4d_plugin/`](integrations/cinema4d/realpass_c4d_plugin/) into Cinema 4D's `plugins/` folder (or run [`integrations/cinema4d/realpass_setup_aovs.py`](integrations/cinema4d/realpass_setup_aovs.py) once from **Extensions -> User Scripts** without restarting).

**3. Click once in Cinema 4D, start the live watcher, and render normally:**

- Inside Cinema 4D: **Extensions -> realpass: Setup Octane AOVs** (enables 32-bit multilayer EXR, attaches all 7 AOV passes, exports `camera.json`).
- In a terminal beside Cinema 4D:

```bash
realpass watch ./realpass_renders --backend controlnet --preset archviz
```

Hit **Render to Picture Viewer (`Shift+R`)**. Every completed Octane EXR automatically produces `<frame>_realpass.png`, `<frame>_compare.png`, and `<frame>_slider.html` in ~13 seconds. On a 16 GB GPU while Cinema 4D stays open, add `--offload`.

---

## System architecture

<p align="center">
  <img src="assets/diagrams/architecture_pipeline.png" width="980" alt="realpass 3D-guided neural post-process system architecture">
</p>

Every backend sits behind one DLSS 5-shaped contract (`strength`, `structure`, `tone`, semantic and developer masks) so artists and studios can use local 16 GB open weights today and drop NVIDIA's official DLSS 5 SDK into Slot A the day it opens publicly:

```python
enhance(frame: AovFrame, strength: float, structure: float, tone: float, *, prompt=None, protect_mask=None, seed=42) -> EnhanceResult
```

### AOV-to-tensor conditioning and Cryptomatte lock

<p align="center">
  <img src="assets/diagrams/aov_conditioning_flow.png" width="980" alt="AOV-to-tensor conditioning and Cryptomatte protection dataflow">
</p>

![Rainstreet extracted AOV sheet](assets/showcase/rainstreet_aovs.jpg)
<sub>Diagnostic contact sheet built by `realpass sheet` from one 132.6 MB Octane 32-bit multilayer EXR: Beauty, reciprocal disparity Z-depth (`1/z`), OpenGL shading normals, Denoise albedo, camera motion vectors, and Material ID.</sub>

---

## Numbers

<p align="center">
  <img src="assets/diagrams/benchmark_chart.png" width="980" alt="Measured latency, peak VRAM, and structural fidelity on RTX 5080 Laptop 16 GB">
</p>

Every number below comes from five original Cinema 4D + Octane 2027.1 scenes rendered to 32-bit multilayer EXR and processed locally on one NVIDIA GeForce RTX 5080 Laptop GPU (16 GB VRAM). Raw machine telemetry lives in [`assets/benchmarks.json`](assets/benchmarks.json).

| Scene | Resolution | `baseline` (CPU) | `controlnet` (RTX 5080) | Peak VRAM | SSIM | Edge-SSIM | Depth-edge corr. | Protected mask |
|---|---|---|---|---|---|---|---|---|
| Night street (`rainstreet_f0078`) | 1920x804 | 0.77 s | 24.33 s* | 11.61 GB | 0.642 | 0.536 | 0.726 | `marquee` (Cryptomatte) |
| Sunlit interior (`interior_loft`) | 1280x720 | 0.44 s | 13.56 s | 11.89 GB | 0.904 | 0.613 | 0.786 | none |
| Studio product (`product_audio`) | 1280x720 | 0.48 s | 12.08 s | 11.90 GB | 0.968 | 0.875 | 0.836 | none |
| Botanical terrace (`botanical_terrace`) | 1280x720 | 0.54 s | 13.53 s | 11.90 GB | 0.889 | 0.602 | 0.598 | none |
| Brutalist exterior (`brutalist_courtyard`) | 1280x720 | 0.48 s | 12.92 s | 11.90 GB | 0.929 | 0.667 | 0.743 | none |

<sub>*First cold frame includes ~11 s one-time Blackwell CUDA kernel compilation and 1536x640 inference upscaled to 1920x804. Warm 1280x720 frames average **13.02 s** across four scenes at 30 steps.</sub>

Why edge-SSIM sits between 0.536 and 0.875 instead of 0.99: the neural pass synthesizes high-frequency surface texture, limewash trowel marks, concrete pores, coarse soil, and rain streaks that do not exist in smooth CG geometry, while depth-edge correlation (0.60 to 0.84) verifies that 3D silhouettes stay locked to Octane's Z-depth pass.

---

## Before / after

All five scenes are original geometry built and rendered in Cinema 4D + Octane 2027.1. No game captures, no third-party brands, no logos. Open [`docs/index.html`](docs/index.html) locally for interactive drag sliders on all five scenes.

### Night street · Rainstreet frame 78 (1920x804, 24.3 s, 11.6 GB VRAM)
![Night street before and after](assets/showcase/rainstreet_f0078_compare.jpg)
<sub>Octane Cryptomatte object mask (`--protect marquee`) preserves the "LANTERN ARCHIVE" sign lettering verbatim while rebuilding wet asphalt, truck grime, rain sheets, and headlight diffusion.</sub>

### Sunlit interior · Concrete gallery loft (1280x720, 13.6 s, 11.9 GB VRAM)
![Interior loft before and after](assets/showcase/interior_loft_compare.jpg)
<sub>Turns flat Octane AI-denoised plaster walls and primitive boxes into hand-troweled limewash, porous travertine, kiln-fired terracotta, and woven linen without moving a shadow edge.</sub>

### Studio product · Machined desktop DAC (1280x720, 12.1 s, 11.9 GB VRAM)
![Studio product before and after](assets/showcase/product_audio_compare.jpg)
<sub>Adds bead-blasted anodized aluminum micro-grain, sharper chrome chamfer speculars, and fine lathe knurling on the solid brass dial at 0.968 SSIM and 0.875 edge-SSIM.</sub>

### Vegetation · Mediterranean agave terrace (1280x720, 13.5 s, 11.9 GB VRAM)
![Botanical terrace before and after](assets/showcase/botanical_terrace_compare.jpg)
<sub>Rebuilds stretched procedural spheres and flat planes into waxy agave leaves, granular volcanic soil, river pebbles, weathered terracotta, and cast concrete.</sub>

### Exterior · Brutalist reflecting colonnade (1280x720, 12.9 s, 11.9 GB VRAM)
![Brutalist courtyard before and after](assets/showcase/brutalist_courtyard_compare.jpg)
<sub>Replaces flat grey clay monoliths and a solid sky with board-formed concrete seams, rain streaks, overcast clouds, and micro-textured water reflections.</sub>

---

## Light, materials, atmosphere, rebuilt

### Light
![Light crop](assets/showcase/rebuilt_light.jpg)
Octane's 160-spp AI denoiser left mottled color patches across the sunlit plaster wall. One `realpass` pass replaces those patches with directional light bounce across real limewash texture while preserving the exact diagonal window cutoff.

### Materials
![Materials crop](assets/showcase/rebuilt_materials.jpg)
Zero texture maps were authored for the terracotta pot, concrete planter, or agave blades in Cinema 4D. Conditioning on Octane Z-depth and shading normals synthesizes porous clay, formwork concrete, coarse dirt, and waxy foliage directly onto the raw geometry.

### Atmosphere
![Atmosphere crop](assets/showcase/rebuilt_atmosphere.jpg)
Hard circular headlight discs and noisy rain dots become physically plausible wet-air scatter, chipped yellow utility paint, wet glass, and continuous puddle reflections without relighting the 3D scene.

---

## Backends

| Slot | Backend | Status | Hardware / OS | License |
|---|---|---|---|---|
| A | `dlss5` | Official stub (SDK partner-only) | RTX 50-series (planned) | NVIDIA SDK (not yet public) |
| B | `cosmos` | Linux adapter + JSON spec exporter | Linux x86-64, 65.4 GB VRAM | NVIDIA Open Model License (gated) |
| B-16GB | `controlnet` | Ready today | Windows / Linux, 16 GB CUDA GPU | Apache-2.0 (`xinsir/controlnet-union-sdxl-1.0`) + Open RAIL++-M (`RealVisXL_V5.0` / `SDXL-1.0`) |
| C | `baseline` | Ready today (0.44 to 0.77 s) | Any CPU | MIT |
| Ref | `passthrough` | Ready today (0.14 s) | Any CPU | MIT |

Full verification notes on NVIDIA DLSS 5 SDK availability, Cosmos-Transfer2.5-2B official VRAM and OS limits, and Octane AOV channel IDs live in [`docs/backends.md`](docs/backends.md).

---

## Artist presets

No prompt engineering required. Pick a preset or override `--strength`, `--structure`, `--tone`, and `--prompt` directly.

| Preset | Strength | Structure | Tone | Best for |
|---|---|---|---|---|
| `auto` | 0.45 | 0.86 | 0.56 | Balanced 35mm photographic finish for general scenes |
| `subtle` | 0.30 | 0.92 | 0.45 | Tight hero polish on already detailed finals |
| `noir` | 0.44 | 0.84 | 0.56 | Rainy night streets, neon, wet asphalt, tungsten mist |
| `archviz` | 0.50 | 0.86 | 0.58 | Interiors, limewash, board-formed concrete, timber, daylight |
| `product` | 0.42 | 0.90 | 0.54 | Macro studio metals, glass, hard-surface industrial design |
| `nature` | 0.56 | 0.80 | 0.62 | Foliage, soil, stone, outdoor sunlight |

---

## Commands

```bash
# List backends and artist presets
realpass backends
realpass presets

# Guided weight download (shows sizes, repos, and licenses before downloading)
realpass download controlnet

# Inspect EXR channels, Cryptomatte objects, depth range, and camera.json
realpass inspect rainstreet_aovs_0078.exr

# Generate a 2x3 diagnostic AOV contact sheet
realpass sheet rainstreet_aovs_0078.exr -o aovs_sheet.png

# Enhance one frame with Cryptomatte signage lock + comparison + interactive slider
realpass run rainstreet_aovs_0078.exr \
  --backend controlnet --preset noir \
  --protect marquee \
  --compare-out compare.png \
  --slider-out slider.html

# Plug-and-play live watcher beside Cinema 4D Picture Viewer
realpass watch ./realpass_renders --backend controlnet --preset archviz --offload

# Batch enhance an entire folder or turntable sequence in one GPU session
realpass batch ./renders --backend controlnet --preset product

# Export a ready-to-run NVIDIA Cosmos Transfer2.5 single-frame JSON spec for a Linux 80 GB host
realpass run rainstreet_aovs_0078.exr --backend cosmos --export-spec ./cosmos_job

# Compare any two frames (side-by-side PNG, 50/50 split PNG, and self-contained HTML slider)
realpass compare raw.png enhanced.png -o ./out --mode split
```

---

## FAQ

**Is this DLSS 5?**
Not yet. It is a DLSS 5-shaped slot (`structure`, `tone`, motion vectors, semantic and developer masks). NVIDIA confirmed in November 2026 that the DLSS 5 SDK is partner-only with no public preview. Request official access at https://developer.nvidia.com/rtx/dlss/notify-me.

**Why not ship community DLSS 5 DLL wrappers?**
Community wrappers such as OptiScaler leaks repackage unofficial proprietary binaries with invalid licensing. `realpass` never loads, links, or downloads leaked DLLs.

**Why not run NVIDIA Cosmos-Transfer2.5-2B directly on a 16 GB Windows laptop?**
Verified against `nvidia-cosmos/cosmos-transfer2.5`: official single-GPU inference requires 65.4 GB VRAM and Linux x86-64 (`transformer-engine`, `megatron-core`, `flash-attn`), plus gated Hugging Face weights. `realpass` keeps `cosmos` as Slot B with a single-frame spec exporter for Linux workstations, while `controlnet` runs natively today on 16 GB Windows and Linux GPUs in 11.9 GB VRAM.

**Does `realpass` modify my Cinema 4D scene?**
The optional Cinema 4D plugin only configures Octane EXR AOV output settings and writes a `camera.json` sidecar without overwriting your `.c4d` file. The CLI itself is strictly read-only on your renders.

---

## License

Code in this repository is licensed under the [MIT License](LICENSE). Model weights belong to their respective publishers under their own licenses and are never redistributed here.
