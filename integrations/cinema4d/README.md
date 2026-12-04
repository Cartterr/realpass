# Cinema 4D + OctaneRender Integration

Drop-in scripts and plugin to wire `realpass` into any Cinema 4D 2026/2027 + OctaneRender scene in under 60 seconds.

## Option 1 · Cinema 4D Plugin (recommended)

Copy `realpass_c4d_plugin/` into your Cinema 4D `plugins/` directory:

- **Windows:** `%APPDATA%\Maxon\Maxon Cinema 4D 2027_...\plugins\realpass_c4d_plugin\`
- **macOS:** `~/Library/Preferences/Maxon/Maxon Cinema 4D 2027_.../plugins/realpass_c4d_plugin/`

Restart Cinema 4D. Under **Extensions**, you get two commands:

1. **realpass: Setup Octane AOVs** — enables 32-bit float multilayer EXR output, attaches Z-depth, Shading Normal, Denoise Albedo, Diffuse Filter, Motion Vector, Material ID, and Cryptomatte (Object node name), and writes `camera.json`.
2. **realpass: Setup & Render Frame** — runs setup and launches Render to Picture Viewer immediately.

## Option 2 · Single Script (no restart required)

Run `realpass_setup_aovs.py` once via **Extensions -> User Scripts -> Run Script...**.

## Live Auto-Enhancement Workflow (`realpass watch`)

Open a terminal beside Cinema 4D and start the render folder watcher:

```bash
realpass watch ./realpass_renders --backend controlnet --preset archviz
```

Hit **Render to Picture Viewer (`Shift+R`)** inside Cinema 4D. Every time Octane finishes writing an `*_aovs_*.exr`, `realpass` automatically runs the neural pass and writes:

- `<frame>_realpass.png` — enhanced output
- `<frame>_compare.png` — side-by-side Octane raw | realpass
- `<frame>_slider.html` — interactive browser wipe slider

> **16 GB GPU tip:** If Cinema 4D + Octane holds more than 6 GB of VRAM while idle, pass `--offload` or run `realpass batch ./realpass_renders` after finishing a render batch so PyTorch gets full VRAM bandwidth.
