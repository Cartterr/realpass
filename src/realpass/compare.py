"""Side-by-side PNG, split-wipe PNG, AOV contact sheet, and interactive HTML slider."""

from __future__ import annotations

import base64
import html
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from realpass.frame import AovFrame
from realpass.normalize import (
    beauty_to_display,
    extract_edges,
    normalize_albedo,
    normalize_depth,
    normalize_normal,
    to_uint8,
    visualize_material_id,
    visualize_motion,
)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "C:/Windows/Fonts/consolab.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def _draw_pill(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, font: ImageFont.ImageFont) -> None:
    x, y = xy
    bbox = draw.textbbox((x, y), text, font=font)
    pad_x, pad_y = 10, 6
    rect = (bbox[0] - pad_x, bbox[1] - pad_y, bbox[2] + pad_x, bbox[3] + pad_y)
    draw.rounded_rectangle(rect, radius=4, fill=(14, 16, 20, 215), outline=(65, 72, 86, 255), width=1)
    draw.text((x, y), text, font=font, fill=(238, 242, 246, 255))


def _ensure_pil(img: np.ndarray | Image.Image) -> Image.Image:
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    return Image.fromarray(to_uint8(img), mode="RGB")


def make_side_by_side(
    before: np.ndarray | Image.Image,
    after: np.ndarray | Image.Image,
    left_label: str = "Octane raw",
    right_label: str = "realpass",
    footer: str | None = None,
    mode: str = "side",
    gap: int = 8,
) -> Image.Image:
    """Build a labeled comparison image. mode='side' places full pairs side-by-side; mode='split' splits 50/50."""
    img_a = _ensure_pil(before)
    img_b = _ensure_pil(after)
    if img_b.size != img_a.size:
        img_b = img_b.resize(img_a.size, Image.Resampling.LANCZOS)
    w, h = img_a.size
    footer_h = max(34, h // 22) if footer else 0

    if mode == "split":
        canvas = Image.new("RGBA", (w, h + footer_h), (11, 12, 15, 255))
        half = w // 2
        canvas.paste(img_a.crop((0, 0, half, h)), (0, 0))
        canvas.paste(img_b.crop((half, 0, w, h)), (half, 0))
        draw = ImageDraw.Draw(canvas, "RGBA")
        draw.line([(half, 0), (half, h)], fill=(245, 158, 11, 255), width=3)
        font = _load_font(max(14, h // 42))
        _draw_pill(draw, (18, 18), left_label, font)
        rb = draw.textbbox((0, 0), right_label, font=font)
        _draw_pill(draw, (w - (rb[2] - rb[0]) - 28, 18), right_label, font)
    else:
        total_w = w * 2 + gap
        canvas = Image.new("RGBA", (total_w, h + footer_h), (11, 12, 15, 255))
        canvas.paste(img_a, (0, 0))
        canvas.paste(img_b, (w + gap, 0))
        draw = ImageDraw.Draw(canvas, "RGBA")
        font = _load_font(max(14, h // 42))
        _draw_pill(draw, (18, 18), left_label, font)
        _draw_pill(draw, (w + gap + 18, 18), right_label, font)

    if footer:
        draw = ImageDraw.Draw(canvas, "RGBA")
        ffont = _load_font(max(13, footer_h // 2))
        draw.text((16, h + max(6, (footer_h - max(13, footer_h // 2)) // 2)), footer, font=ffont, fill=(175, 184, 198, 255))

    return canvas.convert("RGB")


def make_aov_sheet(frame: AovFrame, tonemap: str = "aces", tile_width: int = 640) -> Image.Image:
    """Render a 2x3 diagnostic contact sheet of Beauty + normalized geometric/semantic AOVs."""
    beauty = beauty_to_display(frame, tonemap=tonemap)
    depth_norm = normalize_depth(frame.depth) if frame.depth is not None else None

    tiles: list[tuple[str, np.ndarray]] = [
        ("Beauty (" + frame.channel_map.get("beauty", "RGB") + ")", beauty),
        (
            "Z-depth" if depth_norm is not None else "Z-depth (missing)",
            np.repeat(depth_norm[..., None], 3, axis=-1) if depth_norm is not None else np.zeros_like(beauty),
        ),
        (
            "Normal (" + frame.channel_map.get("normal", "missing") + ")",
            normalize_normal(
                frame.normal, frame.camera.get("matrix_world") if isinstance(frame.camera, dict) else None
            )
            if frame.normal is not None
            else np.zeros_like(beauty),
        ),
        (
            "Albedo (" + frame.channel_map.get("albedo", "missing") + ")",
            normalize_albedo(frame.albedo, is_linear=frame.is_linear) if frame.albedo is not None else np.zeros_like(beauty),
        ),
        (
            "Motion vector" if frame.motion is not None else "Edges (derived)",
            visualize_motion(frame.motion)
            if frame.motion is not None and float(np.abs(frame.motion).max()) > 1e-6
            else np.repeat(extract_edges(beauty, depth_norm)[..., None], 3, axis=-1),
        ),
        (
            "Material ID" if frame.material_id is not None else "Structure edges",
            visualize_material_id(frame.material_id)
            if frame.material_id is not None
            else np.repeat(extract_edges(beauty, depth_norm)[..., None], 3, axis=-1),
        ),
    ]

    aspect = frame.height / max(frame.width, 1)
    tw = tile_width
    th = max(64, int(round(tw * aspect)))
    gap = 8
    cols, rows = 3, 2
    sheet = Image.new("RGBA", (cols * tw + (cols + 1) * gap, rows * th + (rows + 1) * gap), (11, 12, 15, 255))
    draw = ImageDraw.Draw(sheet, "RGBA")
    font = _load_font(15)

    for idx, (label, arr) in enumerate(tiles):
        r, c = divmod(idx, cols)
        x = gap + c * (tw + gap)
        y = gap + r * (th + gap)
        pil = _ensure_pil(arr).resize((tw, th), Image.Resampling.LANCZOS)
        sheet.paste(pil, (x, y))
        _draw_pill(draw, (x + 12, y + 12), label, font)

    return sheet.convert("RGB")


def _encode_data_uri(img: Image.Image, fmt: str = "JPEG", quality: int = 94) -> str:
    buf = io.BytesIO()
    if fmt.upper() == "PNG":
        img.save(buf, format="PNG")
        mime = "image/png"
    else:
        img.save(buf, format="JPEG", quality=quality, subsampling=0)
        mime = "image/jpeg"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def make_slider_html(
    before: np.ndarray | Image.Image,
    after: np.ndarray | Image.Image,
    out_path: Path,
    title: str = "realpass · before / after",
    left_label: str = "Octane raw",
    right_label: str = "realpass",
    subtitle: str = "",
    embed_png: bool = False,
) -> Path:
    """Write a self-contained single-file interactive before/after slider HTML page."""
    img_a = _ensure_pil(before)
    img_b = _ensure_pil(after)
    if img_b.size != img_a.size:
        img_b = img_b.resize(img_a.size, Image.Resampling.LANCZOS)
    fmt = "PNG" if embed_png else "JPEG"
    uri_a = _encode_data_uri(img_a, fmt=fmt)
    uri_b = _encode_data_uri(img_b, fmt=fmt)
    w, h = img_a.size

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title>
<style>
  :root {{
    --bg: #0b0c0f;
    --panel: #13161c;
    --border: #262b35;
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #f59e0b;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    display: flex;
    flex-direction: column;
    min-height: 100vh;
    padding: 20px;
    align-items: center;
  }}
  header {{
    width: min(100%, {w}px);
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 16px;
    margin-bottom: 12px;
    flex-wrap: wrap;
  }}
  h1 {{
    margin: 0;
    font-size: 16px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-weight: 600;
  }}
  .meta {{
    font-size: 13px;
    color: var(--muted);
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }}
  .stage {{
    position: relative;
    width: min(100%, {w}px);
    aspect-ratio: {w} / {h};
    overflow: hidden;
    border: 1px solid var(--border);
    border-radius: 8px;
    background: #000;
    user-select: none;
    touch-action: none;
    cursor: ew-resize;
  }}
  .stage img {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: contain;
    pointer-events: none;
  }}
  .after-clip {{
    position: absolute;
    inset: 0;
    clip-path: inset(0 0 0 50%);
  }}
  .divider {{
    position: absolute;
    top: 0;
    bottom: 0;
    left: 50%;
    width: 2px;
    background: var(--accent);
    transform: translateX(-1px);
    pointer-events: none;
  }}
  .knob {{
    position: absolute;
    top: 50%;
    left: 50%;
    width: 34px;
    height: 34px;
    border-radius: 999px;
    background: rgba(11, 12, 15, 0.9);
    border: 2px solid var(--accent);
    transform: translate(-50%, -50%);
    display: grid;
    place-items: center;
    color: var(--accent);
    font-size: 13px;
    font-weight: 700;
  }}
  .pill {{
    position: absolute;
    top: 14px;
    padding: 5px 10px;
    border-radius: 4px;
    background: rgba(14, 16, 20, 0.84);
    border: 1px solid rgba(80, 90, 108, 0.7);
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 12px;
    pointer-events: none;
  }}
  .pill.left {{ left: 14px; }}
  .pill.right {{ right: 14px; }}
  .controls {{
    width: min(100%, {w}px);
    margin-top: 12px;
    display: flex;
    align-items: center;
    gap: 12px;
    color: var(--muted);
    font-size: 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }}
  input[type=range] {{ flex: 1; accent-color: var(--accent); }}
  button {{
    background: var(--panel);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 5px 10px;
    cursor: pointer;
    font-family: inherit;
    font-size: 12px;
  }}
  button:hover {{ border-color: var(--accent); }}
</style>
</head>
<body>
<header>
  <h1>{html.escape(title)}</h1>
  <div class="meta">{html.escape(subtitle)}</div>
</header>
<div class="stage" id="stage" aria-label="Before and after comparison">
  <img src="{uri_a}" alt="{html.escape(left_label)}">
  <div class="after-clip" id="afterClip">
    <img src="{uri_b}" alt="{html.escape(right_label)}">
  </div>
  <div class="divider" id="divider"><div class="knob">&harr;</div></div>
  <div class="pill left">{html.escape(left_label)}</div>
  <div class="pill right">{html.escape(right_label)}</div>
</div>
<div class="controls">
  <span>Split</span>
  <input id="range" type="range" min="0" max="100" step="0.1" value="50">
  <span id="pct">50%</span>
  <button type="button" onclick="setSplit(0)">0%</button>
  <button type="button" onclick="setSplit(50)">50%</button>
  <button type="button" onclick="setSplit(100)">100%</button>
</div>
<script>
  const stage = document.getElementById('stage');
  const clip = document.getElementById('afterClip');
  const div = document.getElementById('divider');
  const range = document.getElementById('range');
  const pct = document.getElementById('pct');
  let dragging = false;
  function setSplit(v) {{
    const c = Math.max(0, Math.min(100, Number(v)));
    clip.style.clipPath = `inset(0 0 0 ${{c}}%)`;
    div.style.left = `${{c}}%`;
    range.value = c;
    pct.textContent = `${{Math.round(c)}}%`;
  }}
  function fromEvent(e) {{
    const rect = stage.getBoundingClientRect();
    const x = (e.touches ? e.touches[0].clientX : e.clientX) - rect.left;
    setSplit((x / rect.width) * 100);
  }}
  stage.addEventListener('pointerdown', e => {{ dragging = true; stage.setPointerCapture(e.pointerId); fromEvent(e); }});
  stage.addEventListener('pointermove', e => {{ if (dragging) fromEvent(e); }});
  stage.addEventListener('pointerup', () => {{ dragging = false; }});
  range.addEventListener('input', e => setSplit(e.target.value));
  window.addEventListener('keydown', e => {{
    if (e.key === 'ArrowLeft') setSplit(Number(range.value) - 2);
    if (e.key === 'ArrowRight') setSplit(Number(range.value) + 2);
  }});
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")
    return out_path
