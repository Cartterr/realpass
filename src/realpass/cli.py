"""Command-line interface for realpass."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import sys
import time

from PIL import Image

from realpass.backends import BackendUnavailableError, get_backend, list_backends
from realpass.compare import make_aov_sheet, make_side_by_side, make_slider_html
from realpass.frame import load_frame
from realpass.metrics import compute_metrics
from realpass.normalize import beauty_to_display, normalize_depth, to_uint8
from realpass.presets import PRESETS, get_preset


def _find_matching_beauty_png(exr_path: Path) -> Path | None:
    """Pair an Octane `*_aovs_0078.exr` export with its sibling `*_beauty0078.png` when present."""
    stem = exr_path.stem
    m = re.search(r"(\d{3,5})$", stem)
    frame_digits = m.group(1) if m else ""
    candidates = sorted(exr_path.parent.glob("*beauty*.png"))
    if frame_digits:
        for cand in candidates:
            if frame_digits in cand.stem:
                return cand
    if len(candidates) == 1:
        return candidates[0]
    return None


def _resolve_params(args: argparse.Namespace) -> dict:
    preset = get_preset(args.preset) if getattr(args, "preset", None) else None
    strength = args.strength if args.strength is not None else (preset.strength if preset else 0.45)
    structure = args.structure if args.structure is not None else (preset.structure if preset else 0.86)
    tone = args.tone if args.tone is not None else (preset.tone if preset else 0.56)
    prompt = args.prompt if args.prompt is not None else (preset.prompt if preset else None)
    steps = getattr(args, "steps", None) or (preset.steps if preset else 28)
    neg = preset.negative_prompt if preset else None
    return {
        "strength": strength,
        "structure": structure,
        "tone": tone,
        "prompt": prompt,
        "negative_prompt": neg,
        "steps": steps,
    }


def _process_one_frame(
    exr_path: Path,
    args: argparse.Namespace,
    out_path: Path,
    compare_out: Path | None,
    slider_out: Path | None,
    meta_json: Path | None,
    beauty_png: Path | None = None,
) -> dict:
    params = _resolve_params(args)
    frame = load_frame(exr_path, camera_json=getattr(args, "camera", None), beauty_png=beauty_png)
    backend = get_backend(args.backend)

    protect_mask = None
    if getattr(args, "protect", None):
        pats = [p.strip() for p in args.protect.split(",") if p.strip()]
        protect_mask = frame.cryptomatte_mask(pats)

    extra_kwargs: dict = {"steps": params["steps"]}
    if params["negative_prompt"]:
        extra_kwargs["negative_prompt"] = params["negative_prompt"]
    for attr, key in (
        ("model", "model"),
        ("controlnet", "controlnet"),
        ("weights_dir", "weights_dir"),
        ("max_side", "max_side"),
        ("export_spec", "export_spec_dir"),
    ):
        val = getattr(args, attr, None)
        if val:
            extra_kwargs[key] = val
    if getattr(args, "local_only", False):
        extra_kwargs["local_only"] = True
    if getattr(args, "offload", False):
        extra_kwargs["offload"] = True

    result = backend.enhance(
        frame,
        strength=params["strength"],
        structure=params["structure"],
        tone=params["tone"],
        tonemap=args.tonemap,
        exposure=args.exposure,
        prompt=params["prompt"],
        protect_mask=protect_mask,
        seed=args.seed,
        **extra_kwargs,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(to_uint8(result.image), mode="RGB").save(out_path)

    base_disp = beauty_to_display(frame, tonemap=args.tonemap, exposure=args.exposure)
    depth_norm = normalize_depth(frame.depth) if frame.depth is not None else None
    metrics = compute_metrics(base_disp, result.image, depth_norm=depth_norm)

    summary = {
        "input": str(exr_path),
        "output": str(out_path),
        "backend": result.backend,
        "resolution": f"{frame.width}x{frame.height}",
        "elapsed_s": round(result.elapsed_s, 3),
        "peak_vram_mb": result.peak_vram_mb,
        "metrics": metrics,
        "metadata": result.metadata,
    }
    if meta_json:
        meta_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    vram_str = f", {result.peak_vram_mb / 1024:.1f} GB VRAM" if result.peak_vram_mb else ""
    footer = (
        f"{frame.width}x{frame.height} | backend={result.backend} | {result.elapsed_s:.2f}s{vram_str} "
        f"| edge-SSIM={metrics['edge_ssim']:.3f} | structure={params['structure']:.2f} tone={params['tone']:.2f}"
    )

    if compare_out:
        comp = make_side_by_side(
            base_disp,
            result.image,
            left_label="Octane raw",
            right_label=f"realpass ({result.backend})",
            footer=footer,
            mode=getattr(args, "compare_mode", "side"),
        )
        compare_out.parent.mkdir(parents=True, exist_ok=True)
        comp.save(compare_out)
        summary["compare_png"] = str(compare_out)

    if slider_out:
        subtitle = footer.replace(" | ", " · ")
        make_slider_html(
            base_disp,
            result.image,
            slider_out,
            title=f"realpass · {exr_path.stem}",
            left_label="Octane raw",
            right_label=f"realpass ({result.backend})",
            subtitle=subtitle,
        )
        summary["slider_html"] = str(slider_out)

    return summary


def _cmd_backends(_args: argparse.Namespace) -> int:
    print(f"{'NAME':<12} {'SLOT':<7} {'STATUS':<24} {'LICENSE':<36} SUMMARY")
    print("-" * 116)
    for info in list_backends():
        print(f"{info.name:<12} {info.slot:<7} {info.status:<24} {info.license:<36} {info.summary}")
    return 0


def _cmd_presets(_args: argparse.Namespace) -> int:
    print(f"{'PRESET':<10} {'STRENGTH':<9} {'STRUCTURE':<10} {'TONE':<6} {'STEPS':<6} SUMMARY")
    print("-" * 96)
    for p in PRESETS.values():
        print(f"{p.name:<10} {p.strength:<9.2f} {p.structure:<10.2f} {p.tone:<6.2f} {p.steps:<6d} {p.summary}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    frame = load_frame(args.input, camera_json=args.camera)
    report = {
        "source": str(frame.source_path),
        "resolution": f"{frame.width}x{frame.height}",
        "is_linear": frame.is_linear,
        "passes": frame.available_passes(),
        "channel_map": frame.channel_map,
        "extra_passes": sorted(frame.extras.keys()),
        "cryptomatte_objects": sorted(frame.crypto_manifest.keys()),
        "has_camera": bool(frame.camera),
    }
    if frame.depth is not None:
        d = frame.depth[frame.depth > 1e-6]
        if d.size:
            report["depth_range"] = [round(float(d.min()), 4), round(float(d.max()), 4)]
    if frame.motion is not None:
        report["motion_abs_max"] = round(float(abs(frame.motion).max()), 6)
    print(json.dumps(report, indent=2))
    return 0


def _cmd_sheet(args: argparse.Namespace) -> int:
    frame = load_frame(args.input, camera_json=args.camera)
    out = Path(args.output) if args.output else Path(args.input).with_name(Path(args.input).stem + "_aovs_sheet.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet = make_aov_sheet(frame, tonemap=args.tonemap, tile_width=args.tile_width)
    sheet.save(out)
    print(out)
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    out_path = Path(args.output) if args.output else in_path.with_name(f"{in_path.stem}_{args.backend}.png")
    beauty_png = Path(args.beauty_png) if args.beauty_png else (_find_matching_beauty_png(in_path) if args.auto_beauty else None)
    try:
        summary = _process_one_frame(
            in_path,
            args,
            out_path=out_path,
            compare_out=Path(args.compare_out) if args.compare_out else None,
            slider_out=Path(args.slider_out) if args.slider_out else None,
            meta_json=Path(args.meta_json) if args.meta_json else None,
            beauty_png=beauty_png,
        )
    except BackendUnavailableError as exc:
        print(f"realpass [{args.backend}]: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    src = Path(args.folder)
    if not src.is_dir():
        print(f"Folder not found: {src}", file=sys.stderr)
        return 1
    out_dir = Path(args.out_dir) if args.out_dir else src / "realpass_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    exrs = sorted(src.glob(args.pattern))
    if not exrs:
        print(f"No files matching {args.pattern!r} in {src}", file=sys.stderr)
        return 1
    results = []
    for exr in exrs:
        stem = exr.stem
        beauty_png = _find_matching_beauty_png(exr) if args.auto_beauty else None
        try:
            res = _process_one_frame(
                exr,
                args,
                out_path=out_dir / f"{stem}_realpass.png",
                compare_out=(out_dir / f"{stem}_compare.png") if args.compare else None,
                slider_out=(out_dir / f"{stem}_slider.html") if args.slider else None,
                meta_json=out_dir / f"{stem}_meta.json",
                beauty_png=beauty_png,
            )
            results.append(res)
            print(f"[realpass] {exr.name} -> {res['elapsed_s']:.2f}s | edge-SSIM={res['metrics']['edge_ssim']:.3f}", flush=True)
        except BackendUnavailableError as exc:
            print(f"realpass [{args.backend}]: {exc}", file=sys.stderr)
            return 2
    print(f"Batch complete: {len(results)} frame(s) -> {out_dir}")
    return 0


def _wait_stable(path: Path, wait_s: float = 2.0) -> bool:
    try:
        s1 = path.stat().st_size
        if s1 < 64_000:
            return False
        time.sleep(wait_s)
        return path.exists() and path.stat().st_size == s1
    except OSError:
        return False


def _cmd_watch(args: argparse.Namespace) -> int:
    folder = Path(args.folder)
    folder.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir) if args.out_dir else folder / "realpass_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    seen: set[Path] = set()
    if not args.existing:
        seen.update(folder.glob(args.pattern))

    print(
        f"[realpass watch] folder={folder} pattern={args.pattern} backend={args.backend} "
        f"preset={args.preset or 'auto'} -> {out_dir} (Ctrl+C to stop)",
        flush=True,
    )
    try:
        while True:
            for exr in sorted(folder.glob(args.pattern)):
                if exr in seen:
                    continue
                if not _wait_stable(exr, wait_s=args.settle):
                    continue
                seen.add(exr)
                stem = exr.stem
                beauty_png = _find_matching_beauty_png(exr) if args.auto_beauty else None
                print(f"[realpass watch] detected {exr.name} (beauty_png={beauty_png.name if beauty_png else 'EXR'})", flush=True)
                try:
                    res = _process_one_frame(
                        exr,
                        args,
                        out_path=out_dir / f"{stem}_realpass.png",
                        compare_out=(out_dir / f"{stem}_compare.png") if args.compare else None,
                        slider_out=(out_dir / f"{stem}_slider.html") if args.slider else None,
                        meta_json=out_dir / f"{stem}_meta.json",
                        beauty_png=beauty_png,
                    )
                    print(
                        f"[realpass watch] done {exr.name} in {res['elapsed_s']:.2f}s -> {res['output']}",
                        flush=True,
                    )
                except BackendUnavailableError as exc:
                    print(f"realpass [{args.backend}]: {exc}", file=sys.stderr)
                    return 2
                except Exception as exc:
                    print(f"[realpass watch] error on {exr.name}: {exc}", file=sys.stderr)
            time.sleep(args.poll)
    except KeyboardInterrupt:
        print("\n[realpass watch] stopped.")
        return 0


def _cmd_download(args: argparse.Namespace) -> int:
    if args.backend != "controlnet":
        print(
            "Only `controlnet` weights are auto-downloadable (ungated).\n"
            "For `cosmos`, accept NVIDIA Open Model License on Hugging Face (nvidia/Cosmos-Transfer2.5-2B) "
            "and follow https://github.com/nvidia-cosmos/cosmos-transfer2.5.",
            file=sys.stderr,
        )
        return 2

    target_root = Path(args.weights_dir) if args.weights_dir else (Path(__file__).resolve().parents[2] / "weights")
    base_repo = "stabilityai/stable-diffusion-xl-base-1.0" if args.base == "sdxl" else "SG161222/RealVisXL_V5.0"
    base_dir = target_root / ("sdxl_base_10" if args.base == "sdxl" else "realvisxl_v50")
    cn_dir = target_root / "controlnet_union_sdxl_promax"

    print("realpass download plan:")
    print(f"  1. {base_repo} (fp16 safetensors, ~6.94 GB, CreativeML Open RAIL++-M, ungated)")
    print("  2. xinsir/controlnet-union-sdxl-1.0 ProMax (~2.51 GB, Apache-2.0, ungated)")
    print(f"  Destination: {target_root} (~9.45 GB total)")
    if not args.yes:
        reply = input("Proceed with download? [y/N]: ").strip().lower()
        if reply not in ("y", "yes"):
            print("Cancelled.")
            return 0

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("Install huggingface-hub first: pip install huggingface-hub", file=sys.stderr)
        return 1

    target_root.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=base_repo,
        local_dir=str(base_dir),
        allow_patterns=[
            "model_index.json",
            "scheduler/*",
            "tokenizer/*",
            "tokenizer_2/*",
            "text_encoder/config.json",
            "text_encoder/model.fp16.safetensors",
            "text_encoder_2/config.json",
            "text_encoder_2/model.fp16.safetensors",
            "unet/config.json",
            "unet/diffusion_pytorch_model.fp16.safetensors",
            "vae/config.json",
            "vae/diffusion_pytorch_model.fp16.safetensors",
        ],
    )
    snapshot_download(
        repo_id="xinsir/controlnet-union-sdxl-1.0",
        local_dir=str(cn_dir),
        allow_patterns=["config_promax.json", "diffusion_pytorch_model_promax.safetensors", "README.md"],
    )
    if (cn_dir / "config_promax.json").is_file() and not (cn_dir / "config.json").exists():
        shutil.copy2(cn_dir / "config_promax.json", cn_dir / "config.json")
    w_src = cn_dir / "diffusion_pytorch_model_promax.safetensors"
    w_dst = cn_dir / "diffusion_pytorch_model.safetensors"
    if w_src.is_file() and not w_dst.exists():
        try:
            w_dst.hardlink_to(w_src)
        except OSError:
            shutil.copy2(w_src, w_dst)
    print(f"Weights ready under {target_root}")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    fa = load_frame(args.before)
    fb = load_frame(args.after)
    img_a = beauty_to_display(fa, tonemap=args.tonemap)
    img_b = beauty_to_display(fb, tonemap=args.tonemap)
    depth_norm = normalize_depth(fa.depth) if fa.depth is not None else None
    metrics = compute_metrics(img_a, img_b, depth_norm=depth_norm)

    footer = args.caption or (
        f"{fa.width}x{fa.height} | SSIM={metrics['ssim']:.3f} | edge-SSIM={metrics['edge_ssim']:.3f} "
        f"| PSNR={metrics['psnr_db']:.1f} dB"
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.name or Path(args.after).stem

    png_path = out_dir / f"{stem}_compare.png"
    comp = make_side_by_side(
        img_a,
        img_b,
        left_label=args.left_label,
        right_label=args.right_label,
        footer=footer,
        mode=args.mode,
    )
    comp.save(png_path)

    html_path = out_dir / f"{stem}_slider.html"
    make_slider_html(
        img_a,
        img_b,
        html_path,
        title=args.title or f"realpass · {stem}",
        left_label=args.left_label,
        right_label=args.right_label,
        subtitle=footer,
    )

    print(json.dumps({"compare_png": str(png_path), "slider_html": str(html_path), "metrics": metrics}, indent=2))
    return 0


def _add_enhance_flags(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--backend", default="controlnet", choices=("passthrough", "baseline", "denoise", "dlss5", "cosmos", "controlnet"))
    sp.add_argument("--preset", default="auto", choices=tuple(PRESETS.keys()), help="Artist preset (sets strength/structure/tone/prompt)")
    sp.add_argument("--strength", type=float, default=None, help="Override blend/denoise strength [0..1]")
    sp.add_argument("--structure", type=float, default=None, help="Override Structure Intensity [0..1] (geometry adherence)")
    sp.add_argument("--tone", type=float, default=None, help="Override Tone Intensity [0..1] (photographic lighting shift)")
    sp.add_argument("--tonemap", default="aces", choices=("aces", "shoulder", "reinhard", "clamp"))
    sp.add_argument("--exposure", type=float, default=0.0, help="Exposure offset in stops")
    sp.add_argument("--prompt", default=None, help="Override preset scene prompt")
    sp.add_argument("--protect", help="Comma-separated Cryptomatte object name substrings to preserve verbatim")
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--model", help="Override base model repo/path")
    sp.add_argument("--controlnet", help="Override ControlNet repo/path")
    sp.add_argument("--weights-dir", help="Local directory for model cache")
    sp.add_argument("--steps", type=int, default=None, help="Override diffusion steps")
    sp.add_argument("--max-side", type=int, default=1536, help="Max inference side length")
    sp.add_argument("--local-only", action="store_true", help="Refuse network downloads when loading weights")
    sp.add_argument("--offload", action="store_true", help="Force CPU offload (use when Cinema 4D stays open on a 16 GB GPU)")
    sp.add_argument("--auto-beauty", action="store_true", default=True, help="Auto-pair sibling *_beauty*.png with EXR AOVs")
    sp.add_argument("--no-auto-beauty", dest="auto_beauty", action="store_false", help="Always tone-map EXR linear RGB directly")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="realpass",
        description="Plug-and-play AOV-guided neural finish pass for Octane / Cinema 4D renders.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("backends", help="List available backends and status").set_defaults(func=_cmd_backends)
    sub.add_parser("presets", help="List built-in artist presets").set_defaults(func=_cmd_presets)

    sp_i = sub.add_parser("inspect", help="Inspect multilayer EXR AOV channels and camera metadata")
    sp_i.add_argument("input", help="Multilayer EXR or image path")
    sp_i.add_argument("--camera", help="Optional camera.json sidecar path")
    sp_i.set_defaults(func=_cmd_inspect)

    sp_s = sub.add_parser("sheet", help="Generate a 2x3 diagnostic contact sheet of normalized AOVs")
    sp_s.add_argument("input", help="Multilayer EXR path")
    sp_s.add_argument("-o", "--output", help="Output PNG path")
    sp_s.add_argument("--camera", help="Optional camera.json sidecar path")
    sp_s.add_argument("--tonemap", default="aces", choices=("aces", "shoulder", "reinhard", "clamp"))
    sp_s.add_argument("--tile-width", type=int, default=640)
    sp_s.set_defaults(func=_cmd_sheet)

    sp_r = sub.add_parser("run", help="Enhance one rendered EXR or PNG frame")
    sp_r.add_argument("input", help="Multilayer EXR or display PNG path")
    sp_r.add_argument("-o", "--output", help="Output PNG path")
    sp_r.add_argument("--beauty-png", help="Explicit display-rendered Octane beauty PNG paired with EXR AOVs")
    sp_r.add_argument("--camera", help="Optional camera.json sidecar path")
    sp_r.add_argument("--export-spec", help="Export Cosmos Transfer2.5 single-frame JSON spec to directory")
    sp_r.add_argument("--compare-out", help="Also write side-by-side PNG comparison")
    sp_r.add_argument("--compare-mode", default="side", choices=("side", "split"))
    sp_r.add_argument("--slider-out", help="Also write self-contained interactive HTML slider")
    sp_r.add_argument("--meta-json", help="Write metrics & timing report JSON")
    _add_enhance_flags(sp_r)
    sp_r.set_defaults(func=_cmd_run)

    sp_w = sub.add_parser("watch", help="Watch a Cinema 4D / Octane render folder and auto-enhance new EXRs live")
    sp_w.add_argument("folder", help="Render folder to watch")
    sp_w.add_argument("-o", "--out-dir", help="Output folder (default: <folder>/realpass_out)")
    sp_w.add_argument("--pattern", default="*.exr", help="Filename glob to watch (default: *.exr)")
    sp_w.add_argument("--poll", type=float, default=1.5, help="Poll interval seconds")
    sp_w.add_argument("--settle", type=float, default=2.0, help="File size stability wait seconds")
    sp_w.add_argument("--existing", action="store_true", help="Also process EXR files already in the folder on startup")
    sp_w.add_argument("--compare", action="store_true", default=True, help="Generate side-by-side PNG for each frame")
    sp_w.add_argument("--slider", action="store_true", default=True, help="Generate interactive HTML slider for each frame")
    _add_enhance_flags(sp_w)
    sp_w.set_defaults(func=_cmd_watch)

    sp_bt = sub.add_parser("batch", help="Batch enhance all EXRs in a folder in one GPU session")
    sp_bt.add_argument("folder", help="Folder containing multilayer EXRs")
    sp_bt.add_argument("-o", "--out-dir", help="Output folder (default: <folder>/realpass_out)")
    sp_bt.add_argument("--pattern", default="*.exr", help="Filename glob (default: *.exr)")
    sp_bt.add_argument("--compare", action="store_true", default=True)
    sp_bt.add_argument("--slider", action="store_true", default=True)
    _add_enhance_flags(sp_bt)
    sp_bt.set_defaults(func=_cmd_batch)

    sp_dl = sub.add_parser("download", help="Guided downloader for approved open weights (with license & size prompt)")
    sp_dl.add_argument("backend", choices=("controlnet", "cosmos"))
    sp_dl.add_argument("--base", default="realvisxl", choices=("realvisxl", "sdxl"))
    sp_dl.add_argument("--weights-dir", help="Target directory (default: <repo>/weights)")
    sp_dl.add_argument("-y", "--yes", action="store_true", help="Skip confirmation prompt")
    sp_dl.set_defaults(func=_cmd_download)

    sp_c = sub.add_parser("compare", help="Generate side-by-side PNG and interactive HTML slider from two images")
    sp_c.add_argument("before", help="Raw render (EXR or PNG)")
    sp_c.add_argument("after", help="Enhanced image (PNG/JPG/EXR)")
    sp_c.add_argument("-o", "--out-dir", default=".", help="Output directory")
    sp_c.add_argument("--name", help="Output filename stem")
    sp_c.add_argument("--mode", default="side", choices=("side", "split"))
    sp_c.add_argument("--left-label", default="Octane raw")
    sp_c.add_argument("--right-label", default="realpass")
    sp_c.add_argument("--title", help="HTML page title")
    sp_c.add_argument("--caption", help="Custom footer/method line")
    sp_c.add_argument("--tonemap", default="aces", choices=("aces", "shoulder", "reinhard", "clamp"))
    sp_c.set_defaults(func=_cmd_compare)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
