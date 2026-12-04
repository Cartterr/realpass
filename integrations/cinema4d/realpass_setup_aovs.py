"""One-click Cinema 4D Script Manager tool: configure Octane 32-bit multilayer EXR AOVs for realpass.

Install:
  Copy into Cinema 4D's User Scripts folder:
    Windows: %APPDATA%/Maxon/Maxon Cinema 4D 2027_.../library/scripts/realpass_setup_aovs.py
    macOS:   ~/Library/Preferences/Maxon/Maxon Cinema 4D 2027_.../library/scripts/realpass_setup_aovs.py
  Then run from Cinema 4D: Extensions -> User Scripts -> realpass_setup_aovs.

What it does (non-destructive; does not overwrite your .c4d file):
  1. Switches Octane Render AOV output to 32-bit float multilayer EXR (ZIP, Linear sRGB, Denoised Beauty).
  2. Adds all missing realpass AOVs: Z-depth (255), Shading Normal (236), Denoise Albedo (440),
     Diffuse Filter (192), Motion Vector (211), Material ID (210), Cryptomatte Object Name (185).
  3. Exports camera.json (focal length, FOV, near/far clip, world/prev/next matrices) beside the render path.
"""

import json
import math
import os

import c4d

OCT_VP = 1029525
OCT_CAM_TAG = 1029524

REQUIRED_AOVS = (
    (255, "Z-depth"),
    (236, "Normal (shading)"),
    (440, "Denoise albedo"),
    (192, "Diffuse filter (info)"),
    (211, "Motion vector"),
    (210, "Material ID"),
    (185, "Cryptomatte"),
)


def _mat_to_4x4(mg):
    v1, v2, v3, off = mg.v1, mg.v2, mg.v3, mg.off
    return [
        [float(v1.x), float(v2.x), float(v3.x), float(off.x)],
        [float(v1.y), float(v2.y), float(v3.y), float(off.y)],
        [float(v1.z), float(v2.z), float(v3.z), float(off.z)],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _find_or_create_octane_vp(rd):
    rd[c4d.RDATA_RENDERENGINE] = OCT_VP
    vp = rd.GetFirstVideoPost()
    while vp and vp.GetType() != OCT_VP:
        vp = vp.GetNext()
    if vp is None:
        vp = c4d.documents.BaseVideoPost(OCT_VP)
        rd.InsertVideoPost(vp)
    return vp


def configure_active_document(doc, output_dir=None, write_camera_json=True):
    """Configure Octane AOVs on `doc` and optionally export camera.json. Returns a summary dict."""
    if doc is None:
        raise RuntimeError("No active Cinema 4D document.")

    rd = doc.GetActiveRenderData()
    vp = _find_or_create_octane_vp(rd)

    # Determine output folder from explicit argument, existing RDATA_PATH, or scene directory
    if output_dir is None:
        existing = rd[c4d.RDATA_PATH] or ""
        if existing:
            output_dir = os.path.dirname(existing)
        elif doc.GetDocumentPath():
            output_dir = os.path.join(doc.GetDocumentPath(), "realpass_renders")
        else:
            output_dir = os.path.join(os.path.expanduser("~"), "realpass_renders")
    os.makedirs(output_dir, exist_ok=True)

    stem = os.path.splitext(doc.GetDocumentName() or "scene")[0]
    if not rd[c4d.RDATA_PATH]:
        rd[c4d.RDATA_SAVEIMAGE] = True
        rd[c4d.RDATA_FORMAT] = c4d.FILTER_PNG
        rd[c4d.RDATA_FORMATDEPTH] = c4d.RDATA_FORMATDEPTH_16
        rd[c4d.RDATA_PATH] = os.path.join(output_dir, f"{stem}_beauty")
    rd[c4d.RDATA_MULTIPASS_ENABLE] = True

    # HDR Linear 32-bit multilayer EXR AOV output
    vp[1005] = True      # Override render settings for final renders
    vp[1010] = 1         # HDR Float 32-bit buffer
    vp[1028] = 1         # Linear sRGB
    vp[1036] = True      # Use Denoised Beauty Pass
    vp[3280] = True      # Enable Octane Render AOV file output
    vp[3281] = os.path.join(output_dir, f"{stem}_aovs_")
    vp[3283] = True      # Multilayer EXR
    vp[3284] = 8         # Octane EXR format
    vp[3285] = 2         # 32-bit float
    vp[3286] = False     # Single folder
    vp[3288] = 3         # ZIP compression
    vp[3289] = True      # Show Passes
    vp[3291] = True      # Save Beauty into EXR
    vp[3702] = False     # Raw off
    vp[3705] = 128       # Max Info Samples

    existing_ids = set()
    for idx in range(vp[3700] or 0):
        node = vp[3740 + idx]
        if node is not None:
            existing_ids.add(int(node[995]))

    added = []
    for aov_id, label in REQUIRED_AOVS:
        if aov_id not in existing_ids:
            vp.SetParameter(c4d.DescID(9000057), aov_id, c4d.DESCFLAGS_SET_NONE)
            added.append(label)

    # Ensure Cryptomatte uses Object node name (4)
    final_aovs = []
    for idx in range(vp[3700] or 0):
        node = vp[3740 + idx]
        if node is not None:
            if int(node[995]) == 185 and not node[1821]:
                node[1821] = 4
            final_aovs.append({"slot": idx, "id": int(node[995]), "name": node.GetName()})

    # Export active camera intrinsics + world matrix sidecar
    cam_path = None
    cam = doc.GetRenderBaseDraw().GetSceneCamera(doc) or doc.GetActiveBaseDraw().GetSceneCamera(doc)
    if write_camera_json and cam is not None:
        w = int(rd[c4d.RDATA_XRES])
        h = int(rd[c4d.RDATA_YRES])
        fps = doc.GetFps()
        cur_time = doc.GetTime()
        frame_idx = cur_time.GetFrame(fps)
        focal_mm = float(cam[c4d.CAMERA_FOCUS] or 36.0)
        sensor_w_mm = float(cam[c4d.CAMERAOBJECT_APERTURE] or 36.0)
        aspect = float(w) / max(float(h), 1.0)
        ctag = cam.GetTag(OCT_CAM_TAG)
        meta = {
            "scene": os.path.join(doc.GetDocumentPath(), doc.GetDocumentName()),
            "camera_name": cam.GetName(),
            "frame": frame_idx,
            "fps": fps,
            "width": w,
            "height": h,
            "film_aspect": aspect,
            "focal_length_mm": focal_mm,
            "sensor_width_mm": sensor_w_mm,
            "fov_h_deg": 2.0 * math.degrees(math.atan(sensor_w_mm / (2.0 * focal_mm))),
            "fov_v_deg": 2.0 * math.degrees(math.atan((sensor_w_mm / aspect) / (2.0 * focal_mm))),
            "near_clip_cm": float(ctag[1420]) if ctag and ctag[1420] is not None else 0.0,
            "far_clip_cm": float(ctag[1473]) if ctag and ctag[1473] is not None else 1e10,
            "z_depth_max_m": float(vp[3352] or 5.0),
            "units": "cm",
            "matrix_world": _mat_to_4x4(cam.GetMg()),
            "aovs": final_aovs,
        }
        cam_path = os.path.join(output_dir, "camera.json")
        with open(cam_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    c4d.EventAdd()
    return {
        "output_dir": output_dir,
        "exr_prefix": vp[3281],
        "aovs_total": len(final_aovs),
        "aovs_added": added,
        "camera_json": cam_path,
    }


def main():
    doc = c4d.documents.GetActiveDocument()
    res = configure_active_document(doc)
    msg = (
        f"realpass Octane AOVs ready ({res['aovs_total']} AOVs active).\n"
        f"Output folder: {res['output_dir']}\n\n"
        f"Run in terminal for live auto-enhancement:\n"
        f"  realpass watch \"{res['output_dir']}\" --backend controlnet --preset auto\n\n"
        f"Then render to Picture Viewer (Shift+R)."
    )
    print(msg)
    if hasattr(c4d, "gui") and c4d.threading.GeIsMainThread():
        c4d.gui.MessageDialog(msg)


if __name__ == "__main__":
    main()
