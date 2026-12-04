"""realpass Cinema 4D Plugin (drop-in .pyp for Cinema 4D + OctaneRender 2026/2027).

Install:
  Copy the entire `realpass_c4d_plugin` folder into your Cinema 4D plugins directory:
    Windows: %APPDATA%/Maxon/Maxon Cinema 4D 2027_.../plugins/realpass_c4d_plugin/
    macOS:   ~/Library/Preferences/Maxon/Maxon Cinema 4D 2027_.../plugins/realpass_c4d_plugin/

Adds two native commands under Cinema 4D -> Extensions:
  1. realpass: Setup Octane AOVs           (one-click 32-bit multilayer EXR + camera.json setup)
  2. realpass: Setup & Render Current Frame (configures AOVs, exports camera.json, triggers Picture Viewer)

Pair with `realpass watch <render_folder> --backend controlnet` in a terminal for fully automatic
plug-and-play neural enhancement on every Picture Viewer render.
"""

import json
import math
import os

import c4d

# Plugin IDs (local prototype range; register official Maxon Plugin Café IDs before Store distribution)
PLUGIN_ID_SETUP = 1099401
PLUGIN_ID_RENDER = 1099402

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


def setup_realpass_aovs(doc):
    rd = doc.GetActiveRenderData()
    rd[c4d.RDATA_RENDERENGINE] = OCT_VP
    vp = rd.GetFirstVideoPost()
    while vp and vp.GetType() != OCT_VP:
        vp = vp.GetNext()
    if vp is None:
        vp = c4d.documents.BaseVideoPost(OCT_VP)
        rd.InsertVideoPost(vp)

    existing = rd[c4d.RDATA_PATH] or ""
    if existing:
        out_dir = os.path.dirname(existing)
    elif doc.GetDocumentPath():
        out_dir = os.path.join(doc.GetDocumentPath(), "realpass_renders")
    else:
        out_dir = os.path.join(os.path.expanduser("~"), "realpass_renders")
    os.makedirs(out_dir, exist_ok=True)

    stem = os.path.splitext(doc.GetDocumentName() or "scene")[0]
    if not existing:
        rd[c4d.RDATA_SAVEIMAGE] = True
        rd[c4d.RDATA_FORMAT] = c4d.FILTER_PNG
        rd[c4d.RDATA_FORMATDEPTH] = c4d.RDATA_FORMATDEPTH_16
        rd[c4d.RDATA_PATH] = os.path.join(out_dir, f"{stem}_beauty")
    rd[c4d.RDATA_MULTIPASS_ENABLE] = True

    vp[1005] = True
    vp[1010] = 1
    vp[1028] = 1
    vp[1036] = True
    vp[3280] = True
    vp[3281] = os.path.join(out_dir, f"{stem}_aovs_")
    vp[3283] = True
    vp[3284] = 8
    vp[3285] = 2
    vp[3286] = False
    vp[3288] = 3
    vp[3289] = True
    vp[3291] = True
    vp[3702] = False
    vp[3705] = 128

    have = set()
    for idx in range(vp[3700] or 0):
        node = vp[3740 + idx]
        if node is not None:
            have.add(int(node[995]))
    for aov_id, _ in REQUIRED_AOVS:
        if aov_id not in have:
            vp.SetParameter(c4d.DescID(9000057), aov_id, c4d.DESCFLAGS_SET_NONE)

    aovs = []
    for idx in range(vp[3700] or 0):
        node = vp[3740 + idx]
        if node is not None:
            if int(node[995]) == 185 and not node[1821]:
                node[1821] = 4
            aovs.append({"slot": idx, "id": int(node[995]), "name": node.GetName()})

    cam = doc.GetRenderBaseDraw().GetSceneCamera(doc) or doc.GetActiveBaseDraw().GetSceneCamera(doc)
    if cam is not None:
        w, h = int(rd[c4d.RDATA_XRES]), int(rd[c4d.RDATA_YRES])
        fps = doc.GetFps()
        focal = float(cam[c4d.CAMERA_FOCUS] or 36.0)
        sensor = float(cam[c4d.CAMERAOBJECT_APERTURE] or 36.0)
        aspect = float(w) / max(float(h), 1.0)
        ctag = cam.GetTag(OCT_CAM_TAG)
        meta = {
            "scene": os.path.join(doc.GetDocumentPath(), doc.GetDocumentName()),
            "camera_name": cam.GetName(),
            "frame": doc.GetTime().GetFrame(fps),
            "fps": fps,
            "width": w,
            "height": h,
            "film_aspect": aspect,
            "focal_length_mm": focal,
            "sensor_width_mm": sensor,
            "fov_h_deg": 2.0 * math.degrees(math.atan(sensor / (2.0 * focal))),
            "fov_v_deg": 2.0 * math.degrees(math.atan((sensor / aspect) / (2.0 * focal))),
            "near_clip_cm": float(ctag[1420]) if ctag and ctag[1420] is not None else 0.0,
            "far_clip_cm": float(ctag[1473]) if ctag and ctag[1473] is not None else 1e10,
            "z_depth_max_m": float(vp[3352] or 5.0),
            "units": "cm",
            "matrix_world": _mat_to_4x4(cam.GetMg()),
            "aovs": aovs,
        }
        with open(os.path.join(out_dir, "camera.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    c4d.EventAdd()
    return out_dir, len(aovs)


class RealpassSetupCommand(c4d.plugins.CommandData):
    def Execute(self, doc):
        out_dir, count = setup_realpass_aovs(doc)
        c4d.gui.MessageDialog(
            f"realpass configured {count} Octane AOVs.\n\n"
            f"Output folder:\n{out_dir}\n\n"
            f"Start live auto-enhancement in your terminal:\n"
            f'  realpass watch "{out_dir}" --backend controlnet --preset auto'
        )
        return True


class RealpassRenderCommand(c4d.plugins.CommandData):
    def Execute(self, doc):
        out_dir, count = setup_realpass_aovs(doc)
        print(f"[realpass] {count} Octane AOVs configured -> {out_dir}. Launching Picture Viewer...")
        c4d.CallCommand(12099)  # Render to Picture Viewer
        return True


if __name__ == "__main__":
    c4d.plugins.RegisterCommandPlugin(
        id=PLUGIN_ID_SETUP,
        str="realpass: Setup Octane AOVs",
        info=0,
        icon=None,
        help="Configure 32-bit multilayer EXR AOVs and export camera.json for realpass",
        dat=RealpassSetupCommand(),
    )
    c4d.plugins.RegisterCommandPlugin(
        id=PLUGIN_ID_RENDER,
        str="realpass: Setup & Render Frame",
        info=0,
        icon=None,
        help="Configure Octane AOVs, export camera.json, and render current frame to Picture Viewer",
        dat=RealpassRenderCommand(),
    )
