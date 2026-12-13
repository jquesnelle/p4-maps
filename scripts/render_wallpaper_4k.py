"""Render a 3840x2160 (4K) high-sample desktop wallpaper of the Act 5 Curved-America Finale hero shot.

Usage (runs standalone Python, invokes Blender 5.2+):
  python scripts/render_wallpaper_4k.py [--blender /path/to/blender] [--samples 256] [--output wallpaper/p4_maps_finale_4k_raw.png]
"""
import argparse
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))
import run_pipeline as RP

_BLENDER_RENDER_CODE = r"""
import os, pathlib, sys, time, bpy
argv = sys.argv[sys.argv.index("--") + 1:]
out_png = pathlib.Path(argv[0])
frame_num = int(argv[1])
samples = int(argv[2])
req_dev = argv[3].upper()

sc = bpy.context.scene
sc.render.engine = "CYCLES"
if req_dev == "CPU":
    sc.cycles.device = "CPU"
    backend = "CPU"
else:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    backend = "CPU"
    for cand in ([req_dev] if req_dev != "AUTO" else ["OPTIX", "CUDA", "HIP", "METAL"]):
        try:
            prefs.compute_device_type = cand
            prefs.get_devices()
            ok = False
            for d in prefs.devices:
                use = (d.type == cand)
                d.use = use
                if use:
                    ok = True
            if ok:
                sc.cycles.device = "GPU"
                backend = cand
                break
        except Exception:
            continue

sc.render.resolution_x = 3840
sc.render.resolution_y = 2160
sc.render.resolution_percentage = 100
sc.render.use_motion_blur = False
# Finale hold frame has tilt-shift blur_amp=0.0; bypass 1080p mask compositor for true native 4K output
sc.use_nodes = False
sc.cycles.samples = samples
sc.cycles.use_adaptive_sampling = True
sc.cycles.adaptive_threshold = 0.008
sc.cycles.use_denoising = True
sc.cycles.denoiser = "OPENIMAGEDENOISE"
if hasattr(sc.cycles, "denoising_use_gpu"):
    sc.cycles.denoising_use_gpu = (backend != "CPU")
if hasattr(sc.cycles, "denoising_input_passes"):
    sc.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"

sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGB"
sc.render.image_settings.color_depth = "16"
sc.render.image_settings.compression = 6

out_png.parent.mkdir(parents=True, exist_ok=True)
sc.frame_set(frame_num)
sc.render.filepath = str(out_png)
t0 = time.time()
print(f"[WALLPAPER 4K] backend={backend} 3840x2160 frame={frame_num} samples={samples}...", flush=True)
bpy.ops.render.render(write_still=True)
print(f"[WALLPAPER 4K] DONE -> {out_png} ({out_png.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s!", flush=True)
"""


def main():
    ap = argparse.ArgumentParser(description="Render 4K desktop wallpaper of the Act 5 Finale hero shot.")
    ap.add_argument("--blender", default=None, help="Path to Blender 5.2+ executable (or set BLENDER_BIN)")
    ap.add_argument("--device", default="AUTO", choices=("AUTO", "OPTIX", "CUDA", "HIP", "METAL", "CPU"))
    ap.add_argument("--samples", type=int, default=256, help="Cycles samples per pixel")
    ap.add_argument("--frame", type=int, default=2330, help="Act 5 local frame at 60fps (default: 2330 finale hold)")
    ap.add_argument("--output", default=str(ROOT / "wallpaper" / "p4_maps_finale_4k_raw.png"))
    args = ap.parse_args()

    env = os.environ.copy()
    env["P4_FPS"] = "60"
    blender = RP.find_blender(args.blender)

    if not (ROOT / "build" / "us_master_cache.npz").exists():
        RP.run_cmd([sys.executable, str(SCRIPTS_DIR / "us_master_map.py")], env, "1/3 Terrain & Biome Splat Bake")
    if not (ROOT / "build" / "p4_camera_4187.json").exists():
        RP.run_cmd([sys.executable, str(SCRIPTS_DIR / "p4_camera_choreo.py")], env, "2/3 Camera Choreography (60fps)")
    if not (ROOT / "build" / "act5_p4.blend").exists():
        RP.build_scenes(blender, ["act5"], env, build_workers=1)

    helper = ROOT / "build" / "_render_4k_still.py"
    helper.write_text(_BLENDER_RENDER_CODE, encoding="utf-8")
    try:
        RP.run_cmd([
            blender, "-b", str(ROOT / "build" / "act5_p4.blend"),
            "--python", str(helper), "--",
            str(pathlib.Path(args.output)), str(args.frame), str(args.samples), args.device,
        ], env, "3/3 Render 3840x2160 4K Hero Wallpaper")
    finally:
        if helper.exists():
            helper.unlink()


if __name__ == "__main__":
    main()
