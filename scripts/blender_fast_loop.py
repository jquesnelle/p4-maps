"""Persistent-VRAM, GPU-OIDN-denoised Cycles frame loop inside a single Blender process.

Usage:
  blender -b scene.blend --python scripts/blender_fast_loop.py -- <out_dir> <worker_id> <num_workers> <f_start> <f_end> [device]

Supported device values: AUTO (default: OPTIX -> CUDA -> HIP -> METAL -> CPU), OPTIX, CUDA, HIP, METAL, CPU.
"""
import os
import pathlib
import sys
import time
import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
out_dir = pathlib.Path(argv[0])
worker_id = int(argv[1])
num_workers = int(argv[2])
f_start = int(argv[3])
f_end = int(argv[4])
req_device = (argv[5] if len(argv) > 5 else os.environ.get("P4_DEVICE", "AUTO")).upper()

out_dir.mkdir(parents=True, exist_ok=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"


def _configure_device(requested: str):
    if requested == "CPU":
        scene.cycles.device = "CPU"
        return "CPU", ["CPU"]
    prefs = bpy.context.preferences.addons["cycles"].preferences
    candidates = [requested] if requested != "AUTO" else ["OPTIX", "CUDA", "HIP", "METAL"]
    for backend in candidates:
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            enabled = []
            for d in prefs.devices:
                use = (d.type == backend)
                d.use = use
                if use:
                    enabled.append(d.name)
            if enabled:
                scene.cycles.device = "GPU"
                return backend, enabled
        except Exception:
            continue
    scene.cycles.device = "CPU"
    return "CPU", ["CPU"]


backend, enabled = _configure_device(req_device)
scene.render.use_persistent_data = True
scene.cycles.use_denoising = True
scene.cycles.denoiser = "OPENIMAGEDENOISE"
if hasattr(scene.cycles, "denoising_use_gpu"):
    scene.cycles.denoising_use_gpu = (backend != "CPU")
if hasattr(scene.cycles, "denoising_input_passes"):
    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.compression = 1

# Contiguous frame chunk per worker (resumable: skips completed frames > 10 KB)
total_f = f_end - f_start + 1
chunk = (total_f + num_workers - 1) // num_workers
w_a = f_start + worker_id * chunk
w_b = min(f_end, w_a + chunk - 1)
todo = [
    f for f in range(w_a, w_b + 1)
    if (not (out_dir / f"f_{f:04d}.png").exists() or (out_dir / f"f_{f:04d}.png").stat().st_size < 10000)
]
print(
    f"[worker_{worker_id}] backend={backend} devices={enabled} frames=[{w_a}..{w_b}] todo={len(todo)}",
    flush=True,
)

t0 = time.time()
for idx, f in enumerate(todo, 1):
    out_p = out_dir / f"f_{f:04d}.png"
    scene.frame_set(f)
    scene.render.filepath = str(out_p)
    bpy.ops.render.render(write_still=True)
    if idx % 10 == 0 or idx == len(todo):
        el = time.time() - t0
        rate = el / idx
        rem = (len(todo) - idx) * rate
        print(
            f"[worker_{worker_id}] {idx}/{len(todo)} ({rate:.2f}s/f, ETA {rem/60:.1f} min)",
            flush=True,
        )
print(f"[worker_{worker_id}] DONE {len(todo)} frames in {(time.time() - t0)/60:.1f} min", flush=True)
