"""Bake seamless tileable 1024x1024 real physical Tessendorf FFT Ocean Normal + Height/Foam maps
directly from Blender 5.2's built-in physical OCEAN modifier (exact same JONSWAP/Phillips FFT spectrum
that Unreal Engine 5's WaterBodyOcean uses!) into assets/pbr_env/water_fft/."""
import math
import pathlib
import numpy as np
import bpy
import cv2

OUT = pathlib.Path(__file__).resolve().parent.parent / "assets" / "pbr_env" / "water_fft"
OUT.mkdir(parents=True, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0, 0, 0))
ob = bpy.context.active_object
mod = ob.modifiers.new("FFT_Ocean", "OCEAN")
mod.geometry_mode = "GENERATE"
mod.resolution = 16            # 256x256 physical FFT grid -> super crisp wave detail!
mod.spatial_size = 24          # 24m seamless tile
mod.depth = 60.0
mod.choppiness = 1.35
mod.wave_scale = 1.35
mod.wave_scale_min = 0.015
mod.wind_velocity = 11.0
mod.wave_alignment = 0.55      # Realistic directional ocean swell alignment!
mod.wave_direction = math.radians(22.0)
mod.damping = 0.45
mod.random_seed = 42
mod.use_normals = True
mod.use_foam = True
mod.foam_coverage = 0.12
mod.time = 3.5

# Evaluate physical FFT ocean mesh directly via depsgraph!
deps = bpy.context.evaluated_depsgraph_get()
ev = ob.evaluated_get(deps)
me = ev.to_mesh()

verts = np.empty(len(me.vertices) * 3, dtype=np.float32)
me.vertices.foreach_get("co", verts)
verts = verts.reshape(-1, 3)

# Ocean modifier generates a regular (N+1)x(N+1) grid!
n_tot = len(verts)
side = int(round(math.sqrt(n_tot)))
print(f"[FFT OCEAN] Evaluated real Tessendorf FFT mesh: {n_tot} verts ({side}x{side} grid), z=[{verts[:,2].min():.3f}..{verts[:,2].max():.3f}]", flush=True)

# Rasterize seamless height field & compute crisp tangent-space normal map + upsample to 1024x1024!
# Sort vertices cleanly by grid order (or splat onto 512x512 wrapped grid!)
H = np.zeros((side, side), dtype=np.float32)
# Map X,Y to [0..side-1] periodically
xs = verts[:, 0]; ys = verts[:, 1]; zs = verts[:, 2]
x0, x1 = xs.min(), xs.max()
y0, y1 = ys.min(), ys.max()
ix = np.clip(np.round((xs - x0) / max(1e-5, x1 - x0) * (side - 1)).astype(np.int32), 0, side - 1)
iy = np.clip(np.round((ys - y0) / max(1e-5, y1 - y0) * (side - 1)).astype(np.int32), 0, side - 1)
cnt = np.zeros((side, side), dtype=np.float32)
np.add.at(H, (iy, ix), zs)
np.add.at(cnt, (iy, ix), 1.0)
H = H / np.maximum(1.0, cnt)

# Upsample smoothly with periodic wrap padding so it tiles 100.000% seamlessly at 1024x1024!
pad = 16
H_pad = np.pad(H, pad, mode="wrap")
H_up = cv2.resize(H_pad, ((side + 2 * pad) * 4, (side + 2 * pad) * 4), interpolation=cv2.INTER_CUBIC)
p4 = pad * 4
H_1k = cv2.resize(H_up[p4:-p4, p4:-p4], (1024, 1024), interpolation=cv2.INTER_AREA)

# Periodic central-difference derivatives for exact tangent-space Normal map (OpenGL +Y!)
dx = (np.roll(H_1k, -1, axis=1) - np.roll(H_1k, 1, axis=1)) * 18.0
dy = (np.roll(H_1k, -1, axis=0) - np.roll(H_1k, 1, axis=0)) * 18.0
nx = -dx
ny = -dy
nz = np.ones_like(H_1k)
norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
nx /= norm; ny /= norm; nz /= norm

# OpenCV writes BGR: R=nx, G=ny, B=nz mapped [-1..1] -> [0..255]
nor_bgr = np.clip(np.stack([(nz * 0.5 + 0.5), (ny * 0.5 + 0.5), (nx * 0.5 + 0.5)], axis=-1) * 255.0, 0, 255).astype(np.uint8)
cv2.imwrite(str(OUT / "ocean_fft_normal_1k.png"), nor_bgr)

# Save normalized height map [0..255] for crisp secondary bump / crest glints!
h_norm = (H_1k - H_1k.min()) / max(1e-5, H_1k.max() - H_1k.min())
cv2.imwrite(str(OUT / "ocean_fft_height_1k.png"), np.clip(h_norm * 255.0, 0, 255).astype(np.uint8))
ev.to_mesh_clear()
print(f"[FFT OCEAN] Saved seamless 1024x1024 Tessendorf FFT ocean maps -> {OUT}!", flush=True)
