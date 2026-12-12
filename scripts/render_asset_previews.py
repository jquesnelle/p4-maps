"""Render clean 512x512 studio-lit 3D preview.png thumbnails for every model.glb under assets/.

Usage (headless Blender 5.2+):
  blender -b --factory-startup --python scripts/render_asset_previews.py -- [worker_id num_workers]
"""
import math
import os
import pathlib
import sys
import time
import bpy
from mathutils import Vector

ROOT = pathlib.Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "assets"
CATEGORIES = ("stadiums", "icons", "landmarks", "trees")


def _configure_device(scene):
    scene.render.engine = "CYCLES"
    req = os.environ.get("P4_DEVICE", "AUTO").upper()
    if req == "CPU":
        scene.cycles.device = "CPU"
        return "CPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    candidates = [req] if req != "AUTO" else ["OPTIX", "CUDA", "HIP", "METAL"]
    for backend in candidates:
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            found = False
            for d in prefs.devices:
                use = (d.type == backend)
                d.use = use
                if use:
                    found = True
            if found:
                scene.cycles.device = "GPU"
                return backend
        except Exception:
            continue
    scene.cycles.device = "CPU"
    return "CPU"


def _setup_studio():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    backend = _configure_device(sc)
    sc.cycles.samples = 32
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.025
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = "OPENIMAGEDENOISE"
    if hasattr(sc.cycles, "denoising_use_gpu"):
        sc.cycles.denoising_use_gpu = (backend != "CPU")
    sc.cycles.max_bounces = 6
    sc.cycles.diffuse_bounces = 3
    sc.cycles.glossy_bounces = 3
    sc.render.resolution_x = 512
    sc.render.resolution_y = 512
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.compression = 6
    sc.view_settings.view_transform = "AgX"
    try:
        sc.view_settings.look = "AgX - Punchy"
    except Exception:
        pass
    sc.view_settings.exposure = 0.10

    # Clean sunlit neutral studio sky dome (readable in both GitHub light & dark modes!)
    w = bpy.data.worlds.new("PreviewStudioWorld")
    sc.world = w
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.78, 0.84, 0.92, 1.0)
    bg.inputs["Strength"].default_value = 0.95
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Seamless 200m studio infinity floor so no horizon seam ever appears in upright portraits
    bpy.ops.mesh.primitive_plane_add(size=200.0, location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    floor.name = "Studio_Floor"
    fm = bpy.data.materials.new("Mat_StudioFloor")
    fm.use_nodes = True
    bsdf = fm.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.86, 0.89, 0.93, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.88
    bsdf.inputs["Specular IOR Level"].default_value = 0.15
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.0
    floor.data.materials.append(fm)

    # 3-point warm key + cool fill + rim sun lighting
    def _sun(name, rot_deg, energy, col, angle_deg):
        ld = bpy.data.lights.new(name, type="SUN")
        ld.energy = energy
        ld.color = col
        ld.angle = math.radians(angle_deg)
        lo = bpy.data.objects.new(name, ld)
        lo.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        sc.collection.objects.link(lo)
        return lo

    _sun("KeySun", (42.0, 14.0, -34.0), 3.4, (1.0, 0.97, 0.91), 4.0)
    _sun("FillSun", (52.0, -18.0, 125.0), 1.1, (0.84, 0.92, 1.0), 18.0)
    _sun("RimSun", (28.0, 0.0, 165.0), 0.9, (1.0, 0.98, 0.94), 8.0)

    # Camera + Track-To target
    tgt = bpy.data.objects.new("CamTarget", None)
    tgt.location = (0.0, 0.0, 0.5)
    sc.collection.objects.link(tgt)
    cd = bpy.data.cameras.new("StudioCam")
    cd.lens = 52.0
    cd.clip_start = 0.05
    cd.clip_end = 200.0
    co = bpy.data.objects.new("StudioCam", cd)
    sc.collection.objects.link(co)
    con = co.constraints.new("TRACK_TO")
    con.target = tgt
    con.track_axis = "TRACK_NEGATIVE_Z"
    con.up_axis = "UP_Y"
    sc.camera = co
    return sc, co, tgt, backend


def _sanitize_materials(objs):
    for o in objs:
        if o.type != "MESH" or not o.data.materials:
            continue
        for m in o.data.materials:
            if not m or not m.use_nodes:
                continue
            for nd in m.node_tree.nodes:
                if nd.type == "BSDF_PRINCIPLED" and "Subsurface Weight" in nd.inputs:
                    nd.inputs["Subsurface Weight"].default_value = 0.0


def _world_bbox(objs):
    bpy.context.view_layer.update()
    pts = []
    for o in objs:
        if o.type == "MESH" and len(o.data.vertices) > 0:
            mw = o.matrix_world
            for c in o.bound_box:
                pts.append(mw @ Vector(c))
    if not pts:
        return Vector((-0.5, -0.5, 0.0)), Vector((0.5, 0.5, 1.0))
    mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return mn, mx


def render_one(sc, cam, tgt, glb_path: pathlib.Path, out_png: pathlib.Path, category: str):
    before_objs = set(bpy.data.objects)
    before_meshes = set(bpy.data.meshes)
    before_mats = set(bpy.data.materials)
    before_imgs = set(bpy.data.images)

    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    imported = [o for o in bpy.data.objects if o not in before_objs]
    top_objs = [o for o in imported if o.parent not in imported]

    root = bpy.data.objects.new("AssetRoot", None)
    sc.collection.objects.link(root)
    for o in top_objs:
        o.parent = root

    _sanitize_materials(imported)
    mn, mx = _world_bbox(imported)
    size = mx - mn
    max_dim = max(size.x, size.y, size.z, 1e-4)
    scale = 2.0 / max_dim
    root.scale = (scale, scale, scale)
    bpy.context.view_layer.update()

    mn2, mx2 = _world_bbox(imported)
    cx = 0.5 * (mn2.x + mx2.x)
    cy = 0.5 * (mn2.y + mx2.y)
    root.location = (-cx, -cy, -mn2.z)
    bpy.context.view_layer.update()

    mn3, mx3 = _world_bbox(imported)
    dims = mx3 - mn3
    center = 0.5 * (mn3 + mx3)
    # Framing radius covers full 3D diagonal cleanly with studio margin
    rad = 0.5 * math.sqrt(dims.x ** 2 + dims.y ** 2 + dims.z ** 2)
    fov = 2.0 * math.atan(18.0 / 52.0)  # 36mm sensor / 52mm lens
    dist = max(2.2, (rad / math.sin(0.5 * fov)) * (1.18 if category == "stadiums" else 1.28))

    # Stadiums look best from a crisp aerial 38-deg 3/4 view; upright icons/landmarks/trees at 24-deg hero view!
    elev_deg = 36.0 if category == "stadiums" else 22.0
    azim_deg = 34.0
    el = math.radians(elev_deg)
    az = math.radians(azim_deg)
    cam.location = (
        center.x + dist * math.cos(el) * math.sin(az),
        center.y - dist * math.cos(el) * math.cos(az),
        center.z + dist * math.sin(el),
    )
    tgt.location = (center.x, center.y, center.z * 0.96)
    bpy.context.view_layer.update()

    sc.render.filepath = str(out_png)
    bpy.ops.render.render(write_still=True)

    # Clean up imported datablocks completely so VRAM stays constant across all 159 models!
    for o in list(imported) + [root]:
        try:
            bpy.data.objects.remove(o, do_unlink=True)
        except Exception:
            pass
    for me in list(set(bpy.data.meshes) - before_meshes):
        if me.users == 0:
            bpy.data.meshes.remove(me)
    for ma in list(set(bpy.data.materials) - before_mats):
        if ma.users == 0:
            bpy.data.materials.remove(ma)
    for im in list(set(bpy.data.images) - before_imgs):
        if im.users == 0:
            bpy.data.images.remove(im)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    wid = int(argv[0]) if len(argv) >= 2 else 0
    nworkers = int(argv[1]) if len(argv) >= 2 else 1
    force = "--force" in argv

    jobs = []
    for cat in CATEGORIES:
        for glb in sorted((ASSETS_DIR / cat).glob("*/model.glb")):
            out_png = glb.parent / "preview.png"
            if force or (not out_png.exists()) or out_png.stat().st_size < 5000:
                jobs.append((cat, glb, out_png))

    my_jobs = [j for i, j in enumerate(jobs) if i % nworkers == wid]
    sc, cam, tgt, backend = _setup_studio()
    print(f"[preview_w{wid}] backend={backend} rendering {len(my_jobs)}/{len(jobs)} previews...", flush=True)

    t0 = time.time()
    for idx, (cat, glb, out_png) in enumerate(my_jobs, 1):
        try:
            render_one(sc, cam, tgt, glb, out_png, cat)
        except Exception as e:
            print(f"[preview_w{wid} ERR] {cat}/{glb.parent.name}: {e}", flush=True)
        if idx % 10 == 0 or idx == len(my_jobs):
            el = time.time() - t0
            print(f"[preview_w{wid}] {idx}/{len(my_jobs)} ({el/idx:.2f}s/model)", flush=True)
    print(f"[preview_w{wid}] DONE {len(my_jobs)} previews in {(time.time()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
