"""Auto-decimate ALL 68 stadiums + 19 regional landmarks into lightweight 18k-tri / 512px Finale LOD GLBs
in assets/lods/ so Act 5's Grand 68-School Curved-America Pullback renders all 87 landmarks in <7 GB VRAM!
Fully resumable: skips any existing *_lod.glb.
"""
import pathlib
import sys
import bpy

ROOT = pathlib.Path(__file__).resolve().parent.parent
LOD_DIR = ROOT / "assets" / "lods"
LOD_DIR.mkdir(parents=True, exist_ok=True)
TARGET_FACES = 18000
MAX_TEX = 512


def decimate_one(src: pathlib.Path, dst: pathlib.Path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(src))
    total_f = sum(len(o.data.polygons) for o in bpy.data.objects if o.type == "MESH")
    ratio = min(1.0, TARGET_FACES / max(1, total_f))
    if ratio < 0.95:
        for o in list(bpy.data.objects):
            if o.type != "MESH" or len(o.data.polygons) < 500:
                continue
            mod = o.modifiers.new("DecimateLOD", "DECIMATE")
            mod.ratio = max(0.03, ratio)
            bpy.context.view_layer.objects.active = o
            bpy.ops.object.modifier_apply(modifier=mod.name)
    for img in bpy.data.images:
        try:
            w, h = img.size[0], img.size[1]
            if w > MAX_TEX or h > MAX_TEX:
                s = MAX_TEX / float(max(w, h))
                img.scale(max(64, int(round(w * s))), max(64, int(round(h * s))))
                img.pack()
        except Exception:
            pass
    bpy.ops.export_scene.gltf(filepath=str(dst), export_format="GLB", export_image_format="JPEG", export_jpeg_quality=82)
    new_f = sum(len(o.data.polygons) for o in bpy.data.objects if o.type == "MESH")
    print(f"  [LOD OK] {dst.name}: {total_f:,} -> {new_f:,} faces ({dst.stat().st_size/1e6:.2f} MB)", flush=True)


def main():
    glbs_std = sorted((ROOT / "assets" / "stadiums").glob("*/model.glb")) + sorted((ROOT / "assets" / "landmarks").glob("*/model.glb"))
    glbs_ic = sorted((ROOT / "assets" / "icons").glob("*/model.glb"))
    pairs = [(p, LOD_DIR / f"{p.parent.name}_lod.glb") for p in glbs_std] + [(p, LOD_DIR / f"icon_{p.parent.name}_lod.glb") for p in glbs_ic]
    todo = [(s, d) for s, d in pairs if not d.exists()]
    print(f"[BAKE_LODS] {len(pairs)} total GLBs found ({len(glbs_ic)} icons), baking {len(todo)} new LODs...", flush=True)
    for src, dst in todo:
        try:
            decimate_one(src, dst)
        except Exception as e:
            print(f"  [LOD ERR] {src.parent.name}: {e}", flush=True)
    print(f"[BAKE_LODS] DONE! Total LODs ready: {len(list(LOD_DIR.glob('*_lod.glb')))}/{len(pairs)}", flush=True)


if __name__ == "__main__":
    main()
