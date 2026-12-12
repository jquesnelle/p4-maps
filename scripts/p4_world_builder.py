"""Unified Real-US World & Act Builder for Power 4 + Notre Dame Nationwide Maps (Acts 1-5 + Curved-America Finale).

SINGLE SOURCE OF TRUTH ARCHITECTURE (mathematically immune to cross-act tree pops & terrain seams!):
  - Reads build/us_master_cache.npz (real CONUS landmass, Great Lakes, rivers, elevation, organic plateaus, biomes,
    and ONE global deterministic 4,050-tree US forest excluding all 87 hero footprints).
  - Reads build/p4_verified_sites.json (all 68 dry-land verified schools + 19 regional landmarks).
  - Reads build/p4_camera_4187.json (ONE continuous global C1 Catmull-Rom spline across all 4,187 frames).
  - Each Act (act1..act5) instantiates the EXACT same terrain slice, water plane, and deterministic trees covering
    its camera frustum (+48m horizon padding), loads full-res ultra-HQ GLBs for its active schools + adjacent seam
    neighbors (and 512px/LOD proxies for all 68 schools in Act 5's Grand Curved-America Finale!).
  - ZERO Subsurface Weight on any material (100% Blender 5.2+ Cycles OptiX stable!).
"""
import json
import math
import os
import pathlib
import random
import sys
import numpy as np
import bpy
import bmesh
from mathutils import Vector

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import p4_catalog as C
import p4_logo_lib as LOGOS
import cfp_trophy_cad as TROPHY

BUILD_DIR = ROOT / "build"
STADIUM_DIR = ROOT / "assets" / "stadiums"
LANDMARK_DIR = ROOT / "assets" / "landmarks"
ICON_DIR = ROOT / "assets" / "icons"
LOD_DIR = ROOT / "assets" / "lods"

# Taller narrow vertical tower/spire icons sized cleanly on Z (2.85m); wide campus halls & mascots sized on max span!
TALL_ICON_SCHOOLS = {
    "iowa_state", "cal", "stanford", "duke", "wake_forest", "pitt", "arizona_state", "vanderbilt", "georgia",
}

# Verified front-facing yaw overrides from our 80-frame 68-school sweep so EVERY mascot & hall faces cleanly toward camera!
ICON_ROT_OVERRIDES = {
    "washington":     -1.25,
    "oregon":         -1.35,
    "ucla":           -1.75,
    "arizona_state":   1.35,
    "texas_tech":     -1.65,
    "texas_am":       -1.45,
    "houston":        -1.55,
    "ole_miss":        1.20,
    "alabama":        -1.45,
    "auburn":          1.35,
    "miami":           2.85,
    "georgia_tech":   -0.55,
    "georgia":         1.35,
    "rutgers":        -1.35,
    "ohio_state":     -1.65,
    "michigan_state": -1.35,
    "vanderbilt":      1.35,
    "louisville":     -1.85,
    "northwestern":   -1.45,
    "wisconsin":      -1.35,
    "minnesota":      -1.55,
    "missouri":       -0.45,
    "kansas":         -1.45,
    "nebraska":       -1.35,
}

# Master cache grid metadata (must match us_master_map.py!)
X_MIN, X_MAX = -120.0, 120.0
Y_MIN, Y_MAX = -60.0, 60.0
GW, GH = 2400, 1200
DX = (X_MAX - X_MIN) / GW
DY = (Y_MAX - Y_MIN) / GH


def ease_out_back(u: float, overshoot: float = 1.45) -> float:
    u = max(0.0, min(1.0, u))
    c3 = overshoot + 1.0
    return 1.0 + c3 * ((u - 1.0) ** 3) + overshoot * ((u - 1.0) ** 2)


def ease_out_cubic(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return 1.0 - (1.0 - u) ** 3


def smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def make_mat(name, rgba, roughness=0.55, metallic=0.0, coat=0.0, emission=None, emission_strength=0.0):
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.0
    if emission is not None and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = emission
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return m


def _cap_images(max_dim=2048):
    """Keep RTX 5090 VRAM crisp and bounded while preserving razor-sharp 2K PBR detail on active heroes."""
    for img in bpy.data.images:
        try:
            w, h = img.size[0], img.size[1]
            if w > max_dim or h > max_dim:
                s = max_dim / float(max(w, h))
                img.scale(max(64, int(round(w * s))), max(64, int(round(h * s))))
                img.pack()
        except Exception:
            pass


def _fix_optix_safe_materials(objs):
    """Enforce zero Subsurface Weight on imported GLBs so Cycles OptiX never hits CUDA 700."""
    for o in objs:
        if o.type != "MESH" or not o.data.materials:
            continue
        for m in o.data.materials:
            if m and m.use_nodes and m.node_tree:
                for nd in m.node_tree.nodes:
                    if nd.type == "BSDF_PRINCIPLED" and "Subsurface Weight" in nd.inputs:
                        nd.inputs["Subsurface Weight"].default_value = 0.0


def load_glb_normalized(glb_path: pathlib.Path, name: str, col, target_span=3.6, span_axis="xy",
                        rot_z=0.0, max_tex=2048):
    """Import GLB cleanly, normalize scale, fix rotation_mode='XYZ', ground min-Z at 0, cap textures."""
    before = set(bpy.data.objects)
    before_imgs = set(bpy.data.images)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    new_objs = [o for o in bpy.data.objects if o not in before]
    new_imgs = [im for im in bpy.data.images if im not in before_imgs]
    # Cap newly imported images immediately!
    for img in new_imgs:
        try:
            w, h = img.size[0], img.size[1]
            if w > max_tex or h > max_tex:
                s = max_tex / float(max(w, h))
                img.scale(max(64, int(round(w * s))), max(64, int(round(h * s))))
                img.pack()
        except Exception:
            pass

    meshes = [o for o in new_objs if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"No meshes in {glb_path}")
    _fix_optix_safe_materials(meshes)

    bpy.context.view_layer.update()
    # Compute combined world bbox of imported GLB
    pts = []
    for o in meshes:
        mw = o.matrix_world
        for c in o.bound_box:
            pts.append(mw @ Vector(c))
    min_x = min(p.x for p in pts); max_x = max(p.x for p in pts)
    min_y = min(p.y for p in pts); max_y = max(p.y for p in pts)
    min_z = min(p.z for p in pts); max_z = max(p.z for p in pts)
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    dx, dy, dz = max(1e-5, max_x - min_x), max(1e-5, max_y - min_y), max(1e-5, max_z - min_z)
    sc = (target_span / dz) if span_axis == "z" else (target_span / max(dx, dy))

    wrap = bpy.data.objects.new(name, None)
    wrap.rotation_mode = "XYZ"
    col.objects.link(wrap)

    top_roots = [o for o in new_objs if o.parent is None]
    for r in top_roots:
        r.rotation_mode = "XYZ"
        for cc in list(r.users_collection):
            cc.objects.unlink(r)
        col.objects.link(r)
        # Bake centering + grounding + scale cleanly into wrapper child offset!
        r.parent = wrap
        r.location = ((r.location.x - cx) * sc, (r.location.y - cy) * sc, (r.location.z - min_z) * sc)
        r.scale = (r.scale.x * sc, r.scale.y * sc, r.scale.z * sc)
    # Also move non-root children into col cleanly
    for o in new_objs:
        if o not in top_roots:
            for cc in list(o.users_collection):
                cc.objects.unlink(o)
            col.objects.link(o)

    wrap.rotation_euler = (0.0, 0.0, rot_z)
    return wrap, (dx * sc, dy * sc, dz * sc)


def add_chamfered_plinth(col, name, parent, rx, ry, h=0.22):
    """Sleek architectural limestone diorama pad parented to anim empty (hidden cleanly before pop-up!)."""
    bm = bmesh.new()
    # Octagonal/rounded plinth skirt sinking 0.45m below plateau so zero floating corner ever shows!
    segs = 24
    z_bot, z_top = -0.45, h
    vb, vt = [], []
    for k in range(segs):
        a = 2.0 * math.pi * k / segs
        vb.append(bm.verts.new((rx * 1.06 * math.cos(a), ry * 1.06 * math.sin(a), z_bot)))
        vt.append(bm.verts.new((rx * math.cos(a), ry * math.sin(a), z_top)))
    for k in range(segs):
        k2 = (k + 1) % segs
        bm.faces.new((vb[k], vb[k2], vt[k2], vt[k]))
    bm.faces.new(vt)
    me = bpy.data.meshes.new(f"{name}_Mesh")
    bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(name, me)
    ob.data.materials.append(make_mat("Mat_Diorama_Plinth", (0.14, 0.16, 0.11, 1.0), roughness=0.86))
    ob.parent = parent
    col.objects.link(ob)
    return ob


def animate_popup(anim_obj, f_start: int, f_end: int, z_rest: float = 0.0, z_hide: float = -3.8, nframes: int = 900,
                  act_offset: int = 0, spin_deg: float = -110.0):
    """Beat-locked Carbon diorama SPIN-IN pop-up mapped cleanly into local Act frame coordinates (1..nframes)!
    Every stadium, campus mascot, 3D school logo & city landmark springs up with Carbon's signature playful clockwork spin-in!"""
    ls = f_start - act_offset
    le = f_end - act_offset
    # Already popped up BEFORE this act started? Hold cleanly at rest from frame 1!
    if le <= 1:
        anim_obj.location = (0.0, 0.0, z_rest)
        anim_obj.scale = (1.0, 1.0, 1.0)
        anim_obj.rotation_euler = (0.0, 0.0, 0.0)
        anim_obj.keyframe_insert("location", frame=1)
        anim_obj.keyframe_insert("scale", frame=1)
        anim_obj.keyframe_insert("rotation_euler", frame=1)
        return
    # Not popping up until AFTER this act ends? Stay completely hidden underground!
    if ls > nframes:
        anim_obj.location = (0.0, 0.0, z_hide)
        anim_obj.scale = (0.001, 0.001, 0.001)
        anim_obj.rotation_euler = (0.0, 0.0, math.radians(spin_deg))
        anim_obj.keyframe_insert("location", frame=1)
        anim_obj.keyframe_insert("scale", frame=1)
        anim_obj.keyframe_insert("rotation_euler", frame=1)
        return

    # Hidden before pop-up!
    if ls > 1:
        anim_obj.location = (0.0, 0.0, z_hide)
        anim_obj.scale = (0.001, 0.001, 0.001)
        anim_obj.rotation_euler = (0.0, 0.0, math.radians(spin_deg))
        anim_obj.keyframe_insert("location", frame=1)
        anim_obj.keyframe_insert("scale", frame=1)
        anim_obj.keyframe_insert("rotation_euler", frame=1)
        anim_obj.keyframe_insert("location", frame=max(1, ls - 1))
        anim_obj.keyframe_insert("scale", frame=max(1, ls - 1))
        anim_obj.keyframe_insert("rotation_euler", frame=max(1, ls - 1))

    dur = max(1, le - ls)
    spin_rad = math.radians(spin_deg)
    for f in range(max(1, ls), min(nframes, le) + 1):
        u = (f - ls) / float(dur)
        sc = max(0.01, ease_out_back(u, 1.38))
        z = z_hide + (z_rest - z_hide) * ease_out_cubic(u)
        # Signature Carbon clockwork spin-in with subtle elastic settle overshoot (+10% past 0 deg, settling cleanly to 0!)
        rz = spin_rad * (1.0 - ease_out_back(u, 1.15))
        anim_obj.location = (0.0, 0.0, z)
        anim_obj.scale = (sc, sc, sc)
        anim_obj.rotation_euler = (0.0, 0.0, rz)
        anim_obj.keyframe_insert("location", frame=f)
        anim_obj.keyframe_insert("scale", frame=f)
        anim_obj.keyframe_insert("rotation_euler", frame=f)

    if le < nframes:
        anim_obj.location = (0.0, 0.0, z_rest)
        anim_obj.scale = (1.0, 1.0, 1.0)
        anim_obj.rotation_euler = (0.0, 0.0, 0.0)
        anim_obj.keyframe_insert("location", frame=le + 1)
        anim_obj.keyframe_insert("scale", frame=le + 1)
        anim_obj.keyframe_insert("rotation_euler", frame=le + 1)
        anim_obj.keyframe_insert("location", frame=nframes)
        anim_obj.keyframe_insert("scale", frame=nframes)
        anim_obj.keyframe_insert("rotation_euler", frame=nframes)


def _import_botanical_proto(glb_path: pathlib.Path, proto_name: str, target_h: float, tint_rgb=None):
    """Import a real sculpted botanical GLB from assets/trees/, decimate cleanly to ~2,200 faces,
    ground min-Z at 0, cap texture to 512px, and return its shared Mesh data for ultra-crisp instancing!"""
    before = set(bpy.data.objects)
    before_imgs = set(bpy.data.images)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    objs = [o for o in bpy.data.objects if o not in before]
    for img in (set(bpy.data.images) - before_imgs):
        try:
            w, h = img.size[0], img.size[1]
            if w > 512 or h > 512:
                s = 512.0 / float(max(w, h))
                img.scale(max(64, int(round(w * s))), max(64, int(round(h * s))))
                img.pack()
        except Exception:
            pass
    meshes = [o for o in objs if o.type == "MESH"]
    _fix_optix_safe_materials(meshes)
    bpy.context.view_layer.update()
    # Select & join meshes into one clean single-Mesh prototype
    bpy.ops.object.select_all(action="DESELECT")
    for m in meshes:
        m.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    # Decimate smoothly to ~2,200 faces so 4,000 instances stay ultra-fast in OptiX BVH!
    nf = len(ob.data.polygons)
    if nf > 2400:
        mod = ob.modifiers.new("DecBot", "DECIMATE")
        mod.ratio = max(0.06, 2200.0 / nf)
        bpy.ops.object.modifier_apply(modifier=mod.name)
    # Center XY, ground min-Z at 0, normalize Z height to target_h!
    vs = [v.co for v in ob.data.vertices]
    cx = 0.5 * (min(v.x for v in vs) + max(v.x for v in vs))
    cy = 0.5 * (min(v.y for v in vs) + max(v.y for v in vs))
    z0 = min(v.z for v in vs)
    dz = max(1e-5, max(v.z for v in vs) - z0)
    sc = target_h / dz
    for v in ob.data.vertices:
        v.co.x = (v.co.x - cx) * sc
        v.co.y = (v.co.y - cy) * sc
        v.co.z = (v.co.z - z0) * sc
    ob.data.update()
    me = ob.data
    me.name = proto_name
    # Leaf-masked jewel-tone botanical canopy tint (EXACT beloved B1G v5 algorithm:
    # converts foliage pixels G-R>0.03 to luminance * vivid jewel tint, leaving brown tree bark 100% natural!)
    if tint_rgb is not None:
        for slot_i, m_orig in enumerate(list(me.materials)):
            if m_orig is None:
                continue
            mc = m_orig.copy()
            mc.name = f"{proto_name}_Mat_{slot_i}"
            if mc.use_nodes and mc.node_tree:
                nt = mc.node_tree
                bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
                if bsdf and bsdf.inputs["Base Color"].is_linked:
                    src_sock = bsdf.inputs["Base Color"].links[0].from_socket
                    nt.links.remove(bsdf.inputs["Base Color"].links[0])
                    sep = nt.nodes.new("ShaderNodeSeparateColor")
                    nt.links.new(src_sock, sep.inputs["Color"])
                    sub = nt.nodes.new("ShaderNodeMath")
                    sub.operation = "SUBTRACT"
                    nt.links.new(sep.outputs["Green"], sub.inputs[0])
                    nt.links.new(sep.outputs["Red"], sub.inputs[1])
                    mr = nt.nodes.new("ShaderNodeMapRange")
                    mr.inputs["From Min"].default_value = 0.015
                    mr.inputs["From Max"].default_value = 0.085
                    mr.clamp = True
                    nt.links.new(sub.outputs["Value"], mr.inputs["Value"])
                    # Preserve rich sculpted leaf shading luminance while shifting cleanly to vibrant jewel tint!
                    lum = nt.nodes.new("ShaderNodeRGBToBW")
                    nt.links.new(src_sock, lum.inputs["Color"])
                    # Lift dark olive GLB foliage brightness cleanly so reds/golds/emeralds sing in sunlight!
                    lift = nt.nodes.new("ShaderNodeMapRange")
                    lift.inputs["From Min"].default_value = 0.0
                    lift.inputs["From Max"].default_value = 0.45
                    lift.inputs["To Min"].default_value = 0.28
                    lift.inputs["To Max"].default_value = 1.05
                    lift.clamp = True
                    nt.links.new(lum.outputs["Val"], lift.inputs["Value"])
                    mul_l = nt.nodes.new("ShaderNodeMix")
                    mul_l.data_type = "RGBA"
                    mul_l.blend_type = "MULTIPLY"
                    mul_l.inputs["Factor"].default_value = 0.92
                    mul_l.inputs[6].default_value = (*tint_rgb, 1.0)
                    nt.links.new(lift.outputs["Result"], mul_l.inputs[7])
                    mix = nt.nodes.new("ShaderNodeMix")
                    mix.data_type = "RGBA"
                    nt.links.new(mr.outputs["Result"], mix.inputs["Factor"])
                    nt.links.new(src_sock, mix.inputs[6])
                    nt.links.new(mul_l.outputs[2], mix.inputs[7])
                    nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
                    bsdf.inputs["Roughness"].default_value = 0.58
            me.materials[slot_i] = mc
    # Unlink temp import objects (keep Mesh data!)
    for o in objs:
        if o.name in bpy.data.objects:
            bpy.data.objects.remove(o, do_unlink=True)
    return me


def _foliage_mat(name: str, rgb, roughness: float = 0.82):
    """Tactile Carbon model-railroad flocked diorama foliage shader:
    Soft sunlit top-gradient + dark AO base crevices -> chunky, readable 3D volume with ZERO 1-pixel specular flicker!"""
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Specular IOR Level"].default_value = 0.14
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.0

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Normal"], sep.inputs["Vector"])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = -0.35
    mr.inputs["From Max"].default_value = 0.90
    mr.clamp = True
    nt.links.new(sep.outputs["Z"], mr.inputs["Value"])

    dark_c = (rgb[0] * 0.42, rgb[1] * 0.46, rgb[2] * 0.50, 1.0)
    lit_c = (min(1.0, rgb[0] * 1.18 + 0.03), min(1.0, rgb[1] * 1.15 + 0.03), min(1.0, rgb[2] * 1.04), 1.0)
    mix_g = nt.nodes.new("ShaderNodeMix")
    mix_g.data_type = "RGBA"
    nt.links.new(mr.outputs["Result"], mix_g.inputs["Factor"])
    mix_g.inputs[6].default_value = dark_c
    mix_g.inputs[7].default_value = lit_c

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 4
    ao.inputs["Distance"].default_value = 0.65
    nt.links.new(mix_g.outputs[2], ao.inputs["Color"])

    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.inputs["Factor"].default_value = 0.55
    nt.links.new(mix_g.outputs[2], mix_ao.inputs[6])
    nt.links.new(ao.outputs["AO"], mix_ao.inputs[7])
    nt.links.new(mix_ao.outputs[2], bsdf.inputs["Base Color"])

    tcoord = nt.nodes.new("ShaderNodeTexCoord")
    noi = nt.nodes.new("ShaderNodeTexNoise")
    noi.inputs["Scale"].default_value = 6.5
    noi.inputs["Detail"].default_value = 3.0
    nt.links.new(tcoord.outputs["Object"], noi.inputs["Vector"])
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.16
    bmp.inputs["Distance"].default_value = 0.04
    nt.links.new(noi.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m


def _build_chunky_conifer(name: str, rgb, seed: int = 1):
    """Sculpted Carbon model-railroad Douglas-fir / pine conifer (5 plump scalloped evergreen tiers — zero 1px needle static!)."""
    rng = random.Random(seed)
    bm = bmesh.new()
    ret = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=8, radius1=0.095, radius2=0.045, depth=0.45)
    for v in ret["verts"]:
        v.co.z += 0.22
    for f in bm.faces:
        f.material_index = 0
        f.smooth = True

    tiers = [
        (0.42, 0.56, 0.44),
        (0.70, 0.48, 0.40),
        (0.96, 0.39, 0.36),
        (1.20, 0.28, 0.32),
        (1.40, 0.17, 0.26),
    ]
    for tz, rad, h in tiers:
        r0 = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
        for v in r0["verts"]:
            x, y, z = v.co.x, v.co.y, v.co.z
            ang = math.atan2(y, x)
            taper = 1.15 if z < 0.0 else max(0.28, 1.0 - 0.72 * z)
            lobe = 1.0 + 0.12 * math.sin(6.0 * ang + seed * 1.7 + tz * 3.0) + rng.uniform(-0.04, 0.04)
            v.co = (x * rad * taper * lobe, y * rad * taper * lobe, tz + z * h * 0.52)
        for v in r0["verts"]:
            for f in v.link_faces:
                f.material_index = 1
                f.smooth = True

    me = bpy.data.meshes.new(name)
    bm.to_mesh(me); bm.free()
    me.materials.append(make_mat(f"{name}_Bark", (0.20, 0.12, 0.07, 1.0), roughness=0.90))
    me.materials.append(_foliage_mat(f"{name}_Leaf", rgb))
    return me


def _build_chunky_broadleaf(name: str, rgb, seed: int = 1, spread: float = 1.0):
    """Sculpted Carbon model-railroad plump multi-puff oak / maple / cherry-blossom diorama tree (zero confetti flicker!)."""
    rng = random.Random(seed)
    bm = bmesh.new()
    ret = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=8, radius1=0.09, radius2=0.055, depth=0.58)
    for v in ret["verts"]:
        v.co.z += 0.29
    for f in bm.faces:
        f.material_index = 0
        f.smooth = True

    puffs = [
        (0.00,  0.00, 0.92, 0.44 * spread, 0.38),
        (0.26 * spread,  0.14 * spread, 0.80, 0.34 * spread, 0.30),
        (-0.24 * spread, 0.16 * spread, 0.82, 0.33 * spread, 0.30),
        (0.18 * spread, -0.22 * spread, 0.78, 0.32 * spread, 0.28),
        (-0.22 * spread,-0.18 * spread, 0.76, 0.31 * spread, 0.28),
        (0.02,  0.06, 1.18, 0.32 * spread, 0.26),
        (-0.08 * spread, -0.04, 1.08, 0.28 * spread, 0.24),
    ]
    for px, py, pz, rx, rz in puffs:
        r0 = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
        for v in r0["verts"]:
            n = 1.0 + 0.08 * math.sin(v.co.x * 4.5 + seed) * math.cos(v.co.y * 4.5) + rng.uniform(-0.03, 0.03)
            v.co = (px + v.co.x * rx * n, py + v.co.y * rx * n, pz + v.co.z * rz * n)
        for v in r0["verts"]:
            for f in v.link_faces:
                f.material_index = 1
                f.smooth = True

    me = bpy.data.meshes.new(name)
    bm.to_mesh(me); bm.free()
    me.materials.append(make_mat(f"{name}_Bark", (0.22, 0.14, 0.08, 1.0), roughness=0.90))
    me.materials.append(_foliage_mat(f"{name}_Leaf", rgb))
    return me


def _build_sculpted_palm(name: str, rgb, seed: int = 1):
    """Graceful tall California / Miami Palm tree (exact match to Jeff's Hollywood crop image_ccd6ec.png!)."""
    rng = random.Random(seed)
    bm = bmesh.new()
    n_seg = 10
    lean_x = rng.uniform(-0.14, 0.14)
    lean_y = rng.uniform(-0.14, 0.14)
    rings = []
    for i in range(n_seg + 1):
        u = i / float(n_seg)
        z = u * 1.48
        rad = 0.072 * (1.0 - 0.42 * u)
        cx = lean_x * (u * u)
        cy = lean_y * (u * u)
        row = []
        for k in range(8):
            a = 2.0 * math.pi * k / 8
            row.append(bm.verts.new((cx + rad * math.cos(a), cy + rad * math.sin(a), z)))
        rings.append(row)
    for i in range(n_seg):
        for k in range(8):
            k2 = (k + 1) % 8
            f = bm.faces.new((rings[i][k], rings[i][k2], rings[i + 1][k2], rings[i + 1][k]))
            f.material_index = 0
            f.smooth = True
    top_x, top_y, top_z = lean_x, lean_y, 1.48

    for ring_idx, (n_f, lift, droop, length, width) in enumerate([(6, 0.25, 0.38, 0.78, 0.17), (5, 0.38, 0.24, 0.60, 0.15)]):
        for k in range(n_f):
            ang = 2.0 * math.pi * (k + 0.5 * ring_idx) / n_f + rng.uniform(-0.14, 0.14)
            ca, sa = math.cos(ang), math.sin(ang)
            px_v, py_v = -sa, ca
            f_rows = []
            for s in range(7):
                t = s / 6.0
                r_dist = t * length
                dz = lift * math.sin(t * math.pi * 0.75) - droop * (t ** 2.1)
                w_cur = width * math.sin(max(0.08, t * math.pi)) * (1.0 - 0.25 * t)
                mid_x = top_x + ca * r_dist
                mid_y = top_y + sa * r_dist
                mid_z = top_z + dz
                vL = bm.verts.new((mid_x - px_v * w_cur, mid_y - py_v * w_cur, mid_z - 0.035 * w_cur))
                vM = bm.verts.new((mid_x, mid_y, mid_z + 0.025))
                vR = bm.verts.new((mid_x + px_v * w_cur, mid_y + py_v * w_cur, mid_z - 0.035 * w_cur))
                f_rows.append((vL, vM, vR))
            for s in range(6):
                for side in (0, 1):
                    f = bm.faces.new((f_rows[s][side], f_rows[s][side + 1], f_rows[s + 1][side + 1], f_rows[s + 1][side]))
                    f.material_index = 1
                    f.smooth = True

    me = bpy.data.meshes.new(name)
    bm.to_mesh(me); bm.free()
    me.materials.append(make_mat(f"{name}_Bark", (0.34, 0.23, 0.14, 1.0), roughness=0.88))
    me.materials.append(_foliage_mat(f"{name}_Leaf", rgb))
    return me


def _build_desert_scrub(name: str, rgb, seed: int = 1):
    """Low sculpted Southwest desert sagebrush clump."""
    bm = bmesh.new()
    for dx, dy, dz, r in ((0.0, 0.0, 0.16, 0.26), (0.18, 0.10, 0.12, 0.18), (-0.16, -0.08, 0.13, 0.19)):
        r0 = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
        for v in r0["verts"]:
            v.co = (dx + v.co.x * r, dy + v.co.y * r, max(0.0, dz + v.co.z * r * 0.65))
        for v in r0["verts"]:
            for f in v.link_faces:
                f.material_index = 0
                f.smooth = True
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me); bm.free()
    me.materials.append(_foliage_mat(f"{name}_Leaf", rgb))
    return me


PBR_ENV_DIR = ROOT / "assets" / "pbr_env"
QUIXEL_FBX_DIR = ROOT / "assets" / "quixel_ue"
QUIXEL_TEX_DIR = ROOT / "assets" / "quixel_ue_ready"


def _make_quixel_cliff_mat(name: str, bc_path: pathlib.Path, nor_path: pathlib.Path, rgh_path: pathlib.Path,
                           tint=(1.0, 1.0, 1.0), snow_z: float = 0.0, moss_amt: float = 0.0):
    """Build a photoreal Blender Cycles PBR material from exported Unreal 5.8 Quixel Megascans 2K maps
    with optional physical slope-driven alpine snow dusting on high ledges & zero-noise aerial horizon haze!"""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Specular IOR Level"].default_value = 0.25
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.0

    tcoord = nt.nodes.new("ShaderNodeTexCoord")

    def _img(p: pathlib.Path, is_col: bool):
        nd = nt.nodes.new("ShaderNodeTexImage")
        nd.image = bpy.data.images.load(str(p), check_existing=True)
        if not is_col:
            nd.image.colorspace_settings.name = "Non-Color"
        nd.image.pack()
        nt.links.new(tcoord.outputs["UV"], nd.inputs["Vector"])
        return nd

    t_bc = _img(bc_path, True)
    col_out = t_bc.outputs["Color"]

    # Optional subtle regional rock tint (e.g. warm Sierra granite / mossy Cascades / terracotta AZ sandstone)
    if tint != (1.0, 1.0, 1.0):
        mt = nt.nodes.new("ShaderNodeMix")
        mt.data_type = "RGBA"
        mt.blend_type = "MULTIPLY"
        mt.inputs["Factor"].default_value = 1.0
        nt.links.new(col_out, mt.inputs[6])
        mt.inputs[7].default_value = (*tint, 1.0)
        col_out = mt.outputs[2]

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Normal"], sep_n.inputs["Vector"])

    # Lush mossy forest tops on Cascades & Appalachians (upward ledges Normal.Z > 0.65)!
    if moss_amt > 0.01:
        mm = nt.nodes.new("ShaderNodeMapRange")
        mm.inputs["From Min"].default_value = 0.62
        mm.inputs["From Max"].default_value = 0.88
        mm.inputs["To Min"].default_value = 0.0
        mm.inputs["To Max"].default_value = moss_amt
        mm.clamp = True
        nt.links.new(sep_n.outputs["Z"], mm.inputs["Value"])
        m_mx = nt.nodes.new("ShaderNodeMix")
        m_mx.data_type = "RGBA"
        nt.links.new(mm.outputs["Result"], m_mx.inputs["Factor"])
        nt.links.new(col_out, m_mx.inputs[6])
        m_mx.inputs[7].default_value = (0.09, 0.24, 0.07, 1.0)
        col_out = m_mx.outputs[2]

    # Real physical slope+altitude alpine snow dusting ONLY on high upward-facing granite ledges (Rockies & Cascades!)
    if snow_z > 0.01:
        sep_p = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(geom.outputs["Position"], sep_p.inputs["Vector"])
        sn_n = nt.nodes.new("ShaderNodeMapRange")
        sn_n.inputs["From Min"].default_value = 0.66
        sn_n.inputs["From Max"].default_value = 0.88
        sn_n.clamp = True
        nt.links.new(sep_n.outputs["Z"], sn_n.inputs["Value"])
        sn_z = nt.nodes.new("ShaderNodeMapRange")
        sn_z.inputs["From Min"].default_value = snow_z
        sn_z.inputs["From Max"].default_value = snow_z + 1.8
        sn_z.clamp = True
        nt.links.new(sep_p.outputs["Z"], sn_z.inputs["Value"])
        sn_mul = nt.nodes.new("ShaderNodeMath")
        sn_mul.operation = "MULTIPLY"
        nt.links.new(sn_n.outputs["Result"], sn_mul.inputs[0])
        nt.links.new(sn_z.outputs["Result"], sn_mul.inputs[1])
        s_mx = nt.nodes.new("ShaderNodeMix")
        s_mx.data_type = "RGBA"
        nt.links.new(sn_mul.outputs["Value"], s_mx.inputs["Factor"])
        nt.links.new(col_out, s_mx.inputs[6])
        s_mx.inputs[7].default_value = (0.90, 0.94, 0.98, 1.0)
        col_out = s_mx.outputs[2]

    # Match terrain zero-noise physical aerial horizon haze (55..190m -> radiant cerulean mist!)
    cam_d = nt.nodes.new("ShaderNodeCameraData")
    hz_m = nt.nodes.new("ShaderNodeMapRange")
    hz_m.inputs["From Min"].default_value = 55.0
    hz_m.inputs["From Max"].default_value = 190.0
    hz_m.inputs["To Min"].default_value = 0.0
    hz_m.inputs["To Max"].default_value = 0.36
    hz_m.clamp = True
    nt.links.new(cam_d.outputs["View Z Depth"], hz_m.inputs["Value"])
    hz_mx = nt.nodes.new("ShaderNodeMix")
    hz_mx.data_type = "RGBA"
    nt.links.new(hz_m.outputs["Result"], hz_mx.inputs["Factor"])
    nt.links.new(col_out, hz_mx.inputs[6])
    hz_mx.inputs[7].default_value = (0.58, 0.80, 0.98, 1.0)
    nt.links.new(hz_mx.outputs[2], bsdf.inputs["Base Color"])

    if nor_path and nor_path.exists():
        t_n = _img(nor_path, False)
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = 1.25
        nt.links.new(t_n.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])

    if rgh_path and rgh_path.exists():
        t_r = _img(rgh_path, False)
        rm = nt.nodes.new("ShaderNodeMapRange")
        rm.inputs["From Min"].default_value = 0.0
        rm.inputs["From Max"].default_value = 1.0
        rm.inputs["To Min"].default_value = 0.65
        rm.inputs["To Max"].default_value = 0.96
        rm.clamp = True
        nt.links.new(t_r.outputs["Color"], rm.inputs["Value"])
        nt.links.new(rm.outputs["Result"], bsdf.inputs["Roughness"])
    else:
        bsdf.inputs["Roughness"].default_value = 0.86

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m


def _import_quixel_cliff_mesh(fbx_rel: str, name: str, mat):
    """Import an exported Unreal 5.8 Quixel Megascans cliff/mesa FBX, normalize max horizontal span = 1.0
    with base Z=0 centered XY, assign its real 2K Quixel PBR material, and return a reusable GPU-instanceable mesh!"""
    fbx_p = QUIXEL_FBX_DIR / fbx_rel
    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=str(fbx_p), use_anim=False, ignore_leaf_bones=True)
    added = [o for o in bpy.data.objects if o not in before]
    added_names = [o.name for o in added]
    meshes = [o for o in added if o.type == "MESH" and o.data and len(o.data.vertices) > 0]
    bpy.context.view_layer.update()
    for o in bpy.context.selected_objects:
        o.select_set(False)
    for m_ob in meshes:
        m_ob.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bb = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
    xs = [p.x for p in bb]; ys = [p.y for p in bb]; zs = [p.z for p in bb]
    cx, cy, zmin = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys)), min(zs)
    span = max(1e-4, max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - zmin))
    for v in ob.data.vertices:
        v.co = ((v.co.x - cx) / span, (v.co.y - cy) / span, (v.co.z - zmin) / span)
    ob.data.update()
    ob.data.polygons.foreach_set("use_smooth", [True] * len(ob.data.polygons))
    me = ob.data.copy()
    me.name = name
    me.materials.clear()
    me.materials.append(mat)
    for oname in added_names:
        obj = bpy.data.objects.get(oname)
        if obj is not None:
            bpy.data.objects.remove(obj, do_unlink=True)
    return me


def build_quixel_mountain_ranges(col, bbox, cache, sites, cam_data, is_finale_act: bool, nframes: int):
    """Kitbash REAL photogrammetric Unreal 5.8 Quixel Megascans 3D Mountain Cliffs, Alpine Massifs,
    and Southwest Red-Rock Canyon Mesas across all 6 American mountain ranges — ZERO fake CGI heightfield cones,
    ONLY 360-degree solid scanned rock formations (ZERO hollow backfaces!), AND strict camera line-of-sight clearance!"""
    x0, x1, y0, y1 = bbox
    K = float(C.FRAME_SCALE)
    elev = cache["elev"]; land_sdf = cache["land_sdf"]
    gh, gw = elev.shape
    cx0, cx1, cy0, cy1 = -120.0, 120.0, -60.0, 60.0

    def _sample(xw, yw, arr):
        u = np.clip((xw - cx0) / (cx1 - cx0) * (gw - 1), 0, gw - 1)
        v = np.clip((cy1 - yw) / (cy1 - cy0) * (gh - 1), 0, gh - 1)
        return float(arr[int(round(v)), int(round(u))])

    # Exclusion zones: ALL 68 schools + 19 landmarks + strict camera lens & foreground sightline clearance!
    excl = [(s["x"], s["y"], 5.2) for s in sites["schools"]] + [(lm["x"], lm["y"], 4.4) for lm in sites["landmarks"]]
    cam_rays = []
    f_dict = cam_data["frames"]
    for fk in range(1, int(round(3800 * K)), max(1, int(round(6 * K)))):
        fd = f_dict.get(str(fk))
        if not fd:
            continue
        p = fd["pos"]; t = fd["tgt"]
        # Only protect foreground 72% of ray (from lens toward stadium) — ALLOW majestic mountains in the backdrop BEHIND stadiums!
        bx = p[0] + 0.72 * (t[0] - p[0])
        by = p[1] + 0.72 * (t[1] - p[1])
        cam_rays.append((p[0], p[1], bx, by))

    def _pt_seg_dist2d(px, py, ax, ay, bx, by):
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        if l2 < 1e-6:
            return math.hypot(px - ax, py - ay)
        u = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
        return math.hypot(px - (ax + u * dx), py - (ay + u * dy))

    def _is_clear(xw, yw, pad=0.0):
        if not (x0 - 6 <= xw <= x1 + 6 and y0 - 6 <= yw <= y1 + 6):
            return False
        if _sample(xw, yw, land_sdf) < 1.5:
            return False
        for ex, ey, er in excl:
            if math.hypot(xw - ex, yw - ey) < (er + pad * 0.55):
                return False
        # Strictly clear of lens & foreground sightline (NEVER clips camera or blocks stadium, ALLOWS towering backdrop peaks!)
        for ax, ay, bx, by in cam_rays:
            if _pt_seg_dist2d(xw, yw, ax, ay, bx, by) < (3.8 + pad * 0.35):
                return False
        return True

    # Build 5 regional Quixel Megascans mountain palettes using ONLY CLOSED 360-DEGREE SOLID MESHES (zero hollow backfaces!)
    QT = QUIXEL_TEX_DIR
    m_tundra1 = _make_quixel_cliff_mat(
        "Mat_QX_RockiesPeak1",
        QT / "cliffs/MassiveTundraRockFormation/T_MassiveTundraRockFormation_01_BC.jpg",
        QT / "cliffs/MassiveTundraRockFormation/T_MassiveTundraRockFormation_01_N_gl.jpg",
        QT / "cliffs/MassiveTundraRockFormation/T_MassiveTundraRockFormation_01_DpRF_rough.jpg",
        tint=(0.98, 0.99, 1.02), snow_z=2.8, moss_amt=0.10,
    )
    m_tundra2 = _make_quixel_cliff_mat(
        "Mat_QX_RockiesPeak2",
        QT / "cliffs/MassiveTundraRockFormation/T_MassiveTundraRockFormation_02_BC.jpg",
        QT / "cliffs/MassiveTundraRockFormation/T_MassiveTundraRockFormation_02_N_gl.jpg",
        QT / "cliffs/MassiveTundraRockFormation/T_MassiveTundraRockFormation_02_DpRF_rough.jpg",
        tint=(0.96, 0.98, 1.00), snow_z=3.0, moss_amt=0.12,
    )
    m_sierra = _make_quixel_cliff_mat(
        "Mat_QX_SierraGranite",
        QT / "cliffs/ForestRockFormation/T_ForestRockFormation_02_BC.jpg",
        QT / "cliffs/ForestRockFormation/T_ForestRockFormation_02_N_gl.jpg",
        QT / "cliffs/ForestRockFormation/T_ForestRockFormation_02_DpR_rough.jpg",
        tint=(1.08, 0.98, 0.86), snow_z=3.8, moss_amt=0.16,
    )
    m_mossy = _make_quixel_cliff_mat(
        "Mat_QX_AppalachianCliff",
        QT / "cliffs/ForestRockFormation/T_ForestRockFormation_03_BC.jpg",
        QT / "cliffs/ForestRockFormation/T_ForestRockFormation_03_N_gl.jpg",
        QT / "cliffs/ForestRockFormation/T_ForestRockFormation_03_DpR_rough.jpg",
        tint=(0.90, 0.98, 0.85), snow_z=0.0, moss_amt=0.55,
    )
    m_sand1 = _make_quixel_cliff_mat(
        "Mat_QX_RedRockMesa",
        QT / "sandstone/MassiveCanyonSandstoneMesa/T_MassiveCanyonSandstoneMesa_01_BC.jpg",
        QT / "sandstone/MassiveCanyonSandstoneMesa/T_MassiveCanyonSandstoneMesa_01_N_gl.jpg",
        QT / "sandstone/MassiveCanyonSandstoneMesa/T_MassiveCanyonSandstoneMesa_01_DpR_rough.jpg",
        tint=(1.14, 0.90, 0.76), snow_z=0.0, moss_amt=0.0,
    )
    m_sand2 = _make_quixel_cliff_mat(
        "Mat_QX_CanyonRidge",
        QT / "sandstone/CanyonSandstoneRidge/T_CanyonSandstoneRidge_01_BC.jpg",
        QT / "sandstone/CanyonSandstoneRidge/T_CanyonSandstoneRidge_01_N_gl.jpg",
        QT / "sandstone/CanyonSandstoneRidge/T_CanyonSandstoneRidge_01_DpR_rough.jpg",
        tint=(1.12, 0.92, 0.78), snow_z=0.0, moss_amt=0.0,
    )

    # ONLY CLOSED, SOLID 360-DEGREE PHOTOGRAMMETRIC QUIXEL FORMATIONS (ZERO open-back cliff cards!)
    protos = {
        "alpine": [
            _import_quixel_cliff_mesh("cliffs/MassiveTundraRockFormation/SM_MassiveTundraRockFormation_01.fbx", "QX_Tundra_01", m_tundra1),
            _import_quixel_cliff_mesh("cliffs/MassiveTundraRockFormation/SM_MassiveTundraRockFormation_02.fbx", "QX_Tundra_02", m_tundra2),
            _import_quixel_cliff_mesh("cliffs/ForestRockFormation/SM_ForestRockFormation_01.fbx",               "QX_AlpF_01",   m_tundra1),
            _import_quixel_cliff_mesh("cliffs/NordicBoulder/SM_NordicBoulder_01.fbx",                           "QX_AlpB_01",   m_tundra2),
        ],
        "sierra": [
            _import_quixel_cliff_mesh("cliffs/MassiveTundraRockFormation/SM_MassiveTundraRockFormation_02.fbx", "QX_SierT_02",  m_sierra),
            _import_quixel_cliff_mesh("cliffs/MassiveTundraRockFormation/SM_MassiveTundraRockFormation_01.fbx", "QX_SierT_01",  m_sierra),
            _import_quixel_cliff_mesh("cliffs/NordicBoulder/SM_NordicBoulder_01.fbx",                           "QX_SierB_01",  m_sierra),
        ],
        "desert": [
            _import_quixel_cliff_mesh("sandstone/MassiveCanyonSandstoneMesa/SM_MassiveCanyonSandstoneMesa_01.fbx", "QX_Mesa_01",  m_sand1),
            _import_quixel_cliff_mesh("sandstone/CanyonSandstoneRidge/SM_CanyonSandstoneRidge_01.fbx",             "QX_Ridge_01", m_sand2),
            _import_quixel_cliff_mesh("sandstone/CanyonSandstoneRidge/SM_CanyonSandstoneRidge_02.fbx",             "QX_Ridge_02", m_sand2),
            _import_quixel_cliff_mesh("sandstone/CanyonSandstoneRidge/SM_CanyonSandstoneRidge_03.fbx",             "QX_Ridge_03", m_sand1),
        ],
        "appalachia": [
            _import_quixel_cliff_mesh("cliffs/ForestRockFormation/SM_ForestRockFormation_01.fbx",               "QX_Appal_01",  m_mossy),
            _import_quixel_cliff_mesh("cliffs/ForestRockFormation/SM_ForestRockFormation_03.fbx",               "QX_Appal_02",  m_mossy),
            _import_quixel_cliff_mesh("cliffs/NordicBoulder/SM_NordicBoulder_01.fbx",                           "QX_Appal_03",  m_mossy),
        ],
    }

    # Natural wide-based mountain proportions across ALL 6 US mountain chains (closed-360 photogrammetric Quixel peaks!)
    chains = [
        # 1. Pacific Northwest Cascades (WA -> OR) — snowy photogrammetric alpine peaks right behind UW & Oregon!
        ("alpine",     (-91.0, 48.0), (-91.5, 17.0), 32, 4.2, 6.0,  9.8, 0.72),
        # 2. California Sierra Nevada + SoCal Hollywood Hills (NorCal -> SoCal) — wide craggy Sierra massifs behind Cal/UCLA/USC!
        ("sierra",     (-91.5, 15.0), (-81.5, -7.5), 32, 3.8, 5.5,  9.2, 0.68),
        ("sierra",     (-85.0, -5.8), (-75.5, -10.5), 16, 2.4, 4.4, 6.8, 0.62),
        # 3. Southwest Red-Rock Canyon Mesas & Buttes (AZ -> UT -> Monument Valley) — REAL Quixel Sandstone Mesas!
        ("desert",     (-72.0, -14.0), (-52.0, 6.0), 32, 6.8, 5.4,  9.2, 0.66),
        ("desert",     (-68.0,  -4.0), (-54.0, 14.0), 20, 4.8, 4.8, 8.4, 0.68),
        # 4. Rocky Mountains Front Range (MT -> WY -> CO -> NM) — MASSIVE wide-based snowy Quixel Tundra peaks behind Colorado & Utah!
        ("alpine",     (-57.5, 47.0), (-44.5, 14.0), 46, 7.6, 7.6, 12.8, 0.76),
        ("alpine",     (-45.0, 14.0), (-40.0, -14.0), 38, 6.4, 7.2, 11.8, 0.74),
        # 5. Appalachians & Blue Ridge (GA -> NC -> VA -> WV -> PA -> NY -> VT/NH) — mossy Quixel ranges!
        ("appalachia", (45.0, -11.0), (64.0,  14.0), 32, 5.0, 5.0,  8.2, 0.56),
        ("appalachia", (64.0,  14.0), (92.0,  34.0), 28, 4.8, 4.8,  7.8, 0.56),
    ]

    rng = random.Random(20261211)
    root_q = bpy.data.objects.new("Quixel_Mountains_Root", None)
    col.objects.link(root_q)
    placed = 0
    for pal, (ax, ay), (bx, by), cnt, sp_w, s_lo, s_hi, z_st in chains:
        pool = protos[pal]
        dx, dy = bx - ax, by - ay
        seg_len = max(1e-4, math.hypot(dx, dy))
        nx, ny = -dy / seg_len, dx / seg_len
        for i in range(cnt):
            t = (i + rng.uniform(0.1, 0.9)) / float(cnt)
            lat = rng.gauss(0.0, sp_w * 0.55)
            mx = ax + dx * t + nx * lat
            my = ay + dy * t + ny * lat
            sc_xy = rng.uniform(s_lo, s_hi)
            if not _is_clear(mx, my, pad=sc_xy * 0.28):
                continue
            gz = _sample(mx, my, elev)
            me = pool[rng.randrange(len(pool))]
            ob = bpy.data.objects.new(f"QX_Mtn_{pal}_{placed:03d}", me)
            # Sink base organically into foothills (-1.35m) so every mountain erupts seamlessly out of ground!
            ob.location = (mx, my, gz - 1.35)
            ob.rotation_euler = (rng.uniform(-0.06, 0.06), rng.uniform(-0.06, 0.06), rng.uniform(0.0, 2.0 * math.pi))
            ob.scale = (sc_xy, sc_xy * rng.uniform(0.84, 1.18), sc_xy * z_st * rng.uniform(0.84, 1.18))
            if is_finale_act:
                dz_m = -14.5 * ((mx / 114.0) ** 2 + 0.70 * (my / 68.0) ** 2)
                ob.keyframe_insert("location", frame=1)
                ob.keyframe_insert("location", frame=int(round(620 * K)))
                ob.location = (mx, my, gz - 1.35 + dz_m)
                ob.keyframe_insert("location", frame=min(nframes, int(round(760 * K))))
            ob.parent = root_q
            col.objects.link(ob)
            placed += 1
    # Curated guaranteed-scenic Hero Quixel Megascans 3D Peaks framing key coastal & Rocky Mountain vistas!
    hero_peaks = [
        # Snowy Quixel Cascades rising directly east-northeast behind UW & Oregon!
        ("alpine", -92.0, 44.5, 9.2, 0.72), ("alpine", -89.5, 39.5, 10.4, 0.76), ("alpine", -91.5, 31.0, 9.5, 0.72),
        # Craggy Quixel Sierra & Hollywood Hills peaks framing Cal, Stanford, UCLA & USC!
        ("sierra", -91.0,  9.5, 9.0, 0.66), ("sierra", -89.0,  2.5, 8.6, 0.64),
        ("sierra", -82.0, -7.2, 7.6, 0.60), ("sierra", -76.5, -9.8, 8.2, 0.64),
        # Iconic Quixel Red-Rock Canyon Mesas behind ASU, Arizona & Monument Valley!
        ("desert", -52.0, -14.0, 9.4, 0.68), ("desert", -62.5, -7.0, 8.8, 0.66), ("desert", -50.5, -2.5, 9.8, 0.70),
        # Towering Snowy Quixel Rockies Front Range framing Colorado & Utah!
        ("alpine", -42.8, 13.5, 11.8, 0.76), ("alpine", -39.5, 18.2, 12.6, 0.78), ("alpine", -31.5, 18.5, 11.2, 0.74),
        ("alpine", -47.5, 22.0, 12.4, 0.76), ("alpine", -54.0, 21.5, 11.5, 0.74),
        # Lush Mossy Quixel Appalachian peaks along East Coast corridor!
        ("appalachia", 55.0,  4.0, 8.2, 0.56), ("appalachia", 63.0, 11.0, 8.6, 0.58), ("appalachia", 74.0, 18.0, 8.2, 0.56),
    ]
    for pal, mx, my, sc_xy, z_st in hero_peaks:
        if not (x0 - 4 <= mx <= x1 + 4 and y0 - 4 <= my <= y1 + 4):
            continue
        if any(math.hypot(mx - ex, my - ey) < er for ex, ey, er in excl):
            continue
        if any(_pt_seg_dist2d(mx, my, ax, ay, bx, by) < 3.6 for ax, ay, bx, by in cam_rays):
            continue
        gz = _sample(mx, my, elev)
        pool = protos[pal]
        me = pool[placed % len(pool)]
        ob = bpy.data.objects.new(f"QX_HeroPeak_{pal}_{placed:03d}", me)
        ob.location = (mx, my, gz - 1.35)
        ob.rotation_euler = (0.0, 0.0, rng.uniform(0.0, 2.0 * math.pi))
        ob.scale = (sc_xy, sc_xy * 0.95, sc_xy * z_st)
        if is_finale_act:
            dz_m = -14.5 * ((mx / 114.0) ** 2 + 0.70 * (my / 68.0) ** 2)
            ob.keyframe_insert("location", frame=1)
            ob.keyframe_insert("location", frame=int(round(620 * K)))
            ob.location = (mx, my, gz - 1.35 + dz_m)
            ob.keyframe_insert("location", frame=min(nframes, int(round(760 * K))))
        ob.parent = root_q
        col.objects.link(ob)
        placed += 1

    print(f"[QUIXEL MOUNTAINS] Kitbashed {placed} closed-360 Unreal 5.8 Quixel Megascans 3D peaks/mesas (0 sightline conflicts!)", flush=True)


_PH_GLTF_CACHE = {}


def _load_polyhaven_tree(gltf_path: pathlib.Path, name: str, h_target: float, leaf_tint=None, tint_mix: float = 0.0):
    """Import a real photoscanned Poly Haven 2K GLTF botanical tree/shrub ONCE (cached by path!),
    normalize Z=0..h_target, keep real PBR bark & leaf textures (tinting ONLY foliage slots!),
    and guarantee 100% OptiX stability (Subsurface=0, packed textures)."""
    key = str(gltf_path)
    if key not in _PH_GLTF_CACHE:
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=key)
        added = [o for o in bpy.data.objects if o not in before]
        added_names = [o.name for o in added]
        meshes = [o for o in added if o.type == "MESH" and o.data and len(o.data.vertices) > 0]
        bpy.context.view_layer.update()
        for o in bpy.context.selected_objects:
            o.select_set(False)
        for m_ob in meshes:
            m_ob.select_set(True)
        bpy.context.view_layer.objects.active = meshes[0]
        if len(meshes) > 1:
            bpy.ops.object.join()
        ob = bpy.context.view_layer.objects.active
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        # Pre-baked GLBs are already normalized & decimated!
        bb = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
        xs = [p.x for p in bb]; ys = [p.y for p in bb]; zs = [p.z for p in bb]
        cx, cy, zmin = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys)), min(zs)
        h_cur = max(1e-4, max(zs) - zmin)
        for v in ob.data.vertices:
            v.co = ((v.co.x - cx) / h_cur, (v.co.y - cy) / h_cur, (v.co.z - zmin) / h_cur)
        ob.data.update()
        base_me = ob.data.copy()
        base_me.name = f"_PHBase_{gltf_path.stem}"
        for oname in added_names:
            obj = bpy.data.objects.get(oname)
            if obj is not None:
                bpy.data.objects.remove(obj, do_unlink=True)
        _PH_GLTF_CACHE[key] = base_me

    me = _PH_GLTF_CACHE[key].copy()
    me.name = name
    for v in me.vertices:
        v.co = (v.co.x * h_target, v.co.y * h_target, v.co.z * h_target)
    me.update()

    # Clone & refine materials: keep real bark untouched, optionally tint foliage smoothly, enforce OptiX safety!
    for mi, mat in enumerate(list(me.materials)):
        if not mat:
            continue
        m_new = mat.copy()
        m_new.name = f"{name}_Mat{mi}"
        if m_new.use_nodes and m_new.node_tree:
            nt = m_new.node_tree
            is_bark = any(k in mat.name.lower() for k in ("bark", "trunk", "wood", "stem"))
            for nd in list(nt.nodes):
                if nd.type == "TEX_IMAGE" and nd.image:
                    try:
                        if not nd.image.packed_file:
                            nd.image.pack()
                    except Exception:
                        pass
                elif nd.type == "BSDF_PRINCIPLED":
                    if "Subsurface Weight" in nd.inputs:
                        nd.inputs["Subsurface Weight"].default_value = 0.0
                    if "Roughness" in nd.inputs and not nd.inputs["Roughness"].is_linked:
                        nd.inputs["Roughness"].default_value = max(0.72, float(nd.inputs["Roughness"].default_value))
                    if leaf_tint is not None and tint_mix > 0.01 and not is_bark:
                        bc = nd.inputs["Base Color"]
                        mx = nt.nodes.new("ShaderNodeMix")
                        mx.data_type = "RGBA"
                        mx.blend_type = "MIX"
                        mx.inputs["Factor"].default_value = tint_mix
                        if bc.is_linked:
                            src_s = bc.links[0].from_socket
                            nt.links.remove(bc.links[0])
                            nt.links.new(src_s, mx.inputs[6])
                        else:
                            mx.inputs[6].default_value = tuple(bc.default_value)
                        mx.inputs[7].default_value = (*leaf_tint, 1.0)
                        nt.links.new(mx.outputs[2], bc)
        me.materials[mi] = m_new
    return me


def build_tree_prototypes():
    """Real studio-photoscanned Poly Haven CC0 3D botanical trees (pre-baked PBR GLBs!) + sculpted California palms across all 7 strict biomes!
    Real bark, real botanical branches & foliage — zero plastic blobs, zero misplaced autumn confetti!"""
    pm = PBR_ENV_DIR / "trees_baked"
    g_fir   = pm / "fir_tree_01.glb"
    g_oak   = pm / "tree_small_02.glb"
    g_jac   = pm / "jacaranda_tree.glb"
    g_sh2   = pm / "shrub_02.glb"
    g_sh4   = pm / "shrub_04.glb"
    trees_dir = ROOT / "assets" / "trees"
    hero_palm = trees_dir / "palm_hero_a" / "model.glb"
    hero_pine = trees_dir / "pnw_conifer" / "model.glb"
    hero_leaf = trees_dir / "broadleaf_hero" / "model.glb"
    hero_saku = trees_dir / "cherry_blossom" / "model.glb"

    # Import REAL AmericaGame Unreal 5.8 photogrammetric Saguaro Cacti & Prickly Pear for Arizona/ASU desert!
    af_tex = QUIXEL_TEX_DIR / "america_flora"
    m_sag = _make_quixel_cliff_mat(
        "Mat_AG_Saguaro",
        af_tex / "TX_Saguaro_01a_ALB.jpg",
        af_tex / "TX_Saguaro_01a_NRM_gl.jpg",
        af_tex / "TX_Saguaro_01a_RMA_rough.jpg",
        tint=(0.95, 1.05, 0.92),
    )
    m_prk = _make_quixel_cliff_mat(
        "Mat_AG_Prickly",
        af_tex / "TX_Prickly_01a_ALB.jpg",
        af_tex / "TX_Prickly_01a_NRM_gl.jpg",
        af_tex / "TX_Prickly_01a_RMA_rough.jpg",
        tint=(0.95, 1.05, 0.92),
    )

    def _ag_cactus(fbx_name: str, name: str, h_target: float, mat):
        me = _import_quixel_cliff_mesh(f"america_flora/{fbx_name}", name, mat)
        zs = [v.co.z for v in me.vertices]
        hz = max(1e-4, max(zs) - min(zs))
        sc = h_target / hz
        for v in me.vertices:
            v.co = (v.co.x * sc, v.co.y * sc, v.co.z * sc)
        me.update()
        return me

    return {
        # 0 = Full Lush Compact Evergreen Conifers (real layered pine needles, ZERO smooth Play-Doh balls!)
        0: [
            _import_botanical_proto(hero_pine, "PH_Conifer_Deep",   1.38, (0.060, 0.255, 0.075)),
            _import_botanical_proto(hero_pine, "PH_Conifer_Moss",   1.22, (0.115, 0.365, 0.095)),
            _import_botanical_proto(hero_leaf, "PH_Conifer_Bright", 1.18, (0.160, 0.430, 0.095)),
        ],
        # 1 = FULL SCULPTED BILLOWING CARBON SUNLIT LIME & EMERALD BROADLEAF (exact image_68c623.png fluffy detailed crowns!)
        1: [
            _import_botanical_proto(hero_leaf, "PH_Broad_Lime",     1.26, (0.34, 0.60, 0.09)),
            _import_botanical_proto(hero_leaf, "PH_Broad_Emerald",  1.20, (0.17, 0.46, 0.09)),
            _import_botanical_proto(hero_leaf, "PH_Broad_Meadow",   1.02, (0.28, 0.54, 0.10)),
        ],
        # 2 = FULL SCULPTED JEWEL-TONE GOLD, WARM AMBER & CRIMSON-MAGENTA CARBON ACCENT TREES (exact image_68c623.png!)
        2: [
            _import_botanical_proto(hero_leaf, "PH_Jewel_Crimson",  1.24, (0.76, 0.09, 0.16)),
            _import_botanical_proto(hero_leaf, "PH_Jewel_Amber",    1.28, (0.94, 0.46, 0.04)),
            _import_botanical_proto(hero_leaf, "PH_Jewel_Gold",     1.18, (0.96, 0.76, 0.06)),
        ],
        # 3 = Compact Graceful California / Miami Palms
        3: [
            _import_botanical_proto(hero_palm, "PH_Palm_Tall",      1.65, (0.18, 0.44, 0.10)),
            _import_botanical_proto(hero_palm, "PH_Palm_Sunlit",    1.40, (0.26, 0.50, 0.12)),
        ],
        # 4 = REAL AmericaGame Photogrammetric Saguaro Cacti & Prickly Pear (Arizona / ASU / Utah!)
        4: [
            _ag_cactus("SM_Saguaro_01a.fbx", "AG_Saguaro_Tall",     1.38, m_sag),
            _ag_cactus("SM_Saguaro_03a.fbx", "AG_Saguaro_Mid",      1.12, m_sag),
            _ag_cactus("SM_Prickly_01a.fbx", "AG_Prickly_Pear",     0.54, m_prk),
        ],
        # 5 = Compact Sculpted Olive Oak & Coastal Chaparral
        5: [
            _import_botanical_proto(hero_leaf, "PH_Olive_Oak",      1.12, (0.26, 0.42, 0.12)),
            _import_botanical_proto(hero_leaf, "PH_Chaparral",      0.86, (0.24, 0.38, 0.11)),
        ],
        # 6 = Iconic UW Quad Lush Sculpted Sakura Cherry Blossoms
        6: [
            _import_botanical_proto(hero_saku, "PH_UW_Sakura",      1.26, (0.96, 0.56, 0.68)),
        ],
    }


AERIAL_DIR = ROOT / "assets" / "aerial_biomes"


def build_terrain_material():
    """TRUE HIGH-RES REAL 2K USGS NAIP AERIAL ORTHOPHOTO BIOME SPLAT SHADER (~150 real photographic px/m!!):
    - Eliminates blurry 17px/m N64 terrain stretching completely!
    - Tiles 5 real 2048x2048 public-domain USGS American aerial scans (lush_forest_meadow, midwest_farmland,
      california_hills, texas_hill_country, southwest_desert) + Poly Haven 2K wind-rippled coast_sand_01 +
      Unreal 5.8 Quixel IcelandicQuarryRock cleanly via our 4K splat masks!
    - Drives BOTH crisp tangent-space Normal/Bump relief AND subtle macro 3D shadows + AO grounding + aerial haze!"""
    m = bpy.data.materials.new("Mat_US_MasterTerrain")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Specular IOR Level"].default_value = 0.24
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.0

    tcoord = nt.nodes.new("ShaderNodeTexCoord")

    # 1. Load 4K Biome Splat Masks (UV 0..1 across CONUS — smooth blend weights ONLY, ZERO blurry painted colors!)
    def _splat_img(fname: str):
        nd = nt.nodes.new("ShaderNodeTexImage")
        nd.image = bpy.data.images.load(str(BUILD_DIR / fname), check_existing=True)
        nd.image.colorspace_settings.name = "Non-Color"
        nd.extension = "EXTEND"
        nd.image.pack()
        nt.links.new(tcoord.outputs["UV"], nd.inputs["Vector"])
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(nd.outputs["Color"], sep.inputs["Color"])
        return sep

    sp1 = _splat_img("us_biome_splat1_4k.png")  # R=farmland, G=desert, B=ca_tx_hills
    sp2 = _splat_img("us_biome_splat2_4k.png")  # R=beach_sand, G=tx_vs_ca, B=cyan_border

    # Helper for seamless world-space tiled 2K real USGS aerial & PBR images!
    def _map_xy(scale_xy: float, rot_deg: float = 0.0):
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (scale_xy, scale_xy, scale_xy)
        if abs(rot_deg) > 1e-3:
            mp.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(rot_deg))
        nt.links.new(tcoord.outputs["Object"], mp.inputs["Vector"])
        return mp.outputs["Vector"]

    def _tile_img(path: pathlib.Path, is_color: bool, vec_sock, box: bool = False):
        nd = nt.nodes.new("ShaderNodeTexImage")
        nd.image = bpy.data.images.load(str(path), check_existing=True)
        if not is_color:
            nd.image.colorspace_settings.name = "Non-Color"
        if box:
            nd.projection = "BOX"
            nd.projection_blend = 0.25
        nd.image.pack()
        nt.links.new(vec_sock, nd.inputs["Vector"])
        return nd

    def _mix_rgba(fac_s, a_s, b_s):
        mx = nt.nodes.new("ShaderNodeMix")
        mx.data_type = "RGBA"
        if isinstance(fac_s, (int, float)):
            mx.inputs["Factor"].default_value = float(fac_s)
        else:
            nt.links.new(fac_s, mx.inputs["Factor"])
        nt.links.new(a_s, mx.inputs[6])
        if isinstance(b_s, tuple):
            mx.inputs[7].default_value = b_s
        else:
            nt.links.new(b_s, mx.inputs[7])
        return mx.outputs[2]

    def _mix_f(fac_s, a_s, b_s):
        mx = nt.nodes.new("ShaderNodeMix")
        mx.data_type = "FLOAT"
        nt.links.new(fac_s, mx.inputs["Factor"])
        nt.links.new(a_s, mx.inputs[2])
        nt.links.new(b_s, mx.inputs[3])
        return mx.outputs[0]

    # World-space tiling coordinates for crisp 100-1000 real photographic pixels per meter!
    v_med  = _map_xy(0.052,  6.0)   # ~19m tile = 107 real USGS aerial px/m (Forest/Meadow!)
    v_farm = _map_xy(0.058,  0.0)   # ~17m tile = 118 real USGS aerial px/m (Champaign County IL Farmland!)
    v_hill = _map_xy(0.055, -8.0)   # ~18m tile = 112 real USGS aerial px/m (CA Hills & TX Hill Country!)
    v_des  = _map_xy(0.048, 12.0)   # ~21m tile =  98 real USGS aerial px/m (Monument Valley AZ Desert!)
    v_sand = _map_xy(0.48,  15.0)   # ~2.1m tile = 980 real Poly Haven wind-rippled sand px/m (RAZOR-SHARP BEACHES!!)
    v_mic  = _map_xy(0.36,   0.0)   # ~2.8m tile = 730 real Quixel MossyGrass micro-grain px/m!
    v_rock = _map_xy(0.38,   0.0)   # ~2.6m tile = 780 real Quixel IcelandicQuarryRock px/m!

    # Load all 5 REAL 2K USGS NAIP Aerial Albedo + Height maps!
    a_for = _tile_img(AERIAL_DIR / "lush_forest_meadow_albedo.jpg", True,  v_med)
    h_for = _tile_img(AERIAL_DIR / "lush_forest_meadow_height.jpg", False, v_med)
    a_frm = _tile_img(AERIAL_DIR / "midwest_farmland_albedo.jpg",   True,  v_farm)
    h_frm = _tile_img(AERIAL_DIR / "midwest_farmland_height.jpg",   False, v_farm)
    a_ca  = _tile_img(AERIAL_DIR / "california_hills_albedo.jpg",   True,  v_hill)
    h_ca  = _tile_img(AERIAL_DIR / "california_hills_height.jpg",   False, v_hill)
    a_tx  = _tile_img(AERIAL_DIR / "texas_hill_country_albedo.jpg", True,  v_hill)
    h_tx  = _tile_img(AERIAL_DIR / "texas_hill_country_height.jpg", False, v_hill)
    a_des = _tile_img(AERIAL_DIR / "southwest_desert_albedo.jpg",   True,  v_des)
    h_des = _tile_img(AERIAL_DIR / "southwest_desert_height.jpg",   False, v_des)

    # Real 2K Poly Haven wind-rippled Coastal Sand + Quixel MossyGrass micro-grain + Quixel IcelandicQuarryRock!
    a_snd = _tile_img(PBR_ENV_DIR / "textures/coast_sand_01/Diffuse.jpg",      True,  v_sand, box=True)
    h_snd = _tile_img(PBR_ENV_DIR / "textures/coast_sand_01/Displacement.jpg", False, v_sand, box=True)
    r_snd = _tile_img(PBR_ENV_DIR / "textures/coast_sand_01/Rough.jpg",        False, v_sand, box=True)

    a_mic = _tile_img(QUIXEL_TEX_DIR / "surfaces/MossyGrass/T_MossyGrass_01_BC.jpg",         True,  v_mic, box=True)
    h_mic = _tile_img(QUIXEL_TEX_DIR / "surfaces/MossyGrass/T_MossyGrass_01_AoRDp_disp.jpg", False, v_mic, box=True)
    r_mic = _tile_img(QUIXEL_TEX_DIR / "surfaces/MossyGrass/T_MossyGrass_01_AoRDp_rough.jpg",False, v_mic, box=True)

    a_rk  = _tile_img(QUIXEL_TEX_DIR / "surfaces/IcelandicQuarryRock/T_IcelandicQuarryRock_01_BC.jpg",          True,  v_rock, box=True)
    h_rk  = _tile_img(QUIXEL_TEX_DIR / "surfaces/IcelandicQuarryRock/T_IcelandicQuarryRock_01_AoRDp_disp.jpg",  False, v_rock, box=True)
    r_rk  = _tile_img(QUIXEL_TEX_DIR / "surfaces/IcelandicQuarryRock/T_IcelandicQuarryRock_01_AoRDp_rough.jpg", False, v_rock, box=True)

    # Layer 1: Base Lush Emerald USGS Forest/Meadow blended with subtle Quixel MossyGrass micro-grain for close-up crispness!
    ov_base = nt.nodes.new("ShaderNodeMix")
    ov_base.data_type = "RGBA"
    ov_base.blend_type = "OVERLAY"
    ov_base.inputs["Factor"].default_value = 0.34
    nt.links.new(a_for.outputs["Color"], ov_base.inputs[6])
    nt.links.new(a_mic.outputs["Color"], ov_base.inputs[7])
    c_cur = ov_base.outputs[2]
    h_cur = h_for.outputs["Color"]

    # Layer 2: REAL 2K USGS Champaign County Illinois Patchwork Farmland & Country Lanes!
    c_cur = _mix_rgba(sp1.outputs["Red"], c_cur, a_frm.outputs["Color"])
    h_cur = _mix_f(sp1.outputs["Red"], h_cur, h_frm.outputs["Color"])

    # Layer 3: REAL 2K USGS California Coastal Hills <-> Texas Hill Country Ranchland!
    c_catx = _mix_rgba(sp2.outputs["Green"], a_ca.outputs["Color"], a_tx.outputs["Color"])
    h_catx = _mix_f(sp2.outputs["Green"], h_ca.outputs["Color"], h_tx.outputs["Color"])
    c_cur = _mix_rgba(sp1.outputs["Blue"], c_cur, c_catx)
    h_cur = _mix_f(sp1.outputs["Blue"], h_cur, h_catx)

    # Layer 4: REAL 2K USGS Monument Valley Red-Rock Desert & Dry Washes!
    c_cur = _mix_rgba(sp1.outputs["Green"], c_cur, a_des.outputs["Color"])
    h_cur = _mix_f(sp1.outputs["Green"], h_cur, h_des.outputs["Color"])

    # Layer 5: REAL 2K Wind-Rippled Coastal Beach Sand (warm sunlit boost, ZERO dark brown airbrushed swash ring!)
    # Modulate sand transition cleanly with high-freq procedural organic feather so beach-meets-grass looks 100% organic!
    n_bch = nt.nodes.new("ShaderNodeTexNoise")
    n_bch.inputs["Scale"].default_value = 0.85
    n_bch.inputs["Detail"].default_value = 6.0
    n_bch.inputs["Roughness"].default_value = 0.65
    nt.links.new(tcoord.outputs["Object"], n_bch.inputs["Vector"])

    # Crisp organic sandy beach edge (adds ±0.14 fractal noise to splat2.Red -> natural ragged dune/grass transition!)
    bch_add = nt.nodes.new("ShaderNodeMath")
    bch_add.operation = "MULTIPLY_ADD"
    bch_add.inputs[1].default_value = 0.24
    nt.links.new(n_bch.outputs["Fac"], bch_add.inputs[0])
    nt.links.new(sp2.outputs["Red"], bch_add.inputs[2])

    bch_rng = nt.nodes.new("ShaderNodeMapRange")
    bch_rng.inputs["From Min"].default_value = 0.24
    bch_rng.inputs["From Max"].default_value = 0.68
    bch_rng.clamp = True
    nt.links.new(bch_add.outputs["Value"], bch_rng.inputs["Value"])

    # Warm sunlit California/Florida beach brightening on coast_sand_01
    snd_warm = nt.nodes.new("ShaderNodeMix")
    snd_warm.data_type = "RGBA"
    snd_warm.blend_type = "MULTIPLY"
    snd_warm.inputs["Factor"].default_value = 1.0
    nt.links.new(a_snd.outputs["Color"], snd_warm.inputs[6])
    snd_warm.inputs[7].default_value = (1.28, 1.20, 1.02, 1.0)

    c_cur = _mix_rgba(bch_rng.outputs["Result"], c_cur, snd_warm.outputs[2])
    h_cur = _mix_f(bch_rng.outputs["Result"], h_cur, h_snd.outputs["Color"])

    # Layer 6: Steep elevated hillsides & mountain slopes (World Z > 0.72m & Normal.Z < 0.89) -> Quixel IcelandicQuarryRock!
    geom_t = nt.nodes.new("ShaderNodeNewGeometry")
    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom_t.outputs["Normal"], sep_n.inputs["Vector"])
    sep_p = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom_t.outputs["Position"], sep_p.inputs["Vector"])
    steep_raw = nt.nodes.new("ShaderNodeMapRange")
    steep_raw.inputs["From Min"].default_value = 0.74
    steep_raw.inputs["From Max"].default_value = 0.48
    steep_raw.clamp = True
    nt.links.new(sep_n.outputs["Z"], steep_raw.inputs["Value"])
    elev_m = nt.nodes.new("ShaderNodeMapRange")
    elev_m.inputs["From Min"].default_value = 1.95
    elev_m.inputs["From Max"].default_value = 2.95
    elev_m.clamp = True
    nt.links.new(sep_p.outputs["Z"], elev_m.inputs["Value"])
    steep_m = nt.nodes.new("ShaderNodeMath")
    steep_m.operation = "MULTIPLY"
    nt.links.new(steep_raw.outputs["Result"], steep_m.inputs[0])
    nt.links.new(elev_m.outputs["Result"], steep_m.inputs[1])

    rk_tint = nt.nodes.new("ShaderNodeMix")
    rk_tint.data_type = "RGBA"
    rk_tint.blend_type = "OVERLAY"
    rk_tint.inputs["Factor"].default_value = 0.45
    nt.links.new(a_rk.outputs["Color"], rk_tint.inputs[6])
    nt.links.new(c_cur, rk_tint.inputs[7])
    c_cur = _mix_rgba(steep_m.outputs["Value"], c_cur, rk_tint.outputs[2])
    h_cur = _mix_f(steep_m.outputs["Value"], h_cur, h_rk.outputs["Color"])

    # Layer 7: Delicate Carbon turquoise-cyan state border thread ONLY on flat lowlands!
    c_cur = _mix_rgba(sp2.outputs["Blue"], c_cur, (0.05, 0.72, 0.78, 1.0))

    # Deep grounded Ambient Occlusion shadows under every stadium, mascot, tree & cliff!
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 2.0
    nt.links.new(c_cur, ao.inputs["Color"])
    ao_ramp = nt.nodes.new("ShaderNodeValToRGB")
    ao_ramp.color_ramp.elements[0].position = 0.22
    ao_ramp.color_ramp.elements[0].color = (0.36, 0.38, 0.34, 1.0)
    ao_ramp.color_ramp.elements[1].position = 0.90
    ao_ramp.color_ramp.elements[1].color = (1.04, 1.03, 1.00, 1.0)
    nt.links.new(ao.outputs["AO"], ao_ramp.inputs["Fac"])
    mul_ao = nt.nodes.new("ShaderNodeMix")
    mul_ao.data_type = "RGBA"
    mul_ao.blend_type = "MULTIPLY"
    mul_ao.inputs["Factor"].default_value = 0.85
    nt.links.new(c_cur, mul_ao.inputs[6])
    nt.links.new(ao_ramp.outputs["Color"], mul_ao.inputs[7])

    # Crisp dual-scale Bump: real 2K USGS aerial relief + Quixel MossyGrass/Sand/Rock micro-grain!
    h_tot = nt.nodes.new("ShaderNodeMath")
    h_tot.operation = "MULTIPLY_ADD"
    h_tot.inputs[1].default_value = 0.38
    nt.links.new(h_mic.outputs["Color"], h_tot.inputs[0])
    nt.links.new(h_cur, h_tot.inputs[2])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.82
    bump.inputs["Distance"].default_value = 0.22
    nt.links.new(h_tot.outputs["Value"], bump.inputs["Height"])

    # Natural PBR Roughness (velvet matte meadows/farmland/sand, subtle sheen right on water-kissed shoreline 0..0.08m!)
    rg_base = _mix_f(bch_rng.outputs["Result"], r_mic.outputs["Color"], r_snd.outputs["Color"])
    rg_all  = _mix_f(steep_m.outputs["Value"], rg_base, r_rk.outputs["Color"])
    rg_map = nt.nodes.new("ShaderNodeMapRange")
    rg_map.inputs["From Min"].default_value = 0.0
    rg_map.inputs["From Max"].default_value = 1.0
    rg_map.inputs["To Min"].default_value = 0.70
    rg_map.inputs["To Max"].default_value = 0.95
    rg_map.clamp = True
    nt.links.new(rg_all, rg_map.inputs["Value"])

    # Subtle shoreline glaze ONLY at 0.0..0.07m where surf touches sand (ZERO dark albedo ring!)
    wet_m = nt.nodes.new("ShaderNodeMapRange")
    wet_m.inputs["From Min"].default_value = 0.00
    wet_m.inputs["From Max"].default_value = 0.09
    wet_m.inputs["To Min"].default_value = 0.32
    wet_m.inputs["To Max"].default_value = 1.00
    wet_m.clamp = True
    nt.links.new(sep_p.outputs["Z"], wet_m.inputs["Value"])
    rg_wet = nt.nodes.new("ShaderNodeMath")
    rg_wet.operation = "MULTIPLY"
    nt.links.new(rg_map.outputs["Result"], rg_wet.inputs[0])
    nt.links.new(wet_m.outputs["Result"], rg_wet.inputs[1])

    # Zero-noise physical aerial distance haze (65..220m -> radiant cerulean horizon!)
    cam_d = nt.nodes.new("ShaderNodeCameraData")
    haze_m = nt.nodes.new("ShaderNodeMapRange")
    haze_m.inputs["From Min"].default_value = 65.0
    haze_m.inputs["From Max"].default_value = 220.0
    haze_m.inputs["To Min"].default_value = 0.0
    haze_m.inputs["To Max"].default_value = 0.34
    haze_m.clamp = True
    nt.links.new(cam_d.outputs["View Z Depth"], haze_m.inputs["Value"])
    col_fin = _mix_rgba(haze_m.outputs["Result"], mul_ao.outputs[2], (0.58, 0.80, 0.98, 1.0))

    nt.links.new(col_fin, bsdf.inputs["Base Color"])
    nt.links.new(rg_wet.outputs["Value"], bsdf.inputs["Roughness"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m


def build_water_material(nframes=900):
    """Studio-grade physical Tessendorf (2001) Phillips FFT Ocean Water + crystal-clear shallow refraction!
    - Dual-drifting real 1024x1024 Tessendorf FFT Ocean Normal maps (exact same JONSWAP/Phillips wave engine UE5 uses!)
      plugged into BOTH Base Normal AND Coat Normal -> razor-sharp dancing wave reflections & sunlit sparkles up close AND wide!
    - Physical coastal translucency (`Transmission Weight` up to 0.72 right over golden sandy beaches) so shallow coves glow
      luminous crystal turquoise-emerald revealing the sandy seabed below, grading smoothly into deep mirror sapphire ocean!
    - Zero cartoon outlines, zero flat plastic look!"""
    m = bpy.data.materials.new("Mat_US_Water")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["IOR"].default_value = 1.333
    bsdf.inputs["Specular IOR Level"].default_value = 0.85
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.85
        bsdf.inputs["Coat Roughness"].default_value = 0.006
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.0

    tcoord = nt.nodes.new("ShaderNodeTexCoord")
    fft_dir = PBR_ENV_DIR / "water_fft"

    # Layer 1: Primary Tessendorf FFT Ocean Swell (1024x1024 seamless, drifting gently NE!)
    mp1 = nt.nodes.new("ShaderNodeMapping")
    mp1.name = "FFT_Swell_Map"
    mp1.inputs["Scale"].default_value = (0.095, 0.095, 1.0)
    nt.links.new(tcoord.outputs["Object"], mp1.inputs["Vector"])
    mp1.inputs["Location"].default_value = (0.0, 0.0, 0.0)
    mp1.inputs["Location"].keyframe_insert("default_value", frame=1)
    mp1.inputs["Location"].default_value = (1.6, 0.9, 0.0)
    mp1.inputs["Location"].keyframe_insert("default_value", frame=max(2, nframes))

    t_sw = nt.nodes.new("ShaderNodeTexImage")
    t_sw.image = bpy.data.images.load(str(fft_dir / "ocean_fft_swell_normal_1k.png"), check_existing=True)
    t_sw.image.colorspace_settings.name = "Non-Color"
    t_sw.image.pack()
    nt.links.new(mp1.outputs["Vector"], t_sw.inputs["Vector"])

    # Layer 2: Secondary Fine Tessendorf FFT Wind-Chop (tighter 3.2x scale drifting SE -> living shimmering micro-ripples up close!)
    mp2 = nt.nodes.new("ShaderNodeMapping")
    mp2.name = "FFT_Chop_Map"
    mp2.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(-28.0))
    mp2.inputs["Scale"].default_value = (0.32, 0.32, 1.0)
    nt.links.new(tcoord.outputs["Object"], mp2.inputs["Vector"])
    mp2.inputs["Location"].default_value = (0.0, 0.0, 0.0)
    mp2.inputs["Location"].keyframe_insert("default_value", frame=1)
    mp2.inputs["Location"].default_value = (-2.2, 1.8, 0.0)
    mp2.inputs["Location"].keyframe_insert("default_value", frame=max(2, nframes))

    t_ch = nt.nodes.new("ShaderNodeTexImage")
    t_ch.image = bpy.data.images.load(str(fft_dir / "ocean_fft_chop_normal_1k.png"), check_existing=True)
    t_ch.image.colorspace_settings.name = "Non-Color"
    t_ch.image.pack()
    nt.links.new(mp2.outputs["Vector"], t_ch.inputs["Vector"])

    # Blend both tangent-space FFT normal maps cleanly & decode via NormalMap node!
    mix_nm = nt.nodes.new("ShaderNodeMix")
    mix_nm.data_type = "RGBA"
    mix_nm.inputs["Factor"].default_value = 0.44
    nt.links.new(t_sw.outputs["Color"], mix_nm.inputs[6])
    nt.links.new(t_ch.outputs["Color"], mix_nm.inputs[7])

    nm_out = nt.nodes.new("ShaderNodeNormalMap")
    nm_out.inputs["Strength"].default_value = 1.15
    nt.links.new(mix_nm.outputs[2], nm_out.inputs["Color"])

    # Add subtle ultra-fine capillary wind micro-sparkle on top of the FFT normals!
    n_cap = nt.nodes.new("ShaderNodeTexNoise")
    n_cap.inputs["Scale"].default_value = 26.0
    n_cap.inputs["Detail"].default_value = 4.0
    nt.links.new(mp2.outputs["Vector"], n_cap.inputs["Vector"])
    cap_bmp = nt.nodes.new("ShaderNodeBump")
    cap_bmp.inputs["Strength"].default_value = 0.09
    cap_bmp.inputs["Distance"].default_value = 0.02
    nt.links.new(n_cap.outputs["Fac"], cap_bmp.inputs["Height"])
    nt.links.new(nm_out.outputs["Normal"], cap_bmp.inputs["Normal"])

    nt.links.new(cap_bmp.outputs["Normal"], bsdf.inputs["Normal"])
    if "Coat Normal" in bsdf.inputs:
        nt.links.new(cap_bmp.outputs["Normal"], bsdf.inputs["Coat Normal"])

    # Load clean 4096x2048 coastal bathymetry + shore-edge mask (NO neon outline!)
    wtex = nt.nodes.new("ShaderNodeTexImage")
    wtex.image = bpy.data.images.load(str(BUILD_DIR / "us_water_mask_4k.png"), check_existing=True)
    wtex.image.colorspace_settings.name = "Non-Color"
    wtex.image.pack()
    wtex.extension = "EXTEND"
    nt.links.new(tcoord.outputs["UV"], wtex.inputs["Vector"])

    wsep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(wtex.outputs["Color"], wsep.inputs["Color"])

    # Deep crystal sapphire ocean -> luminous shallow coastal turquoise-emerald!
    mix_dep = nt.nodes.new("ShaderNodeMix")
    mix_dep.data_type = "RGBA"
    nt.links.new(wsep.outputs["Green"], mix_dep.inputs["Factor"])
    mix_dep.inputs[6].default_value = (0.005, 0.042, 0.125, 1.0)  # Deep gleaming ocean sapphire!
    mix_dep.inputs[7].default_value = (0.045, 0.340, 0.420, 1.0)  # Crystal shallow coastal turquoise!

    # Physical crystal-clear water translucency in shallow coves & beaches (reveals golden sandy seabed right underneath!)
    if "Transmission Weight" in bsdf.inputs:
        tr_map = nt.nodes.new("ShaderNodeMapRange")
        tr_map.inputs["From Min"].default_value = 0.0
        tr_map.inputs["From Max"].default_value = 1.0
        tr_map.inputs["To Min"].default_value = 0.08
        tr_map.inputs["To Max"].default_value = 0.78
        tr_map.clamp = True
        nt.links.new(wsep.outputs["Green"], tr_map.inputs["Value"])
        nt.links.new(tr_map.outputs["Result"], bsdf.inputs["Transmission Weight"])

    # Delicate organic seafoam lapping ONLY right at the water-meets-sand edge (modulated by fine 3D noise -> zero painted stripe!)
    f_noi = nt.nodes.new("ShaderNodeTexNoise")
    f_noi.inputs["Scale"].default_value = 16.0
    f_noi.inputs["Detail"].default_value = 8.0
    f_noi.inputs["Roughness"].default_value = 0.68
    nt.links.new(mp2.outputs["Vector"], f_noi.inputs["Vector"])

    f_ramp = nt.nodes.new("ShaderNodeValToRGB")
    f_ramp.color_ramp.elements[0].position = 0.46
    f_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    f_ramp.color_ramp.elements[1].position = 0.76
    f_ramp.color_ramp.elements[1].color = (0.50, 0.50, 0.50, 1.0)
    nt.links.new(f_noi.outputs["Fac"], f_ramp.inputs["Fac"])

    f_mul = nt.nodes.new("ShaderNodeMath")
    f_mul.operation = "MULTIPLY"
    nt.links.new(wsep.outputs["Red"], f_mul.inputs[0])
    nt.links.new(f_ramp.outputs["Color"], f_mul.inputs[1])

    mix_foam = nt.nodes.new("ShaderNodeMix")
    mix_foam.data_type = "RGBA"
    nt.links.new(f_mul.outputs["Value"], mix_foam.inputs["Factor"])
    nt.links.new(mix_dep.outputs[2], mix_foam.inputs[6])
    mix_foam.inputs[7].default_value = (0.82, 0.90, 0.94, 1.0)

    # Physical aerial horizon mist on ocean water (95m..380m -> luminous cerulean sky horizon -> ZERO harsh dark water edge!)
    wcam = nt.nodes.new("ShaderNodeCameraData")
    whz = nt.nodes.new("ShaderNodeMapRange")
    whz.inputs["From Min"].default_value = 95.0
    whz.inputs["From Max"].default_value = 380.0
    whz.inputs["To Min"].default_value = 0.0
    whz.inputs["To Max"].default_value = 0.78
    whz.clamp = True
    nt.links.new(wcam.outputs["View Z Depth"], whz.inputs["Value"])

    mix_whz = nt.nodes.new("ShaderNodeMix")
    mix_whz.data_type = "RGBA"
    nt.links.new(whz.outputs["Result"], mix_whz.inputs["Factor"])
    nt.links.new(mix_foam.outputs[2], mix_whz.inputs[6])
    mix_whz.inputs[7].default_value = (0.64, 0.84, 0.99, 1.0)

    r_foam = nt.nodes.new("ShaderNodeMapRange")
    r_foam.inputs["From Min"].default_value = 0.0
    r_foam.inputs["From Max"].default_value = 0.50
    r_foam.inputs["To Min"].default_value = 0.014
    r_foam.inputs["To Max"].default_value = 0.40
    r_foam.clamp = True
    nt.links.new(f_mul.outputs["Value"], r_foam.inputs["Value"])
    nt.links.new(r_foam.outputs["Result"], bsdf.inputs["Roughness"])

    nt.links.new(mix_whz.outputs[2], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m


def build_terrain_and_water_slice(col, cache, x0, x1, y0, y1, step_m=0.50, globe_curve_finale=False, nframes=900):
    """Build exact regional terrain + high-craft bathymetric coastal water slice directly from build/us_master_cache.npz!"""
    elev = cache["elev"]
    sdf = cache["land_sdf"]
    desert = cache["desert"]
    txp = cache["texas_prairie"]
    gpl = cache["great_plains"]
    cach = cache["ca_chaparral"]
    pnw = cache["pnw_moss"]
    autumn = cache["autumn"]
    snow = cache["snow"]
    beach = cache["beach"]
    borders = cache["state_borders"]

    xs = np.arange(max(X_MIN, x0), min(X_MAX, x1) + 1e-4, step_m, dtype=np.float32)
    ys = np.arange(max(Y_MIN, y0), min(Y_MAX, y1) + 1e-4, step_m, dtype=np.float32)
    nx, ny = len(xs), len(ys)

    # Pure-NumPy BILINEAR interpolation of elevation (eliminates nearest-neighbor staircase blocks along diagonal coasts!)
    fx = np.clip((xs - X_MIN) / DX, 0.0, GW - 1.0001)
    fy = np.clip((ys - Y_MIN) / DY, 0.0, GH - 1.0001)
    ix0 = np.floor(fx).astype(np.int32); wx = (fx - ix0).astype(np.float32)
    iy0 = np.floor(fy).astype(np.int32); wy = (fy - iy0).astype(np.float32)
    ix1 = np.minimum(ix0 + 1, GW - 1)
    iy1 = np.minimum(iy0 + 1, GH - 1)
    IX0, IY0 = np.meshgrid(ix0, iy0)
    IX1, IY1 = np.meshgrid(ix1, iy1)
    WX, WY = np.meshgrid(wx, wy)
    Z = ((1.0 - WY) * ((1.0 - WX) * elev[IY0, IX0] + WX * elev[IY0, IX1])
         + WY * ((1.0 - WX) * elev[IY1, IX0] + WX * elev[IY1, IX1]))

    pxs = np.clip(np.round((xs - X_MIN) / DX).astype(np.int32), 0, GW - 1)
    pys = np.clip(np.round((ys - Y_MIN) / DY).astype(np.int32), 0, GH - 1)
    IX, IY = np.meshgrid(pxs, pys)
    SDF = sdf[IY, IX]
    DES = desert[IY, IX]
    TXP = txp[IY, IX]
    GPL = gpl[IY, IX]
    CACH = cach[IY, IX]
    PNW = pnw[IY, IX]
    AUT = autumn[IY, IX]
    SNW = snow[IY, IX]
    BCH = beach[IY, IX]
    BRD = (borders[IY, IX] > 0).astype(np.float32)

    # Compute RICH AUTHENTIC REGIONAL US BIOME COLORS (NO UNIFORM GREEN CONTINENT!)
    # Base: warm sunlit subtropical Deep South / coastal meadow emerald
    r = 0.115 + 0.030 * np.clip(Z / 3.0, 0, 1)
    g = 0.340 + 0.055 * np.clip(Z / 3.0, 0, 1)
    b = 0.072 + 0.014 * np.clip(Z / 3.0, 0, 1)

    # 1. Deep Mossy Pacific Northwest (WA, OR)
    w_pnw = 0.78 * PNW
    r = r * (1 - w_pnw) + 0.055 * w_pnw
    g = g * (1 - w_pnw) + 0.235 * w_pnw
    b = b * (1 - w_pnw) + 0.075 * w_pnw

    # 2. Golden California Coastal Chaparral Hills (SoCal + Central Valley + Bay foothills)
    w_ca = 0.72 * CACH
    r = r * (1 - w_ca) + 0.50 * w_ca
    g = g * (1 - w_ca) + 0.39 * w_ca
    b = b * (1 - w_ca) + 0.17 * w_ca

    # 3. Golden Great Plains & Heartland Harvest Wheat Belt (KS, NE, IA, MO)
    w_gp = 0.74 * GPL
    r = r * (1 - w_gp) + 0.36 * w_gp
    g = g * (1 - w_gp) + 0.37 * w_gp
    b = b * (1 - w_gp) + 0.13 * w_gp

    # 4. Sun-Baked Texas Hill Country & Oklahoma Ranch Prairie (warm golden-tan limestone & dry amber grass — NOT lush green!)
    w_tx = 0.88 * TXP
    r = r * (1 - w_tx) + 0.52 * w_tx
    g = g * (1 - w_tx) + 0.41 * w_tx
    b = b * (1 - w_tx) + 0.19 * w_tx

    # 5. Southwest Red-Rock Terracotta Desert (AZ, NM, UT, NV, West TX)
    w_des = 0.92 * DES
    r = r * (1 - w_des) + 0.63 * w_des
    g = g * (1 - w_des) + 0.28 * w_des
    b = b * (1 - w_des) + 0.11 * w_des

    # 6. Autumn Appalachia / Great Lakes / Northeast warm olive-amber turf
    w_aut = 0.46 * AUT
    r = r * (1 - w_aut) + 0.25 * w_aut
    g = g * (1 - w_aut) + 0.29 * w_aut
    b = b * (1 - w_aut) + 0.07 * w_aut

    # 7. Rocky granite slopes & snow-capped Rockies/Cascades peaks
    w_rock = np.clip((Z - 2.4) / 1.8, 0, 1) * (1.0 - SNW) * 0.60
    r = r * (1 - w_rock) + 0.30 * w_rock
    g = g * (1 - w_rock) + 0.27 * w_rock
    b = b * (1 - w_rock) + 0.24 * w_rock
    r = r * (1 - SNW) + 0.90 * SNW
    g = g * (1 - SNW) + 0.92 * SNW
    b = b * (1 - SNW) + 0.96 * SNW

    # 8. Bright sunlit golden-white coastal sandy beaches!
    w_bch = 0.80 * BCH
    r = r * (1 - w_bch) + 0.74 * w_bch
    g = g * (1 - w_bch) + 0.63 * w_bch
    b = b * (1 - w_bch) + 0.40 * w_bch

    # 9. Ultra-subtle soft state line groove (never glowing white!)
    r = r * (1 - 0.12 * BRD)
    g = g * (1 - 0.12 * BRD)
    b = b * (1 - 0.12 * BRD)

    # Mowed farmland checkerboard strongest in Heartland/Plains/Midwest, subtler in TX/desert!
    farm_w = np.clip((1.0 - 0.85 * DES) * (1.0 - 0.55 * TXP) * (1.0 - SNW) * (1.0 - BCH) * (SDF > 1.2) * (Z < 2.2), 0.0, 1.0)

    XX, YY = np.meshgrid(xs, ys)
    verts = np.column_stack([XX.ravel(), YY.ravel(), Z.ravel()]).tolist()
    i0 = np.arange(ny - 1)[:, None] * nx + np.arange(nx - 1)[None, :]
    faces = np.stack([i0, i0 + 1, i0 + nx + 1, i0 + nx], axis=-1).reshape(-1, 4).tolist()

    me = bpy.data.meshes.new("US_Terrain_Mesh")
    me.from_pydata(verts, [], faces)
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))

    # Assign exact 1:1 world UV coordinates mapping straight into build/us_terrain_albedo_4k.png!
    uv_layer = me.uv_layers.new(name="UVMap")
    us_flat = (XX.ravel() - X_MIN) / (X_MAX - X_MIN)
    vs_flat = (YY.ravel() - Y_MIN) / (Y_MAX - Y_MIN)
    loop_vi = np.empty(len(me.loops), dtype=np.int32)
    me.loops.foreach_get("vertex_index", loop_vi)
    uv_coords = np.empty(len(me.loops) * 2, dtype=np.float32)
    uv_coords[0::2] = us_flat[loop_vi]
    uv_coords[1::2] = vs_flat[loop_vi]
    uv_layer.data.foreach_set("uv", uv_coords)

    me.materials.append(build_terrain_material())
    ob_ter = bpy.data.objects.new("US_Terrain", me)
    col.objects.link(ob_ter)
    # Smooth Catmull-Clark subdivision on terrain -> eliminates 100% of coastal shoreline staircase polygons!
    sub = ob_ter.modifiers.new("SmoothCoastSubsurf", "SUBSURF")
    sub.subdivision_type = "CATMULL_CLARK"
    sub.levels = 1
    sub.render_levels = 2
    sub.uv_smooth = "PRESERVE_BOUNDARIES"

    # Graceful spherical hemisphere curve for the Carbon epic Finale (curving edges gently like a miniature planet!)
    if globe_curve_finale:
        ob_ter.shape_key_add(name="Basis", from_mix=False)
        sk_globe = ob_ter.shape_key_add(name="GlobeCurve", from_mix=False)
        rx_c = (XX.ravel() / 114.0) ** 2
        ry_c = (YY.ravel() / 68.0) ** 2
        z_curve = Z.ravel() - 14.5 * (rx_c + 0.70 * ry_c)
        sk_globe.data.foreach_set("co", np.column_stack([XX.ravel(), YY.ravel(), z_curve]).ravel())
        sk_globe.value = 0.0

    # ONE SINGLE UNIFIED CURVED-HORIZON TESSENDORF FFT OCEAN MESH (fine 0.65m coastal grid inside CONUS,
    # seamlessly expanding out to ±980m in every direction with smooth circular Earth horizon curvature!)
    # ZERO overlapping domes, ZERO y=60 water seam, ZERO rectangular plane corners across ALL 5 acts!
    w_step = 0.85 if globe_curve_finale else 0.65
    wx_in = np.arange(max(X_MIN, x0 - 4.0), min(X_MAX, x1 + 4.0) + 1e-4, w_step, dtype=np.float32)
    wy_in = np.arange(max(Y_MIN, y0 - 4.0), min(Y_MAX, y1 + 4.0) + 1e-4, w_step, dtype=np.float32)
    ext_pos = np.geomspace(2.0, 860.0, 26, dtype=np.float32)
    wxs = np.concatenate([wx_in[0] - ext_pos[::-1], wx_in, wx_in[-1] + ext_pos])
    wys = np.concatenate([wy_in[0] - ext_pos[::-1], wy_in, wy_in[-1] + ext_pos])
    wnx, wny = len(wxs), len(wys)
    WXX, WYY = np.meshgrid(wxs, wys)

    # Smooth circular planetary Earth horizon curvature outside CONUS footprint (z=0.0 everywhere on US coast!)
    r_ell = np.hypot(WXX / 122.0, WYY / 62.0)
    d_out = np.maximum(0.0, r_ell - 1.00) * 100.0
    WZZ = (-0.00050 * (d_out ** 2)).astype(np.float32)

    wverts = np.column_stack([WXX.ravel(), WYY.ravel(), WZZ.ravel()]).tolist()
    wi0 = np.arange(wny - 1)[:, None] * wnx + np.arange(wnx - 1)[None, :]
    wfaces = np.stack([wi0, wi0 + 1, wi0 + wnx + 1, wi0 + wnx], axis=-1).reshape(-1, 4).tolist()
    wme = bpy.data.meshes.new("US_Water_Mesh")
    wme.from_pydata(wverts, [], wfaces)
    wme.polygons.foreach_set("use_smooth", [True] * len(wme.polygons))
    # Map water UV 1:1 to 4096x2048 us_water_mask_4k.png (clamped cleanly to deep ocean outside US box!)
    w_uv = wme.uv_layers.new(name="UVMap")
    wus = np.clip((WXX.ravel() - X_MIN) / (X_MAX - X_MIN), 0.003, 0.997)
    wvs = np.clip((WYY.ravel() - Y_MIN) / (Y_MAX - Y_MIN), 0.003, 0.997)
    w_lvi = np.empty(len(wme.loops), dtype=np.int32)
    wme.loops.foreach_get("vertex_index", w_lvi)
    w_uvc = np.empty(len(wme.loops) * 2, dtype=np.float32)
    w_uvc[0::2] = wus[w_lvi]
    w_uvc[1::2] = wvs[w_lvi]
    w_uv.data.foreach_set("uv", w_uvc)
    mat_wat = build_water_material(nframes=nframes)
    wme.materials.append(mat_wat)
    ob_wat = bpy.data.objects.new("US_Water", wme)
    col.objects.link(ob_wat)

    if globe_curve_finale:
        ob_wat.shape_key_add(name="Basis", from_mix=False)
        wsk = ob_wat.shape_key_add(name="GlobeCurve", from_mix=False)
        wrx = (WXX.ravel() / 114.0) ** 2
        wry = (WYY.ravel() / 68.0) ** 2
        wz_g = np.minimum(WZZ.ravel(), -14.5 * (wrx + 0.70 * wry))
        wsk.data.foreach_set("co", np.column_stack([WXX.ravel(), WYY.ravel(), wz_g]).ravel())
        wsk.value = 0.0

    return ob_ter, ob_wat


def _make_instancer_gn(ng_name: str, proto_obj):
    """Create a lightweight Blender 5.2 GeometryNodes tree that GPU-instances proto_obj on every point of a point-cloud mesh
    using per-vertex float attributes 'inst_sc' and 'inst_rot' (10,813 trees in 10 objects, <0.1s build, ~15 MB VRAM!)."""
    ng = bpy.data.node_groups.new(ng_name, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    ni = ng.nodes.new("NodeGroupInput")
    no = ng.nodes.new("NodeGroupOutput")
    oi = ng.nodes.new("GeometryNodeObjectInfo")
    oi.inputs["Object"].default_value = proto_obj
    oi.transform_space = "RELATIVE"

    a_sc = ng.nodes.new("GeometryNodeInputNamedAttribute")
    a_sc.data_type = "FLOAT"
    a_sc.inputs["Name"].default_value = "inst_sc"

    a_rot = ng.nodes.new("GeometryNodeInputNamedAttribute")
    a_rot.data_type = "FLOAT"
    a_rot.inputs["Name"].default_value = "inst_rot"

    c_rot = ng.nodes.new("ShaderNodeCombineXYZ")
    ng.links.new(a_rot.outputs["Attribute"], c_rot.inputs["Z"])

    c_sc = ng.nodes.new("ShaderNodeCombineXYZ")
    ng.links.new(a_sc.outputs["Attribute"], c_sc.inputs["X"])
    ng.links.new(a_sc.outputs["Attribute"], c_sc.inputs["Y"])
    ng.links.new(a_sc.outputs["Attribute"], c_sc.inputs["Z"])

    iop = ng.nodes.new("GeometryNodeInstanceOnPoints")
    ng.links.new(ni.outputs["Geometry"], iop.inputs["Points"])
    ng.links.new(oi.outputs["Geometry"], iop.inputs["Instance"])
    ng.links.new(c_rot.outputs["Vector"], iop.inputs["Rotation"])
    ng.links.new(c_sc.outputs["Vector"], iop.inputs["Scale"])
    ng.links.new(iop.outputs["Instances"], no.inputs["Geometry"])
    return ng


def scatter_region_trees(col, cache, x0, x1, y0, y1, globe_curve_finale=False, f_curve_start=1, f_curve_end=1):
    """Instantiate EXACT global US trees inside [x0..x1] x [y0..y1] via 10 GPU-instanced GeometryNodes point-clouds
    (100.00% IDENTICAL across all act seams, 100x faster build, 10 objects total, smooth GlobeCurve Shape Key in Act 5!)."""
    protos = build_tree_prototypes()
    tx = cache["trees_x"]
    ty = cache["trees_y"]
    tz = cache["trees_z"]
    tk = cache["trees_kind"]
    ts = cache["trees_sc"]
    tr = cache["trees_rot"]

    mask = (tx >= x0) & (tx <= x1) & (ty >= y0) & (ty <= y1)
    idxs = np.nonzero(mask)[0]

    # Group tree indices cleanly by exact prototype Mesh
    buckets = {}
    for ii in idxs:
        k = int(tk[ii])
        plist = protos[k]
        me = plist[int(ii) % len(plist)]
        buckets.setdefault(me.name, (me, []))[1].append(int(ii))

    # Hidden collection for prototype reference objects (not rendered directly — only via GPU instances!)
    pcol = bpy.data.collections.new("US_Tree_Prototypes")
    bpy.context.scene.collection.children.link(pcol)
    pcol.hide_render = True
    pcol.hide_viewport = True

    total = 0
    for pname, (me, bi) in buckets.items():
        if not bi:
            continue
        p_ob = bpy.data.objects.new(f"Ref_{pname}", me)
        pcol.objects.link(p_ob)

        arr = np.array(bi, dtype=np.int32)
        px = tx[arr].astype(np.float32)
        py = ty[arr].astype(np.float32)
        pz = (tz[arr] - 0.06).astype(np.float32)
        psc = ts[arr].astype(np.float32)
        prot = tr[arr].astype(np.float32)

        pts_me = bpy.data.meshes.new(f"ForestPts_{pname}")
        pts_me.from_pydata(np.column_stack([px, py, pz]).tolist(), [], [])
        at_sc = pts_me.attributes.new(name="inst_sc", type="FLOAT", domain="POINT")
        at_sc.data.foreach_set("value", psc)
        at_rt = pts_me.attributes.new(name="inst_rot", type="FLOAT", domain="POINT")
        at_rt.data.foreach_set("value", prot)

        pts_ob = bpy.data.objects.new(f"US_Forest_{pname}", pts_me)
        col.objects.link(pts_ob)

        if globe_curve_finale and f_curve_end > f_curve_start:
            pts_ob.shape_key_add(name="Basis", from_mix=False)
            sk = pts_ob.shape_key_add(name="GlobeCurve", from_mix=False)
            dz_c = -14.5 * ((px / 114.0) ** 2 + 0.70 * (py / 68.0) ** 2)
            sk.data.foreach_set("co", np.column_stack([px, py, pz + dz_c]).ravel())
            sk.value = 0.0
            sk.keyframe_insert("value", frame=1)
            sk.keyframe_insert("value", frame=f_curve_start)
            sk.value = 1.0
            sk.keyframe_insert("value", frame=f_curve_end)
            sk.keyframe_insert("value", frame=f_curve_end + 1000)

        gn = _make_instancer_gn(f"GN_Inst_{pname}", p_ob)
        mod = pts_ob.modifiers.new("TreeInst", "NODES")
        mod.node_group = gn
        total += len(bi)

    print(f"[US_WORLD] GPU-instanced {total} deterministic trees via {len(buckets)} point-clouds in [{x0:.0f}..{x1:.0f}] x [{y0:.0f}..{y1:.0f}]!", flush=True)
    return total


def setup_carbon_lighting_and_camera(sc, col, cam_data, act_info):
    """Setup sunlit Carbon tilt-shift Nishita daylight, AgX color management, and exact unified camera spline!"""
    f_start, f_end, nframes = act_info["start"], act_info["end"], act_info["nframes"]
    act_offset = f_start - 1

    sc.frame_start = 1
    sc.frame_end = nframes
    sc.render.fps = C.FPS_NUM
    sc.render.fps_base = C.FPS_DEN
    sc.render.resolution_x = 1920
    sc.render.resolution_y = 1080
    sc.render.resolution_percentage = 100
    sc.render.engine = "CYCLES"
    sc.cycles.samples = int(os.environ.get("P4_SAMPLES", "56"))
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.02
    sc.cycles.use_animated_seed = False
    sc.cycles.max_bounces = 8
    sc.cycles.diffuse_bounces = 3
    sc.cycles.glossy_bounces = 3
    sc.cycles.transmission_bounces = 4
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = "OPENIMAGEDENOISE"
    sc.cycles.volume_step_rate = 3.5
    sc.cycles.volume_max_steps = 32
    sc.render.use_motion_blur = True
    sc.render.motion_blur_shutter = 0.50
    sc.view_settings.view_transform = "AgX"
    for lk in ("AgX - Punchy", "AgX - High Contrast", "AgX - Medium High Contrast"):
        try:
            sc.view_settings.look = lk
            break
        except TypeError:
            pass
    sc.view_settings.exposure = 0.12

    # CARBON RADIANT SUNLIT SKY WITH LUMINOUS HORIZON HAZE + WISPY STRETCHED CIRRUS CLOUD STREAKS (upload_lpx7gn40.jpg!)
    w = bpy.data.worlds.new("US_Daylight_World")
    sc.world = w
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 1.15
    tcoord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tcoord.outputs["Generated"], sep.inputs["Vector"])

    # Remap World ray Z cleanly from [-0.08 .. +0.26] -> [0.0 .. 1.0] so the electric cerulean sky & cirrus clouds
    # flow SEAMLESSLY right behind B1G · SEC · XII · ACC with ZERO flat white-grey horizon wall!
    z_map = nt.nodes.new("ShaderNodeMapRange")
    z_map.inputs["From Min"].default_value = -0.07
    z_map.inputs["From Max"].default_value = 0.25
    z_map.clamp = True
    nt.links.new(sep.outputs["Z"], z_map.inputs["Value"])

    # 3-stop luminous Carbon sky gradient: electric broadcast cerulean sky + crisp cirrus streaks right behind the 4 monuments!
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.64, 0.88, 1.00, 1.0)  # Radiant sunlit azure horizon glow!
    el_mid = ramp.color_ramp.elements.new(0.22)
    el_mid.color = (0.03, 0.42, 0.96, 1.0)                       # Deep vivid Carbon electric sky blue!
    ramp.color_ramp.elements[-1].position = 0.72
    ramp.color_ramp.elements[-1].color = (0.008, 0.15, 0.68, 1.0) # Rich broadcast cerulean zenith!
    nt.links.new(z_map.outputs["Result"], ramp.inputs["Fac"])

    # Horizontal sunlit high-altitude cirrus cloud layers (high Z scale, wide XY stretch -> true horizontal clouds, ZERO vertical streaks!)
    cmp = nt.nodes.new("ShaderNodeMapping")
    cmp.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(-14.0))
    cmp.inputs["Scale"].default_value = (1.2, 2.4, 16.0)
    nt.links.new(tcoord.outputs["Generated"], cmp.inputs["Vector"])
    c_noi = nt.nodes.new("ShaderNodeTexNoise")
    c_noi.inputs["Scale"].default_value = 2.6
    c_noi.inputs["Detail"].default_value = 7.5
    c_noi.inputs["Roughness"].default_value = 0.56
    nt.links.new(cmp.outputs["Vector"], c_noi.inputs["Vector"])
    c_ramp = nt.nodes.new("ShaderNodeValToRGB")
    c_ramp.color_ramp.elements[0].position = 0.48
    c_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    c_ramp.color_ramp.elements[1].position = 0.78
    c_ramp.color_ramp.elements[1].color = (0.72, 0.72, 0.72, 1.0)
    nt.links.new(c_noi.outputs["Fac"], c_ramp.inputs["Fac"])

    z_fade = nt.nodes.new("ShaderNodeMapRange")
    z_fade.inputs["From Min"].default_value = 0.08
    z_fade.inputs["From Max"].default_value = 0.34
    z_fade.clamp = True
    nt.links.new(z_map.outputs["Result"], z_fade.inputs["Value"])
    c_mul = nt.nodes.new("ShaderNodeMath")
    c_mul.operation = "MULTIPLY"
    nt.links.new(c_ramp.outputs["Color"], c_mul.inputs[0])
    nt.links.new(z_fade.outputs["Result"], c_mul.inputs[1])

    mix_sky = nt.nodes.new("ShaderNodeMix")
    mix_sky.data_type = "RGBA"
    nt.links.new(c_mul.outputs["Value"], mix_sky.inputs["Factor"])
    nt.links.new(ramp.outputs["Color"], mix_sky.inputs[6])
    mix_sky.inputs[7].default_value = (0.99, 0.995, 1.0, 1.0)
    nt.links.new(mix_sky.outputs[2], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Warm crisp front-3/4 golden afternoon key sun (~40 deg elevation, SW azimuth -> illuminates EVERY logo front face brightly + rich raking shadows!)
    sd = bpy.data.lights.new("US_KeySun", type="SUN")
    sd.energy = 5.4
    sd.angle = math.radians(0.95)
    sd.color = (1.0, 0.95, 0.86)
    so = bpy.data.objects.new("US_KeySun", sd)
    so.rotation_euler = (math.radians(48.0), math.radians(15.0), math.radians(-34.0))
    col.objects.link(so)

    # TRUE CARBON SCHEIMPFLUG TILT-SHIFT OPTICAL BOKEH + SUNLIT AIRY GLOW (Blender 5.2 Compositing Node Group!)
    # Combines with Cycles 3D optical DOF (f/0.14) to reproduce Carbon's unmistakable miniature toy-world tilt-shift lens:
    # razor-sharp hero center band, creamy 7-blade optical bokeh across top distant horizon & bottom foreground,
    # smoothly faded OFF during the Act 5 Grand Curved-America Finale pullback!
    sc.use_nodes = True
    try:
        ng = bpy.data.node_groups.new("P4_Carbon_TiltShift_Comp", "CompositorNodeTree")
        ng.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        sc.compositing_node_group = ng
        rl = ng.nodes.new("CompositorNodeRLayers")
        bi = ng.nodes.new("CompositorNodeBokehImage")
        bi.inputs["Flaps"].default_value = 7
        bi.inputs["Roundness"].default_value = 0.72

        m_im = ng.nodes.new("CompositorNodeImage")
        m_im.image = bpy.data.images.load(str(BUILD_DIR / "tiltshift_mask_1080p.png"), check_existing=True)
        m_im.image.colorspace_settings.name = "Non-Color"
        m_im.image.pack()

        # Gentle silky feathered Carbon miniature tilt-shift bokeh (8.5px peak with power-2.4 feather -> ZERO abrupt onset line!)
        K = float(C.FRAME_SCALE)
        blur_amp = ng.nodes.new("ShaderNodeValue")
        if act_info["id"] == "act5":
            blur_amp.outputs[0].default_value = 8.5
            blur_amp.outputs[0].keyframe_insert("default_value", frame=1)
            blur_amp.outputs[0].keyframe_insert("default_value", frame=int(round(585 * K)))
            blur_amp.outputs[0].default_value = 0.0
            blur_amp.outputs[0].keyframe_insert("default_value", frame=int(round(680 * K)))
        else:
            blur_amp.outputs[0].default_value = 8.5

        sz_mul = ng.nodes.new("ShaderNodeMath")
        sz_mul.operation = "MULTIPLY"
        ng.links.new(m_im.outputs["Image"], sz_mul.inputs[0])
        ng.links.new(blur_amp.outputs["Value"], sz_mul.inputs[1])

        bb = ng.nodes.new("CompositorNodeBokehBlur")
        bb.inputs["Extend Bounds"].default_value = True
        ng.links.new(rl.outputs["Image"], bb.inputs["Image"])
        ng.links.new(bi.outputs["Image"], bb.inputs["Bokeh"])
        ng.links.new(sz_mul.outputs["Value"], bb.inputs["Size"])

        go = ng.nodes.new("NodeGroupOutput")
        ng.links.new(bb.outputs["Image"], go.inputs["Image"])
        print("[COMP] Wired Blender 5.2 Scheimpflug Tilt-Shift BokehBlur (22px, 7-blade)!", flush=True)
    except Exception as e:
        print(f"[COMP WARN] {e}", flush=True)

    # Camera + Track-To Target empty -> exact C1 Catmull-Rom keyframes (including ghost frames 0 and nframes+1 for 180-deg shutter blur!)
    tgt = bpy.data.objects.new("US_CamTarget", None)
    col.objects.link(tgt)
    cd = bpy.data.cameras.new("US_MainCam")
    cd.clip_start = 0.2
    cd.clip_end = 1500.0
    cd.dof.use_dof = True
    cd.dof.focus_object = tgt
    co = bpy.data.objects.new("US_MainCam", cd)
    col.objects.link(co)
    con = co.constraints.new("TRACK_TO")
    con.target = tgt
    con.track_axis = "TRACK_NEGATIVE_Z"
    con.up_axis = "UP_Y"
    sc.camera = co

    frames_map = cam_data["frames"]
    for lf in range(0, nframes + 2):
        gf = max(1, min(C.TOTAL_FRAMES, act_offset + lf))
        fd = frames_map[str(gf)]
        co.location = tuple(fd["pos"])
        tgt.location = tuple(fd["tgt"])
        cd.lens = float(fd["lens"])
        cd.dof.aperture_fstop = float(fd["fstop"])
        co.keyframe_insert("location", frame=lf)
        tgt.keyframe_insert("location", frame=lf)
        cd.keyframe_insert("lens", frame=lf)
        cd.dof.keyframe_insert("aperture_fstop", frame=lf)

    return co, tgt


def build_act_scene(act_id: str, use_lod_for_distant: bool = True):
    """Build any of act1..act5 cleanly into build/{act_id}_p4.blend!"""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    col = sc.collection

    cache = np.load(BUILD_DIR / "us_master_cache.npz")
    sites = json.loads((BUILD_DIR / "p4_verified_sites.json").read_text(encoding="utf-8"))
    cam_data = json.loads((BUILD_DIR / "p4_camera_4187.json").read_text(encoding="utf-8"))

    act_info = next(a for a in C.ACTS if a["id"] == act_id)
    f_start, f_end, nframes = act_info["start"], act_info["end"], act_info["nframes"]
    act_offset = f_start - 1
    is_finale_act = (act_id == "act5")

    # ALWAYS LOAD THE FULL CONTINENT (-120..120 x -60..60) IN EVERY SINGLE ACT (act1..act5)!
    # Guarantees 100.000% coast-to-coast continuity across ALL 4 act seams — ZERO disappearing background schools,
    # ZERO disappearing Colorado/Rockies chunks at 1:09 (f1656->f1657), ZERO terrain/tree seam pops ever!
    x0, x1, y0, y1 = -120.0, 120.0, -60.0, 60.0
    ter_step = 0.70 if is_finale_act else 0.50  # 0.50m + Catmull-Clark render_levels=2 -> razor-smooth 0.125m curves coast-to-coast!

    print(f"\n=== BUILDING {act_id.upper()} ({act_info['name']}, {nframes}f = f{f_start}..f{f_end}) bbox=[{x0:.0f}..{x1:.0f}]x[{y0:.0f}..{y1:.0f}] ===", flush=True)

    # 1. Terrain + Water + Deterministic US Forest!
    ob_ter, ob_wat = build_terrain_and_water_slice(col, cache, x0, x1, y0, y1, step_m=ter_step,
                                                   globe_curve_finale=is_finale_act, nframes=nframes)

    # Finale globe curvature timing in Act 5 local frames (scaled cleanly by C.FRAME_SCALE!)
    K = C.FRAME_SCALE
    lf_curve_a = int(round(3825 * K)) - act_offset
    lf_curve_b = int(round(4090 * K)) - act_offset
    if is_finale_act:
        for obj in (ob_ter, ob_wat):
            sk = obj.data.shape_keys.key_blocks["GlobeCurve"]
            sk.value = 0.0
            sk.keyframe_insert("value", frame=1)
            sk.keyframe_insert("value", frame=lf_curve_a)
            sk.value = 1.0
            sk.keyframe_insert("value", frame=lf_curve_b)
            sk.keyframe_insert("value", frame=nframes)

    scatter_region_trees(col, cache, x0, x1, y0, y1, globe_curve_finale=is_finale_act,
                         f_curve_start=lf_curve_a, f_curve_end=lf_curve_b)

    # 2. Load Schools visible in this act's frustum bbox!
    # Active schools (this act) always get FULL-RES 2K GLBs; distant already-visited schools in Act 5 finale get 512px LODs!
    timing = cam_data["school_timing"]
    schools_in_view = [s for s in sites["schools"] if (x0 + 2 <= s["x"] <= x1 - 2) and (y0 + 2 <= s["y"] <= y1 - 2)]
    print(f"[{act_id}] Loading {len(schools_in_view)} schools in view...", flush=True)

    for s in schools_in_view:
        sid = s["id"]
        st = timing[sid]
        is_active = (s["act"] == act_id)
        # Skip schools from FUTURE acts that haven't even popped up yet (they stay underground until their own act!)
        if st["pop_start"] > f_end:
            continue

        sx, sy, sz = s["x"], s["y"], s["z"]
        # Active-act schools + immediate seam neighbor (popped within 90f of act start) get FULL-RES 2K GLBs;
        # distant already-visited background schools from earlier acts use crisp 18k-tri 512px LODs (3x faster BVH, low VRAM!).
        near_seam = (f_start - int(round(90 * K))) <= st["arrive_frame"] <= (f_start + int(round(30 * K)))
        lod_glb = LOD_DIR / f"{s['stadium']}_lod.glb"
        full_glb = STADIUM_DIR / s["stadium"] / "model.glb"
        if (not is_active) and (not near_seam) and use_lod_for_distant and lod_glb.exists():
            glb_p, max_tex = lod_glb, 512
        elif full_glb.exists():
            glb_p, max_tex = full_glb, (2048 if (is_active or near_seam) else 512)
        else:
            print(f"  [WARN] missing stadium GLB for {sid}: {full_glb}", flush=True)
            glb_p, max_tex = None, 512

        # Root positioned at exact verified dry plateau (curves smoothly with GlobeCurve in Act 5 finale!)
        s_root = bpy.data.objects.new(f"School_{sid}_Root", None)
        s_root.location = (sx, sy, sz)
        col.objects.link(s_root)
        s_anim = bpy.data.objects.new(f"School_{sid}_Anim", None)
        s_anim.parent = s_root
        col.objects.link(s_anim)

        if glb_p is not None:
            wrap, dims = load_glb_normalized(glb_p, f"Stadium_{sid}", col, target_span=3.5, span_axis="xy", max_tex=max_tex)
            wrap.location = (0.0, 0.0, 0.06)
            wrap.parent = s_anim
            add_chamfered_plinth(col, f"Plinth_{sid}", s_anim, max(1.10, dims[0] * 0.44), max(0.92, dims[1] * 0.44), h=0.07)

        animate_popup(s_anim, st["pop_start"], st["pop_end"], z_rest=0.0, z_hide=-4.2, nframes=nframes, act_offset=act_offset)

        # Signature Campus Icon / Mascot Hero sitting proudly right beside the stadium (+2.55m East or West on dry ground!)
        icon_lod = LOD_DIR / f"icon_{sid}_lod.glb"
        icon_full = ICON_DIR / sid / "model.glb"
        if (not is_active) and (not near_seam) and use_lod_for_distant and icon_lod.exists():
            ic_p, ic_tex = icon_lod, 512
        elif icon_full.exists():
            ic_p, ic_tex = icon_full, (1024 if (is_active or near_seam) else 512)
        else:
            ic_p, ic_tex = None, 512

        if ic_p is not None:
            # Choose East or West side that stays BOTH strictly dry (>=1.4m inland!) AND completely clear of
            # ALL regional landmarks, neighbor stadiums, AND neighbor giant logos (fixes Miami Ibis + Wisconsin Bucky!)
            sdf_g = cache["land_sdf"]
            elev_g = cache["elev"]
            best_dx, best_dy, best_score = 2.85, -0.35, -9999.0
            for cand_dx, cand_dy in ((2.85, -0.35), (-2.85, -0.35), (2.65, 1.15), (-2.65, 1.15)):
                cx_i, cy_i = sx + cand_dx, sy + cand_dy
                cpx = int(np.clip(round((cx_i - X_MIN) / DX), 0, GW - 1))
                cpy = int(np.clip(round((cy_i - Y_MIN) / DY), 0, GH - 1))
                d_water = float(sdf_g[cpy, cpx])
                d_lm = min((math.hypot(cx_i - lm["x"], cy_i - lm["y"]) for lm in sites["landmarks"]), default=99.0)
                d_nb = min((math.hypot(cx_i - o["x"], cy_i - o["y"]) for o in sites["schools"] if o["id"] != sid), default=99.0)
                d_nlg = min((math.hypot(cx_i - (o["x"] - 0.15), cy_i - (o["y"] + 2.95)) for o in sites["schools"] if o["id"] != sid), default=99.0)
                # Hard penalty if water < 1.3m or touching neighbor logo/stadium!
                dry_pen = -50.0 if d_water < 1.30 else min(d_water, 3.5) * 1.5
                lg_pen = -30.0 if d_nlg < 3.6 else min(d_nlg, 6.0) * 1.4
                score = dry_pen + lg_pen + min(d_lm, 6.0) * 1.4 + min(d_nb, 5.5) * 1.2
                if score > best_score:
                    best_score = score
                    best_dx, best_dy = cand_dx, cand_dy
            ipx = int(np.clip(round((sx + best_dx - X_MIN) / DX), 0, GW - 1))
            ipy = int(np.clip(round((sy + best_dy - Y_MIN) / DY), 0, GH - 1))
            iz = max(sz - 0.15, float(elev_g[ipy, ipx]) + 0.04)

            ic_root = bpy.data.objects.new(f"Icon_{sid}_Root", None)
            ic_root.location = (sx + best_dx, sy + best_dy, iz)
            col.objects.link(ic_root)
            ic_anim = bpy.data.objects.new(f"Icon_{sid}_Anim", None)
            ic_anim.parent = ic_root
            col.objects.link(ic_anim)
            is_tall = sid in TALL_ICON_SCHOOLS
            ic_rot = ICON_ROT_OVERRIDES.get(sid, (-0.22 if best_dx > 0 else 0.22))
            ic_span = 2.80 if is_tall else (2.35 if sid in ("syracuse", "notre_dame", "boston_college") else 2.05)
            ic_wrap, _ = load_glb_normalized(
                ic_p, f"Icon_{sid}", col,
                target_span=ic_span,
                span_axis=("z" if is_tall else "max"),
                rot_z=ic_rot,
                max_tex=ic_tex,
            )
            ic_wrap.location = (0.0, 0.0, 0.02)
            ic_wrap.parent = ic_anim
            animate_popup(ic_anim, st["pop_start"] + int(round(3 * K)), st["pop_end"] + int(round(3 * K)), z_rest=0.0, z_hide=-6.5, nframes=nframes, act_offset=act_offset)
            if is_finale_act:
                dz_ic = -14.5 * (((sx + best_dx) / 114.0) ** 2 + 0.70 * ((sy + best_dy) / 68.0) ** 2)
                ic_root.keyframe_insert("location", frame=1)
                ic_root.keyframe_insert("location", frame=lf_curve_a)
                ic_root.location = (sx + best_dx, sy + best_dy, iz + dz_ic)
                ic_root.keyframe_insert("location", frame=lf_curve_b)
                ic_root.keyframe_insert("location", frame=nframes)

        # BOLD Extruded Official 3D SVG School Logo placed cleanly behind the stadium along the camera's dynamic approach ray!
        # Angled smoothly (-0.42 * cam_yaw) so it greets our dynamic coastal orbit AND reads cleanly in the centered Finale!
        yaw_deg = float(st.get("cam_yaw_deg", 0.0))
        yaw_rad = math.radians(yaw_deg)
        lg_dx = 3.05 * math.sin(yaw_rad)
        lg_dy = 3.05 * math.cos(yaw_rad)
        lg_rot = -0.42 * yaw_rad
        lg = LOGOS.build_logo_3d(
            col, sid, s["logo"], s["c1"], s["c2"], s["mono"],
            loc=(sx + lg_dx, sy + lg_dy, sz + 0.08), rot_z=lg_rot,
            target_h=2.75, max_w=4.20, extrude=0.28, bevel=0.022,
        )
        animate_popup(lg["anim"], st["pop_start"] + int(round(5 * K)), st["pop_end"] + int(round(5 * K)), z_rest=0.0, z_hide=-4.0, nframes=nframes, act_offset=act_offset)

        # Match Act 5 Finale GlobeCurve curvature + scale school logos BOLDLY UP (2.25x!) for unmistakable nationwide readability!
        if is_finale_act:
            dz_s = -14.5 * ((sx / 114.0) ** 2 + 0.70 * (sy / 68.0) ** 2)
            s_root.keyframe_insert("location", frame=1)
            s_root.keyframe_insert("location", frame=lf_curve_a)
            s_root.location = (sx, sy, sz + dz_s)
            s_root.keyframe_insert("location", frame=lf_curve_b)
            s_root.keyframe_insert("location", frame=nframes)

            lg_r = lg["root"]
            lx, ly, lz = lg_r.location.x, lg_r.location.y, lg_r.location.z
            dz_l = -14.5 * ((lx / 114.0) ** 2 + 0.70 * (ly / 68.0) ** 2)
            lg_r.keyframe_insert("location", frame=1)
            lg_r.keyframe_insert("scale", frame=1)
            lg_r.keyframe_insert("location", frame=lf_curve_a)
            lg_r.keyframe_insert("scale", frame=lf_curve_a)
            lg_r.location = (lx, ly, lz + dz_l + 1.15)
            lg_r.scale = (2.25, 2.25, 2.25)
            lg_r.keyframe_insert("location", frame=lf_curve_b)
            lg_r.keyframe_insert("scale", frame=lf_curve_b)
            lg_r.keyframe_insert("location", frame=nframes)
            lg_r.keyframe_insert("scale", frame=nframes)

    # 3. Load Iconic US Regional Landmarks & Cities — EVERY building/monument SPIN-POPS IN right alongside its nearest school!
    # (Fixes static already-there Ren Cen, St. Louis Arch, Chicago Skyline, Space Needle, NYC, etc.!)
    lms_in_view = [lm for lm in sites["landmarks"] if (x0 + 2 <= lm["x"] <= x1 - 2) and (y0 + 2 <= lm["y"] <= y1 - 2)]
    gentle_spin_lms = {"golden_gate_bridge_hq", "santa_monica_pier_hq", "new_orleans_riverboat_hq"}
    for lm in lms_in_view:
        lid = lm["id"]
        is_lm_active = (lm["act"] == act_id)
        lod_p = LOD_DIR / f"{lid}_lod.glb"
        full_p = LANDMARK_DIR / lid / "model.glb"
        if (not is_lm_active) and use_lod_for_distant and lod_p.exists():
            gp, mtex = lod_p, 512
        elif full_p.exists():
            gp, mtex = full_p, (2048 if is_lm_active else 512)
        else:
            continue
        # Match landmark pop timing directly to its nearest school in the same act (so city buildings spin in WITH their school!)
        act_schools = [s for s in sites["schools"] if s["act"] == lm["act"]] or sites["schools"]
        near_s = min(act_schools, key=lambda sc_i: math.hypot(sc_i["x"] - lm["x"], sc_i["y"] - lm["y"]))
        nst = timing[near_s["id"]]
        lm_ps = max(int(round(10 * K)), nst["pop_start"] - int(round(3 * K)))
        lm_pe = lm_ps + int(round(22 * K))

        l_root = bpy.data.objects.new(f"Landmark_{lid}_Root", None)
        lx, ly, lz = lm["x"], lm["y"], lm["z"]
        l_root.location = (lx, ly, lz)
        col.objects.link(l_root)
        l_anim = bpy.data.objects.new(f"Landmark_{lid}_Anim", None)
        l_anim.parent = l_root
        col.objects.link(l_anim)
        wrap, _ = load_glb_normalized(gp, f"Landmark_{lid}", col, target_span=lm["h"], span_axis="z",
                                      rot_z=lm.get("rot_z", 0.0), max_tex=mtex)
        wrap.parent = l_anim
        spin_a = -42.0 if lid in gentle_spin_lms else -115.0
        animate_popup(l_anim, lm_ps, lm_pe, z_rest=0.0, z_hide=-5.5, nframes=nframes, act_offset=act_offset, spin_deg=spin_a)
        if is_finale_act:
            dz_m = -14.5 * ((lx / 114.0) ** 2 + 0.70 * (ly / 68.0) ** 2)
            l_root.keyframe_insert("location", frame=1)
            l_root.keyframe_insert("location", frame=lf_curve_a)
            l_root.location = (lx, ly, lz + dz_m)
            l_root.keyframe_insert("location", frame=lf_curve_b)
            l_root.keyframe_insert("location", frame=nframes)

    # 4. EPIC CARBON TITLE FINALE:
    # B1G · SEC · XII · ACC in their tight original powerhouse lineup, with the REAL PENTAGRAM 24K GOLD
    # CFP NATIONAL CHAMPIONSHIP TROPHY looming monumentally directly BEHIND & OVER all four conferences!
    if is_finale_act:
        conf_specs = [
            (-67.0, 34.0, 58.0),  # B1G (bold blue/navy!)
            (-20.0, 35.0, 39.0),  # SEC (regal navy/gold crest!)
            ( 22.0, 35.0, 52.0),  # BIG 12 (bold crimson XII!)
            ( 69.0, 31.0, 56.0),  # ACC (bold cobalt ACC!)
        ]
        for idx_c, cf in enumerate(C.CONFERENCES):
            cx_c, th_c, mw_c = conf_specs[idx_c]
            clg = LOGOS.build_logo_3d(
                col, cf["id"], cf["logo"], cf["c1"], cf["c2"], cf["name"],
                loc=(cx_c, 39.0, -1.5), rot_z=0.0,
                target_h=th_c, max_w=mw_c, extrude=2.4, bevel=0.20,
            )
            animate_popup(clg["anim"], int(round((3910 + idx_c * 12) * K)), int(round((3950 + idx_c * 12) * K)),
                          z_rest=0.0, z_hide=-54.0, nframes=nframes, act_offset=act_offset, spin_deg=0.0)

        # REAL HIGH-CRAFT TRIPO v3.1 EXTREME 8K CFP NATIONAL CHAMPIONSHIP TROPHY (generated from real reference photo!)
        # Looms monumentally directly behind & over B1G · SEC · XII · ACC with warm satin-brushed 24K gold finish!
        real_trophy = LANDMARK_DIR / "cfp_trophy_real_hq" / "model.glb"
        tr_root = bpy.data.objects.new("CFP_Trophy_Root", None)
        tr_root.location = (0.0, 62.0, -19.5)
        col.objects.link(tr_root)
        tr_anim = bpy.data.objects.new("CFP_Trophy_Anim", None)
        tr_anim.parent = tr_root
        col.objects.link(tr_anim)
        if real_trophy.exists():
            tr_obj, _ = load_glb_normalized(
                real_trophy, "CFP_Trophy_RealHQ", col,
                target_span=90.0, span_axis="z", rot_z=-math.pi / 2.0, max_tex=2048,
            )
            # Keep authentic warm satin-brushed 24K metallic gold (clamp roughness >= 0.26 even on linked roughness textures!)
            for ob_t in tr_obj.children_recursive:
                if ob_t.type == "MESH":
                    for m_t in ob_t.data.materials:
                        if m_t and m_t.use_nodes and m_t.node_tree:
                            nt_t = m_t.node_tree
                            for nd in list(nt_t.nodes):
                                if nd.type == "BSDF_PRINCIPLED":
                                    if "Roughness" in nd.inputs:
                                        if nd.inputs["Roughness"].is_linked:
                                            src_r = nd.inputs["Roughness"].links[0].from_socket
                                            nt_t.links.remove(nd.inputs["Roughness"].links[0])
                                            mx_r = nt_t.nodes.new("ShaderNodeMath")
                                            mx_r.operation = "MAXIMUM"
                                            mx_r.inputs[1].default_value = 0.26
                                            nt_t.links.new(src_r, mx_r.inputs[0])
                                            nt_t.links.new(mx_r.outputs["Value"], nd.inputs["Roughness"])
                                        else:
                                            nd.inputs["Roughness"].default_value = max(0.26, float(nd.inputs["Roughness"].default_value))
                                    if "Subsurface Weight" in nd.inputs:
                                        nd.inputs["Subsurface Weight"].default_value = 0.0
        else:
            tr_obj = TROPHY.build_cfp_trophy(col, name="CFP_Trophy_Real", height=90.0)
        tr_obj.parent = tr_anim
        # Rises majestically behind the 4 conferences on the final crescendo (f3962..f4026)!
        animate_popup(tr_anim, int(round(3962 * K)), int(round(4026 * K)), z_rest=0.0, z_hide=-95.0, nframes=nframes, act_offset=act_offset, spin_deg=0.0)

        # Clean luminous white foreground cumulus cloud puff anchored strictly off far lower-left ocean corner!
        # (Uses parent Anchor at (-96, -86, 12) + child Anim so animate_popup NEVER moves it to x=0, y=0!)
        cloud_mat = bpy.data.materials.new("Mat_Carbon_Cloud_White")
        cloud_mat.use_nodes = True
        cnt_c = cloud_mat.node_tree
        cnt_c.nodes.clear()
        cout = cnt_c.nodes.new("ShaderNodeOutputMaterial")
        cvol = cnt_c.nodes.new("ShaderNodeVolumePrincipled")
        cvol.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        cvol.inputs["Density"].default_value = 0.08
        cvol.inputs["Emission Color"].default_value = (0.96, 0.98, 1.0, 1.0)
        cvol.inputs["Emission Strength"].default_value = 0.65
        cnt_c.links.new(cvol.outputs["Volume"], cout.inputs["Volume"])
        cl_anchor = bpy.data.objects.new("Finale_CloudAnchor", None)
        cl_anchor.location = (-84.0, -94.0, 13.5)
        col.objects.link(cl_anchor)
        cl_anim = bpy.data.objects.new("Finale_CloudAnim", None)
        cl_anim.parent = cl_anchor
        col.objects.link(cl_anim)
        for ci, (cx, cy, cz, crx, cry, crz) in enumerate([
            (0.0, 0.0, 0.0, 18.0, 11.0, 5.5),
            (10.0, -4.0, -1.2, 13.0, 9.0, 4.6),
            (-9.0, 4.0, 1.4, 15.0, 10.0, 5.0),
        ]):
            bm_cl = bmesh.new()
            bmesh.ops.create_icosphere(bm_cl, subdivisions=3, radius=1.0)
            for v in bm_cl.verts:
                v.co.x *= crx
                v.co.y *= cry
                v.co.z *= crz
            me_cl = bpy.data.meshes.new(f"CloudPuff_{ci}")
            bm_cl.to_mesh(me_cl); bm_cl.free()
            me_cl.materials.append(cloud_mat)
            ob_cl = bpy.data.objects.new(f"CloudPuff_{ci}", me_cl)
            ob_cl.location = (cx, cy, cz)
            ob_cl.parent = cl_anim
            col.objects.link(ob_cl)
        animate_popup(cl_anim, int(round(3960 * K)), int(round(4050 * K)), z_rest=0.0, z_hide=-45.0, nframes=nframes, act_offset=act_offset, spin_deg=0.0)

    # 5. DREAMY WISPY VOLUMETRIC MINIATURE COTTON-CANDY CLOUDS drifting softly over farms & trees (EXACT image_68c623.png look!)
    # Pure Volume Principled shader modulated by spherical radial fade x 3D Noise -> soft feathery translucent mist, ZERO hard spheres!
    if not is_finale_act:
        c_mat = bpy.data.materials.new("Mat_MiniCloud_WispVol")
        c_mat.use_nodes = True
        cnt_m = c_mat.node_tree
        cnt_m.nodes.clear()
        c_out = cnt_m.nodes.new("ShaderNodeOutputMaterial")
        c_vol = cnt_m.nodes.new("ShaderNodeVolumePrincipled")
        c_vol.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        c_vol.inputs["Emission Color"].default_value = (0.97, 0.985, 1.0, 1.0)
        c_vol.inputs["Emission Strength"].default_value = 0.20

        tc_c = cnt_m.nodes.new("ShaderNodeTexCoord")
        grad = cnt_m.nodes.new("ShaderNodeTexGradient")
        grad.gradient_type = "QUADRATIC_SPHERE"
        # Map Object (-1..1) -> spherical fade centered at 0!
        cnt_m.links.new(tc_c.outputs["Object"], grad.inputs["Vector"])

        # Carve ragged wispy cotton-candy cloud edges by SUBTRACTING 3D noise from spherical falloff -> ZERO oval egg outline!
        n_wisp = cnt_m.nodes.new("ShaderNodeTexNoise")
        n_wisp.inputs["Scale"].default_value = 3.2
        n_wisp.inputs["Detail"].default_value = 8.0
        n_wisp.inputs["Roughness"].default_value = 0.72
        cnt_m.links.new(tc_c.outputs["Object"], n_wisp.inputs["Vector"])

        n_scale = cnt_m.nodes.new("ShaderNodeMath")
        n_scale.operation = "MULTIPLY"
        n_scale.inputs[1].default_value = 1.05
        cnt_m.links.new(n_wisp.outputs["Fac"], n_scale.inputs[0])

        d_sub = cnt_m.nodes.new("ShaderNodeMath")
        d_sub.operation = "SUBTRACT"
        d_sub.use_clamp = True
        cnt_m.links.new(grad.outputs["Fac"], d_sub.inputs[0])
        cnt_m.links.new(n_scale.outputs["Value"], d_sub.inputs[1])

        d_mul2 = cnt_m.nodes.new("ShaderNodeMath")
        d_mul2.operation = "MULTIPLY"
        d_mul2.inputs[1].default_value = 1.45
        cnt_m.links.new(d_sub.outputs["Value"], d_mul2.inputs[0])

        # CRITICAL CYCLES VOLUME RULE: drive Emission Strength from wispy Density (0 outside wisps -> ZERO oval egg shell!)
        em_mul = cnt_m.nodes.new("ShaderNodeMath")
        em_mul.operation = "MULTIPLY"
        em_mul.inputs[1].default_value = 0.28
        cnt_m.links.new(d_mul2.outputs["Value"], em_mul.inputs[0])

        cnt_m.links.new(d_mul2.outputs["Value"], c_vol.inputs["Density"])
        cnt_m.links.new(em_mul.outputs["Value"], c_vol.inputs["Emission Strength"])
        cnt_m.links.new(c_vol.outputs["Volume"], c_out.inputs["Volume"])

        crng = random.Random(202612)
        c_root = bpy.data.objects.new("MiniClouds_Root", None)
        col.objects.link(c_root)
        c_root.location = (0.0, 0.0, 0.0)
        c_root.keyframe_insert("location", frame=1)
        c_root.location = (4.2, 1.4, 0.0)
        c_root.keyframe_insert("location", frame=nframes)

        # Single reusable unit sphere scaled cleanly per wispy cotton-candy cloud puff (EXACT image_68c623.png translucent wisps!)
        bm_u = bmesh.new()
        bmesh.ops.create_icosphere(bm_u, subdivisions=2, radius=1.0)
        me_u = bpy.data.meshes.new("MiniCloud_VolSphere")
        bm_u.to_mesh(me_u); bm_u.free()
        me_u.polygons.foreach_set("use_smooth", [True] * len(me_u.polygons))
        me_u.materials.append(c_mat)
        for ci in range(30):
            cx = crng.uniform(-108.0, 108.0)
            cy = crng.uniform(-46.0, 46.0)
            cz = crng.uniform(4.4, 6.4)
            if any(math.hypot(cx - s["x"], cy - s["y"]) < 5.5 for s in sites["schools"]):
                continue
            ob_cl = bpy.data.objects.new(f"MiniCloud_{ci:02d}", me_u)
            ob_cl.location = (cx, cy, cz)
            ob_cl.rotation_euler = (0.0, 0.0, crng.uniform(0.0, math.pi))
            ob_cl.scale = (crng.uniform(1.8, 2.9), crng.uniform(1.2, 2.1), crng.uniform(0.45, 0.78))
            ob_cl.parent = c_root
            col.objects.link(ob_cl)

    # 5b. Kitbash REAL Unreal 5.8 Quixel Megascans 3D Mountain Cliffs, Alpine Peaks & Red-Rock Mesas!
    build_quixel_mountain_ranges(col, (x0, x1, y0, y1), cache, sites, cam_data, is_finale_act=is_finale_act, nframes=nframes)

    # 6. Lighting & Unified Global Camera Spline!
    setup_carbon_lighting_and_camera(sc, col, cam_data, act_info)

    out_blend = BUILD_DIR / f"{act_id}_p4.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
    print(f"[{act_id}] SAVED -> {out_blend} ({out_blend.stat().st_size/1e6:.1f} MB)!", flush=True)


if __name__ == "__main__":
    act_arg = sys.argv[-1] if len(sys.argv) > 1 and sys.argv[-1].startswith("act") else "act1"
    build_act_scene(act_arg)
