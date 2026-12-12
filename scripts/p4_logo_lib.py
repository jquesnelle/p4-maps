"""Shared 72-logo extruded 3D SVG builder for p4-maps (68 Power 4 + Notre Dame schools + 4 Conference Emblems).

Includes universal bezier-handle spike sanitization (eliminating stray streaks on utah, florida, wvu, kansas)
and official high-contrast color/layer overrides (Purdue gold front, WVU gold front, Cal gold front, Baylor gold front,
Arkansas white bevel rim, B1G navy/cyan split) so EVERY single one of all 72 logos pops cleanly over turf & sky!
"""
import math
import pathlib
import bpy

ROOT = pathlib.Path(__file__).resolve().parent.parent
LOGO_DIR = ROOT / "assets" / "logos"

# Per-logo visual polish overrides verified on debug/all72_logos_board.png & 68-school zoom audit!
# NOTE: Removing "iowa" restores black eye/beak cleanly ON FRONT of yellow Hawkeye silhouette!
REVERSE_LAYERS = {"purdue"}
FORCE_GOLD_FRONT = {
    "purdue":        ((0.84, 0.73, 0.45, 1.0), (0.06, 0.06, 0.06, 1.0)),
    "west_virginia": ((0.96, 0.72, 0.02, 1.0), (0.02, 0.14, 0.32, 1.0)),
    "cal":           ((0.99, 0.74, 0.08, 1.0), (0.00, 0.18, 0.38, 1.0)),
    "baylor":        ((0.99, 0.73, 0.09, 1.0), (0.07, 0.24, 0.18, 1.0)),
    "cincinnati":    ((0.86, 0.02, 0.10, 1.0), (0.06, 0.06, 0.06, 1.0)),
}
# Clean geometric Conference Monuments keep subtle bevel; ALL 68 school SVG crests use bevel_depth=0.0
# which mathematically guarantees ZERO acute-corner miter spikes (permanently fixes Iowa State + all 68 schools!)
BEVEL_ALLOWED = {"b1g", "acc"}


def make_logo_mat(name, rgba, roughness=0.20, metallic=0.18, coat=0.80):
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
    return m


def _sanitize_curve_handles(curve_obj, max_handle_len):
    """Kill SVG stray spike lines: remove degenerate open 2-point hairlines & clamp outlier bezier handles."""
    splines = curve_obj.data.splines
    to_del = []
    for sp in splines:
        n_b = len(sp.bezier_points)
        n_p = len(sp.points)
        # Drop tiny 2-point open stray lines (fixes wvu top-left hair & kansas blue streak!)
        if (n_b + n_p) <= 2 or (not sp.use_cyclic_u and (n_b + n_p) <= 4):
            to_del.append(sp)
            continue
        for pt in sp.bezier_points:
            for attr in ("handle_left", "handle_right"):
                h = getattr(pt, attr)
                if math.hypot(h.x - pt.co.x, h.y - pt.co.y) > max_handle_len:
                    setattr(pt, attr, pt.co.copy())
    for sp in to_del:
        splines.remove(sp)


def build_logo_3d(col, lid, svg_name, c1, c2, mono, loc, rot_z=0.0,
                  target_h=2.1, max_w=3.2, extrude=0.22, bevel=0.022):
    """Build an animated root+anim 3D extruded emblem for any of the 68 schools or 4 conferences."""
    root = bpy.data.objects.new(f"Logo_{lid}_Root", None)
    root.location = loc
    root.rotation_euler = (0.0, 0.0, rot_z)
    col.objects.link(root)

    anim = bpy.data.objects.new(f"Logo_{lid}_Anim", None)
    anim.parent = root
    col.objects.link(anim)

    svg_path = LOGO_DIR / svg_name
    curves = []
    if svg_path.exists() and svg_path.stat().st_size > 150:
        before = set(bpy.data.objects)
        try:
            bpy.ops.import_curve.svg(filepath=str(svg_path))
            curves = [o for o in bpy.data.objects if o not in before and o.type == "CURVE"]
        except Exception as e:
            print(f"[LOGO ERR] {lid} ({svg_name}): {e}", flush=True)

    # Filter empty curves & compute robust anchor-only bounding box (immune to wild handles!)
    valid = []
    xs, ys = [], []
    for c in curves:
        c_pts = []
        for sp in c.data.splines:
            for pt in sp.bezier_points:
                c_pts.append((pt.co.x, pt.co.y))
            for pt in sp.points:
                c_pts.append((pt.co.x, pt.co.y))
        if len(c_pts) >= 2:
            valid.append(c)
            for px, py in c_pts:
                xs.append(px); ys.append(py)
        else:
            bpy.data.objects.remove(c, do_unlink=True)
    curves = valid

    if not curves or not xs:
        fd = bpy.data.curves.new(f"Font_{lid}", type="FONT")
        fd.body = mono
        fd.size = target_h * 0.90
        fd.extrude = extrude
        fd.bevel_depth = bevel * 1.4
        fd.align_x = "CENTER"
        fd.align_y = "BOTTOM"
        for fp in (
            r"C:\Windows\Fonts\impact.ttf",
            r"C:\Windows\Fonts\ariblk.ttf",
            "/System/Library/Fonts/Supplemental/Impact.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ):
            if pathlib.Path(fp).exists():
                fd.font = bpy.data.fonts.load(fp, check_existing=True)
                break
        ob = bpy.data.objects.new(f"Logo_{lid}_Mono", fd)
        ob.rotation_euler = (math.pi / 2, 0.0, 0.0)
        ob.data.materials.append(make_logo_mat(f"Mat_Logo_{lid}_Mono", (*c1, 1.0)))
        ob.parent = anim
        col.objects.link(ob)
        return {"root": root, "anim": anim}

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    svg_w = max(1e-5, max_x - min_x)
    svg_h = max(1e-5, max_y - min_y)
    cx = 0.5 * (min_x + max_x)
    sc = min(target_h / svg_h, max_w / svg_w)
    max_raw_handle = 0.45 * max(svg_w, svg_h)

    if lid in REVERSE_LAYERS:
        curves = list(reversed(curves))

    # Scale layer relief step PROPORTIONALLY to extrude so giant 22m Finale monuments (SEC, Big 12, ACC, B1G)
    # NEVER have their thick backplate swallow the front letters!
    n_c = len(curves)
    base_step = min(0.032, 0.16 / max(1, n_c - 1))
    step_y = max(base_step, (extrude * 0.42) / max(1, min(n_c - 1, 4)))
    is_b1g = (lid == "b1g")
    b1g_navy = make_logo_mat("Mat_Logo_B1G_Navy", (0.04, 0.13, 0.28, 1.0)) if is_b1g else None
    b1g_cyan = make_logo_mat("Mat_Logo_B1G_Cyan", (0.04, 0.56, 0.92, 1.0)) if is_b1g else None
    ga_red = make_logo_mat("Mat_Logo_Georgia_Red", (0.58, 0.004, 0.022, 1.0)) if lid == "georgia" else None

    for idx, c in enumerate(curves):
        _sanitize_curve_handles(c, max_raw_handle)
        svg_rgb = None
        if c.data.materials and c.data.materials[0]:
            m0 = c.data.materials[0]
            try:
                if m0.use_nodes and m0.node_tree:
                    for nd in m0.node_tree.nodes:
                        if nd.type == "BSDF_PRINCIPLED":
                            cv = nd.inputs["Base Color"].default_value
                            svg_rgb = (float(cv[0]), float(cv[1]), float(cv[2]), 1.0)
                            break
                if svg_rgb is None:
                    dc = m0.diffuse_color
                    svg_rgb = (float(dc[0]), float(dc[1]), float(dc[2]), 1.0)
            except Exception:
                svg_rgb = None

        cxs = [pt.co.x for sp in c.data.splines for pt in sp.bezier_points] + [pt.co.x for sp in c.data.splines for pt in sp.points]
        c_mid_u = ((sum(cxs) / max(1, len(cxs))) - min_x) / svg_w

        for sp in c.data.splines:
            for pt in sp.bezier_points:
                pt.co.x = (pt.co.x - cx) * sc
                pt.co.y = (pt.co.y - min_y) * sc
                pt.handle_left.x = (pt.handle_left.x - cx) * sc
                pt.handle_left.y = (pt.handle_left.y - min_y) * sc
                pt.handle_right.x = (pt.handle_right.x - cx) * sc
                pt.handle_right.y = (pt.handle_right.y - min_y) * sc
            for pt in sp.points:
                pt.co.x = (pt.co.x - cx) * sc
                pt.co.y = (pt.co.y - min_y) * sc

        c.data.dimensions = "2D"
        c.data.fill_mode = "BOTH"
        layer_frac = idx / max(1, n_c - 1)
        # Front layers slightly thinner than backplate AND stepped cleanly forward so EVERY detail sits proud!
        c.data.extrude = extrude * (1.0 - 0.18 * layer_frac) if not is_b1g else extrude
        c.data.bevel_depth = bevel if lid in BEVEL_ALLOWED else 0.0
        c.data.bevel_resolution = 2
        for cc in list(c.users_collection):
            cc.objects.unlink(c)
        col.objects.link(c)
        c.location = (0.0, -step_y * idx if not is_b1g else 0.0, 0.02)
        c.rotation_euler = (math.pi / 2, 0.0, 0.0)
        c.scale = (1.0, 1.0, 1.0)
        c.data.materials.clear()

        if is_b1g:
            c.data.materials.append(b1g_navy if c_mid_u < 0.36 else b1g_cyan)
        elif lid == "georgia" and idx == 1:
            # Make Georgia's iconic oval vivid Bulldog Crimson Red (not dull black!)
            c.data.materials.append(ga_red)
        elif lid in FORCE_GOLD_FRONT:
            gold_c, back_c = FORCE_GOLD_FRONT[lid]
            if idx == n_c - 1:
                c.data.materials.append(make_logo_mat(f"Mat_Logo_{lid}_Gold", gold_c, roughness=0.18, metallic=0.28))
            else:
                c.data.materials.append(make_logo_mat(f"Mat_Logo_{lid}_Back", back_c, roughness=0.24, metallic=0.14))
        elif svg_rgb is not None:
            # ONLY override pure-black SVG fill with school primary on single-path monochrome SVGs (never 2-layer gold+black like Iowa!)
            if (svg_rgb[0] + svg_rgb[1] + svg_rgb[2]) < 0.015 and n_c == 1 and (c1[0] + c1[1] + c1[2]) > 0.35:
                svg_rgb = (*c1, 1.0)
            c.data.materials.append(make_logo_mat(f"Mat_Logo_{lid}_L{idx}", svg_rgb))
        else:
            c.data.materials.append(make_logo_mat(f"Mat_Logo_{lid}_C", (*c1, 1.0) if idx == n_c - 1 else (*c2, 1.0)))
        c.name = f"Logo_{lid}_{idx}"
        c.parent = anim

        # For Arkansas single-layer Razorback silhouette, place a crisp white shadow backplate strictly BEHIND (+0.14m)!
        if lid == "arkansas" and idx == 0:
            back = c.copy()
            back.data = c.data.copy()
            back.data.extrude = extrude * 0.85
            back.data.bevel_depth = bevel * 1.4
            back.location = (0.0, 0.14, -0.02)
            back.scale = (1.05, 1.05, 1.05)
            back.data.materials.clear()
            back.data.materials.append(make_logo_mat("Mat_Logo_arkansas_WhiteRim", (0.98, 0.98, 0.98, 1.0)))
            back.name = "Logo_arkansas_BackRim"
            back.parent = anim
            col.objects.link(back)

    return {"root": root, "anim": anim}
