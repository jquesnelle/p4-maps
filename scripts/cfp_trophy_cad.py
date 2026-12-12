"""Precision CAD builder for the authentic Pentagram College Football Playoff National Championship Trophy.

Faithful to the real trophy silhouette:
  - Sleek satin blackened-bronze pedestal cylinder with subtle front architectural flat
  - Tall gracefully flared 24-karat mirror-gold cone with vertical twin-flange split notches (top apex + bottom V-cleft)
  - Oblique forward-tilted recessed mirror-chrome/gold pointed football almond face reflecting the cerulean sky
  - 4 crisp parallel horizontal recessed football laces centered cleanly on the oblique face

All materials are 100% OptiX-safe (Subsurface Weight = 0.0).
"""
import math
import bmesh
import bpy


def _make_metal(name, rgba, metallic=1.0, roughness=0.07, coat=0.3):
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
        bsdf.inputs["Coat Roughness"].default_value = 0.04
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.0
    return m


def _oblique_cut_y(z):
    """Oblique plane defining the iconic tilted front football face (tilts backward as z rises from 0.635 -> 0.998)."""
    t = (z - 0.635) / 0.363
    return -0.106 + 0.214 * t


def _cone_rx(z):
    """Graceful curved X-radius of the real Pentagram trophy cone (narrow waist -> sleek upper oval -> pointed crown!)."""
    u = max(0.0, min(1.0, (z - 0.33) / 0.67))
    base = 0.056 + 0.098 * (u ** 0.72)
    if z > 0.80:
        qt = min(1.0, (z - 0.80) / 0.20)
        base *= math.sqrt(max(0.015, 1.0 - 0.94 * (qt ** 2.1)))
    return base


def _cone_ry(z):
    u = max(0.0, min(1.0, (z - 0.33) / 0.67))
    base = 0.054 + 0.090 * (u ** 0.72)
    if z > 0.82:
        qt = min(1.0, (z - 0.82) / 0.18)
        base *= math.sqrt(max(0.04, 1.0 - 0.78 * (qt ** 2.0)))
    return base


def build_cfp_trophy(col, name="CFP_Trophy_Real", height=90.0):
    """Build the authentic Pentagram CFP National Championship Trophy normalized so min-Z = 0 and max-Z = height."""
    root = bpy.data.objects.new(name, None)
    col.objects.link(root)

    mat_gold  = _make_metal("Mat_CFP_24K_Gold",   (1.00, 0.72, 0.14, 1.0), metallic=1.0, roughness=0.095, coat=0.30)
    mat_core  = _make_metal("Mat_CFP_DarkGold",   (0.32, 0.21, 0.04, 1.0), metallic=0.95, roughness=0.22, coat=0.10)
    mat_face  = _make_metal("Mat_CFP_SkyChrome",  (0.94, 0.94, 0.96, 1.0), metallic=1.0, roughness=0.025, coat=0.50)
    mat_lace  = _make_metal("Mat_CFP_LaceChrome", (0.14, 0.10, 0.05, 1.0), metallic=0.92, roughness=0.16, coat=0.15)
    mat_base  = _make_metal("Mat_CFP_BronzeBase", (0.032, 0.028, 0.026, 1.0), metallic=0.72, roughness=0.26, coat=0.25)

    # 1. SLEEK SATIN BLACKENED-BRONZE PEDESTAL BASE (z = 0.00 .. 0.33)
    bm_b = bmesh.new()
    segs_b = 64
    r_b = 0.124
    vb_bot, vb_top = [], []
    for k in range(segs_b):
        a = 2.0 * math.pi * k / segs_b
        x = r_b * math.cos(a)
        y = max(-r_b * 0.92, r_b * math.sin(a))
        vb_bot.append(bm_b.verts.new((x * height, y * height, 0.0)))
        vb_top.append(bm_b.verts.new((x * height, y * height, 0.33 * height)))
    for k in range(segs_b):
        k2 = (k + 1) % segs_b
        bm_b.faces.new((vb_bot[k], vb_bot[k2], vb_top[k2], vb_top[k]))
    bm_b.faces.new(vb_top)
    bm_b.faces.new(list(reversed(vb_bot)))
    me_b = bpy.data.meshes.new(f"{name}_BaseMesh")
    bm_b.to_mesh(me_b); bm_b.free()
    me_b.polygons.foreach_set("use_smooth", [True] * len(me_b.polygons))
    me_b.materials.append(mat_base)
    ob_b = bpy.data.objects.new(f"{name}_Base", me_b)
    ob_b.parent = root
    col.objects.link(ob_b)

    # 2. SOLID INNER DARK-GOLD CORE (z = 0.33 .. 0.65) -> eliminates ANY blue sky shining through the lower stem seam!
    bm_c = bmesh.new()
    nz_c, nt_c = 20, 40
    c_rings = []
    for iz in range(nz_c + 1):
        z = 0.33 + 0.32 * (iz / float(nz_c))
        rx = _cone_rx(z) * 0.86
        ry = _cone_ry(z) * 0.86
        row = []
        for it in range(nt_c):
            a = 2.0 * math.pi * it / nt_c
            row.append(bm_c.verts.new((rx * math.cos(a) * height, ry * math.sin(a) * height, z * height)))
        c_rings.append(row)
    for iz in range(nz_c):
        for it in range(nt_c):
            it2 = (it + 1) % nt_c
            bm_c.faces.new((c_rings[iz][it], c_rings[iz][it2], c_rings[iz + 1][it2], c_rings[iz + 1][it]))
    bm_c.faces.new(c_rings[-1])
    bmesh.ops.recalc_face_normals(bm_c, faces=bm_c.faces)
    me_c = bpy.data.meshes.new(f"{name}_CoreMesh")
    bm_c.to_mesh(me_c); bm_c.free()
    me_c.polygons.foreach_set("use_smooth", [True] * len(me_c.polygons))
    me_c.materials.append(mat_core)
    ob_c = bpy.data.objects.new(f"{name}_Core", me_c)
    ob_c.parent = root
    col.objects.link(ob_c)

    # 3. ICONIC TWIN-FLANGE 24K MIRROR-GOLD CONE SHELL (hugging pointed almond silhouette cleanly to the notched crown!)
    bm_g = bmesh.new()
    nz = 72
    nt = 44
    wall = 0.013
    for side in (-1.0, 1.0):
        outer_grid, inner_grid = [], []
        for iz in range(nz + 1):
            u = iz / float(nz)
            z = 0.33 + 0.665 * u
            rx = _cone_rx(z)
            ry = _cone_ry(z)
            y_cut = _oblique_cut_y(z)
            sin_cut = max(-1.0, min(0.96, y_cut / max(1e-5, ry)))

            phi_min = -math.pi * 0.5 + 0.025 if z < 0.64 else max(-math.pi * 0.5 + 0.025, math.asin(sin_cut))
            phi_max = math.pi * 0.5 - (0.075 if z > 0.96 else 0.025)
            if phi_min >= phi_max - 0.03:
                phi_min = phi_max - 0.03

            min_gap = 0.0028 if z < 0.90 else (0.0028 + 0.0062 * ((z - 0.90) / 0.10))

            o_row, i_row = [], []
            for it in range(nt + 1):
                v = it / float(nt)
                phi = phi_min + (phi_max - phi_min) * v
                flute = 1.0 + 0.010 * math.cos(8.0 * phi) * (1.0 - 0.65 * u)
                xo = side * rx * math.cos(phi) * flute
                yo = ry * math.sin(phi) * flute
                if abs(xo) < min_gap:
                    xo = side * min_gap
                scale_in = max(0.55, 1.0 - wall / max(0.028, rx))
                xi = xo * scale_in
                yi = yo * scale_in
                if abs(xi) < min_gap + 0.002:
                    xi = side * (min_gap + 0.002)
                o_row.append(bm_g.verts.new((xo * height, yo * height, z * height)))
                i_row.append(bm_g.verts.new((xi * height, yi * height, z * height)))
            outer_grid.append(o_row)
            inner_grid.append(i_row)

        for iz in range(nz):
            for it in range(nt):
                if side > 0:
                    bm_g.faces.new((outer_grid[iz][it], outer_grid[iz][it + 1], outer_grid[iz + 1][it + 1], outer_grid[iz + 1][it]))
                    bm_g.faces.new((inner_grid[iz][it + 1], inner_grid[iz][it], inner_grid[iz + 1][it], inner_grid[iz + 1][it + 1]))
                else:
                    bm_g.faces.new((outer_grid[iz][it + 1], outer_grid[iz][it], outer_grid[iz + 1][it], outer_grid[iz + 1][it + 1]))
                    bm_g.faces.new((inner_grid[iz][it], inner_grid[iz][it + 1], inner_grid[iz + 1][it + 1], inner_grid[iz + 1][it]))
            if side > 0:
                bm_g.faces.new((inner_grid[iz][0], outer_grid[iz][0], outer_grid[iz + 1][0], inner_grid[iz + 1][0]))
                bm_g.faces.new((outer_grid[iz][nt], inner_grid[iz][nt], inner_grid[iz + 1][nt], outer_grid[iz + 1][nt]))
            else:
                bm_g.faces.new((outer_grid[iz][0], inner_grid[iz][0], inner_grid[iz + 1][0], outer_grid[iz + 1][0]))
                bm_g.faces.new((inner_grid[iz][nt], outer_grid[iz][nt], outer_grid[iz + 1][nt], inner_grid[iz + 1][nt]))
        for it in range(nt):
            bm_g.faces.new((outer_grid[nz][it], outer_grid[nz][it + 1], inner_grid[nz][it + 1], inner_grid[nz][it]))
            bm_g.faces.new((inner_grid[0][it], inner_grid[0][it + 1], outer_grid[0][it + 1], outer_grid[0][it]))

    bmesh.ops.recalc_face_normals(bm_g, faces=bm_g.faces)
    me_g = bpy.data.meshes.new(f"{name}_GoldShellMesh")
    bm_g.to_mesh(me_g); bm_g.free()
    me_g.polygons.foreach_set("use_smooth", [True] * len(me_g.polygons))
    me_g.materials.append(mat_gold)
    ob_g = bpy.data.objects.new(f"{name}_GoldShell", me_g)
    ob_g.parent = root
    col.objects.link(ob_g)

    # 4. ULTRA-SMOOTH PLANAR-CONVEX MIRROR-CHROME POINTED FOOTBALL FACE (reflects clean sky blue like cfb1_74e654.jpg!)
    bm_f = bmesh.new()
    z_bot_a, z_top_a = 0.648, 0.988
    z_mid_a = 0.5 * (z_bot_a + z_top_a)
    z_half = 0.5 * (z_top_a - z_bot_a)
    w_max = 0.106
    n_ang = 64
    n_rad = 10

    rings_f = []
    for ir in range(1, n_rad + 1):
        rf = ir / float(n_rad)
        row = []
        for k in range(n_ang):
            ang = 2.0 * math.pi * k / n_ang
            ct, st = math.cos(ang), math.sin(ang)
            x = rf * w_max * st * (1.0 - 0.18 * (ct * ct))
            z = z_mid_a + rf * z_half * ct
            yf = _oblique_cut_y(z) + 0.014 + 0.005 * (rf * rf)
            row.append(bm_f.verts.new((x * height, yf * height, z * height)))
        rings_f.append(row)
    vc = bm_f.verts.new((0.0, (_oblique_cut_y(z_mid_a) + 0.014) * height, z_mid_a * height))
    for k in range(n_ang):
        k2 = (k + 1) % n_ang
        bm_f.faces.new((vc, rings_f[0][k], rings_f[0][k2]))
    for ir in range(n_rad - 1):
        for k in range(n_ang):
            k2 = (k + 1) % n_ang
            bm_f.faces.new((rings_f[ir][k], rings_f[ir + 1][k], rings_f[ir + 1][k2], rings_f[ir][k2]))
    back_ring = []
    for v_out in rings_f[-1]:
        back_ring.append(bm_f.verts.new((v_out.co.x, v_out.co.y + 0.022 * height, v_out.co.z)))
    for k in range(n_ang):
        k2 = (k + 1) % n_ang
        bm_f.faces.new((rings_f[-1][k2], rings_f[-1][k], back_ring[k], back_ring[k2]))
    bm_f.faces.new(list(reversed(back_ring)))
    bmesh.ops.recalc_face_normals(bm_f, faces=bm_f.faces)
    me_f = bpy.data.meshes.new(f"{name}_FootballFaceMesh")
    bm_f.to_mesh(me_f); bm_f.free()
    me_f.polygons.foreach_set("use_smooth", [True] * len(me_f.polygons))
    me_f.materials.append(mat_face)
    ob_f = bpy.data.objects.new(f"{name}_FootballFace", me_f)
    ob_f.parent = root
    col.objects.link(ob_f)

    # 5. FOUR SLEEK RAZOR-THIN METALLIC HORIZONTAL FOOTBALL LACES (exact proportion to cfb2_969560.jpg!)
    tilt_rad = math.atan2(0.214, 0.363)
    bm_l = bmesh.new()
    for dz_off in (-0.038, -0.0125, +0.0125, +0.038):
        zl = z_mid_a + dz_off
        yl = _oblique_cut_y(zl) + 0.0115
        lw, lh, ld = 0.038 * height, 0.0055 * height, 0.008 * height
        ret = bmesh.ops.create_cube(bm_l, size=1.0)
        for v in ret["verts"]:
            vx, vy, vz = v.co.x * lw, v.co.y * ld, v.co.z * lh
            ry_v = vy * math.cos(tilt_rad) + vz * math.sin(tilt_rad)
            rz_v = -vy * math.sin(tilt_rad) + vz * math.cos(tilt_rad)
            v.co = (vx, yl * height + ry_v, zl * height + rz_v)
    me_l = bpy.data.meshes.new(f"{name}_LacesMesh")
    bm_l.to_mesh(me_l); bm_l.free()
    me_l.materials.append(mat_lace)
    ob_l = bpy.data.objects.new(f"{name}_Laces", me_l)
    ob_l.parent = root
    col.objects.link(ob_l)

    return root
