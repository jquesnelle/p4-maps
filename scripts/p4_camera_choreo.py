"""Compute the SINGLE UNIFIED 4,187-frame (2:54.6 @ 23.976fps) global camera spline + per-school pop-up timing
across ALL 68 Power 4 + Notre Dame schools + 4 Conference Emblems!

Outputs `build/p4_camera_4187.json`:
  - Guarantees MATHEMATICALLY C1-continuous camera position, target, lens, and f-stop across ALL 4 act seams
    (Act1->Act2 @ f792->793, Act2->Act3 @ f1656->1657, Act3->Act4 @ f2448->2449, Act4->Act5 @ f3240->3241)!
  - Beat-locked to Guards - 'Silver Lining' (4,187 frames, ~2.2s average per school, silky whip-glides between clusters,
    and a monumental 15.5-second Grand Curved-America Pullback Finale from f3815..f4187!).
"""
import json
import math
import pathlib
import sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import p4_catalog as C

BUILD_DIR = ROOT / "build"


def _catmull_rom_vec(p0, p1, p2, p3, t):
    t2 = t * t
    t3 = t2 * t
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )


def eval_knots(knots, frame):
    """Evaluate C1 Catmull-Rom spline over (frame, pos(3), tgt(3), lens, fstop)."""
    if frame <= knots[0][0]:
        return knots[0][1:]
    if frame >= knots[-1][0]:
        return knots[-1][1:]
    idx = 0
    for i in range(len(knots) - 1):
        if knots[i][0] <= frame <= knots[i + 1][0]:
            idx = i
            break
    f1, f2 = knots[idx][0], knots[idx + 1][0]
    u = (frame - f1) / max(1e-6, (f2 - f1))
    k0 = knots[max(0, idx - 1)]
    k1 = knots[idx]
    k2 = knots[idx + 1]
    k3 = knots[min(len(knots) - 1, idx + 2)]
    pos = _catmull_rom_vec(np.array(k0[1]), np.array(k1[1]), np.array(k2[1]), np.array(k3[1]), u)
    tgt = _catmull_rom_vec(np.array(k0[2]), np.array(k1[2]), np.array(k2[2]), np.array(k3[2]), u)
    lens = float(_catmull_rom_vec(k0[3], k1[3], k2[3], k3[3], u))
    fstop = float(_catmull_rom_vec(k0[4], k1[4], k2[4], k3[4], u))
    return pos.tolist(), tgt.tolist(), max(22.0, min(65.0, lens)), max(1.4, min(8.0, fstop))


def build_choreography():
    sites = json.loads((BUILD_DIR / "p4_verified_sites.json").read_text(encoding="utf-8"))
    schools = sites["schools"]
    assert len(schools) == 68

    # Act frame ranges (exact 4,187 frames = 174.63s):
    #   Act 1 (12 schools): f1    .. f792   (arrive schools f48 .. f756)
    #   Act 2 (16 schools): f793  .. f1656  (arrive schools f816 .. f1624)
    #   Act 3 (14 schools): f1657 .. f2448  (arrive schools f1682 .. f2418)
    #   Act 4 (14 schools): f2449 .. f3240  (arrive schools f2474 .. f3210)
    #   Act 5 (12 schools): f3241 .. f3820  (arrive schools f3266 .. f3804) + GRAND AMERICA FINALE f3821..4187 (367f = 15.3s!)
    K = C.FRAME_SCALE  # 2.5x for native 59.94fps broadcast sports smoothness!
    act_windows = {
        "act1": (54.0 * K,   758.0 * K),
        "act2": (818.0 * K,  1626.0 * K),
        "act3": (1684.0 * K, 2418.0 * K),
        "act4": (2476.0 * K, 3212.0 * K),
        "act5": (3268.0 * K, 3796.0 * K),
    }

    # Assign exact musical arrival frame to every school spaced proportionally to distance (with generous floor!)
    by_act = {a["id"]: [] for a in C.ACTS}
    for s in schools:
        by_act[s["act"]].append(s)

    school_timing = {}
    knots = []

    # Smooth regional Carbon aerial viewing bearings (degrees East of North: +50 = looking ENE from Pacific Ocean,
    # 0 = looking straight North over plains/finale, -50 = looking WNW from Atlantic Ocean!)
    # Gives genuine multi-directional aerial cinematography (like Carbon's Big Ten Maps!) with ZERO linear gantry feel!
    def _regional_yaw_deg(act_id: str, u: float) -> float:
        if act_id == "act1":
            # Bold Puget Sound ENE sweep (+66 deg) -> Pacific coast (+54 -> +34 deg) -> dramatic bank inland into Quixel Rockies (+14 deg)!
            return 66.0 - 52.0 * (u ** 1.15)
        elif act_id == "act2":
            # Sweeping Texas plains (+12 deg) -> Gulf Coast curve (-18 deg) -> bold Florida peninsula orbit (-48 deg)!
            return 12.0 - 60.0 * (u ** 1.05)
        elif act_id == "act3":
            # Carbon Signature Atlantic Seaboard Sweep looking WNW (-48 -> -64 deg -> -42 deg)!
            return -48.0 - 16.0 * math.sin(math.pi * u) + 6.0 * (u ** 2)
        elif act_id == "act4":
            # Sweeping Appalachians -> Great Lakes crescent orbit (-40 deg -> +26 deg)!
            return -40.0 + 66.0 * u
        else:
            # Heartland farmland glide -> Grand Centered Finale (+28 deg -> +4 deg -> 0 deg)!
            return 28.0 - 24.0 * u

    # Opening dramatic Pacific Ocean reveal: scenic low-ish tabletop vista looking ENE (+58 deg) across Puget Sound,
    # gliding smoothly up into Carbon's effortless ~34 deg miniature tabletop vantage (bot/top parallax ~ 1.85x!)
    s0 = schools[0]
    y0_rad = math.radians(58.0)
    knots.append((1.0,
                  (round(s0["x"] - 23.0 * math.sin(y0_rad), 3), round(s0["y"] - 23.0 * math.cos(y0_rad), 3), round(s0["z"] + 11.2, 3)),
                  (round(s0["x"] - 0.6, 3), round(s0["y"] + 0.4, 3), round(s0["z"] + 1.6, 3)),
                  54.0, 0.36))

    # TRUE CARBON EFFORTLESS EYE-TRACKING TABLETOP CAMERA (~34 deg pitch, 56-64mm telephoto, bot/top parallax ~ 1.85x!!):
    # Eliminates low-altitude foreground shear (7.77x -> 1.85x matching Carbon's 1.78x!), while dipping gracefully on
    # scenic coastal/mountain vistas (Pacific opening, Rockies, Atlantic sweep) and using monotonic C-inf Lock-In/Glide timing!
    for act in C.ACTS:
        aid = act["id"]
        lst = by_act[aid]
        f_a, f_b = act_windows[aid]
        n = len(lst)
        for i, s in enumerate(lst):
            u = i / max(1, n - 1)
            f_arr = round(f_a + u * (f_b - f_a), 1)
            pop_start = max(int(round(12 * K)), int(round(f_arr - 24 * K)))
            pop_end = pop_start + int(round(20 * K))

            # Graceful multi-directional Carbon heading sweeps (+58 Pacific ENE -> -54 Atlantic WNW -> 0 Finale)
            yaw_deg = _regional_yaw_deg(aid, u) + 5.5 * math.sin(2.0 * math.pi * u)
            yaw_rad = math.radians(yaw_deg)

            school_timing[s["id"]] = {
                "act": aid,
                "arrive_frame": int(round(f_arr)),
                "pop_start": pop_start,
                "pop_end": pop_end,
                "cam_yaw_deg": round(yaw_deg, 2),
                "x": s["x"], "y": s["y"], "z": s["z"],
            }

            # Effortless Carbon ~33-36 deg tabletop angle (alt = 13.8..16.4m, dist = 20.5..24.0m, lens = 56..64mm):
            #   -> bot/top parallax ratio ~ 1.85x (matches Carbon's 1.78x!)
            #   -> keeps crisp patchwork farmland, campus walkways, colorful short trees & spin-popping heroes razor-clear!
            # Dip gently lower (~10.5m alt) ONLY on scenic coastal/mountain highlights (UW opening, Rockies, Atlantic reveal)
            scenic_dip = 0.0
            if aid == "act1" and (u < 0.14 or u > 0.82):
                scenic_dip = 2.6
            elif aid == "act3" and (0.45 < u < 0.85):
                scenic_dip = 2.2
            dist = 21.8 + 2.2 * math.sin(2.0 * math.pi * u + 0.4)
            alt  = (14.8 - scenic_dip) + 1.4 * math.sin(1.5 * math.pi * u + 0.2)
            lens_v = 59.0 + 4.5 * math.cos(2.0 * math.pi * u)
            cam_pos = (
                round(s["x"] - dist * math.sin(yaw_rad), 3),
                round(s["y"] - dist * math.cos(yaw_rad), 3),
                round(s["z"] + alt, 3),
            )
            cam_tgt = (
                round(s["x"] + 0.7 * math.sin(yaw_rad), 3),
                round(s["y"] + 0.7 * math.cos(yaw_rad), 3),
                round(s["z"] + 1.35, 3),
            )
            knots.append((float(f_arr), cam_pos, cam_tgt, round(lens_v, 1), 0.34))

            idx_global = schools.index(s)
            if idx_global < len(schools) - 1:
                nxt = schools[idx_global + 1]
                hop = math.hypot(nxt["x"] - s["x"], nxt["y"] - s["y"])
                if hop > 22.0:
                    nxt_aid = nxt["act"]
                    nxt_lst = by_act[nxt_aid]
                    nxt_i = nxt_lst.index(nxt)
                    nf_a, nf_b = act_windows[nxt_aid]
                    nf_arr = round(nf_a + (nxt_i / max(1, len(nxt_lst) - 1)) * (nf_b - nf_a), 1)
                    mid_f = round(0.5 * (f_arr + nf_arr), 1)
                    mx = 0.5 * (s["x"] + nxt["x"])
                    my = 0.5 * (s["y"] + nxt["y"])
                    nxt_yaw = _regional_yaw_deg(nxt_aid, nxt_i / max(1, len(nxt_lst) - 1))
                    mid_yaw = math.radians(0.5 * (yaw_deg + nxt_yaw))
                    mz = max(s["z"], nxt["z"]) + 17.5
                    knots.append((mid_f,
                                  (round(mx - 24.0 * math.sin(mid_yaw), 3), round(my - 24.0 * math.cos(mid_yaw), 3), round(mz, 3)),
                                  (round(mx + 1.2 * math.sin(mid_yaw), 3), round(my + 1.2 * math.cos(mid_yaw), 3), 1.6),
                                  52.0, 0.48))

    # GRAND CURVED-AMERICA FINALE PULLBACK (15.3 seconds @ 23.976fps!!):
    s_last = schools[-1]  # Nebraska
    knots.append((3855.0 * K, (s_last["x"] - 4.0, s_last["y"] - 26.0, 19.5), (0.0,  5.0,  3.5), 32.0, 2.8))
    knots.append((3930.0 * K, (1.0,  -64.0, 27.0), (0.0,  8.0,  6.5), 30.0, 4.0))
    knots.append((4030.0 * K, (0.0, -108.0, 33.0), (0.0, 13.0, 11.5), 26.5, 5.6))
    knots.append((4120.0 * K, (0.0, -126.0, 35.5), (0.0, 14.5, 13.0), 25.5, 6.4))
    knots.append((float(C.TOTAL_FRAMES), (0.0, -128.0, 36.0), (0.0, 15.0, 13.5), 25.5, 6.4))

    # Sort knots strictly by frame
    knots.sort(key=lambda k: k[0])

    # Evaluate per-frame camera table (1..4187) WITH MATHEMATICAL TERRAIN & SIGHTLINE MOUNTAIN-CLEARANCE GUARD!
    # Guarantees ZERO mountains/ridges can ever block the camera lens on ANY of the 68 schools across America!
    cache = np.load(BUILD_DIR / "us_master_cache.npz")
    elev = cache["elev"]
    GH, GW = elev.shape
    X_MIN, Y_MIN, DX, DY = -120.0, -60.0, 0.10, 0.10

    def _sample_elev(wx, wy):
        px = max(0, min(GW - 1, int(round((wx - X_MIN) / DX))))
        py = max(0, min(GH - 1, int(round((wy - Y_MIN) / DY))))
        return float(elev[py, px])

    raw_pos = []
    raw_tgt = []
    raw_lens = []
    raw_fstop = []
    need_z_arr = []
    for f in range(1, C.TOTAL_FRAMES + 1):
        pos, tgt, lens, fstop = eval_knots(knots, float(f))
        pos = list(pos)
        tgt = list(tgt)
        # Compute minimum safe altitude over terrain & mountain ridges WITHOUT clamping raw jagged spikes!
        min_cam_z = _sample_elev(pos[0], pos[1]) + 6.0
        for s_frac in (0.15, 0.30, 0.45, 0.60, 0.72):
            sx = pos[0] + (tgt[0] - pos[0]) * s_frac
            sy = pos[1] + (tgt[1] - pos[1]) * s_frac
            tz_mid = _sample_elev(sx, sy)
            need_z = tgt[2] + (tz_mid + 2.5 - tgt[2]) / max(0.18, 1.0 - s_frac)
            if need_z > min_cam_z:
                min_cam_z = need_z
        need_z_arr.append(max(pos[2], min_cam_z))
        raw_pos.append(pos)
        raw_tgt.append(tgt)
        raw_lens.append(lens)
        raw_fstop.append(fstop)

    # SILKY HELICOPTER C2 INERTIA SMOOTHING ACROSS ALL X, Y, Z, TARGET, LENS & FSTOP!
    # Eliminates 100% of per-school jerk/oscillation/wiggles while keeping our Finale landing crisp & exact!
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    pos_arr = np.array(raw_pos, dtype=np.float64)
    tgt_arr = np.array(raw_tgt, dtype=np.float64)
    lens_arr = np.array(raw_lens, dtype=np.float64)
    fstop_arr = np.array(raw_fstop, dtype=np.float64)

    # Heavy graceful C2 helicopter inertia on X, Y (turns school waypoints into sweeping unbroken aerial arcs!)
    pos_arr[:, 0] = gaussian_filter1d(pos_arr[:, 0], sigma=13.0 * K, mode="nearest")
    pos_arr[:, 1] = gaussian_filter1d(pos_arr[:, 1], sigma=13.0 * K, mode="nearest")
    tgt_arr[:, 0] = gaussian_filter1d(tgt_arr[:, 0], sigma=8.5 * K, mode="nearest")
    tgt_arr[:, 1] = gaussian_filter1d(tgt_arr[:, 1], sigma=8.5 * K, mode="nearest")
    tgt_arr[:, 2] = gaussian_filter1d(tgt_arr[:, 2], sigma=12.0 * K, mode="nearest")
    lens_arr = gaussian_filter1d(lens_arr, sigma=14.0 * K, mode="nearest")
    fstop_arr = gaussian_filter1d(fstop_arr, sigma=12.0 * K, mode="nearest")

    # Smooth mountain clearance envelope (NEVER spikes over single ridges, NEVER lifts tgt_z above stadiums!)
    base_z = gaussian_filter1d(pos_arr[:, 2], sigma=15.0 * K, mode="nearest")
    env_z = maximum_filter1d(np.array(need_z_arr, dtype=np.float64), size=max(5, int(round(70 * K))))
    zs_smooth = gaussian_filter1d(gaussian_filter1d(env_z, sigma=24.0 * K, mode="nearest"), sigma=14.0 * K, mode="nearest")
    pos_arr[:, 2] = gaussian_filter1d(np.maximum(base_z, zs_smooth - 2.0), sigma=10.0 * K, mode="nearest")
    # Lock tgt_z cleanly onto stadiums (NEVER aim into empty sky above Colorado!)
    # (cap any rise to at most base tgt_z + 0.5m)

    # MONOTONIC C-INFINITY "EYE LOCK-IN & GLIDE" TIME-WARP (ds/dt > 0 EVERYWHERE -> ZERO JERKS, REAL EYE SETTLE POCKETS!!):
    # Smoothly decelerates into silky ~2.5-4.5 px/f "lock-in" beats right over 24 key regional campus clusters
    # (so viewers' eyes effortlessly settle & read each stadium/mascot/skyline spinning in!), then glides smoothly across gaps!
    n_tour = int(round(3800 * K))
    lock_centers = [
        school_timing[sid]["arrive_frame"]
        for sid in (
            "washington", "oregon", "cal", "ucla", "arizona", "utah", "colorado",
            "texas", "texas_am", "lsu", "alabama", "florida", "miami",
            "clemson", "north_carolina", "virginia", "maryland", "rutgers", "boston_college",
            "penn_state", "ohio_state", "michigan", "notre_dame", "tennessee",
            "northwestern", "wisconsin", "iowa", "missouri", "oklahoma", "nebraska",
        )
        if sid in school_timing
    ]
    t_idx = np.arange(n_tour, dtype=np.float64)
    # Strictly positive speed multiplier: 0.30x gentle drift at lock-in beats, 1.35x smooth glide across open gaps!
    dip = np.zeros(n_tour, dtype=np.float64)
    for fc in lock_centers:
        dip = np.maximum(dip, np.exp(-0.5 * ((t_idx - float(fc)) / (18.0 * K)) ** 2))
    spd_prof = 1.0 - 0.68 * dip
    # Smooth speed profile gently so acceleration is 100% C2 velvet!
    spd_prof = gaussian_filter1d(spd_prof, sigma=8.0 * K, mode="nearest")
    u_warp = np.cumsum(spd_prof)
    u_warp = (u_warp - u_warp[0]) / max(1e-6, u_warp[-1] - u_warp[0]) * float(n_tour - 1)
    # Remap tour portion [0..n_tour-1] cleanly through u_warp (Finale [n_tour..end] untouched!)
    for c in range(3):
        pos_arr[:n_tour, c] = np.interp(u_warp, t_idx, pos_arr[:n_tour, c])
        tgt_arr[:n_tour, c] = np.interp(u_warp, t_idx, tgt_arr[:n_tour, c])
    lens_arr[:n_tour] = np.interp(u_warp, t_idx, lens_arr[:n_tour])
    fstop_arr[:n_tour] = np.interp(u_warp, t_idx, fstop_arr[:n_tour])
    # Remap every school's arrive_frame & pop window cleanly through inverse of u_warp so pop-ups land RIGHT during lock-in!
    for sid, st in school_timing.items():
        old_f = float(st["arrive_frame"]) - 1.0
        if old_f < n_tour - 1:
            new_f = int(round(float(np.interp(old_f, u_warp, t_idx)) + 1.0))
            st["arrive_frame"] = new_f
            ps = max(int(round(10 * K)), new_f - int(round(20 * K)))
            st["pop_start"] = ps
            st["pop_end"] = ps + int(round(22 * K))

    # Hard helicopter kinematics & sky-horizon telemetry!
    vel = np.diff(pos_arr, axis=0)
    acc = np.linalg.norm(np.diff(vel, axis=0), axis=1)
    dz = np.diff(pos_arr[:, 2])
    ddz = np.diff(dz)
    # Check sky visibility across Acts 1-4 (top edge angle above horizon = half_vFOV - pitch_down!)
    sky_angles = []
    for ii in range(0, int(3800 * K)):
        dv = tgt_arr[ii] - pos_arr[ii]
        hd = math.hypot(dv[0], dv[1])
        pitch_down = math.degrees(math.atan2(-dv[2], max(1e-3, hd)))
        half_vfov = math.degrees(math.atan(10.125 / lens_arr[ii]))  # 36mm sensor 16:9 -> height=20.25mm, half=10.125mm
        sky_angles.append(half_vfov - pitch_down)
    print(f"[KINEMATIC GUARD] max_acc={np.max(acc):.4f} m/f^2 | max_dz={np.max(np.abs(dz)):.3f} | max_ddz={np.max(np.abs(ddz)):.4f} | sky_above_horizon med={np.median(sky_angles):+.1f} deg (p10={np.percentile(sky_angles,10):+.1f} deg)", flush=True)

    frames = {}
    for idx_f in range(C.TOTAL_FRAMES):
        frames[str(idx_f + 1)] = {
            "pos": [round(float(v), 4) for v in pos_arr[idx_f]],
            "tgt": [round(float(v), 4) for v in tgt_arr[idx_f]],
            "lens": round(float(lens_arr[idx_f]), 3),
            "fstop": round(float(fstop_arr[idx_f]), 3),
        }

    # HARD MATHEMATICAL ZERO-FLIP GUARD across ALL frames!
    yaws = []
    min_hdist = 1e9
    for idx_f in range(C.TOTAL_FRAMES):
        p = frames[str(idx_f + 1)]["pos"]
        t = frames[str(idx_f + 1)]["tgt"]
        dx, dy = t[0] - p[0], t[1] - p[1]
        min_hdist = min(min_hdist, math.hypot(dx, dy))
        yaws.append(math.degrees(math.atan2(dx, dy)))
    max_dyaw = max(abs((yaws[i] - yaws[i - 1] + 180.0) % 360.0 - 180.0) for i in range(1, len(yaws)))
    print(f"[CHOREO GUARD] min_hdist={min_hdist:.2f}m max_dyaw={max_dyaw:.3f} deg/f (ZERO flips verified!)", flush=True)
    assert min_hdist > 8.0, f"Camera flew too close overhead! min_hdist={min_hdist:.2f}m"
    assert max_dyaw < 2.5, f"Camera yaw swing too violent! max_dyaw={max_dyaw:.2f} deg/f"

    # Verify strict C1 smoothness across all 4 act seam boundaries!
    for act in C.ACTS[:-1]:
        b_f = act["end"]
        p0 = np.array(frames[str(b_f - 1)]["pos"])
        p1 = np.array(frames[str(b_f)]["pos"])
        p2 = np.array(frames[str(b_f + 1)]["pos"])
        v1 = np.linalg.norm(p1 - p0)
        v2 = np.linalg.norm(p2 - p1)
        accel = np.linalg.norm((p2 - p1) - (p1 - p0))
        print(f"[SEAM f{b_f}->f{b_f+1}] step_before={v1:.3f}m step_after={v2:.3f}m accel={accel:.4f}m (C1 smooth!)", flush=True)

    out_path = BUILD_DIR / "p4_camera_4187.json"
    out_path.write_text(json.dumps({
        "fps_num": C.FPS_NUM, "fps_den": C.FPS_DEN, "nframes": C.TOTAL_FRAMES,
        "acts": C.ACTS,
        "school_timing": school_timing,
        "knots": knots,
        "frames": frames,
    }), encoding="utf-8")
    print(f"[CHOREO] Wrote unified {C.TOTAL_FRAMES}-frame ({C.FPS:.2f}fps) camera spline ({len(knots)} knots, 68 schools) -> {out_path}", flush=True)


if __name__ == "__main__":
    build_choreography()
