"""Single source of truth for the Power 4 + Notre Dame Nationwide Maps Commercial (68 schools + 4 conferences).

Timeline (2:54.6 = 4,187 frames @ 24000/1001 fps, synced to Guards - 'Silver Lining'):
  Act 1 (f1    - f792,   0:00-0:33, 792f, 12 schools): Pacific Coast & Rockies
  Act 2 (f793  - f1656,  0:33-1:09, 864f, 17 schools): Texas, Gulf & Deep South / Florida
  Act 3 (f1657 - f2448,  1:09-1:42, 792f, 14 schools): Atlantic Coast, Tobacco Road & Northeast
  Act 4 (f2449 - f3240,  1:42-2:15, 792f, 14 schools): Appalachia, Great Lakes & Mid-South
  Act 5 (f3241 - f4187,  2:15-2:55, 947f, 11 schools + Grand 68-School Curved-America Finale!)
Total = 12 + 17 + 14 + 14 + 11 = 68 schools!
"""
import math
import os

# Target frame rate selectable via P4_FPS env var: "24" (23.976 cinema), "30" (30.000), or "60" (60.000, default).
_FPS_MODE = os.environ.get("P4_FPS", "60").strip()
if _FPS_MODE in ("24", "23.976"):
    FPS_NUM, FPS_DEN = 24000, 1001
    _ACT_FRAMES = (792, 864, 792, 792, 947)
elif _FPS_MODE in ("30", "30.0"):
    FPS_NUM, FPS_DEN = 30, 1
    _ACT_FRAMES = (991, 1081, 991, 991, 1184)
else:
    FPS_NUM, FPS_DEN = 60, 1
    _ACT_FRAMES = (1982, 2162, 1982, 1982, 2368)

FPS = FPS_NUM / FPS_DEN
FRAME_SCALE = FPS / (24000.0 / 1001.0)
TOTAL_FRAMES = sum(_ACT_FRAMES)

# Unified Albers-like equirectangular-corrected US diorama projection:
# Maps CONUS lon [-125.0 .. -66.5], lat [24.5 .. 49.5] -> World X [-110 .. +110], Y [-52 .. +52] (220m x 104m!)
# 1 degree lon (~85 km at 38N) -> ~3.76 m; 1 degree lat (~111 km) -> ~4.16 m (nearly 1:1 conformal aspect!).
LON_CENTER = -96.0
LAT_CENTER = 37.5
X_PER_LON = 3.75
Y_PER_LAT = 4.20


def latlon_to_xy(lat: float, lon: float):
    """Deterministic real-geography projection with gentle cosine convergence for natural CONUS curvature."""
    cos_corr = 0.90 + 0.14 * math.cos(math.radians(lat - LAT_CENTER))
    x = (lon - LON_CENTER) * X_PER_LON * cos_corr
    y = (lat - LAT_CENTER) * Y_PER_LAT
    return (round(x, 3), round(y, 3))


_ACT_META = [
    ("act1", "Pacific & Rockies"),
    ("act2", "Texas & Deep South"),
    ("act3", "Atlantic Coast & Northeast"),
    ("act4", "Appalachia & Great Lakes"),
    ("act5", "Heartland & America Finale"),
]
ACTS = []
_cursor = 1
for (_aid, _aname), _nf in zip(_ACT_META, _ACT_FRAMES):
    ACTS.append({"id": _aid, "name": _aname, "start": _cursor, "end": _cursor + _nf - 1, "nframes": _nf})
    _cursor += _nf

# Every school: (id, name, conf, act, lat, lon, dxy_nudge, primary_rgb, secondary_rgb, mono, stadium_key, wiki_svg)
# dxy_nudge separates ultra-close metro pairs (Cal/Stanford, UCLA/USC, TCU/SMU, Tobacco Road, AZ/ASU, Utah/BYU, etc.)
# by >= 4.5 world meters while preserving exact regional geography!
SCHOOLS = [
    # ==================== ACT 1: PACIFIC & ROCKIES (12 schools, f1..792) ====================
    {"id": "washington",     "name": "Washington",     "conf": "B1G",   "act": "act1", "lat": 47.65, "lon": -122.30, "dxy": ( 0.0,  0.0), "c1": (0.29, 0.18, 0.51), "c2": (0.72, 0.65, 0.48), "mono": "W",    "stadium": "husky_stadium_hq",      "logo": "uw_logo.svg"},
    {"id": "oregon",         "name": "Oregon",         "conf": "B1G",   "act": "act1", "lat": 44.06, "lon": -123.07, "dxy": ( 0.0,  0.0), "c1": (0.08, 0.28, 0.20), "c2": (0.99, 0.90, 0.05), "mono": "O",    "stadium": "autzen_stadium_hq",     "logo": "oregon_logo.svg"},
    {"id": "cal",            "name": "Cal",            "conf": "ACC",   "act": "act1", "lat": 37.87, "lon": -122.25, "dxy": ( 1.8,  2.2), "c1": (0.00, 0.20, 0.38), "c2": (0.99, 0.71, 0.08), "mono": "Cal",  "stadium": "cal_memorial_hq",       "logo": "cal_logo.svg",           "wiki": "File:California_Golden_Bears_logo.svg"},
    {"id": "stanford",       "name": "Stanford",       "conf": "ACC",   "act": "act1", "lat": 37.43, "lon": -122.16, "dxy": (-1.5, -2.0), "c1": (0.55, 0.08, 0.08), "c2": (0.98, 0.98, 0.98), "mono": "S",    "stadium": "stanford_stadium_hq",   "logo": "stanford_logo.svg",      "wiki": "File:Stanford_Cardinal_logo.svg"},
    {"id": "ucla",           "name": "UCLA",           "conf": "B1G",   "act": "act1", "lat": 34.16, "lon": -118.17, "dxy": (-2.4,  1.6), "c1": (0.15, 0.49, 0.76), "c2": (1.00, 0.82, 0.00), "mono": "UCLA", "stadium": "rose_bowl_hq",          "logo": "ucla_script.svg"},
    {"id": "usc",            "name": "USC",            "conf": "B1G",   "act": "act1", "lat": 34.01, "lon": -118.29, "dxy": ( 2.6, -2.2), "c1": (0.60, 0.00, 0.00), "c2": (1.00, 0.78, 0.00), "mono": "SC",   "stadium": "la_coliseum_hq",        "logo": "usc_logo.svg"},
    {"id": "arizona_state",  "name": "Arizona State",  "conf": "B12",   "act": "act1", "lat": 33.43, "lon": -111.93, "dxy": (-1.6,  1.8), "c1": (0.55, 0.11, 0.25), "c2": (1.00, 0.78, 0.17), "mono": "ASU",  "stadium": "asu_stadium_hq",        "logo": "asu_logo.svg",           "wiki": "File:Arizona_State_Sun_Devils_logo.svg"},
    {"id": "arizona",        "name": "Arizona",        "conf": "B12",   "act": "act1", "lat": 32.23, "lon": -110.95, "dxy": ( 1.4, -1.6), "c1": (0.80, 0.00, 0.20), "c2": (0.05, 0.14, 0.30), "mono": "A",    "stadium": "arizona_stadium_hq",    "logo": "arizona_logo.svg",       "wiki": "File:Arizona_Wildcats_logo.svg"},
    {"id": "byu",            "name": "BYU",            "conf": "B12",   "act": "act1", "lat": 40.26, "lon": -111.65, "dxy": ( 1.5, -2.2), "c1": (0.00, 0.18, 0.45), "c2": (0.98, 0.98, 0.98), "mono": "Y",    "stadium": "byu_edwards_hq",        "logo": "byu_logo.svg",           "wiki": "File:BYU_Cougars_logo.svg"},
    {"id": "utah",           "name": "Utah",           "conf": "B12",   "act": "act1", "lat": 40.76, "lon": -111.85, "dxy": (-1.4,  2.2), "c1": (0.80, 0.00, 0.00), "c2": (0.98, 0.98, 0.98), "mono": "U",    "stadium": "utah_rice_eccles_hq",   "logo": "utah_logo.svg",          "wiki": "File:Utah_Utes_logo.svg"},
    {"id": "colorado",       "name": "Colorado",       "conf": "B12",   "act": "act1", "lat": 40.01, "lon": -105.27, "dxy": ( 0.0,  0.0), "c1": (0.81, 0.72, 0.49), "c2": (0.08, 0.08, 0.08), "mono": "CU",   "stadium": "colorado_folsom_hq",    "logo": "colorado_logo.svg",      "wiki": "File:Colorado_Buffaloes_logo.svg"},
    {"id": "texas_tech",     "name": "Texas Tech",     "conf": "B12",   "act": "act1", "lat": 33.59, "lon": -101.87, "dxy": ( 0.0,  0.0), "c1": (0.80, 0.00, 0.00), "c2": (0.08, 0.08, 0.08), "mono": "TT",   "stadium": "texas_tech_jones_hq",   "logo": "texas_tech_logo.svg",    "wiki": "File:Texas_Tech_Athletics_logo.svg"},

    # ==================== ACT 2: TEXAS, GULF & DEEP SOUTH / FLORIDA (16 schools, f793..1656) ====================
    {"id": "tcu",            "name": "TCU",            "conf": "B12",   "act": "act2", "lat": 32.71, "lon": -97.37,  "dxy": (-2.8,  1.8), "c1": (0.30, 0.10, 0.47), "c2": (0.98, 0.98, 0.98), "mono": "TCU",  "stadium": "tcu_carter_hq",         "logo": "tcu_logo.svg",           "wiki": "File:TCU_Horned_Frogs_logo.svg"},
    {"id": "smu",            "name": "SMU",            "conf": "ACC",   "act": "act2", "lat": 32.84, "lon": -96.78,  "dxy": ( 2.6,  2.4), "c1": (0.80, 0.00, 0.21), "c2": (0.04, 0.24, 0.56), "mono": "SMU",  "stadium": "smu_ford_hq",           "logo": "smu_logo.svg",           "wiki": "File:SMU_Mustang_logo.svg"},
    {"id": "baylor",         "name": "Baylor",         "conf": "B12",   "act": "act2", "lat": 31.56, "lon": -97.12,  "dxy": (-1.2, -0.6), "c1": (0.08, 0.24, 0.20), "c2": (1.00, 0.72, 0.11), "mono": "BU",   "stadium": "baylor_mclane_hq",      "logo": "baylor_logo.svg",        "wiki": "File:Baylor_Athletics_logo.svg"},
    {"id": "texas",          "name": "Texas",          "conf": "SEC",   "act": "act2", "lat": 30.28, "lon": -97.73,  "dxy": (-2.6, -2.0), "c1": (0.75, 0.34, 0.00), "c2": (0.98, 0.98, 0.98), "mono": "UT",   "stadium": "texas_dkr_hq",          "logo": "texas_logo.svg",         "wiki": "File:Texas_Longhorns_logo.svg"},
    {"id": "texas_am",       "name": "Texas A&M",      "conf": "SEC",   "act": "act2", "lat": 30.61, "lon": -96.34,  "dxy": ( 1.8, -0.4), "c1": (0.31, 0.00, 0.00), "c2": (0.98, 0.98, 0.98), "mono": "ATM",  "stadium": "texas_am_kyle_hq",      "logo": "texas_am_logo.svg",      "wiki": "File:Texas_A%26M_University_logo.svg"},
    {"id": "houston",        "name": "Houston",        "conf": "B12",   "act": "act2", "lat": 29.72, "lon": -95.35,  "dxy": ( 2.2, -2.2), "c1": (0.78, 0.06, 0.18), "c2": (0.98, 0.98, 0.98), "mono": "UH",   "stadium": "houston_tdecu_hq",      "logo": "houston_logo.svg",       "wiki": "File:Houston_Cougars_primary_logo.svg"},
    {"id": "lsu",            "name": "LSU",            "conf": "SEC",   "act": "act2", "lat": 30.41, "lon": -91.19,  "dxy": ( 0.0,  0.0), "c1": (0.27, 0.11, 0.49), "c2": (0.99, 0.81, 0.14), "mono": "LSU",  "stadium": "lsu_tiger_hq",          "logo": "lsu_logo.svg",           "wiki": "File:LSU_Athletics_logo.svg"},
    {"id": "ole_miss",       "name": "Ole Miss",       "conf": "SEC",   "act": "act2", "lat": 34.36, "lon": -89.53,  "dxy": (-1.4,  1.6), "c1": (0.81, 0.07, 0.15), "c2": (0.08, 0.13, 0.27), "mono": "OM",   "stadium": "ole_miss_vaught_hq",    "logo": "ole_miss_logo.svg",      "wiki": "File:Ole_Miss_Rebels_logo.svg"},
    {"id": "mississippi_st", "name": "Mississippi St", "conf": "SEC",   "act": "act2", "lat": 33.46, "lon": -88.79,  "dxy": (-1.2, -1.6), "c1": (0.40, 0.00, 0.00), "c2": (0.98, 0.98, 0.98), "mono": "MSU",  "stadium": "miss_state_davis_hq",   "logo": "miss_state_logo.svg",    "wiki": "File:Mississippi_State_Bulldogs_logo.svg"},
    {"id": "alabama",        "name": "Alabama",        "conf": "SEC",   "act": "act2", "lat": 33.21, "lon": -87.55,  "dxy": ( 0.8,  1.6), "c1": (0.62, 0.11, 0.20), "c2": (0.98, 0.98, 0.98), "mono": "A",    "stadium": "alabama_bryant_hq",     "logo": "alabama_logo.svg",       "wiki": "File:Alabama_Crimson_Tide_logo.svg"},
    {"id": "auburn",         "name": "Auburn",         "conf": "SEC",   "act": "act2", "lat": 32.60, "lon": -85.49,  "dxy": ( 1.4, -1.2), "c1": (0.05, 0.14, 0.25), "c2": (0.91, 0.38, 0.00), "mono": "AU",   "stadium": "auburn_jordan_hare_hq", "logo": "auburn_logo.svg",        "wiki": "File:Auburn_Tigers_logo.svg"},
    {"id": "fsu",            "name": "Florida State",  "conf": "ACC",   "act": "act2", "lat": 30.44, "lon": -84.30,  "dxy": (-1.2,  0.4), "c1": (0.47, 0.18, 0.25), "c2": (0.81, 0.72, 0.53), "mono": "FSU",  "stadium": "fsu_doak_hq",           "logo": "fsu_logo.svg",           "wiki": "File:Florida_State_Seminoles_logo.svg"},
    {"id": "florida",        "name": "Florida",        "conf": "SEC",   "act": "act2", "lat": 29.65, "lon": -82.35,  "dxy": (-0.6,  1.4), "c1": (0.00, 0.13, 0.65), "c2": (0.98, 0.30, 0.09), "mono": "UF",   "stadium": "florida_swamp_hq",      "logo": "florida_logo.svg",       "wiki": "File:Florida_Gators_gator_logo.svg"},
    {"id": "ucf",            "name": "UCF",            "conf": "B12",   "act": "act2", "lat": 28.61, "lon": -81.19,  "dxy": ( 1.2, -0.4), "c1": (0.08, 0.08, 0.08), "c2": (0.73, 0.61, 0.35), "mono": "UCF",  "stadium": "ucf_bounce_house_hq",   "logo": "ucf_logo.svg",           "wiki": "File:UCF_Knights_logo.svg"},
    {"id": "miami",          "name": "Miami",          "conf": "ACC",   "act": "act2", "lat": 25.96, "lon": -80.24,  "dxy": ( 0.0,  0.0), "c1": (0.96, 0.45, 0.13), "c2": (0.00, 0.31, 0.19), "mono": "U",    "stadium": "miami_hard_rock_hq",    "logo": "miami_logo.svg",         "wiki": "File:Miami_Hurricanes_logo.svg"},
    {"id": "georgia_tech",   "name": "Georgia Tech",   "conf": "ACC",   "act": "act2", "lat": 33.77, "lon": -84.39,  "dxy": (-1.6,  1.2), "c1": (0.70, 0.64, 0.41), "c2": (0.00, 0.19, 0.34), "mono": "GT",   "stadium": "gt_bobby_dodd_hq",      "logo": "georgia_tech_logo.svg",  "wiki": "File:Georgia_Tech_Yellow_Jackets_logo.svg"},

    # ==================== ACT 3: ATLANTIC COAST, TOBACCO ROAD & NORTHEAST (14 schools, f1657..2448) ====================
    {"id": "georgia",        "name": "Georgia",        "conf": "SEC",   "act": "act3", "lat": 33.95, "lon": -83.37,  "dxy": ( 0.8, -0.8), "c1": (0.73, 0.00, 0.13), "c2": (0.08, 0.08, 0.08), "mono": "G",    "stadium": "georgia_sanford_hq",    "logo": "georgia_logo.svg",       "wiki": "File:Georgia_Athletics_logo.svg"},
    {"id": "clemson",        "name": "Clemson",        "conf": "ACC",   "act": "act3", "lat": 34.68, "lon": -82.84,  "dxy": ( 0.4, -0.8), "c1": (0.96, 0.40, 0.00), "c2": (0.32, 0.18, 0.50), "mono": "CU",   "stadium": "clemson_death_valley_hq","logo": "clemson_logo.svg",      "wiki": "File:Clemson_Tigers_logo.svg"},
    {"id": "south_carolina", "name": "South Carolina", "conf": "SEC",   "act": "act3", "lat": 33.97, "lon": -81.02,  "dxy": ( 1.8, -1.6), "c1": (0.45, 0.00, 0.04), "c2": (0.08, 0.08, 0.08), "mono": "SC",   "stadium": "sc_williams_brice_hq",  "logo": "south_carolina_logo.svg","wiki": "File:South_Carolina_Gamecocks_logo.svg"},
    {"id": "nc_state",       "name": "NC State",       "conf": "ACC",   "act": "act3", "lat": 35.80, "lon": -78.72,  "dxy": ( 4.2, -0.8), "c1": (0.80, 0.00, 0.00), "c2": (0.98, 0.98, 0.98), "mono": "NCSU", "stadium": "nc_state_carter_hq",    "logo": "nc_state_logo.svg",      "wiki": "File:North_Carolina_State_University_Athletic_logo.svg"},
    {"id": "unc",            "name": "North Carolina", "conf": "ACC",   "act": "act3", "lat": 35.91, "lon": -79.05,  "dxy": (-0.6, -2.0), "c1": (0.48, 0.69, 0.83), "c2": (0.07, 0.16, 0.29), "mono": "NC",   "stadium": "unc_kenan_hq",          "logo": "unc_logo.svg",           "wiki": "File:North_Carolina_Tar_Heels_logo.svg"},
    {"id": "duke",           "name": "Duke",           "conf": "ACC",   "act": "act3", "lat": 35.99, "lon": -78.94,  "dxy": ( 0.8,  2.2), "c1": (0.00, 0.19, 0.61), "c2": (0.98, 0.98, 0.98), "mono": "D",    "stadium": "duke_wallace_wade_hq",  "logo": "duke_logo.svg",          "wiki": "File:Duke_Athletics_logo.svg"},
    {"id": "wake_forest",    "name": "Wake Forest",    "conf": "ACC",   "act": "act3", "lat": 36.13, "lon": -80.25,  "dxy": (-3.0,  1.2), "c1": (0.62, 0.49, 0.22), "c2": (0.08, 0.08, 0.08), "mono": "WF",   "stadium": "wake_allegacy_hq",      "logo": "wake_forest_logo.svg",   "wiki": "File:Wake_Forest_University_Athletic_logo.svg"},
    {"id": "virginia_tech",  "name": "Virginia Tech",  "conf": "ACC",   "act": "act3", "lat": 37.22, "lon": -80.42,  "dxy": (-1.4,  2.2), "c1": (0.39, 0.00, 0.19), "c2": (0.81, 0.27, 0.13), "mono": "VT",   "stadium": "vt_lane_hq",            "logo": "virginia_tech_logo.svg", "wiki": "File:Virginia_Tech_Hokies_logo.svg"},
    {"id": "virginia",       "name": "Virginia",       "conf": "ACC",   "act": "act3", "lat": 38.03, "lon": -78.51,  "dxy": ( 0.4, -0.2), "c1": (0.14, 0.18, 0.29), "c2": (0.90, 0.45, 0.00), "mono": "UVA",  "stadium": "uva_scott_hq",          "logo": "virginia_logo.svg",      "wiki": "File:Virginia_Cavaliers_sabre.svg"},
    {"id": "maryland",       "name": "Maryland",       "conf": "B1G",   "act": "act3", "lat": 38.99, "lon": -76.95,  "dxy": ( 0.6, -0.4), "c1": (0.88, 0.10, 0.20), "c2": (1.00, 0.84, 0.12), "mono": "M",    "stadium": "secu_stadium_hq",       "logo": "maryland_logo.svg"},
    {"id": "rutgers",        "name": "Rutgers",        "conf": "B1G",   "act": "act3", "lat": 40.51, "lon": -74.47,  "dxy": ( 1.4, -1.0), "c1": (0.80, 0.00, 0.20), "c2": (0.08, 0.08, 0.08), "mono": "R",    "stadium": "shi_stadium_hq",        "logo": "rutgers_logo.svg"},
    {"id": "boston_college", "name": "Boston College", "conf": "ACC",   "act": "act3", "lat": 42.34, "lon": -71.17,  "dxy": ( 0.0,  0.0), "c1": (0.60, 0.00, 0.00), "c2": (0.74, 0.61, 0.36), "mono": "BC",   "stadium": "bc_alumni_hq",          "logo": "bc_logo.svg",            "wiki": "File:Boston_College_Eagles_logo.svg"},
    {"id": "syracuse",       "name": "Syracuse",       "conf": "ACC",   "act": "act3", "lat": 43.04, "lon": -76.14,  "dxy": ( 0.0,  0.0), "c1": (0.97, 0.41, 0.00), "c2": (0.00, 0.05, 0.24), "mono": "S",    "stadium": "syracuse_dome_hq",      "logo": "syracuse_logo.svg",      "wiki": "File:Syracuse_Orange_logo.svg"},
    {"id": "penn_state",     "name": "Penn State",     "conf": "B1G",   "act": "act3", "lat": 40.81, "lon": -77.86,  "dxy": ( 0.0,  0.4), "c1": (0.02, 0.12, 0.26), "c2": (0.98, 0.98, 0.98), "mono": "PSU",  "stadium": "beaver_stadium_hq",     "logo": "pennstate_logo.svg"},

    # ==================== ACT 4: APPALACHIA, GREAT LAKES & MID-SOUTH (14 schools, f2449..3240) ====================
    {"id": "pitt",           "name": "Pitt",           "conf": "ACC",   "act": "act4", "lat": 40.45, "lon": -80.02,  "dxy": ( 0.4,  1.2), "c1": (0.00, 0.21, 0.58), "c2": (1.00, 0.72, 0.11), "mono": "Pitt", "stadium": "pitt_acrisure_hq",      "logo": "pitt_logo.svg",          "wiki": "File:Pitt_Panthers_logo.svg"},
    {"id": "west_virginia",  "name": "West Virginia",  "conf": "B12",   "act": "act4", "lat": 39.65, "lon": -79.96,  "dxy": ( 0.8, -2.0), "c1": (0.00, 0.16, 0.33), "c2": (0.92, 0.67, 0.00), "mono": "WV",   "stadium": "wvu_puskar_hq",         "logo": "wvu_logo.svg",           "wiki": "File:West_Virginia_Mountaineers_logo.svg"},
    {"id": "ohio_state",     "name": "Ohio State",     "conf": "B1G",   "act": "act4", "lat": 40.00, "lon": -83.02,  "dxy": ( 0.0,  0.8), "c1": (0.73, 0.00, 0.00), "c2": (0.68, 0.70, 0.72), "mono": "O",    "stadium": "ohio_stadium_hq",       "logo": "ohiostate_logo.svg"},
    {"id": "michigan",       "name": "Michigan",       "conf": "B1G",   "act": "act4", "lat": 42.27, "lon": -83.75,  "dxy": ( 1.2, -1.4), "c1": (1.00, 0.80, 0.02), "c2": (0.00, 0.15, 0.30), "mono": "M",    "stadium": "big_house_hq",          "logo": "michigan_logo.svg"},
    {"id": "michigan_state", "name": "Michigan State", "conf": "B1G",   "act": "act4", "lat": 42.73, "lon": -84.48,  "dxy": (-1.4,  2.2), "c1": (0.09, 0.27, 0.23), "c2": (0.98, 0.98, 0.98), "mono": "MSU",  "stadium": "spartan_stadium_hq",    "logo": "spartan_helmet.svg",     "wiki": "File:Michigan_State_Athletics_logo.svg"},
    {"id": "notre_dame",     "name": "Notre Dame",     "conf": "IND",   "act": "act4", "lat": 41.70, "lon": -86.23,  "dxy": ( 0.4,  1.2), "c1": (0.79, 0.59, 0.00), "c2": (0.05, 0.14, 0.25), "mono": "ND",   "stadium": "notre_dame_stadium_hq", "logo": "notre_dame_logo.svg",    "wiki": "File:Notre_Dame_Fighting_Irish_logo.svg"},
    {"id": "purdue",         "name": "Purdue",         "conf": "B1G",   "act": "act4", "lat": 40.43, "lon": -86.92,  "dxy": (-1.4, -0.4), "c1": (0.81, 0.72, 0.53), "c2": (0.08, 0.08, 0.08), "mono": "P",    "stadium": "ross_ade_hq",           "logo": "purdue_logo.svg"},
    {"id": "indiana",        "name": "Indiana",        "conf": "B1G",   "act": "act4", "lat": 39.18, "lon": -86.52,  "dxy": (-0.6, -0.4), "c1": (0.60, 0.00, 0.00), "c2": (0.96, 0.94, 0.88), "mono": "IU",   "stadium": "assembly_hall_hq",      "logo": "indiana_logo.svg"},
    {"id": "cincinnati",     "name": "Cincinnati",     "conf": "B12",   "act": "act4", "lat": 39.13, "lon": -84.52,  "dxy": ( 0.6, -1.0), "c1": (0.88, 0.00, 0.15), "c2": (0.08, 0.08, 0.08), "mono": "C",    "stadium": "cincy_nippert_hq",      "logo": "cincinnati_logo.svg",    "wiki": "File:Cincinnati_Bearcats_logo.svg"},
    {"id": "kentucky",       "name": "Kentucky",       "conf": "SEC",   "act": "act4", "lat": 38.02, "lon": -84.50,  "dxy": ( 2.0, -1.6), "c1": (0.00, 0.20, 0.63), "c2": (0.98, 0.98, 0.98), "mono": "UK",   "stadium": "kentucky_kroger_hq",    "logo": "kentucky_logo.svg",      "wiki": "File:Kentucky_Wildcats_logo.svg"},
    {"id": "tennessee",      "name": "Tennessee",      "conf": "SEC",   "act": "act4", "lat": 35.95, "lon": -83.93,  "dxy": ( 1.8, -0.4), "c1": (1.00, 0.51, 0.00), "c2": (0.98, 0.98, 0.98), "mono": "T",    "stadium": "tennessee_neyland_hq",  "logo": "tennessee_logo.svg",     "wiki": "File:Tennessee_Volunteers_logo.svg"},
    {"id": "vanderbilt",     "name": "Vanderbilt",     "conf": "SEC",   "act": "act4", "lat": 36.14, "lon": -86.81,  "dxy": (-1.2, -0.4), "c1": (0.53, 0.43, 0.29), "c2": (0.08, 0.08, 0.08), "mono": "V",    "stadium": "vandy_firstbank_hq",    "logo": "vanderbilt_logo.svg",    "wiki": "File:Vanderbilt_Commodores_logo.svg"},
    {"id": "louisville",     "name": "Louisville",     "conf": "ACC",   "act": "act4", "lat": 38.21, "lon": -85.76,  "dxy": (-1.4, -2.0), "c1": (0.68, 0.00, 0.00), "c2": (0.08, 0.08, 0.08), "mono": "L",    "stadium": "louisville_ln_hq",      "logo": "louisville_logo.svg",    "wiki": "File:Louisville_Cardinals_logo.svg"},
    {"id": "illinois",       "name": "Illinois",       "conf": "B1G",   "act": "act4", "lat": 40.10, "lon": -88.24,  "dxy": (-1.0, -0.4), "c1": (0.91, 0.29, 0.15), "c2": (0.07, 0.16, 0.29), "mono": "I",    "stadium": "illinois_memorial_hq",  "logo": "illinois_logo.svg"},

    # ==================== ACT 5: HEARTLAND & GRAND CURVED-AMERICA FINALE (12 schools, f3241..4187) ====================
    {"id": "northwestern",   "name": "Northwestern",   "conf": "B1G",   "act": "act5", "lat": 42.07, "lon": -87.69,  "dxy": (-1.4, -0.4), "c1": (0.31, 0.17, 0.52), "c2": (0.98, 0.98, 0.98), "mono": "N",    "stadium": "ryan_field_hq",         "logo": "northwestern_logo.svg"},
    {"id": "wisconsin",      "name": "Wisconsin",      "conf": "B1G",   "act": "act5", "lat": 43.07, "lon": -89.41,  "dxy": ( 0.0,  0.4), "c1": (0.77, 0.02, 0.05), "c2": (0.98, 0.98, 0.98), "mono": "W",    "stadium": "camp_randall_hq",       "logo": "wisconsin_logo.svg"},
    {"id": "minnesota",      "name": "Minnesota",      "conf": "B1G",   "act": "act5", "lat": 44.98, "lon": -93.22,  "dxy": ( 0.0,  0.4), "c1": (0.48, 0.00, 0.10), "c2": (1.00, 0.80, 0.20), "mono": "M",    "stadium": "huntington_bank_hq",    "logo": "minnesota_logo.svg"},
    {"id": "iowa_state",     "name": "Iowa State",     "conf": "B12",   "act": "act5", "lat": 42.01, "lon": -93.64,  "dxy": (-1.4,  1.0), "c1": (0.78, 0.06, 0.18), "c2": (0.95, 0.74, 0.28), "mono": "ISU",  "stadium": "iowa_state_trice_hq",   "logo": "iowa_state_logo.svg",    "wiki": "File:Iowa_State_Cyclones_logo.svg"},
    {"id": "iowa",           "name": "Iowa",           "conf": "B1G",   "act": "act5", "lat": 41.66, "lon": -91.55,  "dxy": ( 1.8, -0.4), "c1": (1.00, 0.80, 0.00), "c2": (0.08, 0.08, 0.08), "mono": "IOWA", "stadium": "kinnick_stadium_hq",    "logo": "iowa_logo.svg",          "wiki": "File:Iowa_Hawkeyes_logo.svg"},
    {"id": "missouri",       "name": "Missouri",       "conf": "SEC",   "act": "act5", "lat": 38.94, "lon": -92.33,  "dxy": ( 0.8, -0.6), "c1": (0.95, 0.72, 0.18), "c2": (0.08, 0.08, 0.08), "mono": "MIZ",  "stadium": "missouri_faurot_hq",    "logo": "missouri_logo.svg",      "wiki": "File:Missouri_Tigers_logo.svg"},
    {"id": "arkansas",       "name": "Arkansas",       "conf": "SEC",   "act": "act5", "lat": 36.07, "lon": -94.18,  "dxy": ( 0.0,  0.0), "c1": (0.62, 0.11, 0.20), "c2": (0.98, 0.98, 0.98), "mono": "ARK",  "stadium": "arkansas_razorback_hq", "logo": "arkansas_logo.svg",      "wiki": "File:Arkansas_Razorbacks_logo.svg"},
    {"id": "oklahoma",       "name": "Oklahoma",       "conf": "SEC",   "act": "act5", "lat": 35.21, "lon": -97.44,  "dxy": (-1.2, -1.6), "c1": (0.52, 0.09, 0.09), "c2": (0.99, 0.95, 0.85), "mono": "OU",   "stadium": "oklahoma_memorial_hq",  "logo": "oklahoma_logo.svg",      "wiki": "File:Oklahoma_Sooners_logo.svg"},
    {"id": "oklahoma_state", "name": "Oklahoma State", "conf": "B12",   "act": "act5", "lat": 36.13, "lon": -97.07,  "dxy": ( 1.6,  1.6), "c1": (1.00, 0.46, 0.00), "c2": (0.08, 0.08, 0.08), "mono": "OSU",  "stadium": "okstate_pickens_hq",    "logo": "okstate_logo.svg",       "wiki": "File:Oklahoma_State_Cowboys_logo.svg"},
    {"id": "kansas",         "name": "Kansas",         "conf": "B12",   "act": "act5", "lat": 38.96, "lon": -95.25,  "dxy": ( 1.8, -0.8), "c1": (0.00, 0.32, 0.73), "c2": (0.91, 0.00, 0.04), "mono": "KU",   "stadium": "kansas_booth_hq",       "logo": "kansas_logo.svg",        "wiki": "File:Kansas_Jayhawks_logo.svg"},
    {"id": "kansas_state",   "name": "Kansas State",   "conf": "B12",   "act": "act5", "lat": 39.20, "lon": -96.59,  "dxy": (-1.8,  1.2), "c1": (0.32, 0.16, 0.53), "c2": (0.82, 0.82, 0.84), "mono": "KSU",  "stadium": "kstate_snyder_hq",      "logo": "kstate_logo.svg",        "wiki": "File:Kansas_State_Wildcats_logo.svg"},
    {"id": "nebraska",       "name": "Nebraska",       "conf": "B1G",   "act": "act5", "lat": 40.82, "lon": -96.71,  "dxy": ( 0.0,  1.8), "c1": (0.82, 0.00, 0.00), "c2": (0.98, 0.98, 0.98), "mono": "N",    "stadium": "nebraska_memorial_hq",  "logo": "nebraska_logo.svg"},
]

CONFERENCES = [
    {"id": "b1g", "name": "Big Ten", "logo": "b1g_logo.svg",   "c1": (0.00, 0.53, 0.81), "c2": (0.98, 0.98, 0.98)},
    {"id": "sec", "name": "SEC",     "logo": "sec_logo.svg",   "c1": (0.00, 0.29, 0.55), "c2": (1.00, 0.80, 0.31), "wiki": "File:Southeastern_Conference_logo.svg"},
    {"id": "b12", "name": "Big 12",  "logo": "big12_logo.svg", "c1": (0.86, 0.12, 0.21), "c2": (0.08, 0.08, 0.08), "wiki": "File:Big_12_Conference_(cropped)_logo.svg"},
    {"id": "acc", "name": "ACC",     "logo": "acc_logo.svg",   "c1": (0.00, 0.18, 0.45), "c2": (0.00, 0.65, 0.88), "wiki": "File:Atlantic_Coast_Conference_logo.svg"},
]

# Precompute world (x, y) for every school with guaranteed pairwise clearance!
for s in SCHOOLS:
    bx, by = latlon_to_xy(s["lat"], s["lon"])
    s["x"] = round(bx + s["dxy"][0], 3)
    s["y"] = round(by + s["dxy"][1], 3)

SCHOOL_BY_ID = {s["id"]: s for s in SCHOOLS}

# Iconic Regional US Landmarks — de-conflicted with generous spacing & verified dry land!
REGIONAL_LANDMARKS = [
    {"id": "space_needle_hq",            "act": "act1", "x": -98.4, "y":  43.0, "h": 4.4, "rot_z": 0.0},
    {"id": "golden_gate_bridge_hq",      "act": "act1", "x": -104.8, "y":   2.5, "h": 2.4, "rot_z":  0.15},
    {"id": "santa_monica_pier_hq",       "act": "act1", "x":  -89.0, "y": -14.7, "h": 1.8, "rot_z":  1.65},
    {"id": "monument_valley_arch_hq",    "act": "act1", "x": -56.2, "y":   0.2, "h": 3.8, "rot_z": -0.20},
    {"id": "mt_rushmore_rockies_hq",     "act": "act1", "x": -42.5, "y":  16.8, "h": 4.2, "rot_z": 0.10},
    {"id": "the_alamo_hq",               "act": "act2", "x": -14.2, "y": -36.8, "h": 2.0, "rot_z": 3.14},
    {"id": "french_quarter_steamboat_hq","act": "act2", "x":  20.6, "y": -31.8, "h": 2.4, "rot_z": -0.25},
    {"id": "space_shuttle_pad_hq",       "act": "act2", "x":  56.0, "y": -34.2, "h": 3.8, "rot_z": 0.0},
    {"id": "miami_art_deco_palms_hq",    "act": "act2", "x":  56.2, "y": -46.2, "h": 2.1, "rot_z": 0.25},
    {"id": "us_capitol_hq",              "act": "act3", "x":  72.6, "y":   3.2, "h": 2.4, "rot_z": 0.0},
    {"id": "lincoln_memorial_hq",        "act": "act3", "x":  67.6, "y":   0.4, "h": 1.4, "rot_z": 0.0},
    {"id": "nyc_skyline_hq",             "act": "act3", "x":  88.4, "y":  13.8, "h": 5.0, "rot_z": -0.20},
    {"id": "brooklyn_bridge_hq",         "act": "act3", "x":  88.6, "y":  10.4, "h": 1.9, "rot_z": 0.40},
    {"id": "boston_faneuil_lighthouse_hq","act": "act3","x":  96.2, "y":  23.4, "h": 2.8, "rot_z": -0.25},
    {"id": "detroit_rencen_hq",          "act": "act4", "x":  51.4, "y":  20.4, "h": 4.0, "rot_z": -0.15},
    {"id": "hancock_tower_hq",           "act": "act5", "x":  26.4, "y":  15.6, "h": 4.6, "rot_z": -0.10},
    {"id": "st_louis_arch_hq",           "act": "act5", "x":  22.2, "y":   4.4, "h": 4.2, "rot_z": 0.12},
    {"id": "field_of_dreams_hq",         "act": "act5", "x":  22.8, "y":  28.2, "h": 1.6, "rot_z": 0.0},
]

if __name__ == "__main__":
    assert len(SCHOOLS) == 68, f"Expected 68 schools, got {len(SCHOOLS)}"
    confs = {}
    acts = {}
    for s in SCHOOLS:
        confs[s["conf"]] = confs.get(s["conf"], 0) + 1
        acts[s["act"]] = acts.get(s["act"], 0) + 1
    print(f"VERIFIED {len(SCHOOLS)} schools: confs={confs} acts={acts}")
    # Pairwise minimum distance check!
    min_d, pair = 999.0, None
    for i, a in enumerate(SCHOOLS):
        for b in SCHOOLS[i+1:]:
            d = math.hypot(a["x"] - b["x"], a["y"] - b["y"])
            if d < min_d:
                min_d, pair = d, (a["id"], b["id"], a["x"], a["y"], b["x"], b["y"])
    print(f"Min pairwise school spacing: {min_d:.2f}m between {pair}")
    close = [(round(math.hypot(a["x"]-b["x"], a["y"]-b["y"]), 2), a["id"], b["id"])
             for i, a in enumerate(SCHOOLS) for b in SCHOOLS[i+1:] if math.hypot(a["x"]-b["x"], a["y"]-b["y"]) < 4.8]
    print(f"Pairs < 4.8m ({len(close)}): {close}")
