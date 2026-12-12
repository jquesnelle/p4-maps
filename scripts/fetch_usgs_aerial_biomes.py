"""Fetch 100% US Government Public-Domain USGS National Map NAIP High-Res Aerial Orthophotography
for 5 authentic American biomes (Midwest Farmland, PNW Lush Valley, California Coastal Hills,
Texas Hill Country, Southwest Red-Rock Desert), make each 100% seamlessly tileable (mirror-blended
quadrant synthesis + color-balanced), and derive matching crisp OpenGL normal maps!"""
import io
import math
import pathlib
import urllib.request
import cv2
import numpy as np
from PIL import Image

OUT = pathlib.Path(__file__).resolve().parent.parent / "assets" / "aerial_biomes"
OUT.mkdir(parents=True, exist_ok=True)

# USGS National Map USGSImageryOnly WMS/Export endpoint (Public Domain US Gov NAIP aerial imagery!)
# Each bbox is ~(lon_min, lat_min, lon_max, lat_max) in WGS84 spanning ~3.5-5km of real American terrain!
BIOMES = {
    "midwest_farmland":  (-88.58, 40.20, -88.50, 40.26),   # Pure rural Champaign/Piatt County IL patchwork farms & cream lanes!
    "lush_forest_meadow": (-123.58, 44.32, -123.50, 44.38), # Pure lush green Oregon Coast Range forest & bright green meadow valleys!
    "california_hills":  (-120.18, 34.62, -120.10, 34.68),  # Pure Santa Ynez / Central Coast golden sandstone hills & green chaparral!
    "texas_hill_country": (-99.18, 30.18, -99.10, 30.24),   # Pure Kerr/Gillespie Texas Hill Country warm golden ranchland & live oaks!
    "southwest_desert":  (-110.24, 36.93, -110.15, 37.00),  # Pure Monument Valley AZ terracotta red-rock canyons, washes & desert floor!
}


def _fetch_usgs_tile(name: str, bbox):
    lon0, lat0, lon1, lat1 = bbox
    # Export 2048x2048 crisp real aerial orthophoto from USGS National Map REST ImageServer
    url = (
        "https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/export"
        f"?bbox={lon0},{lat0},{lon1},{lat1}&bboxSR=4326&size=2048,2048&imageSR=4326&format=jpg&f=image"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "P4MapsDiorama/2.0"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = resp.read()
    im = Image.open(io.BytesIO(data)).convert("RGB")
    arr = np.array(im, dtype=np.float32) / 255.0
    print(f"[USGS 2K OK] {name:20s} raw={arr.shape} mean_rgb={[round(float(x),3) for x in arr.mean(axis=(0,1))]}", flush=True)
    return arr


def _make_seamless_2k(arr: np.ndarray, name: str):
    """Turn a 2048x2048 real aerial orthophoto into a 100.000% seamless tileable 2048x2048 Albedo + OpenGL Normal map!"""
    blur_lo = cv2.GaussianBlur(arr, (0, 0), 160.0)
    mean_c = arr.mean(axis=(0, 1), keepdims=True)
    leveled = np.clip(arr - 0.55 * (blur_lo - mean_c), 0.0, 1.0)

    h, w, _ = leveled.shape
    shifted = np.roll(np.roll(leveled, h // 2, axis=0), w // 2, axis=1)
    y = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    x = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    wy = 0.5 * (1.0 + np.cos(math.pi * y))
    wx = 0.5 * (1.0 + np.cos(math.pi * x))
    mask = np.clip((wx * wy) ** 0.72, 0.0, 1.0)[:, :, None]
    m_sh = np.roll(np.roll(mask, h // 2, axis=0), w // 2, axis=1)
    seamless = (leveled * mask + shifted * m_sh) / np.maximum(1e-5, mask + m_sh)

    # Boost daylight Carbon miniature vibrancy + crisp micro-sharpening!
    hsv = cv2.cvtColor(np.clip(seamless * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    sb, gn = {
        "midwest_farmland":   (1.34, 1.15),
        "lush_forest_meadow": (1.42, 1.32),
        "california_hills":   (1.24, 1.16),
        "texas_hill_country": (1.24, 1.18),
        "southwest_desert":   (1.28, 1.04),
    }[name]
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sb, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * gn, 0, 255)
    vib = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0
    g_s = cv2.GaussianBlur(vib, (0, 0), 1.6)
    sharp = np.clip(vib + 0.42 * (vib - g_s), 0.0, 1.0)

    alb_u8 = np.clip(sharp[:, :, ::-1] * 255.0, 0, 255).astype(np.uint8)
    cv2.imwrite(str(OUT / f"{name}_albedo.jpg"), alb_u8, [int(cv2.IMWRITE_JPEG_QUALITY), 93])

    lum = 0.299 * sharp[:, :, 0] + 0.587 * sharp[:, :, 1] + 0.114 * sharp[:, :, 2]
    lum_s = cv2.GaussianBlur(lum, (0, 0), 1.1)
    dx = (np.roll(lum_s, -1, axis=1) - np.roll(lum_s, 1, axis=1)) * 6.5
    dy = (np.roll(lum_s, -1, axis=0) - np.roll(lum_s, 1, axis=0)) * 6.5
    nx, ny, nz = -dx, -dy, np.ones_like(lum_s)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-6)
    nx *= inv; ny *= inv; nz *= inv
    nor_bgr = np.clip(np.stack([nz * 0.5 + 0.5, ny * 0.5 + 0.5, nx * 0.5 + 0.5], axis=-1) * 255.0, 0, 255).astype(np.uint8)
    cv2.imwrite(str(OUT / f"{name}_normal_gl.jpg"), nor_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 93])

    h01 = (lum_s - lum_s.min()) / max(1e-5, lum_s.max() - lum_s.min())
    cv2.imwrite(str(OUT / f"{name}_height.jpg"), np.clip(h01 * 255.0, 0, 255).astype(np.uint8), [int(cv2.IMWRITE_JPEG_QUALITY), 91])
    return alb_u8


def main():
    tiles = []
    for name, bbox in BIOMES.items():
        arr = _fetch_usgs_tile(name, bbox)
        u8 = _make_seamless_2k(arr, name)
        t = cv2.resize(u8, (512, 512), interpolation=cv2.INTER_AREA)
        cv2.putText(t, name, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
        tiles.append(t)
    # Also fetch Poly Haven coast_sand_01 normal map or build contact sheet!
    pad = np.zeros((512, 512, 3), dtype=np.uint8)
    tiles.append(pad)
    sheet = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
    cv2.imwrite(str(OUT / "usgs_aerial_biomes_sheet.jpg"), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f"[ALL 5 REAL USGS AERIAL BIOMES READY] -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
