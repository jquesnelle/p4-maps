"""Download real CONUS state/coastline/lakes GeoJSON + all remaining 53 official Wikimedia Commons SVG logos!"""
import json
import pathlib
import sys
import time
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import p4_catalog as C

GEO_DIR = ROOT / "assets" / "geo"
LOGO_DIR = ROOT / "assets" / "logos"
GEO_DIR.mkdir(parents=True, exist_ok=True)
LOGO_DIR.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "HermesP4Maps/1.0 (https://nousresearch.com; research@nousresearch.com)"}

# 1. Real CONUS state polygons + Great Lakes + Rivers GeoJSON (Natural Earth 50m via reliable GitHub raw!)
GEO_URLS = {
    "us_states.json": "https://raw.githubusercontent.com/PublicaMundi/MappingAPI/master/data/geojson/us-states.json",
    "ne_50m_lakes.geojson": "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_lakes.geojson",
    "ne_50m_rivers.geojson": "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_rivers_lake_centerlines.geojson",
}
for fname, url in GEO_URLS.items():
    dst = GEO_DIR / fname
    if dst.exists() and dst.stat().st_size > 5000:
        print(f"[GEO cached] {fname} ({dst.stat().st_size/1e3:.1f} KB)", flush=True)
        continue
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=45) as r:
        data = r.read()
    dst.write_bytes(data)
    print(f"[GEO ok] {fname} ({len(data)/1e3:.1f} KB)", flush=True)

# 2. Download all missing SVG logos from Wikimedia Commons (and check English Wikipedia fallback if not on Commons!)
items = []
for s in C.SCHOOLS:
    if "wiki" in s:
        items.append((s["logo"], s["wiki"], s["name"]))
for cf in C.CONFERENCES:
    if "wiki" in cf:
        items.append((cf["logo"], cf["wiki"], cf["name"]))

ok, miss = 0, []
for local_name, wiki_title, label in items:
    dst = LOGO_DIR / local_name
    if dst.exists() and dst.stat().st_size > 200 and b"<svg" in dst.read_bytes().lower()[:2000]:
        ok += 1
        continue
    fetched = False
    for api_base in ("https://commons.wikimedia.org/w/api.php", "https://en.wikipedia.org/w/api.php"):
        try:
            q = urllib.parse.urlencode({
                "action": "query", "titles": wiki_title, "prop": "imageinfo",
                "iiprop": "url", "format": "json",
            })
            req = urllib.request.Request(f"{api_base}?{q}", headers=UA)
            with urllib.request.urlopen(req, timeout=25) as r:
                d = json.loads(r.read())
            page = next(iter(d["query"]["pages"].values()))
            if "imageinfo" not in page:
                continue
            url = page["imageinfo"][0]["url"]
            time.sleep(0.45)
            req2 = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req2, timeout=25) as r2:
                raw = r2.read()
            if b"<svg" in raw.lower()[:3000]:
                dst.write_bytes(raw)
                print(f"[SVG ok] {local_name} ({len(raw)} B) <- {api_base.split('/')[2]}", flush=True)
                ok += 1
                fetched = True
                break
        except Exception as e:
            last_err = str(e)
            time.sleep(0.8)
    if not fetched:
        print(f"[SVG MISS] {local_name} ({wiki_title})", flush=True)
        miss.append((local_name, wiki_title, label))

print(f"\n[SUMMARY] SVGs ready: {ok}/{len(items)} | missing: {[m[0] for m in miss]}", flush=True)
