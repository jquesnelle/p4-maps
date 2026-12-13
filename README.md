# P4 Maps

[![B1G Maps: Extended Edition (All P4 Schools)](https://img.youtube.com/vi/873YaCbbzKA/0.jpg)](https://www.youtube.com/watch?v=873YaCbbzKA)

Procedural Blender Cycles pipeline for a 2:55 miniature diorama flyover of all 68 Power 4 and
Notre Dame college football campuses, 19 regional U.S. landmarks, 72 extruded 3D logos, and a
curved-America finale featuring the four conference emblems and CFP National Championship Trophy.

## Desktop wallpaper

[![Power 4 + Notre Dame Curved-America Finale (4K Wallpaper)](wallpaper/p4_maps_finale_4k.png)](wallpaper/p4_maps_finale_4k.png)

Full **3840 × 2160** desktop wallpaper: [`wallpaper/p4_maps_finale_4k.png`](wallpaper/p4_maps_finale_4k.png).

## Supported platforms

| Platform | CPU / GPU rendering | Notes |
| --- | --- | --- |
| Windows (x64) | OptiX, CUDA, HIP, CPU | Full pipeline and DaVinci Resolve finishing |
| Linux (x64) | OptiX, CUDA, HIP, CPU | Full headless build, render, and mux pipeline |
| macOS (arm64) | Metal, CPU | Full build, render, and mux pipeline |

## Requirements

- Git and [Git LFS](https://git-lfs.com/) (assets are tracked in LFS)
- Python 3.11+
- [Blender 5.2+](https://www.blender.org/download/) (`blender` on `PATH` or passed via `--blender` / `BLENDER_BIN`)
- `ffmpeg` and `ffprobe` on `PATH`
- Optional: [DaVinci Resolve Studio](https://www.blackmagicdesign.com/products/davinciresolve) for the DCTL finishing grade

## Quickstart

Clone the repository with LFS assets and install Python dependencies:

```bash
git lfs install
git clone <repo-url> p4-maps
cd p4-maps
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows (PowerShell): .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Run a 1-second smoke test on Act 1 (builds terrain, camera, and `act1_p4.blend`, renders 30 frames, and muxes an MP4):

```bash
python scripts/run_pipeline.py --fps 30 --acts act1 --frames 1-30 --samples 32
```

Render the full 5-act commercial at 23.976, 30, or 60 fps:

```bash
python scripts/run_pipeline.py --fps 60 --workers 2
```

Pass `--blender /path/to/blender` if Blender is not on `PATH`. Omit `--audio` (or pass `--audio ""`) to render video only.

## How it works

```mermaid
flowchart LR
  A[assets/geo + assets/aerial_biomes] --> B[us_master_map.py]
  B --> C[p4_camera_choreo.py]
  B & C & D[assets/ 3D GLBs, FBXs, SVGs] --> E[p4_world_builder.py]
  E --> F[build/act1..5_p4.blend]
  F --> G[blender_fast_loop.py]
  G --> H[ffmpeg H.264 MP4]
  H --> I[Optional DaVinci Resolve DCTL]
```

`scripts/run_pipeline.py` runs each stage in order using repository-relative paths. Every act loads
the full continental U.S. scene so act seams stay continuous across all five `.blend` files.

## Documentation

| Page | Purpose |
| --- | --- |
| [docs/README.md](docs/README.md) | Index of documentation pages |
| [docs/pipeline.md](docs/pipeline.md) | Act timeline, CLI flags, terrain/camera architecture, and asset layout |
| [docs/grading.md](docs/grading.md) | Applying `grade/p4_carbon_grade.dctl` in DaVinci Resolve and encoding the final MP4 |

## Regenerating source packs

The repository ships with all baked maps and models ready to render. Helper scripts regenerate
optional source packs if you want to refresh or customize them:

- `scripts/fetch_geo_and_logos.py` downloads Natural Earth GeoJSON boundaries and Wikimedia SVGs.
- `scripts/fetch_usgs_aerial_biomes.py` downloads and tiles 2K USGS NAIP aerial orthophotos.
- `scripts/bake_fft_ocean_maps.py` bakes seamless 1K Tessendorf FFT ocean maps via Blender's Ocean modifier.
- `scripts/bake_p4_lods.py` builds 512 px / 18k-face distant LOD GLBs in `assets/lods/`.
- `scripts/render_asset_previews.py` renders 512 × 512 studio `preview.png` thumbnails next to every `model.glb`.
- `scripts/render_wallpaper_4k.py` renders a 3840 × 2160 high-sample still of the Act 5 finale hero shot.
