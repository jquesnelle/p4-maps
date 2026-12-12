# Build and render pipeline

How `scripts/run_pipeline.py` builds the five continental scenes, renders frames, and muxes the video.

## Five-act timeline

All three supported frame rates cover the same 174.6-second timeline synced to the soundtrack:

| Act | Region | Schools | 23.976 fps | 30 fps | 60 fps |
| --- | --- | ---: | ---: | ---: | ---: |
| `act1` | Pacific Coast and Rockies | 12 | 792 | 991 | 1,982 |
| `act2` | Texas, Gulf, and Deep South | 17 | 864 | 1,081 | 2,162 |
| `act3` | Atlantic Coast and Northeast | 14 | 792 | 991 | 1,982 |
| `act4` | Appalachia and Great Lakes | 14 | 792 | 991 | 1,982 |
| `act5` | Heartland and Curved-America Finale | 11 | 947 | 1,184 | 2,368 |
| **Total** | **68 schools + 19 landmarks + CFP Finale** | **68** | **4,187** | **5,238** | **10,476** |

`scripts/p4_catalog.py` is the single source of truth for school coordinates, conference emblems,
regional landmarks, and act boundaries. Set `P4_FPS=24`, `30`, or `60` (or pass `--fps` to
`run_pipeline.py`) to switch frame rates without editing code.

## CLI reference (`scripts/run_pipeline.py`)

| Flag | Default | Purpose |
| --- | --- | --- |
| `--fps {24,30,60}` | `60` | Output frame rate (`24` produces `24000/1001` cinema cadence) |
| `--blender PATH` | auto-detect | Path to Blender 5.2+ executable (also reads `BLENDER_BIN`) |
| `--workers N` | `2` | Parallel persistent Blender render workers per act |
| `--build-workers N` | `2` | Parallel Blender processes during `.blend` generation |
| `--device {AUTO,OPTIX,CUDA,HIP,METAL,CPU}` | `AUTO` | Cycles compute backend (`AUTO` tries OptiX, CUDA, HIP, Metal, CPU) |
| `--samples N` | `56` | Cycles samples per frame (adaptive threshold `0.02`, OpenImageDenoise) |
| `--acts ACT [...]` | `act1..act5` | Subset of acts to build and render |
| `--frames START-END` | full act | Local frame range for quick single-act previews (for example `1-30`) |
| `--audio PATH` | `audio/silver_lining_full.wav` | Optional WAV soundtrack; skipped if missing or empty |
| `--output PATH` | `final/P4_Maps_<fps>fps_Raw.mp4` | Destination raw H.264 MP4 |
| `--skip-map` | off | Reuse existing `build/us_master_cache.npz` |
| `--skip-build` | off | Reuse existing `build/act*_p4.blend` |
| `--skip-render` | off | Stop after building `.blend` files |

## Stages

1. **Terrain and splat masks (`scripts/us_master_map.py`):** Rasterizes Natural Earth U.S. states,
   Great Lakes, and rivers onto a 2,400 × 1,200 grid (`-120..120 m × -60..60 m`), builds sculpted
   rolling hills and fractal sandy beaches, scatters ~5,195 clustered trees clear of all 87 hero
   sites, exports 4K biome splat masks, and generates `build/tiltshift_mask_1080p.png`.
2. **Camera choreography (`scripts/p4_camera_choreo.py`):** Builds a C² Gaussian-smoothed aerial
   spline at ~34° tabletop elevation with a strictly monotonic Lock-In/Glide time-warp that slows
   smoothly over regional campus clusters before pulling back for the Act 5 curved-America finale.
3. **Scene assembly (`scripts/p4_world_builder.py`):** Builds `build/act1_p4.blend` through
   `build/act5_p4.blend`. Every act loads the full continental landmass, 61 photogrammetric rock
   peaks/mesas, Tessendorf FFT ocean water, tiled 2K USGS NAIP aerial orthophoto terrain shaders,
   volumetric cloud wisps, spin-in pop-up animations on all 68 schools and 19 landmarks, and a
   Blender 5.2 compositor `CompositorNodeBokehBlur` tilt-shift pass.
4. **Frame rendering (`scripts/blender_fast_loop.py`):** Splits each act into contiguous chunks
   across persistent-VRAM Blender workers, skipping any already-rendered frame over 10 KB so
   interrupted runs resume automatically.
5. **Assembly (`ffmpeg`):** Muxes contiguous PNG frames and optional 48 kHz stereo WAV audio into
   Rec.709 H.264 (`-crf 15 -bf 0 -pix_fmt yuv420p -movflags +faststart`).

## Asset directory layout

| Folder | Contents |
| --- | --- |
| `assets/aerial_biomes/` | Five seamless 2K USGS NAIP aerial orthophotos (albedo, height, normal) |
| `assets/geo/` | Natural Earth 50m U.S. states, lakes, and rivers GeoJSON |
| `assets/icons/` | 68 campus icons and mascots (`<school_id>/model.glb`) |
| `assets/landmarks/` | 19 regional U.S. landmarks plus `cfp_trophy_real_hq/model.glb` |
| `assets/lods/` | 512 px / 18k-face distant LOD GLBs for non-active schools and landmarks |
| `assets/logos/` | 72 official school and conference SVGs extruded via `p4_logo_lib.py` |
| `assets/pbr_env/` | 2K wind-rippled `coast_sand_01` textures and 1K Tessendorf FFT ocean maps |
| `assets/quixel_ue/` | 12 rock cliff, mesa, and desert cactus `.fbx` meshes |
| `assets/quixel_ue_ready/` | 30 matched 2K OpenGL PBR maps for the rock and cactus meshes |
| `assets/stadiums/` | 68 campus stadium models (`<stadium_key>/model.glb`) |
| `assets/trees/` | Four botanical tree GLB prototypes (broadleaf, conifer, palm, cherry blossom) |

## Known limitations

- **Blender version:** Requires Blender 5.2+ because the tilt-shift compositor wires
  `scene.compositing_node_group` (replacing Blender 4.x `scene.node_tree`).
- **Subsurface scattering:** All Cycles materials keep `Subsurface Weight = 0.0` to avoid
  OptiX `CUDA_ERROR_ILLEGAL_ADDRESS` crashes on Blender 5.2+ with RTX 50-series GPUs.
- **VRAM usage:** Each persistent render worker holds ~8–11 GB VRAM on full-continent acts; use
  `--workers 1` on GPUs with 16 GB VRAM or less.
