# DaVinci Resolve finishing grade

How to apply the included `grade/p4_carbon_grade.dctl` broadcast look in DaVinci Resolve Studio and
encode the final H.264 master.

## Install the DCTL

Copy `grade/p4_carbon_grade.dctl` into DaVinci Resolve's global LUT directory:

- **Windows:** `C:\ProgramData\Blackmagic Design\DaVinci Resolve\Support\LUT\p4_carbon_grade.dctl`
- **macOS:** `/Library/Application Support/Blackmagic Design/DaVinci Resolve/LUT/p4_carbon_grade.dctl`
- **Linux:** `/opt/resolve/LUT/p4_carbon_grade.dctl`

Restart DaVinci Resolve (or click **Update Lists** in Project Settings > Color Management).

## Grade and export intermediate

1. Create a 1920 × 1080 Rec.709 Gamma 2.4 project matching your rendered frame rate (`23.976`, `30`, or `60`).
2. Import the raw MP4 produced by `scripts/run_pipeline.py` and create a timeline from it.
3. On the Color page, assign `p4_carbon_grade.dctl` to Node 1. The DCTL applies gentle daylight
   highlight roll-off, warm highlight lift with cool-sky protection, whisper-soft micro-clarity
   (`0.05`), subtle highlight bloom, and edge vignette.
4. On the Deliver page, export video-only **QuickTime Apple ProRes 422 HQ** (`1920×1080`, matching
   timeline frame rate) to `build/resolve_intermediate.mov`.

## Encode broadcast H.264 master

Transcode the ProRes intermediate and mux the master audio with monotonic DTS verification:

```bash
python scripts/resolve_grade.py \
  --input build/resolve_intermediate.mov \
  --output final/P4_Maps_Master.mp4
```

Pass `--audio /path/to/track.wav` to override the default `audio/silver_lining_full.wav`, or
`--audio ""` to output video only. The script writes Rec.709 H.264 (`-preset slow -crf 15 -bf 0`),
48 kHz 320 kbps stereo AAC, and checks that `bad_dts=0`.
