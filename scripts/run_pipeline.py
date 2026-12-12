"""End-to-end build, render, and mux pipeline for Power 4 + Notre Dame Maps.

Runs all five stages using repository-relative paths:
  1. Terrain DEM, biome splat masks, tree scatter, and tilt-shift mask (us_master_map.py)
  2. Unified camera spline and Lock-In/Glide timing (p4_camera_choreo.py)
  3. Full-continent Blender 5.2+ scene files for Acts 1-5 (p4_world_builder.py)
  4. Persistent-VRAM multi-worker Cycles frame rendering (blender_fast_loop.py)
  5. Broadcast-spec H.264 MP4 assembly via ffmpeg

Examples:
  python scripts/run_pipeline.py --fps 60 --workers 2
  python scripts/run_pipeline.py --fps 30 --acts act1 --frames 1-30 --samples 32
  python scripts/run_pipeline.py --fps 24 --skip-render
"""
import argparse
import concurrent.futures
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))


def find_blender(explicit: str | None) -> str:
    if explicit:
        p = pathlib.Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"Blender binary not found: {p}")
        return str(p)
    env_bin = os.environ.get("BLENDER_BIN", "").strip()
    if env_bin and pathlib.Path(env_bin).exists():
        return env_bin
    on_path = shutil.which("blender")
    if on_path:
        return on_path
    system = platform.system()
    candidates = []
    if system == "Windows":
        pf = pathlib.Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Blender Foundation"
        if pf.exists():
            candidates.extend(sorted(pf.glob("Blender*/blender.exe"), reverse=True))
    elif system == "Darwin":
        candidates.append(pathlib.Path("/Applications/Blender.app/Contents/MacOS/Blender"))
    else:
        candidates.extend([pathlib.Path("/usr/bin/blender"), pathlib.Path("/usr/local/bin/blender")])
    for c in candidates:
        if c.exists():
            return str(c)
    raise FileNotFoundError("Blender 5.2+ not found. Pass --blender /path/to/blender or set BLENDER_BIN.")


def run_cmd(cmd: list[str], env: dict[str, str], label: str):
    print(f"\n=== {label} ===", flush=True)
    subprocess.run(cmd, env=env, check=True)


def build_scenes(blender: str, act_ids: list[str], env: dict[str, str], build_workers: int):
    script = str(SCRIPTS_DIR / "p4_world_builder.py")

    def _one(aid: str):
        t0 = time.time()
        r = subprocess.run(
            [blender, "-b", "--factory-startup", "--python", script, "--", aid],
            env=env, capture_output=True, text=True,
        )
        for ln in (r.stdout + "\n" + r.stderr).splitlines():
            if any(k in ln for k in ("SAVED", "QUIXEL MOUNTAINS", "COMP", "Traceback", "Error:")):
                print(f"[{aid}] {ln}", flush=True)
        if r.returncode != 0:
            raise RuntimeError(f"Scene build failed for {aid} (rc={r.returncode})")
        print(f"[{aid}] built in {time.time() - t0:.1f}s", flush=True)

    print(f"\n=== Building {len(act_ids)} Blender scenes ({build_workers} parallel) ===", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=build_workers) as ex:
        for fut in concurrent.futures.as_completed([ex.submit(_one, aid) for aid in act_ids]):
            fut.result()


def render_act(blender: str, aid: str, f_start: int, f_end: int, out_dir: pathlib.Path,
               workers: int, device: str, env: dict[str, str]):
    blend = str(ROOT / "build" / f"{aid}_p4.blend")
    loop = str(SCRIPTS_DIR / "blender_fast_loop.py")
    out_dir.mkdir(parents=True, exist_ok=True)
    nframes = f_end - f_start + 1
    print(f"\n=== Rendering {aid} frames {f_start}..{f_end} ({nframes}f, {workers} workers, {device}) ===", flush=True)

    def _worker(wid: int):
        cmd = [
            blender, "-b", blend, "--python", loop, "--",
            str(out_dir), str(wid), str(workers), str(f_start), str(f_end), device,
        ]
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for ln in proc.stdout:
            s = ln.rstrip()
            if any(k in s for k in ("[worker_", "DONE", "Error", "Traceback")):
                print(f"[{aid}] {s}", flush=True)
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"{aid} worker_{wid} exited with code {rc}")

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in [ex.submit(_worker, w) for w in range(workers)]:
            fut.result()

    missing = [
        f for f in range(f_start, f_end + 1)
        if (not (out_dir / f"f_{f:04d}.png").exists()) or (out_dir / f"f_{f:04d}.png").stat().st_size < 10000
    ]
    if missing:
        raise RuntimeError(f"{aid} missing or corrupt frames: {missing[:10]}")
    print(f"[{aid}] verified {nframes}/{nframes} frames in {(time.time() - t0)/60:.1f} min", flush=True)


def mux_video(seq_dir: pathlib.Path, out_mp4: pathlib.Path, fps_arg: str, audio: pathlib.Path | None):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("ffmpeg not found on PATH.")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    fps_rate = "24000/1001" if fps_arg == "24" else fps_arg
    cmd = [ffmpeg, "-y", "-framerate", fps_rate, "-i", str(seq_dir / "f_%05d.png")]
    if audio and audio.exists():
        cmd += ["-i", str(audio)]
    cmd += [
        "-c:v", "libx264", "-preset", "slow", "-crf", "15", "-bf", "0",
        "-pix_fmt", "yuv420p",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
    ]
    if audio and audio.exists():
        cmd += ["-c:a", "aac", "-ar", "48000", "-b:a", "320k", "-shortest"]
    cmd += ["-movflags", "+faststart", str(out_mp4)]
    print(f"\n=== Muxing {out_mp4.name} @ {fps_rate} fps ===", flush=True)
    subprocess.run(cmd, check=True)
    print(f"[DONE] {out_mp4} ({out_mp4.stat().st_size / 1e6:.1f} MB)", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Build, render, and assemble P4 Maps.")
    ap.add_argument("--fps", choices=("24", "30", "60"), default="60", help="Target frame rate (24=23.976, 30, 60)")
    ap.add_argument("--blender", default=None, help="Path to Blender 5.2+ executable (or set BLENDER_BIN)")
    ap.add_argument("--workers", type=int, default=2, help="Parallel persistent Blender render workers per act")
    ap.add_argument("--build-workers", type=int, default=2, help="Parallel Blender scene builders")
    ap.add_argument("--device", default="AUTO", choices=("AUTO", "OPTIX", "CUDA", "HIP", "METAL", "CPU"))
    ap.add_argument("--samples", type=int, default=56, help="Cycles samples per frame")
    ap.add_argument("--acts", nargs="+", default=["act1", "act2", "act3", "act4", "act5"],
                    choices=("act1", "act2", "act3", "act4", "act5"))
    ap.add_argument("--frames", default=None, help="Optional local frame range for single-act test renders, e.g. 1-30")
    ap.add_argument("--audio", default=str(ROOT / "audio" / "silver_lining_full.wav"), help="Optional WAV soundtrack")
    ap.add_argument("--output", default=None, help="Output MP4 path (default: final/P4_Maps_<fps>fps_Raw.mp4)")
    ap.add_argument("--skip-map", action="store_true", help="Reuse existing build/us_master_cache.npz")
    ap.add_argument("--skip-build", action="store_true", help="Reuse existing build/act*_p4.blend")
    ap.add_argument("--skip-render", action="store_true", help="Build scenes only; do not render frames or mux")
    args = ap.parse_args()

    env = os.environ.copy()
    env["P4_FPS"] = args.fps
    env["P4_SAMPLES"] = str(args.samples)
    env["P4_DEVICE"] = args.device
    os.environ["P4_FPS"] = args.fps

    import p4_catalog as C

    blender = find_blender(args.blender)
    print(f"[CONFIG] root={ROOT} fps={C.FPS:.3f} ({C.TOTAL_FRAMES}f) blender={blender}", flush=True)

    if not args.skip_map:
        run_cmd([sys.executable, str(SCRIPTS_DIR / "us_master_map.py")], env, "1/5 Terrain & Biome Splat Bake")

    run_cmd([sys.executable, str(SCRIPTS_DIR / "p4_camera_choreo.py")], env, "2/5 Camera Choreography")

    if not args.skip_build:
        build_scenes(blender, args.acts, env, args.build_workers)

    if args.skip_render:
        print("\n[SKIP-RENDER] Scene build complete.", flush=True)
        return

    act_map = {a["id"]: a for a in C.ACTS}
    seq_dir = ROOT / "renders" / f"seq_{args.fps}fps"
    seq_dir.mkdir(parents=True, exist_ok=True)
    for old in seq_dir.glob("f_*.png"):
        old.unlink()

    gidx = 0
    for aid in args.acts:
        nf = act_map[aid]["nframes"]
        if args.frames:
            a_s, b_s = args.frames.split("-", 1)
            f_start, f_end = max(1, int(a_s)), min(nf, int(b_s))
        else:
            f_start, f_end = 1, nf
        rdir = ROOT / "renders" / f"{aid}_{args.fps}fps"
        render_act(blender, aid, f_start, f_end, rdir, args.workers, args.device, env)
        for lf in range(f_start, f_end + 1):
            gidx += 1
            src = rdir / f"f_{lf:04d}.png"
            dst = seq_dir / f"f_{gidx:05d}.png"
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)

    out_mp4 = pathlib.Path(args.output) if args.output else (ROOT / "final" / f"P4_Maps_{args.fps}fps_Raw.mp4")
    audio_p = pathlib.Path(args.audio) if args.audio else None
    mux_video(seq_dir, out_mp4, args.fps, audio_p)


if __name__ == "__main__":
    main()
