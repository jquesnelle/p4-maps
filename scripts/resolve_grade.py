"""Transcode a DaVinci Resolve ProRes422HQ graded intermediate + optional WAV into broadcast H.264 MP4
and verify stream metadata and monotonic packet DTS.

Usage:
  python scripts/resolve_grade.py --input build/resolve_intermediate.mov --output final/P4_Maps_Master.mp4
"""
import argparse
import pathlib
import shutil
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description="Transcode Resolve ProRes intermediate to broadcast H.264 MP4.")
    ap.add_argument("--input", required=True, help="Graded ProRes422HQ MOV exported from DaVinci Resolve")
    ap.add_argument("--output", required=True, help="Destination H.264 MP4 path")
    ap.add_argument("--audio", default=str(ROOT / "audio" / "silver_lining_full.wav"), help="Optional WAV soundtrack")
    args = ap.parse_args()

    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise FileNotFoundError("ffmpeg and ffprobe must be on PATH.")

    src = pathlib.Path(args.input)
    out = pathlib.Path(args.output)
    audio = pathlib.Path(args.audio) if args.audio else None
    if not src.exists():
        raise FileNotFoundError(f"Graded intermediate not found: {src}")
    out.parent.mkdir(parents=True, exist_ok=True)

    cmd = [ffmpeg, "-y", "-i", str(src)]
    has_audio = bool(audio and audio.exists())
    if has_audio:
        cmd += ["-i", str(audio), "-map", "0:v:0", "-map", "1:a:0"]
    else:
        cmd += ["-map", "0:v:0"]
    cmd += [
        "-c:v", "libx264", "-preset", "slow", "-crf", "15", "-bf", "0",
        "-pix_fmt", "yuv420p",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
    ]
    if has_audio:
        cmd += ["-c:a", "aac", "-ar", "48000", "-b:a", "320k", "-shortest"]
    cmd += ["-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True)

    info = subprocess.run([
        ffprobe, "-v", "error",
        "-show_entries", "format=duration,size,bit_rate",
        "-show_entries", "stream=codec_type,codec_name,width,height,r_frame_rate,nb_frames,has_b_frames",
        "-of", "default=noprint_wrappers=1", str(out),
    ], capture_output=True, text=True, check=True)
    print(info.stdout.strip(), flush=True)

    dts_out = subprocess.run([
        ffprobe, "-v", "error", "-select_streams", "v:0",
        "-show_entries", "packet=dts", "-of", "csv=p=0", str(out),
    ], capture_output=True, text=True, check=True)
    dts = [int(x) for x in dts_out.stdout.splitlines() if x.strip()]
    bad = sum(1 for a, b in zip(dts, dts[1:]) if b <= a)
    print(f"packets={len(dts)} bad_dts={bad} size_mb={out.stat().st_size / 1e6:.2f}", flush=True)
    if bad > 0:
        raise RuntimeError(f"Detected {bad} non-monotonic DTS packets in {out}")


if __name__ == "__main__":
    main()
