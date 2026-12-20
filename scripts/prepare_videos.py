"""Rebuild the detector test inputs from the two phone recordings.

The originals (data/room_bright.mov, data/room_dim.mov) are 1920x1080, ~60 fps
iPhone videos with a ``rotate=180`` tag (the phone recorded upside-down).
ffmpeg applies that tag by default (autorotate), so both outputs below get the
rotation baked into the pixels: every tool (OpenCV, Ultralytics, Label Studio)
then sees the same upright image, whether it reads the tag or not.

Two steps:

  transcode  -> <out>/room_<name>_720p30.mp4
      H.264 Baseline, 1280x720, 30 fps, no audio. This is exactly what the
      live Larix stream sends, so the speed test (benchmark_detectors.py)
      decodes the same amount of pixels as in the real room. 1080p60 would be
      ~4x more decoding work and make the numbers look worse than live.

  frames     -> <out>/<name>_0000.jpg, <name>_0001.jpg, ...
      One upright 1920x1080 JPEG per second (numbering starts at 0). This is
      the labelled accuracy test set (data/testset/images). Neighbouring frames
      at 60 fps are almost identical, so 1 fps gives varied images without
      labelling thousands of near-duplicates.

Usage:
  python scripts/prepare_videos.py transcode --out data
  python scripts/prepare_videos.py frames --out data/testset/images
"""

import argparse
import shlex
import subprocess
from pathlib import Path

VIDEOS = {"bright": Path("data/room_bright.mov"), "dim": Path("data/room_dim.mov")}


def transcode_command(src: Path, dst: Path) -> list[str]:
    return [
        "ffmpeg", "-y", "-i", str(src),
        "-vf", "scale=1280:720,fps=30",
        "-c:v", "libx264", "-profile:v", "baseline", "-preset", "medium", "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-an",
        str(dst),
    ]


def frames_command(src: Path, out_dir: Path, name: str) -> list[str]:
    return [
        "ffmpeg", "-y", "-i", str(src),
        "-vf", "fps=1",
        "-q:v", "2",
        "-start_number", "0",
        str(out_dir / f"{name}_%04d.jpg"),
    ]


def run(cmd: list[str]) -> None:
    print("$", shlex.join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["transcode", "frames"])
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--only", choices=list(VIDEOS), help="process just one video")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for name, src in VIDEOS.items():
        if args.only and name != args.only:
            continue
        if args.step == "transcode":
            run(transcode_command(src, args.out / f"room_{name}_720p30.mp4"))
        else:
            run(frames_command(src, args.out, name))


if __name__ == "__main__":
    main()
