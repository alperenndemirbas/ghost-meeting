"""Record the live room stream into the face recognition test set.

Two kinds of clips:

  enroll -> data/faces/enroll/<person>_1.mp4          look at the camera, turn slowly
  entry  -> data/faces/entry/<person>_<light>_1.mp4   walk in through the door

The stream is copied, not re-encoded, so the clips hold exactly the picture the
live system gets. Audio is dropped: nobody's voice is needed here. Clips are
numbered and never overwritten. One beep: recording started; two beeps: done. data/ is not in git; faces stay on this machine.

Usage:
  python scripts/record_faces.py enroll alperen
  python scripts/record_faces.py entry alperen bright
  python scripts/record_faces.py --wait 10 enroll alperen   (time to take your place)
"""

import argparse
import shlex
import subprocess
import sys
import time
from pathlib import Path

from ghost_meeting.adapters.voice import beeper

DEFAULT_URL = "rtsp://localhost:8554/live/room1"
SECONDS = 10
EXPECTED_SIZE = "1920x1080"


def next_clip(folder: Path, stem: str) -> Path:
    number = 1
    while (path := folder / f"{stem}_{number}.mp4").exists():
        number += 1
    return path


def record(url: str, seconds: float, path: Path) -> bool:
    beep = beeper()
    command = [
        "ffmpeg", "-n", "-v", "error", "-nostdin", "-progress", "pipe:1",
        # Copying can only start at a keyframe. ffmpeg waits for one while it
        # examines the stream, by default up to 5 s; after that the clock runs
        # anyway and the clip comes out short or empty. Allow a longer wait.
        "-analyzeduration", "20M", "-probesize", "50M",  # microseconds, bytes
        "-rtsp_transport", "tcp", "-i", url,
        "-map", "0:v:0", "-c", "copy", "-an", "-t", str(seconds),
        str(path),
    ]
    print("$", shlex.join(command), flush=True)
    process = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    started = False
    try:
        for line in process.stdout:
            # Connecting takes a moment: say "go" only once frames are arriving.
            key, _, value = line.strip().partition("=")
            if not started and key == "frame" and int(value) > 0:
                started = True
                print(f">>> RECORDING, {seconds:g} s", flush=True)
                beep()
        code = process.wait()
        if code != 0 or not started:
            print(f"ffmpeg exit code {code}, frames received: {started}")
            return False
        beep()
        beep()
        return True
    except KeyboardInterrupt:
        process.terminate()
        process.wait()
        return False


def describe(path: Path) -> tuple[str, float]:
    output = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height:format=duration", "-of", "default=noprint_wrappers=1", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    values = dict(line.split("=") for line in output.split())
    return f"{values['width']}x{values['height']}", float(values["duration"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--seconds", type=float, default=SECONDS)
    parser.add_argument("--out", type=Path, default=Path("data/faces"))
    parser.add_argument("--wait", type=float, default=0, help="seconds before recording starts")
    kinds = parser.add_subparsers(dest="kind", required=True)
    kinds.add_parser("enroll").add_argument("person")
    entry = kinds.add_parser("entry")
    entry.add_argument("person")
    entry.add_argument("light", choices=["bright", "dim"])
    args = parser.parse_args()

    stem = args.person if args.kind == "enroll" else f"{args.person}_{args.light}"
    folder = args.out / args.kind
    folder.mkdir(parents=True, exist_ok=True)
    path = next_clip(folder, stem)

    if args.wait:
        print(f"Starting in {args.wait:g} s", flush=True)
        time.sleep(args.wait)
    if not record(args.url, args.seconds, path):
        path.unlink(missing_ok=True)
        sys.exit("Nothing saved. Is MediaMTX running and the phone streaming?")
    size, duration = describe(path)
    print(f"Saved {path} ({size}, {duration:.1f} s)")
    if size != EXPECTED_SIZE:
        print(f"WARNING: expected {EXPECTED_SIZE}, check the phone app's video settings")
    if duration < args.seconds - 1:
        print("WARNING: shorter than asked, the stream may have dropped; record it again")


if __name__ == "__main__":
    main()
