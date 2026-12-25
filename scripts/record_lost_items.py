"""Take the photos of the lost item test set from the live room stream.

Goes through docs/lost_items_test.md and asks for the next missing shot. Set the
scene, press Enter, leave the picture. One beep: about to take it, stay out;
two beeps: saved. Stop with q (or Ctrl+C) and run it again later: it carries on
with what is missing.

  Enter  take this shot
  s      skip it for now
  b      take the previous shot again (replaces it)
  r      the phone moved: take a new reference of the empty zone
  q      quit

Usage:
  python scripts/record_lost_items.py
  python scripts/record_lost_items.py --wait 15    (more time to leave the picture)
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

from ghost_meeting.adapters.voice import beeper
from ghost_meeting.evaluation.lost_items import (
    latest_reference,
    missing_shots,
    parse_shots,
    reference_path,
    shot_path,
)

DEFAULT_URL = "rtsp://localhost:8554/live/room1"
SHOT_LIST = Path(__file__).parents[1] / "docs/lost_items_test.md"
EXPECTED_SIZE = "1920x1080"
TIMEOUT = 40  # seconds; connecting can wait several seconds for a keyframe


def grab(url: str, path: Path) -> bool:
    """Save one frame. An existing photo is replaced only if this one succeeds."""
    partial = path.with_name(f"partial_{path.name}")
    command = [
        "ffmpeg", "-y", "-v", "error", "-nostdin",
        "-analyzeduration", "20M", "-probesize", "50M",
        "-rtsp_transport", "tcp", "-i", url,
        # Skip the first second: frames right after connecting can be damaged.
        "-map", "0:v:0", "-ss", "1", "-frames:v", "1", str(partial),
    ]
    try:
        done = subprocess.run(command, timeout=TIMEOUT).returncode == 0 and partial.exists()
    except subprocess.TimeoutExpired:
        done = False
    if done:
        partial.replace(path)
    else:
        partial.unlink(missing_ok=True)
    return done


def size_of(path: Path) -> str:
    return subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=width,height",
         "-of", "csv=p=0:s=x", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()


def take(url: str, path: Path, wait: float, beep) -> bool:
    print(f"Leave the picture, {wait:g} s ...", flush=True)
    time.sleep(wait)
    beep()
    if not grab(url, path):
        print("NOT SAVED. Is MediaMTX running and the phone streaming?")
        return False
    beep()
    beep()
    size = size_of(path)
    print(f"Saved {path} ({size})")
    if size != EXPECTED_SIZE:
        print(f"WARNING: expected {EXPECTED_SIZE}, check the phone app's video settings")
    return True


def take_reference(args, beep) -> int:
    """Ask until a new reference is saved; return its number."""
    number = latest_reference(args.out) + 1
    while True:
        answer = input(f"\nReference R{number}: EMPTY table, chairs and floor around them. "
                       "Enter = take, q = quit > ").strip().lower()
        if answer == "q":
            sys.exit(0)
        if answer == "" and take(args.url, reference_path(args.out, number), args.wait, beep):
            return number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--out", type=Path, default=Path("data/lost_items"))
    parser.add_argument("--wait", type=float, default=10, help="seconds to leave the picture")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    shots = parse_shots(SHOT_LIST.read_text())
    todo = missing_shots(shots, args.out)
    beep = beeper()
    reference = latest_reference(args.out)
    if reference:
        print(f"Using reference R{reference}. If the phone moved since then, press r.")
    else:
        reference = take_reference(args, beep)

    position = 0
    while position < len(todo):
        shot = todo[position]
        answer = input(f"\n[{position + 1}/{len(todo)}] {shot.id}: {shot.description}\n"
                       "Enter = take, s = skip, b = previous again, r = new reference, q = quit > "
                       ).strip().lower()
        if answer == "q":
            break
        if answer == "r":
            reference = take_reference(args, beep)
        elif answer == "b":
            position = max(position - 1, 0)
        elif answer == "s":
            position += 1
        elif answer == "":
            path = shot_path(args.out, reference, shot.id)
            if take(args.url, path, args.wait, beep):
                # Retaken after a new reference: drop the photo tied to the old one.
                for old in args.out.glob(f"R*_{shot.id}.png"):
                    if old != path:
                        old.unlink()
                position += 1

    left = missing_shots(shots, args.out)
    print(f"\n{len(shots) - len(left)}/{len(shots)} shots taken."
          + (f" Missing: {', '.join(shot.id for shot in left)}" if left else ""))


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Run it again to carry on.")
