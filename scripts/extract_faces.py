"""Read the faces out of the recorded clips once, for evaluate_faces.py.

Running the face models is the slow part, comparing vectors is instant. So the
faces of every clip are saved under data/faces/cache/<model>/ and reused until
the clip itself changes. Vectors are face data too: the cache stays in data/,
which is not in git; delete it together with the clips.

Usage:
  python scripts/extract_faces.py buffalo_l
  python scripts/extract_faces.py buffalo_l --only entry/alperen_bright_1

Several clips can be read at once by starting one process per clip; give each
its own CPU cores (`taskset -c 0-5 python ...`), or they slow each other down.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from ghost_meeting.vision.face_recognizer import FaceRecognizer

DATA = Path("data/faces")
MODELS = ["buffalo_l"]  # buffalo_s was measured too and dropped (smaller margin)
PER_SECOND = 5  # the live system looks at 5 frames per second


def cache_path(clip: Path, model: str) -> Path:
    return DATA / "cache" / model / clip.relative_to(DATA).with_suffix(".npz")


def is_fresh(clip: Path, cache: Path) -> bool:
    return cache.exists() and cache.stat().st_mtime > clip.stat().st_mtime


def extract(clip: Path, recognizer: FaceRecognizer) -> dict[str, np.ndarray]:
    video = cv2.VideoCapture(str(clip))
    fps = video.get(cv2.CAP_PROP_FPS)
    step = max(1, round(fps / PER_SECOND))
    rows = []
    index = 0
    while (read := video.read())[0]:
        if index % step == 0:
            # One person walks in per clip, so the biggest face is theirs.
            rows += [(index / fps, face) for face in recognizer.faces(read[1])[:1]]
        index += 1
    video.release()
    return {
        "seconds": np.array([seconds for seconds, _ in rows]),
        "width": np.array([face.width for _, face in rows]),
        "det_score": np.array([face.det_score for _, face in rows]),
        "landmarks": np.array([face.landmarks for _, face in rows]).reshape(-1, 5, 2),
        "embedding": np.array([face.embedding for _, face in rows]).reshape(-1, 512),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--only", help="part of the clip's path, to read just some clips")
    args = parser.parse_args()

    clips = [
        clip
        for clip in sorted(DATA.glob("enroll/*.mp4")) + sorted(DATA.glob("entry/*.mp4"))
        if (args.only or "") in str(clip) and not is_fresh(clip, cache_path(clip, args.model))
    ]
    if not clips:
        print(f"{args.model}: nothing new to read")
        return
    recognizer = FaceRecognizer(args.model)
    for clip in clips:
        arrays = extract(clip, recognizer)
        path = cache_path(clip, args.model)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **arrays)
        print(f"{args.model}: {clip} -> {len(arrays['seconds'])} faces", flush=True)


if __name__ == "__main__":
    main()
