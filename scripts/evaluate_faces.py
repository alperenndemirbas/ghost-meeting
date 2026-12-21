"""Compare the face models on the recorded clips and sweep the threshold.

For every walk-in clip: average the best frames, compare with everyone's
registration, and count right names, wrong names and "unknown". Each person is
also taken out of the directory once, to see if a stranger would get a name.

Goal, written down before measuring: 0 wrong names, at least 90 % right names.

Usage (extract_faces.py must have read the clips first):
  python scripts/evaluate_faces.py
  python scripts/evaluate_faces.py --frames 1     # only the single best frame
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
from extract_faces import DATA, MODELS, cache_path, is_fresh

from ghost_meeting.evaluation.face_metrics import Entry, evaluate
from ghost_meeting.vision.face_enrollment import build_template
from ghost_meeting.vision.face_match import cosine_similarity
from ghost_meeting.vision.face_quality import Face
from ghost_meeting.vision.face_sighting import combine_best

THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(13)]  # 0.10 to 0.70
ENROLL_MIN_QUALITY = 0.4
ENROLL_MIN_FACES = 10


def load(clip: Path, model: str) -> list[Face]:
    path = cache_path(clip, model)
    if not is_fresh(clip, path):
        sys.exit(f"{clip} has not been read yet: python scripts/extract_faces.py {model}")
    data = np.load(path)
    return [
        Face(embedding, float(width), float(score), landmarks)
        for embedding, width, score, landmarks in zip(
            data["embedding"], data["width"], data["det_score"], data["landmarks"]
        )
    ]


def person_of(clip: Path) -> str:
    return clip.stem.split("_")[0]


def run(model: str, frames: int) -> dict:
    known = {
        person_of(clip): build_template(load(clip, model), ENROLL_MIN_QUALITY, ENROLL_MIN_FACES)
        for clip in sorted(DATA.glob("enroll/*.mp4"))
    }
    clips = sorted(DATA.glob("entry/*.mp4"))
    entries = [Entry(person_of(clip), combine_best(load(clip, model), frames)) for clip in clips]

    print(f"\n== {model}, best {frames} frame(s), {len(entries)} entries")
    scores = []
    for clip, entry in zip(clips, entries):
        if entry.embedding is None:
            print(f"  {clip.stem:20} no usable face")
            continue
        similar = {name: cosine_similarity(entry.embedding, v) for name, v in known.items()}
        own = similar.pop(entry.person, None)
        other = max(similar.values())
        scores.append({"clip": clip.stem, "own": own, "closest_other": other})
        own_text = "not registered" if own is None else f"{own:.2f}"
        print(f"  {clip.stem:20} own {own_text}   closest other {other:.2f}")

    print("  threshold  right  wrong  unknown  strangers named")
    sweep = []
    for threshold in THRESHOLDS:
        result = evaluate(entries, known, threshold)
        sweep.append({"threshold": threshold, **asdict(result)})
        ok = result.wrong == 0 and result.strangers_named == 0 and result.recall >= 0.9
        print(f"  {threshold:9.2f}  {result.correct:5}  {result.wrong:5}  {result.unknown:7}"
              f"  {result.strangers_named:15}{'   <- meets the goal' if ok else ''}")
    return {"model": model, "frames": frames, "scores": scores, "sweep": sweep}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--frames", type=int, default=5, help="how many best frames to average")
    args = parser.parse_args()
    results = [run(model, args.frames) for model in MODELS]
    path = DATA / f"results_top{args.frames}.json"
    path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
