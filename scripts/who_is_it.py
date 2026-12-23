"""Does the room camera recognise the people registered through Slack?

Compares walk-in clips with everyone in data/people.db. Registration uses the
person's own camera, but the threshold was measured with registrations from the
room camera, so this has to be checked with real registrations.

Usage:
  python scripts/record_faces.py --wait 10 --seconds 18 entry alperen bright
  python scripts/who_is_it.py data/faces/entry/alperen_bright_4.mp4
  python scripts/who_is_it.py          # every recorded entry
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from extract_faces import DATA, cache_path, extract, is_fresh
from run_registration import FACE_MODEL, PEOPLE_DB

from ghost_meeting.adapters.people_store import PeopleStore
from ghost_meeting.vision.face_match import cosine_similarity, match_face
from ghost_meeting.vision.face_quality import Face
from ghost_meeting.vision.face_recognizer import FaceRecognizer
from ghost_meeting.vision.face_sighting import combine_best

THRESHOLD = 0.40  # chosen on 2026-12-21 with evaluate_faces.py
FRAMES = 5


def faces_of(clip: Path) -> list[Face]:
    """Reads the clip with the model once; evaluate_faces.py shares the result."""
    path = cache_path(clip, FACE_MODEL)
    if not is_fresh(clip, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **extract(clip, FaceRecognizer(FACE_MODEL)))
    data = np.load(path)
    rows = zip(data["embedding"], data["width"], data["det_score"], data["landmarks"])
    return [Face(vector, float(width), float(score), marks) for vector, width, score, marks in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("clips", nargs="*", type=Path, help="clips under data/faces/")
    clips = parser.parse_args().clips or sorted(DATA.glob("entry/*.mp4"))

    people = PeopleStore(PEOPLE_DB).all() if PEOPLE_DB.exists() else []
    if not people:
        sys.exit("Nobody is registered yet: run scripts/run_registration.py and type /kayit")
    # By Slack ID, not by name: two people can share a name.
    known = {person.slack_id: person.embedding for person in people}
    names = {person.slack_id: person.name for person in people}
    for clip in clips:
        vector = combine_best(faces_of(clip), FRAMES)
        if vector is None:
            print(f"{clip.stem:22} no usable face")
            continue
        match = match_face(vector, known, THRESHOLD)
        scores = [f"{names[i]} {cosine_similarity(vector, v):.2f}" for i, v in known.items()]
        print(f"{clip.stem:22} -> {names.get(match.name, 'unknown'):15} ({', '.join(scores)})")


if __name__ == "__main__":
    main()
