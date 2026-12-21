"""Combines the faces seen while one person walks in into a single vector."""

from collections.abc import Sequence

import numpy as np

from ghost_meeting.vision.face_match import mean_direction
from ghost_meeting.vision.face_quality import Face, face_quality


def combine_best(faces: Sequence[Face], count: int) -> np.ndarray | None:
    """The average of the `count` best faces, None if no face is usable.

    Not just the single best one: the quality score can be fooled (a bowed
    head close to the camera scores well), several frames outvote a bad one.
    All faces must belong to the same person.
    """
    ranked = sorted(faces, key=face_quality, reverse=True)
    best = [face.embedding for face in ranked[:count] if face_quality(face) > 0]
    return mean_direction(best) if best else None
