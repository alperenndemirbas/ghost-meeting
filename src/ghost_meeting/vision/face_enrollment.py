"""Turns the faces seen during a registration into one vector for the person."""

from collections.abc import Sequence

import numpy as np

from ghost_meeting.vision.face_quality import Face, face_quality


class NotEnoughFaces(Exception):
    """The registration did not show the face well enough; ask to try again."""


def build_template(faces: Sequence[Face], min_quality: float, min_faces: int) -> np.ndarray:
    """The average direction of the good faces, as a unit vector.

    All faces must come from the same person and the same model: vectors of
    two different models cannot be compared.
    """
    good = [face.embedding for face in faces if face_quality(face) >= min_quality]
    if len(good) < min_faces:
        raise NotEnoughFaces(f"{len(good)} usable faces, need {min_faces}")
    # Unit length first, otherwise a long vector would count more than the others.
    mean = np.mean([vector / np.linalg.norm(vector) for vector in good], axis=0)
    return mean / np.linalg.norm(mean)
