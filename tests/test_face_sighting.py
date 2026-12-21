import numpy as np
import pytest

from ghost_meeting.vision.face_quality import Face
from ghost_meeting.vision.face_sighting import combine_best

FRONTAL = np.array([[40, 50], [80, 50], [60, 75], [45, 95], [75, 95]], dtype=float)


def face(embedding, width):
    return Face(np.array(embedding, dtype=float), width, 0.9, FRONTAL)


def test_only_the_best_faces_count():
    faces = [face((0, 1), width=20), face((1, 0), width=100), face((1, 0), width=90)]

    assert combine_best(faces, count=2) == pytest.approx(np.array([1.0, 0.0]))


def test_one_misleading_face_is_outvoted():
    faces = [face((0, 1), 100), face((1, 0), 90), face((1, 0), 90), face((1, 0), 90)]

    combined = combine_best(faces, count=4)

    assert combined[0] > 0.9
    assert np.linalg.norm(combined) == pytest.approx(1.0)


def test_fewer_faces_than_asked_is_fine():
    assert combine_best([face((3, 0), 50)], count=5) == pytest.approx(np.array([1.0, 0.0]))


def test_faces_worth_nothing_are_never_used():
    assert combine_best([face((1, 0), width=0)], count=5) is None


def test_no_face_gives_nothing():
    assert combine_best([], count=5) is None
