import numpy as np
import pytest

from ghost_meeting.vision.face_match import cosine_similarity, match_face

# Two-number vectors stand in for the model's 512: the maths is the same.
AYSE = np.array([1.0, 0.0])
MEHMET = np.array([0.0, 1.0])
KNOWN = {"ayse": AYSE, "mehmet": MEHMET}


def test_same_direction_is_1():
    assert cosine_similarity(AYSE, AYSE) == pytest.approx(1.0)


def test_unrelated_directions_are_0():
    assert cosine_similarity(AYSE, MEHMET) == pytest.approx(0.0)


def test_length_does_not_matter():
    assert cosine_similarity(AYSE, 20 * AYSE) == pytest.approx(1.0)


def test_picks_the_most_similar_person():
    match = match_face(np.array([0.6, 0.8]), KNOWN, threshold=0.5)

    assert match.name == "mehmet"
    assert match.similarity == pytest.approx(0.8)


def test_below_the_threshold_is_unknown_but_keeps_the_score():
    match = match_face(np.array([0.6, 0.8]), KNOWN, threshold=0.9)

    assert match.name is None
    assert match.similarity == pytest.approx(0.8)


def test_nobody_registered_is_unknown():
    match = match_face(AYSE, {}, threshold=0.5)

    assert match.name is None
    assert match.similarity is None


def test_an_empty_vector_is_an_error_not_a_match():
    with pytest.raises(ValueError):
        cosine_similarity(np.zeros(2), AYSE)
