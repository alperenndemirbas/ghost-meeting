import numpy as np
import pytest

from ghost_meeting.vision.face_enrollment import NotEnoughFaces, build_template
from ghost_meeting.vision.face_match import cosine_similarity
from ghost_meeting.vision.face_quality import Face, face_quality

# Left eye, right eye, nose, left and right mouth corner, as the detector gives them.
FRONTAL = np.array([[40, 50], [80, 50], [60, 75], [45, 95], [75, 95]], dtype=float)
SLIGHT_TURN = FRONTAL + np.array([[0, 0], [0, 0], [6, 0], [0, 0], [0, 0]])
PROFILE = FRONTAL + np.array([[0, 0], [0, 0], [25, 0], [0, 0], [0, 0]])


def face(landmarks=FRONTAL, width=120.0, score=0.9, embedding=(1.0, 0.0)):
    return Face(np.array(embedding), width, score, landmarks)


def test_frontal_beats_slight_turn_beats_profile():
    assert face_quality(face()) > face_quality(face(SLIGHT_TURN)) > face_quality(face(PROFILE))


def test_profile_is_worth_nothing():
    assert face_quality(face(PROFILE)) == 0


def test_tilting_the_head_sideways_is_not_a_turn():
    angle = np.radians(30)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])

    assert face_quality(face(FRONTAL @ rotation.T)) == pytest.approx(face_quality(face()))


def nose_moved_down(pixels):
    return FRONTAL + np.array([[0, 0], [0, 0], [0, pixels], [0, 0], [0, 0]])


def test_bowing_the_head_lowers_the_score_step_by_step():
    # Seen from the front the nose sits about halfway between eyes and mouth;
    # looking down moves it towards the mouth.
    scores = [face_quality(face(nose_moved_down(pixels))) for pixels in (0, 8, 14)]

    assert scores[0] > scores[1] > scores[2] > 0


def test_nose_at_the_mouth_is_worth_nothing():
    assert face_quality(face(nose_moved_down(20))) == 0


def test_mouth_on_the_eye_line_is_worth_nothing():
    flat = np.array([[40, 50], [80, 50], [60, 50], [45, 50], [75, 50]], dtype=float)

    assert face_quality(face(flat)) == 0


def test_small_face_is_worse():
    assert face_quality(face(width=40)) < face_quality(face(width=100))


def test_pixels_beyond_the_model_input_add_nothing():
    assert face_quality(face(width=112)) == face_quality(face(width=400))


def test_uncertain_detection_is_worse():
    assert face_quality(face(score=0.5)) < face_quality(face(score=0.9))


def test_eyes_on_the_same_point_is_worth_nothing():
    assert face_quality(face(np.zeros((5, 2)))) == 0


def test_template_lies_between_the_views_whatever_their_length():
    views = [face(embedding=(1.0, 0.0)), face(embedding=(0.0, 20.0))]

    template = build_template(views, min_quality=0.3, min_faces=2)

    assert cosine_similarity(template, np.array([1.0, 1.0])) == pytest.approx(1.0)
    assert np.linalg.norm(template) == pytest.approx(1.0)


def test_bad_faces_do_not_enter_the_template():
    views = [face(), face(), face(PROFILE, embedding=(0.0, 1.0))]

    template = build_template(views, min_quality=0.3, min_faces=2)

    assert template == pytest.approx(np.array([1.0, 0.0]))


def test_too_few_good_faces_is_refused():
    with pytest.raises(NotEnoughFaces):
        build_template([face(), face(PROFILE)], min_quality=0.3, min_faces=2)
