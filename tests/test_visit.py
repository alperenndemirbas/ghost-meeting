from datetime import datetime, timezone

import numpy as np
import pytest

from ghost_meeting.adapters.people_store import Person
from ghost_meeting.vision.face_quality import Face
from ghost_meeting.vision.visit import FULL_SPEED_FRAMES, MIN_SIGHTINGS, VisitRecognizer, identify

FRONTAL = np.array([[40, 40], [80, 40], [60, 62], [45, 80], [75, 80]], dtype=float)
FRAME = np.zeros((4, 4, 3), np.uint8)


def person(name: str, axis: int) -> Person:
    vector = np.eye(4, dtype=np.float32)[axis]
    return Person(f"U{axis}", name, f"{name}@example.com", vector, datetime.now(timezone.utc))


AYSE, MEHMET = person("ayse", 0), person("mehmet", 1)
PEOPLE = [AYSE, MEHMET]


def face(*direction: float, width: float = 100) -> Face:
    vector = np.array(direction, dtype=np.float32)
    return Face(vector / np.linalg.norm(vector), width, 0.9, FRONTAL)


LIKE_AYSE, LIKE_MEHMET = face(0.7, 0, 0.7, 0), face(0, 0.7, 0.7, 0)
STRANGER = face(0.05, 0, 0, 1)


# --- who are these faces? ---
def test_a_registered_person_is_recognised():
    assert identify([LIKE_AYSE] * MIN_SIGHTINGS, PEOPLE) == [AYSE]


def test_a_stranger_is_nobody():
    assert identify([STRANGER] * 10, PEOPLE) == []


def test_two_people_are_not_averaged_into_one_face():
    faces = [LIKE_MEHMET, LIKE_AYSE] * MIN_SIGHTINGS

    assert identify(faces, PEOPLE) == [MEHMET, AYSE]  # in the order they were seen


def test_a_stranger_walking_along_does_not_hide_the_registered_person():
    closer_to_the_camera = face(0.05, 0, 0, 1, width=300)

    assert identify([closer_to_the_camera, LIKE_AYSE] * 5, PEOPLE) == [AYSE]


def test_a_single_lucky_frame_is_not_enough():
    assert identify([LIKE_AYSE] * (MIN_SIGHTINGS - 1), PEOPLE) == []


# --- the visit: camera frames in, people out ---
class Room:
    """Plays the camera loop: one detection every 0.2 s, faces read at once."""

    def __init__(self, people=PEOPLE) -> None:
        self.people = list(people)
        self.in_view: list[Face] = []
        self.read = 0
        self.now = 0.0
        self.visit = VisitRecognizer(self.find_faces, lambda: self.people, log=lambda text: None)

    def find_faces(self, image) -> list[Face]:
        self.read += 1
        return self.in_view

    def pass_time(self, seconds: float, faces=(), count: int | None = None) -> None:
        self.in_view = list(faces)
        for _ in range(round(seconds / 0.2)):
            self.now += 0.2
            self.visit.observe(FRAME, len(faces) if count is None else count, self.now)
            self.visit.wait_until_idle()


@pytest.fixture
def room():
    room = Room()
    yield room
    room.visit.close()


def test_somebody_who_walks_in_is_known(room):
    room.pass_time(2, [LIKE_AYSE])

    assert room.visit.who() == AYSE


def test_the_first_person_seen_answers_for_the_room(room):
    room.pass_time(2, [LIKE_MEHMET])
    room.pass_time(2, [LIKE_AYSE, LIKE_MEHMET])

    assert room.visit.who() == MEHMET


def test_an_empty_room_forgets_the_visitor(room):
    room.pass_time(2, [LIKE_AYSE])
    room.pass_time(4, [])
    room.pass_time(2, [STRANGER])

    assert room.visit.who() is None


def test_a_short_detection_gap_does_not_forget_the_visitor(room):
    room.pass_time(2, [LIKE_AYSE])
    room.pass_time(1, [])
    room.pass_time(1, [], count=1)  # back in view, face turned away

    assert room.visit.who() == AYSE


def test_a_recognised_person_is_not_read_forever(room):
    room.pass_time(4, [LIKE_AYSE])
    before = room.read
    room.pass_time(20, [LIKE_AYSE])

    assert room.read == before


def test_an_unknown_visitor_is_checked_less_often_after_a_while(room):
    room.pass_time(FULL_SPEED_FRAMES * 0.2, [STRANGER])
    before = room.read
    room.pass_time(10, [STRANGER])

    assert 5 <= room.read - before <= 11  # about once a second instead of five times


def test_no_faces_are_read_while_nobody_is_registered():
    room = Room(people=[])
    room.pass_time(2, [LIKE_AYSE])

    assert room.read == 0
    room.visit.close()


def test_somebody_who_deletes_their_data_is_no_longer_known(room):
    room.pass_time(2, [LIKE_AYSE])
    room.people.remove(AYSE)

    assert room.visit.who() is None


def test_a_face_model_error_does_not_stop_recognition(room):
    good, failures = room.find_faces, [RuntimeError("bad frame")]

    def flaky(image):
        if failures:
            raise failures.pop()
        return good(image)

    room.visit._find_faces = flaky
    room.pass_time(2, [LIKE_AYSE])

    assert room.visit.who() == AYSE
