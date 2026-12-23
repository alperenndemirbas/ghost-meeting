from datetime import datetime, timedelta, timezone

import cv2
import numpy as np
import pytest

from ghost_meeting.adapters.people_store import PeopleStore
from ghost_meeting.registration import TICKET_LIFETIME, Registrations, template_from_jpegs
from ghost_meeting.vision.face_enrollment import NotEnoughFaces
from ghost_meeting.vision.face_quality import Face

NOW = datetime(2026, 12, 23, 18, 30, tzinfo=timezone.utc)
EMAIL = "furkan@example.com"
VECTOR = np.eye(1, 512, dtype=np.float32)[0]


class Clock:
    def __init__(self) -> None:
        self.now = NOW

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def store(tmp_path):
    return PeopleStore(tmp_path / "people.db")


@pytest.fixture
def registrations(store, clock):
    return Registrations(store, clock)


def test_completing_a_ticket_saves_the_person_with_the_time_they_consented(
    registrations, store, clock
):
    token = registrations.open("U1", "furkan", on_done=lambda: None)
    clock.now += timedelta(minutes=2)

    assert registrations.complete(token, "Furkan", EMAIL, VECTOR) is True

    [person] = store.all()
    assert (person.slack_id, person.name, person.consent_at) == ("U1", "Furkan", NOW)
    assert person.email == EMAIL


def test_opening_a_ticket_alone_saves_nobody(registrations, store):
    registrations.open("U1", "furkan", on_done=lambda: None)

    assert store.all() == []


def test_a_ticket_works_once(registrations):
    token = registrations.open("U1", "furkan", on_done=lambda: None)
    registrations.complete(token, "Furkan", EMAIL, VECTOR)

    assert registrations.find(token) is None
    assert registrations.complete(token, "Someone else", EMAIL, VECTOR) is False


def test_a_ticket_expires(registrations, store, clock):
    token = registrations.open("U1", "furkan", on_done=lambda: None)
    clock.now += TICKET_LIFETIME

    assert registrations.find(token) is None
    assert registrations.complete(token, "Furkan", EMAIL, VECTOR) is False
    assert store.all() == []


def test_a_made_up_token_opens_nothing(registrations):
    assert registrations.find("guess") is None


def test_a_new_ticket_cancels_the_persons_older_one(registrations):
    old = registrations.open("U1", "furkan", on_done=lambda: None)
    new = registrations.open("U1", "furkan", on_done=lambda: None)

    assert registrations.find(old) is None
    assert registrations.find(new) is not None


def test_withdrawing_deletes_the_person_and_their_open_link(registrations, store):
    registrations.complete(
        registrations.open("U1", "furkan", on_done=lambda: None), "Furkan", EMAIL, VECTOR
    )
    still_open = registrations.open("U1", "furkan", on_done=lambda: None)

    assert registrations.withdraw("U1") is True

    # Otherwise the open link would save them again after they said no.
    assert registrations.complete(still_open, "Furkan", EMAIL, VECTOR) is False
    assert store.all() == []


def test_withdrawing_without_a_record_says_so(registrations):
    assert registrations.withdraw("U1") is False


def test_a_failing_slack_message_does_not_undo_the_registration(registrations, store):
    def broken() -> None:
        raise ConnectionError("Slack is down")

    token = registrations.open("U1", "furkan", on_done=broken)

    assert registrations.complete(token, "Furkan", EMAIL, VECTOR) is True
    assert len(store.all()) == 1


# --- pictures -> one vector ---
FRONTAL = np.array([[40, 40], [80, 40], [60, 62], [45, 80], [75, 80]], dtype=float)
JPEG = cv2.imencode(".jpg", np.zeros((20, 20, 3), np.uint8))[1].tobytes()


def face(width: float = 150, embedding: np.ndarray = VECTOR) -> Face:
    return Face(embedding, width, 0.9, FRONTAL)


def test_good_pictures_become_one_vector():
    vector = template_from_jpegs([JPEG] * 10, lambda image: [face()])

    np.testing.assert_allclose(vector, VECTOR, atol=1e-6)


def test_a_small_face_in_the_background_is_ignored():
    other = face(width=40, embedding=-VECTOR)

    vector = template_from_jpegs([JPEG] * 10, lambda image: [face(), other])

    np.testing.assert_allclose(vector, VECTOR, atol=1e-6)


def test_two_people_side_by_side_are_refused():
    with pytest.raises(NotEnoughFaces):
        template_from_jpegs([JPEG] * 10, lambda image: [face(), face(width=140)])


def test_broken_pictures_do_not_count():
    with pytest.raises(NotEnoughFaces):
        template_from_jpegs([b"not a jpeg", b""] * 10, lambda image: [face()])
