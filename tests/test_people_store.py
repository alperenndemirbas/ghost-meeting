from datetime import datetime, timezone

import numpy as np
import pytest

from ghost_meeting.adapters.people_store import EmailTaken, PeopleStore, Person

CONSENT = datetime(2026, 12, 23, 18, 30, tzinfo=timezone.utc)
VECTOR = np.linspace(-1, 1, 512, dtype=np.float32)


def furkan(**changes) -> Person:
    fields = {"slack_id": "U1", "name": "Furkan", "email": "furkan@example.com"}
    fields |= {"embedding": VECTOR, "consent_at": CONSENT}
    return Person(**(fields | changes))


@pytest.fixture
def path(tmp_path):
    return tmp_path / "people.db"


def test_a_saved_person_comes_back_unchanged(path):
    store = PeopleStore(path)
    store.save(furkan())

    [person] = store.all()

    assert (person.slack_id, person.name) == ("U1", "Furkan")
    assert (person.email, person.consent_at) == ("furkan@example.com", CONSENT)
    np.testing.assert_array_equal(person.embedding, VECTOR)


def test_people_survive_a_restart(path):
    PeopleStore(path).save(furkan())

    assert [person.name for person in PeopleStore(path).all()] == ["Furkan"]


@pytest.mark.parametrize("consent_at", [None, datetime(2026, 12, 23, 18, 30)])
def test_no_clear_consent_time_means_nothing_is_saved(path, consent_at):
    store = PeopleStore(path)

    with pytest.raises(ValueError):
        store.save(furkan(consent_at=consent_at))

    assert store.all() == []


def test_registering_again_replaces_the_old_record(path):
    store = PeopleStore(path)
    store.save(furkan())
    store.save(furkan(embedding=-VECTOR))

    [person] = store.all()

    np.testing.assert_array_equal(person.embedding, -VECTOR)


def test_one_email_cannot_belong_to_two_people(path):
    store = PeopleStore(path)
    store.save(furkan())

    with pytest.raises(EmailTaken):
        store.save(furkan(slack_id="U2", name="Fatih"))

    assert [person.name for person in store.all()] == ["Furkan"]  # and nobody was replaced


def test_a_person_is_found_by_the_email_the_calendar_shows(path):
    store = PeopleStore(path)
    store.save(furkan())

    assert store.slack_id_for("Furkan@Example.com") == "U1"
    assert store.slack_id_for("somebody@example.com") is None


def test_delete_removes_only_that_person(path):
    store = PeopleStore(path)
    store.save(furkan())
    store.save(furkan(slack_id="U2", name="Fatih", email="fatih@example.com"))

    assert store.delete("U1") is True
    assert [person.name for person in store.all()] == ["Fatih"]
    assert store.delete("U1") is False  # nothing left to delete


def test_a_deleted_face_is_not_left_in_the_file(path):
    store = PeopleStore(path)
    store.save(furkan())
    # Long rows are split over pages, so look for a piece of the vector.
    piece = VECTOR[:32].tobytes()
    assert piece in path.read_bytes()

    store.delete("U1")

    assert piece not in path.read_bytes()
