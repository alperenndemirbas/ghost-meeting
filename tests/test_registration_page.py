import base64
import json
import socket
import ssl
import urllib.error
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pytest

from ghost_meeting.adapters.people_store import PeopleStore
from ghost_meeting.adapters.registration_page import (
    MAX_UPLOAD_BYTES,
    ensure_certificate,
    start_registration_page,
)
from ghost_meeting.registration import Registrations
from ghost_meeting.vision.face_enrollment import NotEnoughFaces

NOW = datetime(2026, 12, 23, 18, 30, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def certificate(tmp_path_factory):
    return ensure_certificate(tmp_path_factory.mktemp("cert"), "127.0.0.1")


class Site:
    def __init__(self, tmp_path, certificate) -> None:
        self.store = PeopleStore(tmp_path / "people.db")
        self.registrations = Registrations(self.store, lambda: NOW)
        self.received: list[list[bytes]] = []
        self.error: Exception | None = None
        self.server = start_registration_page(
            self.registrations, self.make_template, certificate, port=0, host="127.0.0.1"
        )
        # Trusts exactly our certificate, so this also checks that it is valid.
        self.context = ssl.create_default_context(cafile=certificate[0])

    def make_template(self, jpegs: list[bytes]) -> np.ndarray:
        self.received.append(jpegs)
        if self.error:
            raise self.error
        return np.ones(512, dtype=np.float32)

    def open_ticket(self, name: str = "furkan") -> str:
        return self.registrations.open("U1", name, on_done=lambda: None)

    def request(self, path: str, data: bytes | None = None, headers=()) -> tuple[int, str]:
        url = f"https://127.0.0.1:{self.server.server_port}{path}"
        request = urllib.request.Request(url, data, dict(headers))
        try:
            with urllib.request.urlopen(request, context=self.context, timeout=5) as response:
                return response.status, response.read().decode()
        except urllib.error.HTTPError as error:
            return error.code, error.read().decode()

    def send(
        self, token: str, name: str = "Furkan", email: str = "furkan@example.com"
    ) -> tuple[int, str]:
        frames = [base64.b64encode(frame).decode() for frame in (b"one", b"two")]
        body = {"name": name, "email": email, "frames": frames}
        return self.request(f"/kayit/{token}", json.dumps(body).encode())


@pytest.fixture
def site(tmp_path, certificate):
    site = Site(tmp_path, certificate)
    yield site
    site.server.shutdown()
    site.server.server_close()


def test_a_valid_link_shows_the_page_with_the_name_filled_in(site):
    status, page = site.request(f"/kayit/{site.open_ticket()}")

    assert status == 200
    assert 'value="furkan"' in page


def test_the_name_cannot_inject_html(site):
    token = site.open_ticket('"><script>x()</script>')

    _, page = site.request(f"/kayit/{token}")

    assert "<script>x()" not in page


@pytest.mark.parametrize("path", ["/", "/kayit/", "/kayit/guess", "/../people.db"])
def test_nothing_is_served_without_a_valid_link(site, path):
    assert site.request(path)[0] == 404


def test_sending_the_pictures_registers_the_person(site):
    status, _ = site.send(site.open_ticket(), name="  Furkan Y  ", email=" Furkan@Example.com ")

    assert status == 200
    assert site.received == [[b"one", b"two"]]
    [person] = site.store.all()
    # Lower case, so it can be compared with the calendar's addresses.
    assert (person.name, person.email) == ("Furkan Y", "furkan@example.com")


def test_pictures_without_a_valid_link_are_never_looked_at(site):
    assert site.send("guess")[0] == 404
    assert site.received == []


@pytest.mark.parametrize("email", ["", "furkan", "furkan@", "a b@example.com", "a@b@example.com"])
def test_a_wrong_email_is_refused(site, email):
    status, answer = site.send(site.open_ticket(), email=email)

    assert status == 400
    assert "e-posta" in json.loads(answer)["message"]
    assert site.received == []


def test_somebody_elses_email_is_refused(site):
    site.send(site.open_ticket())
    other = site.registrations.open("U2", "fatih", on_done=lambda: None)

    status, answer = site.send(other, name="Fatih")

    assert status == 409
    assert "e-posta" in json.loads(answer)["message"]
    assert [person.slack_id for person in site.store.all()] == ["U1"]


def test_an_unclear_face_can_be_tried_again_with_the_same_link(site):
    token = site.open_ticket()
    site.error = NotEnoughFaces("3 usable faces, need 10")
    status, answer = site.send(token)
    assert status == 422
    assert "tekrar" in json.loads(answer)["message"]
    assert site.store.all() == []

    site.error = None
    assert site.send(token)[0] == 200


@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        b"[]",
        b'{"name": "F", "frames": ["YQ=="]}',
        b'{"name": "F", "email": "f@example.com", "frames": []}',
        b'{"name": " ", "email": "f@example.com", "frames": ["YQ=="]}',
        b'{"name": "F", "email": "f@example.com", "frames": ["***"]}',
        b'{"name": "F", "email": "f@example.com", "frames": [1]}',
    ],
)
def test_a_malformed_request_is_refused(site, body):
    assert site.request(f"/kayit/{site.open_ticket()}", body)[0] == 400
    assert site.received == []


def test_a_huge_upload_is_refused_before_reading_it(site):
    headers = {"Content-Length": str(MAX_UPLOAD_BYTES + 1)}

    assert site.request(f"/kayit/{site.open_ticket()}", b"x", headers)[0] == 413


def test_a_stuck_visitor_does_not_block_the_others(site):
    with socket.create_connection(("127.0.0.1", site.server.server_port)):  # never says hello
        assert site.request(f"/kayit/{site.open_ticket()}")[0] == 200


def test_the_certificate_is_reused_until_the_address_changes(tmp_path):
    cert, key = ensure_certificate(tmp_path, "192.168.1.5")
    first = cert.read_bytes()

    ensure_certificate(tmp_path, "192.168.1.5")
    assert cert.read_bytes() == first
    ensure_certificate(tmp_path, "192.168.1.6")
    assert cert.read_bytes() != first
    assert key.stat().st_mode & 0o077 == 0  # nobody else can read the key
