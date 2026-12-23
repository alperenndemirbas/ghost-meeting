"""Registering a face: from the consent click to a saved person.

Consent opens a ticket (a personal, one-time link). Only a valid ticket can
save someone, so there is no way to register without consenting first.
"""

import logging
import secrets
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np

from ghost_meeting.adapters.people_store import PeopleStore, Person
from ghost_meeting.vision.face_enrollment import build_template
from ghost_meeting.vision.face_quality import Face

logger = logging.getLogger(__name__)

TICKET_LIFETIME = timedelta(minutes=10)

# The same limits as scripts/evaluate_faces.py, where they were tried out.
MIN_QUALITY = 0.4
MIN_FACES = 10

# A second face at least this big (compared to the biggest) may be the person
# we want; a smaller one is somebody in the background.
_RIVAL_WIDTH = 0.5


@dataclass(frozen=True)
class Ticket:
    slack_id: str
    name: str  # from Slack; the person can correct it on the page
    consent_at: datetime
    on_done: Callable[[], None]


class Registrations:
    """Open tickets, kept in memory only: a restart cancels them.

    Slack's thread opens tickets and the page's threads use them, hence the lock.
    """

    def __init__(
        self,
        store: PeopleStore,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self._store = store
        self._clock = clock
        self._tickets: dict[str, Ticket] = {}
        self._lock = threading.Lock()

    def open(self, slack_id: str, name: str, on_done: Callable[[], None]) -> str:
        """Call this when the person consents; returns the secret part of their link."""
        token = secrets.token_urlsafe(32)
        with self._lock:
            self._cancel(slack_id)
            self._tickets[token] = Ticket(slack_id, name, self._clock(), on_done)
        return token

    def find(self, token: str) -> Ticket | None:
        with self._lock:
            return self._valid(token)

    def complete(self, token: str, name: str, email: str, embedding: np.ndarray) -> bool:
        """Save the person and use up the ticket; False if it is no longer valid.

        Raises EmailTaken (the ticket stays open) if the e-mail is someone else's.
        """
        # Checked again under the lock: the person may have withdrawn while
        # their pictures were being processed.
        with self._lock:
            ticket = self._valid(token)
            if ticket is None:
                return False
            self._store.save(
                Person(ticket.slack_id, name, email, embedding, ticket.consent_at)
            )
            del self._tickets[token]
        try:
            ticket.on_done()
        except Exception:  # they are registered, even if Slack could not be told
            logger.exception("Could not confirm the registration on Slack")
        return True

    def withdraw(self, slack_id: str) -> bool:
        """Delete the person and cancel their open link; False if they had no record."""
        with self._lock:
            self._cancel(slack_id)
            return self._store.delete(slack_id)

    def _valid(self, token: str) -> Ticket | None:
        ticket = self._tickets.get(token)
        if ticket is None or self._clock() - ticket.consent_at >= TICKET_LIFETIME:
            return None
        return ticket

    def _cancel(self, slack_id: str) -> None:
        self._tickets = {t: k for t, k in self._tickets.items() if k.slack_id != slack_id}


def template_from_jpegs(
    jpegs: Sequence[bytes], find_faces: Callable[[np.ndarray], list[Face]]
) -> np.ndarray:
    """One vector from the pictures, which exist only in memory.

    `find_faces` returns the biggest face first, as FaceRecognizer.faces does.
    Raises NotEnoughFaces if the pictures do not show one person clearly.
    """
    usable = []
    for jpeg in jpegs:
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR) if jpeg else None
        faces = find_faces(image) if image is not None else []
        alone = len(faces) == 1 or (
            len(faces) > 1 and faces[1].width < _RIVAL_WIDTH * faces[0].width
        )
        if alone:
            usable.append(faces[0])
    return build_template(usable, MIN_QUALITY, MIN_FACES)
