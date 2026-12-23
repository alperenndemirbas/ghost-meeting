"""Who is in the room right now, from the faces seen since they walked in.

Reading a face takes ~0.2 s on the CPU, so it happens on its own thread: the
camera loop only drops frames into a small queue and never waits.
"""

import queue
import threading
from collections import deque
from collections.abc import Callable, Sequence

import numpy as np

from ghost_meeting.adapters.people_store import Person
from ghost_meeting.vision.face_match import cosine_similarity
from ghost_meeting.vision.face_quality import Face
from ghost_meeting.vision.face_sighting import combine_best

THRESHOLD = 0.40  # chosen on 2026-12-21 with scripts/evaluate_faces.py
BEST_FRAMES = 5
MIN_SIGHTINGS = 3  # one lucky frame must not name anybody

# A single frame is noisier than the average, so it needs less to count as
# "maybe this person". Faces below it (strangers) are left out completely;
# otherwise a stranger's clear face would spoil the average of a known one.
MAYBE = 0.20

EMPTY_AFTER = 3.0  # seconds without anybody; the same as the room's debounce
FULL_SPEED_FRAMES = 50  # 10 s: the walk in, when the face is towards the camera
SLOW_INTERVAL = 1.0  # after that, one frame a second in case they turn around
QUEUE_SIZE = 8
MAX_FACES = 300


def identify(faces: Sequence[Face], people: Sequence[Person]) -> list[Person]:
    """The registered people among the faces, in the order they were first seen."""
    sightings: dict[int, list[Face]] = {}
    for face in faces:
        scores = [cosine_similarity(face.embedding, person.embedding) for person in people]
        closest = int(np.argmax(scores)) if scores else -1
        if closest >= 0 and scores[closest] >= MAYBE:
            sightings.setdefault(closest, []).append(face)

    found = []
    for index, seen in sightings.items():
        vector = combine_best(seen, BEST_FRAMES) if len(seen) >= MIN_SIGHTINGS else None
        if vector is None:
            continue
        if cosine_similarity(vector, people[index].embedding) >= THRESHOLD:
            found.append(people[index])
    return found


class VisitRecognizer:
    """One visit lasts from the first person walking in until the room is empty."""

    def __init__(
        self,
        find_faces: Callable[[np.ndarray], list[Face]],
        people: Callable[[], list[Person]],
        log: Callable[[str], None] = print,
    ) -> None:
        """`people` is asked every time, so new registrations and deletions count at once."""
        self._find_faces = find_faces
        self._people = people
        self._log = log
        self._lock = threading.Lock()
        self._frames: queue.Queue = queue.Queue(maxsize=QUEUE_SIZE)
        self._last_seen: float | None = None
        self._last_read = 0.0
        self._start_visit()
        threading.Thread(target=self._read_faces, daemon=True).start()

    def observe(self, frame: np.ndarray, person_count: int, now: float) -> None:
        """Called by the camera loop after every detection; returns at once."""
        if person_count == 0:
            if self._last_seen is not None and now - self._last_seen >= EMPTY_AFTER:
                with self._lock:
                    self._start_visit()
                self._last_seen = None
            return
        self._last_seen = now
        with self._lock:
            if person_count > self._most_people:  # somebody new: look closely again
                self._most_people = person_count
                self._frames_taken = 0
            everybody_known = len(self._known) >= self._most_people
            visit = self._visit
        slow = self._frames_taken >= FULL_SPEED_FRAMES
        if everybody_known or (slow and now - self._last_read < SLOW_INTERVAL - 1e-6):
            return
        if not self._people():
            return
        try:
            # A copy: the loop draws boxes on the original right after this.
            self._frames.put_nowait((visit, frame.copy()))
        except queue.Full:
            return  # busy computer: skip this frame, another one comes soon
        self._frames_taken += 1
        self._last_read = now

    def who(self) -> Person | None:
        """The registered person who was seen first in this visit, if any."""
        with self._lock:
            faces = list(self._faces)
        return next(iter(identify(faces, self._people())), None)

    def wait_until_idle(self) -> None:
        """For tests and measurements: block until every queued frame is read."""
        self._frames.join()

    def close(self) -> None:
        self._frames.put(None)

    def _start_visit(self) -> None:
        self._visit = object()  # marks which visit a queued frame belongs to
        self._faces: deque[Face] = deque(maxlen=MAX_FACES)
        self._known: set[str] = set()
        self._most_people = 0
        self._frames_taken = 0

    def _read_faces(self) -> None:
        while (item := self._frames.get()) is not None:
            try:
                self._read(*item)
            except Exception as error:  # one bad frame must not end recognition
                self._log(f"[faces] could not read a frame: {error!r}")
            finally:
                self._frames.task_done()

    def _read(self, visit: object, frame: np.ndarray) -> None:
        found = self._find_faces(frame)
        people = self._people()
        with self._lock:
            if visit is not self._visit:
                return  # the room emptied meanwhile
            self._faces.extend(found)
            for person in identify(self._faces, people):
                if person.slack_id not in self._known:
                    self._known.add(person.slack_id)
                    self._log(f"[faces] recognised {person.name}")
