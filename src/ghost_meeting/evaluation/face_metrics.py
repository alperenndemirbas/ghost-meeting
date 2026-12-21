"""Scores face recognition on recorded entries, at one threshold."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ghost_meeting.vision.face_match import match_face


@dataclass(frozen=True)
class Entry:
    person: str  # who really walked in
    embedding: np.ndarray | None  # None: no usable face was seen


@dataclass(frozen=True)
class FaceResult:
    correct: int
    wrong: int  # someone else's name: the expensive mistake
    unknown: int  # not recognised: cheap, the system asks for a name
    strangers_named: int  # same entries, person removed from the directory, still got a name

    @property
    def recall(self) -> float:
        return self.correct / (self.correct + self.wrong + self.unknown)


def evaluate(
    entries: Sequence[Entry], known: Mapping[str, np.ndarray], threshold: float
) -> FaceResult:
    names = [_name(entry, known, threshold) for entry in entries]
    as_strangers = [
        _name(entry, {n: v for n, v in known.items() if n != entry.person}, threshold)
        for entry in entries
    ]
    correct = sum(name == entry.person for name, entry in zip(names, entries))
    unknown = names.count(None)
    return FaceResult(
        correct=correct,
        wrong=len(entries) - correct - unknown,
        unknown=unknown,
        strangers_named=sum(name is not None for name in as_strangers),
    )


def _name(entry: Entry, known: Mapping[str, np.ndarray], threshold: float) -> str | None:
    if entry.embedding is None:
        return None
    return match_face(entry.embedding, known, threshold).name
