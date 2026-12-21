"""Decides whose face an embedding belongs to, or that it is nobody we know.

Pure maths: the face model turns a face into a vector elsewhere, this file
only compares vectors.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FaceMatch:
    name: str | None  # None: unknown person
    similarity: float | None  # of the closest person, even if unknown; None: nobody registered


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """1: same direction (same face), around 0: unrelated faces."""
    lengths = np.linalg.norm(a) * np.linalg.norm(b)
    if lengths == 0:
        raise ValueError("cannot compare an all-zero embedding")
    return float(np.dot(a, b) / lengths)


def mean_direction(embeddings: Sequence[np.ndarray]) -> np.ndarray:
    """The average of several views of one face, as a unit vector."""
    # Unit length first, otherwise a long vector would count more than the others.
    mean = np.mean([vector / np.linalg.norm(vector) for vector in embeddings], axis=0)
    return mean / np.linalg.norm(mean)


def match_face(
    embedding: np.ndarray, known: Mapping[str, np.ndarray], threshold: float
) -> FaceMatch:
    """The most similar registered person, if similar enough.

    `threshold` has no default on purpose: it must come from a measurement,
    because booking a room for the wrong person costs more than asking a name.
    """
    if not known:
        return FaceMatch(name=None, similarity=None)
    scores = {name: cosine_similarity(embedding, vector) for name, vector in known.items()}
    closest = max(scores, key=scores.get)
    score = scores[closest]
    return FaceMatch(name=closest if score >= threshold else None, similarity=score)
