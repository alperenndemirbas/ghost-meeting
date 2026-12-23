"""Keeps the registered people in one local SQLite file.

Only the face vector is stored, never a photo. It is still sensitive data:
nobody is saved without a consent time, and a delete really wipes the bytes.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Person:
    slack_id: str  # identifies the person: two people can share a name
    name: str
    embedding: np.ndarray
    consent_at: datetime  # when they pressed the consent button, with time zone


class PeopleStore:
    def __init__(self, path: Path) -> None:
        self._path = path
        with self._open() as db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS people (
                    slack_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    consent_at TEXT NOT NULL
                )"""
            )

    def save(self, person: Person) -> None:
        """Add the person, or replace their old record."""
        if person.consent_at is None or person.consent_at.tzinfo is None:
            raise ValueError("a person needs a consent time with a time zone")
        with self._open() as db:
            db.execute(
                "INSERT OR REPLACE INTO people VALUES (?, ?, ?, ?)",
                (
                    person.slack_id,
                    person.name,
                    person.embedding.astype(np.float32).tobytes(),
                    person.consent_at.isoformat(),
                ),
            )

    def all(self) -> list[Person]:
        with self._open() as db:
            rows = db.execute("SELECT slack_id, name, embedding, consent_at FROM people").fetchall()
        return [
            Person(
                slack_id,
                name,
                np.frombuffer(embedding, dtype=np.float32),
                datetime.fromisoformat(consent_at),
            )
            for slack_id, name, embedding, consent_at in rows
        ]

    def delete(self, slack_id: str) -> bool:
        """False if there was nobody to delete."""
        with self._open() as db:
            return db.execute("DELETE FROM people WHERE slack_id = ?", (slack_id,)).rowcount > 0

    @contextmanager
    def _open(self) -> Iterator[sqlite3.Connection]:
        # A new connection each time: Slack and the camera work on different
        # threads, and a SQLite connection belongs to the thread that made it.
        db = sqlite3.connect(self._path)
        try:
            # Otherwise deleted rows stay readable in the file until overwritten.
            db.execute("PRAGMA secure_delete = ON")
            with db:  # commit at the end, roll back on an error
                yield db
        finally:
            db.close()
