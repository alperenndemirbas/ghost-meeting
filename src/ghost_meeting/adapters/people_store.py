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


class EmailTaken(Exception):
    """Somebody else is already registered with this e-mail."""


@dataclass(frozen=True)
class Person:
    slack_id: str  # identifies the person: two people can share a name
    name: str
    email: str  # how the calendar knows them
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
                    email TEXT NOT NULL UNIQUE,
                    embedding BLOB NOT NULL,
                    consent_at TEXT NOT NULL
                )"""
            )

    def save(self, person: Person) -> None:
        """Add the person, or replace their old record."""
        if person.consent_at is None or person.consent_at.tzinfo is None:
            raise ValueError("a person needs a consent time with a time zone")
        try:
            with self._open() as db:
                # Not "INSERT OR REPLACE": with a taken e-mail that would
                # silently delete the other person.
                db.execute(
                    """INSERT INTO people (slack_id, name, email, embedding, consent_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT (slack_id) DO UPDATE SET
                        name = excluded.name, email = excluded.email,
                        embedding = excluded.embedding, consent_at = excluded.consent_at""",
                    (
                        person.slack_id,
                        person.name,
                        person.email,
                        person.embedding.astype(np.float32).tobytes(),
                        person.consent_at.isoformat(),
                    ),
                )
        except sqlite3.IntegrityError as error:
            if error.sqlite_errorcode == sqlite3.SQLITE_CONSTRAINT_UNIQUE:
                raise EmailTaken(person.email) from error
            raise

    def all(self) -> list[Person]:
        with self._open() as db:
            rows = db.execute(
                "SELECT slack_id, name, email, embedding, consent_at FROM people"
            ).fetchall()
        return [
            Person(
                slack_id,
                name,
                email,
                np.frombuffer(embedding, dtype=np.float32),
                datetime.fromisoformat(consent_at),
            )
            for slack_id, name, email, embedding, consent_at in rows
        ]

    def slack_id_for(self, email: str) -> str | None:
        with self._open() as db:
            row = db.execute(
                "SELECT slack_id FROM people WHERE email = ?", (email.lower(),)
            ).fetchone()
        return row[0] if row else None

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
