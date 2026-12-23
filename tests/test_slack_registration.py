from datetime import datetime, timezone

import numpy as np
import pytest

from ghost_meeting.adapters.people_store import PeopleStore
from ghost_meeting.adapters.slack_registration import (
    ACTION_CONSENT,
    ACTION_DECLINE,
    COMMAND_DELETE,
    COMMAND_REGISTER,
    registration_handlers,
)
from ghost_meeting.registration import Registrations

NOW = datetime(2026, 12, 23, 18, 30, tzinfo=timezone.utc)
VECTOR = np.ones(512, dtype=np.float32)
COMMAND_BODY = {"user_id": "U1", "user_name": "furkan"}
CLICK_BODY = {"user": {"id": "U1", "name": "furkan"}}


class Slack:
    """Stands in for Bolt: records what the handlers send back."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.messages: list[dict] = []

    def ack(self) -> None:
        self.calls.append("ack")

    def respond(self, **message) -> None:
        self.calls.append("respond")
        self.messages.append(message)


@pytest.fixture
def slack():
    return Slack()


@pytest.fixture
def registrations(tmp_path):
    return Registrations(PeopleStore(tmp_path / "people.db"), lambda: NOW)


@pytest.fixture
def handlers(registrations):
    actions, commands = registration_handlers(
        registrations, links=lambda token: {"Telefon": f"https://room/kayit/{token}"}
    )
    return actions | commands


def buttons(message: dict) -> list[str]:
    return [
        element["action_id"]
        for block in message["blocks"]
        if block["type"] == "actions"
        for element in block["elements"]
    ]


def token_in(message: dict) -> str:
    return message["text"].split("/kayit/")[1].split("|")[0]


def test_kayit_asks_for_consent_before_giving_any_link(handlers, slack):
    handlers[COMMAND_REGISTER](ack=slack.ack, respond=slack.respond)

    assert slack.calls == ["ack", "respond"]
    [message] = slack.messages
    assert buttons(message) == [ACTION_CONSENT, ACTION_DECLINE]
    assert "https://" not in str(message)
    assert COMMAND_DELETE in str(message)  # how to take it back


def test_consent_gives_a_personal_link(handlers, slack, registrations):
    handlers[ACTION_CONSENT](ack=slack.ack, body=CLICK_BODY, respond=slack.respond)

    assert slack.calls == ["ack", "respond"]
    [message] = slack.messages
    assert message["replace_original"] is True
    ticket = registrations.find(token_in(message))
    assert (ticket.slack_id, ticket.name, ticket.consent_at) == ("U1", "furkan", NOW)


def test_the_link_is_replaced_once_the_person_is_registered(handlers, slack, registrations):
    handlers[ACTION_CONSENT](ack=slack.ack, body=CLICK_BODY, respond=slack.respond)

    registrations.complete(token_in(slack.messages[0]), "Furkan", "furkan@example.com", VECTOR)

    assert slack.messages[-1]["replace_original"] is True
    assert "https://" not in slack.messages[-1]["text"]


def test_declining_opens_nothing(handlers, slack):
    handlers[ACTION_DECLINE](ack=slack.ack, respond=slack.respond)

    assert slack.calls == ["ack", "respond"]
    assert slack.messages[0]["replace_original"] is True
    assert "https://" not in str(slack.messages)


def test_delete_command_deletes_the_sender(handlers, slack, registrations):
    registrations.complete(
        registrations.open("U1", "furkan", on_done=lambda: None), "Furkan", "furkan@example.com", VECTOR
    )

    handlers[COMMAND_DELETE](ack=slack.ack, body=COMMAND_BODY, respond=slack.respond)
    handlers[COMMAND_DELETE](ack=slack.ack, body=COMMAND_BODY, respond=slack.respond)

    assert "silindi" in slack.messages[0]["text"]
    assert "bulunamadı" in slack.messages[1]["text"]
