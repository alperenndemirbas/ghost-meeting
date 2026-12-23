import threading
from datetime import datetime, timedelta

import pytest

from ghost_meeting.adapters.mock import MockCalendar
from ghost_meeting.adapters.people_store import Person
from ghost_meeting.agent.llm import LlmReply
from ghost_meeting.agent.reservation import QUESTION, AskAgain, Decline, Reserve
from ghost_meeting.audio.stt import Transcript
from ghost_meeting.core.actions import AskToReserve
from ghost_meeting.core.ports import Meeting, Prompter
from ghost_meeting.dialogue import (
    SAY_AGAIN,
    SAY_ASK_NAME,
    SAY_CANCELLED,
    SAY_UNDO_HINT,
    DialoguePrompter,
    ReservationDialogue,
    is_objection,
    spoken_name,
)

T0 = datetime(2026, 1, 1, 14, 0, 0)


class FakeEar:
    """listen() hands out prepared 'recordings' one by one (None = nobody spoke).
    A recording here is simply the text that was said, to keep tests readable."""

    def __init__(self, *recordings):
        self.recordings = list(recordings)

    def listen(self):
        return self.recordings.pop(0) if self.recordings else None


class FakeAgent:
    def __init__(self, decisions: dict):
        self.decisions = decisions
        self.heard: list[str] = []

    def decide_with_reply(self, text):
        self.heard.append(text)
        result = self.decisions[text]
        if isinstance(result, Exception):
            raise result
        return result, LlmReply("", None)


class FakeTrace:
    """Remembers the names of the steps written to the trace, in order."""

    folder = None  # writes no files

    def __init__(self):
        self.steps: list[str] = []

    def said(self, text):
        self.steps.append("said")

    def heard(self, attempt, audio, transcript, took):
        self.steps.append(f"heard:{transcript.text}")

    def llm(self, attempt, reply, decision, took):
        self.steps.append(f"llm:{decision}")

    def note(self, step, **details):
        self.steps.append(step)


def fake_transcribe(recording) -> Transcript:
    return Transcript(None if recording == "*öksürük*" else recording, [])


def make_dialogue(
    ear: FakeEar,
    decisions: dict,
    calendar: MockCalendar | None = None,
    trace: FakeTrace | None = None,
):
    spoken: list[str] = []
    calendar = calendar or MockCalendar()
    dialogue = ReservationDialogue(
        speak=spoken.append,
        listen=ear.listen,
        transcribe=fake_transcribe,
        agent=FakeAgent(decisions),
        calendar=calendar,
        clock=lambda: T0,
        log=lambda _: None,
        start_trace=lambda room_id: trace or FakeTrace(),
    )
    return dialogue, spoken, calendar


def test_yes_books_the_room_from_now_and_confirms():
    dialogue, spoken, calendar = make_dialogue(FakeEar("Evet"), {"Evet": Reserve(60)})
    dialogue.run("room1")

    [meeting] = calendar.meetings_for("room1")
    assert (meeting.start, meeting.end) == (T0, T0 + timedelta(hours=1))
    assert spoken[0] == QUESTION
    assert "saati 15." in spoken[-1]  # on the hour: just "15", Piper reads "15:00" badly


def test_start_is_rounded_down_to_the_minute():
    dialogue, _, calendar = make_dialogue(FakeEar("Evet"), {"Evet": Reserve(30)})
    dialogue._clock = lambda: T0 + timedelta(seconds=42)
    dialogue.run("room1")
    [meeting] = calendar.meetings_for("room1")
    assert meeting.start == T0 and meeting.end == T0 + timedelta(minutes=30)


def test_no_books_nothing_and_says_goodbye_politely():
    dialogue, spoken, calendar = make_dialogue(FakeEar("Hayır"), {"Hayır": Decline()})
    dialogue.run("room1")
    assert calendar.meetings_for("room1") == []
    assert len(spoken) == 2  # the question and a short reply


def test_silence_ends_the_dialogue_quietly():
    dialogue, spoken, calendar = make_dialogue(FakeEar(None), {})
    dialogue.run("room1")
    assert spoken == [QUESTION]
    assert calendar.meetings_for("room1") == []


def test_unclear_answer_is_asked_once_more():
    ear = FakeEar("Prenel de mal", "Evet")
    dialogue, spoken, calendar = make_dialogue(
        ear, {"Prenel de mal": AskAgain(), "Evet": Reserve(60)}
    )
    dialogue.run("room1")
    assert len(spoken) == 3  # question, "didn't get that", confirmation
    assert len(calendar.meetings_for("room1")) == 1


def test_gives_up_after_two_unclear_answers():
    ear = FakeEar("Hmm", "Hmm", "Evet")
    dialogue, _, calendar = make_dialogue(ear, {"Hmm": AskAgain(), "Evet": Reserve(60)})
    dialogue.run("room1")
    assert calendar.meetings_for("room1") == []
    assert ear.recordings == ["Evet"]  # the third answer was never listened to


def test_a_cough_counts_as_unclear_and_never_reaches_the_llm():
    ear = FakeEar("*öksürük*", "Evet")
    dialogue, _, calendar = make_dialogue(ear, {"Evet": Reserve(60)})
    dialogue.run("room1")
    assert dialogue._agent.heard == ["Evet"]
    assert len(calendar.meetings_for("room1")) == 1


def test_booking_stops_where_the_next_meeting_starts():
    calendar = MockCalendar()
    calendar.add_meeting(
        Meeting("next", "room1", "ahmet", T0 + timedelta(minutes=40), T0 + timedelta(hours=2))
    )
    dialogue, spoken, _ = make_dialogue(FakeEar("Evet"), {"Evet": Reserve(60)}, calendar)
    dialogue.run("room1")

    created = [m for m in calendar.meetings_for("room1") if m.meeting_id != "next"]
    assert created[0].end == T0 + timedelta(minutes=40)
    assert "14:40" in spoken[-1]


def test_room_needed_soon_is_not_booked():
    calendar = MockCalendar()
    calendar.add_meeting(
        Meeting("next", "room1", "ahmet", T0 + timedelta(minutes=10), T0 + timedelta(hours=1))
    )
    dialogue, spoken, _ = make_dialogue(FakeEar("Evet"), {"Evet": Reserve(60)}, calendar)
    dialogue.run("room1")
    assert [m.meeting_id for m in calendar.meetings_for("room1")] == ["next"]
    assert "14:10" in spoken[-1]


def test_llm_failure_is_apologised_for():
    dialogue, spoken, calendar = make_dialogue(
        FakeEar("Evet"), {"Evet": ConnectionError("ollama down")}
    )
    dialogue.run("room1")
    assert calendar.meetings_for("room1") == []
    assert len(spoken) == 2  # question + apology, no crash


# --- The trace: every step is written down, in order ---
def test_trace_of_a_booking():
    trace = FakeTrace()
    dialogue, _, _ = make_dialogue(FakeEar("Evet"), {"Evet": Reserve(60)}, trace=trace)
    dialogue.run("room1")
    assert trace.steps == [
        "said", "heard:Evet", "llm:Reserve(minutes=60)", "calendar", "said", "undo"
    ]


def test_trace_of_a_cough_then_silence():
    trace = FakeTrace()
    dialogue, _, _ = make_dialogue(FakeEar("*öksürük*", None), {}, trace=trace)
    dialogue.run("room1")
    # The cough never reached the LLM; the second time nobody answered.
    assert trace.steps == ["said", "heard:None", "said", "no_answer"]


def test_trace_of_an_llm_failure():
    trace = FakeTrace()
    dialogue, _, _ = make_dialogue(
        FakeEar("Evet"), {"Evet": ConnectionError("down")}, trace=trace
    )
    dialogue.run("room1")
    assert trace.steps == ["said", "heard:Evet", "error", "said"]


# --- The Prompter that starts a dialogue without blocking the camera loop ---
def test_prompter_runs_the_dialogue_in_the_background_and_only_once_at_a_time():
    may_finish, started = threading.Event(), []

    def slow_dialogue(room_id: str) -> None:
        started.append(room_id)
        may_finish.wait(timeout=5)

    prompter: Prompter = DialoguePrompter(slow_dialogue)
    prompter.ask_to_reserve(AskToReserve("room1"))  # returns at once
    prompter.ask_to_reserve(AskToReserve("room1"))  # still talking: ignored
    may_finish.set()
    prompter.wait()

    assert started == ["room1"]


def test_a_beep_comes_right_before_every_listening():
    # The beep tells people "speak now": answers started during the question were cut off.
    events: list[str] = []
    ear = FakeEar("Prenel de mal", "Evet")
    dialogue = ReservationDialogue(
        speak=lambda text: events.append(f"say:{text}"),
        listen=lambda: events.append("listen") or ear.listen(),
        transcribe=fake_transcribe,
        agent=FakeAgent({"Prenel de mal": AskAgain(), "Evet": Reserve(60)}),
        calendar=MockCalendar(),
        clock=lambda: T0,
        log=lambda _: None,
        beep=lambda: events.append("beep"),
    )
    dialogue.run("room1")

    assert events[:6] == [
        f"say:{QUESTION}", "beep", "listen",
        f"say:{SAY_AGAIN}", "beep", "listen",
    ]


def test_asking_again_ends_with_the_question_itself():
    # People answer as soon as they hear the question; nothing may follow it.
    assert SAY_AGAIN.endswith("rezerve edeyim mi?")


# --- The undo step: after booking, "say no if you did not mean it" ---
def test_booking_ends_with_the_undo_hint_and_listens_once_more():
    events: list[str] = []
    ear = FakeEar("Evet")
    dialogue = ReservationDialogue(
        speak=lambda text: events.append(f"say:{text}"),
        listen=lambda: events.append("listen") or ear.listen(),
        transcribe=fake_transcribe,
        agent=FakeAgent({"Evet": Reserve(60)}),
        calendar=MockCalendar(),
        clock=lambda: T0,
        log=lambda _: None,
        beep=lambda: events.append("beep"),
    )
    dialogue.run("room1")
    assert events[-3].endswith(SAY_UNDO_HINT)  # the confirmation ends with the hint
    assert events[-2:] == ["beep", "listen"]


def test_no_after_booking_cancels_it():
    trace = FakeTrace()
    dialogue, spoken, calendar = make_dialogue(
        FakeEar("Evet", "Hayır, istemiyorum"), {"Evet": Reserve(60)}, trace=trace
    )
    dialogue.run("room1")
    assert calendar.meetings_for("room1") == []
    assert spoken[-1] == SAY_CANCELLED
    assert trace.steps[-3:] == ["heard:Hayır, istemiyorum", "undo", "said"]


def test_the_objection_never_goes_to_the_llm():
    # The LLM only judged the first answer; "hayır" is matched by plain rules.
    dialogue, _, _ = make_dialogue(FakeEar("Evet", "Hayır"), {"Evet": Reserve(60)})
    dialogue.run("room1")
    assert dialogue._agent.heard == ["Evet"]


def test_silence_after_booking_keeps_it():
    dialogue, _, calendar = make_dialogue(FakeEar("Evet", None), {"Evet": Reserve(60)})
    dialogue.run("room1")
    assert len(calendar.meetings_for("room1")) == 1


def test_a_cough_or_other_words_after_booking_keep_it():
    for after in ["*öksürük*", "Teşekkürler", "Tamam, sorun yok"]:
        dialogue, _, calendar = make_dialogue(FakeEar("Evet", after), {"Evet": Reserve(60)})
        dialogue.run("room1")
        assert len(calendar.meetings_for("room1")) == 1, after


def test_a_shortened_booking_can_be_undone_too():
    calendar = MockCalendar()
    calendar.add_meeting(
        Meeting("next", "room1", "ahmet", T0 + timedelta(minutes=40), T0 + timedelta(hours=2))
    )
    dialogue, _, _ = make_dialogue(FakeEar("Evet", "Hayır"), {"Evet": Reserve(60)}, calendar)
    dialogue.run("room1")
    assert [m.meeting_id for m in calendar.meetings_for("room1")] == ["next"]


def test_failing_to_cancel_is_apologised_for():
    calendar = MockCalendar()
    calendar.cancel_meeting = lambda room_id, meeting_id: (_ for _ in ()).throw(
        ConnectionError("google down")
    )
    dialogue, spoken, _ = make_dialogue(FakeEar("Evet", "Hayır"), {"Evet": Reserve(60)}, calendar)
    dialogue.run("room1")
    assert spoken[-1] != SAY_CANCELLED  # never claim it was cancelled


def test_objections():
    for text in ["Hayır", "hayır istemiyorum", "İptal et", "Vazgeçtim", "Gerek yok",
                 "Rezerve etme", "İstemiyoruz", "HAYIR"]:
        assert is_objection(text), text
    for text in ["Teşekkürler", "Tamam", "Sorun yok", "Evet", "Harika", "Bayırda"]:
        assert not is_objection(text), text


# --- in whose name? ---
AYSE = Person("U1", "Ayşe Yılmaz", "ayse@example.com", None, None)


def dialogue_for(person, ear, decisions, trace=None):
    dialogue, spoken, calendar = make_dialogue(ear, decisions, BookingCalendar(), trace)
    dialogue._who = lambda: person
    return dialogue, spoken, calendar


class BookingCalendar(MockCalendar):
    def __init__(self):
        super().__init__()
        self.booked: list[tuple] = []

    def create_meeting(self, room_id, start, end, title, attendee=None):
        self.booked.append((title, attendee))
        return super().create_meeting(room_id, start, end, title, attendee)


def test_a_recognised_person_is_called_by_name_and_gets_the_booking():
    dialogue, spoken, calendar = dialogue_for(AYSE, FakeEar("Evet"), {"Evet": Reserve(60)})
    dialogue.run("room1")

    assert spoken[0].startswith("Ayşe, ")
    assert "Ayşe adına" in spoken[1]
    assert calendar.booked == [("Anlık rezervasyon: Ayşe Yılmaz", "ayse@example.com")]


def test_an_unknown_person_is_asked_for_a_name():
    ear = FakeEar("Evet", "Benim adım Mehmet.")
    dialogue, spoken, calendar = dialogue_for(None, ear, {"Evet": Reserve(60)})
    dialogue.run("room1")

    assert spoken[:2] == [QUESTION, SAY_ASK_NAME]
    # Only a title: anybody can say any name, so nobody is invited by voice.
    assert calendar.booked == [("Anlık rezervasyon: Mehmet", None)]


def test_without_a_name_the_room_is_still_booked():
    dialogue, _, calendar = dialogue_for(None, FakeEar("Evet"), {"Evet": Reserve(60)})
    dialogue.run("room1")
    assert calendar.booked == [("Anlık rezervasyon", None)]


def test_no_instead_of_a_name_books_nothing():
    ear = FakeEar("Evet", "Hayır, iptal et.")
    dialogue, _, calendar = dialogue_for(None, ear, {"Evet": Reserve(60)})
    dialogue.run("room1")
    assert calendar.booked == []


def test_nobody_is_asked_for_a_name_when_the_room_is_busy():
    ear = FakeEar("Evet", "Mehmet")
    dialogue, spoken, calendar = dialogue_for(None, ear, {"Evet": Reserve(60)})
    calendar.add_meeting(
        Meeting("m", "room1", "x", T0 + timedelta(minutes=5), T0 + timedelta(minutes=65))
    )
    dialogue.run("room1")
    assert SAY_ASK_NAME not in spoken and calendar.booked == []


def test_a_recognised_name_is_not_written_to_the_trace():
    # /verilerimi-sil only deletes the database, so names must not leak elsewhere.
    said = []
    trace = FakeTrace()
    trace.said = said.append
    dialogue, _, _ = dialogue_for(AYSE, FakeEar("Evet"), {"Evet": Reserve(60)}, trace)
    dialogue.run("room1")
    assert said and "Ayşe" not in " ".join(said)


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("Mehmet.", "Mehmet"),
        ("Benim adım Mehmet Kaya.", "Mehmet Kaya"),
        ("Ben Işıl", "Işıl"),
        ("ismim ayşe", "Ayşe"),
        ("Mehmet adına", "Mehmet"),
        ("Mehmet olsun.", "Mehmet"),
        ("Evet.", None),
        ("Tamam, olur", None),
        ("Yarım saat sonra toplantıya çıkıyoruz", None),
        ("123", None),
        ("", None),
    ],
)
def test_spoken_name(text, name):
    assert spoken_name(text) == name
