"""The spoken reservation dialogue (scenario 2), from question to calendar.

    recognised face -> name in the question and on the booking
    speak question -> beep -> listen -> speech to text -> LLM decides -> book -> confirm
    -> beep -> listen once more: "hayır" cancels the booking (the undo step)

Every step is passed in as a plain function or object, so tests can run the
whole conversation with fakes in microseconds, and the real pieces
(Piper, microphone, Whisper, Ollama, Google Calendar) are plugged in by
run_room.py.
"""

import re
import threading
import time
from collections.abc import Callable
from datetime import datetime, timedelta

from ghost_meeting.adapters.people_store import Person
from ghost_meeting.agent.reservation import QUESTION, AskAgain, Decision, Decline, Reserve
from ghost_meeting.audio.stt import Transcript, turkish_lower
from ghost_meeting.core.actions import AskToReserve
from ghost_meeting.core.ports import CalendarProvider, Meeting
from ghost_meeting.trace import NullTrace

MAX_ATTEMPTS = 2  # the question plus one "didn't get that"
MIN_BOOKING = timedelta(minutes=15)  # shorter than this is not worth booking
TITLE = "Anlık rezervasyon"

# Ends with the question itself: people answer as soon as they hear it, and in
# the live test an extra "Evet ya da hayır diyebilirsiniz." cut their answers off.
SAY_AGAIN = "Anlayamadım. Odayı rezerve edeyim mi?"
SAY_GIVE_UP = "Anlayamadım, odayı şimdilik rezerve etmiyorum."
SAY_ASK_NAME = "Kimin adına rezerve edeyim? Adınızı söyleyin."
SAY_DECLINED = "Tamam, iyi çalışmalar."
SAY_SORRY = "Üzgünüm, şu an rezervasyon yapamıyorum."
# The undo step: the LLM can still book by mistake (side talk with a "yes" in it,
# a misheard word), so every booking ends with a chance to take it back.
# Two words on purpose: people repeat the words they are given, and a short
# "Hayır." alone was lost when quiet (Piper test: 0/3), "Hayır, iptal et." never (9/9).
SAY_UNDO_HINT = "İstemiyorsanız, hayır iptal et deyin."
SAY_CANCELLED = "Tamam, rezervasyonu iptal ettim."
SAY_CANCEL_FAILED = "Üzgünüm, rezervasyonu iptal edemedim."

# Plain rules, not the LLM: we asked for one word ("hayır"), so matching it is
# enough, takes no time and cannot be talked into anything. Whole words only:
# "bayırda" is not "hayır".
_OBJECTION = re.compile(
    r"\b(hayır|iptal|istemiyorum|istemiyoruz|istemem|vazgeç\w*|gerek yok|rezerve etme)\b"
)


def is_objection(text: str) -> bool:
    return _OBJECTION.search(turkish_lower(text)) is not None


# What people put around their name ("Benim adım Ayşe", "Ayşe adına").
_NAME_INTRO = re.compile(r"^(benim adım|benim ismim|adım|ismim|benim|ben)\s+", re.IGNORECASE)
_NAME_ENDING = re.compile(r"\s+(adına|için|olsun|ben)$", re.IGNORECASE)
_NOT_A_NAME = {"evet", "tamam", "olur", "tabii", "benim", "bilmiyorum", "teşekkürler"}
_MAX_NAME_WORDS = 3


def spoken_name(text: str) -> str | None:
    """The name in a short answer, None if it does not look like one."""
    name = text.strip(" .,!?")
    name = _NAME_ENDING.sub("", _NAME_INTRO.sub("", name)).strip(" .,!?")
    words = name.split()
    if not 0 < len(words) <= _MAX_NAME_WORDS or not all(w.isalpha() for w in words):
        return None
    if any(turkish_lower(word) in _NOT_A_NAME for word in words):
        return None
    return " ".join({"i": "İ"}.get(w[0], w[0].upper()) + w[1:] for w in words)


def _personal(question: str, first_name: str) -> str:
    return f"{first_name}, {question[0].lower()}{question[1:]}"


def _clock(t: datetime) -> str:
    """A time the way Piper reads it well: "15" for 15:00, "9:30" for 09:30."""
    return f"{t.hour}" if t.minute == 0 else f"{t.hour}:{t.minute:02d}"


def _say_booked(end: datetime, name: str | None) -> str:
    owner = f"{name} adına" if name else "sizin için"
    return f"Tamam, oda {owner} ayrıldı. Bitiş saati {_clock(end)}."


def _say_shortened(end: datetime) -> str:
    return (
        "Sonrasında başka bir toplantı olduğu için oda daha kısa süreliğine ayrıldı. "
        f"Bitiş saati {_clock(end)}."
    )


def _say_busy(next_start: datetime) -> str:
    return (
        f"Maalesef saat {_clock(next_start)} itibarıyla odada başka bir toplantı var, "
        "şu an ayıramıyorum."
    )


class ReservationDialogue:
    def __init__(
        self,
        speak: Callable[[str], None],
        listen: Callable[[], object | None],
        transcribe: Callable[[object], Transcript],
        agent,
        calendar: CalendarProvider,
        clock: Callable[[], datetime] = datetime.now,
        log: Callable[[str], None] = print,
        start_trace: Callable[[str], object] = lambda room_id: NullTrace(),
        beep: Callable[[], None] = lambda: None,
        who: Callable[[], Person | None] | None = None,
    ) -> None:
        """`speak` must block until the sentence is over, otherwise the
        microphone would hear our own voice as the answer. `beep` (blocking too)
        plays right before every listening: the "speak now" signal.
        `agent` needs decide_with_reply (ReservationAgent); `start_trace` opens
        a new flight-recorder file per conversation (TraceRecorder.start).
        `who` is the recognised person in the room; None as a function: there is
        no face recognition, so nobody is asked for a name either."""
        self._speak = speak
        self._listen = listen
        self._transcribe = transcribe
        self._agent = agent
        self._calendar = calendar
        self._clock = clock
        self._log = log
        self._start_trace = start_trace
        self._beep = beep
        self._who = who
        self._person: Person | None = None
        self._trace = NullTrace()

    def run(self, room_id: str) -> None:
        self._trace = self._start_trace(room_id)
        if self._trace.folder is not None:
            self._log(f"[dialogue] recording to {self._trace.folder}")
        self._person = self._who() if self._who is not None else None
        if self._person is None:
            self._say(QUESTION)
        else:
            self._trace.note("recognised")
            self._say(_personal(QUESTION, self._first_name()))
        for attempt in range(1, MAX_ATTEMPTS + 1):
            self._beep()
            audio = self._listen()
            if audio is None:
                self._log("[dialogue] no answer, giving up")
                self._trace.note("no_answer", attempt=attempt)
                return

            started = time.perf_counter()
            transcript = self._transcribe(audio)
            self._trace.heard(attempt, audio, transcript, time.perf_counter() - started)
            self._log(f"[dialogue] heard: {transcript.text!r}")

            decision = self._understand(attempt, transcript.text)
            if decision is None:  # the LLM failed; already apologised
                return
            self._log(f"[dialogue] decision: {decision}")

            if isinstance(decision, Reserve):
                meeting = self._book(room_id, decision.minutes)
                if meeting is not None:
                    self._offer_undo(room_id, meeting)
                return
            if isinstance(decision, Decline):
                self._say(SAY_DECLINED)
                return
            self._say(SAY_AGAIN if attempt < MAX_ATTEMPTS else SAY_GIVE_UP)

    def _understand(self, attempt: int, text: str | None) -> Decision | None:
        # None = Whisper found no real speech (a cough): no need to ask the LLM.
        if text is None:
            return AskAgain()
        started = time.perf_counter()
        try:
            decision, reply = self._agent.decide_with_reply(text)
        except Exception as error:  # Ollama not running, timeout, ...
            self._log(f"[dialogue] LLM failed: {error!r}")
            self._trace.note("error", where="llm", error=repr(error))
            self._say(SAY_SORRY)
            return None
        self._trace.llm(attempt, reply, decision, time.perf_counter() - started)
        return decision

    def _first_name(self) -> str | None:
        return self._person.name.split()[0] if self._person is not None else None

    def _say(self, text: str) -> None:
        # The trace stays on disk when somebody deletes their data, so it
        # must not contain the name that came from their registration.
        name = self._first_name()
        self._trace.said(text.replace(name, "<ad>") if name else text)
        self._speak(text)

    def _ask_name(self) -> tuple[bool, str | None]:
        """(go on with the booking?, the name if one was understood)"""
        self._say(SAY_ASK_NAME)
        self._beep()
        audio = self._listen()
        if audio is None:
            return True, None
        started = time.perf_counter()
        transcript = self._transcribe(audio)
        self._trace.heard("name", audio, transcript, time.perf_counter() - started)
        text = transcript.text or ""
        if is_objection(text):
            return False, None
        return True, spoken_name(text)

    def _offer_undo(self, room_id: str, meeting: Meeting) -> None:
        """The booking was just confirmed, ending with SAY_UNDO_HINT."""
        self._beep()
        audio = self._listen()
        text = None
        if audio is not None:
            started = time.perf_counter()
            transcript = self._transcribe(audio)
            self._trace.heard("undo", audio, transcript, time.perf_counter() - started)
            text = transcript.text
        if text is None or not is_objection(text):
            self._trace.note("undo", result="kept")
            return
        try:
            self._calendar.cancel_meeting(room_id, meeting.meeting_id)
        except Exception as error:  # Google unreachable, ...
            self._log(f"[dialogue] cancel failed: {error!r}")
            self._trace.note("error", where="cancel", error=repr(error))
            self._say(SAY_CANCEL_FAILED)
            return
        self._log("[dialogue] booking cancelled on request")
        self._trace.note("undo", result="cancelled", meeting_id=meeting.meeting_id)
        self._say(SAY_CANCELLED)

    def _book(self, room_id: str, minutes: int) -> Meeting | None:
        """Books and confirms out loud; the meeting, or None if nothing was booked."""
        start = self._clock().replace(second=0, microsecond=0)
        end = start + timedelta(minutes=minutes)
        try:
            next_start = _first_conflict(self._calendar.meetings_for(room_id), start, end)
            if next_start is not None and next_start - start < MIN_BOOKING:
                self._trace.note("calendar", result="busy", next_meeting=f"{next_start:%H:%M}")
                self._say(_say_busy(next_start))
                return None
            shortened = next_start is not None
            if shortened:
                end = next_start
            name, attendee = self._first_name(), None
            title = TITLE
            if self._person is not None:
                title, attendee = f"{TITLE}: {self._person.name}", self._person.email
            elif self._who is not None:
                go_on, name = self._ask_name()
                if not go_on:
                    self._say(SAY_DECLINED)
                    return None
                if name:
                    title = f"{TITLE}: {name}"
            meeting = self._calendar.create_meeting(room_id, start, end, title, attendee)
        except Exception as error:  # Google unreachable, token expired, ...
            self._log(f"[dialogue] calendar failed: {error!r}")
            self._trace.note("error", where="calendar", error=repr(error))
            self._say(SAY_SORRY)
            return None
        self._log(f"[dialogue] booked {start:%H:%M}-{end:%H:%M}")
        self._trace.note(
            "calendar",
            result="booked",
            meeting_id=meeting.meeting_id,
            start=f"{start:%H:%M}",
            end=f"{end:%H:%M}",
            shortened=shortened,
        )
        confirmation = _say_shortened(end) if shortened else _say_booked(end, name)
        self._say(f"{confirmation} {SAY_UNDO_HINT}")
        return meeting


def _first_conflict(meetings: list[Meeting], start: datetime, end: datetime) -> datetime | None:
    """When the first meeting that overlaps [start, end) begins, if any."""
    overlapping = [m.start for m in meetings if m.start < end and m.end > start]
    return min(overlapping, default=None)


class DialoguePrompter:
    """The Prompter port for the voice dialogue.

    A conversation takes many seconds; it runs on its own thread so the camera
    loop keeps going. If a conversation is still going on, a new request is
    ignored instead of starting a second one over it.
    """

    def __init__(self, run_dialogue: Callable[[str], None]) -> None:
        self._run_dialogue = run_dialogue
        self._busy = threading.Lock()
        self._thread: threading.Thread | None = None

    def ask_to_reserve(self, action: AskToReserve) -> None:
        if not self._busy.acquire(blocking=False):
            return
        self._thread = threading.Thread(
            target=self._run_and_release, args=(action.room_id,), daemon=True
        )
        self._thread.start()

    def _run_and_release(self, room_id: str) -> None:
        try:
            self._run_dialogue(room_id)
        finally:
            self._busy.release()

    def wait(self, timeout: float | None = None) -> None:
        """For tests and clean shutdown: block until the current dialogue ends."""
        if self._thread is not None:
            self._thread.join(timeout)
