"""The flight recorder of the voice dialogue.

Every conversation gets a folder like data/dialogues/20261213_140512/ with:
  answer_1.wav, answer_2.wav  what the microphone + VAD caught (listen to it)
  trace.json                  every step: what Whisper wrote and how sure it was,
                              what the LLM answered (its JSON), what we decided,
                              what happened in the calendar, what was said back

When a conversation goes wrong, read it in order: is the WAV right (VAD)?
Is the text right (STT)? Is the LLM's decision right (LLM)?
It never changes what the dialogue does; it only writes things down.
"""

import json
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np

from ghost_meeting.agent.llm import LlmReply
from ghost_meeting.audio.stt import Transcript
from ghost_meeting.audio.vad import SAMPLE_RATE
from ghost_meeting.audio.wavfile import write_wav


class DialogueTrace:
    def __init__(self, folder: Path, room_id: str, clock: Callable[[], datetime]) -> None:
        self.folder = folder
        self._clock = clock
        self._started = clock()
        self._record = {"room": room_id, "started": self._started.isoformat(), "steps": []}
        self._save()

    def said(self, text: str) -> None:
        self.note("said", text=text)

    def heard(self, attempt: int, audio: np.ndarray, transcript: Transcript, took: float) -> None:
        wav_name = f"answer_{attempt}.wav"
        write_wav(self.folder / wav_name, audio)
        self.note(
            "heard",
            attempt=attempt,
            wav=wav_name,
            audio_seconds=round(len(audio) / SAMPLE_RATE, 2),
            text=transcript.text,
            segments=[_rounded(asdict(s)) for s in transcript.segments],
            took=round(took, 2),
        )

    def llm(self, attempt: int, reply: LlmReply, decision: object, took: float) -> None:
        details = {}
        if reply.timings:
            details["ollama"] = reply.timings  # load vs prompt vs generate: why it was slow
        self.note(
            "llm",
            attempt=attempt,
            data=reply.data,
            text=reply.text,
            decision=repr(decision),
            took=round(took, 2),
            **details,
        )

    def note(self, step: str, **details) -> None:
        """Any other step: no_answer, error, calendar, ..."""
        at = (self._clock() - self._started).total_seconds()
        self._record["steps"].append({"step": step, "at": round(at, 2), **details})
        self._save()  # after every step, so a crash still leaves a readable file

    def _save(self) -> None:
        text = json.dumps(self._record, ensure_ascii=False, indent=2)  # keep "ı", "ş" readable
        (self.folder / "trace.json").write_text(text, encoding="utf-8")


def _rounded(values: dict) -> dict:
    """0.062164306640625 -> 0.062: easier to read, nothing lost that matters."""
    return {k: round(v, 3) if isinstance(v, float) else v for k, v in values.items()}


class NullTrace:
    """Records nothing; used when tracing is off (and in tests that don't care)."""

    folder = None

    def said(self, text: str) -> None: ...

    def heard(self, attempt, audio, transcript, took) -> None: ...

    def llm(self, attempt, reply, decision, took) -> None: ...

    def note(self, step: str, **details) -> None: ...


class TraceRecorder:
    def __init__(self, base_dir: Path, clock: Callable[[], datetime] = datetime.now) -> None:
        self._base_dir = Path(base_dir)
        self._clock = clock

    def start(self, room_id: str) -> DialogueTrace:
        name = f"{self._clock():%Y%m%d_%H%M%S}"
        folder, n = self._base_dir / name, 1
        while folder.exists():  # two dialogues in the same second
            n += 1
            folder = self._base_dir / f"{name}_{n}"
        folder.mkdir(parents=True)
        return DialogueTrace(folder, room_id, self._clock)
