"""Voice side of the room dialogue: speaks the reservation question out loud."""

import subprocess
import tempfile
import threading
import wave
from collections.abc import Callable
from pathlib import Path

import numpy as np
from piper import PiperVoice

from ghost_meeting.agent.reservation import QUESTION  # one wording for TTS and LLM
from ghost_meeting.audio.wavfile import write_wav
from ghost_meeting.core.actions import AskToReserve


class VoicePrompter:
    """Says the question through `speak`, whatever engine that wraps (Piper, ...)."""

    def __init__(self, speak: Callable[[str], None]) -> None:
        self._speak = speak

    def ask_to_reserve(self, action: AskToReserve) -> None:
        self._speak(QUESTION)


def piper_speaker(model_path: Path) -> Callable[[str], None]:
    """Load the Piper model once; the returned function says a text out loud.

    Not unit-tested: it needs the real model and a speaker, so it is checked by ear
    (scripts/speak_text.py, run_room.py --voice).
    """
    voice = PiperVoice.load(model_path)  # slow, so done once, not on every sentence

    def speak(text: str) -> None:
        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            with wave.open(tmp.name, "wb") as wav_file:
                voice.synthesize_wav(text, wav_file)
            # paplay plays through WSLg's PulseAudio; it blocks until the sound ends
            subprocess.run(["paplay", tmp.name], check=True)

    return speak


def beeper(frequency: float = 880, seconds: float = 0.15) -> Callable[[], None]:
    """A short tone that tells people "speak now", like a voice assistant does.

    The tone is made once (a sine wave with soft edges, so it does not click)
    and saved to a temporary file; the returned function plays it and blocks.
    Checked by ear, not unit-tested, like piper_speaker.
    """
    rate = 22050
    t = np.arange(int(rate * seconds)) / rate
    edges = np.minimum(1, np.minimum(t, seconds - t) / 0.01)  # 10 ms fade in/out
    tone = (0.3 * np.sin(2 * np.pi * frequency * t) * edges).astype(np.float32)
    path = Path(tempfile.gettempdir()) / "ghost_meeting_beep.wav"
    write_wav(path, tone, sample_rate=rate)

    def beep() -> None:
        subprocess.run(["paplay", str(path)], check=True)

    return beep


def speak_in_background(speak: Callable[[str], None]) -> Callable[[str], None]:
    """Wrap `speak` so it runs on its own thread and returns at once.

    Speaking takes seconds; without this the camera loop would freeze meanwhile.
    """

    def speak_async(text: str) -> None:
        threading.Thread(target=speak, args=(text,), daemon=True).start()

    return speak_async
