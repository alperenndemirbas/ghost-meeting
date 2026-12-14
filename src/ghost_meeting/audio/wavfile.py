"""Saving audio as a WAV file that any player (paplay, VLC) can open."""

import wave
from pathlib import Path

import numpy as np

from ghost_meeting.audio.vad import SAMPLE_RATE


def write_wav(path: Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    """`audio` is float32 in -1..1, mono; it is stored as 16-bit PCM."""
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())
