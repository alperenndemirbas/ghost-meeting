from dataclasses import dataclass

import numpy as np

from ghost_meeting.audio.stt import Transcriber


@dataclass
class FakeSegment:
    text: str
    no_speech_prob: float


class FakeWhisper:
    """Stands in for faster_whisper.WhisperModel: returns prepared segments
    and remembers how it was called."""

    def __init__(self, segments: list[FakeSegment]):
        self.segments = segments
        self.calls: list[dict] = []

    def transcribe(self, audio, **options):
        self.calls.append({"audio": audio, **options})
        return iter(self.segments), None  # real one returns (generator, info)


AUDIO = np.zeros(16_000, dtype=np.float32)


def test_returns_the_text_of_all_segments_joined():
    model = FakeWhisper([FakeSegment(" Evet,", 0.01), FakeSegment(" ayıralım. ", 0.02)])
    assert Transcriber(model)(AUDIO) == "Evet, ayıralım."


def test_asks_for_turkish_and_passes_the_audio_through():
    model = FakeWhisper([FakeSegment("Evet.", 0.01)])
    Transcriber(model)(AUDIO)

    assert model.calls[0]["language"] == "tr"
    assert model.calls[0]["audio"] is AUDIO


def test_a_cough_is_dropped():
    # Whisper invents text for non-speech; the no-speech probability gives it away.
    model = FakeWhisper([FakeSegment("Çıksın!", 0.50)])
    assert Transcriber(model)(AUDIO) is None


def test_only_the_doubtful_segment_is_dropped():
    model = FakeWhisper([FakeSegment("Hı hı.", 0.55), FakeSegment("Evet.", 0.05)])
    assert Transcriber(model)(AUDIO) == "Evet."


def test_empty_text_gives_none():
    model = FakeWhisper([FakeSegment("   ", 0.01)])
    assert Transcriber(model)(AUDIO) is None


def test_no_segments_gives_none():
    assert Transcriber(FakeWhisper([]))(AUDIO) is None


def test_threshold_can_be_tuned():
    model = FakeWhisper([FakeSegment("Tamam.", 0.45)])
    assert Transcriber(model, max_no_speech_prob=0.5)(AUDIO) == "Tamam."
