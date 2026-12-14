import numpy as np

from ghost_meeting.audio.listener import Listener
from ghost_meeting.audio.segmenter import SpeechSegmenter
from ghost_meeting.audio.vad import CHUNK_SAMPLES

SPEECH, SILENCE = 1.0, 0.0
PER_SECOND = 31  # chunks in one second, rounded down


def chunk(value: float) -> np.ndarray:
    return np.full(CHUNK_SAMPLES, value, dtype=np.float32)


class FakeMicrophone:
    """Hands out prepared chunks; remembers whether the listener closed it."""

    def __init__(self, values: list[float]):
        self.values = values
        self.closed = False
        self.opened = 0

    def __call__(self):
        self.opened += 1
        try:
            for v in self.values:
                yield chunk(v)
        finally:
            self.closed = True


class FakeVad:
    """Our fake chunks carry their own 'probability' as their sample value."""

    def __init__(self):
        self.resets = 0

    def __call__(self, c: np.ndarray) -> float:
        return float(c[0])

    def reset(self) -> None:
        self.resets += 1


def make_listener(mic: FakeMicrophone, vad: FakeVad | None = None) -> Listener:
    return Listener(
        mic,
        vad or FakeVad(),
        make_segmenter=lambda: SpeechSegmenter(
            min_speech_chunks=3, min_silence_chunks=4, pre_roll_chunks=0
        ),
    )


def test_returns_the_answer_once_the_speaker_stops():
    mic = FakeMicrophone([SILENCE] * 10 + [SPEECH] * 5 + [SILENCE] * 4 + [SPEECH] * 100)
    audio = make_listener(mic).listen(timeout_seconds=5)
    assert audio is not None
    assert len(audio) == 9 * CHUNK_SAMPLES  # 5 speech + 4 silence, nothing after
    assert mic.closed  # the microphone is not left running


def test_gives_up_when_nobody_answers():
    mic = FakeMicrophone([SILENCE] * PER_SECOND * 10)
    assert make_listener(mic).listen(timeout_seconds=2) is None
    assert mic.closed


def test_does_not_give_up_while_someone_is_talking():
    # Speech starts before the 1 s timeout and goes on well past it.
    values = [SILENCE] * 20 + [SPEECH] * PER_SECOND * 3 + [SILENCE] * 4
    audio = make_listener(FakeMicrophone(values)).listen(timeout_seconds=1)
    assert audio is not None


def test_endless_talking_is_cut_off():
    mic = FakeMicrophone([SPEECH] * PER_SECOND * 30)
    assert make_listener(mic).listen(timeout_seconds=1, max_seconds=5) is None
    assert mic.closed


def test_every_listen_starts_with_a_fresh_vad_memory():
    vad = FakeVad()
    listener = make_listener(FakeMicrophone([SILENCE] * 40), vad)
    listener.listen(timeout_seconds=1)
    listener.listen(timeout_seconds=1)
    assert vad.resets == 2


def test_stream_ending_early_gives_none():
    assert make_listener(FakeMicrophone([SILENCE] * 5)).listen(timeout_seconds=5) is None
