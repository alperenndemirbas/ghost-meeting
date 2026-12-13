from pathlib import Path

import numpy as np
import pytest

from ghost_meeting.audio.vad import CHUNK_SAMPLES, CONTEXT_SAMPLES, SileroVad

MODEL_PATH = Path("models/silero_vad.onnx")


class FakeSession:
    """Stands in for onnxruntime.InferenceSession: records every call and
    returns a fixed probability plus a recognisable new state."""

    def __init__(self, prob: float = 0.7):
        self.prob = prob
        self.calls: list[dict] = []

    def run(self, output_names, inputs):
        self.calls.append({k: np.copy(v) for k, v in inputs.items()})
        new_state = np.full((2, 1, 128), len(self.calls), dtype=np.float32)
        return [np.array([[self.prob]], dtype=np.float32), new_state]


def chunk(value: float) -> np.ndarray:
    return np.full(CHUNK_SAMPLES, value, dtype=np.float32)


def test_returns_the_models_probability_as_float():
    vad = SileroVad(FakeSession(prob=0.7))
    prob = vad(chunk(0.0))
    assert isinstance(prob, float)
    assert prob == pytest.approx(0.7)


def test_state_from_one_call_is_fed_into_the_next():
    session = FakeSession()
    vad = SileroVad(session)

    vad(chunk(0.0))
    vad(chunk(0.0))

    assert np.all(session.calls[0]["state"] == 0)  # fresh notebook
    assert np.all(session.calls[1]["state"] == 1)  # what call 1 returned


def test_tail_of_previous_chunk_is_prepended_as_context():
    session = FakeSession()
    vad = SileroVad(session)

    vad(chunk(1.0))
    vad(chunk(2.0))

    first, second = session.calls[0]["input"], session.calls[1]["input"]
    assert first.shape == (1, CONTEXT_SAMPLES + CHUNK_SAMPLES)
    assert np.all(first[0, :CONTEXT_SAMPLES] == 0)  # nothing came before
    assert np.all(second[0, :CONTEXT_SAMPLES] == 1.0)  # tail of chunk 1
    assert np.all(second[0, CONTEXT_SAMPLES:] == 2.0)


def test_reset_forgets_state_and_context():
    session = FakeSession()
    vad = SileroVad(session)

    vad(chunk(1.0))
    vad.reset()
    vad(chunk(2.0))

    after_reset = session.calls[1]
    assert np.all(after_reset["state"] == 0)
    assert np.all(after_reset["input"][0, :CONTEXT_SAMPLES] == 0)


def test_rejects_a_chunk_of_the_wrong_size():
    vad = SileroVad(FakeSession())
    with pytest.raises(ValueError):
        vad(np.zeros(100, dtype=np.float32))


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="silero_vad.onnx not downloaded")
def test_real_model_says_silence_is_not_speech():
    vad = SileroVad.load(MODEL_PATH)
    probs = [vad(chunk(0.0)) for _ in range(10)]
    assert max(probs) < 0.5
