import io

import numpy as np

from ghost_meeting.audio.microphone import read_chunks


def pcm16(values: list[int]) -> bytes:
    return np.array(values, dtype="<i2").tobytes()


def test_splits_the_stream_into_float_chunks_in_minus_one_to_one():
    stream = io.BytesIO(pcm16([0, 16384, -32768, 32767]))
    chunks = list(read_chunks(stream, chunk_samples=2))

    assert len(chunks) == 2
    assert chunks[0].dtype == np.float32
    assert chunks[0].tolist() == [0.0, 0.5]
    assert chunks[1].tolist()[0] == -1.0
    assert chunks[1].tolist()[1] < 1.0


def test_incomplete_last_chunk_is_dropped():
    stream = io.BytesIO(pcm16([1, 2, 3, 4, 5]))
    chunks = list(read_chunks(stream, chunk_samples=2))
    assert len(chunks) == 2


class TrickleStream:
    """A pipe can hand over fewer bytes than asked for; this one gives 3 at a time."""

    def __init__(self, data: bytes):
        self._data = data

    def read(self, n: int) -> bytes:
        piece, self._data = self._data[: min(n, 3)], self._data[min(n, 3) :]
        return piece


def test_short_reads_from_a_pipe_are_put_back_together():
    stream = TrickleStream(pcm16([100, 200, 300, 400]))
    chunks = list(read_chunks(stream, chunk_samples=2))

    assert len(chunks) == 2
    assert chunks[1].tolist() == [300 / 32768, 400 / 32768]
