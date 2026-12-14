"""Waits for one spoken answer: opens the microphone, returns the utterance.

Ties the pieces together: microphone chunks -> VAD -> SpeechSegmenter.
Gives up if nobody starts talking in time, and cuts off endless audio
(a TV in the background, someone on the phone).
"""

from collections.abc import Callable, Iterator
from contextlib import closing

import numpy as np

from ghost_meeting.audio.segmenter import SpeechSegmenter
from ghost_meeting.audio.vad import CHUNK_SAMPLES, SAMPLE_RATE

CHUNKS_PER_SECOND = SAMPLE_RATE / CHUNK_SAMPLES  # 31.25


class Listener:
    def __init__(
        self,
        open_microphone: Callable[[], Iterator[np.ndarray]],
        vad,
        make_segmenter: Callable[[], SpeechSegmenter] = SpeechSegmenter,
    ) -> None:
        """`open_microphone` starts a fresh chunk stream (microphone_chunks in
        real use); `vad` is a SileroVad or anything callable with reset()."""
        self._open_microphone = open_microphone
        self._vad = vad
        self._make_segmenter = make_segmenter

    def listen(self, timeout_seconds: float = 8, max_seconds: float = 15) -> np.ndarray | None:
        """Blocks until one utterance is complete. None if nobody started talking
        within `timeout_seconds`, or if it all took longer than `max_seconds`."""
        self._vad.reset()  # the last answer must not colour this one
        segmenter = self._make_segmenter()
        timeout_chunks = timeout_seconds * CHUNKS_PER_SECOND
        max_chunks = max_seconds * CHUNKS_PER_SECOND

        # closing(): the microphone (parec) is stopped as soon as we return.
        with closing(self._open_microphone()) as chunks:
            for count, chunk in enumerate(chunks, start=1):
                utterance = segmenter.feed(self._vad(chunk), chunk)
                if utterance is not None:
                    return utterance
                if not segmenter.is_speaking and count >= timeout_chunks:
                    return None
                if count >= max_chunks:
                    return None
        return None
