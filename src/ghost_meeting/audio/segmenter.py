from collections import deque

import numpy as np


class SpeechSegmenter:
    """Turns per-chunk speech probabilities into whole utterances.

    Feed it one audio chunk at a time together with the VAD's speech
    probability for that chunk. It returns None while listening and the
    complete utterance (one concatenated array) once the speaker has stopped.

    Same idea as OccupancyTracker: a change only counts once it has held.
    Speech must last `min_speech_chunks` in a row to start an utterance
    (a cough does not), and silence must last `min_silence_chunks` in a row
    to end it (a breath mid-sentence does not). The last `pre_roll_chunks`
    before the start are kept, because the start is only confirmed after the
    word has already begun.

    Defaults assume 512-sample chunks at 16 kHz (32 ms each): ~250 ms of
    speech to start, ~1 s of silence to end, ~320 ms of pre-roll.
    """

    def __init__(
        self,
        threshold: float = 0.5,
        min_speech_chunks: int = 8,
        min_silence_chunks: int = 31,
        pre_roll_chunks: int = 10,
    ):
        self._threshold = threshold
        self._min_speech = min_speech_chunks
        self._min_silence = min_silence_chunks
        # While silent we only need the current speech run plus the pre-roll.
        self._recent: deque[np.ndarray] = deque(
            maxlen=pre_roll_chunks + min_speech_chunks
        )
        self._utterance: list[np.ndarray] = []
        self._speaking = False
        self._run = 0  # chunks in a row that disagree with the current state

    @property
    def is_speaking(self) -> bool:
        """True from the confirmed start of an utterance until it is released."""
        return self._speaking

    def feed(self, prob: float, chunk: np.ndarray) -> np.ndarray | None:
        is_speech = prob >= self._threshold
        if self._speaking:
            return self._while_speaking(is_speech, chunk)
        self._while_silent(is_speech, chunk)
        return None

    def _while_silent(self, is_speech: bool, chunk: np.ndarray) -> None:
        self._recent.append(chunk)
        self._run = self._run + 1 if is_speech else 0
        if self._run >= self._min_speech:
            self._speaking = True
            self._utterance = list(self._recent)
            self._run = 0

    def _while_speaking(self, is_speech: bool, chunk: np.ndarray) -> np.ndarray | None:
        self._utterance.append(chunk)
        self._run = 0 if is_speech else self._run + 1
        if self._run < self._min_silence:
            return None

        segment = np.concatenate(self._utterance)
        self._speaking = False
        self._utterance = []
        self._recent.clear()
        self._run = 0
        return segment
