"""Turns one finished utterance into text with Whisper (faster-whisper).

Knows nothing about microphones or VAD: audio in, text (or None) out.
"""

from dataclasses import dataclass

import numpy as np

MODEL = "large-v3-turbo"

# Measured with large-v3-turbo: real speech scored avg_logprob -0.06 to -0.63 in
# tests, but a real, quiet live "Olabilir." scored -0.92; made-up text from coughs
# and mumbling scored -0.84 to -1.69, so the two overlap. Dropping real speech
# means asking again (common with short answers); keeping made-up text (e.g. a
# cough as "Teşekkürler.", -0.93) at worst makes the LLM decline (a missed
# booking, never a wrong one), so the line favours keeping speech.
DEFAULT_MIN_AVG_LOGPROB = -1.0

# Lines Whisper learned from YouTube subtitles and writes from pure noise,
# often very confidently (avg_logprob -0.1): the threshold cannot catch them.
# Unlike small, turbo's no_speech_prob is always 0.0, so it cannot help here.
KNOWN_MADE_UP_LINES = (
    "altyazı",
    "izlediğiniz için teşekkür",
    "abone ol",
    "bir sonraki videoda",
    "beğenmeyi unutmayın",
)

# Note: Whisper's `initial_prompt` (hinting the expected words) was tried and
# rejected: it made Whisper invent "Evet..." and "Yarım saat..." from silence
# and garbled audio, which could book the room by mistake.


@dataclass(frozen=True)
class SegmentScore:
    """One piece of Whisper's output with the hints we judged it by."""

    text: str
    no_speech_prob: float
    avg_logprob: float
    kept: bool


@dataclass(frozen=True)
class Transcript:
    text: str | None  # None: nothing worth keeping
    segments: list[SegmentScore]


class Transcriber:
    """Call it with a 16 kHz mono float32 utterance; get the text back,
    or None when there was nothing worth keeping.

    Whisper always writes *something*, even for a cough ("Teşekkürler.").
    A segment is dropped as made up when Whisper is unsure of its own words
    (avg_logprob, closer to 0 = surer) or when it is one of Whisper's known
    made-up lines ("Altyazı M.K."), however sure it is.
    """

    def __init__(
        self,
        model,
        min_avg_logprob: float = DEFAULT_MIN_AVG_LOGPROB,
    ) -> None:
        self._model = model
        self._min_avg_logprob = min_avg_logprob

    @classmethod
    def load(cls, model_size: str = MODEL, device: str = "cuda") -> "Transcriber":
        """Downloads the model into ~/.cache/huggingface/ on first use (1.6 GB).

        int8 keeps turbo at ~800 MB of GPU memory, leaving room for the LLM.
        Chosen over "small" after the live test: small heard "saatlik ayır" as
        "saatlik hayır"; turbo got every live answer right and is even faster.
        """
        from faster_whisper import WhisperModel  # slow import, only when really needed

        return cls(WhisperModel(model_size, device=device, compute_type="int8"))

    def warm_up(self) -> None:
        """Transcribes one second of silence: the first call prepares the GPU code
        and takes seconds (measured 2-6 s), so it happens at start-up, not mid-dialogue."""
        self.transcribe(np.zeros(16_000, dtype=np.float32))

    def __call__(self, audio: np.ndarray) -> str | None:
        return self.transcribe(audio).text

    def transcribe(self, audio: np.ndarray) -> Transcript:
        """Like calling it, but also returns every segment's scores (for the trace)."""
        segments, _ = self._model.transcribe(audio, language="tr", beam_size=5)
        # `segments` is lazy: the actual transcription runs while we loop over it.
        scores = [
            SegmentScore(s.text.strip(), s.no_speech_prob, s.avg_logprob, not self._made_up(s))
            for s in segments
        ]
        text = " ".join(s.text for s in scores if s.kept and s.text)
        return Transcript(text or None, scores)

    def _made_up(self, segment) -> bool:
        if segment.avg_logprob < self._min_avg_logprob:
            return True
        text = turkish_lower(segment.text)
        return any(line in text for line in KNOWN_MADE_UP_LINES)


def turkish_lower(text: str) -> str:
    # Python's lower() turns "İ" into "i" + a combining dot and "I" into "i";
    # in Turkish they are "i" and "ı".
    return text.replace("İ", "i").replace("I", "ı").lower()
