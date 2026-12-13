"""Turns one finished utterance into text with Whisper (faster-whisper).

Knows nothing about microphones or VAD: audio in, text (or None) out.
"""

import numpy as np

# Measured on our recordings: clear speech scored 0.01-0.17, coughs and
# "hı hı" scored 0.45-0.53. 0.4 sits in the gap; tune it if that changes.
DEFAULT_MAX_NO_SPEECH_PROB = 0.4


class Transcriber:
    """Call it with a 16 kHz mono float32 utterance; get the text back,
    or None when there was nothing worth keeping.

    Whisper always writes *something*, even for a cough ("Çıksın!"). Each
    segment comes with Whisper's own guess that it held no speech at all;
    segments above `max_no_speech_prob` are dropped as made up.
    """

    def __init__(self, model, max_no_speech_prob: float = DEFAULT_MAX_NO_SPEECH_PROB) -> None:
        self._model = model
        self._max_no_speech_prob = max_no_speech_prob

    @classmethod
    def load(cls, model_size: str = "small", device: str = "cuda") -> "Transcriber":
        """Downloads the model into ~/.cache/huggingface/ on first use.

        int8 keeps it at ~390 MB of GPU memory for "small", leaving room for the LLM.
        """
        from faster_whisper import WhisperModel  # slow import, only when really needed

        return cls(WhisperModel(model_size, device=device, compute_type="int8"))

    def __call__(self, audio: np.ndarray) -> str | None:
        segments, _ = self._model.transcribe(audio, language="tr", beam_size=5)
        # `segments` is lazy: the actual transcription runs while we loop over it.
        kept = [
            s.text.strip() for s in segments if s.no_speech_prob <= self._max_no_speech_prob
        ]
        text = " ".join(t for t in kept if t)
        return text or None
