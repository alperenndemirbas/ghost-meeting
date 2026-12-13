"""Says how likely a short piece of audio is human speech, with silero-vad.

Runs the ONNX model directly through onnxruntime, without the silero-vad
package, so the audio side does not depend on PyTorch.
Knows nothing about microphones or utterances: chunk in, probability out.
"""

from pathlib import Path

import numpy as np
import onnxruntime as ort

SAMPLE_RATE = 16_000
CHUNK_SAMPLES = 512  # 32 ms at 16 kHz: the chunk size the model was trained on
CONTEXT_SAMPLES = 64  # tail of the previous chunk, glued to the front of the next


class SileroVad:
    """Call it once per chunk, in order; it remembers what came before.

    The model is stateless itself: its LSTM memory (`state`) goes in with every
    chunk and the updated memory comes back out, so we carry it from call to
    call. Like the official wrapper, we also prepend the last 64 samples of
    the previous chunk, so a sound cut at a chunk border is still seen whole.
    Call reset() before listening to a new, unrelated stretch of audio.
    """

    def __init__(self, session) -> None:
        self._session = session
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self.reset()

    @classmethod
    def load(cls, model_path: Path) -> "SileroVad":
        session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        return cls(session)

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(CONTEXT_SAMPLES, dtype=np.float32)

    def __call__(self, chunk: np.ndarray) -> float:
        """`chunk` holds 512 float32 samples in -1..1, 16 kHz mono."""
        if chunk.shape != (CHUNK_SAMPLES,):
            raise ValueError(f"expected {CHUNK_SAMPLES} samples, got shape {chunk.shape}")

        model_input = np.concatenate([self._context, chunk])[np.newaxis, :]
        prob, self._state = self._session.run(
            None, {"input": model_input, "state": self._state, "sr": self._sr}
        )
        self._context = chunk[-CONTEXT_SAMPLES:]
        return float(prob[0, 0])
