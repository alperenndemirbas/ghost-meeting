"""Try the VAD on the microphone: python scripts/listen.py [--threshold 0.5]

Prints one character per 32 ms chunk (K = speech, . = silence), one line per
second, and saves every finished utterance to data/utterances/ as a WAV file.
Stop with Ctrl+C.
"""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np

from ghost_meeting.audio.microphone import microphone_chunks
from ghost_meeting.audio.segmenter import SpeechSegmenter
from ghost_meeting.audio.vad import SAMPLE_RATE, SileroVad
from ghost_meeting.audio.wavfile import write_wav

MODEL = Path("models/silero_vad.onnx")
OUTPUT_DIR = Path("data/utterances")
CHUNKS_PER_LINE = 31  # ~1 second


def save_wav(audio: np.ndarray) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{datetime.now():%Y%m%d_%H%M%S}.wav"
    write_wav(path, audio)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    vad = SileroVad.load(MODEL)
    segmenter = SpeechSegmenter(threshold=args.threshold)
    print("Listening... speak, stay silent, make some noise. Ctrl+C to stop.")

    try:
        for i, chunk in enumerate(microphone_chunks(), start=1):
            prob = vad(chunk)
            print("K" if prob >= args.threshold else ".", end="", flush=True)
            if i % CHUNKS_PER_LINE == 0:
                print()

            utterance = segmenter.feed(prob, chunk)
            if utterance is not None:
                path = save_wav(utterance)
                print(f"\n>>> saved {path} ({len(utterance) / SAMPLE_RATE:.1f} s)")
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
