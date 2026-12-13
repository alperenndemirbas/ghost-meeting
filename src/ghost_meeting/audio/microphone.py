"""Reads the microphone as a never-ending series of fixed-size audio chunks.

Uses PulseAudio's `parec` command (WSLg provides PulseAudio), so no audio
library is needed: parec writes raw 16-bit samples to its stdout, we read them.
"""

import subprocess
from collections.abc import Iterator
from typing import BinaryIO

import numpy as np

from ghost_meeting.audio.vad import CHUNK_SAMPLES, SAMPLE_RATE

BYTES_PER_SAMPLE = 2  # 16-bit PCM


def read_chunks(stream: BinaryIO, chunk_samples: int = CHUNK_SAMPLES) -> Iterator[np.ndarray]:
    """Yields float32 chunks in -1..1 from a stream of little-endian 16-bit samples.

    Stops when the stream ends; a half-filled last chunk is dropped.
    """
    chunk_bytes = chunk_samples * BYTES_PER_SAMPLE
    buffer = b""
    while True:
        # A pipe may hand over fewer bytes than asked for, so keep reading
        # until one full chunk is collected.
        piece = stream.read(chunk_bytes - len(buffer))
        if not piece:
            return
        buffer += piece
        if len(buffer) == chunk_bytes:
            samples = np.frombuffer(buffer, dtype="<i2")
            yield samples.astype(np.float32) / 32768
            buffer = b""


def microphone_chunks(device: str | None = None) -> Iterator[np.ndarray]:
    """Yields 32 ms chunks from the microphone (16 kHz mono) until stopped.

    Not unit-tested: needs a real microphone. Checked by hand (scripts/listen.py).
    """
    command = [
        "parec",
        "--format=s16le",
        f"--rate={SAMPLE_RATE}",
        "--channels=1",
        "--latency-msec=32",  # hand over audio in small pieces, not in big batches
    ]
    if device:
        command.append(f"--device={device}")
    process = subprocess.Popen(command, stdout=subprocess.PIPE)
    try:
        yield from read_chunks(process.stdout)
    finally:
        process.terminate()
        process.wait()
