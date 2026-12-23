"""Reads live audio as a never-ending series of fixed-size chunks.

Two sources, same output (16 kHz mono 16-bit samples on a pipe):
- microphone_chunks: this computer's microphone, through PulseAudio's `parec`
  (WSLg provides PulseAudio).
- stream_audio_chunks: the sound track of the camera stream (the phone's own
  microphone, sent by Larix through MediaMTX), decoded by ffmpeg.
No audio library is needed: the command writes raw samples, we read them.
"""

import subprocess
import sys
import threading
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
    yield from _chunks_from(command)


def ffmpeg_audio_command(source: str) -> list[str]:
    """ffmpeg reads `source` (an RTSP url or a file) and writes only its sound,
    resampled to what the VAD wants, as raw samples to stdout ("-")."""
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin"]
    if source.startswith("rtsp://"):
        command += ["-rtsp_transport", "tcp"]  # same as OpenCV's video connection
        command += ["-fflags", "nobuffer"]  # live: hand audio over as soon as it arrives
        # Ask for the sound only. With the video too, ffmpeg waits for a keyframe
        # before the first sample: measured 2.0-2.7 s, against 0.13 s like this.
        command += ["-allowed_media_types", "audio"]
    command += ["-i", source]
    command += ["-vn"]  # drop the video, we only want the sound
    command += ["-ac", "1", "-ar", str(SAMPLE_RATE)]  # mono, 16 kHz
    command += ["-f", "s16le", "-"]  # raw 16-bit little-endian samples to stdout
    return command


def ffprobe_tracks_command(source: str) -> list[str]:
    """ffprobe prints the type of each track in `source` (video / audio), one per line."""
    command = ["ffprobe", "-v", "error"]
    if source.startswith("rtsp://"):
        command += ["-rtsp_transport", "tcp"]
    command += ["-show_entries", "stream=codec_type", "-of", "csv=p=0", source]
    return command


def stream_has_audio(source: str, timeout: float = 15) -> bool:
    """Whether `source` carries a sound track (Larix sends none if its sound is off).

    Without one, ffmpeg would exit at once on every question and each answer
    would look like silence ("no_answer"); checking once at start-up says why.
    Raises RuntimeError if the source cannot be opened at all.
    """
    try:
        result = subprocess.run(
            ffprobe_tracks_command(source), capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"ffprobe got no answer from {source} in {timeout:.0f} s")
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"ffprobe could not open {source}")
    return "audio" in result.stdout.split()


def stream_audio_chunks(source: str) -> Iterator[np.ndarray]:
    """Yields 32 ms chunks from the stream's sound track until stopped.

    Connecting to the stream takes a moment, so it is opened when listening
    starts (right after the question is spoken), like the microphone.
    """
    yield from _chunks_from(ffmpeg_audio_command(source))


def _chunks_from(command: list[str]) -> Iterator[np.ndarray]:
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    # The recorder's complaints are collected on the side (so it never blocks on
    # a full error pipe) and only shown if the audio stopped by itself.
    complaints: list[bytes] = []
    collector = threading.Thread(
        target=lambda: complaints.extend(process.stderr), daemon=True
    )
    collector.start()
    ended_by_itself = False
    try:
        yield from read_chunks(process.stdout)
        ended_by_itself = True  # stream gone, MediaMTX down, no microphone, ...
    finally:
        _stop(process)
        collector.join(timeout=2)
        if ended_by_itself and complaints:
            sys.stderr.write(b"".join(complaints).decode(errors="replace"))


def _stop(process: subprocess.Popen) -> None:
    """Stop the recorder as soon as the caller is done listening.

    Order matters: once we stop reading, the pipe fills up and the recorder
    blocks on writing, deaf to the stop signal. Closing our end of the pipe
    makes that write fail, so it exits; waiting first would hang forever.
    """
    process.terminate()
    process.stdout.close()
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.kill()  # last resort
        process.wait()
