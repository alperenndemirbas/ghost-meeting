import io
import shutil
import subprocess
import sys
import threading
import time
from contextlib import closing

import numpy as np
import pytest

from ghost_meeting.audio.microphone import (
    _chunks_from,
    ffmpeg_audio_command,
    ffprobe_tracks_command,
    read_chunks,
    stream_audio_chunks,
    stream_has_audio,
)
from ghost_meeting.audio.wavfile import write_wav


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


# --- Audio from the camera stream (the phone's microphone via Larix + MediaMTX) ---


def test_ffmpeg_takes_only_the_sound_as_16khz_mono_raw_samples():
    command = ffmpeg_audio_command("rtsp://localhost:8554/live/room1")
    i = command.index("-i")
    assert command[i + 1] == "rtsp://localhost:8554/live/room1"
    assert command[command.index("-rtsp_transport") + 1] == "tcp"
    assert command.index("-rtsp_transport") < i  # input options go before -i
    assert "-vn" in command  # no video
    assert command[command.index("-ac") + 1] == "1"
    assert command[command.index("-ar") + 1] == "16000"
    assert command[command.index("-f") + 1] == "s16le" and command[-1] == "-"


def test_only_the_sound_is_requested_from_the_stream():
    # Waiting for the video's next keyframe lost whatever was said right after the beep.
    command = ffmpeg_audio_command("rtsp://localhost:8554/live/room1")
    assert command[command.index("-allowed_media_types") + 1] == "audio"
    assert command.index("-allowed_media_types") < command.index("-i")


def test_rtsp_options_are_left_out_for_files():
    assert "-allowed_media_types" not in ffmpeg_audio_command("recording.mp4")
    assert "-rtsp_transport" not in ffmpeg_audio_command("recording.mp4")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_real_ffmpeg_turns_a_file_into_our_chunks(tmp_path):
    path = tmp_path / "one_second.wav"
    tone = 0.5 * np.sin(2 * np.pi * 440 * np.arange(16_000) / 16_000)
    write_wav(path, tone.astype(np.float32))

    chunks = list(stream_audio_chunks(str(path)))

    assert len(chunks) == 16_000 // 512  # 31 full chunks of 32 ms
    assert all(c.shape == (512,) and c.dtype == np.float32 for c in chunks)
    assert 0.4 < max(float(np.abs(c).max()) for c in chunks) < 0.6


# --- Checking at start-up that the stream has sound at all (Larix sound off) ---


def test_ffprobe_lists_the_track_types_of_an_rtsp_stream_over_tcp():
    command = ffprobe_tracks_command("rtsp://localhost:8554/live/room1")
    assert command[0] == "ffprobe"
    assert command[command.index("-rtsp_transport") + 1] == "tcp"
    assert command[command.index("-show_entries") + 1] == "stream=codec_type"
    assert command[-1] == "rtsp://localhost:8554/live/room1"


needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed",
)


@needs_ffmpeg
def test_a_source_with_a_sound_track_has_audio(tmp_path):
    path = tmp_path / "tone.wav"
    write_wav(path, np.zeros(16_000, dtype=np.float32))
    assert stream_has_audio(str(path)) is True


@needs_ffmpeg
def test_a_video_without_sound_has_no_audio(tmp_path):
    path = tmp_path / "silent_video.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=duration=1:size=64x64",
         "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )
    assert stream_has_audio(str(path)) is False


@needs_ffmpeg
def test_an_unreachable_source_is_an_error_not_a_silent_stream(tmp_path):
    with pytest.raises(RuntimeError):
        stream_has_audio(str(tmp_path / "missing.mp4"))


# A recorder that keeps writing and ignores the polite stop signal, like ffmpeg
# blocked on a full pipe. Stopping early must still end it, not hang forever.
STUBBORN_RECORDER = [
    sys.executable, "-c",
    "import signal, sys\n"
    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    "while True:\n"
    "    sys.stdout.buffer.write(bytes(4096))\n",
]


def test_stopping_early_ends_a_recorder_stuck_on_a_full_pipe():
    done = threading.Event()

    def take_one_chunk_and_stop():
        with closing(_chunks_from(STUBBORN_RECORDER)) as chunks:
            next(chunks)
            time.sleep(0.2)  # let the pipe fill up while we are not reading
        done.set()

    threading.Thread(target=take_one_chunk_and_stop, daemon=True).start()
    assert done.wait(timeout=10), "closing the audio source hung"


def test_why_the_source_died_is_shown(capfd):
    # e.g. MediaMTX not running: ffmpeg prints the reason and exits at once.
    failing = [sys.executable, "-c", "import sys; sys.stderr.write('Connection refused\\n')"]
    assert list(_chunks_from(failing)) == []
    assert "Connection refused" in capfd.readouterr().err


def test_complaints_caused_by_our_own_stop_are_hidden(capfd):
    # ffmpeg says "Broken pipe" when we stop listening: expected, not an error.
    # Like ffmpeg, it does not die on the stop signal but tries to finish cleanly.
    chatty = [
        sys.executable, "-c",
        "import signal, sys\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "try:\n"
        "    while True: sys.stdout.buffer.write(bytes(4096)); sys.stdout.flush()\n"
        "except BrokenPipeError:\n"
        "    sys.stderr.write('Broken pipe\\n')\n",
    ]
    with closing(_chunks_from(chatty)) as chunks:
        next(chunks)
    assert "Broken pipe" not in capfd.readouterr().err
