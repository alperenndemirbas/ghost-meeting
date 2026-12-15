import json
import wave
from datetime import datetime, timedelta

import numpy as np

from ghost_meeting.agent.llm import LlmReply
from ghost_meeting.agent.reservation import Reserve
from ghost_meeting.audio.stt import SegmentScore, Transcript
from ghost_meeting.trace import TraceRecorder

T0 = datetime(2026, 12, 13, 14, 5, 12)


class Clock:
    def __init__(self):
        self.now = T0

    def __call__(self):
        return self.now


def read_json(folder):
    return json.loads((folder / "trace.json").read_text(encoding="utf-8"))


def test_each_dialogue_gets_its_own_timestamped_folder(tmp_path):
    recorder = TraceRecorder(tmp_path, clock=Clock())
    first = recorder.start("room1")
    second = recorder.start("room1")  # same second: must not overwrite the first

    assert first.folder == tmp_path / "20261213_140512"
    assert second.folder != first.folder
    assert read_json(first.folder)["room"] == "room1"


def test_heard_saves_the_answer_as_a_wav_and_the_scores_in_json(tmp_path):
    trace = TraceRecorder(tmp_path, clock=Clock()).start("room1")
    audio = np.zeros(32_000, dtype=np.float32)  # 2 s at 16 kHz
    transcript = Transcript(
        "Evet.", [SegmentScore("Evet.", no_speech_prob=0.02, avg_logprob=-0.4, kept=True)]
    )

    trace.heard(1, audio, transcript, took=0.4)

    with wave.open(str(trace.folder / "answer_1.wav")) as wav:
        assert wav.getframerate() == 16_000 and wav.getnframes() == 32_000
    [step] = read_json(trace.folder)["steps"]
    assert step["step"] == "heard" and step["wav"] == "answer_1.wav"
    assert step["text"] == "Evet." and step["audio_seconds"] == 2.0
    assert step["segments"][0] == {
        "text": "Evet.", "no_speech_prob": 0.02, "avg_logprob": -0.4, "kept": True
    }


def test_llm_step_keeps_the_raw_answer_and_our_decision(tmp_path):
    trace = TraceRecorder(tmp_path, clock=Clock()).start("room1")
    data = {"reason": "kabul", "decision": "reserve", "duration_minutes": 30}
    reply = LlmReply(text="{...}", data=data)

    trace.llm(1, reply, Reserve(30), took=2.1)

    [step] = read_json(trace.folder)["steps"]
    assert step["data"] == data and step["text"] == "{...}"
    assert step["decision"] == "Reserve(minutes=30)"


def test_steps_are_in_order_with_time_since_start_and_saved_at_once(tmp_path):
    clock = Clock()
    trace = TraceRecorder(tmp_path, clock=clock).start("room1")
    trace.said("Odayı sizin için ayıralım mı?")
    clock.now += timedelta(seconds=8)
    trace.note("no_answer", attempt=1)
    # No "finish" call: a crash half-way must still leave a readable file.

    steps = read_json(trace.folder)["steps"]
    assert [s["step"] for s in steps] == ["said", "no_answer"]
    assert [s["at"] for s in steps] == [0.0, 8.0]
    assert steps[1]["attempt"] == 1


def test_turkish_text_stays_readable_in_the_file(tmp_path):
    trace = TraceRecorder(tmp_path, clock=Clock()).start("room1")
    trace.said("Odayı ayıralım mı?")
    assert "Odayı ayıralım mı?" in (trace.folder / "trace.json").read_text(encoding="utf-8")


def test_llm_step_keeps_ollamas_timings_when_there_are_some(tmp_path):
    trace = TraceRecorder(tmp_path, clock=Clock()).start("room1")
    timings = {"total": 2.6, "load": 0.05, "prompt": 1.8}
    trace.llm(1, LlmReply(text="{}", data={}, timings=timings), Reserve(30), took=2.7)
    trace.llm(2, LlmReply(text="{}", data={}), Reserve(30), took=2.7)

    first, second = read_json(trace.folder)["steps"]
    assert first["ollama"] == timings
    assert "ollama" not in second
