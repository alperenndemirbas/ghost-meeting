"""Which part of the live system makes the LLM read its prompt slowly?

Live (2026-12-17) the warmed-up LLM read its prompt in 4.56 s; alone it takes
~0.24 s. This loads the models like run_room.py --converse (YOLO, Whisper, then
gemma takes what is left), then adds the live work one piece at a time:
    idle -> + video decoding (30/s) -> + YOLO (5/s) -> + debug window
         -> + dialogue prelude (Piper, ffmpeg audio, Whisper) -> idle again
In each step: one warm-up question, a 90 s wait with the load running (live,
warm-up and the real question were 84 s apart), then the measured question and
two more. Alongside: CPU use, free RAM, swap, GPU, and how often Ollama had to
read its model back from disk (major page faults).

Usage:
    python scripts/llm_latency_live_load.py
"""

import argparse
import json
import statistics
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import psutil
import pynvml

from ghost_meeting.agent.llm import OllamaClient
from ghost_meeting.agent.reservation import ReservationAgent
from ghost_meeting.audio.microphone import ffmpeg_audio_command
from ghost_meeting.audio.stt import Transcriber
from ghost_meeting.vision.detector import PersonDetector
from ghost_meeting.vision.throttle import Throttle

VIDEO = "data/room_bright_720p30.mp4"
AUDIO_SOURCE = "data/room_bright.mov"  # has a sound track, like the stream
ANSWER_WAV = "data/dialogues/20261217_161225/answer_1.wav"  # live "Hayır."
VOICE_MODEL = "models/tts/tr_TR-dfki-medium.onnx"
QUESTIONS = ["Hayır.", "Olur, ayırın lütfen.", "Yok, teşekkürler."]  # first = measured
STEPS = ["idle", "decode", "yolo", "window", "dialogue", "idle_again"]


def ollama_runner() -> psutil.Process:
    """The process that holds the model (`ollama runner`), not the server."""
    for p in psutil.process_iter(["cmdline"]):
        if "runner" in " ".join(p.info["cmdline"] or []):
            return p
    raise RuntimeError("no ollama runner process; is the model loaded?")


def major_faults(p: psutil.Process) -> int:
    """Pages Ollama had to read back from disk (field 12 of /proc/<pid>/stat)."""
    return int(Path(f"/proc/{p.pid}/stat").read_text().rsplit(")", 1)[1].split()[9])


class Monitor:
    """Samples the machine once a second on its own thread."""

    def __init__(self, runner: psutil.Process) -> None:
        self.samples: list[dict] = []
        self._runner = runner
        self._stop = threading.Event()
        pynvml.nvmlInit()
        self._gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        psutil.cpu_percent()
        self._runner.cpu_percent()
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()

    def _run(self) -> None:
        while not self._stop.wait(1):
            mem, swap = psutil.virtual_memory(), psutil.swap_memory()
            self.samples.append({
                "t": time.time(),
                "cpu_total": psutil.cpu_percent(),  # % of all cores
                "cpu_ollama": self._runner.cpu_percent() / psutil.cpu_count(),
                "ram_available_gb": mem.available / 1e9,
                "page_cache_gb": (mem.cached + mem.buffers) / 1e9,
                "swap_used_gb": swap.used / 1e9,
                "gpu_util": pynvml.nvmlDeviceGetUtilizationRates(self._gpu).gpu,
                "vram_used_gb": pynvml.nvmlDeviceGetMemoryInfo(self._gpu).used / 1e9,
                "ollama_major_faults": major_faults(self._runner),
                "ollama_rss_gb": self._runner.memory_info().rss / 1e9,
                "python_rss_gb": psutil.Process().memory_info().rss / 1e9,
            })

    def between(self, t0: float, t1: float) -> list[dict]:
        return [s for s in self.samples if t0 <= s["t"] <= t1]


def video_load(stop: threading.Event, detector: PersonDetector | None, window: bool) -> None:
    """Decode the video at 30 fps like the live loop; detect 5/s; maybe show it.

    Runs on the main thread: OpenCV's window (Qt) only draws from there, and
    run_room.py's loop is on the main thread too."""
    throttle = Throttle(5)
    capture = cv2.VideoCapture(VIDEO)
    start, frames = time.perf_counter(), 0
    while not stop.is_set():
        if (wait := start + frames / 30 - time.perf_counter()) > 0:
            time.sleep(wait)
        ok, frame = capture.read()
        if not ok:
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        frames += 1
        if detector and throttle.due(time.monotonic()):
            detector.detect_people(frame)
        if window:
            cv2.imshow("load test", frame)
            cv2.waitKey(1)
    capture.release()
    if window:
        cv2.destroyAllWindows()
        cv2.waitKey(1)


def dialogue_prelude(voice, transcriber: Transcriber, answer: np.ndarray) -> None:
    """What happens live right before the LLM is asked: the question is made
    (not played), ffmpeg decodes the stream's sound while listening (~10 s),
    then Whisper transcribes the answer."""
    import wave, io
    with wave.open(io.BytesIO(), "wb") as wav_file:
        voice.synthesize_wav("Odayı sizin adınıza rezerve edeyim mi?", wav_file)
    ff = subprocess.Popen(["ffmpeg", "-re", *ffmpeg_audio_command(AUDIO_SOURCE)[1:]],
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    end = time.monotonic() + 10
    while time.monotonic() < end:
        ff.stdout.read(1024)
    ff.terminate()
    ff.stdout.close()
    ff.wait()
    transcriber.transcribe(answer)


def read_wav(path: str) -> np.ndarray:
    """16 kHz mono 16-bit WAV -> float32 in -1..1, as Whisper wants."""
    import wave
    with wave.open(path) as f:
        assert f.getframerate() == 16_000 and f.getnchannels() == 1
        raw = f.readframes(f.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768


def mean(rows: list[dict], key: str) -> float:
    return round(statistics.mean(r[key] for r in rows), 2) if rows else float("nan")


def ask(agent: ReservationAgent, monitor: Monitor, runner: psutil.Process, text: str) -> dict:
    faults0, t0 = major_faults(runner), time.time()
    _, reply = agent.decide_with_reply(text)
    t1 = time.time()
    during = monitor.between(t0, t1 + 1)
    return {
        **(reply.timings or {}),
        "wall": round(t1 - t0, 2),
        "major_faults": major_faults(runner) - faults0,
        "cpu_total": mean(during, "cpu_total"),
        "cpu_ollama": mean(during, "cpu_ollama"),
        "ram_available_gb": mean(during, "ram_available_gb"),
        "swap_used_gb": mean(during, "swap_used_gb"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="gemma4-abl-text")
    parser.add_argument("--wait", type=float, default=90)
    parser.add_argument("--out", type=Path, default=Path("data/testset/llm_live_load.json"))
    args = parser.parse_args()

    from piper import PiperVoice

    # Same order as run_room.py: YOLO, Whisper, then the LLM takes what is left.
    detector = PersonDetector()
    detector.detect_people(cv2.VideoCapture(VIDEO).read()[1])
    transcriber = Transcriber.load()
    transcriber.warm_up()
    voice = PiperVoice.load(VOICE_MODEL)
    answer = read_wav(ANSWER_WAV)
    llm = OllamaClient(args.model)
    llm.warm_up()
    agent = ReservationAgent(llm)
    runner = ollama_runner()
    monitor = Monitor(runner)
    monitor.start()

    results = {}
    for step in STEPS:
        prelude = 15 if step == "dialogue" else 0
        rows: list[dict] = []
        step_start = time.time()

        def questions() -> None:
            agent.warm_up()
            time.sleep(args.wait - prelude)
            if prelude:
                dialogue_prelude(voice, transcriber, answer)
            rows.extend(ask(agent, monitor, runner, q) for q in QUESTIONS)

        stop = threading.Event()
        asker = threading.Thread(target=lambda: (questions(), stop.set()))
        asker.start()
        if step in ("decode", "yolo", "window", "dialogue"):
            use_yolo = step != "decode"
            use_window = step in ("window", "dialogue")
            video_load(stop, detector if use_yolo else None, use_window)
        asker.join()
        waiting = monitor.between(step_start, step_start + args.wait - prelude)
        results[step] = {
            "questions": rows,
            "while_waiting": {k: mean(waiting, k) for k in
                              ("cpu_total", "ram_available_gb", "page_cache_gb",
                               "swap_used_gb", "gpu_util", "vram_used_gb",
                               "ollama_rss_gb", "python_rss_gb")},
            "major_faults_while_waiting": (waiting[-1]["ollama_major_faults"]
                                           - waiting[0]["ollama_major_faults"]) if waiting else 0,
        }
        first, w = rows[0], results[step]["while_waiting"]
        print(
            f"{step:11s} 1st: wall {first['wall']:.2f}s prompt {first.get('prompt', 0):.2f}s "
            f"load {first.get('load', 0):.2f}s faults {first['major_faults']} | "
            f"2nd/3rd prompt {rows[1].get('prompt', 0):.2f}/{rows[2].get('prompt', 0):.2f}s | "
            f"wait: cpu {w['cpu_total']}% ram free {w['ram_available_gb']} GB "
            f"swap {w['swap_used_gb']} GB py {w['python_rss_gb']} GB "
            f"ollama {w['ollama_rss_gb']} GB faults {results[step]['major_faults_while_waiting']}",
            flush=True,
        )
    monitor.stop()
    args.out.write_text(json.dumps(results, indent=1))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
