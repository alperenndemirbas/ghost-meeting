"""Does person detection on the GPU slow down the LLM's answers?

Sets up the GPU like run_room.py --converse (YOLO, then Whisper, then gemma
loaded next to them), then asks the reservation agent the same answers
while a thread runs YOLO on stream-like video, as the live loop does:
    off -> every frame (30/s) -> throttled (5/s) -> off again
The repeated "off" shows whether anything drifted during the run.

Usage:
    python scripts/llm_latency_under_load.py
"""

import argparse
import json
import statistics
import threading
import time
from pathlib import Path

import cv2

from ghost_meeting.agent.llm import OllamaClient
from ghost_meeting.agent.reservation import ReservationAgent
from ghost_meeting.vision.detector import PersonDetector
from ghost_meeting.vision.throttle import Throttle

ANSWERS = [
    "Evet.", "Tabii ayıralım.", "Olur, ayırın lütfen.", "Yarım saat yeter herhalde.",
    "Olur, kırk beş dakika.", "Hayır, gerek yok.", "Yok, teşekkürler.", "İki saatliğine lütfen.",
    "Evet, bir saatliğine lazım.", "Hayır.", "Ne dedin?", "Bir dakika, telefondayım.",
]
VIDEO = "data/room_bright_720p30.mp4"
CONDITIONS = [("off", None), ("every_frame", 0), ("5_per_s", 5), ("off_again", None)]


def detection_load(detector: PersonDetector, detect_fps: float, stop: threading.Event) -> None:
    """Decode the video at 30 fps and detect like run_room.py, until stopped."""
    throttle = Throttle(detect_fps or None)
    capture = cv2.VideoCapture(VIDEO)
    start, frames = time.perf_counter(), 0
    while not stop.is_set():
        if (wait := start + frames / 30 - time.perf_counter()) > 0:
            time.sleep(wait)
        ok, frame = capture.read()
        if not ok:
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        if throttle.due(time.perf_counter()):
            detector.detect_people(frame)
        frames += 1
    capture.release()


def ask_all(agent: ReservationAgent, rounds: int) -> list[dict]:
    timings = []
    for _ in range(rounds):
        for answer in ANSWERS:
            t0 = time.perf_counter()
            _, reply = agent.decide_with_reply(answer)
            timings.append({**(reply.timings or {}), "wall": time.perf_counter() - t0})
    return timings


def summary(timings: list[dict]) -> dict:
    out = {}
    for key in ("wall", "prompt", "generate", "load"):
        values = sorted(t[key] for t in timings if key in t)
        out[key] = {"median": statistics.median(values), "p90": values[int(len(values) * 0.9)]}
    tokens = [t["generated_tokens"] / t["generate"] for t in timings if t.get("generate")]
    out["tokens_per_s_median"] = statistics.median(tokens)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="gemma4-abl-text")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--out", type=Path, default=Path("data/testset/llm_latency.json"))
    args = parser.parse_args()

    from ghost_meeting.audio.stt import Transcriber

    # Same order as run_room.py: YOLO, Whisper, then the LLM takes what is left.
    detector = PersonDetector()
    detector.detect_people(cv2.VideoCapture(VIDEO).read()[1])
    transcriber = Transcriber.load()
    llm = OllamaClient(args.model)
    llm.warm_up()

    results = {}
    for name, detect_fps in CONDITIONS:
        stop, loader = threading.Event(), None
        if detect_fps is not None:
            loader = threading.Thread(target=detection_load, args=(detector, detect_fps, stop))
            loader.start()
            time.sleep(2)
        agent = ReservationAgent(llm)
        agent.decide_with_reply("Evet.")  # one warm call
        results[name] = summary(ask_all(agent, args.rounds))
        if loader:
            stop.set()
            loader.join()
        r = results[name]
        print(
            f"{name:12s} wall {r['wall']['median']:.2f}s (p90 {r['wall']['p90']:.2f})  "
            f"generate {r['generate']['median']:.2f}s  prompt {r['prompt']['median']:.2f}s  "
            f"{r['tokens_per_s_median']:.1f} tok/s",
            flush=True,
        )
    del transcriber
    args.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
