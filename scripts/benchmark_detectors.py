"""Speed, CPU and VRAM of a person detector on stream-like video.

Mimics the live loop (scripts/run_room.py): OpenCV decodes every frame on
the CPU and PersonDetector runs on each one. Run once per model, so each
gets a fresh process and its own VRAM peak.

Modes:
  max     read + detect as fast as possible -> ms per frame, max FPS
  paced   frames "arrive" at the stream rate (like RTSP) -> CPU load, keeps up?
  decode  paced, decoding only, no detection -> CPU cost of the video alone

Usage:
    python scripts/benchmark_detectors.py models/yolo26n.pt
"""

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import subprocess

import psutil
import torch

from ghost_meeting.vision.detector import PersonDetector
from ghost_meeting.vision.throttle import Throttle

VIDEO = Path("data/room_bright_720p30.mp4")
WARMUP_FRAMES = 30


def gpu_used_mb() -> float:
    """Memory in use on the whole GPU, CUDA context included (what other models compete for)."""
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
    )
    return float(out.split()[0])


def cpu_seconds(process: psutil.Process) -> float:
    times = process.cpu_times()
    return times.user + times.system


def run_max(detector: PersonDetector, frames: int) -> dict:
    capture = cv2.VideoCapture(str(VIDEO))
    for _ in range(WARMUP_FRAMES):
        detector.detect_people(capture.read()[1])
    decode_ms, detect_ms = [], []
    process = psutil.Process()
    cpu0, wall0 = cpu_seconds(process), time.perf_counter()
    for _ in range(frames):
        t0 = time.perf_counter()
        ok, frame = capture.read()
        if not ok:
            break
        t1 = time.perf_counter()
        detector.detect_people(frame)
        t2 = time.perf_counter()
        decode_ms.append((t1 - t0) * 1000)
        detect_ms.append((t2 - t1) * 1000)
    wall = time.perf_counter() - wall0
    capture.release()
    detect_ms.sort()
    return {
        "frames": len(detect_ms),
        "decode_ms_mean": sum(decode_ms) / len(decode_ms),
        "detect_ms_mean": sum(detect_ms) / len(detect_ms),
        "detect_ms_p95": detect_ms[int(len(detect_ms) * 0.95)],
        "fps": len(detect_ms) / wall,
        "cpu_cores_busy": (cpu_seconds(process) - cpu0) / wall,
    }


def run_paced(
    detector: PersonDetector | None, fps: float, seconds: float, detect_fps: float | None = None
) -> dict:
    """Frames become available at `fps`, as from a live stream; detections throttled like run_room."""
    capture = cv2.VideoCapture(str(VIDEO))
    step = round(30 / fps)  # the file is 30 fps; skip frames for lower stream rates
    if detector:
        for _ in range(WARMUP_FRAMES):
            detector.detect_people(capture.read()[1])
    throttle = Throttle(detect_fps)
    process = psutil.Process()
    cpu0, start = cpu_seconds(process), time.perf_counter()
    done = detected = 0
    detect_seconds = 0.0
    while (arrival := start + done / fps) < start + seconds:
        if (wait := arrival - time.perf_counter()) > 0:
            time.sleep(wait)
        for _ in range(step - 1):
            capture.grab()
        ok, frame = capture.read()
        if not ok:
            break
        if detector and throttle.due(time.perf_counter()):
            t0 = time.perf_counter()
            detector.detect_people(frame)
            detect_seconds += time.perf_counter() - t0
            detected += 1
        done += 1
    wall = time.perf_counter() - start
    capture.release()
    return {
        "stream_fps": fps,
        "processed_fps": done / wall,
        "detections_per_s": detected / wall,
        # Share of wall time inside detect_people: an upper bound on GPU busy time.
        "detect_time_share": detect_seconds / wall,
        "lag_s": max(0.0, wall - seconds),
        "cpu_cores_busy": (cpu_seconds(process) - cpu0) / wall,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model")
    parser.add_argument("--frames", type=int, default=1800, help="frames in max mode")
    parser.add_argument("--seconds", type=float, default=60, help="length of each paced run")
    parser.add_argument("--out", type=Path, default=Path("data/testset/speed.json"))
    args = parser.parse_args()

    gpu_before = gpu_used_mb()
    detector = PersonDetector(args.model)
    result = {
        "model": Path(args.model).stem,
        "device": torch.cuda.get_device_name(0),
        "cpu_cores": os.cpu_count(),
        "max": run_max(detector, args.frames),
        "paced_30fps": run_paced(detector, 30, args.seconds),
        "paced_15fps": run_paced(detector, 15, args.seconds),
        "paced_30fps_detect5": run_paced(detector, 30, args.seconds, detect_fps=5),
        "torch_reserved_peak_mb": torch.cuda.max_memory_reserved() / 2**20,
        "gpu_used_by_process_mb": gpu_used_mb() - gpu_before,
        "decode_only_30fps": run_paced(None, 30, args.seconds),
    }

    results = json.loads(args.out.read_text()) if args.out.exists() else {}
    results[result["model"]] = result
    args.out.write_text(json.dumps(results, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
