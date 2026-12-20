"""Measure the live detector at several confidence thresholds on the test set.

The model runs once at a low threshold and every box is kept with its score;
each threshold then just drops the boxes below it (see `sweep_thresholds`).

Besides precision/recall and the room-level counts, false alarms are grouped
by place: a wrong box that sits in the same spot over many frames is a still
object (e.g. a jacket). Debounce cannot filter those out, so they would hide
a ghost booking. Moving false alarms are short-lived and debounce drops them.

Usage:
    python scripts/sweep_confidence.py [--model models/yolo26n_fp16.engine]
"""

import argparse
import json
from pathlib import Path

import cv2
from evaluate_detectors import ROOT, SPLITS, load_truth, split_images

from ghost_meeting.evaluation.metrics import iou, match_frame, sweep_thresholds
from ghost_meeting.vision.detector import DEFAULT_MODEL, PersonDetector

THRESHOLDS = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7]
RUN_THRESHOLD = 0.05
SAME_PLACE_IOU = 0.5


def detect_all(model_path: str) -> dict[str, tuple]:
    detector = PersonDetector(model_path, min_confidence=RUN_THRESHOLD)
    frames = {}
    for path in split_images("all"):
        image = cv2.imread(str(path))
        height, width = image.shape[:2]
        preds = [((d.x1, d.y1, d.x2, d.y2), d.confidence) for d in detector.detect_people(image)]
        frames[path.name] = (load_truth(path, width, height), preds)
    return frames


def still_false_alarms(frames: dict[str, tuple], threshold: float) -> list[dict]:
    """Group false-alarm boxes that overlap each other across frames."""
    groups: list[dict] = []
    for name, (truth, preds) in frames.items():
        kept = [p for p in preds if p[1] >= threshold]
        for box, confidence in match_frame(truth, kept).false_positives:
            group = next((g for g in groups if iou(box, g["box"]) >= SAME_PLACE_IOU), None)
            if group is None:
                group = {"box": box, "frames": [], "confidences": []}
                groups.append(group)
            group["frames"].append(name)
            group["confidences"].append(round(confidence, 3))
    return sorted(groups, key=lambda g: len(g["frames"]), reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, default=ROOT / "conf_sweep.json")
    args = parser.parse_args()

    frames = detect_all(args.model)
    report = {"model": args.model, "splits": {}, "false_alarm_groups": {}}
    for split in SPLITS:
        names = [p.name for p in split_images(split)]
        report["splits"][split] = {
            str(t): s for t, s in sweep_thresholds([frames[n] for n in names], THRESHOLDS).items()
        }
    for t in THRESHOLDS:
        report["false_alarm_groups"][str(t)] = still_false_alarms(frames, t)
    args.out.write_text(json.dumps(report, indent=1))

    keys = ["precision", "recall", "count_exact", "undercount_frames", "overcount_frames",
            "occupied_seen_empty", "empty_seen_occupied"]
    for split in SPLITS:
        print(f"\n== {split} ==")
        print(f"{'':22s}" + "".join(f"{t:>7}" for t in THRESHOLDS))
        for key in keys:
            values = [report["splits"][split][str(t)][key] for t in THRESHOLDS]
            cells = "".join(f"{v:>7.3f}" if isinstance(v, float) else f"{v:>7d}" for v in values)
            print(f"{key:22s}{cells}")

    print("\nFalse-alarm groups (frames in the same place):")
    for t in THRESHOLDS:
        groups = report["false_alarm_groups"][str(t)]
        sizes = [len(g["frames"]) for g in groups]
        print(f"  {t:>4}: {len(groups)} groups, sizes {sizes[:8]}")


if __name__ == "__main__":
    main()
