"""Compare person detectors on the labeled room test set.

Two views of accuracy:
  - model level: mAP from Ultralytics `model.val()` (threshold-free)
  - room level: the live PersonDetector at its 0.4 threshold, per frame
    (precision/recall, people count, "is anyone here?")

Usage:
    python scripts/evaluate_detectors.py yolov8n.pt models/yolo26n.pt
"""

import argparse
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

from ghost_meeting.evaluation.metrics import match_frame, summarize
from ghost_meeting.vision.detector import PERSON_CLASS_ID, PersonDetector

ROOT = Path("data/testset")
SPLITS = ("all", "bright", "dim")


def load_truth(image_path: Path, width: int, height: int) -> list[tuple]:
    boxes = []
    for line in (ROOT / "labels" / image_path.name).with_suffix(".txt").read_text().splitlines():
        _, cx, cy, w, h = map(float, line.split())
        boxes.append(((cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height))
    return boxes


def split_images(split: str) -> list[Path]:
    if split == "all":
        return sorted((ROOT / "images").glob("*.jpg"))
    return sorted(ROOT / line for line in (ROOT / f"{split}.txt").read_text().split())


def evaluate(model_path: str) -> dict:
    detector = PersonDetector(model_path)
    per_frame = {}
    for path in split_images("all"):
        image = cv2.imread(str(path))
        height, width = image.shape[:2]
        preds = [((d.x1, d.y1, d.x2, d.y2), d.confidence) for d in detector.detect_people(image)]
        per_frame[path.name] = match_frame(load_truth(path, width, height), preds)

    report = {}
    model = YOLO(model_path)
    for split in SPLITS:
        names = [p.name for p in split_images(split)]
        val = model.val(
            data=str(ROOT / f"{split}.yaml"), imgsz=640, classes=[PERSON_CLASS_ID],
            batch=8, plots=False, verbose=False,
        ).box
        report[split] = {
            "mAP50": val.map50,
            "mAP50_95": val.map,
            **summarize([per_frame[n] for n in names]),
            "missed_frames": [n for n in names if per_frame[n].fn],
            "room_seen_empty": [
                n for n in names if per_frame[n].truth_count and not per_frame[n].pred_count
            ],
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="+")
    parser.add_argument("--out", type=Path, default=ROOT / "results.json")
    args = parser.parse_args()

    results = {Path(m).stem: evaluate(m) for m in args.models}
    args.out.write_text(json.dumps(results, indent=1))

    keys = ["mAP50", "mAP50_95", "precision", "recall", "count_exact", "occupancy_accuracy",
            "undercount_frames", "overcount_frames", "occupied_seen_empty", "empty_seen_occupied"]
    for split in SPLITS:
        print(f"\n== {split} ==")
        print(f"{'':22s}" + "".join(f"{name:>10s}" for name in results))
        for key in keys:
            values = [results[name][split][key] for name in results]
            cells = "".join(f"{v:>10.3f}" if isinstance(v, float) else f"{v:>10d}" for v in values)
            print(f"{key:22s}{cells}")


if __name__ == "__main__":
    main()
