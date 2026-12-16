"""Pre-label test frames with RT-DETR and write a Label Studio import file.

RT-DETR (a transformer) is a different architecture from the YOLO models we
will evaluate, so its mistakes are less likely to match theirs. Its boxes are
only a starting point: a human corrects every frame in Label Studio.

Usage:
    python scripts/prelabel.py
"""

import argparse
import json
from pathlib import Path

from ultralytics import RTDETR

from ghost_meeting.evaluation.labelstudio import Box, to_task

DATA_ROOT = Path("data")
PERSON_CLASS = 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--images", type=Path, default=DATA_ROOT / "testset/images")
    parser.add_argument("--out", type=Path, default=DATA_ROOT / "testset/prelabels.json")
    parser.add_argument("--model", default="models/rtdetr-x.pt")
    # Lower than the live system's 0.4: a wrong box is easy to delete,
    # a missing one is easy to overlook.
    parser.add_argument("--conf", type=float, default=0.3)
    args = parser.parse_args()

    model = RTDETR(args.model)
    images = sorted(args.images.glob("*.jpg"))
    tasks = []
    for path in images:
        result = model.predict(path, conf=args.conf, classes=[PERSON_CLASS], verbose=False)[0]
        height, width = result.orig_shape
        boxes = [
            Box(*xyxy, conf)
            for xyxy, conf in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist())
        ]
        # Label Studio serves files under DATA_ROOT through this URL.
        url = f"/data/local-files/?d={path.relative_to(DATA_ROOT).as_posix()}"
        tasks.append(to_task(url, width, height, boxes, model_version=Path(args.model).stem))

    args.out.write_text(json.dumps(tasks, indent=1))
    total = sum(len(t["predictions"][0]["result"]) for t in tasks)
    print(f"{len(tasks)} frames, {total} boxes -> {args.out}")


if __name__ == "__main__":
    main()
