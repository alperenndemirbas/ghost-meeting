"""Conversion between detector boxes, Label Studio tasks and YOLO labels.

Detectors give boxes in pixels (x1, y1, x2, y2). Label Studio stores a
rectangle as its top-left corner plus size, all in percent of the image.
YOLO label files store "class cx cy w h", the box center and size as 0-1
fractions of the image.
"""

from dataclasses import dataclass

LABEL = "person"


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float


def to_task(
    image_url: str,
    width: int,
    height: int,
    boxes: list[Box],
    model_version: str = "",
) -> dict:
    """One Label Studio task: the image plus the model's boxes as a prediction."""
    results = [_to_result(i, box, width, height) for i, box in enumerate(boxes)]
    return {
        "data": {"image": image_url},
        "predictions": [{"model_version": model_version, "result": results}],
    }


def _to_result(index: int, box: Box, width: int, height: int) -> dict:
    return {
        "id": f"box{index}",
        "from_name": "label",
        "to_name": "image",
        "type": "rectanglelabels",
        "original_width": width,
        "original_height": height,
        "score": box.confidence,
        "value": {
            "x": box.x1 / width * 100,
            "y": box.y1 / height * 100,
            "width": (box.x2 - box.x1) / width * 100,
            "height": (box.y2 - box.y1) / height * 100,
            "rotation": 0,
            "rectanglelabels": [LABEL],
        },
    }


PERSON_CLASS_ID = 0


def final_result(task: dict) -> list[dict]:
    """The regions of the task's latest submitted annotation.

    A skipped or unlabeled frame has no ground truth, so it is an error
    rather than an empty frame: silently treating it as "nobody here"
    would turn a missed label into a false positive for every model.
    """
    submitted = [a for a in task["annotations"] if not a.get("was_cancelled")]
    if not submitted:
        raise ValueError(f"No submitted annotation for {task['data']['image']}")
    return max(submitted, key=lambda a: a["id"])["result"]


def to_yolo_lines(result: list[dict]) -> list[str]:
    """YOLO label lines for the person rectangles of one annotation."""
    lines = []
    for region in result:
        if region.get("type") != "rectanglelabels":
            continue
        value = region["value"]
        if LABEL not in value["rectanglelabels"]:
            continue
        # Label Studio lets a box hang over the image edge; keep the inside part.
        left = _clip(value["x"] / 100)
        top = _clip(value["y"] / 100)
        right = _clip((value["x"] + value["width"]) / 100)
        bottom = _clip((value["y"] + value["height"]) / 100)
        cx, cy = (left + right) / 2, (top + bottom) / 2
        lines.append(f"{PERSON_CLASS_ID} {cx:.6f} {cy:.6f} {right - left:.6f} {bottom - top:.6f}")
    return lines


def _clip(fraction: float) -> float:
    return min(max(fraction, 0.0), 1.0)
