"""Finds people in a single image with YOLO.

Knows nothing about cameras, rooms or time: image in, detections out.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ultralytics import YOLO

PERSON_CLASS_ID = 0  # in the COCO dataset YOLO was trained on, class 0 is "person"
# Chosen on the room test set (docs/detector_comparison.md): fewer phantom people
# (jackets on chairs) than yolov8n. Run as a TensorRT FP16 engine: same accuracy,
# about half the GPU time. An engine only works on the GPU and TensorRT version it
# was built with, so it is built per machine (scripts/export_trt.py), not copied.
DEFAULT_MODEL = "models/yolo26n_fp16.engine"
FALLBACK_MODEL = "models/yolo26n.pt"


def choose_model(path: str, fallback: str = FALLBACK_MODEL) -> str:
    """The engine if it has been built here, otherwise the portable PyTorch weights."""
    if path.endswith(".engine") and not Path(path).exists():
        print(
            f"{path} not found, using {fallback} (slower). "
            "Build the engine with: python scripts/export_trt.py"
        )
        return fallback
    return path


@dataclass(frozen=True)
class Detection:
    """One person: a rectangle in pixel coordinates plus how sure YOLO is (0..1)."""

    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float


class PersonDetector:
    def __init__(self, model_path: str = DEFAULT_MODEL, min_confidence: float = 0.4) -> None:
        self._model = YOLO(choose_model(model_path))
        self._min_confidence = min_confidence

    def detect_people(self, image: np.ndarray) -> list[Detection]:
        """`image` is a BGR array of shape (height, width, 3), as OpenCV produces."""
        results = self._model(
            image,
            classes=[PERSON_CLASS_ID],
            conf=self._min_confidence,
            verbose=False,
        )
        detections = []
        for box in results[0].boxes:
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
            detections.append(Detection(x1, y1, x2, y2, float(box.conf[0])))
        return detections

    def count_people(self, image: np.ndarray) -> int:
        return len(self.detect_people(image))
