"""Detection metrics at one fixed confidence threshold (the live system's).

mAP averages over all thresholds; the room only ever sees the boxes above
its threshold. These metrics describe that operating point: box-level
precision/recall and the frame-level questions the room actually asks
("how many people?" and "is anyone here?").
"""

from dataclasses import dataclass, field

Box = tuple[float, float, float, float]  # x1, y1, x2, y2


def iou(a: Box, b: Box) -> float:
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    overlap = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union if union else 0.0


@dataclass
class FrameResult:
    tp: int
    fp: int
    fn: int
    truth_count: int
    pred_count: int
    matched_ious: list[float] = field(default_factory=list)
    false_positives: list[tuple[Box, float]] = field(default_factory=list)


def match_frame(
    truth: list[Box], preds: list[tuple[Box, float]], iou_threshold: float = 0.5
) -> FrameResult:
    """Greedy matching, most confident prediction first (as in COCO/YOLO val).

    A prediction is a hit if it overlaps a not-yet-matched truth box by at
    least iou_threshold; a second box on the same person is a false positive.
    """
    unmatched = list(range(len(truth)))
    ious = []
    false_positives = []
    for box, confidence in sorted(preds, key=lambda p: p[1], reverse=True):
        best = max(unmatched, key=lambda i: iou(box, truth[i]), default=None)
        if best is not None and iou(box, truth[best]) >= iou_threshold:
            ious.append(iou(box, truth[best]))
            unmatched.remove(best)
        else:
            false_positives.append((box, confidence))
    tp = len(ious)
    return FrameResult(
        tp=tp,
        fp=len(preds) - tp,
        fn=len(truth) - tp,
        truth_count=len(truth),
        pred_count=len(preds),
        matched_ious=ious,
        false_positives=false_positives,
    )


def summarize(frames: list[FrameResult]) -> dict:
    tp = sum(f.tp for f in frames)
    fp = sum(f.fp for f in frames)
    fn = sum(f.fn for f in frames)
    occupied_seen_empty = sum(1 for f in frames if f.truth_count > 0 and f.pred_count == 0)
    empty_seen_occupied = sum(1 for f in frames if f.truth_count == 0 and f.pred_count > 0)
    return {
        "frames": len(frames),
        "precision": tp / (tp + fp) if tp + fp else 1.0,
        "recall": tp / (tp + fn) if tp + fn else 1.0,
        "count_exact": sum(1 for f in frames if f.pred_count == f.truth_count) / len(frames),
        "undercount_frames": sum(1 for f in frames if f.pred_count < f.truth_count),
        "overcount_frames": sum(1 for f in frames if f.pred_count > f.truth_count),
        "occupied_seen_empty": occupied_seen_empty,
        "empty_seen_occupied": empty_seen_occupied,
        "occupancy_accuracy": 1 - (occupied_seen_empty + empty_seen_occupied) / len(frames),
    }


def sweep_thresholds(
    frames: list[tuple[list[Box], list[tuple[Box, float]]]], thresholds: list[float]
) -> dict[float, dict]:
    """Summaries at several confidence thresholds from one low-threshold run.

    Safe because NMS only lets a more confident box suppress a less confident
    one, so the boxes above t are the same as a run at threshold t.
    """
    return {
        t: summarize([match_frame(truth, [p for p in preds if p[1] >= t]) for truth, preds in frames])
        for t in thresholds
    }
