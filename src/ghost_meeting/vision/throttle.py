"""Decides which frames get a detection.

The live loop must read every frame (or the stream server drops it as too
slow, and the picture falls behind), but room occupancy changes on a scale
of seconds: a few detections per second are enough, and each skipped one
leaves the GPU to the speech and language models.
"""

# Timestamps add up in floating point; a frame that is due "exactly" on time
# must not be pushed to the next one by a rounding error.
_TOLERANCE = 1e-6


class Throttle:
    def __init__(self, per_second: float | None) -> None:
        self._interval = 1 / per_second if per_second else 0.0
        self._next: float | None = None

    def due(self, now: float) -> bool:
        """True if a detection should run on the frame that arrived at `now` (seconds)."""
        if self._next is not None and now < self._next - _TOLERANCE:
            return False
        # Keep a steady rhythm; after a gap (slow stream), restart from now.
        on_schedule = self._next is not None and now - self._next < self._interval
        self._next = (self._next if on_schedule else now) + self._interval
        return True
