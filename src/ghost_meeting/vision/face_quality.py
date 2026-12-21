"""Scores how usable one detected face is for recognition (0 to 1)."""

from dataclasses import dataclass

import numpy as np

# The recognition model sees every face at 112x112: a bigger face is shrunk,
# so extra pixels do not help, while a smaller one is stretched and blurry.
MODEL_INPUT_WIDTH = 112

# Nose shift from the middle of the eyes, relative to the distance between
# them: 0 looks straight at the camera, from here on it counts as a profile.
_PROFILE_SHIFT = 0.5


@dataclass(frozen=True)
class Face:
    embedding: np.ndarray
    width: float  # pixels
    det_score: float
    landmarks: np.ndarray  # 5 x 2: left eye, right eye, nose, mouth corners


def face_quality(face: Face) -> float:
    size = min(face.width / MODEL_INPUT_WIDTH, 1.0)
    return float(face.det_score * size * _frontalness(face.landmarks))


def _frontalness(landmarks: np.ndarray) -> float:
    left_eye, right_eye, nose = landmarks[:3]
    eye_line = right_eye - left_eye
    distance = np.linalg.norm(eye_line)
    if distance == 0:
        return 0.0
    # Measured along the eye line, so a head tilted to the shoulder is fine.
    shift = abs(np.dot(nose - (left_eye + right_eye) / 2, eye_line)) / distance**2
    return max(0.0, 1 - shift / _PROFILE_SHIFT)
