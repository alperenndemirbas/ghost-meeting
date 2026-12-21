"""Scores how usable one detected face is for recognition (0 to 1)."""

from dataclasses import dataclass

import numpy as np

# The recognition model sees every face at 112x112: a bigger face is shrunk,
# so extra pixels do not help, while a smaller one is stretched and blurry.
MODEL_INPUT_WIDTH = 112

# Nose shift from the middle of the eyes, relative to the distance between
# them: 0 looks straight at the camera, from here on it counts as a profile.
_PROFILE_SHIFT = 0.5

# Height of the nose between the eyes (0) and the mouth (1). Around 0.55 when
# the head is upright (median of our registration clips); bowing the head
# moves it towards 1, lifting it towards 0. Scores fall to 0 this far away.
_UPRIGHT_NOSE = 0.55
_TILT_LIMIT = 0.4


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
    mouth = landmarks[3:5].mean(axis=0)
    eye_line = right_eye - left_eye
    distance = np.linalg.norm(eye_line)
    if distance == 0:
        return 0.0
    # Measured along the eye line, so a head tilted to the shoulder is fine.
    middle = (left_eye + right_eye) / 2
    shift = abs(np.dot(nose - middle, eye_line)) / distance**2
    turn = max(0.0, 1 - shift / _PROFILE_SHIFT)

    down = np.array([-eye_line[1], eye_line[0]])  # at a right angle to the eye line
    mouth_depth = np.dot(mouth - middle, down)
    if mouth_depth <= 0:
        return 0.0
    nose_height = np.dot(nose - middle, down) / mouth_depth
    tilt = max(0.0, 1 - abs(nose_height - _UPRIGHT_NOSE) / _TILT_LIMIT)
    return turn * tilt
