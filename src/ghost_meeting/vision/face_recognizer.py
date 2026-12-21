"""Finds the faces in a frame and turns each one into a vector (InsightFace).

Runs on the CPU: the GPU's 4 GB are taken by the detector, Whisper and the LLM.
Needs the real model files, so it is checked with scripts/evaluate_faces.py,
not with unit tests.
"""

import numpy as np

from ghost_meeting.vision.face_quality import Face

MODEL_ROOT = "models/insightface"

# By default onnxruntime starts far more threads than it can use and they wait
# in a busy loop. Measured on this laptop with buffalo_l: 727 ms per frame by
# default, 419 ms with 4 threads, for a fifth of the CPU work.
THREADS = 4


class FaceRecognizer:
    def __init__(self, model: str) -> None:
        # Imported here: it is slow, and only needed when faces are really read.
        import onnxruntime
        from insightface.app import FaceAnalysis

        self._app = FaceAnalysis(
            name=model,
            root=MODEL_ROOT,
            allowed_modules=["detection", "recognition"],  # no age or gender guessing
            providers=["CPUExecutionProvider"],
        )
        # InsightFace has no setting for the thread count: reopen its sessions.
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = THREADS
        for part in self._app.models.values():
            part.session = onnxruntime.InferenceSession(
                part.model_file, options, providers=["CPUExecutionProvider"]
            )
        self._app.prepare(ctx_id=-1, det_size=(640, 640))

    def faces(self, frame: np.ndarray) -> list[Face]:
        """All faces in a BGR frame, biggest first."""
        found = [
            Face(
                embedding=face.normed_embedding,
                width=float(face.bbox[2] - face.bbox[0]),
                det_score=float(face.det_score),
                landmarks=face.kps,
            )
            for face in self._app.get(frame)
        ]
        return sorted(found, key=lambda face: face.width, reverse=True)
