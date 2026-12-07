import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from app.matching import Box, clip_box

DETECTOR_FILE = "face_detection_yunet_2023mar.onnx"
EMBEDDER_FILE = "glintr100.onnx"

# Where the 5 landmarks sit in the 112x112 crop the embedding model was trained on.
ARCFACE_TEMPLATE = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]],
    np.float32,
)
# YuNet misses faces that fill a high-resolution photo: detect on a smaller copy.
DETECT_MAX_SIDE = 640


class InvalidImage(ValueError):
    pass


@dataclass
class DetectedFace:
    box: Box
    embedding: np.ndarray  # float32, shape (512,), L2-normalised


class FaceEngine:
    def __init__(self, model_dir: Path, score_threshold: float):
        for name in (DETECTOR_FILE, EMBEDDER_FILE):
            if not (model_dir / name).exists():
                raise FileNotFoundError(
                    f"model file not found: {model_dir / name}. Run: uv run python scripts/download_models.py"
                )
        self._detector = cv2.FaceDetectorYN.create(
            str(model_dir / DETECTOR_FILE), "", (320, 320), score_threshold, 0.3, 5000
        )
        self._session = ort.InferenceSession(str(model_dir / EMBEDDER_FILE), providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name
        self._lock = threading.Lock()  # the detector keeps per-image input size state

    def analyze(self, data: bytes) -> list[DetectedFace]:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
        if image is None:
            raise InvalidImage("cannot decode image")
        h, w = image.shape[:2]
        scale = min(1.0, DETECT_MAX_SIDE / max(h, w))
        small = image if scale == 1.0 else cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        with self._lock:
            self._detector.setInputSize((small.shape[1], small.shape[0]))
            _, rows = self._detector.detect(small)
            if rows is None:
                return []
            return [self._to_face(image, row[:14] / scale) for row in rows]

    def _to_face(self, image: np.ndarray, row: np.ndarray) -> DetectedFace:
        h, w = image.shape[:2]
        matrix, _ = cv2.estimateAffinePartial2D(row[4:14].reshape(5, 2), ARCFACE_TEMPLATE, method=cv2.LMEDS)
        aligned = cv2.warpAffine(image, matrix, (112, 112))
        blob = cv2.dnn.blobFromImage(aligned, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        embedding = self._session.run(None, {self._input_name: blob})[0][0]
        embedding = (embedding / np.linalg.norm(embedding)).astype(np.float32)
        return DetectedFace(clip_box(row[0], row[1], row[2], row[3], w, h), embedding)
