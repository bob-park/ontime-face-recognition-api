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
# YuNet only finds faces within a size range relative to its input, so detect twice:
# a small copy catches faces that fill the photo, a larger one catches people further away.
DETECT_SIDES = (640, 1920)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    inter = max(0.0, w) * max(0.0, h)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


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
        try:
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
        except cv2.error:  # e.g. a header claiming more pixels than OpenCV allows
            image = None
        if image is None:
            raise InvalidImage("cannot decode image")
        with self._lock:
            return [self._to_face(image, row) for row in self._detect(image)]

    def _detect(self, image: np.ndarray) -> list[np.ndarray]:
        """Rows of x, y, w, h and 5 landmark points, in original image coordinates."""
        h, w = image.shape[:2]
        rows: list[np.ndarray] = []
        for side in DETECT_SIDES:
            scale = min(1.0, side / max(h, w))
            size = (max(1, round(w * scale)), max(1, round(h * scale)))
            small = image if scale == 1.0 else cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            self._detector.setInputSize(size)
            _, found = self._detector.detect(small)
            for row in [] if found is None else found[:, :14] / scale:
                if all(_iou(row, kept) < 0.3 for kept in rows):  # skip faces the earlier pass found
                    rows.append(row)
            if scale == 1.0:
                break
        return rows

    def _to_face(self, image: np.ndarray, row: np.ndarray) -> DetectedFace:
        h, w = image.shape[:2]
        matrix, _ = cv2.estimateAffinePartial2D(row[4:14].reshape(5, 2), ARCFACE_TEMPLATE, method=cv2.LMEDS)
        aligned = cv2.warpAffine(image, matrix, (112, 112))
        blob = cv2.dnn.blobFromImage(aligned, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        embedding = self._session.run(None, {self._input_name: blob})[0][0]
        embedding = (embedding / np.linalg.norm(embedding)).astype(np.float32)
        return DetectedFace(clip_box(row[0], row[1], row[2], row[3], w, h), embedding)
