from pathlib import Path

import cv2
import onnxruntime as ort
import pytest

from app.config import load_settings

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
ENV_NAMES = ("DATABASE_URL", "MATCH_THRESHOLD", "DETECT_SCORE_THRESHOLD", "MODEL_DIR")


def test_opencv_has_yunet():
    assert hasattr(cv2, "FaceDetectorYN")


def test_auraface_model_shape():
    path = MODEL_DIR / "glintr100.onnx"
    if not path.exists():
        pytest.skip("models not downloaded")
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    assert s.get_inputs()[0].shape[1:] == [3, 112, 112]
    assert s.get_outputs()[0].shape[-1] == 512


def test_settings_defaults(monkeypatch):
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    s = load_settings()
    assert s.match_threshold == 0.8 and s.detect_score_threshold == 0.9
    assert s.model_dir == Path("models")
    assert s.database_url == "postgresql://postgres:postgres@localhost:5432/faces"


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("MATCH_THRESHOLD", "0.5")
    assert load_settings().match_threshold == 0.5


def test_s3_settings_from_env(monkeypatch):
    monkeypatch.setenv("S3_ENDPOINT", "http://s3:9000")
    monkeypatch.delenv("S3_BUCKET", raising=False)
    s = load_settings()
    assert s.s3_endpoint == "http://s3:9000" and s.s3_bucket == "faces"


def test_oauth2_settings_from_env(monkeypatch):
    monkeypatch.delenv("OAUTH2_ISSUER_URI", raising=False)
    monkeypatch.delenv("OAUTH2_AUDIENCE", raising=False)
    s = load_settings()
    assert s.oauth2_issuer_uri == "" and s.oauth2_audience == ""
    monkeypatch.setenv("OAUTH2_ISSUER_URI", "https://auth.example.com")
    monkeypatch.setenv("OAUTH2_AUDIENCE", "face-api")
    s = load_settings()
    assert (s.oauth2_issuer_uri, s.oauth2_audience) == ("https://auth.example.com", "face-api")
