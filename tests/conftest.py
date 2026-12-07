from pathlib import Path

import pytest

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


@pytest.fixture(scope="session")
def engine():
    from app.face import FaceEngine

    try:
        return FaceEngine(MODEL_DIR, 0.9)
    except FileNotFoundError as e:
        pytest.skip(str(e))
