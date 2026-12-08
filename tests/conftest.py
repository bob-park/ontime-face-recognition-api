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


@pytest.fixture
def conn():
    """A connection whose work (schema included) is rolled back after the test."""
    import psycopg
    from pgvector.psycopg import register_vector

    from app.config import load_settings
    from app.db import init_schema

    try:
        c = psycopg.connect(load_settings().database_url, connect_timeout=3)
    except psycopg.OperationalError as e:
        pytest.skip(f"database not reachable: {e}")
    try:
        init_schema(c)
        register_vector(c)
        c.execute("DELETE FROM face")  # rolled back: hides dev data from the test
        yield c
    finally:
        c.rollback()
        c.close()


@pytest.fixture(scope="session")
def store():
    """The real image store; skipped when it is not configured or not reachable."""
    import botocore.exceptions

    from app.config import load_settings
    from app.storage import ImageStore, StorageNotConfigured

    s = load_settings()
    try:
        store = ImageStore(s.s3_endpoint, s.s3_bucket, s.s3_access_key, s.s3_secret_key)
        store.check()
    except (StorageNotConfigured, botocore.exceptions.BotoCoreError, botocore.exceptions.ClientError) as e:
        pytest.skip(f"image store not available: {e}")
    return store
