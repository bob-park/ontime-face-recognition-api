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
