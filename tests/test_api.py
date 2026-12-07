from pathlib import Path

import psycopg
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.face import DetectedFace, InvalidImage
from app.main import app, get_conn, get_engine, get_settings
from app.matching import Box
from helpers import unit

IMAGE = {"image": ("a.jpg", b"x")}


class FakeEngine:
    def __init__(self):
        self.faces = []
        self.error = None

    def analyze(self, data):
        if self.error:
            raise self.error
        return self.faces


def face(i, x):
    return DetectedFace(Box(x, 10, 50, 60), unit(i))


@pytest.fixture
def fake():
    return FakeEngine()


@pytest.fixture
def client(fake, conn):
    app.dependency_overrides[get_engine] = lambda: fake
    app.dependency_overrides[get_conn] = lambda: conn
    app.dependency_overrides[get_settings] = lambda: Settings("unused", 0.8, 0.9, Path("models"))
    yield TestClient(app)  # no `with`: skips startup (model loading)
    app.dependency_overrides.clear()


def register(client, uid):
    return client.post("/faces", data={"user_unique_id": uid}, files=IMAGE)


def test_register_returns_201(client, fake):
    fake.faces = [face(0, 100)]
    r = register(client, "E1")
    assert r.status_code == 201
    body = r.json()
    assert body["user_unique_id"] == "E1" and isinstance(body["id"], int)
    assert body["box"] == {"x": 100, "y": 10, "width": 50, "height": 60}


@pytest.mark.parametrize("n", [0, 2])
def test_register_rejects_wrong_face_count(client, fake, n):
    fake.faces = [face(i, 100 * i) for i in range(n)]
    r = register(client, "E1")
    assert r.status_code == 422
    assert r.json()["detail"] == f"expected exactly 1 face, found {n}"


def test_register_strips_and_validates_id(client, fake):
    fake.faces = [face(0, 100)]
    assert register(client, "  E1  ").json()["user_unique_id"] == "E1"
    assert register(client, "   ").status_code == 422
    assert register(client, "x" * 256).status_code == 422
    fake.faces = [face(1, 100)]  # a different face, so it does not conflict with E1
    assert register(client, "x" * 255).status_code == 201


def test_register_conflict_with_other_user(client, fake):
    fake.faces = [face(0, 100)]
    assert register(client, "E1").status_code == 201
    r = register(client, "E2")
    assert r.status_code == 409
    assert r.json()["detail"] == "face already registered as another user"
    assert "E1" not in r.text


def test_register_same_user_again_is_allowed(client, fake):
    fake.faces = [face(0, 100)]
    for _ in range(2):
        assert register(client, "E1").status_code == 201


def test_search_mixed(client, fake):
    fake.faces = [face(0, 100)]
    register(client, "E1")
    fake.faces = [face(1, 300), face(0, 100)]
    r = client.post("/faces/search", files=IMAGE)
    assert r.status_code == 200
    faces = r.json()["faces"]
    assert [f["user_unique_id"] for f in faces] == ["E1", "unregistered face"]
    assert faces[0]["box"]["x"] == 100 and abs(faces[0]["similarity"] - 1.0) < 1e-6
    assert abs(faces[1]["similarity"]) < 1e-6


def test_search_with_no_registrations(client, fake):
    fake.faces = [face(0, 100)]
    f = client.post("/faces/search", files=IMAGE).json()["faces"][0]
    assert f["user_unique_id"] == "unregistered face" and f["similarity"] is None


def test_search_no_faces(client, fake):
    r = client.post("/faces/search", files=IMAGE)
    assert r.status_code == 200 and r.json() == {"faces": []}


ROUTES = [("/faces", {"user_unique_id": "E1"}), ("/faces/search", {})]


@pytest.mark.parametrize("path,data", ROUTES)
def test_invalid_image_is_400(client, fake, path, data):
    fake.error = InvalidImage("cannot decode image")
    assert client.post(path, data=data, files={"image": ("a.jpg", b"")}).status_code == 400


@pytest.mark.parametrize("path,data", ROUTES)
def test_too_large_is_413(client, path, data):
    big = b"0" * (10 * 1024 * 1024 + 1)
    assert client.post(path, data=data, files={"image": ("a.jpg", big)}).status_code == 413


def test_missing_image_field_is_422(client):
    assert client.post("/faces/search").status_code == 422


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_database_down_is_503(client):
    def broken():
        raise psycopg.OperationalError("connection refused")

    app.dependency_overrides[get_conn] = broken
    assert client.get("/health").status_code == 503
    assert client.post("/faces/search", files=IMAGE).status_code == 503


def test_register_then_search_with_real_model(engine, conn):
    """Real embeddings through pgvector and the threshold decision, at an explicit threshold."""
    from helpers import image_bytes

    app.dependency_overrides[get_engine] = lambda: engine
    app.dependency_overrides[get_conn] = lambda: conn
    app.dependency_overrides[get_settings] = lambda: Settings("unused", 0.5, 0.9, Path("models"))
    try:
        client = TestClient(app)
        post = lambda path, name, **kw: client.post(path, files={"image": (name, image_bytes(name))}, **kw)
        assert post("/faces", "person_a_1.jpg", data={"user_unique_id": "A"}).status_code == 201
        same = post("/faces/search", "person_a_2.jpg").json()["faces"]
        other = post("/faces/search", "person_b_1.jpg").json()["faces"]
    finally:
        app.dependency_overrides.clear()
    assert [f["user_unique_id"] for f in same] == ["A"] and same[0]["similarity"] >= 0.5
    assert [f["user_unique_id"] for f in other] == ["unregistered face"] and other[0]["similarity"] < 0.5
