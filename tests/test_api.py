from pathlib import Path

import botocore.exceptions
import psycopg
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.face import DetectedFace, InvalidImage
from app.db import insert_face
from app.main import app, get_conn, get_engine, get_settings, get_store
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


class FakeStore:
    def __init__(self):
        self.objects = {}
        self.fail = None
        self.fail_delete = None

    def put(self, key, data, content_type):
        if self.fail:
            raise self.fail
        self.objects[key] = (data, content_type)

    def delete(self, key):
        if self.fail_delete:
            raise self.fail_delete
        self.objects.pop(key, None)

    def url(self, key):
        return f"http://fake-store/{key}"


def face(i, x):
    return DetectedFace(Box(x, 10, 50, 60), unit(i))


@pytest.fixture
def fake():
    return FakeEngine()


@pytest.fixture
def store_fake():
    return FakeStore()


@pytest.fixture
def client(fake, store_fake, conn):
    app.dependency_overrides[get_engine] = lambda: fake
    app.dependency_overrides[get_store] = lambda: store_fake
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


def test_register_same_user_again_replaces_the_old_face(client, fake, store_fake, conn):
    fake.faces = [face(0, 100)]
    assert register(client, "E1").status_code == 201
    (old_key,) = store_fake.objects
    fake.faces = [face(1, 200)]
    r = register(client, "E1")
    assert r.status_code == 201
    rows = conn.execute("SELECT id, image_key, box FROM face WHERE user_unique_id = 'E1'").fetchall()
    (new_key,) = store_fake.objects  # the old photo is gone
    assert new_key != old_key
    assert rows == [(r.json()["id"], new_key, {"x": 200, "y": 10, "width": 50, "height": 60})]


def test_register_replaces_every_earlier_face_of_that_user_only(client, fake, store_fake, conn):
    for i, key in enumerate(["E1/old1.jpg", "E1/old2.jpg", "E2/keep.jpg"]):
        store_fake.put(key, b"x", "image/jpeg")
        insert_face(conn, key.split("/")[0], unit(10 + i), key)
    insert_face(conn, "E1", unit(20))  # registered before photos were stored
    fake.faces = [face(0, 100)]
    assert register(client, "E1").status_code == 201
    assert conn.execute("SELECT count(*) FROM face WHERE user_unique_id = 'E1'").fetchone()[0] == 1
    assert conn.execute("SELECT count(*) FROM face WHERE user_unique_id = 'E2'").fetchone()[0] == 1
    assert sorted(k.split("/")[0] for k in store_fake.objects) == ["E1", "E2"]
    assert "E2/keep.jpg" in store_fake.objects


def test_failed_replacement_keeps_the_old_face(client, fake, store_fake, conn):
    fake.faces = [face(0, 100)]
    old_id = register(client, "E1").json()["id"]
    old_objects = dict(store_fake.objects)
    store_fake.fail = botocore.exceptions.EndpointConnectionError(endpoint_url="http://x")
    assert register(client, "E1").status_code == 503
    assert conn.execute("SELECT id FROM face WHERE user_unique_id = 'E1'").fetchall() == [(old_id,)]
    assert store_fake.objects == old_objects


def test_replacement_succeeds_even_if_old_photo_cannot_be_deleted(client, fake, store_fake, conn):
    fake.faces = [face(0, 100)]
    register(client, "E1")
    store_fake.fail_delete = botocore.exceptions.EndpointConnectionError(endpoint_url="http://x")
    r = register(client, "E1")
    assert r.status_code == 201
    assert conn.execute("SELECT id FROM face WHERE user_unique_id = 'E1'").fetchall() == [(r.json()["id"],)]


def test_search_mixed(client, fake):
    fake.faces = [face(0, 100)]
    register(client, "E1")
    fake.faces = [face(1, 300), face(0, 100)]
    r = client.post("/faces/recognize", files=IMAGE)
    assert r.status_code == 200
    faces = r.json()["faces"]
    assert [f["user_unique_id"] for f in faces] == ["E1", "unregistered face"]
    assert faces[0]["box"]["x"] == 100 and abs(faces[0]["similarity"] - 1.0) < 1e-6
    assert abs(faces[1]["similarity"]) < 1e-6


def test_search_with_no_registrations(client, fake):
    fake.faces = [face(0, 100)]
    f = client.post("/faces/recognize", files=IMAGE).json()["faces"][0]
    assert f["user_unique_id"] == "unregistered face" and f["similarity"] is None


def test_search_no_faces(client, fake):
    r = client.post("/faces/recognize", files=IMAGE)
    assert r.status_code == 200 and r.json() == {"faces": []}


ROUTES = [("/faces", {"user_unique_id": "E1"}), ("/faces/recognize", {})]


@pytest.mark.parametrize("path,data", ROUTES)
def test_invalid_image_is_400(client, fake, path, data):
    fake.error = InvalidImage("cannot decode image")
    assert client.post(path, data=data, files={"image": ("a.jpg", b"")}).status_code == 400


@pytest.mark.parametrize("path,data", ROUTES)
def test_too_large_is_413(client, path, data):
    big = b"0" * (10 * 1024 * 1024 + 1)
    assert client.post(path, data=data, files={"image": ("a.jpg", big)}).status_code == 413


def test_missing_image_field_is_422(client):
    assert client.post("/faces/recognize").status_code == 422


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_database_down_is_503(client):
    def broken():
        raise psycopg.OperationalError("connection refused")

    app.dependency_overrides[get_conn] = broken
    assert client.get("/health").status_code == 503
    assert client.post("/faces/recognize", files=IMAGE).status_code == 503


def test_register_then_search_with_real_model(engine, conn):
    """Real embeddings through pgvector and the threshold decision, at an explicit threshold."""
    from helpers import image_bytes

    app.dependency_overrides[get_engine] = lambda: engine
    app.dependency_overrides[get_store] = FakeStore
    app.dependency_overrides[get_conn] = lambda: conn
    app.dependency_overrides[get_settings] = lambda: Settings("unused", 0.5, 0.9, Path("models"))
    try:
        client = TestClient(app)
        post = lambda path, name, **kw: client.post(path, files={"image": (name, image_bytes(name))}, **kw)
        assert post("/faces", "person_a_1.jpg", data={"user_unique_id": "A"}).status_code == 201
        same = post("/faces/recognize", "person_a_2.jpg").json()["faces"]
        other = post("/faces/recognize", "person_b_1.jpg").json()["faces"]
    finally:
        app.dependency_overrides.clear()
    assert [f["user_unique_id"] for f in same] == ["A"] and same[0]["similarity"] >= 0.5
    assert [f["user_unique_id"] for f in other] == ["unregistered face"] and other[0]["similarity"] < 0.5


def test_register_stores_uploaded_image_and_box(client, fake, store_fake, conn):
    fake.faces = [face(0, 100)]
    r = client.post("/faces", data={"user_unique_id": "E1"}, files={"image": ("a.jpg", b"\xff\xd8\xffJPEG")})
    assert r.status_code == 201
    (key, (data, ctype)), = store_fake.objects.items()
    assert key.startswith("E1/") and key.endswith(".jpg")
    assert data == b"\xff\xd8\xffJPEG" and ctype == "image/jpeg"
    row = conn.execute("SELECT image_key, box FROM face WHERE id = %s", (r.json()["id"],)).fetchone()
    assert row == (key, {"x": 100, "y": 10, "width": 50, "height": 60})


def test_register_storage_down_is_503_and_leaves_no_row(client, fake, store_fake, conn):
    fake.faces = [face(0, 100)]
    store_fake.fail = botocore.exceptions.EndpointConnectionError(endpoint_url="http://x")
    r = register(client, "E1")
    assert r.status_code == 503 and r.json()["detail"] == "image storage unavailable"
    assert conn.execute("SELECT count(*) FROM face").fetchone()[0] == 0


def test_register_db_failure_removes_uploaded_image(client, fake, store_fake, monkeypatch):
    fake.faces = [face(0, 100)]

    def boom(*args, **kwargs):
        raise psycopg.OperationalError("down")

    monkeypatch.setattr("app.main.insert_face", boom)
    assert register(client, "E1").status_code == 503
    assert store_fake.objects == {}


def test_rejected_registrations_store_nothing(client, fake, store_fake):
    fake.faces = []
    assert register(client, "E1").status_code == 422
    fake.faces = [face(0, 100)]
    assert register(client, "E1").status_code == 201
    assert register(client, "E2").status_code == 409
    assert len(store_fake.objects) == 1


def test_list_faces_paged_model(client, fake, store_fake):
    for i in range(5):
        fake.faces = [face(i, 100 + i)]
        register(client, f"E{i}")
    body = client.get("/faces", params={"page": 1, "size": 2}).json()
    assert body["page"] == {"size": 2, "number": 1, "totalElements": 5, "totalPages": 3}
    assert [f["user_unique_id"] for f in body["content"]] == ["E2", "E1"]
    item = body["content"][0]
    assert set(item) == {"id", "user_unique_id", "created_at", "box", "image_url"}
    assert item["box"] == {"x": 102, "y": 10, "width": 50, "height": 60}
    assert item["image_url"] == store_fake.url(next(k for k in store_fake.objects if k.startswith("E2/")))


def test_list_faces_defaults(client):
    body = client.get("/faces").json()
    assert body == {"content": [], "page": {"size": 20, "number": 0, "totalElements": 0, "totalPages": 0}}


def test_list_faces_page_past_the_end(client, fake):
    fake.faces = [face(0, 100)]
    register(client, "E1")
    body = client.get("/faces", params={"page": 9}).json()
    assert body["content"] == [] and body["page"]["totalElements"] == 1 and body["page"]["totalPages"] == 1


def test_list_faces_row_from_before_this_change(client, conn):
    insert_face(conn, "OLD", unit(0))
    item = client.get("/faces").json()["content"][0]
    assert item["image_url"] is None and item["box"] is None


@pytest.mark.parametrize("params", [{"page": -1}, {"size": 0}, {"size": 101}, {"page": "x"}, {"page": 10**20}])
def test_list_faces_rejects_bad_paging(client, params):
    assert client.get("/faces", params=params).status_code == 422
