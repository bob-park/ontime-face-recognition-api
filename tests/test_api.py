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


def test_register_same_user_again_is_allowed(client, fake):
    fake.faces = [face(0, 100)]
    for _ in range(2):
        assert register(client, "E1").status_code == 201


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


def test_register_keys_are_unique(client, fake, store_fake):
    fake.faces = [face(0, 100)]
    register(client, "E1")
    register(client, "E1")
    assert len(store_fake.objects) == 2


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


def register_many(client, fake, users):
    ids = []
    for i, uid in enumerate(users):
        fake.faces = [face(i, 100 + i)]
        ids.append(register(client, uid).json()["id"])
    return ids


def test_list_faces_of_one_user(client, fake, store_fake):
    ids = register_many(client, fake, ["A", "B", "A", "A"])
    body = client.get("/users/A/faces", params={"size": 2}).json()
    assert body["page"] == {"size": 2, "number": 0, "totalElements": 3, "totalPages": 2}
    assert [f["id"] for f in body["content"]] == [ids[3], ids[2]]
    item = body["content"][0]
    assert set(item) == {"id", "user_unique_id", "created_at", "box", "image_url"}
    assert item["user_unique_id"] == "A" and item["image_url"].startswith("http://fake-store/A/")
    assert [f["id"] for f in client.get("/users/A/faces", params={"size": 2, "page": 1}).json()["content"]] == [ids[0]]


def test_list_faces_of_unknown_user_is_empty(client):
    body = client.get("/users/nobody/faces").json()
    assert body == {"content": [], "page": {"size": 20, "number": 0, "totalElements": 0, "totalPages": 0}}


@pytest.mark.parametrize("uid", ["한글 사번", "dept/E1", "a b"])
def test_list_faces_of_user_with_unusual_id(client, fake, uid):
    register_many(client, fake, [uid, "other"])
    body = client.get(f"/users/{uid}/faces").json()
    assert [f["user_unique_id"] for f in body["content"]] == [uid]


def test_user_faces_rejects_bad_paging(client):
    assert client.get("/users/A/faces", params={"size": 0}).status_code == 422


def test_delete_one_face(client, fake, store_fake, conn):
    ids = register_many(client, fake, ["A", "A", "B"])
    r = client.delete(f"/users/A/faces/{ids[0]}")
    assert r.status_code == 204 and r.content == b""
    assert [f["id"] for f in client.get("/users/A/faces").json()["content"]] == [ids[1]]
    assert client.get("/faces").json()["page"]["totalElements"] == 2
    assert sorted(k.split("/")[0] for k in store_fake.objects) == ["A", "B"]  # its photo is gone too
    fake.faces = [face(0, 100)]  # the deleted face is no longer recognised
    assert client.post("/faces/recognize", files=IMAGE).json()["faces"][0]["user_unique_id"] == "unregistered face"


def test_delete_face_of_another_user_is_404(client, fake, store_fake):
    ids = register_many(client, fake, ["A", "B"])
    r = client.delete(f"/users/B/faces/{ids[0]}")
    assert r.status_code == 404 and r.json()["detail"] == "face not found"
    assert len(store_fake.objects) == 2 and client.get("/faces").json()["page"]["totalElements"] == 2


@pytest.mark.parametrize("face_id", ["999999999", "0", "-1", "abc", str(10**30)])
def test_delete_missing_or_invalid_face(client, face_id):
    assert client.delete(f"/users/A/faces/{face_id}").status_code in (404, 422)
    assert client.delete("/users/A/faces/999999999").status_code == 404


def test_delete_twice_is_404(client, fake):
    (fid,) = register_many(client, fake, ["A"])
    assert client.delete(f"/users/A/faces/{fid}").status_code == 204
    assert client.delete(f"/users/A/faces/{fid}").status_code == 404


def test_delete_face_registered_without_photo(client, conn):
    fid = insert_face(conn, "OLD", unit(0))
    assert client.delete(f"/users/OLD/faces/{fid}").status_code == 204


def test_delete_keeps_the_face_when_storage_is_down(client, fake, store_fake):
    (fid,) = register_many(client, fake, ["A"])
    store_fake.fail_delete = botocore.exceptions.EndpointConnectionError(endpoint_url="http://x")
    assert client.delete(f"/users/A/faces/{fid}").status_code == 503
    assert client.get("/users/A/faces").json()["page"]["totalElements"] == 1  # can be retried
    store_fake.fail_delete = None
    assert client.delete(f"/users/A/faces/{fid}").status_code == 204
    assert store_fake.objects == {}
