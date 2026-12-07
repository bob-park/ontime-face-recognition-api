# 얼굴 사진 저장과 전체 조회 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 등록 시 사진을 rustfs에 저장하고, presigned URL과 얼굴 좌표가 붙은 페이징 조회 API(`GET /faces`)를 추가한다.

**Architecture:** `boto3`를 감싼 작은 `ImageStore`를 FastAPI 의존성으로 주입한다. `face` 테이블에 `image_key`, `box`를 추가하고, 조회는 `LIMIT/OFFSET` + `count(*)`로 Spring `PagedModel` 형태를 만든다.

**Tech Stack:** 기존 스택 + `boto3`

**Spec:** `docs/superpowers/specs/2026-12-07-face-recognition-api-design.md`의 "수정 1"

## Global Constraints

- 브랜치 `feature/face-recognition-api`에 이어서 커밋한다.
- 추가하는 런타임 의존성은 `boto3`뿐이다.
- 접근 키는 `.env`에만 쓴다. 커밋되는 파일(`.env.example`, README, 테스트)에는 넣지 않는다.
- `POST /faces`, `POST /faces/search`의 기존 응답 형태를 바꾸지 않는다.
- presigned URL 유효 시간 3600초. `size` 기본 20, 범위 1~100. `page`는 0부터.
- 실제 rustfs에 쓰는 테스트는 `test/` 접두사 키만 쓰고 끝나면 지운다.

## Review Focus

1. **rustfs가 내려가 있을 때 등록**: `503`이고 DB에 행이 남지 않아야 한다. → Task 2
2. **DB 저장 실패 시**: 올린 사진이 남지 않아야 한다. → Task 2
3. **범위를 넘는 `page`**: 에러가 아니라 빈 `content`와 올바른 `totalElements`. → Task 3
4. **이 수정 전에 등록된 행**: 조회에서 `image_url`, `box`가 `null`, 에러 없음. → Task 3
5. **`user_unique_id`에 `/`, 공백, 한글이 있을 때**: 올린 키와 presigned URL이 같은 객체를 가리켜 실제로 받아진다. → Task 1

---

### Task 1: 설정과 `ImageStore`

**Files:** Modify `pyproject.toml`, `uv.lock`, `app/config.py`, `.env.example`, `tests/conftest.py`, `tests/test_environment.py` · Create `app/storage.py`, `tests/test_storage.py`

**Interfaces — Produces:**
- `Settings`에 필드 추가(끝에, 기본값 있음): `s3_endpoint: str = ""`, `s3_bucket: str = "faces"`, `s3_access_key: str = ""`, `s3_secret_key: str = ""`. `load_settings`가 `S3_ENDPOINT`, `S3_BUCKET`, `S3_ACCESS_KEY`, `S3_SECRET_KEY`에서 읽는다.
- `app.storage.StorageNotConfigured(RuntimeError)`
- `app.storage.ImageStore(endpoint: str, bucket: str, access_key: str, secret_key: str)` — 빈 값이 있으면 없는 환경 변수 이름을 담은 `StorageNotConfigured`
  - `put(key: str, data: bytes, content_type: str) -> None`
  - `delete(key: str) -> None`
  - `url(key: str) -> str` — presigned GET, 3600초
- `app.storage.image_type(data: bytes) -> tuple[str, str]` — `("jpg", "image/jpeg")`, `("png", "image/png")`, 그 외 `("bin", "application/octet-stream")`
- `tests/conftest.py`: fixture `store` — 설정이 없거나 버킷에 접근할 수 없으면 skip

- [ ] **Step 1:** `uv add boto3`
- [ ] **Step 2: 실패하는 테스트 작성**

```python
# tests/test_storage.py
def test_image_type():
    assert image_type(b"\xff\xd8\xff\xe0rest") == ("jpg", "image/jpeg")
    assert image_type(b"\x89PNG\r\n\x1a\nrest") == ("png", "image/png")
    assert image_type(b"hello") == ("bin", "application/octet-stream")

def test_missing_settings_are_named():
    with pytest.raises(StorageNotConfigured, match="S3_ENDPOINT.*S3_SECRET_KEY"):
        ImageStore("", "faces", "key", "")

@pytest.mark.parametrize("name", ["plain", "with/slash", "with space", "한글"])
def test_put_url_delete_roundtrip(store, name):       # Review Focus 5
    key = f"test/{name}/{uuid4().hex}.jpg"
    store.put(key, b"jpeg-bytes", "image/jpeg")
    try:
        r = httpx.get(store.url(key))
        assert r.status_code == 200 and r.content == b"jpeg-bytes"
        assert r.headers["content-type"] == "image/jpeg"
    finally:
        store.delete(key)
    assert httpx.get(store.url(key)).status_code == 404

def test_url_expires_in_an_hour(store):
    assert "X-Amz-Expires=3600" in store.url("test/x.jpg")

# tests/test_environment.py 에 추가
def test_s3_settings_from_env(monkeypatch):
    monkeypatch.setenv("S3_ENDPOINT", "http://s3:9000"); monkeypatch.delenv("S3_BUCKET", raising=False)
    s = load_settings()
    assert s.s3_endpoint == "http://s3:9000" and s.s3_bucket == "faces"
```

- [ ] **Step 3:** 실패 확인 → `app/storage.py`, `app/config.py` 구현. boto3 클라이언트: `endpoint_url`, `region_name="us-east-1"`, `Config(signature_version="s3v4", s3={"addressing_style": "path"})`.
- [ ] **Step 4:** `.env`에 실제 값, `.env.example`에 자리표시자 추가 → `uv run pytest -q` 전체 통과, 저장소 테스트 skip 없음.
- [ ] **Step 5:** Commit — `feat: add S3 image store`

### Task 2: 등록 시 사진과 좌표 저장

**Files:** Modify `app/db.py`, `app/main.py`, `tests/test_db.py`, `tests/test_api.py`

**Interfaces:**
- Consumes: `ImageStore`, `image_type`, `StorageNotConfigured`, `Box`
- Produces:
  - `init_schema`가 `image_key text`, `box jsonb` 컬럼을 추가한다
  - `insert_face(conn, user_unique_id: str, embedding: np.ndarray, image_key: str | None = None, box: Box | None = None) -> int`
  - `app.main.get_store(request) -> ImageStore` 의존성. lifespan이 `app.state.store`를 만들고, `StorageNotConfigured`면 메시지를 내고 시작하지 않는다.
  - `botocore.exceptions.BotoCoreError`, `ClientError` → `503 {"detail": "image storage unavailable"}`

- [ ] **Step 1: 실패하는 테스트 작성** — `tests/test_api.py`에 `FakeStore`(`objects: dict[str, tuple[bytes, str]]`, `fail: Exception | None`; `put/delete/url`)를 만들고 fixture `store_fake`로 내놓으며 `client` fixture에서 `get_store`를 바꾼다.

```python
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
    register(client, "E1"); register(client, "E1")
    assert len(store_fake.objects) == 2

def test_register_storage_down_is_503_and_leaves_no_row(client, fake, store_fake, conn):   # Review Focus 1
    fake.faces = [face(0, 100)]
    store_fake.fail = botocore.exceptions.EndpointConnectionError(endpoint_url="http://x")
    r = register(client, "E1")
    assert r.status_code == 503 and r.json()["detail"] == "image storage unavailable"
    assert conn.execute("SELECT count(*) FROM face").fetchone()[0] == 0

def test_register_db_failure_removes_uploaded_image(client, fake, store_fake, monkeypatch):  # Review Focus 2
    fake.faces = [face(0, 100)]
    def boom(*a, **k): raise psycopg.OperationalError("down")
    monkeypatch.setattr("app.main.insert_face", boom)
    assert register(client, "E1").status_code == 503
    assert store_fake.objects == {}

def test_rejected_registrations_store_nothing(client, fake, store_fake):
    fake.faces = []                      # 422
    register(client, "E1")
    fake.faces = [face(0, 100)]
    register(client, "E1"); register(client, "E2")   # 두 번째는 409
    assert len(store_fake.objects) == 1

# tests/test_db.py
def test_insert_face_records_image_key_and_box(conn):
    fid = insert_face(conn, "E1", unit(0), "E1/abc.jpg", Box(1, 2, 3, 4))
    row = conn.execute("SELECT image_key, box FROM face WHERE id = %s", (fid,)).fetchone()
    assert row == ("E1/abc.jpg", {"x": 1, "y": 2, "width": 3, "height": 4})
```

- [ ] **Step 2:** 실패 확인 → 구현 → `uv run pytest -q` 전체 통과.
- [ ] **Step 3:** Commit — `feat: store the uploaded photo and face box when registering`

### Task 3: 전체 조회 API

**Files:** Modify `app/db.py`, `app/main.py`, `tests/test_db.py`, `tests/test_api.py`, `README.md`

**Interfaces — Produces:**
- `list_faces(conn, limit: int, offset: int) -> list[tuple[int, str, datetime, str | None, dict | None]]` — `(id, user_unique_id, created_at, image_key, box)`, `id` 내림차순
- `count_faces(conn) -> int`
- `GET /faces?page=&size=` — 스펙의 응답 형태

- [ ] **Step 1: 실패하는 테스트 작성**

```python
# tests/test_db.py
def test_list_faces_newest_first_with_paging(conn):
    ids = [insert_face(conn, f"E{i}", unit(i), f"k{i}", Box(i, 0, 1, 1)) for i in range(5)]
    assert count_faces(conn) == 5
    assert [r[0] for r in list_faces(conn, 2, 0)] == [ids[4], ids[3]]
    assert [r[0] for r in list_faces(conn, 2, 4)] == [ids[0]]
    assert list_faces(conn, 2, 6) == []
    row = list_faces(conn, 1, 0)[0]
    assert row[1] == "E4" and row[3] == "k4" and row[2].tzinfo is not None
    assert row[4] == {"x": 4, "y": 0, "width": 1, "height": 1}

# tests/test_api.py
def test_list_faces_paged_model(client, fake, store_fake):
    for i in range(5):
        fake.faces = [face(i, 100 + i)]; register(client, f"E{i}")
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

def test_list_faces_page_past_the_end(client, fake):          # Review Focus 3
    fake.faces = [face(0, 100)]; register(client, "E1")
    body = client.get("/faces", params={"page": 9}).json()
    assert body["content"] == [] and body["page"]["totalElements"] == 1 and body["page"]["totalPages"] == 1

def test_list_faces_row_from_before_this_change(client, conn):   # Review Focus 4
    insert_face(conn, "OLD", unit(0))
    item = client.get("/faces").json()["content"][0]
    assert item["image_url"] is None and item["box"] is None

@pytest.mark.parametrize("params", [{"page": -1}, {"size": 0}, {"size": 101}, {"page": "x"}])
def test_list_faces_rejects_bad_paging(client, params):
    assert client.get("/faces", params=params).status_code == 422
```

- [ ] **Step 2:** 실패 확인 → 구현 → `uv run pytest -q` 전체 통과.
- [ ] **Step 3: 실제 서버 확인** — 서버를 띄워 `person_a_1.jpg` 등록 → `GET /faces` → 응답의 `image_url`을 `curl`로 받아 원본 파일과 바이트가 같은지 비교 → 확인용 행과 객체 삭제.
- [ ] **Step 4:** README에 `GET /faces`, S3 환경 변수, 사진 저장 사실, 인증 없는 조회 API의 위험, 잘못 등록된 얼굴을 지울 때 rustfs 객체도 지워야 함을 반영.
- [ ] **Step 5:** Commit — `feat: add paged face listing with presigned image URLs`
