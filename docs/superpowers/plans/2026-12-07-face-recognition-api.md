# 얼굴 인식 API Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 근태용 얼굴 등록 API(`POST /faces`)와 얼굴 찾기 API(`POST /faces/search`)를 만든다.

**Architecture:** FastAPI 앱 하나. 이미지 → YuNet 검출 → 5점 정렬 → AuraFace 임베딩(`onnxruntime`) → pgvector 코사인 유사도로 가장 가까운 등록 1건 조회. 판정 로직(임계값, 중복 ID, 정렬)은 모델·DB와 무관한 순수 함수로 분리한다.

**Tech Stack:** Python 3.14, uv, FastAPI, uvicorn, opencv-python-headless, onnxruntime, psycopg 3, pgvector, pytest

**Spec:** `docs/superpowers/specs/2026-12-07-face-recognition-api-design.md`

## Global Constraints

- 브랜치 `feature/face-recognition-api`에서 작업한다.
- Python 3.14 (`requires-python = ">=3.14,<3.15"`). `mise`가 Python·uv 버전을 고정하고 `uv`가 `pyproject.toml` + `uv.lock`으로 의존성을 관리한다. 모든 명령은 `uv run ...`으로 실행한다.
- 런타임 의존성은 `fastapi`, `uvicorn`, `opencv-python-headless`, `onnxruntime`, `pgvector`, `psycopg[binary]`, `numpy`, `python-multipart`뿐이다. 개발 의존성은 `pytest`, `httpx`, `pillow`뿐이다. 그 밖의 패키지는 추가하지 않는다.
- ORM, 마이그레이션 도구, 벡터 인덱스, 인증, 삭제 API, 원본 이미지 저장, 앱용 Dockerfile은 만들지 않는다.
- 미등록 얼굴의 `user_unique_id` 값은 정확히 `unregistered face`.
- `MATCH_THRESHOLD` 기본값 `0.8`, `DETECT_SCORE_THRESHOLD` 기본값 `0.9`, `MODEL_DIR` 기본값 `models`, 업로드 한도 10MB.
- 모델 파일은 커밋하지 않는다(`models/`는 gitignore).
- 모델이나 DB가 필요한 테스트는 없으면 `pytest.skip`으로 건너뛴다. 단, 이 계획을 실행하는 동안에는 모델을 내려받고 DB를 띄워서 건너뛰는 테스트가 없게 한다.

## Review Focus

1. **큰 사진**(예: 4000×3000, 얼굴이 화면을 크게 차지): 얼굴이 검출되고 `box`가 원본 좌표여야 한다. → Task 3
2. **EXIF 회전된 JPEG**(태블릿 세로 촬영): 얼굴이 검출되고 `box`가 회전 적용 후 좌표여야 한다. → Task 3
3. **빈 파일·이미지가 아닌 바이트**: `400`이어야 하고 500이 나면 안 된다. → Task 3, Task 5
4. **등록이 한 건도 없는 DB에서 찾기**: 에러 없이 `unregistered face`, `similarity: null`. → Task 4, Task 5
5. **같은 ID로 같은 사람을 다시 등록**: `409`가 아니라 `201`이어야 한다. → Task 5

## 파일 구성

| 파일 | 책임 |
|---|---|
| `mise.toml`, `pyproject.toml`, `uv.lock` | 도구·의존성 |
| `docker-compose.yml` | 개발용 pgvector Postgres |
| `scripts/download_models.py` | 모델 2개 내려받기 |
| `app/config.py` | 환경 변수 → `Settings` |
| `app/matching.py` | 순수 로직: `Box`, `clip_box`, `resolve_matches` |
| `app/face.py` | `FaceEngine`: 디코드·검출·정렬·임베딩 |
| `app/db.py` | 스키마 생성, 등록, 최근접 조회 |
| `app/main.py` | 라우트, 시작 처리, 에러 응답 |
| `tests/` | 아래 각 Task 참조 |
| `README.md` | 설치·실행·임계값 조정·잘못된 등록 삭제 방법 |

---

### Task 1: 프로젝트 뼈대와 환경 확인

**Files:**
- Modify: `mise.toml`, `.gitignore`
- Create: `pyproject.toml`, `uv.lock`, `docker-compose.yml`, `scripts/download_models.py`, `app/__init__.py`, `app/config.py`, `tests/test_environment.py`

**Interfaces:**
- Produces:
  - `app.config.Settings` (frozen dataclass): `database_url: str`, `match_threshold: float`, `detect_score_threshold: float`, `model_dir: pathlib.Path`
  - `app.config.load_settings() -> Settings` — 환경 변수 `DATABASE_URL`(기본 `postgresql://postgres:postgres@localhost:5432/faces`), `MATCH_THRESHOLD`(0.8), `DETECT_SCORE_THRESHOLD`(0.9), `MODEL_DIR`(`models`)
  - 모델 파일 이름: `models/glintr100.onnx`, `models/face_detection_yunet_2023mar.onnx`
  - `app.config.MAX_UPLOAD_BYTES = 10 * 1024 * 1024`

- [ ] **Step 1: 도구와 의존성 설정**

`mise.toml`의 `python`을 `'3.14'`로 바꾸고(`uv` 줄은 그대로) `mise install`.

```bash
uv init --bare --python 3.14
uv add fastapi uvicorn opencv-python-headless onnxruntime pgvector "psycopg[binary]" numpy python-multipart
uv add --dev pytest httpx pillow
```

`pyproject.toml`에 `requires-python = ">=3.14,<3.15"`와 아래를 넣는다.

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["."]
```

`.gitignore`에 `models/`를 추가한다.

- [ ] **Step 2: `docker-compose.yml` 작성 후 DB 띄우기**

서비스 `db`: 이미지 `pgvector/pgvector:pg17`, `POSTGRES_PASSWORD=postgres`, `POSTGRES_DB=faces`, 포트 `5432:5432`, 이름 있는 볼륨.

Run: `docker compose up -d && docker compose exec db pg_isready -U postgres`
Expected: `accepting connections`

- [ ] **Step 3: `scripts/download_models.py` 작성 후 실행**

표준 라이브러리 `urllib`만 쓴다. 이미 있는 파일은 건너뛰고, 임시 파일로 받은 뒤 이름을 바꾼다.

- `https://huggingface.co/fal/AuraFace-v1/resolve/main/glintr100.onnx` → `models/glintr100.onnx`
- `https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx` → `models/face_detection_yunet_2023mar.onnx`

Run: `uv run python scripts/download_models.py && ls -la models/`
Expected: 두 파일이 있고 `glintr100.onnx`는 약 250MB.

- [ ] **Step 4: 환경 확인 테스트 작성** (`tests/test_environment.py`)

```python
def test_opencv_has_yunet():
    assert hasattr(cv2, "FaceDetectorYN")

def test_auraface_model_shape():          # 모델 없으면 skip
    s = ort.InferenceSession(str(MODEL_DIR / "glintr100.onnx"), providers=["CPUExecutionProvider"])
    assert s.get_inputs()[0].shape[1:] == [3, 112, 112]
    assert s.get_outputs()[0].shape[-1] == 512

def test_settings_defaults(monkeypatch):  # 관련 환경 변수를 모두 delenv 한 뒤
    s = load_settings()
    assert s.match_threshold == 0.8 and s.detect_score_threshold == 0.9
    assert s.model_dir == Path("models")

def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("MATCH_THRESHOLD", "0.5")
    assert load_settings().match_threshold == 0.5
```

- [ ] **Step 5: `app/config.py` 구현 후 테스트 실행**

Run: `uv run pytest tests/test_environment.py -v`
Expected: 4 passed, skip 없음.

`test_opencv_has_yunet`이 실패하면 멈추고 보고한다(스펙의 전제가 깨진 것이므로 `opencv-python-headless` 버전을 내리는 결정이 필요하다).

- [ ] **Step 6: Commit** — `chore: scaffold project with uv, compose db, model download`

---

### Task 2: 판정 로직 (순수 함수)

**Files:**
- Create: `app/matching.py`, `tests/test_matching.py`

**Interfaces:**
- Produces:
  - `UNREGISTERED = "unregistered face"`
  - `Box` (frozen dataclass): `x: int, y: int, width: int, height: int`
  - `clip_box(x: float, y: float, w: float, h: float, img_w: int, img_h: int) -> Box` — 반올림한 뒤 이미지 안으로 자른다
  - `Candidate` (dataclass): `box: Box`, `user_unique_id: str | None`, `similarity: float | None` — 그 얼굴과 가장 가까운 등록(없으면 둘 다 `None`)
  - `resolve_matches(candidates: list[Candidate], threshold: float) -> list[dict]` — 각 항목 `{"user_unique_id": str, "similarity": float | None, "box": {"x","y","width","height"}}`

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def test_clip_box_inside():
    assert clip_box(10.4, 20.6, 100.0, 50.0, 640, 480) == Box(10, 21, 100, 50)

def test_clip_box_cuts_at_edges():
    assert clip_box(-10, -5, 50, 50, 640, 480) == Box(0, 0, 40, 45)
    assert clip_box(600, 450, 100, 100, 640, 480) == Box(600, 450, 40, 30)

B1, B2, B3 = Box(300, 0, 10, 10), Box(100, 0, 10, 10), Box(200, 0, 10, 10)

def test_at_threshold_is_match():
    r = resolve_matches([Candidate(B1, "E1", 0.8)], 0.8)
    assert r == [{"user_unique_id": "E1", "similarity": 0.8,
                  "box": {"x": 300, "y": 0, "width": 10, "height": 10}}]

def test_below_threshold_is_unregistered_but_keeps_similarity():
    r = resolve_matches([Candidate(B1, "E1", 0.79)], 0.8)
    assert r[0]["user_unique_id"] == "unregistered face" and r[0]["similarity"] == 0.79

def test_no_registrations_gives_null_similarity():
    r = resolve_matches([Candidate(B1, None, None)], 0.8)
    assert r[0]["user_unique_id"] == "unregistered face" and r[0]["similarity"] is None

def test_same_id_twice_keeps_only_best():
    r = resolve_matches([Candidate(B1, "E1", 0.85), Candidate(B2, "E1", 0.95)], 0.8)
    assert [f["user_unique_id"] for f in r] == ["E1", "unregistered face"]   # x=100이 0.95
    assert [f["similarity"] for f in r] == [0.95, 0.85]

def test_sorted_left_to_right():
    r = resolve_matches([Candidate(B1, "A", 0.9), Candidate(B2, "B", 0.9), Candidate(B3, "C", 0.9)], 0.8)
    assert [f["box"]["x"] for f in r] == [100, 200, 300]

def test_empty():
    assert resolve_matches([], 0.8) == []
```

- [ ] **Step 2: 실패 확인** — Run: `uv run pytest tests/test_matching.py -v` / Expected: ImportError로 FAIL
- [ ] **Step 3: `app/matching.py` 구현** — `similarity`는 반올림하지 않고 그대로 넣는다.
- [ ] **Step 4: 통과 확인** — Expected: 8 passed
- [ ] **Step 5: Commit** — `feat: add match resolution logic`

---

### Task 3: 얼굴 처리 (`FaceEngine`)

**Files:**
- Create: `app/face.py`, `tests/test_face.py`, `tests/conftest.py`, `tests/images/person_a_1.jpg`, `tests/images/person_a_2.jpg`, `tests/images/person_b_1.jpg`, `tests/images/SOURCES.md`

**Interfaces:**
- Consumes: `Settings`, `Box`, `clip_box`
- Produces:
  - `class InvalidImage(ValueError)`
  - `DetectedFace` (dataclass): `box: Box`, `embedding: np.ndarray` (float32, shape `(512,)`, L2 정규화)
  - `class FaceEngine`:
    - `__init__(self, model_dir: Path, score_threshold: float)` — 모델 파일이 없으면 `FileNotFoundError`. 메시지에 없는 파일 경로와 `uv run python scripts/download_models.py`를 넣는다.
    - `analyze(self, data: bytes) -> list[DetectedFace]` — 디코드 실패(빈 바이트 포함) 시 `InvalidImage`
  - `tests/conftest.py`: 세션 fixture `engine`(모델 없으면 skip), 헬퍼 `image_bytes(name: str) -> bytes`

- [ ] **Step 1: 테스트 이미지 준비**

Wikimedia Commons의 퍼블릭 도메인 NASA 우주비행사 공식 초상 사진에서, 같은 사람의 서로 다른 사진 2장(`person_a_1`, `person_a_2`)과 다른 사람 1장(`person_b_1`)을 고른다. 긴 변 800px 이하 JPEG로 줄여 저장하고, `SOURCES.md`에 원본 URL과 라이선스를 적는다. 각 사진에는 얼굴이 하나만 있어야 한다.

- [ ] **Step 2: 실패하는 테스트 작성** (`tests/test_face.py`)

```python
def sim(a, b): return float(a.embedding @ b.embedding)

def test_single_face(engine):
    faces = engine.analyze(image_bytes("person_a_1.jpg"))
    assert len(faces) == 1
    e = faces[0].embedding
    assert e.shape == (512,) and e.dtype == np.float32
    assert abs(float(np.linalg.norm(e)) - 1.0) < 1e-4

def test_same_person_scores_higher_than_different(engine):
    a1, a2, b = (engine.analyze(image_bytes(n))[0] for n in
                 ("person_a_1.jpg", "person_a_2.jpg", "person_b_1.jpg"))
    print(f"same={sim(a1, a2):.3f} different={sim(a1, b):.3f}")   # README에 옮겨 적는다
    assert sim(a1, a2) > sim(a1, b) + 0.2
    assert sim(a1, b) < 0.3

def test_two_faces_with_boxes_in_original_coordinates(engine):
    # person_a_1과 person_b_1을 같은 높이로 맞춰 가로로 이어 붙인 이미지
    faces = engine.analyze(side_by_side("person_a_1.jpg", "person_b_1.jpg"))
    assert len(faces) == 2
    left, right = sorted(faces, key=lambda f: f.box.x)
    assert left.box.x + left.box.width <= LEFT_WIDTH < right.box.x + right.box.width

def test_no_face(engine):
    assert engine.analyze(encode_jpeg(np.zeros((480, 640, 3), np.uint8))) == []

@pytest.mark.parametrize("data", [b"", b"not an image", b"%PDF-1.7 ..."])
def test_invalid_bytes(engine, data):
    with pytest.raises(InvalidImage):
        engine.analyze(data)

def test_large_image(engine):          # Review Focus 1
    small = engine.analyze(image_bytes("person_a_1.jpg"))[0]
    big = engine.analyze(upscaled("person_a_1.jpg", 5))    # cv2.resize로 5배
    assert len(big) == 1
    assert abs(big[0].box.x - small.box.x * 5) < small.box.width      # 원본 좌표
    assert float(big[0].embedding @ small.embedding) > 0.8

def test_exif_rotated_jpeg(engine):    # Review Focus 2
    # Pillow로 person_a_1을 90도 돌려 저장하고 EXIF Orientation(0x0112)=6을 넣는다.
    # 뷰어에서 바로 서 보이는 사진이다.
    upright = engine.analyze(image_bytes("person_a_1.jpg"))[0]
    faces = engine.analyze(exif_rotated("person_a_1.jpg"))
    assert len(faces) == 1
    assert float(faces[0].embedding @ upright.embedding) > 0.8
    assert abs(faces[0].box.x - upright.box.x) < upright.box.width

def test_rgba_png(engine):
    assert len(engine.analyze(as_rgba_png("person_a_1.jpg"))) == 1

def test_missing_model_names_file_and_script(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_models.py"):
        FaceEngine(tmp_path, 0.9)
```

- [ ] **Step 3: 실패 확인** — Run: `uv run pytest tests/test_face.py -v` / Expected: ImportError로 FAIL

- [ ] **Step 4: `app/face.py` 구현**

테스트가 정해 주지 않는 부분:

```python
ARCFACE_TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                             [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)
DETECT_MAX_SIDE = 640   # YuNet은 아주 큰 얼굴을 놓친다: 줄여서 검출하고 좌표를 되돌린다
```

- 디코드: `cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)` (EXIF 회전 적용, 항상 3채널). `None`이면 `InvalidImage`.
- 검출: 긴 변이 `DETECT_MAX_SIDE`보다 크면 비율을 유지해 줄인 사본에서 검출하고, 상자와 5개 점에 `1/scale`을 곱해 원본 좌표로 되돌린다. `cv2.FaceDetectorYN.create(model, "", (320, 320), score_threshold, 0.3, 5000)`, 이미지마다 `setInputSize((w, h))`. 결과 행은 `x, y, w, h, 점 5개(x,y), score`이고 얼굴이 없으면 `None`이다.
- 정렬: `cv2.estimateAffinePartial2D(landmarks, ARCFACE_TEMPLATE, method=cv2.LMEDS)` → `cv2.warpAffine(원본, M, (112, 112))`. 줄인 사본이 아니라 원본에서 자른다.
- 임베딩: `cv2.dnn.blobFromImage(aligned, 1/127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)` → `session.run` → L2 정규화.
- `analyze` 전체를 `threading.Lock` 하나로 감싼다(검출기가 입력 크기 상태를 가진다).

- [ ] **Step 5: 통과 확인** — Expected: 모두 passed, skip 없음. `-s`로 실행해 `same=... different=...` 수치를 기록해 둔다(Task 6에서 README에 적는다).

`test_same_person_scores_higher_than_different`가 실패하면 점 순서와 색상 순서부터 의심한다. `test_exif_rotated_jpeg`가 실패하면 `imdecode`가 EXIF를 적용하지 않는 것이므로 멈추고 보고한다.

- [ ] **Step 6: Commit** — `feat: add face detection, alignment and embedding`

---

### Task 4: 저장과 최근접 조회

**Files:**
- Create: `app/db.py`, `tests/test_db.py`
- Modify: `tests/conftest.py`

**Interfaces:**
- Produces:
  - `class VectorExtensionMissing(RuntimeError)`
  - `init_schema(conn: psycopg.Connection) -> None` — `CREATE EXTENSION IF NOT EXISTS vector`와 스펙의 `face` 테이블 생성. 커밋하지 않는다. 권한 부족(`psycopg.errors.InsufficientPrivilege`)이면 "DB 관리자가 `CREATE EXTENSION vector`를 먼저 실행해야 한다"는 메시지의 `VectorExtensionMissing`.
  - `open_connection(database_url: str) -> psycopg.Connection` — 연결 후 `pgvector.psycopg.register_vector(conn)`. 스키마가 이미 있어야 한다.
  - `insert_face(conn, user_unique_id: str, embedding: np.ndarray) -> int` — 새 행의 `id`
  - `nearest(conn, embedding: np.ndarray, exclude_user: str | None = None) -> tuple[str, float] | None` — 코사인 유사도가 가장 높은 등록의 `(user_unique_id, similarity)`. `exclude_user`가 있으면 그 ID의 등록은 제외한다. 대상이 없으면 `None`.
  - `tests/conftest.py`: fixture `conn` — DB에 연결할 수 없으면 skip. 연결 → `init_schema` → `register_vector` → 테스트 → `rollback`(DDL 포함 전부 되돌려서 개발 DB를 건드리지 않는다).

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def unit(i):                       # i번째 축 단위 벡터
    v = np.zeros(512, np.float32); v[i] = 1.0; return v

def test_nearest_on_empty_table(conn):          # Review Focus 4
    assert nearest(conn, unit(0)) is None

def test_insert_and_find_exact(conn):
    assert isinstance(insert_face(conn, "E1", unit(0)), int)
    uid, sim = nearest(conn, unit(0))
    assert uid == "E1" and abs(sim - 1.0) < 1e-6

def test_nearest_picks_most_similar(conn):
    insert_face(conn, "E1", unit(0)); insert_face(conn, "E2", unit(1))
    q = unit(1) * 0.9 + unit(0) * 0.1
    uid, sim = nearest(conn, q / np.linalg.norm(q))
    assert uid == "E2" and 0.9 < sim < 1.0

def test_orthogonal_similarity_is_zero(conn):
    insert_face(conn, "E1", unit(0))
    assert abs(nearest(conn, unit(1))[1]) < 1e-6

def test_exclude_user(conn):
    insert_face(conn, "E1", unit(0))
    assert nearest(conn, unit(0), exclude_user="E1") is None
    insert_face(conn, "E2", unit(1))
    assert nearest(conn, unit(0), exclude_user="E1")[0] == "E2"

def test_multiple_rows_per_user(conn):
    assert insert_face(conn, "E1", unit(0)) != insert_face(conn, "E1", unit(1))

def test_init_schema_is_idempotent(conn):
    init_schema(conn)
```

- [ ] **Step 2: 실패 확인** — Run: `uv run pytest tests/test_db.py -v` / Expected: ImportError로 FAIL
- [ ] **Step 3: `app/db.py` 구현** — 조회 SQL은 스펙 그대로: `SELECT user_unique_id, 1 - (embedding <=> %s) FROM face [WHERE user_unique_id <> %s] ORDER BY embedding <=> %s LIMIT 1`.
- [ ] **Step 4: 통과 확인** — Expected: 7 passed, skip 없음
- [ ] **Step 5: Commit** — `feat: add pgvector storage and nearest lookup`

---

### Task 5: API

**Files:**
- Create: `app/main.py`, `tests/test_api.py`

**Interfaces:**
- Consumes: `load_settings`, `MAX_UPLOAD_BYTES`, `FaceEngine`, `InvalidImage`, `DetectedFace`, `init_schema`, `open_connection`, `insert_face`, `nearest`, `VectorExtensionMissing`, `Candidate`, `resolve_matches`
- Produces:
  - `app.main.app` (FastAPI)
  - 의존성 함수 `get_settings() -> Settings`, `get_engine() -> FaceEngine`, `get_conn()` (요청마다 연결을 열어 넘기고, 성공하면 커밋, 예외면 롤백, 끝나면 닫는다). 테스트는 `app.dependency_overrides`로 바꿔 끼운다.
  - 실행: `uv run uvicorn app.main:app`

- [ ] **Step 1: 실패하는 테스트 작성** (`tests/test_api.py`)

모델 없이 돈다. `get_engine`은 미리 정한 `DetectedFace` 목록을 돌려주거나 `InvalidImage`를 던지는 가짜로, `get_settings`는 `match_threshold=0.8`인 `Settings`로, `get_conn`은 Task 4의 `conn` fixture(롤백됨)로 바꾼다. `TestClient(app)`를 `with` 없이 써서 시작 처리(모델 로드)를 건너뛴다. `face(i, x)`는 `unit(i)` 임베딩과 `Box(x, 10, 50, 60)`을 가진 `DetectedFace`를 만든다.

```python
def test_register_returns_201(client, fake):
    fake.faces = [face(0, 100)]
    r = client.post("/faces", data={"user_unique_id": "E1"}, files={"image": ("a.jpg", b"x")})
    assert r.status_code == 201
    body = r.json()
    assert body["user_unique_id"] == "E1" and isinstance(body["id"], int)
    assert body["box"] == {"x": 100, "y": 10, "width": 50, "height": 60}

@pytest.mark.parametrize("n", [0, 2])
def test_register_rejects_wrong_face_count(client, fake, n):
    fake.faces = [face(i, 100 * i) for i in range(n)]
    r = client.post("/faces", data={"user_unique_id": "E1"}, files={"image": ("a.jpg", b"x")})
    assert r.status_code == 422
    assert r.json()["detail"] == f"expected exactly 1 face, found {n}"

def test_register_strips_and_validates_id(client, fake):
    fake.faces = [face(0, 100)]
    post = lambda uid: client.post("/faces", data={"user_unique_id": uid}, files={"image": ("a.jpg", b"x")})
    assert post("  E1  ").json()["user_unique_id"] == "E1"
    assert post("   ").status_code == 422
    assert post("x" * 256).status_code == 422

def test_register_conflict_with_other_user(client, fake):
    fake.faces = [face(0, 100)]
    assert client.post("/faces", data={"user_unique_id": "E1"}, files={"image": ("a.jpg", b"x")}).status_code == 201
    r = client.post("/faces", data={"user_unique_id": "E2"}, files={"image": ("a.jpg", b"x")})
    assert r.status_code == 409
    assert r.json()["detail"] == "face already registered as another user"
    assert "E1" not in r.text

def test_register_same_user_again_is_allowed(client, fake):     # Review Focus 5
    fake.faces = [face(0, 100)]
    for _ in range(2):
        assert client.post("/faces", data={"user_unique_id": "E1"}, files={"image": ("a.jpg", b"x")}).status_code == 201

def test_search_mixed(client, fake):
    fake.faces = [face(0, 100)]
    client.post("/faces", data={"user_unique_id": "E1"}, files={"image": ("a.jpg", b"x")})
    fake.faces = [face(1, 300), face(0, 100)]
    r = client.post("/faces/search", files={"image": ("a.jpg", b"x")})
    assert r.status_code == 200
    faces = r.json()["faces"]
    assert [f["user_unique_id"] for f in faces] == ["E1", "unregistered face"]
    assert faces[0]["box"]["x"] == 100 and abs(faces[0]["similarity"] - 1.0) < 1e-6
    assert abs(faces[1]["similarity"]) < 1e-6

def test_search_with_no_registrations(client, fake):            # Review Focus 4
    fake.faces = [face(0, 100)]
    f = client.post("/faces/search", files={"image": ("a.jpg", b"x")}).json()["faces"][0]
    assert f["user_unique_id"] == "unregistered face" and f["similarity"] is None

def test_search_no_faces(client, fake):
    fake.faces = []
    r = client.post("/faces/search", files={"image": ("a.jpg", b"x")})
    assert r.status_code == 200 and r.json() == {"faces": []}

@pytest.mark.parametrize("path,data", [("/faces", {"user_unique_id": "E1"}), ("/faces/search", {})])
def test_invalid_image_is_400(client, fake, path, data):        # Review Focus 3
    fake.error = InvalidImage("cannot decode image")
    assert client.post(path, data=data, files={"image": ("a.jpg", b"")}).status_code == 400

@pytest.mark.parametrize("path,data", [("/faces", {"user_unique_id": "E1"}), ("/faces/search", {})])
def test_too_large_is_413(client, path, data):
    big = b"0" * (10 * 1024 * 1024 + 1)
    assert client.post(path, data=data, files={"image": ("a.jpg", big)}).status_code == 413

def test_missing_image_field_is_422(client):
    assert client.post("/faces/search").status_code == 422

def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}
```

- [ ] **Step 2: 실패 확인** — Run: `uv run pytest tests/test_api.py -v` / Expected: ImportError로 FAIL

- [ ] **Step 3: `app/main.py` 구현**

- 엔드포인트는 모두 동기 `def`.
- 업로드는 `image.file.read(MAX_UPLOAD_BYTES + 1)`로 읽고 한도를 넘으면 `413`.
- `POST /faces` 순서: ID 검증 → 크기 → `analyze` → 얼굴 수 검사 → `nearest(conn, emb, exclude_user=uid)`의 유사도가 `match_threshold` 이상이면 `409` → `insert_face` → `201`.
- `POST /faces/search`: 얼굴마다 `nearest(conn, emb)` → `Candidate` → `resolve_matches`.
- 시작 처리(lifespan): `load_settings` → `FaceEngine` 생성 → 연결을 열어 `init_schema` 후 커밋. `FileNotFoundError`나 `VectorExtensionMissing`이면 그 메시지를 출력하고 종료한다.
- `GET /health`: `SELECT 1`이 되면 `200 {"status": "ok"}`, DB 오류면 `503`.
- 연결은 요청마다 새로 연다. 코드에 한 줄 주석: `# shortcut: 요청마다 새 연결, 태블릿 몇 대 수준 가정. 느려지면 psycopg_pool로 바꾼다`

- [ ] **Step 4: 통과 확인** — Run: `uv run pytest -v` / Expected: 전체 passed, skip 없음

- [ ] **Step 5: 실제 서버로 확인**

```bash
uv run uvicorn app.main:app --port 8000 &
curl -s localhost:8000/health
curl -s -X POST localhost:8000/faces -F user_unique_id=A -F image=@tests/images/person_a_1.jpg
curl -s -X POST localhost:8000/faces/search -F image=@tests/images/person_a_2.jpg
curl -s -X POST localhost:8000/faces/search -F image=@tests/images/person_b_1.jpg
```

`MATCH_THRESHOLD`를 지정하지 않고(기본 0.8) 띄운 상태에서 `similarity` 값을 기록한다.

Expected: 등록 `201`. 두 번째 사진은 `similarity`가 세 번째보다 뚜렷이 높다. 기본 임계값 0.8에서 `A`로 나오는지 `unregistered face`로 나오는지를 그대로 기록한다(스펙상 어느 쪽이든 완료 기준 위반이 아니다). 끝나면 서버를 내리고 `DELETE FROM face WHERE user_unique_id = 'A'`로 정리한다.

- [ ] **Step 6: Commit** — `feat: add face registration and search endpoints`

---

### Task 6: README와 마무리 확인

**Files:**
- Create: `README.md`

- [ ] **Step 1: README 작성** — 아래 항목을 이 순서로 담는다.

1. 무엇을 하는 서비스인지 두세 줄, 그리고 하지 않는 것(인증 없음 → 내부망 전용, 사진 도용 방지 없음)
2. 실행 순서: `mise install` → `uv sync` → `docker compose up -d` → `uv run python scripts/download_models.py` → `uv run uvicorn app.main:app`
3. 두 API의 `curl` 예시와 응답 예시(스펙의 예시와 같은 형태), 에러 코드 표(`400`, `409`, `413`, `422`)
4. 환경 변수 표(스펙의 표)
5. **임계값 조정**: Task 3·5에서 측정한 같은 사람/다른 사람 유사도 실측값을 적고, 기본값 0.8이 실제 사진에서 어떻게 동작했는지, 실제 임직원 사진으로 `similarity`를 보고 `MATCH_THRESHOLD`를 정하라는 안내
6. 잘못 등록된 얼굴 지우기: `docker compose exec db psql -U postgres faces -c "DELETE FROM face WHERE id = ..."`
7. 운영 DB에서 확장 생성 권한이 없을 때: 관리자가 `CREATE EXTENSION vector` 실행
8. 테스트 실행: `uv run pytest`
9. 지원 이미지 형식: JPEG, PNG (HEIC 불가)

- [ ] **Step 2: 전체 확인**

Run: `uv run pytest -v`
Expected: 전체 passed, skip 0건.

Run: `git status --short`
Expected: `models/`와 `.venv/`가 보이지 않는다.

- [ ] **Step 3: Commit** — `docs: add README`
