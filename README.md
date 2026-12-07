# ontime-face-recognition-api

임직원 근태관리용 얼굴 인식 API다. 출입구 태블릿이 보낸 사진에서 얼굴을 찾아, 등록된
사람이면 `user_unique_id`를, 아니면 `unregistered face`를 좌표와 함께 돌려준다.
출퇴근 기록은 이 API를 호출하는 쪽이 한다.

- 검출·정렬: OpenCV YuNet (`cv2.FaceDetectorYN`)
- 임베딩: AuraFace (`glintr100.onnx`, 512차원, Apache 2.0)
- 매칭: pgvector 코사인 유사도

**하지 않는 것**

- 인증이 없다. 내부망에서만 쓴다.
- 사진 도용(휴대폰 화면 속 얼굴을 비추는 경우)을 막지 않는다.
- 원본 이미지는 저장하지 않는다. 임베딩만 저장한다.

## 실행

```bash
mise install                                   # Python 3.14, uv
uv sync
docker compose up -d                           # pgvector가 포함된 Postgres
uv run python scripts/download_models.py       # 모델 2개 (약 260MB)
uv run uvicorn app.main:app
```

`docker compose`가 없으면 같은 DB를 이렇게 띄운다.

```bash
docker run -d --name ontime-face-db -p 5432:5432 \
  -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=faces pgvector/pgvector:pg17
```

설정은 `.env` 파일에 둔다. `mise`가 이 폴더에서 실행하는 명령에 자동으로 넣어 준다
(`mise.toml`의 `[env]`). `.env`는 커밋되지 않는다.

```bash
cp .env.example .env      # DATABASE_URL 등을 채운다
```

`vector` 확장을 쓸 수 있는 Postgres여야 한다. `mise`를 쓰지 않는 환경에서는
`uv run --env-file .env uvicorn app.main:app`처럼 실행하거나 실제 환경 변수로 넣는다.

태블릿 등 다른 기기에서 접속하려면 `--host 0.0.0.0`을 붙인다(기본은 이 PC에서만 접속 가능).

```bash
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
```

API 문서는 실행 후 `http://localhost:8000/docs`에서 볼 수 있다.

## API

### 등록 `POST /faces`

```bash
curl -X POST localhost:8000/faces -F user_unique_id=E1001 -F image=@face.jpg
```

```json
{"id": 12, "user_unique_id": "E1001", "box": {"x": 210, "y": 95, "width": 180, "height": 220}}
```

- 이미지에 얼굴이 정확히 1개여야 한다.
- 같은 `user_unique_id`로 여러 장 등록할 수 있다(안경, 조명 차이 대비).
- 이미 다른 `user_unique_id`로 등록된 얼굴이면 거절한다.

### 찾기 `POST /faces/search`

```bash
curl -X POST localhost:8000/faces/search -F image=@entrance.jpg
```

```json
{"faces": [
  {"user_unique_id": "E1001",             "similarity": 0.86, "box": {"x": 210, "y": 95,  "width": 180, "height": 220}},
  {"user_unique_id": "unregistered face", "similarity": 0.41, "box": {"x": 620, "y": 110, "width": 170, "height": 210}}
]}
```

- 검출된 얼굴마다 항목 하나, 왼쪽부터 순서대로. 얼굴이 없으면 빈 리스트.
- `similarity`는 가장 비슷한 등록과의 코사인 유사도다. 등록이 한 건도 없으면 `null`.
- 한 이미지에서 두 얼굴이 같은 사람으로 나오면 유사도가 높은 쪽만 인정한다.
- `box`는 픽셀 단위이고 왼쪽 위가 기준이다. EXIF 회전을 적용한 뒤의 좌표다.
- 아주 멀리 있어 얼굴이 작게 찍힌 사람은 검출되지 않을 수 있다(4000px 사진에서 얼굴 폭 약 45px 미만).

### 상태 `GET /health`

모델이 로드됐고 DB에 연결되면 `200 {"status": "ok"}`.

### 에러

| 코드 | 뜻 |
|---|---|
| `400` | 이미지를 읽을 수 없다 (JPEG, PNG만 지원. HEIC 불가) |
| `409` | 등록: 이미 다른 `user_unique_id`로 등록된 얼굴이다 |
| `413` | 이미지가 10MB를 넘는다 |
| `422` | 등록: 얼굴이 1개가 아니다 / `user_unique_id`가 비었거나 255자를 넘는다 / 필드 누락 |
| `503` | DB에 연결할 수 없다 |

## 설정 (환경 변수)

| 이름 | 기본값 | 뜻 |
|---|---|---|
| `DATABASE_URL` | `postgresql://postgres:postgres@localhost:5432/faces` | Postgres 접속 문자열 |
| `MATCH_THRESHOLD` | `0.8` | 유사도가 이 값 이상이면 같은 사람으로 본다 |
| `DETECT_SCORE_THRESHOLD` | `0.9` | 얼굴 검출 신뢰도 하한 |
| `MODEL_DIR` | `models` | 모델 파일 위치 |

## 임계값 조정 (꼭 읽을 것)

테스트 사진으로 잰 유사도는 다음과 같다.

| 비교 | 유사도 |
|---|---|
| 같은 사진 | 1.000 |
| 같은 사람, 다른 사진 (5년 차이) | 0.621 |
| 다른 사람 | 0.023 |

**기본값 0.8에서는 같은 사람의 다른 사진(0.621)이 `unregistered face`로 나왔다.**
사진 세 장으로 잰 값이라 그대로 일반화할 수는 없다. 실제 태블릿으로 임직원 몇 명을
등록하고 찾기를 여러 번 해 본 뒤, 응답의 `similarity`를 보고 `MATCH_THRESHOLD`를 정한다.
값을 낮출수록 인식은 잘 되지만 다른 사람으로 잘못 인식될 위험이 커진다.

`MATCH_THRESHOLD`는 등록 시 "이미 다른 사람으로 등록된 얼굴" 판정에도 쓰인다.

## 운영

**잘못 등록된 얼굴 지우기** (삭제 API는 없다)

```bash
docker compose exec db psql -U postgres faces -c "DELETE FROM face WHERE id = 12"
docker compose exec db psql -U postgres faces -c "DELETE FROM face WHERE user_unique_id = 'E1001'"
```

**DB 계정에 확장 생성 권한이 없을 때**: 앱이 시작하지 못하고 안내 메시지를 낸다.
DB 관리자가 해당 DB에서 `CREATE EXTENSION vector`를 한 번 실행하면 된다.

**테이블**: 앱이 시작할 때 `face` 테이블을 만든다(`app/db.py`).

## 테스트

```bash
uv run pytest
```

모델 파일이나 DB가 없으면 해당 테스트는 건너뛴다. DB를 쓰는 테스트는 모두 롤백되어
데이터를 남기지 않는다. 테스트 이미지 출처는 `tests/images/SOURCES.md`에 있다.
