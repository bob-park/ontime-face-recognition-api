# ontime-face-recognition-api

임직원 근태관리용 얼굴 인식 API다. 출입구 태블릿이 보낸 사진에서 얼굴을 찾아, 등록된
사람이면 `userUniqueId`를, 아니면 `unregistered face`를 좌표와 함께 돌려준다.
출퇴근 기록은 이 API를 호출하는 쪽이 한다.

- 검출·정렬: OpenCV YuNet (`cv2.FaceDetectorYN`)
- 임베딩: AuraFace (`glintr100.onnx`, 512차원, Apache 2.0)
- 매칭: pgvector 코사인 유사도
- 사진 저장: S3 호환 저장소(rustfs), `boto3`

**하지 않는 것**

- 권한(scope, role)을 구분하지 않는다. 유효한 access token이면 등록, 조회, 삭제, 찾기를 모두 호출할 수 있다.
- 사진 도용(휴대폰 화면 속 얼굴을 비추는 경우)을 막지 않는다.

## 실행

```bash
mise install                                   # Python 3.14, uv
uv sync
uv run python scripts/download_models.py       # 모델 2개 (약 260MB)
uv run uvicorn app.main:app
```

DB는 pgvector가 포함된 Postgres가 필요하다. 없으면 이렇게 띄운다.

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

## Docker

`Dockerfile`은 세 단계다: `deps`(의존성 설치) → `models`(모델 내려받기) → `runtime`(실행에 필요한
것만). 모델이 이미지에 들어가므로 이미지는 약 400MB이고, 빌드할 때 인터넷이 필요하다.

**amd64 + arm64 이미지 빌드와 푸시**

`docker buildx bake`가 `docker-compose.yml`을 읽어 두 아키텍처로 빌드하고
`ghcr.io/bob-park/ontime-face-recognition-api`에 `VERSION` 태그와 `latest` 태그로 올린다.
`VERSION`은 `pyproject.toml`의 `version`에서 가져온다.

```bash
VERSION=$(uv version --short) docker buildx bake -f docker-compose.yml --push --provenance=false
```

- 먼저 `docker login ghcr.io`로 로그인해야 한다.
- 버전을 올리려면 `uv version --bump patch`(또는 `minor`, `major`)로 `pyproject.toml`을 고친 뒤 빌드한다.
- `--provenance=false`는 이미지에 빌드 증명 정보를 붙이지 않게 한다. 붙이면 레지스트리에
  `unknown/unknown` 항목이 함께 보인다.

**이미지만 따로 실행**

```bash
docker run --env-file .env -p 8000:8000 ghcr.io/bob-park/ontime-face-recognition-api:latest
```

컨테이너 안에서 `localhost`는 컨테이너 자신이다. `DATABASE_URL`이 호스트의 DB를 가리키면
`host.docker.internal` 같은 주소로 바꿔야 한다.

## 인증

OAuth 2.0 Resource Server다. `GET /health`를 뺀 모든 요청에 인증 서버가 발급한 JWT access token이 필요하다.

```bash
curl -H "Authorization: Bearer $TOKEN" localhost:8000/faces
```

- 서명(RS256), 만료(`exp`), 발급자(`iss`)를 검증한다. `OAUTH2_AUDIENCE`를 설정하면 `aud`도 검증한다.
- 시작할 때 `{OAUTH2_ISSUER_URI}/.well-known/openid-configuration`을 읽어 공개키(JWKS) 주소를 찾는다.
  `OAUTH2_ISSUER_URI`가 비었거나 이 문서를 읽을 수 없으면 서버가 뜨지 않는다.
- 토큰이 없거나 유효하지 않으면 `401`(`WWW-Authenticate: Bearer`), 인증 서버에서 키를 받지 못하면 `503`이다.
- 아래 API 예시는 `Authorization` 헤더를 생략했다.

## API

### 등록 `POST /faces`

```bash
curl -X POST localhost:8000/faces -F user_unique_id=E1001 -F image=@face.jpg
```

```json
{"id": 12, "userUniqueId": "E1001", "box": {"x": 210, "y": 95, "width": 180, "height": 220}}
```

- 요청의 폼 필드 이름은 `user_unique_id`이고, 응답 필드는 모두 camelCase(`userUniqueId`)다.
- 이미지에 얼굴이 정확히 1개여야 한다.
- 같은 `user_unique_id`로 여러 장 등록할 수 있다(안경, 조명 차이 대비).
- 이미 다른 `user_unique_id`로 등록된 얼굴이면 거절한다.
- 업로드된 사진을 그대로 저장소에 저장한다(`{user_unique_id}/{무작위}.jpg`). 찾기(`/faces/recognize`)에 쓴 사진은 저장하지 않는다.

### 찾기 `POST /faces/recognize`

```bash
curl -X POST localhost:8000/faces/recognize -F image=@entrance.jpg
```

```json
{"faces": [
  {"userUniqueId": "E1001",             "similarity": 0.86, "box": {"x": 210, "y": 95,  "width": 180, "height": 220}},
  {"userUniqueId": "unregistered face", "similarity": 0.41, "box": {"x": 620, "y": 110, "width": 170, "height": 210}}
]}
```

- 검출된 얼굴마다 항목 하나, 왼쪽부터 순서대로. 얼굴이 없으면 빈 리스트.
- `similarity`는 가장 비슷한 등록과의 코사인 유사도다. 등록이 한 건도 없으면 `null`.
- 한 이미지에서 두 얼굴이 같은 사람으로 나오면 유사도가 높은 쪽만 인정한다.
- `box`는 픽셀 단위이고 왼쪽 위가 기준이다. EXIF 회전을 적용한 뒤의 좌표다.
- 아주 멀리 있어 얼굴이 작게 찍힌 사람은 검출되지 않을 수 있다(4000px 사진에서 얼굴 폭 약 45px 미만).

### 전체 조회 `GET /faces?page=0&size=20`

```bash
curl "localhost:8000/faces?page=0&size=20"
```

```json
{
  "content": [
    {"id": 12, "userUniqueId": "E1001", "createdAt": "2026-12-07T06:10:00Z",
     "box": {"x": 210, "y": 95, "width": 180, "height": 220},
     "imageUrl": "http://192.168.0.29:11000/faces/E1001/...?X-Amz-Signature=..."}
  ],
  "page": {"size": 20, "number": 0, "totalElements": 57, "totalPages": 3}
}
```

- 응답 형태는 Spring `PagedModel`과 같다. `page`는 0부터(최대 1,000,000), `size`는 기본 20(1~100).
- 최신 등록 순이다. 범위를 넘는 `page`는 빈 `content`를 돌려준다.
- `box`는 저장된 사진에서 얼굴의 위치다. EXIF 회전을 적용한 뒤의 좌표라서, 브라우저 `<img>`처럼
  EXIF를 반영해 보여 주는 화면에서는 그대로 맞는다.
- `imageUrl`은 1시간 동안 유효한 presigned URL이다. 호출하는 쪽에서 저장소 주소에 접속할 수 있어야 한다.
- 사진 저장 기능이 생기기 전에 등록된 얼굴은 `box`와 `imageUrl`이 `null`이다.

### 사용자별 조회 `GET /faces?userUniqueId=E1001`

```bash
curl "localhost:8000/faces?userUniqueId=E1001&page=0&size=20"
```

`userUniqueId`를 주면 그 사용자의 얼굴만 돌려준다. 응답 형태와 페이징은 전체 조회와 같다.
등록이 없는 사용자는 빈 `content`를 돌려준다. 한글이나 공백은 URL 인코딩해서 보낸다.

### 얼굴 삭제 `DELETE /faces/{faceId}`

```bash
curl -X DELETE localhost:8000/faces/12
```

얼굴 1건과 그 사진을 지운다. `faceId`는 조회 응답의 `id`다. 성공하면 본문 없이 `204`,
없는 `faceId`면 `404`. 지운 얼굴은 더 이상 인식되지 않는다. 되돌릴 수 없다.

### 상태 `GET /health`

모델이 로드됐고 DB에 연결되면 `200 {"status": "ok"}`.

### 에러

| 코드 | 뜻 |
|---|---|
| `400` | 이미지를 읽을 수 없다 (JPEG, PNG만 지원. HEIC 불가) |
| `401` | access token이 없거나 유효하지 않다 (`/health` 제외) |
| `404` | 삭제: 해당 얼굴이 없다 |
| `409` | 등록: 이미 다른 `user_unique_id`로 등록된 얼굴이다 |
| `413` | 이미지가 10MB를 넘는다 |
| `422` | 등록: 얼굴이 1개가 아니다 / `user_unique_id`가 비었거나 255자를 넘는다 / 필드 누락 |
| `503` | DB, 사진 저장소 또는 인증 서버에 연결할 수 없다 |

## 설정 (환경 변수)

| 이름 | 기본값 | 뜻 |
|---|---|---|
| `DATABASE_URL` | `postgresql://postgres:postgres@localhost:5432/faces` | Postgres 접속 문자열 |
| `MATCH_THRESHOLD` | `0.8` | 유사도가 이 값 이상이면 같은 사람으로 본다 |
| `DETECT_SCORE_THRESHOLD` | `0.9` | 얼굴 검출 신뢰도 하한 |
| `MODEL_DIR` | `models` | 모델 파일 위치 |
| `S3_ENDPOINT` | 없음 (필수) | 사진 저장소 주소 (예: `http://192.168.0.29:11000`) |
| `S3_BUCKET` | `faces` | 버킷. 미리 만들어 두어야 한다 |
| `S3_ACCESS_KEY` | 없음 (필수) | 접근 키 |
| `S3_SECRET_KEY` | 없음 (필수) | 비밀 키 |
| `OAUTH2_ISSUER_URI` | 없음 (필수) | OAuth 2.0 인증 서버의 issuer 주소 (예: `https://auth.example.com`) |
| `OAUTH2_AUDIENCE` | 없음 | 토큰의 `aud`에 있어야 하는 값. 비우면 `aud`를 검사하지 않는다 |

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

**잘못 등록된 얼굴 지우기**: `GET /faces?userUniqueId=...`로 `id`를 확인하고
`DELETE /faces/{faceId}`로 지운다. 사진도 함께 지워진다.

**DB 계정에 확장 생성 권한이 없을 때**: 앱이 시작하지 못하고 안내 메시지를 낸다.
DB 관리자가 해당 DB에서 `CREATE EXTENSION vector`를 한 번 실행하면 된다.

**테이블**: 앱이 시작할 때 `face` 테이블을 만든다(`app/db.py`).

## 테스트

```bash
uv run pytest
```

모델 파일이나 DB가 없으면 해당 테스트는 건너뛴다. DB를 쓰는 테스트는 모두 롤백되어
데이터를 남기지 않는다. 테스트 이미지 출처는 `tests/images/SOURCES.md`에 있다.
