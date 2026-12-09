# 얼굴 인식 API 설계

작성일: 2026-12-07 · 브랜치: `feature/face-recognition-api`

## 의도

임직원 근태관리에 쓴다. 출입구에 고정된 태블릿이 사진을 찍어 이 API에 보내면,
API는 사진 속 얼굴이 각각 누구인지 알려준다. 출퇴근 기록 자체는 호출하는 쪽
(근태 시스템)이 한다.

근태에서는 다른 사람으로 잘못 인식되는 것(오인식)이 인식 실패보다 나쁘다.
애매하면 `unregistered face`로 답하는 쪽이 맞다.

## 목표

1. 이미지에서 얼굴을 추출해 `user_unique_id`로 등록하는 REST API
2. 이미지 속 모든 얼굴에 대해 등록된 사람을 찾아 좌표와 함께 리스트로 돌려주는 REST API

## 하지 않는 것

- 출퇴근 기록 저장, 임직원 정보 관리
- 사진 도용 방지(휴대폰 화면 속 얼굴을 비추는 경우의 실물 판별)
- 인증/인가: 내부망에서 근태 시스템만 호출한다고 가정한다 (작성자 결정)
- 등록 삭제·조회 API: 요청에 없음. 퇴사자 얼굴 데이터 삭제가 필요해지면 별도 작업 (작성자 결정)
- 원본 이미지 저장: 임베딩만 저장한다 (작성자 결정)
- 벡터 검색 인덱스, DB 마이그레이션 도구, 앱용 Dockerfile

## 실패로 보는 것

- 등록되지 않은 사람이나 다른 사람이 임직원으로 인식되는 것
- 등록 사진에 엉뚱한 얼굴이 섞여 저장되는 것

## 제약

- 사용자 지정 스택: FastAPI, OpenCV YuNet(`cv2.FaceDetectorYN`), AuraFace(`glintr100.onnx`),
  pgvector 512차원 코사인 유사도
- `mise`가 Python과 `uv` 버전을 고정하고, `uv`가 `pyproject.toml` + `uv.lock`으로 의존성을 관리한다
- Python은 3.14로 내린다. `onnxruntime`에 3.15용 휠이 없다(2026-12-07 확인, cp314까지 제공).
  `mise.toml`의 `python`을 3.14 계열로 바꾸고 `requires-python = ">=3.14,<3.15"`
- 2026-12-07에 Python 3.14에서 아래 조합이 설치 가능함을 확인했다:
  `fastapi 0.165`, `opencv-python-headless 5.1`, `onnxruntime 1.32`, `pgvector 0.5`,
  `psycopg[binary] 3.3`, `numpy 2.5`, `python-multipart`
- AuraFace는 Apache 2.0 (Hugging Face `fal/AuraFace-v1`, 2026-12-07 확인)

## 검토한 방법

| 방법 | 내용 | 장단점 |
|---|---|---|
| **A. 지정 스택 그대로 (선택)** | YuNet 검출 → 5점 정렬 → `onnxruntime`으로 AuraFace → pgvector. `psycopg` + 직접 쓴 SQL | 의존성 최소, 스펙과 일치. 정렬 코드 약 20줄을 직접 쓴다 |
| B. `insightface` 라이브러리 | 검출·정렬·임베딩을 라이브러리가 처리 | 코드는 짧지만 검출기가 SCRFD로 바뀌어 스펙과 다르고, 컴파일이 필요한 무거운 의존성이 붙는다 |
| C. Python 3.15 유지, OpenCV로 모델 실행 | `onnxruntime` 제거 | OpenCV가 이 모델을 읽는지 미확인, 더 느림 |

사용자가 A를 골랐다. 스펙과 일치하고 불확실한 부분이 없기 때문이다.

오픈소스 대안 검토 결과: 상업적으로 쓸 수 있는 임베딩 모델로는 AuraFace가 적합하다
(더 정확한 InsightFace `buffalo_l`은 비상업 라이선스). 고정 태블릿은 얼굴이 가깝고
정면이라 YuNet으로 충분하다. 스택을 바꾸지 않는다.

## API

두 엔드포인트 모두 `multipart/form-data`를 받는다. 필드 이름과 응답 형태는 작성자 결정이다.

### `POST /faces` — 등록

요청: `user_unique_id`(문자열, 공백 제거 후 1~255자), `image`(파일)

- 얼굴이 정확히 1개일 때만 등록한다. 0개 또는 2개 이상이면 거절한다.
- 같은 `user_unique_id`로 여러 번 등록할 수 있다(안경·조명 차이 대비). 매번 행이 추가된다.

- 새 얼굴이 **다른** `user_unique_id`의 기존 등록과 임계값(`MATCH_THRESHOLD`) 이상으로
  유사하면 `409`로 거절한다. ID 오타나 남의 사진으로 잘못 등록되는 것을 막는다 (작성자 결정).
  같은 ID의 기존 등록과 닮았는지는 검사하지 않는다.
- 잘못 등록된 행은 삭제 API가 없으므로 SQL로 직접 지운다. README에 방법을 적는다.

```
201 {"id": 12, "user_unique_id": "E1001", "box": {"x": 210, "y": 95, "width": 180, "height": 220}}
409 {"detail": "face already registered as another user"}
422 {"detail": "expected exactly 1 face, found 0"}
```

`409` 응답에는 상대 `user_unique_id`를 넣지 않는다(호출자에게 남의 신원을 알려주지 않기 위해).

### `POST /faces/recognize` — 찾기

요청: `image`(파일)

검출된 얼굴마다 항목 하나를 돌려준다. 얼굴이 없으면 빈 리스트다(에러 아님).

```
200 {"faces": [
  {"user_unique_id": "E1001",             "similarity": 0.86, "box": {"x": 210, "y": 95,  "width": 180, "height": 220}},
  {"user_unique_id": "unregistered face", "similarity": 0.41, "box": {"x": 620, "y": 110, "width": 170, "height": 210}}
]}
```

- 얼굴마다 DB에서 가장 유사한 등록 1건을 찾는다. 유사도가 임계값 이상이면 그
  `user_unique_id`, 아니면 문자열 `unregistered face`를 `user_unique_id` 필드에 넣는다
  (사용자 요구: 0.8 이상만 인정, 없는 얼굴은 `unregistered face`).
- `similarity`는 가장 유사한 등록과의 코사인 유사도다. 등록이 한 건도 없으면 `null`.
  임계값 조정에 쓰라고 넣었다 (작성자 결정).
- 한 이미지에서 두 얼굴이 같은 `user_unique_id`로 나오면, 유사도가 높은 쪽만 남기고
  나머지는 `unregistered face`로 바꾼다. 한 사람이 두 번 출근 처리되지 않게 한다 (작성자 결정).
- 리스트 순서는 `box.x` 오름차순(왼쪽부터) (작성자 결정).

### 공통

- `box`는 정수 픽셀, 왼쪽 위 기준 `x, y, width, height`, 이미지 경계 안으로 자른다.
  기준 이미지는 EXIF 회전을 적용한 뒤의 이미지다(`cv2.imdecode` 기본 동작).
- 이미지를 디코드할 수 없으면 `400`. 업로드가 10MB를 넘으면 `413`.
- 태블릿이 JPEG 또는 PNG를 보낸다고 가정한다 (작성자 결정). HEIC는 `cv2.imdecode`가
  읽지 못해 `400`이 된다.
- `GET /health`: 모델이 로드됐고 DB에 연결되면 `200`.

## 얼굴 처리

1. `cv2.imdecode`로 BGR 이미지를 얻는다.
2. `cv2.FaceDetectorYN`으로 검출한다. 얼굴마다 상자와 5개 점(오른쪽 눈, 왼쪽 눈, 코끝,
   오른쪽 입꼬리, 왼쪽 입꼬리 — 사람 기준, 즉 이미지에서는 왼쪽에 보이는 눈이 먼저)을 준다.
3. 5개 점을 ArcFace 표준 위치에 맞추는 닮음 변환을 `cv2.estimateAffinePartial2D`로 구해
   `cv2.warpAffine`으로 112×112로 자른다. 표준 위치:
   `(38.2946, 51.6963) (73.5318, 51.5014) (56.0252, 71.7366) (41.5493, 92.3655) (70.7299, 92.2041)`
4. RGB로 바꾸고 `(픽셀 - 127.5) / 127.5`, NCHW `1×3×112×112` float32로 `onnxruntime`에 넣는다.
5. 출력 512차원 벡터를 L2 정규화해서 쓴다.

검출기는 입력 크기 상태를 가지므로 추론 구간 전체를 락 하나로 감싼다. 엔드포인트는
동기 함수(`def`)로 써서 FastAPI 스레드풀에서 돌게 한다. 태블릿 몇 대 수준의 부하를 가정한다.

**구현 중 반드시 확인할 것**: 같은 사람의 사진 두 장은 유사도가 높고 다른 사람은 낮게
나오는지 실제 이미지로 확인한다. 정렬 점 순서나 색상 순서가 틀리면 에러 없이 유사도만
망가진다.

## 저장과 매칭

```sql
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS face (
    id             bigserial PRIMARY KEY,
    user_unique_id text        NOT NULL,
    embedding      vector(512) NOT NULL,
    created_at     timestamptz NOT NULL DEFAULT now()
);
```

- 앱 시작 시 위 문장을 실행한다. 테이블이 하나라 마이그레이션 도구는 쓰지 않는다.
- 운영 DB는 정해지지 않았다. DB 계정에 확장 생성 권한이 없을 수 있으므로, `vector` 확장이
  이미 있으면 그대로 진행하고, 없는데 만들 수도 없으면 "DB 관리자가
  `CREATE EXTENSION vector`를 먼저 실행해야 한다"는 메시지와 함께 종료한다 (작성자 결정).
- 매칭: `SELECT user_unique_id, 1 - (embedding <=> $1) AS similarity FROM face ORDER BY embedding <=> $1 LIMIT 1`
- 인덱스 없이 전체 비교한다. 임직원 규모(수만 건 이하)에서는 충분히 빠르다. 느려지면
  `USING hnsw (embedding vector_cosine_ops)` 인덱스를 추가한다.

## 설정 (환경 변수)

| 이름 | 기본값 | 뜻 |
|---|---|---|
| `DATABASE_URL` | 로컬 compose DB | Postgres 접속 문자열 |
| `MATCH_THRESHOLD` | `0.8` | 이 값 이상이면 같은 사람으로 본다 |
| `DETECT_SCORE_THRESHOLD` | `0.9` | YuNet 검출 신뢰도 하한 |
| `MODEL_DIR` | `models` | 모델 파일 위치 |

**임계값 위험**: ArcFace 계열 임베딩은 같은 사람이라도 사진이 다르면 유사도가 0.8에
못 미치는 경우가 흔하다고 알려져 있다. 0.8은 사용자 요구라 기본값으로 두되, 실제
임직원 사진으로 측정해 조정해야 한다. 응답의 `similarity`가 그 근거 자료다.

## 모델 파일

저장소에 넣지 않는다(`models/`는 gitignore). 내려받는 스크립트를 둔다.

- `glintr100.onnx`: `https://huggingface.co/fal/AuraFace-v1/resolve/main/glintr100.onnx`
- YuNet: opencv_zoo의 `models/face_detection_yunet/face_detection_yunet_2023mar.onnx`

모델 파일이 없으면 앱은 시작할 때 어떤 파일이 없는지와 스크립트 실행 방법을 알리고 종료한다.

## 개발 환경

- `docker compose`로 pgvector가 포함된 Postgres(`pgvector/pgvector` 이미지)를 띄운다.
- `uv run`으로 앱과 테스트를 실행한다. README에 설치·모델 내려받기·실행 순서를 적는다.

## 테스트

- 모델·DB 없이 도는 단위 테스트: 응답 조립(임계값 판정, 같은 ID 중복 처리, 정렬 순서),
  상자 자르기, 입력 검증.
- 모델과 DB가 있을 때만 도는 통합 테스트(없으면 건너뛴다): 같은 사람의 다른 사진끼리의
  유사도가 다른 사람과의 유사도보다 뚜렷이 높은지 확인한다. 등록 → 찾기 흐름은 테스트가
  임계값을 직접 지정해서 검증한다. 기본값 0.8에 대한 판정 로직은 단위 테스트가 맡는다.

## 완료 기준

두 API가 설정된 임계값대로 동작하고, 통합 테스트에서 측정한 같은 사람/다른 사람 유사도
수치를 README에 적는다. 기본값 0.8에서 실제 임직원이 얼마나 인식되는지는 완료 기준이
아니다. 그 조정은 실제 사진을 가진 사용자가 `MATCH_THRESHOLD`로 한다 (작성자 결정).

## 구현자에게 맡기는 것

- 파일 구성(작게 유지: 라우트, 얼굴 처리, DB 정도)
- 통합 테스트용 얼굴 이미지 선택(재배포 가능한 라이선스일 것)
- `pgvector/pgvector` 이미지 태그, compose 세부 설정
- 로깅 형식, 에러 메시지 문구

---

# 수정 1: 얼굴 사진 저장과 전체 조회 (2026-12-07)

사용자 요청으로 위 설계의 "원본 이미지 저장: 임베딩만 저장한다"를 뒤집는다.

## 의도

등록된 얼굴을 관리 화면 등에서 사진과 함께 확인할 수 있게 한다.

## 요구 (사용자)

- 사진은 rustfs에 AWS SDK로 저장한다. endpoint `http://192.168.0.29:11000`, bucket `faces`.
  접근 키는 `.env`에만 둔다.
- 얼굴 등록 시 사진도 저장한다.
- 얼굴 전체 조회 REST API를 추가한다. 페이징은 Spring `PagedModel` 형식을 따르고,
  응답에 S3 presigned URL과 얼굴 좌표를 넣는다.

## 위험 (사용자에게 알렸고 그대로 진행)

인증이 없으므로 내부망의 누구나 전 임직원의 얼굴 사진과 ID를 받아 볼 수 있다.
운영 전에 인증을 붙이거나 조회 API를 관리자 망으로 제한해야 한다.

## 검토한 방법

| 방법 | 내용 | 결과 |
|---|---|---|
| **업로드된 원본 저장 (선택)** | 받은 바이트를 그대로 저장 | 단순하고, 모델을 바꿀 때 다시 임베딩할 수 있다 |
| 얼굴만 잘라 저장 | 정렬된 얼굴 영역만 저장 | 코드가 늘고 원본을 잃는다 |
| DB에 저장 | `bytea` 컬럼 | rustfs를 쓰라는 요구와 어긋난다 |

## 설계 (작성자 제안, 사용자 승인)

**저장**

- AWS SDK는 `boto3`. path-style 주소, 서명 v4, region `us-east-1`.
- 객체 키: `{user_unique_id}/{uuid4 hex}.{jpg|png|bin}`. 확장자와 Content-Type은 파일 앞부분
  바이트로 정한다(JPEG, PNG, 그 외는 `bin` / `application/octet-stream`).
- `face` 테이블에 `image_key text`와 `box jsonb`(둘 다 NULL 허용) 컬럼을 추가한다. 앱 시작 시
  `ALTER TABLE face ADD COLUMN IF NOT EXISTS ...`. `box`는 등록 응답과 같은
  `{"x", "y", "width", "height"}`이고 저장된 사진 기준 좌표다.
- 등록 순서: 얼굴 검출 → 중복 검사 → 사진 업로드 → DB 저장. 업로드가 실패하면 등록도
  실패한다(`503 {"detail": "image storage unavailable"}`, 행을 만들지 않는다). DB 저장이
  실패하면 올린 사진을 지운다.
- `POST /faces`의 응답 형태는 바꾸지 않는다.

**조회 `GET /faces?page=0&size=20`**

```json
{
  "content": [
    {"id": 12, "user_unique_id": "E1001", "created_at": "2026-12-07T06:10:00Z",
     "box": {"x": 210, "y": 95, "width": 180, "height": 220},
     "image_url": "http://192.168.0.29:11000/faces/E1001/...?X-Amz-Signature=..."}
  ],
  "page": {"size": 20, "number": 0, "totalElements": 57, "totalPages": 3}
}
```

- `page`는 0부터, `size`는 기본 20, 1~100. 범위를 벗어나면 `422`.
- 정렬은 최신 등록 순(`id` 내림차순) 고정.
- 범위를 넘는 `page`는 빈 `content`와 올바른 `page` 정보를 돌려준다.
- `image_url`은 presigned GET URL, 유효 시간 1시간.
- 이 수정 전에 등록된 행은 `image_url`과 `box`가 `null`이다.
- `user_unique_id` 필터, 정렬 옵션은 넣지 않는다.

**설정 (환경 변수)**

| 이름 | 기본값 | 뜻 |
|---|---|---|
| `S3_ENDPOINT` | 없음 (필수) | rustfs 주소 |
| `S3_BUCKET` | `faces` | 버킷 |
| `S3_ACCESS_KEY` | 없음 (필수) | 접근 키 |
| `S3_SECRET_KEY` | 없음 (필수) | 비밀 키 |

필수 값이 없으면 앱은 어떤 값이 없는지 알리고 시작하지 않는다. 버킷은 앱이 만들지 않는다.

**테스트**

- API 테스트는 메모리 가짜 저장소로 돈다.
- 저장소 테스트는 실제 rustfs에 `test/` 접두사 키로 올리고 URL로 받아 본 뒤 지운다.
  설정이 없거나 접속할 수 없으면 건너뛴다.

---

# 수정 2: 사용자별 조회와 개별 삭제 (2026-12-07)

사용자 요청. 위 설계의 "등록 삭제·조회 API: 넣지 않는다"를 뒤집는다. 인증은 여전히 없다.
경로는 사용자가 정했다(처음에는 `/users/{userUniqueId}/faces`였다가 아래로 바꿨다).

- `GET /faces?userUniqueId=...&page=&size=`: `userUniqueId`를 주면 그 사용자의 얼굴만.
  응답 형태·페이징·정렬은 그대로다. 등록이 없는 사용자는 빈 페이지, `200`(작성자 결정).
- `DELETE /faces/{faceId}`: 얼굴 1건과 사진 삭제. 성공 `204`, 없는 `faceId`는
  `404 {"detail": "face not found"}`.
- 삭제 순서는 사진 먼저, 그다음 행이다. 사진 삭제가 실패하면 `503`이고 아무것도 바뀌지
  않아 다시 시도할 수 있다.

---

# 수정 3: 응답 필드는 camelCase (2026-12-07)

사용자 요청. 모든 응답의 필드 이름을 camelCase로 바꾼다: `user_unique_id` → `userUniqueId`,
`created_at` → `createdAt`, `image_url` → `imageUrl`. 위 문서의 응답 예시는 바꾸기 전
이름으로 적혀 있다. 나머지 필드(`id`, `box`, `similarity`, `faces`, `content`, `page`,
`detail`, `status`)는 원래 한 단어이거나 camelCase라 그대로다. 요청의 폼 필드
`user_unique_id`는 바꾸지 않았다(요청은 응답만이었다).

---

# 수정 3: 인증 추가 (2026-12-09)

사용자 요청. 위의 "인증 없음"을 뒤집는다. `GET /health`를 뺀 모든 엔드포인트가 OAuth 2.0 Bearer JWT를
요구한다. 설계는 `2026-12-09-oauth2-resource-server-design.md`에 있다.
