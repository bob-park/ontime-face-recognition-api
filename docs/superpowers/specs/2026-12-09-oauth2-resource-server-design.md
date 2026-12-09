# OAuth 2.0 Resource Server 전환 설계

날짜: 2026-12-09 · 브랜치: `feature/oauth2-resource-server` · 크기: 작은 변경

## 의도

지금 API는 인증이 없어서 내부망의 누구나 전 임직원의 얼굴 사진 URL을 조회하고 삭제할 수 있다
(README의 경고). 요청마다 OAuth 2.0 access token을 검증하는 Resource Server로 바꿔 이를 막는다.

## 목표 / 하지 않는 것

- 목표: `/health`를 뺀 모든 엔드포인트가 유효한 Bearer JWT를 요구한다.
- 목표: 인증 서버 정보는 `.env`로 받는다.
- 하지 않음: scope·role별 권한 구분 (요청에 없음, 작성자 결정). 유효한 토큰이면 4개 모두 통과.
- 하지 않음: 토큰 발급, 로그인, opaque 토큰 introspection, 인증을 끄는 스위치.
- 실패로 보는 것: 설정이 비었을 때 인증 없이 열린 채로 뜨는 것.

## 접근 방식

| | 방식 | 장단점 |
|---|---|---|
| **A (선택)** | `.env`에 issuer만. 시작 시 `{issuer}/.well-known/openid-configuration`에서 JWKS 주소 탐색 | 값 하나로 끝, Spring `issuer-uri`와 같은 방식. 인증 서버가 꺼져 있으면 시작 실패 |
| B | issuer와 JWKS 주소를 둘 다 `.env`에 | 인증 서버 없이도 뜸. 서버마다 다른 경로를 직접 맞춰야 함 |
| 제외 | opaque 토큰 introspection | 사용자가 JWT를 선택 |
| 제외 | Authlib, 게이트웨이 검증 | 같은 일에 더 큰 의존성 / 요청과 다름 |

사용자가 JWT와 A를 골랐다.

## 설계

**설정** (`app/config.py`의 `Settings`, `.env.example`, `.env`)

```
OAUTH2_ISSUER_URI=https://auth.example.com   # 필수
OAUTH2_AUDIENCE=                             # 선택. 비우면 aud 검사 안 함
```

**새 파일 `app/auth.py`**

- 시작 시(lifespan) discovery 문서를 읽어 `jwks_uri`를 얻고, PyJWT의 `PyJWKClient`를 만든다.
  키는 메모리에 캐시되고 모르는 `kid`가 오면 다시 받는다 (PyJWT 기본 동작).
- `OAUTH2_ISSUER_URI`가 비었거나 discovery가 실패하면 기존 모델·DB·S3와 같이
  `cannot start: ...`를 남기고 시작을 거부한다.
- 의존성 함수 하나: `Authorization: Bearer` 헤더에서 토큰을 꺼내 서명(RS256 고정), `exp`, `iss`,
  (설정 시) `aud`를 검증한다.

**적용** (`app/main.py`)

- `POST /faces`, `GET /faces`, `DELETE /faces/{faceId}`, `POST /faces/recognize`에 의존성을 건다.
- `GET /health`는 열어 둔다 (컨테이너 헬스체크용, 작성자 결정).

**응답**

| 상황 | 응답 |
|---|---|
| 헤더 없음 / Bearer 아님 / 서명·만료·issuer·audience 불일치 | 401, `WWW-Authenticate: Bearer` |
| 검증 중 JWKS를 받지 못함 (인증 서버 장애) | 503 `authentication server unavailable` |

**의존성**: `PyJWT[crypto]` 하나 추가 (RSA 서명 검증에 표준 라이브러리로는 부족).

**테스트**

- 실제 인증 서버 없이: 테스트에서 RSA 키를 만들어 토큰을 서명하고, 키 조회 부분만 그 키로 바꾼다.
- 추가: 토큰 없음 401, 만료 401, 다른 키 서명 401, issuer 불일치 401, audience 불일치 401,
  유효 토큰 통과, `/health`는 토큰 없이 200.
- 기존 `tests/test_api.py`는 유효 토큰을 기본으로 보내도록 고친다.

**문서**: README와 기존 설계 문서의 "인증 없음" 문구를 갱신한다.

## 구현자에게 맡기는 것

- discovery 호출을 `urllib`로 할지 등 `auth.py` 내부 구조
- 테스트에서 키 조회를 바꾸는 방법 (`dependency_overrides` 등 기존 패턴을 따른다)
