# OAuth 2.0 Resource Server Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every endpoint except `GET /health` requires a valid Bearer JWT issued by the OAuth 2.0 server named in `.env`.

**Architecture:** A new `app/auth.py` holds a `TokenVerifier` (PyJWT) and a `discover()` function that reads the issuer's OpenID discovery document at startup to find the JWKS address. `app/main.py` builds the verifier in `lifespan`, exposes it through a `get_verifier` dependency (the same pattern as `get_engine`/`get_store`), and a `require_token` dependency is attached to the four protected routes.

**Tech Stack:** FastAPI, `PyJWT[crypto]` (`jwt.PyJWKClient`, `jwt.decode`), `urllib.request` for discovery, pytest.

**Spec:** `docs/superpowers/specs/2026-12-09-oauth2-resource-server-design.md`

## Global Constraints

- Branch: `feature/oauth2-resource-server` (already created). Commit after each task.
- One new dependency only: `PyJWT[crypto]`. Add with `uv add 'pyjwt[crypto]'`.
- Env names exactly: `OAUTH2_ISSUER_URI` (required), `OAUTH2_AUDIENCE` (optional; empty = no `aud` check).
- Signature algorithm fixed to `["RS256"]`. Never read the algorithm from the token.
- No switch to turn authentication off. Empty `OAUTH2_ISSUER_URI` refuses to start.
- No scope/role checks. Any valid token passes all four routes.
- 401 responses carry the header `WWW-Authenticate: Bearer`. Do not put the PyJWT error text in the response body; `detail` is `"invalid or missing access token"`.
- JWKS fetch failure during a request is 503 with `detail` `"authentication server unavailable"`.
- Tests never call a real auth server.
- Run tests with `uv run pytest`. DB-backed tests skip themselves when Postgres is unreachable; that is expected.

## Review Focus

Each line is pinned by a test in the task named.

1. Token with no `exp` claim: must be 401 (PyJWT does not require `exp` unless told). Task 1.
2. Token signed with HS256 using the public key as the secret, or `alg: none`: must be 401. Task 1.
3. `Authorization: Basic ...`, `Bearer` with an empty token, or a non-JWT string: 401 with `WWW-Authenticate: Bearer`, never 500. Task 2.
4. Token whose `kid` is not in the JWKS: 401, never 500. Task 1.
5. Discovery document that is unreachable, not JSON, has no `jwks_uri`, or names a different `issuer`: startup refused with `AuthNotConfigured`. Task 1.

---

### Task 1: `app/auth.py` — token verifier and discovery

**Files:**
- Create: `app/auth.py`
- Modify: `pyproject.toml`, `uv.lock` (via `uv add 'pyjwt[crypto]'`)
- Modify: `tests/helpers.py` (token helpers)
- Test: `tests/test_auth.py`

**Interfaces:**
- Produces, in `app/auth.py`:
  - `class AuthNotConfigured(Exception)`
  - `class AuthServerUnavailable(Exception)`
  - `class InvalidToken(Exception)`
  - `class TokenVerifier:` with `__init__(self, issuer: str, audience: str, jwks_client)` and `verify(self, token: str) -> dict`. `jwks_client` is anything with `get_signing_key_from_jwt(token)` returning an object with `.key` (that is `jwt.PyJWKClient`'s shape).
  - `discover(issuer: str, audience: str) -> TokenVerifier`
- Produces, in `tests/helpers.py`:
  - `ISSUER = "https://auth.test"`
  - `PRIVATE_KEY` — one RSA 2048 key generated at import with `cryptography`
  - `class FakeJwks:` with `__init__(self, key=None, error=None)` and `get_signing_key_from_jwt(token)`, which raises `error` if set, otherwise returns an object whose `.key` is `key or PRIVATE_KEY.public_key()`
  - `make_token(key=PRIVATE_KEY, algorithm="RS256", **claims) -> str` — defaults `iss=ISSUER`, `exp=now+300`, `sub="tester"`; a claim passed as `None` is removed

- [ ] **Step 1: Add the dependency**

Run: `uv add 'pyjwt[crypto]'`
Expected: `pyproject.toml` lists `pyjwt[crypto]`; `uv run python -c "import jwt, cryptography"` exits 0.

- [ ] **Step 2: Add the helpers to `tests/helpers.py`** as described under Interfaces.

- [ ] **Step 3: Write the failing tests in `tests/test_auth.py`**

```python
import json
import time

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from app.auth import AuthNotConfigured, AuthServerUnavailable, InvalidToken, TokenVerifier, discover
from helpers import ISSUER, PRIVATE_KEY, FakeJwks, make_token


def verifier(audience="", jwks=None):
    return TokenVerifier(ISSUER, audience, jwks or FakeJwks())


def test_valid_token_returns_claims():
    assert verifier().verify(make_token())["sub"] == "tester"


@pytest.mark.parametrize(
    "claims",
    [
        {"exp": int(time.time()) - 10},  # expired
        {"exp": None},  # no exp at all
        {"iss": "https://evil.test"},
        {"iss": None},
    ],
)
def test_bad_claims_are_rejected(claims):
    with pytest.raises(InvalidToken):
        verifier().verify(make_token(**claims))


def test_token_signed_by_another_key_is_rejected():
    other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    with pytest.raises(InvalidToken):
        verifier().verify(make_token(key=other))


def test_hs256_token_signed_with_the_public_key_is_rejected():
    pem = PRIVATE_KEY.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    # Build by hand: PyJWT refuses to encode HS256 with a PEM key.
    forged = jwt.api_jws.PyJWS().encode(
        json.dumps({"iss": ISSUER, "exp": int(time.time()) + 300}).encode(), "x", algorithm="HS256"
    )
    with pytest.raises(InvalidToken):
        verifier(jwks=FakeJwks(key=pem)).verify(forged)


def test_unsigned_token_is_rejected():
    token = jwt.encode({"iss": ISSUER, "exp": int(time.time()) + 300}, None, algorithm="none")
    with pytest.raises(InvalidToken):
        verifier().verify(token)


@pytest.mark.parametrize("token", ["", "abc", "a.b.c"])
def test_garbage_is_rejected(token):
    with pytest.raises(InvalidToken):
        verifier().verify(token)


def test_audience_is_checked_only_when_configured():
    assert verifier().verify(make_token(aud="anything"))
    assert verifier("face-api").verify(make_token(aud=["other", "face-api"]))
    for claims in ({"aud": "other"}, {}):
        with pytest.raises(InvalidToken):
            verifier("face-api").verify(make_token(**claims))


def test_unknown_kid_is_rejected():
    jwks = FakeJwks(error=jwt.PyJWKClientError("Unable to find a signing key that matches"))
    with pytest.raises(InvalidToken):
        verifier(jwks=jwks).verify(make_token())


def test_jwks_fetch_failure_is_server_unavailable():
    jwks = FakeJwks(error=jwt.PyJWKClientConnectionError("down"))
    with pytest.raises(AuthServerUnavailable):
        verifier(jwks=jwks).verify(make_token())


@pytest.mark.parametrize("issuer", ["", "file:///etc/passwd", "auth.test"])
def test_discover_rejects_missing_or_non_http_issuer(issuer):
    with pytest.raises(AuthNotConfigured):
        discover(issuer, "")


@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        b"[]",
        json.dumps({"issuer": ISSUER}).encode(),  # no jwks_uri
        json.dumps({"issuer": "https://other.test", "jwks_uri": "https://other.test/jwks"}).encode(),
        json.dumps({"issuer": ISSUER, "jwks_uri": "file:///etc/passwd"}).encode(),
    ],
)
def test_discover_rejects_bad_document(monkeypatch, body):
    monkeypatch.setattr("app.auth._fetch", lambda url: body)
    with pytest.raises(AuthNotConfigured):
        discover(ISSUER, "")


def test_discover_unreachable_server(monkeypatch):
    def down(url):
        raise OSError("connection refused")

    monkeypatch.setattr("app.auth._fetch", down)
    with pytest.raises(AuthNotConfigured, match="connection refused"):
        discover(ISSUER, "")


def test_discover_reads_the_well_known_document(monkeypatch):
    seen = []

    def fetch(url):
        seen.append(url)
        return json.dumps({"issuer": ISSUER, "jwks_uri": ISSUER + "/oauth2/jwks"}).encode()

    monkeypatch.setattr("app.auth._fetch", fetch)
    v = discover(ISSUER + "/", "face-api")  # a trailing slash in .env is tolerated
    assert seen == [ISSUER + "/.well-known/openid-configuration"]
    assert isinstance(v, TokenVerifier)
```

- [ ] **Step 4: Run the tests to see them fail**

Run: `uv run pytest tests/test_auth.py -q`
Expected: collection error, `No module named 'app.auth'`.

- [ ] **Step 5: Implement `app/auth.py`**

- `_fetch(url: str) -> bytes`: `urllib.request.urlopen(url, timeout=5)`, returns the body. Kept separate only so tests can replace it.
- `discover(issuer, audience)`:
  - strip a trailing `/` from `issuer`; if it does not start with `http://` or `https://`, raise `AuthNotConfigured("OAUTH2_ISSUER_URI is not set ...")`.
  - fetch `{issuer}/.well-known/openid-configuration`; any `OSError` or `ValueError` (includes `URLError`, JSON errors) or a non-dict body raises `AuthNotConfigured` naming the URL and the cause.
  - the document's `issuer` (trailing `/` stripped) must equal the configured one, and `jwks_uri` must be an `http(s)://` string; otherwise `AuthNotConfigured`.
  - return `TokenVerifier(issuer, audience, jwt.PyJWKClient(jwks_uri))`. `PyJWKClient` caches keys and refetches on an unknown `kid` by default; add no cache of your own.
  - Compare `iss` against the issuer exactly as the document spells it (keep the document's own string for the `iss` check, so an issuer that really ends in `/` still matches its tokens).
- `TokenVerifier.verify(token)`:
  - `key = self.jwks_client.get_signing_key_from_jwt(token).key`
  - `jwt.decode(token, key, algorithms=["RS256"], issuer=self.issuer, audience=self.audience or None, options={"require": ["exp", "iss"], "verify_aud": bool(self.audience)})`
  - exception mapping, in this order: `jwt.PyJWKClientConnectionError` → `AuthServerUnavailable`; any other `jwt.PyJWTError` → `InvalidToken`. Chain with `from e`.

- [ ] **Step 6: Run the tests**

Run: `uv run pytest tests/test_auth.py -q`
Expected: all pass. If `test_hs256_...` or `test_unsigned_...` cannot build its forged token with the installed PyJWT, build the token by hand (base64url header.payload.signature) rather than deleting the test.

- [ ] **Step 7: Commit**

```bash
git add app/auth.py tests/test_auth.py tests/helpers.py pyproject.toml uv.lock
git commit -m "feat: verify OAuth 2.0 JWT access tokens against the issuer's JWKS"
```

---

### Task 2: Require the token on the API, settings, docs

**Files:**
- Modify: `app/config.py` (two `Settings` fields, two `load_settings` lines)
- Modify: `app/main.py` (lifespan, `get_verifier`, `require_token`, four route decorators)
- Modify: `tests/test_api.py` (`client` fixture, `test_register_then_search_with_real_model`, new tests)
- Modify: `tests/test_environment.py` (settings test)
- Modify: `.env.example`, `.env` (add the two keys; in `.env` leave the issuer value for the user to fill and say so in the report — do not print the file's other values)
- Modify: `README.md`, `docs/superpowers/specs/2026-12-07-face-recognition-api-design.md`

**Interfaces:**
- Consumes from Task 1: `discover`, `TokenVerifier.verify`, `AuthNotConfigured`, `AuthServerUnavailable`, `InvalidToken`; test helpers `ISSUER`, `FakeJwks`, `make_token`.
- Produces in `app/main.py`: `get_verifier(request: Request) -> TokenVerifier` (reads `request.app.state.verifier`) and `require_token(...) -> dict` (the claims).

- [ ] **Step 1: Write the failing tests**

In `tests/test_api.py`, change the `client` fixture: add `app.dependency_overrides[get_verifier] = lambda: TokenVerifier(ISSUER, "", FakeJwks())` and build the client as `TestClient(app, headers={"Authorization": f"Bearer {make_token()}"})`. Do the same two things in `test_register_then_search_with_real_model`. Then add:

```python
PROTECTED = [
    ("post", "/faces"),
    ("get", "/faces"),
    ("delete", "/faces/1"),
    ("post", "/faces/recognize"),
]


@pytest.mark.parametrize("method,path", PROTECTED)
@pytest.mark.parametrize(
    "header",
    [None, "Basic dXNlcjpwYXNz", "Bearer", "Bearer ", "Bearer not-a-jwt", "bearer a.b.c"],
)
def test_protected_routes_reject_missing_or_bad_token(client, method, path, header):
    headers = {"Authorization": header} if header else {}
    client.headers.pop("Authorization")
    r = client.request(method, path, headers=headers)
    assert r.status_code == 401
    assert r.headers["WWW-Authenticate"] == "Bearer"
    assert r.json() == {"detail": "invalid or missing access token"}


@pytest.mark.parametrize("method,path", PROTECTED)
def test_protected_routes_reject_expired_token(client, method, path):
    expired = make_token(exp=int(time.time()) - 10)
    r = client.request(method, path, headers={"Authorization": f"Bearer {expired}"})
    assert r.status_code == 401


def test_auth_is_checked_before_the_body(client):
    client.headers.pop("Authorization")
    assert client.post("/faces").status_code == 401  # not 422 for the missing form


def test_health_needs_no_token(client):
    client.headers.pop("Authorization")
    assert client.get("/health").status_code == 200


def test_auth_server_down_is_503(client):
    app.dependency_overrides[get_verifier] = lambda: TokenVerifier(
        ISSUER, "", FakeJwks(error=jwt.PyJWKClientConnectionError("down"))
    )
    r = client.get("/faces")
    assert r.status_code == 503
    assert r.json() == {"detail": "authentication server unavailable"}
```

In `tests/test_environment.py` add:

```python
def test_oauth2_settings_from_env(monkeypatch):
    monkeypatch.delenv("OAUTH2_ISSUER_URI", raising=False)
    monkeypatch.delenv("OAUTH2_AUDIENCE", raising=False)
    s = load_settings()
    assert s.oauth2_issuer_uri == "" and s.oauth2_audience == ""
    monkeypatch.setenv("OAUTH2_ISSUER_URI", "https://auth.example.com")
    monkeypatch.setenv("OAUTH2_AUDIENCE", "face-api")
    s = load_settings()
    assert (s.oauth2_issuer_uri, s.oauth2_audience) == ("https://auth.example.com", "face-api")
```

- [ ] **Step 2: Run to see them fail**

Run: `uv run pytest tests/test_api.py tests/test_environment.py -q`
Expected: import error for `get_verifier` from `app.main`.

- [ ] **Step 3: Settings**

`Settings` gains `oauth2_issuer_uri: str = ""` and `oauth2_audience: str = ""` after the S3 fields (defaults keep the existing positional `Settings("unused", 0.8, 0.9, Path("models"))` calls in tests working). `load_settings` reads `OAUTH2_ISSUER_URI` and `OAUTH2_AUDIENCE`, default `""`.

- [ ] **Step 4: Wire into `app/main.py`**

- `lifespan`: inside the existing `try`, **first** line, `app.state.verifier = discover(settings.oauth2_issuer_uri, settings.oauth2_audience)` (cheapest check first, before loading models); add `AuthNotConfigured` to the existing `except` tuple so it logs `cannot start: ...` and re-raises like the others.
- `get_verifier(request)` next to `get_engine`.
- `require_token(credentials: HTTPAuthorizationCredentials | None = Depends(HTTPBearer(auto_error=False)), verifier: TokenVerifier = Depends(get_verifier)) -> dict`: no credentials or `InvalidToken` → `HTTPException(401, "invalid or missing access token", headers={"WWW-Authenticate": "Bearer"})`; `AuthServerUnavailable` → log it with `logger.error` and `HTTPException(503, "authentication server unavailable")`.
- Add `dependencies=[Depends(require_token)]` to the decorators of `register_face`, `get_faces`, `delete_one_face`, `recognize_faces`. Not to `health`. Using `HTTPBearer` also puts the Authorize button in `/docs`.

- [ ] **Step 5: Run the whole suite**

Run: `uv run pytest -q`
Expected: no failures (skips for missing DB/models/store are fine). If `test_auth_is_checked_before_the_body` gets 422, the dependency is attached as a function parameter instead of in the decorator's `dependencies=`; move it.

- [ ] **Step 6: Env files and docs**

- `.env.example`: append
  ```
  OAUTH2_ISSUER_URI=https://AUTH_HOST
  OAUTH2_AUDIENCE=
  ```
- `.env`: append the same two keys if absent (issuer left as the placeholder for the user to fill).
- `README.md`:
  - replace the "인증이 없다 ..." bullet under **하지 않는 것** with one line stating that scope/role 구분 is not done (any valid token can call all four routes);
  - add the two variables to the settings table near the `S3_*` rows (`OAUTH2_ISSUER_URI` 없음 (필수); `OAUTH2_AUDIENCE` 없음 — 비우면 `aud` 검사 안 함);
  - add a short "인증" section: every route except `/health` needs `Authorization: Bearer <JWT>`; RS256; the server reads `{issuer}/.well-known/openid-configuration` at startup and refuses to start when it cannot; 401 / 503 meanings; one `curl -H "Authorization: Bearer $TOKEN" ...` example.
- `docs/superpowers/specs/2026-12-07-face-recognition-api-design.md`: append a dated note (same style as the note at its line 287) saying authentication was added on 2026-12-09 and pointing to the new spec. Do not rewrite the old text.

- [ ] **Step 7: Start-up check**

Run: `OAUTH2_ISSUER_URI= uv run uvicorn app.main:app --port 8099`
Expected: exits with a log line `cannot start: OAUTH2_ISSUER_URI is not set ...`. (It must not reach "Application startup complete".)

- [ ] **Step 8: Commit**

```bash
git add app/config.py app/main.py tests/test_api.py tests/test_environment.py .env.example README.md docs/superpowers/specs/2026-12-07-face-recognition-api-design.md
git commit -m "feat: require an OAuth 2.0 bearer token on every route except /health"
```
(`.env` is git-ignored and is not committed.)
