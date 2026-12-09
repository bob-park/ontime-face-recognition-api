import base64
import hmac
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
    # Built by hand: PyJWT refuses to sign HS256 with a PEM key.
    b64 = lambda raw: base64.urlsafe_b64encode(raw).rstrip(b"=")
    body = b64(b'{"alg":"HS256","typ":"JWT"}') + b"." + b64(
        json.dumps({"iss": ISSUER, "exp": int(time.time()) + 300}).encode()
    )
    forged = (body + b"." + b64(hmac.new(pem, body, "sha256").digest())).decode()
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
