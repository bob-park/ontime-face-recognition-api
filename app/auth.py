import json
import urllib.request

import jwt


class AuthNotConfigured(Exception):
    pass


class AuthServerUnavailable(Exception):
    pass


class InvalidToken(Exception):
    pass


def _is_http(url) -> bool:
    return isinstance(url, str) and url.startswith(("http://", "https://"))


def _fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=5) as response:
        return response.read()


class TokenVerifier:
    def __init__(self, issuer: str, audience: str, jwks_client):
        self.issuer = issuer
        self.audience = audience
        self.jwks_client = jwks_client  # jwt.PyJWKClient: caches keys, refetches on an unknown kid

    def verify(self, token: str) -> dict:
        try:
            key = self.jwks_client.get_signing_key_from_jwt(token).key
        except jwt.InvalidTokenError as e:  # the token itself cannot be read
            raise InvalidToken(str(e)) from e
        except (jwt.PyJWTError, OSError, ValueError) as e:
            # PyJWT has no separate error for an unknown kid, so its message is matched.
            # Anything else here (no answer, not JSON, no usable keys) is the server's fault.
            if not isinstance(e, jwt.PyJWKClientConnectionError) and "Unable to find a signing key" in str(e):
                raise InvalidToken(str(e)) from e
            raise AuthServerUnavailable(str(e)) from e
        try:
            return jwt.decode(
                token,
                key,
                algorithms=["RS256"],  # fixed: never trust the algorithm named in the token
                issuer=self.issuer,
                audience=self.audience or None,
                options={"require": ["exp", "iss"], "verify_aud": bool(self.audience)},
            )
        except jwt.PyJWTError as e:
            raise InvalidToken(str(e)) from e


def discover(issuer: str, audience: str) -> TokenVerifier:
    """Build a verifier from the issuer's OpenID discovery document."""
    issuer = issuer.rstrip("/")
    if not _is_http(issuer):
        raise AuthNotConfigured("OAUTH2_ISSUER_URI is not set to an http(s) URL")
    url = f"{issuer}/.well-known/openid-configuration"
    try:
        document = json.loads(_fetch(url))
    except (OSError, ValueError) as e:
        raise AuthNotConfigured(f"cannot read {url}: {e}") from e
    if not isinstance(document, dict):
        raise AuthNotConfigured(f"{url} is not a discovery document")
    document_issuer, jwks_uri = document.get("issuer"), document.get("jwks_uri")
    if not isinstance(document_issuer, str) or document_issuer.rstrip("/") != issuer:
        raise AuthNotConfigured(f"{url} names issuer {document_issuer!r}, expected {issuer!r}")
    if not _is_http(jwks_uri):
        raise AuthNotConfigured(f"{url} has no usable jwks_uri")
    # The document's own spelling: tokens carry `iss` exactly as the server writes it.
    return TokenVerifier(document_issuer, audience, jwt.PyJWKClient(jwks_uri, timeout=5))
