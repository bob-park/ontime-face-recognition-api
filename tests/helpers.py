import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

IMAGES = Path(__file__).parent / "images"


def image_bytes(name: str) -> bytes:
    return (IMAGES / name).read_bytes()


def load(name: str) -> np.ndarray:
    return cv2.imread(str(IMAGES / name))


def encode_jpeg(img: np.ndarray) -> bytes:
    return cv2.imencode(".jpg", img)[1].tobytes()


def side_by_side(left: str, right: str) -> tuple[bytes, int]:
    """Both images joined horizontally, and the width of the left one."""
    a, b = load(left), load(right)
    return encode_jpeg(np.hstack([a, b])), a.shape[1]


def upscaled(name: str, factor: int) -> bytes:
    return encode_jpeg(cv2.resize(load(name), None, fx=factor, fy=factor))


def exif_rotated(name: str) -> bytes:
    """Pixels stored sideways with EXIF Orientation=6, so viewers show it upright."""
    exif = Image.Exif()
    exif[0x0112] = 6
    buf = io.BytesIO()
    Image.open(IMAGES / name).rotate(90, expand=True).save(buf, "JPEG", exif=exif)
    return buf.getvalue()


def as_rgba_png(name: str) -> bytes:
    return cv2.imencode(".png", cv2.cvtColor(load(name), cv2.COLOR_BGR2BGRA))[1].tobytes()


def unit(i: int) -> np.ndarray:
    """Unit vector along axis i, as a stand-in embedding."""
    v = np.zeros(512, np.float32)
    v[i] = 1.0
    return v


def small_face_in_large_frame(name: str, face_scale: float) -> bytes:
    """The portrait shrunk and pasted into a grey 4000x3000 frame, like someone standing far away."""
    face = cv2.resize(load(name), None, fx=face_scale, fy=face_scale, interpolation=cv2.INTER_AREA)
    canvas = np.full((3000, 4000, 3), 128, np.uint8)
    canvas[1000:1000 + face.shape[0], 1500:1500 + face.shape[1]] = face
    return encode_jpeg(canvas)


def png_claiming_size(width: int, height: int) -> bytes:
    """A well-formed PNG whose header claims a size its data does not have."""
    import struct
    import zlib

    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(b"\x00")) + chunk(b"IEND", b"")


ISSUER = "https://auth.test"
def _generate_key():
    from cryptography.hazmat.primitives.asymmetric import rsa

    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


PRIVATE_KEY = _generate_key()  # one RSA key for every test token


class FakeJwks:
    """Stands in for jwt.PyJWKClient: hands back one key, or raises."""

    def __init__(self, key=None, error=None):
        self.key = key or PRIVATE_KEY.public_key()
        self.error = error

    def get_signing_key_from_jwt(self, token):
        if self.error:
            raise self.error
        return self


def make_token(key=PRIVATE_KEY, algorithm="RS256", **claims) -> str:
    """A signed access token; pass a claim as None to leave it out."""
    import time

    import jwt

    payload = {"iss": ISSUER, "exp": int(time.time()) + 300, "sub": "tester"} | claims
    return jwt.encode({k: v for k, v in payload.items() if v is not None}, key, algorithm=algorithm)
