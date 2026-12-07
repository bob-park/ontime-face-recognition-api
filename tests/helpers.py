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
