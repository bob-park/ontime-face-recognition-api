from uuid import uuid4

import httpx
import pytest

from app.storage import ImageStore, StorageNotConfigured, image_type


def test_image_type():
    assert image_type(b"\xff\xd8\xff\xe0rest") == ("jpg", "image/jpeg")
    assert image_type(b"\x89PNG\r\n\x1a\nrest") == ("png", "image/png")
    assert image_type(b"hello") == ("bin", "application/octet-stream")


def test_missing_settings_are_named():
    with pytest.raises(StorageNotConfigured, match="S3_ENDPOINT.*S3_SECRET_KEY"):
        ImageStore("", "faces", "key", "")


@pytest.mark.parametrize("name", ["plain", "with/slash", "with space", "한글"])
def test_put_url_delete_roundtrip(store, name):
    key = f"test/{name}/{uuid4().hex}.jpg"
    store.put(key, b"jpeg-bytes", "image/jpeg")
    try:
        r = httpx.get(store.url(key))
        assert r.status_code == 200 and r.content == b"jpeg-bytes"
        assert r.headers["content-type"] == "image/jpeg"
    finally:
        store.delete(key)
    assert httpx.get(store.url(key)).status_code == 404


def test_url_expires_in_an_hour(store):
    assert "X-Amz-Expires=3600" in store.url("test/x.jpg")


def test_unreachable_store_fails_fast():
    """An unreachable store must turn into an error within seconds, not hang a request for minutes."""
    import time

    import botocore.exceptions

    store = ImageStore("http://10.255.255.1:9", "faces", "key", "secret")  # blackholed address
    started = time.monotonic()
    with pytest.raises(botocore.exceptions.BotoCoreError):
        store.put("test/x.jpg", b"x", "image/jpeg")
    assert time.monotonic() - started < 8
