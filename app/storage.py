import boto3
from botocore.config import Config

URL_EXPIRES_SECONDS = 3600


class StorageNotConfigured(RuntimeError):
    pass


def image_type(data: bytes) -> tuple[str, str]:
    """File extension and Content-Type, from the leading bytes."""
    if data.startswith(b"\xff\xd8\xff"):
        return "jpg", "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png", "image/png"
    return "bin", "application/octet-stream"


class ImageStore:
    def __init__(self, endpoint: str, bucket: str, access_key: str, secret_key: str):
        required = {"S3_ENDPOINT": endpoint, "S3_BUCKET": bucket, "S3_ACCESS_KEY": access_key, "S3_SECRET_KEY": secret_key}
        missing = [name for name, value in required.items() if not value]
        if missing:
            raise StorageNotConfigured(f"image storage settings missing: {', '.join(missing)}")
        self._bucket = bucket
        self._client = boto3.client(
            "s3",
            endpoint_url=endpoint,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name="us-east-1",
            config=Config(
                signature_version="s3v4",
                s3={"addressing_style": "path"},  # a self-hosted endpoint has no per-bucket hostnames
                # Fail in seconds when the store is down: the defaults (60s, with retries) would
                # hold request threads for minutes and stall face search along with registration.
                connect_timeout=3,
                read_timeout=10,
                retries={"max_attempts": 1, "mode": "standard"},
            ),
        )

    def check(self) -> None:
        """Raise a botocore error when the bucket cannot be reached."""
        self._client.head_bucket(Bucket=self._bucket)

    def put(self, key: str, data: bytes, content_type: str) -> None:
        self._client.put_object(Bucket=self._bucket, Key=key, Body=data, ContentType=content_type)

    def delete(self, key: str) -> None:
        self._client.delete_object(Bucket=self._bucket, Key=key)

    def url(self, key: str) -> str:
        """A presigned GET URL. Computed locally, no network call."""
        return self._client.generate_presigned_url(
            "get_object", Params={"Bucket": self._bucket, "Key": key}, ExpiresIn=URL_EXPIRES_SECONDS
        )
