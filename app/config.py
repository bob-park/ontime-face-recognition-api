import os
from dataclasses import dataclass
from pathlib import Path

MAX_UPLOAD_BYTES = 10 * 1024 * 1024


@dataclass(frozen=True)
class Settings:
    database_url: str
    match_threshold: float
    detect_score_threshold: float
    model_dir: Path
    s3_endpoint: str = ""
    s3_bucket: str = "faces"
    s3_access_key: str = ""
    s3_secret_key: str = ""
    oauth2_issuer_uri: str = ""
    oauth2_audience: str = ""


def load_settings() -> Settings:
    env = os.environ.get
    return Settings(
        database_url=env("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/faces"),
        match_threshold=float(env("MATCH_THRESHOLD", "0.8")),
        detect_score_threshold=float(env("DETECT_SCORE_THRESHOLD", "0.9")),
        model_dir=Path(env("MODEL_DIR", "models")),
        s3_endpoint=env("S3_ENDPOINT", ""),
        s3_bucket=env("S3_BUCKET", "faces"),
        s3_access_key=env("S3_ACCESS_KEY", ""),
        s3_secret_key=env("S3_SECRET_KEY", ""),
        oauth2_issuer_uri=env("OAUTH2_ISSUER_URI", ""),
        oauth2_audience=env("OAUTH2_AUDIENCE", ""),
    )
