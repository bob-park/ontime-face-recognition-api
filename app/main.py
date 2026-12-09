import logging
from contextlib import asynccontextmanager
from uuid import uuid4

import botocore.exceptions
import psycopg
from fastapi import Depends, FastAPI, File, Form, HTTPException, Path, Query, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.auth import AuthNotConfigured, AuthServerUnavailable, InvalidToken, TokenVerifier, discover

from app.config import MAX_UPLOAD_BYTES, Settings, load_settings
from app.db import (
    VectorExtensionMissing,
    count_faces,
    delete_face,
    get_face,
    init_schema,
    insert_face,
    list_faces,
    nearest,
    open_connection,
)
from app.face import FaceEngine, InvalidImage
from app.matching import Candidate, resolve_matches
from app.storage import ImageStore, StorageNotConfigured, image_type

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = load_settings()
    try:
        app.state.verifier = discover(settings.oauth2_issuer_uri, settings.oauth2_audience)
        app.state.engine = FaceEngine(settings.model_dir, settings.detect_score_threshold)
        app.state.store = ImageStore(
            settings.s3_endpoint, settings.s3_bucket, settings.s3_access_key, settings.s3_secret_key
        )
        with psycopg.connect(settings.database_url) as conn:  # commits on exit
            init_schema(conn)
    except (AuthNotConfigured, FileNotFoundError, VectorExtensionMissing, StorageNotConfigured) as e:
        logger.error("cannot start: %s", e)
        raise
    app.state.settings = settings
    yield


app = FastAPI(title="Face Recognition API", lifespan=lifespan)


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_engine(request: Request) -> FaceEngine:
    return request.app.state.engine


def get_store(request: Request) -> ImageStore:
    return request.app.state.store


def get_verifier(request: Request) -> TokenVerifier:
    return request.app.state.verifier


def require_token(
    credentials: HTTPAuthorizationCredentials | None = Depends(HTTPBearer(auto_error=False)),
    verifier: TokenVerifier = Depends(get_verifier),
) -> dict:
    """The claims of a valid access token, or 401."""
    try:
        if credentials is None:
            raise InvalidToken("no bearer token")
        return verifier.verify(credentials.credentials)
    except InvalidToken:
        # The reason is deliberately not revealed to the caller.
        raise HTTPException(401, "invalid or missing access token", headers={"WWW-Authenticate": "Bearer"})
    except AuthServerUnavailable as e:
        logger.error("authentication server error: %s", e)
        raise HTTPException(503, "authentication server unavailable")


authenticated = [Depends(require_token)]


def get_conn(settings: Settings = Depends(get_settings)):
    # shortcut: a new connection per request, assumes a few tablets. Switch to psycopg_pool when slow.
    conn = open_connection(settings.database_url)
    try:
        yield conn
    finally:
        conn.close()


@app.exception_handler(psycopg.OperationalError)
def database_unavailable(request: Request, exc: psycopg.OperationalError):
    return JSONResponse({"detail": "database unavailable"}, status_code=503)


@app.exception_handler(botocore.exceptions.BotoCoreError)
@app.exception_handler(botocore.exceptions.ClientError)
def storage_unavailable(request: Request, exc: Exception):
    logger.error("image storage error: %s", exc)
    return JSONResponse({"detail": "image storage unavailable"}, status_code=503)


def read_image(image: UploadFile) -> bytes:
    data = image.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "image larger than 10MB")
    return data


def find_faces(data: bytes, engine: FaceEngine):
    try:
        return engine.analyze(data)
    except InvalidImage as e:
        raise HTTPException(400, str(e))


@app.post("/faces", status_code=201, dependencies=authenticated)
def register_face(
    user_unique_id: str = Form(),
    image: UploadFile = File(),
    engine: FaceEngine = Depends(get_engine),
    store: ImageStore = Depends(get_store),
    conn: psycopg.Connection = Depends(get_conn),
    settings: Settings = Depends(get_settings),
):
    user_unique_id = user_unique_id.strip()
    if not 1 <= len(user_unique_id) <= 255:
        raise HTTPException(422, "user_unique_id must be 1 to 255 characters")
    data = read_image(image)
    faces = find_faces(data, engine)
    if len(faces) != 1:
        raise HTTPException(422, f"expected exactly 1 face, found {len(faces)}")
    face = faces[0]
    with conn.transaction():
        other = nearest(conn, face.embedding, exclude_user=user_unique_id)
        if other and other[1] >= settings.match_threshold:
            # The other user's id is deliberately not revealed to the caller.
            raise HTTPException(409, "face already registered as another user")
        extension, content_type = image_type(data)
        key = f"{user_unique_id}/{uuid4().hex}.{extension}"
        store.put(key, data, content_type)
        try:
            face_id = insert_face(conn, user_unique_id, face.embedding, key, face.box)
        except Exception:
            store.delete(key)  # do not leave a photo that no row points to
            raise
    return {"id": face_id, "userUniqueId": user_unique_id, "box": face.box}


@app.get("/faces", dependencies=authenticated)
def get_faces(
    user_unique_id: str | None = Query(None, alias="userUniqueId"),
    page: int = Query(0, ge=0, le=1_000_000),
    size: int = Query(20, ge=1, le=100),
    store: ImageStore = Depends(get_store),
    conn: psycopg.Connection = Depends(get_conn),
):
    """Registered faces, newest first, in the shape of Spring's PagedModel.

    With userUniqueId, only that user's faces; an unknown user has an empty page.
    """
    total = count_faces(conn, user_unique_id)
    content = [
        {
            "id": face_id,
            "userUniqueId": uid,
            "createdAt": created_at,
            "box": box,
            "imageUrl": store.url(image_key) if image_key else None,
        }
        for face_id, uid, created_at, image_key, box in list_faces(conn, size, page * size, user_unique_id)
    ]
    return {
        "content": content,
        "page": {"size": size, "number": page, "totalElements": total, "totalPages": -(-total // size)},
    }


@app.delete("/faces/{face_id}", status_code=204, dependencies=authenticated)
def delete_one_face(
    face_id: int = Path(ge=1, le=2**63 - 1),
    store: ImageStore = Depends(get_store),
    conn: psycopg.Connection = Depends(get_conn),
):
    """Delete one registered face and its photo."""
    row = get_face(conn, face_id)
    if row is None:
        raise HTTPException(404, "face not found")
    image_key = row[3]
    if image_key:
        # Photo first: if this fails the face is untouched and the request can simply be retried.
        store.delete(image_key)
    delete_face(conn, face_id)
    return Response(status_code=204)


@app.post("/faces/recognize", dependencies=authenticated)
def recognize_faces(
    image: UploadFile = File(),
    engine: FaceEngine = Depends(get_engine),
    conn: psycopg.Connection = Depends(get_conn),
    settings: Settings = Depends(get_settings),
):
    candidates = []
    for face in find_faces(read_image(image), engine):
        match = nearest(conn, face.embedding)
        candidates.append(Candidate(face.box, *(match or (None, None))))
    return {"faces": resolve_matches(candidates, settings.match_threshold)}


@app.get("/health")
def health(engine: FaceEngine = Depends(get_engine), conn: psycopg.Connection = Depends(get_conn)):
    conn.execute("SELECT 1")
    return {"status": "ok"}
