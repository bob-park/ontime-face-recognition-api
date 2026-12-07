import logging
from contextlib import asynccontextmanager

import psycopg
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from app.config import MAX_UPLOAD_BYTES, Settings, load_settings
from app.db import VectorExtensionMissing, init_schema, insert_face, nearest, open_connection
from app.face import FaceEngine, InvalidImage
from app.matching import Candidate, resolve_matches

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = load_settings()
    try:
        app.state.engine = FaceEngine(settings.model_dir, settings.detect_score_threshold)
        with psycopg.connect(settings.database_url) as conn:  # commits on exit
            init_schema(conn)
    except (FileNotFoundError, VectorExtensionMissing) as e:
        logger.error("cannot start: %s", e)
        raise
    app.state.settings = settings
    yield


app = FastAPI(title="Face Recognition API", lifespan=lifespan)


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_engine(request: Request) -> FaceEngine:
    return request.app.state.engine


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


def read_faces(image: UploadFile, engine: FaceEngine):
    data = image.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "image larger than 10MB")
    try:
        return engine.analyze(data)
    except InvalidImage as e:
        raise HTTPException(400, str(e))


@app.post("/faces", status_code=201)
def register_face(
    user_unique_id: str = Form(),
    image: UploadFile = File(),
    engine: FaceEngine = Depends(get_engine),
    conn: psycopg.Connection = Depends(get_conn),
    settings: Settings = Depends(get_settings),
):
    user_unique_id = user_unique_id.strip()
    if not 1 <= len(user_unique_id) <= 255:
        raise HTTPException(422, "user_unique_id must be 1 to 255 characters")
    faces = read_faces(image, engine)
    if len(faces) != 1:
        raise HTTPException(422, f"expected exactly 1 face, found {len(faces)}")
    face = faces[0]
    with conn.transaction():
        other = nearest(conn, face.embedding, exclude_user=user_unique_id)
        if other and other[1] >= settings.match_threshold:
            # The other user's id is deliberately not revealed to the caller.
            raise HTTPException(409, "face already registered as another user")
        face_id = insert_face(conn, user_unique_id, face.embedding)
    return {"id": face_id, "user_unique_id": user_unique_id, "box": face.box}


@app.post("/faces/search")
def search_faces(
    image: UploadFile = File(),
    engine: FaceEngine = Depends(get_engine),
    conn: psycopg.Connection = Depends(get_conn),
    settings: Settings = Depends(get_settings),
):
    candidates = []
    for face in read_faces(image, engine):
        match = nearest(conn, face.embedding)
        candidates.append(Candidate(face.box, *(match or (None, None))))
    return {"faces": resolve_matches(candidates, settings.match_threshold)}


@app.get("/health")
def health(engine: FaceEngine = Depends(get_engine), conn: psycopg.Connection = Depends(get_conn)):
    conn.execute("SELECT 1")
    return {"status": "ok"}
