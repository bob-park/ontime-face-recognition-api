from dataclasses import asdict

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

from app.matching import Box

SCHEMA = """
CREATE TABLE IF NOT EXISTS face (
    id             bigserial PRIMARY KEY,
    user_unique_id text        NOT NULL,
    embedding      vector(512) NOT NULL,
    created_at     timestamptz NOT NULL DEFAULT now()
)
"""


class VectorExtensionMissing(RuntimeError):
    pass


def init_schema(conn: psycopg.Connection) -> None:
    """Create the vector extension and the face table. Does not commit."""
    try:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    except psycopg.errors.InsufficientPrivilege as e:
        raise VectorExtensionMissing(
            "the pgvector extension is not installed and this database user may not create it. "
            "A database administrator must run: CREATE EXTENSION vector"
        ) from e
    conn.execute(SCHEMA)
    # Added after the first release; NULL for faces registered before then.
    conn.execute("ALTER TABLE face ADD COLUMN IF NOT EXISTS image_key text")
    conn.execute("ALTER TABLE face ADD COLUMN IF NOT EXISTS box jsonb")


def open_connection(database_url: str) -> psycopg.Connection:
    """Connect and register the vector type. The schema must already exist."""
    conn = psycopg.connect(database_url, autocommit=True)
    register_vector(conn)
    return conn


def insert_face(
    conn: psycopg.Connection,
    user_unique_id: str,
    embedding: np.ndarray,
    image_key: str | None = None,
    box: Box | None = None,
) -> int:
    return conn.execute(
        "INSERT INTO face (user_unique_id, embedding, image_key, box) VALUES (%s, %s, %s, %s) RETURNING id",
        (user_unique_id, embedding, image_key, Jsonb(asdict(box)) if box else None),
    ).fetchone()[0]


def nearest(
    conn: psycopg.Connection, embedding: np.ndarray, exclude_user: str | None = None
) -> tuple[str, float] | None:
    """The registration with the highest cosine similarity, as (user_unique_id, similarity)."""
    # No vector index: an exact scan is fast enough up to tens of thousands of rows.
    if exclude_user is None:
        where, params = "", (embedding, embedding)
    else:
        where, params = "WHERE user_unique_id <> %s", (embedding, exclude_user, embedding)
    row = conn.execute(
        f"SELECT user_unique_id, 1 - (embedding <=> %s) FROM face {where} ORDER BY embedding <=> %s LIMIT 1",
        params,
    ).fetchone()
    return (row[0], float(row[1])) if row else None


FACE_COLUMNS = "id, user_unique_id, created_at, image_key, box"


def list_faces(
    conn: psycopg.Connection, limit: int, offset: int, user_unique_id: str | None = None
) -> list[tuple]:
    """Rows of (id, user_unique_id, created_at, image_key, box), newest first; optionally one user's."""
    where, params = ("", ()) if user_unique_id is None else ("WHERE user_unique_id = %s", (user_unique_id,))
    return conn.execute(
        f"SELECT {FACE_COLUMNS} FROM face {where} ORDER BY id DESC LIMIT %s OFFSET %s",
        (*params, limit, offset),
    ).fetchall()


def count_faces(conn: psycopg.Connection, user_unique_id: str | None = None) -> int:
    where, params = ("", ()) if user_unique_id is None else ("WHERE user_unique_id = %s", (user_unique_id,))
    return conn.execute(f"SELECT count(*) FROM face {where}", params).fetchone()[0]


def get_face(conn: psycopg.Connection, face_id: int, user_unique_id: str) -> tuple | None:
    """One face of the given user, as a list_faces row; None when that user has no such face."""
    return conn.execute(
        f"SELECT {FACE_COLUMNS} FROM face WHERE id = %s AND user_unique_id = %s", (face_id, user_unique_id)
    ).fetchone()


def delete_face(conn: psycopg.Connection, face_id: int) -> None:
    conn.execute("DELETE FROM face WHERE id = %s", (face_id,))
