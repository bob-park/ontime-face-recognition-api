import numpy as np
import psycopg
from pgvector.psycopg import register_vector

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


def open_connection(database_url: str) -> psycopg.Connection:
    """Connect and register the vector type. The schema must already exist."""
    conn = psycopg.connect(database_url, autocommit=True)
    register_vector(conn)
    return conn


def insert_face(conn: psycopg.Connection, user_unique_id: str, embedding: np.ndarray) -> int:
    return conn.execute(
        "INSERT INTO face (user_unique_id, embedding) VALUES (%s, %s) RETURNING id",
        (user_unique_id, embedding),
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
