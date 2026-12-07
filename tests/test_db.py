import numpy as np

from app.db import count_faces, delete_faces, init_schema, insert_face, list_faces, nearest
from app.matching import Box
from helpers import unit


def test_nearest_on_empty_table(conn):
    assert nearest(conn, unit(0)) is None


def test_insert_and_find_exact(conn):
    assert isinstance(insert_face(conn, "E1", unit(0)), int)
    uid, sim = nearest(conn, unit(0))
    assert uid == "E1" and abs(sim - 1.0) < 1e-6


def test_nearest_picks_most_similar(conn):
    insert_face(conn, "E1", unit(0))
    insert_face(conn, "E2", unit(1))
    q = unit(1) * 0.9 + unit(0) * 0.1
    uid, sim = nearest(conn, q / np.linalg.norm(q))
    assert uid == "E2" and 0.9 < sim < 1.0


def test_orthogonal_similarity_is_zero(conn):
    insert_face(conn, "E1", unit(0))
    assert abs(nearest(conn, unit(1))[1]) < 1e-6


def test_exclude_user(conn):
    insert_face(conn, "E1", unit(0))
    assert nearest(conn, unit(0), exclude_user="E1") is None
    insert_face(conn, "E2", unit(1))
    assert nearest(conn, unit(0), exclude_user="E1")[0] == "E2"


def test_multiple_rows_per_user(conn):
    assert insert_face(conn, "E1", unit(0)) != insert_face(conn, "E1", unit(1))


def test_init_schema_is_idempotent(conn):
    init_schema(conn)


def test_insert_face_records_image_key_and_box(conn):
    fid = insert_face(conn, "E1", unit(0), "E1/abc.jpg", Box(1, 2, 3, 4))
    row = conn.execute("SELECT image_key, box FROM face WHERE id = %s", (fid,)).fetchone()
    assert row == ("E1/abc.jpg", {"x": 1, "y": 2, "width": 3, "height": 4})


def test_list_faces_newest_first_with_paging(conn):
    ids = [insert_face(conn, f"E{i}", unit(i), f"k{i}", Box(i, 0, 1, 1)) for i in range(5)]
    assert count_faces(conn) == 5
    assert [r[0] for r in list_faces(conn, 2, 0)] == [ids[4], ids[3]]
    assert [r[0] for r in list_faces(conn, 2, 4)] == [ids[0]]
    assert list_faces(conn, 2, 6) == []
    row = list_faces(conn, 1, 0)[0]
    assert row[1] == "E4" and row[3] == "k4" and row[2].tzinfo is not None
    assert row[4] == {"x": 4, "y": 0, "width": 1, "height": 1}


def test_delete_faces_removes_one_user_and_returns_photo_keys(conn):
    insert_face(conn, "E1", unit(0), "E1/a.jpg")
    insert_face(conn, "E1", unit(1))
    insert_face(conn, "E2", unit(2), "E2/b.jpg")
    assert delete_faces(conn, "E1") == ["E1/a.jpg"]
    assert [r[1] for r in list_faces(conn, 10, 0)] == ["E2"]
    assert delete_faces(conn, "nobody") == []
