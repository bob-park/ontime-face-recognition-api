import numpy as np
import pytest

from app.face import FaceEngine, InvalidImage
from helpers import as_rgba_png, encode_jpeg, exif_rotated, image_bytes, side_by_side, upscaled


def sim(a, b):
    return float(a.embedding @ b.embedding)


def test_single_face(engine):
    faces = engine.analyze(image_bytes("person_a_1.jpg"))
    assert len(faces) == 1
    e = faces[0].embedding
    assert e.shape == (512,) and e.dtype == np.float32
    assert abs(float(np.linalg.norm(e)) - 1.0) < 1e-4


def test_same_person_scores_higher_than_different(engine):
    a1, a2, b = (engine.analyze(image_bytes(n))[0] for n in
                 ("person_a_1.jpg", "person_a_2.jpg", "person_b_1.jpg"))
    print(f"same={sim(a1, a2):.3f} different={sim(a1, b):.3f}")
    assert sim(a1, a2) > sim(a1, b) + 0.2
    assert sim(a1, b) < 0.3


def test_two_faces_with_boxes_in_original_coordinates(engine):
    data, left_width = side_by_side("person_a_1.jpg", "person_b_1.jpg")
    faces = engine.analyze(data)
    assert len(faces) == 2
    left, right = sorted(faces, key=lambda f: f.box.x)
    assert left.box.x + left.box.width <= left_width < right.box.x + right.box.width


def test_no_face(engine):
    assert engine.analyze(encode_jpeg(np.zeros((480, 640, 3), np.uint8))) == []


@pytest.mark.parametrize("data", [b"", b"not an image", b"%PDF-1.7 ..."])
def test_invalid_bytes(engine, data):
    with pytest.raises(InvalidImage):
        engine.analyze(data)


def test_large_image(engine):
    small = engine.analyze(image_bytes("person_a_1.jpg"))[0]
    big = engine.analyze(upscaled("person_a_1.jpg", 5))
    assert len(big) == 1
    assert abs(big[0].box.x - small.box.x * 5) < small.box.width  # original coordinates
    assert float(big[0].embedding @ small.embedding) > 0.8


def test_exif_rotated_jpeg(engine):
    upright = engine.analyze(image_bytes("person_a_1.jpg"))[0]
    faces = engine.analyze(exif_rotated("person_a_1.jpg"))
    assert len(faces) == 1
    assert float(faces[0].embedding @ upright.embedding) > 0.8
    assert abs(faces[0].box.x - upright.box.x) < upright.box.width


def test_rgba_png(engine):
    assert len(engine.analyze(as_rgba_png("person_a_1.jpg"))) == 1


def test_missing_model_names_file_and_script(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_models.py"):
        FaceEngine(tmp_path, 0.9)


def test_small_face_in_large_frame(engine):
    from helpers import small_face_in_large_frame

    upright = engine.analyze(image_bytes("person_a_1.jpg"))[0]
    faces = engine.analyze(small_face_in_large_frame("person_a_1.jpg", 0.5))  # face about 80px wide
    assert len(faces) == 1
    assert 1500 <= faces[0].box.x <= 1500 + 320
    assert float(faces[0].embedding @ upright.embedding) > 0.8


def test_large_face_is_reported_once(engine):
    assert len(engine.analyze(upscaled("person_a_1.jpg", 3))) == 1  # found by both detection passes


@pytest.mark.parametrize("data", [
    pytest.param(encode_jpeg(np.zeros((5000, 3, 3), np.uint8)), id="thin"),
    pytest.param(encode_jpeg(np.zeros((1, 5000, 3), np.uint8)), id="flat"),
])
def test_degenerate_image_does_not_crash(engine, data):
    assert engine.analyze(data) == []


def test_png_with_bogus_size_is_invalid(engine):
    from helpers import png_claiming_size

    with pytest.raises(InvalidImage):
        engine.analyze(png_claiming_size(60000, 60000))
