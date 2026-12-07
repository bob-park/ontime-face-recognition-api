from app.matching import Box, Candidate, clip_box, resolve_matches


def test_clip_box_inside():
    assert clip_box(10.4, 20.6, 100.0, 50.0, 640, 480) == Box(10, 21, 100, 50)


def test_clip_box_cuts_at_edges():
    assert clip_box(-10, -5, 50, 50, 640, 480) == Box(0, 0, 40, 45)
    assert clip_box(600, 450, 100, 100, 640, 480) == Box(600, 450, 40, 30)


B1, B2, B3 = Box(300, 0, 10, 10), Box(100, 0, 10, 10), Box(200, 0, 10, 10)


def test_at_threshold_is_match():
    r = resolve_matches([Candidate(B1, "E1", 0.8)], 0.8)
    assert r == [{"user_unique_id": "E1", "similarity": 0.8,
                  "box": {"x": 300, "y": 0, "width": 10, "height": 10}}]


def test_below_threshold_is_unregistered_but_keeps_similarity():
    r = resolve_matches([Candidate(B1, "E1", 0.79)], 0.8)
    assert r[0]["user_unique_id"] == "unregistered face" and r[0]["similarity"] == 0.79


def test_no_registrations_gives_null_similarity():
    r = resolve_matches([Candidate(B1, None, None)], 0.8)
    assert r[0]["user_unique_id"] == "unregistered face" and r[0]["similarity"] is None


def test_same_id_twice_keeps_only_best():
    r = resolve_matches([Candidate(B1, "E1", 0.85), Candidate(B2, "E1", 0.95)], 0.8)
    assert [f["user_unique_id"] for f in r] == ["E1", "unregistered face"]  # x=100 scored 0.95
    assert [f["similarity"] for f in r] == [0.95, 0.85]


def test_sorted_left_to_right():
    r = resolve_matches([Candidate(B1, "A", 0.9), Candidate(B2, "B", 0.9), Candidate(B3, "C", 0.9)], 0.8)
    assert [f["box"]["x"] for f in r] == [100, 200, 300]


def test_empty():
    assert resolve_matches([], 0.8) == []
