from dataclasses import asdict, dataclass

UNREGISTERED = "unregistered face"


@dataclass(frozen=True)
class Box:
    x: int
    y: int
    width: int
    height: int


@dataclass
class Candidate:
    """A detected face and its nearest registration (None when nothing is registered)."""

    box: Box
    user_unique_id: str | None
    similarity: float | None


def clip_box(x: float, y: float, w: float, h: float, img_w: int, img_h: int) -> Box:
    x0, y0 = max(0, min(img_w, round(x))), max(0, min(img_h, round(y)))
    x1, y1 = max(0, min(img_w, round(x + w))), max(0, min(img_h, round(y + h)))
    return Box(x0, y0, x1 - x0, y1 - y0)


def resolve_matches(candidates: list[Candidate], threshold: float) -> list[dict]:
    best: dict[str, Candidate] = {}  # one person can only be one face in an image
    for c in candidates:
        if c.similarity is not None and c.similarity >= threshold:
            if c.user_unique_id not in best or c.similarity > best[c.user_unique_id].similarity:
                best[c.user_unique_id] = c
    return [
        {
            "user_unique_id": c.user_unique_id if best.get(c.user_unique_id) is c else UNREGISTERED,
            "similarity": c.similarity,
            "box": asdict(c.box),
        }
        for c in sorted(candidates, key=lambda c: c.box.x)
    ]
