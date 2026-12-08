"""Download the face detection and embedding models into models/."""
import urllib.request
from pathlib import Path

MODELS = {
    "glintr100.onnx": "https://huggingface.co/fal/AuraFace-v1/resolve/main/glintr100.onnx",
    "face_detection_yunet_2023mar.onnx": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
}

if __name__ == "__main__":
    model_dir = Path(__file__).resolve().parent.parent / "models"
    model_dir.mkdir(exist_ok=True)
    for name, url in MODELS.items():
        target = model_dir / name
        if target.exists():
            print(f"skip {name} (already exists)")
            continue
        print(f"downloading {name} ...")
        partial = target.with_suffix(".part")
        urllib.request.urlretrieve(url, partial)
        partial.rename(target)
        print(f"saved {target} ({target.stat().st_size / 1e6:.1f} MB)")
