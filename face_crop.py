"""
face_crop.py — Pre-API face-detection + cropping voor sterkere identity-signal.

Detecteert alle gezichten in een portret-foto via MTCNN, croppt tot een bounding
box die alle faces omvat + marge, en resize tot max 1024px. De gecropte versie
wordt zowel naar vision (analyze_portrait) als naar gpt-image-1 gestuurd.

Bij geen detectie: fallback op originele foto.
"""

import os
import warnings
from pathlib import Path

import certifi
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

from PIL import Image

warnings.filterwarnings("ignore", category=UserWarning)

CACHE_DIR = Path("_uploads/cropped")
MARGIN_RATIO = 0.4              # padding voor together-mode (groep-crop)
SPLIT_MARGIN_RATIO = 0.15       # tighter padding voor split-mode (per-face, voorkomt overlap met buren)
MAX_SIZE = 1024                 # langste zijde na resize
MIN_PROBABILITY = 0.90          # MTCNN confidence threshold
MIN_FACE_AREA_RATIO = 0.015     # face moet >= 1.5% van frame zijn (filtert achtergrond)

_mtcnn = None


def _get_mtcnn():
    global _mtcnn
    if _mtcnn is None:
        import torch
        from facenet_pytorch import MTCNN
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _mtcnn = MTCNN(
            image_size=160, margin=0, keep_all=True,
            device=device, post_process=False, select_largest=False,
        )
    return _mtcnn


def detect_faces(image_path: str) -> tuple[Image.Image, list]:
    """Detect voorgrond-gezichten: filter op confidence EN bbox-grootte.
    Kleine background-figuren (< MIN_FACE_AREA_RATIO van frame) vallen af.
    """
    img = Image.open(image_path).convert("RGB")
    frame_area = img.width * img.height
    mtcnn = _get_mtcnn()
    boxes, probs = mtcnn.detect(img)
    if boxes is None or len(boxes) == 0:
        return img, []
    valid = []
    for b, p in zip(boxes, probs):
        if p is None or p < MIN_PROBABILITY:
            continue
        bbox_area = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
        if bbox_area / frame_area < MIN_FACE_AREA_RATIO:
            continue
        valid.append(b)
    return img, valid


def crop_to_all_faces(image_path: str) -> tuple[Path, int]:
    """Crop foto tot bbox die alle gedetecteerde gezichten omvat + marge.
    Resize tot MAX_SIZE. Cache in CACHE_DIR. Returns (path, face_count).

    Geen gezicht gedetecteerd → return originele path + 0.
    """
    img, boxes = detect_faces(image_path)
    n_faces = len(boxes)

    if n_faces == 0:
        return Path(image_path), 0

    x1 = min(b[0] for b in boxes)
    y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes)
    y2 = max(b[3] for b in boxes)

    w, h = x2 - x1, y2 - y1
    pad_w, pad_h = w * MARGIN_RATIO, h * MARGIN_RATIO

    cx1 = max(0, int(x1 - pad_w))
    cy1 = max(0, int(y1 - pad_h))
    cx2 = min(img.width, int(x2 + pad_w))
    cy2 = min(img.height, int(y2 + pad_h))

    cropped = img.crop((cx1, cy1, cx2, cy2))
    cropped.thumbnail((MAX_SIZE, MAX_SIZE), Image.Resampling.LANCZOS)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out = CACHE_DIR / Path(image_path).name
    ext = out.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        cropped.save(out, "JPEG", quality=92)
    elif ext == ".webp":
        cropped.save(out, "WEBP", quality=92)
    else:
        cropped.save(out, "PNG")

    return out, n_faces


def split_to_individual_faces(image_path: str) -> list[tuple[Path, int]]:
    """Split een multi-face foto in N individuele face-crops, één per gedetecteerd gezicht.

    Elke output is een tightly-cropped image met 1 gezicht dominant in frame —
    sterker identity-signal dan een groep-crop. Returns list of (path, 1) tuples.

    Bij 0 of 1 gezicht: fallback op crop_to_all_faces (single output).
    """
    img, boxes = detect_faces(image_path)

    if len(boxes) == 0:
        return [(Path(image_path), 0)]
    if len(boxes) == 1:
        return [crop_to_all_faces(image_path)]

    base = Path(image_path).stem
    ext = Path(image_path).suffix.lower() or ".png"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    results: list[tuple[Path, int]] = []
    for i, box in enumerate(boxes, 1):
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        pad_w, pad_h = w * SPLIT_MARGIN_RATIO, h * SPLIT_MARGIN_RATIO
        cx1 = max(0, int(x1 - pad_w))
        cy1 = max(0, int(y1 - pad_h))
        cx2 = min(img.width, int(x2 + pad_w))
        cy2 = min(img.height, int(y2 + pad_h))

        cropped = img.crop((cx1, cy1, cx2, cy2))
        cropped.thumbnail((MAX_SIZE, MAX_SIZE), Image.Resampling.LANCZOS)

        out = CACHE_DIR / f"{base}_face{i}{ext}"
        if ext in (".jpg", ".jpeg"):
            cropped.save(out, "JPEG", quality=92)
        elif ext == ".webp":
            cropped.save(out, "WEBP", quality=92)
        else:
            cropped.save(out, "PNG")
        results.append((out, 1))

    return results


def prepare_portraits(
    paths: list[str],
    mode: str = "separate",
) -> list[tuple[Path, int]]:
    """Preprocessing portretten — drie modes:

    - 'separate': split multi-face foto's in N individuele crops (default, beste identity)
    - 'together': crop alle faces samen in één bbox (groep-compositie behouden)
    - 'none':     gebruik originelen (geen preprocessing)
    """
    if mode == "none":
        return [(Path(p), 0) for p in paths]
    if mode == "together":
        return [crop_to_all_faces(p) for p in paths]
    if mode == "separate":
        results: list[tuple[Path, int]] = []
        for p in paths:
            results.extend(split_to_individual_faces(p))
        return results
    raise ValueError(f"Onbekende face-mode: {mode}")
