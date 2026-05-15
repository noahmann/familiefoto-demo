"""
enhance.py — Preprocessing voor ChatGPT-equivalent image-generation kwaliteit.

Twee stappen per input-foto:
1. Detecteer + crop het grootste gezicht (40% marge eromheen) en herschaal.
2. Beschrijf de persoon via GPT-4o-mini vision (textuele identity-cues).

Het resultaat: sterkere face-signal naar gpt-image-1 (geen ruis van achtergrond)
en textuele descriptions die in de prompt belanden naast de visuele references.

Gebruik vanuit generator.py:
    from enhance import prepare_enhanced_inputs
    enhanced_photos, descriptions = prepare_enhanced_inputs(input_photos)
"""

import base64
import mimetypes
import os
from pathlib import Path

import certifi
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image

load_dotenv()

CROP_CACHE_DIR = Path("_uploads/cropped")
CROP_MARGIN_RATIO = 0.4
MAX_CROPPED_SIZE = 1024
VISION_MODEL = "gpt-4o-mini"
VISION_MAX_TOKENS = 150

DESCRIBE_PROMPT = (
    "Describe this person's identifying features in 1-2 concise sentences. "
    "Include: estimated age range (e.g. mid-30s), hair color and length/style, "
    "eye color if clearly visible, skin tone, facial structure, and any notable "
    "accessories (glasses, jewelry, facial hair). Stay neutral and factual. "
    "Do not include emotions, clothing, or background. Output only the description."
)


def crop_largest_face(image_path: str) -> Path | None:
    """Detecteer grootste gezicht in image, crop met marge, sla op in cache.
    Return None als geen gezicht gedetecteerd."""
    from similarity import get_models

    img = Image.open(image_path).convert("RGB")
    mtcnn, _, _ = get_models()
    boxes, _ = mtcnn.detect(img)

    if boxes is None or len(boxes) == 0:
        return None

    # Grootste gezicht op basis van bbox-oppervlak
    largest_idx = max(
        range(len(boxes)),
        key=lambda i: (boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1]),
    )
    x1, y1, x2, y2 = boxes[largest_idx]

    w, h = x2 - x1, y2 - y1
    pad_w, pad_h = w * CROP_MARGIN_RATIO, h * CROP_MARGIN_RATIO
    x1 = max(0, int(x1 - pad_w))
    y1 = max(0, int(y1 - pad_h))
    x2 = min(img.width, int(x2 + pad_w))
    y2 = min(img.height, int(y2 + pad_h))

    cropped = img.crop((x1, y1, x2, y2))
    cropped.thumbnail((MAX_CROPPED_SIZE, MAX_CROPPED_SIZE), Image.Resampling.LANCZOS)

    CROP_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CROP_CACHE_DIR / Path(image_path).name
    if out_path.suffix.lower() in (".jpg", ".jpeg"):
        cropped.save(out_path, "JPEG", quality=92)
    elif out_path.suffix.lower() == ".webp":
        cropped.save(out_path, "WEBP", quality=92)
    else:
        cropped.save(out_path, "PNG")

    return out_path


def describe_person(image_path: str, client: OpenAI | None = None) -> str:
    """Stuur foto naar GPT-4o-mini vision voor textuele beschrijving."""
    if client is None:
        client = OpenAI()

    with open(image_path, "rb") as f:
        data = f.read()
    b64 = base64.b64encode(data).decode("ascii")

    ext = Path(image_path).suffix.lower().lstrip(".")
    mime = "jpeg" if ext == "jpg" else ext

    response = client.chat.completions.create(
        model=VISION_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": DESCRIBE_PROMPT},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/{mime};base64,{b64}"},
                },
            ],
        }],
        max_completion_tokens=VISION_MAX_TOKENS,
    )
    return response.choices[0].message.content.strip()


def build_photo_dict_from_path(path: Path) -> dict:
    mime, _ = mimetypes.guess_type(str(path))
    data = path.read_bytes()
    return {
        "filename": path.name,
        "path": str(path),
        "base64_data": base64.b64encode(data).decode("ascii"),
        "mime_type": mime or "image/png",
        "size_bytes": len(data),
    }


def prepare_enhanced_inputs(input_photos: list[dict]) -> tuple[list[dict], list[str]]:
    """Voor elke input-foto: crop grootste gezicht + vision-beschrijving.

    Returns (enhanced_photos, descriptions) — beide lijsten in zelfde volgorde
    als input. Bij geen gezicht: originele foto + lege beschrijving.
    """
    client = OpenAI()
    enhanced: list[dict] = []
    descriptions: list[str] = []

    for orig in input_photos:
        try:
            cropped_path = crop_largest_face(orig["path"])
        except Exception as e:
            print(f"[enhance] crop faalde voor {orig['filename']}: {e}")
            cropped_path = None

        if cropped_path is None:
            enhanced.append(orig)
            descriptions.append("")
            continue

        try:
            desc = describe_person(str(cropped_path), client)
        except Exception as e:
            print(f"[enhance] vision-beschrijving faalde voor {orig['filename']}: {e}")
            desc = ""

        descriptions.append(desc)
        enhanced.append(build_photo_dict_from_path(cropped_path))

    return enhanced, descriptions
