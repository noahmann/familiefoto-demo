"""
face_mask.py — Genereer alpha-masks voor face preservation in image editing.

gpt-image-1's `images.edit` accepteert een mask parameter: pixels die OPAQUE zijn
in de mask blijven onveranderd, TRANSPARANTE pixels worden door de prompt
geherinterpreteerd. We maken een mask die gezichten opaque (preserve) en alles
eromheen transparant (edit) maakt — zodat identiteit gegarandeerd intact blijft.

Workflow:
    mask_path = create_face_preservation_mask("portret.jpg")
    # mask_path heeft zelfde dimensies als portret.jpg
    # gebruiken in: client.images.edit(image=portrait, mask=mask, prompt=...)

Verbatim uit het architectuur-document:
    "Face preservation layer — Techniques: image edit mode, lower transformation
     strength, iterative refinement, masked editing"
"""

import os
from pathlib import Path

import certifi
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

from PIL import Image, ImageDraw, ImageFilter

from face_crop import CACHE_DIR, detect_faces

MASK_CACHE_DIR = CACHE_DIR.parent / "masks"

# Hoeveel de face-bbox vergroot wordt voordat 'ie als 'preserve' geverfd wordt.
# Iets ruimer zorgt dat wenkbrauwen, jawline en kin volledig binnen preserve-zone vallen.
FACE_EXPANSION_RATIO = 0.20

# Gaussian blur radius op alpha-channel voor transitie tussen preserved en edited.
# Sharper (lager) = identity beter behouden, maar overgang minder organisch.
FEATHER_RADIUS = 8


def create_face_preservation_mask(
    image_path: str,
    expansion: float = FACE_EXPANSION_RATIO,
    feather: int = FEATHER_RADIUS,
) -> tuple[Path, int]:
    """Maak een mask die gezichten preserveert, achtergrond edit-baar maakt.

    Returns (mask_path, n_faces_detected). Bij 0 gezichten: nog steeds een
    mask (volledig transparant — alles editable), maar caller kan beslissen.
    """
    img, boxes = detect_faces(image_path)
    n_faces = len(boxes)

    # RGBA, volledig transparant = volledig editable
    mask = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(mask)

    for box in boxes:
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        pad_w, pad_h = w * expansion, h * expansion
        ex1 = max(0, int(x1 - pad_w))
        ey1 = max(0, int(y1 - pad_h))
        ex2 = min(img.width, int(x2 + pad_w))
        ey2 = min(img.height, int(y2 + pad_h))
        # Witte opaque rechthoek = preserved area
        # (We gebruiken ellipse voor natuurlijke gezichts-vorm)
        draw.ellipse([ex1, ey1, ex2, ey2], fill=(255, 255, 255, 255))

    # Feather: blur alpha-channel zodat overgang preserve→edit zacht is
    if feather > 0:
        alpha = mask.split()[3]
        alpha = alpha.filter(ImageFilter.GaussianBlur(feather))
        # Reconstrueer met witte RGB onder de gefeatherde alpha
        white_rgb = Image.new("RGB", img.size, (255, 255, 255))
        mask = Image.merge("RGBA", (*white_rgb.split(), alpha))

    MASK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MASK_CACHE_DIR / f"{Path(image_path).stem}_facemask.png"
    mask.save(out_path, "PNG")
    return out_path, n_faces


def resize_to_output_dimensions(
    image_path: str,
    target_size: str = "1536x1024",
) -> Path:
    """Center-crop + resize input naar exact de output-dimensies, zodat de mask
    pixel-perfect aligneert tijdens images.edit (geen resampling-vervorming).

    Returns pad van de aangepaste image (in CACHE_DIR).
    """
    target_w, target_h = map(int, target_size.split("x"))
    img = Image.open(image_path).convert("RGB")
    src_ratio = img.width / img.height
    target_ratio = target_w / target_h

    if abs(src_ratio - target_ratio) > 0.01:
        # Center-crop naar target ratio
        if src_ratio > target_ratio:
            new_w = int(img.height * target_ratio)
            x = (img.width - new_w) // 2
            img = img.crop((x, 0, x + new_w, img.height))
        else:
            new_h = int(img.width / target_ratio)
            y = (img.height - new_h) // 2
            img = img.crop((0, y, img.width, y + new_h))

    img = img.resize((target_w, target_h), Image.Resampling.LANCZOS)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out = CACHE_DIR / f"{Path(image_path).stem}_resized_{target_w}x{target_h}.png"
    img.save(out, "PNG")
    return out


def visualize_mask_over_image(image_path: str, mask_path: str) -> Path:
    """Debug-helper: leg mask half-transparant over het origineel om te zien
    welke gebieden preserved/editable zijn. Returns pad van overlay PNG.
    """
    img = Image.open(image_path).convert("RGBA")
    mask = Image.open(mask_path).convert("RGBA")
    # 50% transparante rode tint op preserved gebieden
    red_overlay = Image.new("RGBA", img.size, (255, 0, 0, 0))
    red_alpha = mask.split()[3].point(lambda a: int(a * 0.5))
    red_overlay.putalpha(red_alpha)
    combined = Image.alpha_composite(img, red_overlay)
    out = MASK_CACHE_DIR / f"{Path(image_path).stem}_maskvis.png"
    combined.save(out, "PNG")
    return out
