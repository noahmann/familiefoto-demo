"""
face_composite.py — Post-processing: plak originele face-pixels terug op de output.

Na masked-editing kan gpt-image-1 nog steeds subtiele interpretatie toepassen op
gepreserveerde areas (door interne resampling of feather-zones). Voor ABSOLUTE
pixel-perfect identity composeren we de originele input-face-pixels terug op de
output op de matching face-positie.

Workflow:
  1. Detecteer gezichten in zowel output als (resized) input.
  2. Voor elk output-face: vind de dichtstbijzijnde input-face (positie-match).
  3. Crop de input-face met ruime padding.
  4. Plak op output op de output-face positie met feathered alpha-blend.
"""

import os
from pathlib import Path

import certifi
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

from PIL import Image, ImageDraw, ImageFilter

from face_crop import detect_faces

# Hoeveel padding rond face-bbox voor het composite-crop.
# Klein = alleen het gezicht, geen omliggende haar/hals (anders zien we input-context).
COMPOSITE_PADDING_RATIO = 0.05

# Hoeveel de ellipse-mask binnen de bbox wordt ingezet (% van width/height).
# Hoger = strakker rond gezicht (haar wordt door API-output gevuld, niet input).
ELLIPSE_INSET_RATIO = 0.12

# Gaussian blur radius op de blend-alpha. Hoger = zachter blend met API-hair.
COMPOSITE_FEATHER = 40


def _bbox_center(box) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _match_output_to_input_faces(
    output_boxes: list,
    input_boxes: list,
) -> list[tuple]:
    """Match elk output-face met dichtstbijzijnde input-face by Euclidean distance.
    Returns lijst van (output_box, input_box) tuples.
    """
    if not output_boxes or not input_boxes:
        return []

    matches = []
    used_input = set()
    for out_box in output_boxes:
        ocx, ocy = _bbox_center(out_box)
        best_dist = float("inf")
        best_idx = -1
        for i, in_box in enumerate(input_boxes):
            if i in used_input:
                continue
            icx, icy = _bbox_center(in_box)
            dist = ((ocx - icx) ** 2 + (ocy - icy) ** 2) ** 0.5
            if dist < best_dist:
                best_dist = dist
                best_idx = i
        if best_idx >= 0:
            matches.append((out_box, input_boxes[best_idx]))
            used_input.add(best_idx)
    return matches


def composite_original_faces(
    output_image_path: str,
    original_input_path: str,
    save_to: str | None = None,
    padding: float = COMPOSITE_PADDING_RATIO,
    feather: int = COMPOSITE_FEATHER,
) -> Path:
    """Plak originele input-face-pixels op de output. Returns pad van composited image.

    Input en output moeten dezelfde dimensies hebben (gebruik face_mask.resize_to_output_dimensions
    om input op output-size te zetten).
    """
    output = Image.open(output_image_path).convert("RGB")
    original = Image.open(original_input_path).convert("RGB")

    if output.size != original.size:
        raise ValueError(
            f"Dimensies mismatch: output {output.size}, input {original.size}. "
            "Resize input naar output-size voor masking."
        )

    _, output_boxes = detect_faces(output_image_path)
    _, input_boxes = detect_faces(original_input_path)

    matches = _match_output_to_input_faces(output_boxes, input_boxes)
    if not matches:
        # Geen matches — return originele output ongewijzigd
        result = output
    else:
        result = output.copy()
        for out_box, in_box in matches:
            # Crop de face uit het INPUT (originele pixels)
            ix1, iy1, ix2, iy2 = [int(v) for v in in_box]
            iw, ih = ix2 - ix1, iy2 - iy1
            ipad_w, ipad_h = int(iw * padding), int(ih * padding)
            icx1 = max(0, ix1 - ipad_w)
            icy1 = max(0, iy1 - ipad_h)
            icx2 = min(original.width, ix2 + ipad_w)
            icy2 = min(original.height, iy2 + ipad_h)
            face_patch = original.crop((icx1, icy1, icx2, icy2))

            # Bereken target-positie op output (matchend op out_box met dezelfde padding)
            ox1, oy1, ox2, oy2 = [int(v) for v in out_box]
            ow, oh = ox2 - ox1, oy2 - oy1
            opad_w, opad_h = int(ow * padding), int(oh * padding)
            ocx1 = max(0, ox1 - opad_w)
            ocy1 = max(0, oy1 - opad_h)
            ocx2 = min(output.width, ox2 + opad_w)
            ocy2 = min(output.height, oy2 + opad_h)
            target_w = ocx2 - ocx1
            target_h = ocy2 - ocy1

            # Schaal de input-face-patch naar de output-positie grootte
            if face_patch.size != (target_w, target_h):
                face_patch = face_patch.resize((target_w, target_h), Image.Resampling.LANCZOS)

            # Ingezette ellipse: strakker dan de bbox zodat alleen het GEZICHT
            # ge-composite wordt, omliggende haar uit de styled output blijft staan.
            blend_mask = Image.new("L", (target_w, target_h), 0)
            draw = ImageDraw.Draw(blend_mask)
            inset_w = int(target_w * ELLIPSE_INSET_RATIO)
            inset_h = int(target_h * ELLIPSE_INSET_RATIO)
            draw.ellipse(
                [inset_w, inset_h, target_w - inset_w, target_h - inset_h],
                fill=255,
            )
            if feather > 0:
                blend_mask = blend_mask.filter(ImageFilter.GaussianBlur(feather))

            # Composite
            result.paste(face_patch, (ocx1, ocy1), blend_mask)

    if save_to is None:
        out_path = Path(output_image_path).parent / (
            Path(output_image_path).stem + "_composited.png"
        )
    else:
        out_path = Path(save_to)
    result.save(out_path, "PNG")
    return out_path
